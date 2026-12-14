"""Create and use one run-scoped OpenShell sandbox for Hermes replay tools."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit

CONFIG_PATH = Path(os.environ.get("TRACE_REPLAY_CONFIG_FILE", "/opt/data/config.yaml"))
OPEN_SHELL_CLI = os.environ.get("OPENSHELL_CLI", "/opt/openshell/bin/openshell")
MAX_OPENSHELL_NAME_LENGTH = 19
WORKSPACE_VOLUME_NAME = "trace-replay-workspace"
DEFAULT_SANDBOX_IMAGE = "localhost/agentic-performance-lab-hermes-sandbox:local"
SANDBOX_PYTHON = "/usr/local/bin/python3.12"
SANDBOX_BACKEND_EXECUTOR = "/usr/local/lib/trace-replay/execute_backend_request.py"
SANDBOX_POLICY_PATH = Path("/opt/data/trace-replay/openshell-policy.json")
BACKEND_REQUEST_TIMEOUT_SECONDS = 180
BACKEND_EXECUTION_TIMEOUT_SECONDS = 240
_DNS_LABEL_PATTERN = re.compile(r"[a-z0-9](?:[-a-z0-9]{0,61}[a-z0-9])?\Z")
_RUN_SERVICE_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*\Z")


class OpenShellRuntimeError(RuntimeError):
    """OpenShell could not prepare or execute this replay's sandbox."""


def workload_backend_url() -> str:
    """Build the configured in-cluster workload backend endpoint."""
    namespace = os.environ.get("TRACE_REPLAY_NAMESPACE", "").strip()
    service = os.environ.get("TRACE_REPLAY_BACKEND_SERVICE", "").strip()
    port_text = os.environ.get("TRACE_REPLAY_BACKEND_PORT", "").strip()
    if (
        not _DNS_LABEL_PATTERN.fullmatch(namespace)
        or not _DNS_LABEL_PATTERN.fullmatch(service)
    ):
        raise OpenShellRuntimeError("run-scoped workload backend Service is not configured")
    try:
        port = int(port_text)
    except ValueError as exc:
        raise OpenShellRuntimeError(
            "TRACE_REPLAY_BACKEND_PORT must be an integer"
        ) from exc
    if not 1 <= port <= 65535:
        raise OpenShellRuntimeError(
            "TRACE_REPLAY_BACKEND_PORT must be between 1 and 65535"
        )
    host = f"{service}.{namespace}.svc.cluster.local"
    return f"http://{host}:{port}/execute"


def _load_yaml_configuration(text: str) -> object:
    """Load Hermes YAML with a parser already present in the runtime."""
    try:
        from ruamel.yaml import YAML
    except ImportError:
        try:
            import yaml
        except ImportError as exc:
            raise OpenShellRuntimeError(
                "Hermes config is YAML, but ruamel.yaml and PyYAML are unavailable"
            ) from exc
        try:
            return yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise OpenShellRuntimeError("cannot parse Hermes YAML configuration") from exc

    from ruamel.yaml.error import YAMLError

    try:
        return YAML(typ="safe").load(text)
    except YAMLError as exc:
        raise OpenShellRuntimeError("cannot parse Hermes YAML configuration") from exc


def active_mock_base_url() -> str | None:
    """Return the base URL only when Hermes targets this run's mock Service."""
    try:
        text = CONFIG_PATH.read_text(encoding="utf-8")
    except OSError as exc:
        raise OpenShellRuntimeError(
            f"cannot read the Hermes replay configuration at {CONFIG_PATH}"
        ) from exc
    try:
        configuration = json.loads(text)
    except json.JSONDecodeError:
        configuration = _load_yaml_configuration(text)
    if not isinstance(configuration, dict):
        raise OpenShellRuntimeError("Hermes replay configuration must be a mapping")
    model = configuration.get("model")
    base_url = model.get("base_url") if isinstance(model, dict) else None
    if not isinstance(base_url, str):
        raise OpenShellRuntimeError("Hermes configuration is missing model.base_url")

    namespace = os.environ.get("TRACE_REPLAY_NAMESPACE", "").strip()
    resource_prefix = os.environ.get("TRACE_REPLAY_RESOURCE_PREFIX", "").strip()
    if not namespace or not resource_prefix:
        raise OpenShellRuntimeError(
            "TRACE_REPLAY_NAMESPACE and TRACE_REPLAY_RESOURCE_PREFIX are required"
        )
    if not _DNS_LABEL_PATTERN.fullmatch(namespace) or not _DNS_LABEL_PATTERN.fullmatch(
        resource_prefix
    ):
        raise OpenShellRuntimeError(
            "TRACE_REPLAY_NAMESPACE and TRACE_REPLAY_RESOURCE_PREFIX must be DNS labels"
        )
    try:
        endpoint = urlsplit(base_url)
        port = endpoint.port
    except ValueError as exc:
        raise OpenShellRuntimeError("Hermes model.base_url is not a valid URL") from exc

    host = endpoint.hostname
    namespace_suffix = f".{namespace}.svc.cluster.local"
    if host is None or not host.endswith(namespace_suffix):
        return None
    service_name = host[: -len(namespace_suffix)]
    run_token = service_name.removeprefix(f"{resource_prefix}-").removesuffix("-mock-llm")
    if (
        endpoint.scheme != "http"
        or port != 8080
        or endpoint.path.rstrip("/") != "/v1"
        or not service_name.startswith(f"{resource_prefix}-")
        or not service_name.endswith("-mock-llm")
        or not _RUN_SERVICE_TOKEN_PATTERN.fullmatch(run_token)
        or endpoint.username is not None
        or endpoint.password is not None
        or endpoint.query
        or endpoint.fragment
    ):
        return None
    return base_url


class OpenShellRuntime:
    """Manage sandbox creation and tool execution for one replay run."""

    def __init__(self) -> None:
        self.workspace = self._required_environment("OPENSHELL_WORKSPACE")
        self.sandbox_name = self._required_environment("TRACE_REPLAY_SANDBOX_NAME")
        self.workspace_pvc = self._required_environment("TRACE_REPLAY_WORKSPACE_PVC")
        self.target_node = self._required_environment("TRACE_REPLAY_NODE")
        self.resource_prefix = self._required_environment("TRACE_REPLAY_RESOURCE_PREFIX")
        self._required_environment("TRACE_REPLAY_NAMESPACE")
        self.sandbox_image = os.environ.get(
            "TRACE_REPLAY_SANDBOX_IMAGE", DEFAULT_SANDBOX_IMAGE
        ).strip()
        if not self.sandbox_image:
            raise OpenShellRuntimeError("TRACE_REPLAY_SANDBOX_IMAGE is empty")
        self.policy_path = Path(
            os.environ.get("TRACE_REPLAY_OPENSHELL_POLICY_FILE", str(SANDBOX_POLICY_PATH))
        )
        for name, value in (
            ("OPENSHELL_WORKSPACE", self.workspace),
            ("TRACE_REPLAY_SANDBOX_NAME", self.sandbox_name),
        ):
            if len(value) > MAX_OPENSHELL_NAME_LENGTH:
                raise OpenShellRuntimeError(
                    f"{name} exceeds OpenShell's {MAX_OPENSHELL_NAME_LENGTH}-character name limit"
                )

    @staticmethod
    def _required_environment(name: str) -> str:
        value = os.environ.get(name, "").strip()
        if not value:
            raise OpenShellRuntimeError(f"required environment variable {name} is empty")
        return value

    def configure_for_current_model_endpoint(self) -> None:
        """Ensure the sandbox exists before the replay controller rebinds Hermes."""
        if not self._sandbox_exists():
            self._create_sandbox()

    def execute_probe(self) -> None:
        """Exercise the actual isolated sandbox with no user-controlled command."""
        self._run_cli(
            [
                "--workspace",
                self.workspace,
                "sandbox",
                "exec",
                self.sandbox_name,
                "--no-tty",
                "--no-login-shell",
                "--",
                "true",
            ],
            timeout_seconds=60,
        )

    def execute_workload_backend(self, request_body: Mapping[str, object]) -> str:
        """Send one backend request from a process running inside this sandbox."""
        backend_url = workload_backend_url()
        arguments = [
            "--workspace",
            self.workspace,
            "sandbox",
            "exec",
            self.sandbox_name,
            "--no-tty",
            "--no-login-shell",
            "--timeout",
            str(BACKEND_EXECUTION_TIMEOUT_SECONDS),
            "--env",
            f"TRACE_REPLAY_BACKEND_URL={backend_url}",
            "--",
            SANDBOX_PYTHON,
            SANDBOX_BACKEND_EXECUTOR,
        ]
        result = self._run_cli(
            arguments,
            timeout_seconds=BACKEND_EXECUTION_TIMEOUT_SECONDS + 30,
            input_text=json.dumps(request_body, separators=(",", ":")),
        )
        return result.stdout

    def _write_sandbox_policy(self) -> Path:
        endpoint = urlsplit(workload_backend_url())
        if endpoint.hostname is None or endpoint.port is None:
            raise OpenShellRuntimeError("workload backend URL has no host or port")
        policy = {
            "version": 1,
            "network_policies": {
                "trace_replay_workload_backend": {
                    "name": "trace-replay-workload-backend",
                    "endpoints": [
                        {
                            "host": endpoint.hostname,
                            "port": endpoint.port,
                            "protocol": "rest",
                            "enforcement": "enforce",
                            "rules": [
                                {"allow": {"method": "POST", "path": "/execute"}}
                            ],
                        }
                    ],
                    "binaries": [{"path": SANDBOX_PYTHON}],
                }
            },
        }
        try:
            self.policy_path.parent.mkdir(parents=True, exist_ok=True)
            self.policy_path.write_text(json.dumps(policy, indent=2), encoding="utf-8")
            self.policy_path.chmod(0o600)
        except OSError as exc:
            raise OpenShellRuntimeError(
                f"cannot write the OpenShell workload policy to {self.policy_path}"
            ) from exc
        return self.policy_path

    def _create_sandbox(self) -> None:
        driver_configuration = {
            "kubernetes": {
                "pod": {
                    "node_selector": {"kubernetes.io/hostname": self.target_node}
                },
                "volumes": [
                    {
                        "name": WORKSPACE_VOLUME_NAME,
                        "persistent_volume_claim": {
                            "claim_name": self.workspace_pvc,
                            "read_only": False,
                        },
                    }
                ],
                "containers": {
                    "agent": {
                        "volume_mounts": [
                            {
                                "name": WORKSPACE_VOLUME_NAME,
                                "mount_path": "/sandbox/.openshell/workspace",
                                "read_only": False,
                            }
                        ]
                    }
                },
            }
        }
        policy_path = self._write_sandbox_policy()
        self._run_cli(
            [
                "--workspace",
                self.workspace,
                "sandbox",
                "create",
                "--name",
                self.sandbox_name,
                "--from",
                self.sandbox_image,
                "--policy",
                str(policy_path),
                "--cpu",
                os.environ.get("TRACE_REPLAY_SANDBOX_CPU", "500m"),
                "--memory",
                os.environ.get("TRACE_REPLAY_SANDBOX_MEMORY", "512Mi"),
                "--driver-config-json",
                json.dumps(driver_configuration, separators=(",", ":")),
                "--label",
                "managed-by=trace-replay-experiment",
                "--label",
                f"run={self.resource_prefix}",
                "--detach",
                "--",
                "sh",
                "-c",
                "sleep infinity",
            ],
            timeout_seconds=900,
        )

    def _sandbox_exists(self) -> bool:
        result = self._run_cli(
            [
                "--workspace",
                self.workspace,
                "sandbox",
                "get",
                self.sandbox_name,
                "--output",
                "json",
            ],
            timeout_seconds=30,
            check=False,
        )
        if result.returncode != 0:
            if self._is_not_found(result.stdout, result.stderr):
                return False
            raise OpenShellRuntimeError(
                "cannot confirm the run-scoped OpenShell sandbox: "
                + self._safe_output(result.stderr or result.stdout)
            )
        return True

    @staticmethod
    def _is_not_found(stdout: str, stderr: str) -> bool:
        error_text = f"{stdout}\n{stderr}".lower()
        return any(
            phrase in error_text
            for phrase in ("not found", "does not exist", "no sandbox", "not exist")
        )

    @staticmethod
    def _safe_output(output: str) -> str:
        return output.strip().replace("\n", " ")[:300] or "no CLI diagnostic"

    @staticmethod
    def _run_cli(
        arguments: list[str],
        *,
        timeout_seconds: int,
        check: bool = True,
        input_text: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        try:
            result = subprocess.run(
                [OPEN_SHELL_CLI, *arguments],
                input=input_text,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise OpenShellRuntimeError(
                f"OpenShell CLI failed to complete {arguments[1:3]!r}"
            ) from exc
        if check and result.returncode != 0:
            diagnostic = OpenShellRuntime._safe_output(result.stderr or result.stdout)
            raise OpenShellRuntimeError(
                f"OpenShell CLI exited {result.returncode}: {diagnostic}"
            )
        return result


def main() -> int:
    """Run the init-container lifecycle action for the current model endpoint."""
    try:
        OpenShellRuntime().configure_for_current_model_endpoint()
    except OpenShellRuntimeError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
