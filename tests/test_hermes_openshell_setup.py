import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from integrations.hermes import configure_openshell, openshell_runtime


def _set_runtime_environment(monkeypatch, tmp_path: Path) -> None:
    environment = {
        "OPENSHELL_WORKSPACE": "trace-replay",
        "TRACE_REPLAY_SANDBOX_NAME": "trace-replay",
        "TRACE_REPLAY_WORKSPACE_PVC": "trace-replay-workspace-pvc",
        "TRACE_REPLAY_NODE": "replace-with-target-node",
        "TRACE_REPLAY_RESOURCE_PREFIX": "trace-replay",
        "TRACE_REPLAY_NAMESPACE": "agentic-performance-lab",
        "TRACE_REPLAY_BACKEND_SERVICE": "trace-replay-tau2-backend",
        "TRACE_REPLAY_BACKEND_PORT": "8094",
        "TRACE_REPLAY_OPENSHELL_POLICY_FILE": str(tmp_path / "policy.json"),
    }
    for name, value in environment.items():
        monkeypatch.setenv(name, value)


def test_replay_config_disables_automatic_title_model_requests():
    config_path = Path(__file__).parents[1] / "integrations/hermes/replay-config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))

    assert config["auxiliary"]["title_generation"]["enabled"] is False


def test_workspace_setup_uses_cli_v018_get_arguments(monkeypatch):
    commands = []
    responses = iter(
        [
            SimpleNamespace(returncode=1, stderr="workspace not found", stdout=""),
            SimpleNamespace(returncode=0, stderr="", stdout=""),
        ]
    )

    def run(command, **_kwargs):
        commands.append(command)
        return next(responses)

    monkeypatch.setattr(configure_openshell, "OPEN_SHELL_CLI", Path("/opt/openshell/bin/openshell"))
    monkeypatch.setenv("OPENSHELL_WORKSPACE", "trace-replay")
    monkeypatch.setattr(configure_openshell.subprocess, "run", run)

    configure_openshell._ensure_workspace()

    assert commands == [
        ["/opt/openshell/bin/openshell", "workspace", "get", "trace-replay"],
        [
            "/opt/openshell/bin/openshell",
            "workspace",
            "create",
            "--name",
            "trace-replay",
        ],
    ]


def test_sandbox_policy_limits_backend_egress_to_the_tool_endpoint(
    monkeypatch, tmp_path: Path
):
    _set_runtime_environment(monkeypatch, tmp_path)
    runtime = openshell_runtime.OpenShellRuntime()

    policy_path = runtime._write_sandbox_policy()

    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    rule = policy["network_policies"]["trace_replay_workload_backend"]
    assert rule["endpoints"] == [
        {
            "host": "trace-replay-tau2-backend.agentic-performance-lab.svc.cluster.local",
            "port": 8094,
            "protocol": "rest",
            "enforcement": "enforce",
            "rules": [{"allow": {"method": "POST", "path": "/execute"}}],
        }
    ]
    assert rule["binaries"] == [{"path": openshell_runtime.SANDBOX_PYTHON}]


def test_sandbox_creation_uses_the_helper_image_and_run_policy(
    monkeypatch, tmp_path: Path
):
    _set_runtime_environment(monkeypatch, tmp_path)
    monkeypatch.setenv("TRACE_REPLAY_SANDBOX_IMAGE", "registry.example/hermes-sandbox:test")
    runtime = openshell_runtime.OpenShellRuntime()
    commands = []
    monkeypatch.setattr(runtime, "_run_cli", lambda args, **kwargs: commands.append(args))

    runtime._create_sandbox()

    command = commands[0]
    assert command[command.index("--from") + 1] == "registry.example/hermes-sandbox:test"
    assert command[command.index("--policy") + 1] == str(tmp_path / "policy.json")


def test_backend_request_is_sent_through_the_named_sandbox(
    monkeypatch, tmp_path: Path
):
    _set_runtime_environment(monkeypatch, tmp_path)
    runtime = openshell_runtime.OpenShellRuntime()
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured.update(kwargs)
        return subprocess.CompletedProcess(command, 0, '{"ok":true}', "")

    monkeypatch.setattr(openshell_runtime.subprocess, "run", fake_run)
    request_body = {"session_id": "session-1", "tool": "lookup"}

    response = runtime.execute_workload_backend(request_body)

    command = captured["command"]
    assert command[:4] == [
        openshell_runtime.OPEN_SHELL_CLI,
        "--workspace",
        "trace-replay",
        "sandbox",
    ]
    assert command[command.index("exec") + 1] == "trace-replay"
    assert command[command.index("--env") + 1] == (
        "TRACE_REPLAY_BACKEND_URL=http://trace-replay-tau2-backend."
        "agentic-performance-lab.svc.cluster.local:8094/execute"
    )
    assert command[-2:] == [
        openshell_runtime.SANDBOX_PYTHON,
        openshell_runtime.SANDBOX_BACKEND_EXECUTOR,
    ]
    assert captured["input"] == json.dumps(request_body, separators=(",", ":"))
    assert captured["timeout"] == openshell_runtime.BACKEND_EXECUTION_TIMEOUT_SECONDS + 30
    assert response == '{"ok":true}'


def test_backend_request_fails_when_sandbox_exec_fails(
    monkeypatch, tmp_path: Path
):
    _set_runtime_environment(monkeypatch, tmp_path)

    def failed_run(command, **_kwargs):
        return subprocess.CompletedProcess(command, 2, "", "sandbox is stopped")

    monkeypatch.setattr(openshell_runtime.subprocess, "run", failed_run)

    with pytest.raises(openshell_runtime.OpenShellRuntimeError, match="exited 2"):
        openshell_runtime.OpenShellRuntime().execute_workload_backend({"tool": "lookup"})
