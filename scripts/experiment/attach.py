"""Run against agents that already exist in the cluster."""

from __future__ import annotations

import base64
import binascii
import json
import logging
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

import yaml

from trace_replay_sim.harnesses import get_harness

if TYPE_CHECKING:
    from .kubernetes import Cluster

LOG = logging.getLogger(__name__)

SCHEMA = "trace-replay/attached-agent/v1"
REBIND_POLICIES = ("forbid", "restore", "keep", "none")
_DNS_LABEL = re.compile(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$")
_PATH_SEGMENT = re.compile(r"^(?:\*|[A-Za-z0-9_-]+)$")
_SECRET_KEY = re.compile(r"^[A-Za-z0-9._-]+$")


class AttachError(RuntimeError):
    """An attached agent cannot satisfy the replay contract."""


@dataclass(frozen=True)
class ModelEndpoint:
    """ConfigMap field that holds the agent's model base URL."""

    configmap: str
    key: str
    path: str
    live_file: str


@dataclass(frozen=True)
class TokenSecret:
    name: str
    key: str


@dataclass(frozen=True)
class AttachedAgent:
    """One running agent that this run must not deploy."""

    name: str
    deployment: str
    service: str
    port: int
    model: str
    token: str = field(repr=False)
    harness: str
    workspace: str
    pod_selector: str
    container: str
    jaeger_service: str
    rebind: str
    model_endpoint: ModelEndpoint | None = None
    node: str = ""
    token_env: str = ""
    token_secret: TokenSecret | None = None
    telemetry_file: str | None = None

    def driver_url(self, namespace: str) -> str:
        """URL the replay driver uses to reach this agent."""
        return f"http://{self.service}.{namespace}.svc.cluster.local:{self.port}"


def load_attached_agents(path: str | Path) -> list[AttachedAgent]:
    """Read and validate one attach manifest."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise AttachError(f"cannot read attached-agent manifest {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise AttachError(
            f"invalid JSON in attached-agent manifest {path}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise AttachError("attached-agent manifest must be a JSON object")
    schema = payload.get("schema")
    if schema not in (None, SCHEMA):
        raise AttachError(
            f"unsupported attached-agent schema {schema!r}; expected {SCHEMA}"
        )
    entries = payload.get("agents")
    if not isinstance(entries, list) or not entries:
        raise AttachError("attached-agent manifest requires a non-empty agents list")
    return parse_attached_agents(entries)


def parse_attached_agents(entries: list[dict[str, Any]]) -> list[AttachedAgent]:
    """Validate attachment entries held in memory or supplied in a manifest."""
    if not entries:
        raise AttachError("attachment requires at least one agent")
    agents = [_parse_agent(index, entry) for index, entry in enumerate(entries)]
    names = [agent.name for agent in agents]
    if len(set(names)) != len(names):
        raise AttachError("attached-agent manifest repeats an agent name")
    deployments = [agent.deployment for agent in agents if agent.deployment]
    if len(set(deployments)) != len(deployments):
        raise AttachError("attached-agent manifest repeats a deployment")
    return agents


def resolve_attached_agents(
    cluster: Cluster, agents: list[AttachedAgent]
) -> list[AttachedAgent]:
    """Verify each attached agent is ready and record its pod node."""
    resolved = []
    for agent in agents:
        if not cluster.run(
            ["-n", cluster.namespace, "get", "deployment", agent.deployment],
            check=False,
        ).strip():
            raise AttachError(
                f"attached agent {agent.name} has no deployment {agent.deployment}"
            )
        if not cluster.run(
            ["-n", cluster.namespace, "get", "service", agent.service], check=False
        ).strip():
            raise AttachError(
                f"attached agent {agent.name} has no service {agent.service}"
            )
        pod = _ready_pod(cluster, agent)
        node = str(pod.get("spec", {}).get("nodeName") or "")
        if not node:
            raise AttachError(f"attached agent {agent.name} has no node assignment")
        if node not in cluster.nodes:
            raise AttachError(
                f"attached agent {agent.name} runs on {node}, outside --nodes {list(cluster.nodes)}"
            )
        resolved.append(replace(agent, node=node))
    return resolved


def validate_agent_credentials(cluster: Cluster, agents: list[AttachedAgent]) -> None:
    """Check credentials before creating any workload resources."""
    for agent in agents:
        if agent.token_env and not agent.token:
            raise AttachError(f"set the attached gateway token environment variable: {agent.token_env}")
        ref = agent.token_secret
        if not ref:
            continue
        try:
            secret = cluster.json(["-n", cluster.namespace, "get", "secret", ref.name])
        except Exception as exc:
            raise AttachError(
                f"cannot read token Secret {cluster.namespace}/{ref.name} for agent {agent.name}"
            ) from exc
        value = (secret.get("data") or {}).get(ref.key)
        try:
            decoded = base64.b64decode(value, validate=True) if isinstance(value, str) else b""
        except (ValueError, binascii.Error):
            decoded = b""
        if not decoded or not decoded.strip():
            raise AttachError(f"token Secret {cluster.namespace}/{ref.name} has no valid non-empty key {ref.key}")


def live_base_urls(cluster: Cluster, agent: AttachedAgent) -> list[str]:
    """Read the agent's live model base URLs."""
    endpoint = _require_endpoint(agent)
    text = cluster.run(
        [
            "-n",
            cluster.namespace,
            "exec",
            f"deployment/{agent.deployment}",
            "-c",
            agent.container,
            "--",
            "cat",
            endpoint.live_file,
        ]
    )
    try:
        document = json.loads(text)
    except json.JSONDecodeError:
        try:
            document = yaml.safe_load(text)
        except yaml.YAMLError as yaml_exc:
            raise AttachError(
                f"attached agent {agent.name} has an unreadable live config"
            ) from yaml_exc
    if not isinstance(document, dict):
        raise AttachError(f"attached agent {agent.name} has an unreadable live config")
    return _get_json_path(document, endpoint.path)


def verify_live_base_urls(
    cluster: Cluster, agent: AttachedAgent, expected: str
) -> None:
    """Fail unless every live model base URL is the run mock."""
    observed = set(live_base_urls(cluster, agent))
    if observed != {expected}:
        raise AttachError(
            f"attached agent {agent.name} does not use the run mock: "
            f"expected {expected}, observed {sorted(observed)}"
        )


def rebind_model_endpoint(cluster: Cluster, agent: AttachedAgent, mock_url: str) -> str:
    """Point the agent config at the run mock and return the previous text."""
    original, document = _read_endpoint_config(cluster, agent)
    changed = _set_json_path(document, _require_endpoint(agent).path, mock_url)
    _write_endpoint_config(cluster, agent, json.dumps(document, indent=2))
    _restart(cluster, agent)
    verify_live_base_urls(cluster, agent, mock_url)
    LOG.info(
        "attached agent %s: rebound %d model endpoint(s) to %s",
        agent.name,
        changed,
        mock_url,
    )
    return original


def restore_model_endpoint(
    cluster: Cluster, agent: AttachedAgent, original: str
) -> None:
    """Put the agent's model configuration back."""
    _write_endpoint_config(cluster, agent, original)
    _restart(cluster, agent)
    LOG.info("attached agent %s: restored its model endpoint", agent.name)


def _verify_rebind_target(cluster: Cluster, agent: AttachedAgent) -> None:
    """Only change configuration for a dedicated benchmark deployment."""
    from .config import assert_owned_target

    endpoint = _require_endpoint(agent)
    for name in (agent.deployment, endpoint.configmap):
        assert_owned_target(cluster.namespace, name)
    deployment = cluster.json(["-n", cluster.namespace, "get", "deployment", agent.deployment])
    configmap = cluster.json(["-n", cluster.namespace, "get", "configmap", endpoint.configmap])
    for obj in (deployment, configmap):
        labels = obj.get("metadata", {}).get("labels", {})
        if labels.get("managed-by") != "trace-replay-experiment":
            raise AttachError(f"refusing to rebind {agent.name}: Deployment and ConfigMap must be benchmark-owned")
    volumes = deployment.get("spec", {}).get("template", {}).get("spec", {}).get("volumes", [])
    if not any(volume.get("configMap", {}).get("name") == endpoint.configmap for volume in volumes):
        raise AttachError(f"refusing to rebind {agent.name}: Deployment does not mount {endpoint.configmap}")


@contextmanager
def model_endpoint_lease(
    cluster: Cluster, agent: AttachedAgent, mock_url: str
) -> Iterator[None]:
    """Keep the agent pointed at the run mock for the duration of the run."""
    if agent.rebind in ("none", "forbid"):
        verify_live_base_urls(cluster, agent, mock_url)
        yield
        return
    _verify_rebind_target(cluster, agent)
    previous = (
        _read_endpoint_config(cluster, agent)[0] if agent.rebind == "restore" else None
    )
    try:
        rebind_model_endpoint(cluster, agent, mock_url)
        yield
    finally:
        if previous is not None:
            restore_model_endpoint(cluster, agent, previous)


def _parse_agent(index: int, entry: Any) -> AttachedAgent:
    if not isinstance(entry, dict):
        raise AttachError(f"agent[{index}] must be a JSON object")
    deployment = _required_string(entry, "deployment", index)
    if entry.get("endpoint"):
        raise AttachError(f"agent[{index}] must use its in-cluster Service, without an endpoint URL")
    service = str(entry.get("service") or deployment).strip()
    name = str(entry.get("name") or deployment).strip()
    for label, value in (("name", name), ("deployment", deployment), ("service", service)):
        if not _DNS_LABEL.fullmatch(value):
            raise AttachError(f"agent[{index}] has an invalid {label}: {value!r}")
    harness_name = str(entry.get("harness") or "openclaw").strip()
    try:
        adapter = get_harness(harness_name)
    except ValueError as exc:
        raise AttachError(
            f"agent[{index}] has an unsupported harness {harness_name!r}"
        ) from exc
    raw_model = entry.get("model")
    if raw_model is None:
        model = adapter.default_model
    elif isinstance(raw_model, str) and raw_model.strip():
        model = raw_model.strip()
    else:
        raise AttachError(f"agent[{index}].model must be a non-empty string")
    port = entry.get("port", adapter.default_port)
    if not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535:
        raise AttachError(f"agent[{index}] has an invalid port: {port!r}")
    endpoint_payload = entry.get("model_endpoint")
    endpoint_config = None
    if endpoint_payload is not None:
        if not isinstance(endpoint_payload, dict):
            raise AttachError(f"agent[{index}].model_endpoint must be a JSON object")
        endpoint_config = ModelEndpoint(
            configmap=_required_string(endpoint_payload, "configmap", index),
            key=str(endpoint_payload.get("key") or "openclaw.json"),
            path=str(endpoint_payload.get("path") or "models.providers.*.baseUrl"),
            live_file=_required_string(endpoint_payload, "live_file", index),
        )
        _validate_json_path(endpoint_config.path, index)
    raw_rebind = entry.get("rebind")
    # The default never changes an attached agent's configuration. The live
    # endpoint must still be verified against this run's mock before replay.
    rebind = str(raw_rebind).strip().lower() if raw_rebind else "none"
    if rebind not in REBIND_POLICIES:
        raise AttachError(
            f"agent[{index}] has rebind {rebind!r}; expected one of {REBIND_POLICIES}"
        )
    if rebind not in ("forbid", "none") and endpoint_config is None:
        raise AttachError(
            f"agent[{index}] declares rebind={rebind!r} without model_endpoint"
        )
    token = str(entry.get("token") or "").strip()
    token_env = str(entry.get("token_env") or "").strip()
    raw_secret = entry.get("token_secret")
    if sum(bool(value) for value in (token, token_env, raw_secret is not None)) > 1:
        raise AttachError(f"agent[{index}] must choose token, token_env, or token_secret")
    token_secret = None
    if raw_secret is not None:
        if not isinstance(raw_secret, dict) or set(raw_secret) != {"name", "key"}:
            raise AttachError(f"agent[{index}].token_secret requires name and key")
        secret_name = raw_secret.get("name")
        secret_key = raw_secret.get("key")
        if (not isinstance(secret_name, str) or len(secret_name) > 253 or any(
            len(part) > 63 or not _DNS_LABEL.fullmatch(part) for part in secret_name.split(".")
        )):
            raise AttachError(f"agent[{index}].token_secret has an invalid name")
        if not isinstance(secret_key, str) or len(secret_key) > 253 or not _SECRET_KEY.fullmatch(secret_key):
            raise AttachError(f"agent[{index}].token_secret has an invalid key")
        token_secret = TokenSecret(secret_name, secret_key)
    if token_env:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", token_env):
            raise AttachError(f"agent[{index}] has an invalid token_env name")
        token = os.environ.get(token_env, "").strip()
    if adapter.name == "hermes" and not token and token_secret is None:
        raise AttachError(
            f"agent[{index}] uses Hermes API Server, which requires an "
            "API_SERVER_KEY bearer token; configure token, token_env, or token_secret"
        )
    telemetry_file = entry.get("telemetry_file")
    if telemetry_file is not None:
        if not isinstance(telemetry_file, str) or not telemetry_file.strip():
            raise AttachError(
                f"agent[{index}].telemetry_file must be a non-empty absolute path"
            )
        telemetry_file = telemetry_file.strip()
        if (
            not telemetry_file.startswith("/")
            or "\x00" in telemetry_file
            or any(part == ".." for part in telemetry_file.split("/"))
            or any(ord(character) < 32 or ord(character) == 127 for character in telemetry_file)
        ):
            raise AttachError(
                f"agent[{index}].telemetry_file must be an absolute path without '..' or control characters"
            )
    return AttachedAgent(
        name=name,
        deployment=deployment,
        service=service,
        port=port,
        model=model,
        token=token,
        token_env=token_env,
        token_secret=token_secret,
        harness=adapter.name,
        workspace=str(entry.get("workspace") or "").strip(),
        pod_selector=str(
            entry.get("pod_selector") or (f"app={deployment}" if deployment else "")
        ),
        container=str(entry.get("container") or "gateway"),
        jaeger_service=str(entry.get("jaeger_service") or "openclaw-gateway-shell"),
        rebind=rebind,
        model_endpoint=endpoint_config,
        telemetry_file=telemetry_file,
    )


def _required_string(entry: dict[str, Any], key: str, index: int) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise AttachError(f"agent[{index}] requires a non-empty {key!r}")
    return value.strip()


def _validate_json_path(path: str, index: int) -> None:
    segments = path.split(".")
    if (
        any(not _PATH_SEGMENT.fullmatch(segment) for segment in segments)
        or segments[-1] == "*"
    ):
        raise AttachError(
            f"agent[{index}] has an unsupported model_endpoint.path: {path!r}"
        )


def _require_endpoint(agent: AttachedAgent) -> ModelEndpoint:
    if agent.model_endpoint is None:
        raise AttachError(
            f"attached agent {agent.name} has no model_endpoint; declare it in "
            "fleet.agents so the run can verify the live model configuration"
        )
    return agent.model_endpoint


def _ready_pod(cluster: Cluster, agent: AttachedAgent) -> dict[str, Any]:
    pods = (
        cluster.json(
            ["-n", cluster.namespace, "get", "pods", "-l", agent.pod_selector]
        ).get("items")
        or []
    )
    for pod in pods:
        conditions = (pod.get("status") or {}).get("conditions") or []
        ready = any(
            condition.get("type") == "Ready" and condition.get("status") == "True"
            for condition in conditions
        )
        if ready and (pod.get("status") or {}).get("phase") == "Running":
            return pod
    raise AttachError(f"attached agent {agent.name} has no ready pod")


def _read_endpoint_config(
    cluster: Cluster, agent: AttachedAgent
) -> tuple[str, dict[str, Any]]:
    endpoint = _require_endpoint(agent)
    configmap = cluster.json(
        ["-n", cluster.namespace, "get", "configmap", endpoint.configmap]
    )
    original = (configmap.get("data") or {}).get(endpoint.key)
    if not isinstance(original, str):
        raise AttachError(
            f"configmap {endpoint.configmap} has no {endpoint.key!r} entry"
        )
    try:
        return original, json.loads(original)
    except json.JSONDecodeError as exc:
        raise AttachError(
            f"configmap {endpoint.configmap}/{endpoint.key} is not JSON"
        ) from exc


def _write_endpoint_config(cluster: Cluster, agent: AttachedAgent, text: str) -> None:
    endpoint = _require_endpoint(agent)
    cluster.run(
        [
            "-n",
            cluster.namespace,
            "patch",
            "configmap",
            endpoint.configmap,
            "--type",
            "merge",
            "--patch-file",
            "/dev/stdin",
        ],
        input_text=json.dumps({"data": {endpoint.key: text}}),
    )


def _restart(cluster: Cluster, agent: AttachedAgent) -> None:
    cluster.run(
        [
            "-n",
            cluster.namespace,
            "rollout",
            "restart",
            f"deployment/{agent.deployment}",
        ]
    )
    cluster.wait_rollout_in(cluster.namespace, agent.deployment)


def _dicts_at(document: Any, segments: list[str]) -> list[dict[str, Any]]:
    current = [document]
    for segment in segments:
        following: list[dict[str, Any]] = []
        for item in current:
            if not isinstance(item, dict):
                continue
            if segment == "*":
                following.extend(
                    value for value in item.values() if isinstance(value, dict)
                )
            elif isinstance(item.get(segment), dict):
                following.append(item[segment])
        current = following
    return [item for item in current if isinstance(item, dict)]


def _get_json_path(document: Any, path: str) -> list[str]:
    segments = path.split(".")
    values = []
    for target in _dicts_at(document, segments[:-1]):
        value = target.get(segments[-1])
        if isinstance(value, str):
            values.append(value)
    return values


def _set_json_path(document: Any, path: str, value: str) -> int:
    segments = path.split(".")
    targets = _dicts_at(document, segments[:-1])
    if not targets:
        raise AttachError(f"model endpoint path {path!r} does not exist")
    for target in targets:
        target[segments[-1]] = value
    return len(targets)
