"""Run against agents that already exist in the cluster."""

from __future__ import annotations

import json
import logging
import re
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

if TYPE_CHECKING:
    from .kubernetes import Cluster

LOG = logging.getLogger(__name__)

SCHEMA = "trace-replay/attached-agent/v1"
REBIND_POLICIES = ("forbid", "restore", "keep")
_DNS_LABEL = re.compile(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$")
_PATH_SEGMENT = re.compile(r"^(?:\*|[A-Za-z0-9_-]+)$")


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
class AttachedAgent:
    """One running agent that this run must not deploy."""

    name: str
    deployment: str
    service: str
    port: int
    model: str
    token: str
    harness: str
    workspace: str
    pod_selector: str
    container: str
    jaeger_service: str
    rebind: str
    model_endpoint: ModelEndpoint | None = None
    node: str = ""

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
    agents = [_parse_agent(index, entry) for index, entry in enumerate(entries)]
    names = [agent.name for agent in agents]
    if len(set(names)) != len(names):
        raise AttachError("attached-agent manifest repeats an agent name")
    deployments = [agent.deployment for agent in agents]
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
    except json.JSONDecodeError as exc:
        raise AttachError(
            f"attached agent {agent.name} has an unreadable live config"
        ) from exc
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


@contextmanager
def model_endpoint_lease(
    cluster: Cluster, agent: AttachedAgent, mock_url: str
) -> Iterator[None]:
    """Keep the agent pointed at the run mock for the duration of the run."""
    if agent.rebind == "forbid":
        verify_live_base_urls(cluster, agent, mock_url)
        yield
        return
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
    service = str(entry.get("service") or deployment)
    name = str(entry.get("name") or deployment)
    for label, value in (
        ("name", name),
        ("deployment", deployment),
        ("service", service),
    ):
        if not _DNS_LABEL.fullmatch(value):
            raise AttachError(f"agent[{index}] has an invalid {label}: {value!r}")
    port = entry.get("port", 18790)
    if not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535:
        raise AttachError(f"agent[{index}] has an invalid port: {port!r}")
    rebind = str(entry.get("rebind") or "forbid").strip().lower()
    if rebind not in REBIND_POLICIES:
        raise AttachError(
            f"agent[{index}] has rebind {rebind!r}; expected one of {REBIND_POLICIES}"
        )
    endpoint_payload = entry.get("model_endpoint")
    endpoint = None
    if endpoint_payload is not None:
        if not isinstance(endpoint_payload, dict):
            raise AttachError(f"agent[{index}].model_endpoint must be a JSON object")
        endpoint = ModelEndpoint(
            configmap=_required_string(endpoint_payload, "configmap", index),
            key=str(endpoint_payload.get("key") or "openclaw.json"),
            path=str(endpoint_payload.get("path") or "models.providers.*.baseUrl"),
            live_file=_required_string(endpoint_payload, "live_file", index),
        )
        _validate_json_path(endpoint.path, index)
    if rebind != "forbid" and endpoint is None:
        raise AttachError(
            f"agent[{index}] declares rebind={rebind!r} without model_endpoint"
        )
    return AttachedAgent(
        name=name,
        deployment=deployment,
        service=service,
        port=port,
        model=_required_string(entry, "model", index),
        token=_required_string(entry, "token", index),
        harness=str(entry.get("harness") or "openclaw"),
        workspace=_required_string(entry, "workspace", index),
        pod_selector=str(entry.get("pod_selector") or f"app={deployment}"),
        container=str(entry.get("container") or "gateway"),
        jaeger_service=str(entry.get("jaeger_service") or "openclaw-gateway-shell"),
        rebind=rebind,
        model_endpoint=endpoint,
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
        raise AttachError(f"attached agent {agent.name} has no model_endpoint")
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
            "-p",
            json.dumps({"data": {endpoint.key: text}}),
        ]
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
        following = []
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
