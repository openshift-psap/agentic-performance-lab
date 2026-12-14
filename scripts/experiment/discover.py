"""Find the agents already running in a cluster, so they can be benchmarked.

Discovery is read-only: list the Deployments that match, keep the ones with a
ready pod, resolve the Service in front of them, and (optionally) probe each
endpoint through a local port-forward to learn what it speaks.  Nothing is
created or rewritten here; the result is an attach entry the run then uses.

    candidates = list_candidates(cluster, namespace="acme-agents", name_prefix="hermes-")
    for candidate in candidates:
        with tunnel(cluster, candidate.target, candidate.port) as base_url:
            detection = detect(base_url)
"""

from __future__ import annotations

import contextlib
import json
import socket
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Iterator

from trace_replay_sim.harnesses import get_harness

from .launch import LaunchError, wrapper_names
from .wrappers import detect, token_hint

MANAGED_BY = "managed-by=trace-replay-experiment"


@dataclass(frozen=True)
class Candidate:
    """One running agent Deployment that a run may adopt."""

    name: str
    deployment: str
    service: str
    port: int
    pod_selector: str
    container: str
    owned: bool
    node: str
    workspace: str = ""

    def attach_entry(self, rebind: str = "none") -> dict[str, Any]:
        """The profile-shaped record for this agent, minus what probing adds."""
        return {
            "name": self.name,
            "deployment": self.deployment,
            "service": self.service,
            "port": self.port,
            "pod_selector": self.pod_selector,
            "container": self.container,
            "rebind": rebind,
            **({"workspace": self.workspace} if self.workspace else {}),
        }


def _deployments(cluster: Any, namespace: str, selector: str | None) -> list[dict[str, Any]]:
    args = ["-n", namespace, "get", "deploy", "-o", "json"]
    if selector:
        args[4:4] = ["-l", selector]
    payload = cluster.json(args)
    items = payload.get("items") if isinstance(payload, dict) else None
    return [item for item in items or [] if isinstance(item, dict)]


def _services(cluster: Any, namespace: str) -> list[dict[str, Any]]:
    payload = cluster.json(["-n", namespace, "get", "svc", "-o", "json"])
    items = payload.get("items") if isinstance(payload, dict) else None
    return [item for item in items or [] if isinstance(item, dict)]


def _pods(cluster: Any, namespace: str, selector: str | None) -> list[dict[str, Any]]:
    args = ["-n", namespace, "get", "pods", "-o", "json"]
    if selector:
        args[4:4] = ["-l", selector]
    payload = cluster.json(args)
    items = payload.get("items") if isinstance(payload, dict) else None
    return [item for item in items or [] if isinstance(item, dict)]


def _container_port(
    item: dict[str, Any], default_port: int
) -> tuple[int, str]:
    """Declared API port or adapter default, with its container name."""
    spec = item.get("spec") or {}
    for container in spec.get("containers") or []:
        for port in container.get("ports") or []:
            value = port.get("containerPort")
            if isinstance(value, int) and value > 0:
                return value, str(container.get("name") or "gateway")
        for variable in container.get("env") or []:
            if not isinstance(variable, dict):
                continue
            if variable.get("name") != "API_SERVER_PORT":
                continue
            value = str(variable.get("value") or "")
            if value.isdigit() and 1 <= int(value) <= 65535:
                return int(value), str(container.get("name") or "gateway")
    return default_port, "gateway"


def _env_value(item: dict[str, Any], container: str, *names: str) -> str:
    """The first matching environment variable on the agent's container."""
    spec = ((item.get("spec") or {}).get("template") or {}).get("spec") or {}
    for entry in spec.get("containers") or []:
        if str(entry.get("name") or "") != container:
            continue
        values = {
            str(item.get("name") or ""): str(item.get("value") or "")
            for item in entry.get("env") or []
            if isinstance(item, dict)
        }
        for name in names:
            if values.get(name):
                return values[name]
    return ""


def _service_for(
    services: list[dict[str, Any]], pod_labels: dict[str, str], container_port: int
) -> tuple[str, int] | None:
    """The Service whose selector is covered by the pod, and its port."""
    for service in services:
        selector = (service.get("spec") or {}).get("selector") or {}
        if not selector or not all(pod_labels.get(k) == v for k, v in selector.items()):
            continue
        ports = (service.get("spec") or {}).get("ports") or []
        chosen = next(
            (
                port
                for port in ports
                if port.get("targetPort") in (container_port, None)
                or port.get("port") == container_port
            ),
            ports[0] if ports else None,
        )
        if isinstance(chosen, dict) and isinstance(chosen.get("port"), int):
            return str(service["metadata"]["name"]), int(chosen["port"])
    return None


def _ready(item: dict[str, Any]) -> bool:
    status = item.get("status") or {}
    replicas = status.get("readyReplicas")
    return isinstance(replicas, int) and replicas > 0


def list_candidates(
    cluster: Any,
    *,
    namespace: str,
    name_prefix: str | None = None,
    label_selector: str | None = None,
    limit: int | None = None,
    default_port: int = 18790,
) -> list[Candidate]:
    """Running agents that match the profile's discover block."""
    deployments = _deployments(cluster, namespace, label_selector)
    services = _services(cluster, namespace)
    pods = _pods(cluster, namespace, label_selector)
    pod_by_app: dict[str, dict[str, Any]] = {}
    for pod in pods:
        labels = (pod.get("metadata") or {}).get("labels") or {}
        name = str(labels.get("app") or "")
        if name and (pod.get("status") or {}).get("phase") == "Running":
            pod_by_app[name] = pod

    candidates: list[Candidate] = []
    for item in deployments:
        metadata = item.get("metadata") or {}
        name = str(metadata.get("name") or "")
        if not name or not _ready(item):
            continue
        if name_prefix and not name.startswith(name_prefix):
            continue
        labels = metadata.get("labels") or {}
        candidate_pod = pod_by_app.get(name)
        if candidate_pod is None:
            continue
        pod_labels = (candidate_pod.get("metadata") or {}).get("labels") or {}
        container_port, container = _container_port(item, default_port)
        service = _service_for(services, pod_labels, container_port)
        if service is None:
            # No Service in front of it: reachable as a pod, not by name.
            service_name, port = "", container_port
        else:
            service_name, port = service
        node = str((item.get("spec") or {}).get("template", {}).get("spec", {}).get("nodeName") or "")
        workspace = _env_value(item, container, "OPENSHELL_WORKSPACE", "OPENSHELL_FLEET_WORKSPACE")
        candidates.append(
            Candidate(
                name=name,
                deployment=name,
                service=service_name,
                port=port,
                pod_selector=f"app={name}",
                container=container,
                owned=str(labels.get("managed-by") or "") == "trace-replay-experiment",
                node=node,
                workspace=workspace,
            )
        )
        if limit is not None and len(candidates) >= limit:
            break
    return candidates


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_port(port: int, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with contextlib.suppress(OSError):
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return True
        time.sleep(0.1)
    return False


@contextlib.contextmanager
def tunnel(cluster: Any, candidate: Candidate, *, timeout: float = 10.0) -> Iterator[str]:
    """A local base URL that reaches the agent, via `oc port-forward`."""
    target = f"svc/{candidate.service}" if candidate.service else f"pod/{candidate.deployment}"
    local = _free_port()
    process = subprocess.Popen(
        [
            "oc",
            "--kubeconfig",
            cluster.env.get("KUBECONFIG", ""),
            "-n",
            cluster.namespace,
            "port-forward",
            target,
            f"{local}:{candidate.port}",
        ]
        if cluster.env.get("KUBECONFIG")
        else [
            "oc",
            "-n",
            cluster.namespace,
            "port-forward",
            target,
            f"{local}:{candidate.port}",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        if not _wait_for_port(local, timeout):
            raise RuntimeError(
                f"cannot reach {target}:{candidate.port} through a port-forward"
            )
        yield f"http://127.0.0.1:{local}"
    finally:
        process.terminate()
        with contextlib.suppress(Exception):
            process.wait(timeout=5)


# Where each wrapper keeps the model base URL inside its own config file. Only a
# wrapper listed here can have its endpoint resolved from the cluster, because
# the run verifies (and, for its own fleets, rewrites) exactly this field.
MODEL_CONFIG_PATHS = {"openclaw": "models.providers.*.baseUrl"}
MODEL_CONFIG_KEY = "openclaw.json"
# Where this tool's own gateway image keeps the config it renders from the
# ConfigMap, used when a Deployment says nothing about its home directory.
DEFAULT_CONFIG_DIR = "/home/node/.openclaw"


def _openclaw_config(
    cluster: Any, namespace: str, deployment: str
) -> tuple[dict[str, Any], str, dict[str, Any]] | None:
    """The Deployment, the ConfigMap carrying its config, and that config.

    An agent's own config is the only place that knows both its gateway token
    and the model endpoint the run has to verify, so both are read from the
    same mounted file in one pass.
    """
    try:
        item = cluster.json(["-n", namespace, "get", "deploy", deployment, "-o", "json"])
    except Exception:
        return None
    spec = (((item or {}).get("spec") or {}).get("template") or {}).get("spec") or {}
    for volume in spec.get("volumes") or []:
        name = (volume.get("configMap") or {}).get("name")
        if not name:
            continue
        try:
            config = cluster.json(["-n", namespace, "get", "cm", name, "-o", "json"])
        except Exception:
            continue
        raw = (config.get("data") or {}).get(MODEL_CONFIG_KEY)
        if not raw:
            continue
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return item, str(name), parsed
    return None


def config_token(cluster: Any, namespace: str, deployment: str) -> tuple[str, str]:
    """The gateway token a Deployment's own config carries, and where it was found.

    An agent that answers 401 is alive but private; its ConfigMap is the only
    place that knows the credential, and reading it is still read-only.
    """
    found = _openclaw_config(cluster, namespace, deployment)
    if found is None:
        return "", ""
    _, configmap, parsed = found
    token = ((parsed.get("gateway") or {}).get("auth") or {}).get("token")
    return (str(token), configmap) if token else ("", "")


def _live_config_file(item: dict[str, Any], container: str) -> str:
    """Where the running gateway reads its rendered config.

    The ConfigMap is not the live file: this tool's manifests render it into the
    agent's config directory from an init container, so the path comes from the
    container's own environment and not from a volumeMount.
    """
    config_dir = _env_value(item, container, "OPENCLAW_CONFIG_DIR")
    if not config_dir:
        home = _env_value(item, container, "HOME")
        config_dir = f"{home.rstrip('/')}/.openclaw" if home else DEFAULT_CONFIG_DIR
    return f"{config_dir.rstrip('/')}/{MODEL_CONFIG_KEY}"


def model_endpoint_for(
    cluster: Any,
    namespace: str,
    deployment: str,
    container: str,
    harness: str | None,
) -> tuple[dict[str, str] | None, str]:
    """The `model_endpoint` fields a Deployment's own mount implies.

    Returns the fields and, when they cannot be resolved, the reason they cannot
    be: the console report shows that reason instead of a half-filled block.
    """
    found = _openclaw_config(cluster, namespace, deployment)
    if found is None:
        return None, f"no mounted ConfigMap carries {MODEL_CONFIG_KEY}"
    item, configmap, _ = found
    wrapper = str(harness or "").strip().lower()
    if wrapper in ("", "auto"):
        # Only an openclaw deployment mounts this file, so reading it is the
        # fingerprint that names the wrapper a probe would have found.
        wrapper = "openclaw"
    path = MODEL_CONFIG_PATHS.get(wrapper)
    if path is None:
        return None, f"wrapper {wrapper!r} keeps no model base URL the run can verify"
    return (
        {
            "configmap": configmap,
            "key": MODEL_CONFIG_KEY,
            "path": path,
            "live_file": _live_config_file(item, container),
        },
        "",
    )


def _cluster_for(profile: dict[str, Any], namespace: str) -> Any:
    """The read-only cluster handle discovery needs."""
    from .kubernetes import Cluster

    cluster = profile["cluster"]
    nodes = tuple(cluster["nodes"])
    return Cluster(
        kubeconfig=cluster.get("kubeconfig"),
        namespace=namespace,
        node=nodes[0],
        nodes=nodes,
        api_workers=2,
    )


def _apply_detection(
    entry: dict[str, Any],
    detection: Any,
    *,
    harness: str | None,
    model: str | None,
) -> None:
    entry["harness"] = harness if harness not in (None, "auto") else detection.harness
    entry["model"] = model or detection.model


def _require_identity(entry: dict[str, Any]) -> None:
    name = entry.get("name") or entry.get("deployment") or entry.get("endpoint")
    if not entry.get("model"):
        raise LaunchError(
            f"agent {name!r}: no model name; the endpoint served none, so declare "
            "fleet.discover.model (or the agent's own 'model' field)"
        )
    if entry.get("deployment"):
        if not entry.get("workspace"):
            raise LaunchError(
                f"agent {name!r}: no workspace; the Deployment declares no "
                "OPENSHELL_WORKSPACE, so declare this agent as a fleet.agents entry "
                "with its workspace instead of discovering it"
            )
        if not entry.get("token"):
            raise LaunchError(
                f"agent {name!r}: no token; the run cannot call an in-cluster agent "
                "without one. Declare fleet.discover.token, or give the agent a "
                "ConfigMap volume this tool knows how to read"
            )
    if str(entry.get("rebind") or "none") in ("restore", "keep") and not entry.get(
        "model_endpoint"
    ):
        raise LaunchError(
            f"agent {name!r}: rebind={entry['rebind']!r} needs a model_endpoint, and "
            "discovery could not resolve one from this Deployment's mounts; declare "
            "the agent and its model_endpoint in fleet.agents"
        )
    if not entry.get("harness"):
        raise LaunchError(
            f"agent {name!r}: no wrapper answered; declare fleet.discover.harness "
            f"as one of {', '.join(wrapper_names())}"
        )


def _report_extras(
    candidates: list[Candidate],
    *,
    cluster: Any,
    namespace: str,
    harness: str | None,
    model: str | None,
) -> list[str]:
    """Console notes naming every live agent the profile does not benchmark.

    An agent that `fleet.agents` does not name is left alone, but the run says
    it is there and prints the exact fields it would take to adopt it. The
    endpoint lives in a ConfigMap the Deployment already mounts, so the operator
    should not have to find the configmap, key and live file by hand.
    """
    if not candidates:
        return []
    notes = [
        f"{len(candidates)} agent(s) in {namespace} are not in fleet.agents: "
        + ", ".join(candidate.name for candidate in candidates)
    ]
    for candidate in candidates:
        endpoint, why = model_endpoint_for(
            cluster, namespace, candidate.deployment, candidate.container, harness
        )
        entry = candidate.attach_entry("restore" if candidate.owned else "none")
        if harness not in (None, "auto"):
            entry["harness"] = harness
        if model:
            entry["model"] = model
        if endpoint:
            entry["model_endpoint"] = endpoint
        token, source = config_token(cluster, namespace, candidate.deployment)
        caveats = []
        if endpoint is None:
            caveats.append(f"add model_endpoint by hand: {why}")
        if not entry.get("model"):
            caveats.append("add its served model")
        if not entry.get("harness"):
            caveats.append("add its wrapper (harness)")
        if token:
            caveats.append(f"add its token (in ConfigMap {source}) or a token_env")
        else:
            caveats.append("add its token or a token_env")
        if candidate.owned:
            caveats.append("benchmark-owned: rebind restore points it at this run's simulator")
        else:
            caveats.append(
                "not benchmark-owned: this run does not rewrite it, so it must "
                "already point at the run's simulator"
            )
        if not candidate.workspace:
            caveats.append("add its workspace")
        if not candidate.service:
            caveats.append("no Service reaches it")
        notes.append(
            f"{candidate.name}: paste into fleet.agents to benchmark it: "
            + json.dumps(entry)
            + " ("
            + "; ".join(caveats)
            + ")"
        )
    return notes


def resolve_fleet(
    profile: dict[str, Any], *, cluster: Any = None
) -> tuple[list[dict[str, Any]], list[str]]:
    """Attach entries for the profile's fleet: declared, discovered, or both.

    Returns the entries and one note per agent describing what answered, so a
    plan run can say what it found before anything is deployed.
    """
    fleet = profile["fleet"]
    entries = [dict(entry) for entry in fleet.get("agents") or []]
    notes: list[str] = []
    if fleet["mode"] != "discover":
        return entries, notes

    spec = fleet.get("discover") or {}
    namespace = str(spec.get("namespace") or profile["cluster"]["namespace"])
    if namespace != profile["cluster"]["namespace"]:
        raise LaunchError("fleet.discover.namespace must match cluster.namespace")
    probe = bool(spec.get("probe", True))
    harness = spec.get("harness")
    model = spec.get("model")
    token = spec.get("token")
    rebind = str(spec.get("rebind") or "none")
    default_port = (
        get_harness(str(harness)).default_port
        if harness not in (None, "auto")
        else 18790
    )
    declared = {
        str(entry[key])
        for entry in entries
        for key in ("name", "deployment")
        if entry.get(key)
    }

    if spec.get("name_prefix") or spec.get("label_selector") or not entries:
        cluster = cluster or _cluster_for(profile, namespace)
        candidates = list_candidates(
            cluster,
            namespace=namespace,
            name_prefix=spec.get("name_prefix"),
            label_selector=spec.get("label_selector"),
            limit=spec.get("limit"),
            default_port=default_port,
        )
        if not candidates:
            looked = ", ".join(
                part
                for part in (
                    f"prefix {spec['name_prefix']!r}" if spec.get("name_prefix") else "",
                    f"selector {spec['label_selector']!r}" if spec.get("label_selector") else "",
                )
                if part
            )
            raise LaunchError(
                f"no running agent in {namespace} matched {looked or 'any name'}; "
                "nothing to benchmark"
            )
        extras = [candidate for candidate in candidates if candidate.name not in declared]
        if entries:
            # The profile already names the agents it wants measured: anything
            # else that is alive is reported, not adopted, because booking a
            # trace slot for it would change what the run measures.
            notes.extend(
                _report_extras(
                    extras, cluster=cluster, namespace=namespace, harness=harness, model=model
                )
            )
            return entries, notes

        for candidate in extras:
            entry = candidate.attach_entry(rebind)
            # The token is needed whether or not the endpoint is probed: the
            # run itself has to authenticate against this agent.
            agent_token = token
            if not agent_token:
                agent_token, source = config_token(cluster, namespace, candidate.deployment)
                if agent_token:
                    notes.append(f"{candidate.name}: token from {source}")
            if agent_token:
                entry["token"] = agent_token
            if probe:
                with tunnel(cluster, candidate) as base_url:
                    detection = detect(base_url, token=agent_token)
                hint = token_hint(detection)
                notes.append(
                    f"{candidate.name}: {detection.describe()}"
                    + (f" — {hint}" if hint else "")
                )
                _apply_detection(entry, detection, harness=harness, model=model)
            elif harness not in (None, "auto"):
                entry["harness"] = harness
                entry["model"] = model
            # The run verifies every attached agent against the run's own
            # simulator, so an adopted agent needs the fields that say where its
            # live model configuration sits, not only the ones that reach it.
            endpoint, why = model_endpoint_for(
                cluster,
                namespace,
                candidate.deployment,
                candidate.container,
                entry.get("harness") or harness,
            )
            if endpoint:
                entry["model_endpoint"] = endpoint
                notes.append(
                    f"{candidate.name}: model_endpoint from ConfigMap {endpoint['configmap']}"
                )
            elif rebind in ("restore", "keep"):
                raise LaunchError(
                    f"agent {candidate.name!r}: rebind={rebind!r} needs a model_endpoint "
                    f"and discovery could not resolve one: {why}"
                )
            _require_identity(entry)
            entries.append(entry)

    return entries, notes
