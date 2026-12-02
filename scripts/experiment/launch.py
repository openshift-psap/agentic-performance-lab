"""Turn one profile file into one controller invocation.

`scripts/run.py` takes a single argument: the profile.  Everything the run
needs is stated in that file -- the cluster and its allowed nodes, the
OpenShell gateway and CLI version, the agent image, ownership, storage, mock
topology, the corpus, which traces to replay and how they split across agents,
the run directory, and whether the fleet already exists.  An operator edits
JSON instead of remembering flags.

    python3 scripts/run.py mixed-warm

Kept here rather than in `run.py` so the translation is testable without a
cluster: :func:`validate` resolves defaults and rejects anything it does not
understand, :func:`controller_argv` renders the controller's argument vector.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from .wrappers import wrapper_names

ROOT = Path(__file__).resolve().parents[2]
PROFILE_DIR = ROOT / "config" / "run-profiles"

SCHEMA = "trace-replay/profile/v2"

WORKLOAD_ALIASES = {
    "swe": "software_engineering_qa",
    "software": "software_engineering_qa",
    "software_engineering_qa": "software_engineering_qa",
    "pa": "personal_assistant",
    "personal": "personal_assistant",
    "personal_assistant": "personal_assistant",
    "research": "research_deep_search",
    "deep_search": "research_deep_search",
    "research_deep_search": "research_deep_search",
    "cust": "customer_support_ops",
    "customer": "customer_support_ops",
    "customer_support_ops": "customer_support_ops",
}

TOP_LEVEL_KEYS = {
    "schema",
    "description",
    "cluster",
    "openshell",
    "agent_image",
    "ownership",
    "storage",
    "mock",
    "run",
    "fleet",
    "arguments",
}
CLUSTER_KEYS = {"kubeconfig", "nodes", "namespace", "system_namespace", "kueue", "jaeger"}
KUEUE_KEYS = {"namespace", "webhook_service"}
OPENSHELL_KEYS = {
    "namespace",
    "gateway_endpoint",
    "gateway_name",
    "client_secret",
    "client_secret_namespace",
    "oidc_secret",
    "oidc_secret_namespace",
    "cli_version",
}
OWNERSHIP_KEYS = {"prefix", "strict", "namespaces", "external_sandbox_namespace"}
STORAGE_KEYS = {"class", "access_mode", "workspace_pvc", "allow_shared_pvc"}
MOCK_KEYS = {"topology", "ttft_ms", "itl_ms"}
RUN_KEYS = {"corpus", "traces", "sessions", "out", "warm_pool", "mode", "live"}
FLEET_KEYS = {
    "mode",
    "reuse",
    "reconcile_agents",
    "repair_backends",
    "agents",
    "discover",
}
DISCOVER_KEYS = {
    "namespace",
    "name_prefix",
    "label_selector",
    "limit",
    "probe",
    "harness",
    "model",
    "token",
    "rebind",
}

ACCESS_MODES = ("ReadWriteMany", "ReadWriteOnce")
RUN_MODES = ("execute", "plan")
FLEET_MODES = ("deploy", "agents", "discover")
MOCK_TOPOLOGIES = ("shared", "sidecar", "per_agent")


class LaunchError(Exception):
    """A profile that cannot be turned into a controller invocation."""


def _strip_comments(text: str) -> str:
    """Drop `//` and `/* */` comments, leaving strings untouched.

    A profile is read far more often than it is written, so it carries a note
    next to every field; JSON itself has no comment syntax.
    """
    out: list[str] = []
    index = 0
    length = len(text)
    in_string = False
    while index < length:
        char = text[index]
        if in_string:
            out.append(char)
            if char == "\\" and index + 1 < length:
                out.append(text[index + 1])
                index += 2
                continue
            if char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
            out.append(char)
            index += 1
            continue
        if text.startswith("//", index):
            newline = text.find("\n", index)
            if newline == -1:
                break
            index = newline
            continue
        if text.startswith("/*", index):
            end = text.find("*/", index + 2)
            if end == -1:
                raise LaunchError("unterminated comment")
            index = end + 2
            continue
        out.append(char)
        index += 1
    return "".join(out)


def profile_path(name: str) -> Path:
    """Resolve a profile name (or a path) to its file, rejecting traversal."""
    if "/" in name or name.endswith(".json"):
        for base in (Path.cwd(), ROOT):
            candidate = (base / name).expanduser()
            if candidate.exists():
                return candidate
        raise LaunchError(f"profile file not found: {name}")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", name):
        raise LaunchError(f"invalid profile name {name!r}")
    return PROFILE_DIR / f"{name}.json"


def available_profiles() -> str:
    """The profile names shipped in the repository, for error messages."""
    return ", ".join(sorted(item.stem for item in PROFILE_DIR.glob("*.json"))) or "none"


def _object(value: Any, path: str, allowed: set[str]) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise LaunchError(f"{path} must be a JSON object")
    unknown = set(value) - allowed
    if unknown:
        raise LaunchError(f"{path} has unknown keys: {', '.join(sorted(unknown))}")
    return value


def _required(value: Any, path: str) -> Any:
    if value is None or value == "" or value == [] or value == {}:
        raise LaunchError(f"{path} is required")
    return value


def _names(value: Any, path: str) -> list[str]:
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise LaunchError(f"{path} must be a list of non-empty names")
    return [item.strip() for item in value]


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise LaunchError(f"{path} must be true or false")
    return value


def _workload(name: str) -> str:
    workload = WORKLOAD_ALIASES.get(name.strip().lower())
    if workload is None:
        choices = ", ".join(sorted(WORKLOAD_ALIASES))
        raise LaunchError(f"unknown workload {name.strip()!r}; choose from {choices}")
    return workload


def _trace_allocation(value: Any) -> dict[str, int]:
    """`{"swe": 1, "pa": 1}` -> canonical workload counts, one trace each."""
    if not isinstance(value, dict) or not value:
        raise LaunchError("run.traces must be an object of workload: agent count")
    traces: dict[str, int] = {}
    for raw_name, raw_count in value.items():
        workload = _workload(str(raw_name))
        if isinstance(raw_count, bool) or not isinstance(raw_count, int):
            raise LaunchError(f"run.traces.{raw_name} must be a whole number")
        if raw_count < 1:
            raise LaunchError(f"run.traces.{raw_name} must be at least 1")
        traces[workload] = traces.get(workload, 0) + raw_count
    return traces


def _sessions(corpus_path: Path, session_ids: list[str]) -> dict[str, int]:
    """Workload counts for hand-picked sessions, read from the corpus."""
    try:
        payload = json.loads(corpus_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise LaunchError(f"corpus not found: {corpus_path}") from exc
    except json.JSONDecodeError as exc:
        raise LaunchError(f"corpus is not valid JSON: {corpus_path}: {exc}") from exc
    sessions = payload.get("sessions") if isinstance(payload, dict) else None
    if not isinstance(sessions, list):
        raise LaunchError(f"corpus has no sessions list: {corpus_path}")
    workload_by_id = {}
    for session in sessions:
        session_id = str(session.get("session_id"))
        if session_id in workload_by_id and session_id in session_ids:
            raise LaunchError(f"session ID appears more than once in corpus: {session_id}")
        workload_by_id[session_id] = session.get("workload")
    missing = [session_id for session_id in session_ids if session_id not in workload_by_id]
    if missing:
        raise LaunchError(f"session not in corpus: {', '.join(missing)}")
    counts: dict[str, int] = {}
    for session_id in session_ids:
        workload = workload_by_id[session_id]
        if not workload:
            raise LaunchError(f"session {session_id} has no workload in the corpus")
        counts[str(workload)] = counts.get(str(workload), 0) + 1
    return counts


def resolve_path(value: str | None) -> Path | None:
    """Resolve a profile path against the repository root, not the caller's cwd."""
    if not value:
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else (ROOT / path)


def default_out_dir(stamp: str | None = None) -> Path:
    """A fresh run directory for today, e.g. results/run-20261129-142001."""
    moment = stamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    return ROOT / "results" / f"run-{moment}"


def validate(payload: Any) -> dict[str, Any]:
    """Validate one profile document and return it with defaults resolved."""
    profile = _object(payload, "profile", TOP_LEVEL_KEYS)
    if profile.get("schema") != SCHEMA:
        raise LaunchError(f"profile.schema must be {SCHEMA!r}")

    cluster = _object(profile.get("cluster"), "cluster", CLUSTER_KEYS)
    cluster["nodes"] = _names(
        _required(cluster.get("nodes"), "cluster.nodes"), "cluster.nodes"
    )
    _required(cluster.get("namespace"), "cluster.namespace")
    cluster.setdefault("system_namespace", cluster["namespace"])
    kueue = _object(cluster.get("kueue"), "cluster.kueue", KUEUE_KEYS)
    if kueue:
        cluster["kueue"] = kueue

    openshell = _object(profile.get("openshell"), "openshell", OPENSHELL_KEYS)
    for key in ("namespace", "gateway_endpoint", "client_secret"):
        _required(openshell.get(key), f"openshell.{key}")
    for key in ("oidc_secret", "oidc_secret_namespace"):
        if openshell.get(key) is not None and (
            not isinstance(openshell[key], str) or not openshell[key].strip()
        ):
            raise LaunchError(f"openshell.{key} must be a non-empty string")
    if openshell.get("oidc_secret_namespace") and not openshell.get("oidc_secret"):
        raise LaunchError("openshell.oidc_secret_namespace requires openshell.oidc_secret")

    _required(profile.get("agent_image"), "agent_image")

    ownership = _object(profile.get("ownership"), "ownership", OWNERSHIP_KEYS)
    prefix = _required(ownership.get("prefix"), "ownership.prefix")
    if not isinstance(prefix, str) or not prefix.strip():
        raise LaunchError("ownership.prefix must be a non-empty string")
    ownership["prefix"] = prefix.strip()
    ownership["namespaces"] = _names(
        _required(ownership.get("namespaces"), "ownership.namespaces"),
        "ownership.namespaces",
    )
    ownership["strict"] = _boolean(ownership.get("strict", True), "ownership.strict")
    ownership.setdefault("external_sandbox_namespace", openshell["namespace"])

    storage = _object(profile.get("storage"), "storage", STORAGE_KEYS)
    access_mode = storage.get("access_mode", "ReadWriteMany")
    if access_mode not in ACCESS_MODES:
        raise LaunchError(f"storage.access_mode must be one of {', '.join(ACCESS_MODES)}")
    storage["access_mode"] = access_mode
    storage.setdefault("class", "")
    storage["allow_shared_pvc"] = _boolean(
        storage.get("allow_shared_pvc", False), "storage.allow_shared_pvc"
    )

    mock = _object(profile.get("mock"), "mock", MOCK_KEYS)
    mock.setdefault("topology", "shared")
    if mock["topology"] not in MOCK_TOPOLOGIES:
        raise LaunchError(f"mock.topology must be one of {', '.join(MOCK_TOPOLOGIES)}")
    for key in ("ttft_ms", "itl_ms"):
        value = mock.get(key)
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise LaunchError(f"mock.{key} must be a finite non-negative number in milliseconds")
    if (mock.get("ttft_ms") is None) != (mock.get("itl_ms") is None):
        raise LaunchError("mock.ttft_ms and mock.itl_ms must be provided together")

    run = _object(_required(profile.get("run"), "run"), "run", RUN_KEYS)
    corpus = resolve_path(_required(run.get("corpus"), "run.corpus"))
    declared_out = run.get("out")
    mode = run.get("mode", "execute")
    if mode not in RUN_MODES:
        raise LaunchError(f"run.mode must be one of {', '.join(RUN_MODES)}")
    run["mode"] = mode
    run["live"] = _boolean(run.get("live", True), "run.live")
    if run.get("traces") is not None and run.get("sessions") is not None:
        raise LaunchError("run.traces and run.sessions are mutually exclusive")
    if run.get("sessions") is not None:
        session_ids = _names(_required(run["sessions"], "run.sessions"), "run.sessions")
        if len(set(session_ids)) != len(session_ids):
            raise LaunchError("run.sessions must not contain duplicate IDs")
        if any("," in session_id for session_id in session_ids):
            raise LaunchError("run.sessions IDs must not contain commas")
        run["sessions"] = session_ids
        run["traces"] = _sessions(corpus, session_ids)
    else:
        run["traces"] = _trace_allocation(_required(run.get("traces"), "run.traces"))
    run["corpus"] = str(corpus)
    run["out"] = str(resolve_path(run.get("out")) or default_out_dir())
    warm_pool = run.get("warm_pool")
    if warm_pool is not None:
        if isinstance(warm_pool, bool) or not isinstance(warm_pool, int) or warm_pool < 0:
            raise LaunchError("run.warm_pool must be zero or a positive whole number")

    fleet = _object(profile.get("fleet"), "fleet", FLEET_KEYS)
    fleet_mode = fleet.get("mode", "deploy")
    if fleet_mode not in FLEET_MODES:
        raise LaunchError(f"fleet.mode must be one of {', '.join(FLEET_MODES)}")
    fleet["mode"] = fleet_mode
    fleet["reconcile_agents"] = _boolean(
        fleet.get("reconcile_agents", True), "fleet.reconcile_agents"
    )
    fleet["repair_backends"] = _boolean(
        fleet.get("repair_backends", False), "fleet.repair_backends"
    )
    fleet["reuse"] = _boolean(fleet.get("reuse", False), "fleet.reuse")
    if fleet["reuse"] and fleet_mode != "deploy":
        raise LaunchError(
            "fleet.reuse continues a fleet this tool deployed, so it only "
            "applies when fleet.mode is 'deploy'"
        )
    if fleet["reuse"] and not declared_out:
        raise LaunchError("run.out is required when fleet.reuse is true")
    entries = fleet.get("agents")
    if entries is not None:
        if fleet_mode not in ("agents", "discover"):
            raise LaunchError(
                "fleet.agents is only meaningful when fleet.mode is 'agents' or 'discover'"
            )
        if not isinstance(entries, list) or not entries:
            raise LaunchError(f"fleet.agents must be a non-empty list in {fleet_mode} mode")
        if not all(isinstance(entry, dict) for entry in entries):
            raise LaunchError("fleet.agents entries must be JSON objects")
        if any(not entry.get("deployment") or entry.get("endpoint") for entry in entries):
            raise LaunchError("fleet.agents entries require a Deployment and use its in-cluster Service")
    elif fleet_mode == "agents":
        raise LaunchError("fleet.agents must be a non-empty list in agents mode")

    discover = _object(fleet.get("discover"), "fleet.discover", DISCOVER_KEYS)
    if discover:
        limit = discover.get("limit")
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit < 1
        ):
            raise LaunchError("fleet.discover.limit must be a positive whole number")
        discover["probe"] = _boolean(discover.get("probe", True), "fleet.discover.probe")
        for key in ("harness", "model", "token", "name_prefix", "label_selector", "namespace"):
            if discover.get(key) is not None and not isinstance(discover[key], str):
                raise LaunchError(f"fleet.discover.{key} must be a string")
        discover["rebind"] = str(discover.get("rebind") or "none")
        if discover["rebind"] not in ("none", "restore"):
            raise LaunchError("fleet.discover.rebind must be 'none' or 'restore'")
        if discover.get("harness") not in (None, "auto") and discover["harness"] not in wrapper_names():
            raise LaunchError(
                f"fleet.discover.harness must be 'auto' or one of {', '.join(wrapper_names())}"
            )
        fleet["discover"] = discover
    if fleet_mode == "discover" and not discover and not entries:
        raise LaunchError(
            "fleet.mode 'discover' needs a fleet.discover block (where to look) "
            "or fleet.agents (what to adopt)"
        )

    arguments = profile.get("arguments") or {}
    if not isinstance(arguments, dict):
        raise LaunchError("arguments must be a JSON object of controller flags")
    for flag, value in arguments.items():
        if not flag.startswith("--"):
            raise LaunchError(f"arguments keys must be controller flags, got {flag!r}")
        if not isinstance(value, (str, int, float, bool)) and value is not None:
            raise LaunchError(f"arguments.{flag} must be a string, number or boolean")
    if run.get("sessions"):
        conflicts = [flag for flag in ("--session-id", "--session-ids", "--max-traces", "--require-traces")
                     if flag in arguments]
        if conflicts:
            raise LaunchError("run.sessions cannot be combined with arguments: " + ", ".join(conflicts))
    profile.update(
        cluster=cluster,
        openshell=openshell,
        ownership=ownership,
        storage=storage,
        mock=mock,
        run=run,
        fleet=fleet,
        arguments=arguments,
    )
    return profile


def load_profile(name: str) -> dict[str, Any]:
    """Read and validate one profile by name or path."""
    path = profile_path(name)
    try:
        payload = json.loads(_strip_comments(path.read_text(encoding="utf-8")))
    except FileNotFoundError as exc:
        raise LaunchError(
            f"unknown profile {name!r} ({path}); available: {available_profiles()}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise LaunchError(f"profile {name!r} is not valid JSON: {exc}") from exc
    try:
        return validate(payload)
    except LaunchError as exc:
        raise LaunchError(f"profile {path.name}: {exc}") from exc


def environment(profile: dict[str, Any]) -> dict[str, str]:
    """The environment a profile implies, in the names the controller reads."""
    cluster = profile["cluster"]
    openshell = profile["openshell"]
    ownership = profile["ownership"]
    storage = profile["storage"]
    nodes = cluster["nodes"]
    values = {
        "TRACE_REPLAY_RESOURCE_PREFIX": ownership["prefix"],
        "TRACE_REPLAY_STRICT_OWNERSHIP": "1" if ownership["strict"] else "0",
        "TRACE_REPLAY_ALLOWED_NODES": ",".join(nodes),
        "TRACE_REPLAY_OWNED_NAMESPACES": ",".join(ownership["namespaces"]),
        "TRACE_REPLAY_OPENCLAW_IMAGE": profile["agent_image"],
        "TRACE_REPLAY_MOCK_TOPOLOGY": profile["mock"]["topology"],
        "TRACE_REPLAY_WORKSPACE_ACCESS_MODE": storage["access_mode"],
    }
    if len(nodes) == 1:
        # Strict ownership checks this singular form against the target node.
        values["TRACE_REPLAY_ALLOWED_NODE"] = nodes[0]
    if cluster.get("kubeconfig"):
        values["KUBECONFIG"] = str(cluster["kubeconfig"])
    if ownership.get("external_sandbox_namespace"):
        values["TRACE_REPLAY_EXTERNAL_SANDBOX_NAMESPACE"] = str(
            ownership["external_sandbox_namespace"]
        )
    if openshell.get("cli_version"):
        values["TRACE_REPLAY_OPENSHELL_CLI_VERSION"] = str(openshell["cli_version"])
    if openshell.get("gateway_name"):
        values["TRACE_REPLAY_OPENSHELL_GATEWAY_NAME"] = str(openshell["gateway_name"])
    if cluster.get("kueue", {}).get("namespace"):
        values["TRACE_REPLAY_KUEUE_NAMESPACE"] = str(cluster["kueue"]["namespace"])
    if storage.get("class"):
        values["TRACE_REPLAY_WORKSPACE_STORAGE_CLASS"] = str(storage["class"])
    if storage.get("workspace_pvc"):
        values["TRACE_REPLAY_WORKSPACE_PVC"] = str(storage["workspace_pvc"])
    if storage["allow_shared_pvc"]:
        values["TRACE_REPLAY_ALLOW_SHARED_WORKSPACE_PVC"] = "1"
    return values


def apply_environment(profile: dict[str, Any], environ: dict[str, str]) -> list[str]:
    """Apply profile defaults in place; the caller's environment wins.

    Returns the names left untouched because the environment already carried a
    value, so the command can say which profile entries were ignored.
    """
    ignored: list[str] = []
    for name, value in environment(profile).items():
        if name in environ:
            ignored.append(name)
        else:
            environ[name] = value
    return ignored


def render_flags(flags: dict[str, Any]) -> list[str]:
    """Render controller flags, skipping false and empty values."""
    argv: list[str] = []
    for flag, value in flags.items():
        if value is True:
            argv.append(flag)
        elif value is None or value is False or value == "":
            continue
        else:
            argv.extend([flag, str(value)])
    return argv


def controller_argv(profile: dict[str, Any]) -> list[str]:
    """Translate profile settings into controller flags."""
    cluster = profile["cluster"]
    openshell = profile["openshell"]
    storage = profile["storage"]
    run = profile["run"]
    fleet = profile["fleet"]
    nodes = cluster["nodes"]
    traces = run["traces"]
    mock = profile["mock"]
    total = sum(traces.values())

    flags: dict[str, Any] = {
        "--nodes": ",".join(nodes),
        "--namespace": cluster["namespace"],
        "--system-namespace": cluster["system_namespace"],
        "--openshell-namespace": openshell["namespace"],
        "--openshell-gateway-endpoint": openshell["gateway_endpoint"],
        "--openshell-client-secret": openshell["client_secret"],
        "--workspace-access-mode": storage["access_mode"],
        "--corpus": run["corpus"],
        "--out": run["out"],
        "--workload-plan": ",".join(f"{workload}={count}" for workload, count in traces.items()),
    }
    if run.get("sessions"):
        flags["--session-ids"] = ",".join(run["sessions"])
        flags["--require-traces"] = len(run["sessions"])
    if cluster.get("jaeger"):
        flags["--jaeger"] = cluster["jaeger"]
    kueue = cluster.get("kueue") or {}
    if kueue.get("webhook_service"):
        flags["--kueue-webhook-service"] = kueue["webhook_service"]
    if openshell.get("client_secret_namespace"):
        flags["--openshell-client-secret-namespace"] = openshell["client_secret_namespace"]
    if openshell.get("oidc_secret"):
        flags["--openshell-oidc-secret"] = openshell["oidc_secret"]
    if openshell.get("oidc_secret_namespace"):
        flags["--openshell-oidc-secret-namespace"] = openshell["oidc_secret_namespace"]
    if mock.get("ttft_ms") is not None:
        flags["--simulated-ttft"] = mock["ttft_ms"]
        flags["--simulated-itl"] = mock["itl_ms"]
    if storage.get("class"):
        flags["--workspace-storage-class"] = storage["class"]
    if storage.get("workspace_pvc"):
        flags["--workspace-pvc"] = storage["workspace_pvc"]
    if storage["allow_shared_pvc"]:
        flags["--allow-shared-workspace-pvc"] = True

    attach = fleet["mode"] in ("agents", "discover")
    if not attach:
        # One trace per agent slot, so the trace map is also the agent split.
        flags["--agents"] = total
        warm_pool = run.get("warm_pool")
        flags["--warm-pool-size"] = total if warm_pool is None else warm_pool
    if fleet["reuse"]:
        flags["--resume-existing-run"] = True
        if not fleet["reconcile_agents"]:
            flags["--skip-resume-agent-reconcile"] = True
        if fleet["repair_backends"]:
            flags["--repair-backends"] = True
    # The escape hatch wins over everything derived above.
    flags.update(profile["arguments"])
    flags["--plan" if run["mode"] == "plan" else "--execute"] = True
    return render_flags(flags)


def trace_total(profile: dict[str, Any]) -> int:
    """Traces in the plan; also the number of agent slots that run them."""
    return sum(profile["run"]["traces"].values())
