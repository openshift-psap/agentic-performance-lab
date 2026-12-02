"""Experiment lifecycle: preflight, deployment, execution, and reporting."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from trace_replay_sim.backend_registry import (
    BackendConfigurationError,
    load_backends,
    parse_workload_plan,
    resolve_backends as address_backends,
    validate_backends,
)
from trace_replay_sim.mock_plan import MockPlan, mock_topology
from trace_replay_sim.swe_manifest import (
    SweManifestError,
    load_swe_manifest,
)

from .agent_manager import (
    _ensure_openshell_client_secret,
    ensure_driver_config,
    ensure_mock_llm_config,
)
from .attach import (
    AttachedAgent,
    AttachError,
    model_endpoint_lease,
    resolve_attached_agents,
    validate_agent_credentials,
)
from .attached_swe_prepare import initialize_attached_swe
from .config import (
    LOG,
    OWNED_NAMESPACES,
    RESOURCE_PREFIX,
    ROOT,
    STRICT_OWNERSHIP,
    ConfigError,
    log_phase,
    run_hash_for,
    safe_name,
)
from .kubernetes import (
    Cluster,
    _choose_safe_auxiliary_node,
    _preflight_pod_capacity,
)
from .metrics import (
    JaegerPortForward,
    _start_shared_gateway_sampler,
    _stop_cgroup_samplers,
)
from .progress import RunObserver, plural
from .sandbox_manager import (
    ensure_workload_backends,
    prewarm_pool_sandboxes,
    prewarm_swe_sandboxes,
    stage_swe_repositories,
)
from .storage_provisioning import provision_storage
from .trace_dispatcher import TraceDispatcher


from .fleet_deployment import deploy_fleet, resume_layout
from .preparation_check import REMEDY, swe_preparation_problems
from .preflight_phase import (
    appworld_tool_endpoint,
    capacity_preflight,
    cluster_preflight,
    reconcile_appworld_data,
    reserve_backends,
    resolve_backends,
    verify_backends,
)
from .queue_preparation import prepare_queue
from .run_reporting import (
    has_measured_traces,
    write_deployment_plan,
    write_experiment_json,
    write_plan,
)
from .run_state import (
    Experiment,
    Fleet,
    RunIdentity,
    Storage,
    Targets,
    Workloads,
)


def run(args: argparse.Namespace, observer: RunObserver | None = None) -> int:
    """Execute one controller run."""
    observer = observer or RunObserver()
    if args.execute and not args.backends_only:
        _acquire_controller_lock(args)
    cluster = Cluster(
        args.kubeconfig,
        args.namespace,
        args.target_nodes[0],
        args.target_nodes,
        args.cluster_api_workers,
    )
    workloads = _select_workloads(args)
    targets = Targets(args.target_nodes, args.workspace_pvcs)
    if args.backends_only:
        return _run_backends_only(args, cluster, workloads, targets)
    experiment = prepare_queue(args, workloads)
    observer.phase(
        "queue",
        f"{plural(len(experiment.queue), 'trace')} · {plural(args.agents, 'agent')}",
    )
    attached_agents = list(getattr(args, "attached_agents", ()) or ())
    if attached_agents and experiment.swe_tasks_by_agent and args.retries:
        raise ConfigError("attached SWE needs a clean prepared workspace per attempt; use --retries 0")
    if args.plan:
        return write_plan(args, workloads, experiment)
    try:
        validate_agent_credentials(cluster, attached_agents)
    except AttachError as exc:
        raise ConfigError(str(exc)) from exc
    resume = None if attached_agents else resume_layout(args, cluster, experiment)
    if not attached_agents:
        observer.phase("preflight", "cluster capacity")
        capacity_preflight(args, cluster, resume)
    identity = _run_identity(args, cluster)
    appworld_endpoint = appworld_tool_endpoint(args, workloads)
    repair_backends = bool(getattr(args, "repair_backends", False))
    if resume is not None and not repair_backends:
        repair_backends = not has_measured_traces(args.out)
    appworld_data_pvc: str | None = None
    if not attached_agents and workloads.appworld_selected and (
        not args.resume_existing_run or repair_backends
    ):
        appworld_data_pvc = reconcile_appworld_data(args, cluster, workloads, targets)
    if attached_agents:
        verify_backends(cluster, workloads, restart_unhealthy=args.repair_backends)
        try:
            attached_agents = resolve_attached_agents(cluster, attached_agents)
        except AttachError as exc:
            raise ConfigError(str(exc)) from exc
        agent_nodes = [agent.node for agent in attached_agents]
        log_phase(
            f"attach: verified {len(attached_agents)} running agent(s); "
            "the controller will not deploy an agent or a sandbox"
        )
        bindings = [
            (agent.name, agent.workspace, agent.node) for agent in attached_agents
        ]
        backend_endpoints = resolve_backends(args, cluster, workloads, experiment)
        try:
            initialize_attached_swe(
                cluster, experiment, attached_agents, args.openshell_namespace, args.out
            )
        except AttachError as exc:
            raise ConfigError(str(exc)) from exc
        problems = swe_preparation_problems(
            cluster, experiment, bindings, args.openshell_namespace,
            attached=attached_agents, backend_endpoints=backend_endpoints,
        )
        if problems:
            raise ConfigError(
                "the attached fleet cannot run this queue:\n  "
                + "\n  ".join(problems)
                + "\n"
                + REMEDY
            )
        log_phase("attach: every agent that gets a trace is ready for it")
    else:
        agent_nodes = reserve_backends(
            args,
            cluster,
            workloads,
            experiment,
            identity,
            resume,
            appworld_data_pvc,
            repair_backends,
        )
        backend_endpoints = resolve_backends(args, cluster, workloads, experiment)
    if workloads.appworld_selected:
        appworld_endpoint = backend_endpoints["personal_assistant"] + "/execute"
    if not attached_agents:
        node_groups = write_deployment_plan(
            args,
            workloads.allocation,
            experiment.swe_task_images_by_agent,
            len(experiment.queue),
            agent_nodes,
        )
    mock = ensure_mock_llm_config(
        cluster,
        experiment.runtime_corpus,
        args.system_namespace,
        identity.run_stem,
        args.agents,
        _mock_topology(bool(attached_agents)),
        simulated_ttft_ms=args.simulated_ttft,
        simulated_itl_ms=args.simulated_itl,
    )
    ensure_driver_config(cluster)
    if attached_agents:
        fleet = _attached_fleet(attached_agents, mock)
        with ExitStack() as stack:
            for index, agent in enumerate(fleet.attached, start=1):
                stack.enter_context(
                    model_endpoint_lease(cluster, agent, mock.endpoint(index))
                )
            _execute(args, cluster, workloads, experiment, None, fleet, identity, observer)
    else:
        client_secret = _ensure_openshell_client_secret(
            cluster,
            args.openshell_client_secret_namespace or args.openshell_namespace,
            args.openshell_client_secret,
            f"{RESOURCE_PREFIX}-openshell-client-tls-{identity.run_hash}",
            oidc_secret=args.openshell_oidc_secret,
            oidc_namespace=args.openshell_oidc_secret_namespace or cluster.namespace,
        )
        storage = provision_storage(args, cluster, targets, identity, node_groups)
        internal_endpoints = [
            backend_endpoints[workload] for workload in workloads.allocation
        ]
        observer.phase("deploy", plural(args.agents, "agent"))
        fleet = deploy_fleet(
            args,
            cluster,
            workloads,
            experiment,
            storage,
            mock,
            identity,
            agent_nodes,
            resume,
            internal_endpoints,
            appworld_endpoint,
            client_secret,
        )
        _stage_swe(args, cluster, experiment, storage, identity, fleet)
        problems = swe_preparation_problems(
            cluster, experiment, fleet.agent_bindings, args.openshell_namespace
        )
        if problems:
            raise RuntimeError(
                "SWE staging finished but the fleet is still not ready:\n  "
                + "\n  ".join(problems)
            )
        log_phase("swe: every agent that gets a trace is ready for it")
        observer.phase("warm pool", plural(args.warm_pool_size, "slot"))
        fleet = _prewarm_pool(args, cluster, experiment, storage, identity, fleet)
        if args.deployment_only:
            log_phase(
                "deployment-only: agents and workspace wiring are ready; trace Jobs were not created"
            )
            return 0
        _execute(args, cluster, workloads, experiment, storage, fleet, identity, observer)
    write_experiment_json(args, experiment, fleet, agent_nodes)
    observer.phase("analyze")
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/analyze_multi_agent_results.py"),
            "--experiment",
            str(args.out),
        ],
        check=True,
    )
    log_phase(f"complete: results in {args.out}")
    observer.phase("complete", str(args.out))
    return 0


def _acquire_controller_lock(args: argparse.Namespace) -> None:
    """Refuse to run two controllers against the same fleet."""
    lock_identity = args.reuse_existing_agent_prefix or str(args.out.resolve())
    lock_hash = hashlib.sha256(lock_identity.encode("utf-8")).hexdigest()[:16]
    lock_path = Path("/tmp") / f"trace-replay-controller-{lock_hash}.lock"
    handle = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.seek(0)
        owner = handle.read().strip() or "unknown"
        raise ConfigError(
            f"another controller already owns fleet {lock_identity!r} (lock owner {owner})"
        ) from None
    handle.seek(0)
    handle.truncate()
    handle.write(f"pid={os.getpid()} out={args.out}\n")
    handle.flush()


def _select_workloads(args: argparse.Namespace) -> Workloads:
    """Resolve the workload allocation and its backend definitions."""
    try:
        allocation = (
            {"personal_assistant": args.agents}
            if args.appworld and not args.workload_plan
            else parse_workload_plan(
                args.workload_plan, args.agents, args.traces_per_workload
            )
        )
        backends = address_backends(
            load_backends(args.backend_manifest),
            prefix=RESOURCE_PREFIX,
            namespace=args.system_namespace,
        )
        validate_backends(backends, list(allocation))
        if STRICT_OWNERSHIP:
            owned_prefix = f"{RESOURCE_PREFIX}-"
            for workload in allocation:
                spec = backends[workload]
                if (
                    spec.namespace not in OWNED_NAMESPACES
                    or not spec.name.startswith(owned_prefix)
                    or not spec.service.startswith(owned_prefix)
                ):
                    raise ConfigError(
                        f"strict ownership refuses backend {workload}: {spec.namespace}/{spec.name}"
                    )
            # Staging writes a run-owned PVC. Refuse an explicit unprefixed
            # claim here, where the flag can still be changed, instead of at
            # the first apply. --skip-appworld-staging only reads a
            # pre-populated claim, so that mode may name a customer-owned one.
            if (
                "personal_assistant" in allocation
                and backends["personal_assistant"].benchmark == "appworld"
                and not getattr(args, "skip_appworld_staging", False)
            ):
                appworld_pvc = str(getattr(args, "appworld_data_pvc", "") or "")
                if appworld_pvc and not appworld_pvc.startswith(owned_prefix):
                    raise ConfigError(
                        "strict ownership refuses the AppWorld data PVC "
                        f"{appworld_pvc}: leave --appworld-data-pvc unset to use "
                        f"{RESOURCE_PREFIX}-appworld-data, or reuse a pre-populated "
                        "claim with --skip-appworld-staging"
                    )
        swe_manifest = (
            load_swe_manifest(args.swe_task_manifest)
            if allocation.get("software_engineering_qa", 0) > 0
            else {}
        )
    except (
        BackendConfigurationError,
        SweManifestError,
        OSError,
        json.JSONDecodeError,
    ) as exc:
        raise ConfigError(str(exc)) from exc
    return Workloads(allocation, backends, swe_manifest)


def _run_backends_only(
    args: argparse.Namespace, cluster: Cluster, workloads: Workloads, targets: Targets
) -> int:
    """Deploy and health-check the selected workload backends, then stop."""
    cluster_preflight(args, cluster)
    appworld_data_pvc: str | None = None
    if workloads.appworld_selected:
        appworld_data_pvc = reconcile_appworld_data(args, cluster, workloads, targets)
    ensure_workload_backends(
        cluster,
        workloads.backends,
        workloads.allocation,
        "backends-only",
        appworld_task_map=args.appworld_task_map
        if workloads.appworld_selected
        else None,
        appworld_data_pvc=appworld_data_pvc,
    )
    log_phase(
        "backend gate: all selected workload backends are ready; no agents or sandboxes were created"
    )
    return 0


def _run_identity(args: argparse.Namespace, cluster: Cluster) -> RunIdentity:
    """Derive run-scoped names and pick the node for temporary Jobs."""
    # Temporary staging/trace-driver Jobs do not mount the agent's RWO
    # workspace. Keep them on one healthy approved node so a disk-pressure
    # taint on the agent's node cannot strand the whole run, while the agents
    # and their sandboxes remain on their original nodes.
    auxiliary_job_node = _choose_safe_auxiliary_node(cluster, args.target_nodes)
    log_phase(
        f"temporary experiment Jobs will use healthy approved node {auxiliary_job_node}"
    )
    run_hash = run_hash_for(args.out)
    run_stem = (
        f"{safe_name(args.out.name)[:24].rstrip('-')}-{run_hash}" or f"run-{run_hash}"
    )
    return RunIdentity(
        run_hash=run_hash,
        run_stem=run_stem,
        backend_run_id=run_stem[:30],
        auxiliary_job_node=auxiliary_job_node,
    )


def _mock_topology(attached: bool) -> str:
    """Select a mock placement; attached agents default to one shared mock."""
    if attached and not os.environ.get("TRACE_REPLAY_MOCK_TOPOLOGY", "").strip():
        return "shared"
    return mock_topology()


def _attached_fleet(agents: list[AttachedAgent], mock: MockPlan) -> Fleet:
    """Describe an attached fleet in the shape the dispatcher expects."""
    return Fleet(
        agent_nodes=[agent.node for agent in agents],
        agent_bindings=[(agent.name, agent.workspace, agent.node) for agent in agents],
        mock=mock,
        warm_pool_size=0,
        warm_slots_by_node={},
        attached=agents,
    )


def _stage_swe(
    args: argparse.Namespace,
    cluster: Cluster,
    experiment: Experiment,
    storage: Storage,
    identity: RunIdentity,
    fleet: Fleet,
) -> None:
    """Create SWE sandboxes and copy pinned repositories onto their workspaces."""
    # OpenShell workspace creation initializes the per-workspace subpaths and
    # can clear files written before the workspace exists. Stage SWE
    # repositories only after all agent workspaces have been created and
    # reconciled. The sandbox-specific staging gate must still verify the
    # repository after OpenShell creates the actual sandbox; the PVC-level
    # staging below is only the first half of that handshake.
    # A sandbox also initializes its workspace at first use. Create the
    # agent-scoped SWE sandboxes through the real OpenClaw deployment before
    # staging, so OpenShell cannot clear a repository after it is copied.
    prewarm_swe_sandboxes(
        cluster,
        experiment.swe_items_by_agent,
        fleet.agent_bindings,
        args.out,
        args.system_namespace,
        identity.run_hash,
        args.allow_cross_node,
        workspace_pvcs=storage.pvcs_by_node,
        placement_node=identity.auxiliary_job_node,
        openshell_ns=args.openshell_namespace,
    )
    stage_swe_repositories(
        cluster,
        args.openshell_namespace,
        identity.run_hash,
        experiment.swe_tasks_by_agent,
        storage.workspace_names,
        fleet.agent_nodes,
        storage.pvcs_by_node,
        staging_node=identity.auxiliary_job_node,
        checkpoint_dir=args.out,
        scripts_by_agent=experiment.swe_script_dirs_by_agent,
    )
    # Repository staging already verified every commit directly on the exact
    # PVC subpath mounted by its OpenShell workspace. The synthetic prewarm
    # sandboxes exit after initialization, so requiring those pods to remain
    # Running here would turn a successful PVC handoff into a false timeout.
    if experiment.swe_tasks_by_agent:
        log_phase(
            "SWE backend: PVC repository handoff verified; skipping exited prewarm-pod liveness check"
        )


def _prewarm_pool(
    args: argparse.Namespace,
    cluster: Cluster,
    experiment: Experiment,
    storage: Storage,
    identity: RunIdentity,
    fleet: Fleet,
) -> Fleet:
    """Admit the warm-pool sandboxes and record the pool layout."""
    if args.resume_existing_run:
        # Existing agent pods are already counted as active. Before creating
        # trace Jobs and OpenShell sandboxes, reserve the two additional pods
        # required per agent and validate each node independently.
        trace_capacity_by_node: dict[str, int] = {}
        for _, _, node in fleet.agent_bindings:
            trace_capacity_by_node[node] = trace_capacity_by_node.get(node, 0) + 2
        _preflight_pod_capacity(
            cluster, [], additional_pods_by_node=trace_capacity_by_node
        )
    warm_pool_size = min(args.warm_pool_size, len(fleet.agent_bindings))
    pool_items_by_agent: dict[int, dict[str, Any]] = {}
    for position, item in enumerate(experiment.queue):
        binding_index = (
            (args.selected_agent_indices[position] - 1)
            if args.selected_agent_indices
            else ((position + args.agent_offset) % len(fleet.agent_bindings))
        )
        if binding_index < warm_pool_size:
            pool_items_by_agent[binding_index] = item
    prewarm_pool_sandboxes(
        cluster,
        pool_items_by_agent,
        fleet.agent_bindings,
        args.out,
        args.system_namespace,
        identity.run_hash,
        args.allow_cross_node,
        workspace_pvcs=storage.pvcs_by_node,
        placement_node=identity.auxiliary_job_node,
        openshell_ns=args.openshell_namespace,
    )
    warm_slots_by_node: dict[str, list[int]] = {node: [] for node in args.target_nodes}
    for index, (_, _, node) in enumerate(fleet.agent_bindings, start=1):
        if index <= warm_pool_size:
            warm_slots_by_node[node].append(index)
    warm_pool = {
        "schema": "agentic.trace-replay.warm-pool.v1",
        "policy": "agent-scoped-ready-sandbox-slots",
        "requested_size": args.warm_pool_size,
        "active_size": warm_pool_size,
        "cold_start_fallback": True,
        "target_nodes": list(args.target_nodes),
        "slots_by_node": warm_slots_by_node,
        "slots": [
            {
                "slot": index,
                "agent": agent,
                "workspace": workspace,
                "node": node,
                "prewarm_requested": index <= warm_pool_size,
            }
            for index, (agent, workspace, node) in enumerate(
                fleet.agent_bindings, start=1
            )
        ],
    }
    (args.out / "warm_pool.json").write_text(
        json.dumps(warm_pool, indent=2) + "\n", encoding="utf-8"
    )
    log_phase(
        f"sandbox warm pool: {warm_pool_size} prewarm slots across {len(args.target_nodes)} nodes; "
        f"{max(0, len(fleet.agent_bindings) - warm_pool_size)} agents use cold-start fallback"
    )
    return Fleet(
        agent_nodes=fleet.agent_nodes,
        agent_bindings=fleet.agent_bindings,
        mock=fleet.mock,
        warm_pool_size=warm_pool_size,
        warm_slots_by_node=warm_slots_by_node,
    )


def _execute(
    args: argparse.Namespace,
    cluster: Cluster,
    workloads: Workloads,
    experiment: Experiment,
    storage: Storage | None,
    fleet: Fleet,
    identity: RunIdentity,
    observer: RunObserver,
) -> None:
    """Run the queue with live Jaeger forwarding and gateway sampling."""
    jaeger = JaegerPortForward(cluster, args.system_namespace)
    samplers: list[tuple[subprocess.Popen[str], Any]] = []
    try:
        try:
            samplers = _start_shared_gateway_sampler(
                cluster, args.openshell_namespace, args.out
            )
        except Exception as exc:  # noqa: BLE001
            LOG.warning("shared OpenShell gateway sampler unavailable: %s", exc)
        jaeger.wait_ready()
        log_phase(f"telemetry: Jaeger ready at {jaeger.url}")
        observer.phase("dispatch", plural(len(experiment.queue), "trace"))
        TraceDispatcher(
            args=args,
            cluster=cluster,
            workloads=workloads,
            experiment=experiment,
            storage=storage,
            fleet=fleet,
            identity=identity,
            jaeger=jaeger,
            observer=observer,
        ).run_all()
    finally:
        _stop_cgroup_samplers(samplers)
        jaeger.close()
