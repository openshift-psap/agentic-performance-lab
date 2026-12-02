"""Cluster preflight, backend preparation, and AppWorld staging for one run."""

from __future__ import annotations

import argparse
import json

from .config import assert_owned_target, log_phase
from .kubernetes import (
    Cluster,
    _balance_workloads_across_nodes,
    _capacity_aware_agent_assignments,
    _preflight_pod_capacity,
    _retry_cluster_read_stage,
    preflight,
)
from .run_state import Experiment, ResumeLayout, RunIdentity, Targets, Workloads
from .sandbox_manager import (
    _resolve_backend_service_endpoints,
    _rewrite_queue_backend_endpoints,
    appworld_data_ready,
    assert_backend_contract,
    ensure_appworld_data,
    ensure_workload_backends,
    resolve_appworld_data_claim,
    verify_appworld_data,
)


def cluster_preflight(args: argparse.Namespace, cluster: Cluster) -> None:
    preflight(
        cluster,
        args.agents,
        args.system_namespace,
        args.openshell_namespace,
        allow_cross_node=args.allow_cross_node,
        kueue_namespace=args.kueue_namespace,
        kueue_webhook_service=args.kueue_webhook_service,
    )


def capacity_preflight(
    args: argparse.Namespace,
    cluster: Cluster,
    resume: ResumeLayout | None,
) -> None:
    """Validate pod budget and immutable baseline services before mutation."""
    if resume is not None:
        resume_count = len(resume.pending) + len(resume.missing)
        if resume_count:
            resume_pending_nodes = (
                [resume.agent_nodes[index - 1] for index in resume.pending]
                if resume.agent_nodes
                else []
            )
            # Missing slots retain the recorded balanced placement whenever a
            # deployment plan is available. Charging every missing slot to the
            # preferred node makes a valid multi-node resume fail its
            # conservative pod-budget check before any mutation.
            resume_missing_nodes = (
                [resume.agent_nodes[index - 1] for index in resume.missing]
                if resume.agent_nodes
                else [args.resume_preferred_node] * len(resume.missing)
            )
            capacity_nodes = resume_pending_nodes + resume_missing_nodes
            additional_by_node = {
                node: capacity_nodes.count(node) for node in set(capacity_nodes)
            }
            _retry_cluster_read_stage(
                "resume capacity preflight",
                lambda: _preflight_pod_capacity(
                    cluster,
                    capacity_nodes,
                    additional_pods_by_node=additional_by_node,
                ),
                args.cluster_retry_timeout,
                args.cluster_retry_interval,
            )
    else:
        backend_capacity_allowance = {
            args.target_nodes[0]: 5
        }  # four backends + mock LLM
        backend_capacity_probe = _retry_cluster_read_stage(
            "capacity placement preflight",
            lambda: _capacity_aware_agent_assignments(
                cluster,
                args.agents,
                args.target_nodes,
                additional_pods_by_node=backend_capacity_allowance,
            ),
            args.cluster_retry_timeout,
            args.cluster_retry_interval,
        )
        _retry_cluster_read_stage(
            "pod capacity preflight",
            lambda: _preflight_pod_capacity(
                cluster,
                backend_capacity_probe,
                additional_pods_by_node=backend_capacity_allowance,
            ),
            args.cluster_retry_timeout,
            args.cluster_retry_interval,
        )
    _retry_cluster_read_stage(
        "cluster preflight",
        lambda: cluster_preflight(args, cluster),
        args.cluster_retry_timeout,
        args.cluster_retry_interval,
    )


def appworld_tool_endpoint(
    args: argparse.Namespace, workloads: Workloads
) -> str | None:
    """Endpoint sandbox commands use to reach the AppWorld backend."""
    # Mixed-workload runs cannot use the AppWorld-only --appworld mode, but
    # their personal-assistant sandbox commands still call the AppWorld
    # backend. Keep the endpoint in the sandbox network policy whenever the
    # selected allocation contains AppWorld traces.
    if not workloads.appworld_selected:
        return None
    return (
        args.appworld_endpoint
        or f"{workloads.backends['personal_assistant'].base_url}/execute"
    )


def reconcile_appworld_data(
    args: argparse.Namespace, cluster: Cluster, workloads: Workloads, targets: Targets
) -> str:
    """Return the AppWorld claim the selected traces need, repairing it first.

    A run that selects ``pa`` has already declared that it needs AppWorld, so
    the dataset is derived from the fleet rather than from operator flags: an
    existing backend names the claim it mounts, a populated claim is reused as
    is, and only a missing dataset is staged.  ``--skip-appworld-staging``
    remains the explicit "never write to this claim" mode.
    """
    spec = workloads.backends["personal_assistant"]
    namespace = spec.namespace
    node = targets.nodes[0]
    claim = resolve_appworld_data_claim(cluster, namespace, args.appworld_data_pvc)
    if args.skip_appworld_staging:
        verify_appworld_data(cluster, namespace, node, claim)
        return claim
    if appworld_data_ready(cluster, namespace, claim):
        log_phase(f"appworld: reusing populated data claim {namespace}/{claim}")
        return claim
    ensure_appworld_data(
        cluster,
        namespace,
        node,
        claim,
        args.workspace_storage_class,
        args.appworld_data,
    )
    return claim


def verify_backends(
    cluster: Cluster, workloads: Workloads, *, restart_unhealthy: bool = False,
) -> None:
    """Require every selected workload's backend to be deployed and serving.

    A run that resumes a fleet does not rewrite workload backends, so this is
    the only gate between the queue and measured traces: a selected workload
    whose backend is absent or stale must stop the run here, not inside a
    trace.
    """
    for workload in workloads.allocation:
        spec = workloads.backends[workload]
        if not cluster.run(
            ["-n", spec.namespace, "get", "service", spec.service], check=False
        ).strip():
            raise RuntimeError(
                f"backend service is missing for {workload}: {spec.namespace}/{spec.service}"
            )
        if not cluster.run(
            ["-n", spec.namespace, "get", "deployment", spec.name], check=False
        ).strip():
            raise RuntimeError(
                f"backend deployment is missing for {workload}: "
                f"{spec.namespace}/{spec.name}; deploy it from its manifest before "
                "resuming a run that needs it"
            )
        try:
            cluster.wait_rollout_in(spec.namespace, spec.name)
            assert_backend_contract(cluster, spec)
        except RuntimeError:
            if not restart_unhealthy or spec.deployment_mode != "managed":
                raise
            assert_owned_target(spec.namespace, spec.name)
            deployment = cluster.json(["-n", spec.namespace, "get", "deployment", spec.name])
            if deployment.get("metadata", {}).get("labels", {}).get("managed-by") != "trace-replay-experiment":
                raise
            log_phase(f"attach: restarting unhealthy benchmark backend {spec.namespace}/{spec.name}")
            cluster.run(["-n", spec.namespace, "rollout", "restart", f"deployment/{spec.name}"])
            cluster.wait_rollout_in(spec.namespace, spec.name)
            assert_backend_contract(cluster, spec)


def reserve_backends(
    args: argparse.Namespace,
    cluster: Cluster,
    workloads: Workloads,
    experiment: Experiment,
    identity: RunIdentity,
    resume: ResumeLayout | None,
    appworld_data_pvc: str | None = None,
    repair_backends: bool = False,
) -> list[str]:
    """Ensure workload backends are healthy and return the agent placement."""

    def ensure_backends() -> None:
        ensure_workload_backends(
            cluster,
            workloads.backends,
            workloads.allocation,
            identity.backend_run_id,
            appworld_task_map=args.appworld_task_map
            if workloads.appworld_selected
            else None,
            appworld_data_pvc=appworld_data_pvc
            if workloads.appworld_selected
            else None,
        )

    if resume is not None:
        # A resume holds backends constant once anything was measured; before
        # that a repair is free, so a run that died in deployment heals instead
        # of requiring a separate backend pass.
        if repair_backends:
            log_phase("resume: repairing workload backends before any trace runs")
            ensure_backends()
        else:
            verify_backends(cluster, workloads)
        return list(resume.agent_nodes or [])
    ensure_backends()
    additional_pods_by_node = {args.target_nodes[0]: 1}  # run-scoped mock LLM
    agent_nodes = _capacity_aware_agent_assignments(
        cluster,
        args.agents,
        args.target_nodes,
        additional_pods_by_node=additional_pods_by_node,
    )
    if (
        len(experiment.queue) == args.agents
        and not args.selected_agent_indices
        and args.agent_offset == 0
    ):
        agent_nodes = _balance_workloads_across_nodes(experiment.queue, agent_nodes)
    _preflight_pod_capacity(
        cluster,
        agent_nodes,
        additional_pods_by_node=additional_pods_by_node,
    )
    return agent_nodes


def resolve_backends(
    args: argparse.Namespace,
    cluster: Cluster,
    workloads: Workloads,
    experiment: Experiment,
) -> dict[str, str]:
    """Rewrite sandbox commands to reach owned backends by ClusterIP."""
    # OpenShell sandboxes have an isolated network namespace and do not
    # resolve Kubernetes Service DNS names. Resolve only the selected,
    # experiment-owned Services to ClusterIPs and use those addresses for the
    # queued tool commands and the sandbox network policy. This avoids any
    # cluster-wide DNS or policy changes.
    endpoints = _resolve_backend_service_endpoints(
        cluster, workloads.backends, workloads.allocation
    )
    _rewrite_queue_backend_endpoints(
        experiment.queue,
        workloads.backends,
        endpoints,
        args.out / "swe-tool-scripts",
    )
    experiment.runtime_payload["sessions"] = [
        item["session"] for item in experiment.queue
    ]
    experiment.runtime_corpus.write_text(
        json.dumps(experiment.runtime_payload, indent=2), encoding="utf-8"
    )
    return endpoints
