"""Cluster preflight, backend preparation, and AppWorld staging for one run."""

from __future__ import annotations

import argparse
import json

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
    assert_backend_contract,
    ensure_appworld_data,
    ensure_workload_backends,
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


def stage_appworld_data(
    args: argparse.Namespace, cluster: Cluster, workloads: Workloads, targets: Targets
) -> None:
    """Stage or verify the AppWorld dataset the backend reads."""
    namespace = workloads.backends["personal_assistant"].namespace
    if args.skip_appworld_staging:
        verify_appworld_data(
            cluster, namespace, targets.nodes[0], args.appworld_data_pvc
        )
    else:
        ensure_appworld_data(
            cluster,
            namespace,
            targets.nodes[0],
            args.appworld_data_pvc,
            args.workspace_storage_class,
            args.appworld_data,
        )


def verify_backends(cluster: Cluster, workloads: Workloads) -> None:
    """Require a healthy backend for every selected workload."""
    for workload in workloads.allocation:
        spec = workloads.backends[workload]
        if not cluster.run(
            ["-n", spec.namespace, "get", "service", spec.service], check=False
        ).strip():
            raise RuntimeError(
                f"backend service is missing for {workload}: {spec.namespace}/{spec.service}"
            )
        if cluster.run(
            ["-n", spec.namespace, "get", "deployment", spec.name], check=False
        ).strip():
            cluster.wait_rollout_in(spec.namespace, spec.name)
            assert_backend_contract(cluster, spec)


def reserve_backends(
    args: argparse.Namespace,
    cluster: Cluster,
    workloads: Workloads,
    experiment: Experiment,
    identity: RunIdentity,
    resume: ResumeLayout | None,
) -> list[str]:
    """Ensure workload backends are healthy and return the agent placement."""
    if resume is not None:
        verify_backends(cluster, workloads)
        return list(resume.agent_nodes or [])
    ensure_workload_backends(
        cluster,
        workloads.backends,
        workloads.allocation,
        identity.backend_run_id,
        appworld_task_map=args.appworld_task_map
        if workloads.appworld_selected
        else None,
        appworld_data_pvc=args.appworld_data_pvc
        if workloads.appworld_selected
        else None,
    )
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
