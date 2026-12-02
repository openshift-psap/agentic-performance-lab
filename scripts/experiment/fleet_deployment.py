"""Create, resume, and verify the agent fleet for one run."""

from __future__ import annotations

import argparse
import json

from trace_replay_sim.mock_plan import MockPlan

from .agent_manager import (
    _collect_owned_agent_bindings,
    _resume_agent_layout,
    deploy_agents,
    verify_agent_mock_endpoints,
)
from .config import log_phase
from .kubernetes import Cluster, _retry_cluster_read_stage
from .run_reporting import write_deployment_plan
from .run_state import Experiment, Fleet, ResumeLayout, RunIdentity, Storage, Workloads


def resume_layout(
    args: argparse.Namespace, cluster: Cluster, experiment: Experiment
) -> ResumeLayout | None:
    """Inventory an owned partial fleet that this run resumes."""
    if not args.resume_existing_run:
        return None
    planned_resume_nodes: list[str] | None = None
    deployment_plan_path = args.out / "deployment_plan.json"
    if deployment_plan_path.exists():
        deployment_plan = json.loads(deployment_plan_path.read_text(encoding="utf-8"))
        assignments = deployment_plan.get("agent_node_assignments") or {}
        candidate = [
            str(assignments.get(str(index)) or "")
            for index in range(1, args.agents + 1)
        ]
        if len(candidate) == args.agents and all(
            node in args.target_nodes for node in candidate
        ):
            planned_resume_nodes = candidate
    agent_nodes, pending, missing = _retry_cluster_read_stage(
        "resume inventory",
        lambda: _resume_agent_layout(
            cluster,
            args.reuse_existing_agent_prefix,
            args.agents,
            args.resume_preferred_node,
            planned_resume_nodes,
        ),
        args.cluster_retry_timeout,
        args.cluster_retry_interval,
    )
    # Pending existing Deployments keep their recorded node selector; only
    # truly missing slots would require placement on the preferred node.
    if getattr(args, "derived_resume_prefixes", False) and len(missing) == args.agents:
        raise RuntimeError(
            f"no owned fleet recorded for {args.out} under "
            f"{args.reuse_existing_agent_prefix}; run without "
            "--resume-existing-run to deploy one"
        )
    moved_or_missing = set(missing) if planned_resume_nodes is None else set()
    unsupported_swe = sorted(
        index
        for index in moved_or_missing
        if (index - 1) in experiment.swe_tasks_by_agent
    )
    if unsupported_swe:
        raise RuntimeError(
            "refusing to move or recreate SWE agents during partial resume; "
            f"repository staging is tied to the original node: {unsupported_swe}"
        )
    log_phase(
        f"resume: preserving {args.agents - len(pending) - len(missing)} "
        f"owned agents; reconciling {len(pending)} pending slots and creating "
        f"{len(missing)} missing slots from the recorded placement plan"
    )
    return ResumeLayout(agent_nodes, pending, missing)


def deploy_run_agents(
    args: argparse.Namespace,
    cluster: Cluster,
    experiment: Experiment,
    storage: Storage,
    mock: MockPlan,
    internal_endpoints: list[str],
    appworld_endpoint: str | None,
    client_secret: str,
    agent_nodes: list[str],
    *,
    reuse: bool,
    reconcile_indices: list[int] | None,
    reuse_existing_workspaces: bool,
) -> list[tuple[str, str, str]]:
    return deploy_agents(
        cluster,
        args.agents,
        reuse=reuse,
        workspace_prefix=storage.workspace_prefix,
        deployment_prefix=storage.agent_prefix,
        shared_workspace_pvcs=storage.pvcs_by_node,
        appworld_endpoint=appworld_endpoint,
        internal_api_endpoints=internal_endpoints,
        mock=mock,
        gateway_endpoint=args.openshell_gateway_endpoint,
        openshell_client_secret=client_secret,
        allow_cross_node=args.allow_cross_node,
        agent_nodes=agent_nodes,
        reconcile_indices=reconcile_indices,
        reuse_existing_workspaces=reuse_existing_workspaces,
        simulated_ttft_ms=args.simulated_ttft,
        simulated_itl_ms=args.simulated_itl,
        sandbox_cpu_limit=experiment.sandbox_cpu_limit,
        sandbox_images=experiment.swe_task_images_by_agent,
        swe_command_maps=experiment.swe_command_maps_by_agent,
    )


def deploy_fleet(
    args: argparse.Namespace,
    cluster: Cluster,
    workloads: Workloads,
    experiment: Experiment,
    storage: Storage,
    mock: MockPlan,
    identity: RunIdentity,
    agent_nodes: list[str],
    resume: ResumeLayout | None,
    internal_endpoints: list[str],
    appworld_endpoint: str | None,
    client_secret: str,
) -> Fleet:
    """Create or reconcile the agent fleet and verify its mock routing."""
    if resume is None:
        agent_bindings = deploy_run_agents(
            args,
            cluster,
            experiment,
            storage,
            mock,
            internal_endpoints,
            appworld_endpoint,
            client_secret,
            agent_nodes,
            reuse=args.reuse_agents or bool(args.reuse_existing_agent_prefix),
            reconcile_indices=args.selected_agent_indices or None,
            reuse_existing_workspaces=bool(args.reuse_existing_workspace_prefix),
        )
    else:
        agent_bindings = resume_fleet(
            args,
            cluster,
            experiment,
            storage,
            mock,
            identity,
            resume,
            workloads,
            internal_endpoints,
            appworld_endpoint,
            client_secret,
        )
    verify_agent_mock_endpoints(
        cluster,
        agent_bindings,
        mock,
        args.selected_agent_indices or None,
    )
    return Fleet(
        agent_nodes=agent_nodes,
        agent_bindings=agent_bindings,
        mock=mock,
        warm_pool_size=min(args.warm_pool_size, len(agent_bindings)),
        warm_slots_by_node={},
    )


def resume_fleet(
    args: argparse.Namespace,
    cluster: Cluster,
    experiment: Experiment,
    storage: Storage,
    mock: MockPlan,
    identity: RunIdentity,
    resume: ResumeLayout,
    workloads: Workloads,
    internal_endpoints: list[str],
    appworld_endpoint: str | None,
    client_secret: str,
) -> list[tuple[str, str, str]]:
    """Deploy missing slots and reconcile the existing owned fleet."""
    images = experiment.swe_task_images_by_agent
    if resume.pending:
        deploy_agents(
            cluster,
            len(resume.pending),
            reuse=True,
            workspace_prefix=storage.workspace_prefix,
            deployment_prefix=storage.agent_prefix,
            shared_workspace_pvcs=storage.pvcs_by_node,
            appworld_endpoint=appworld_endpoint,
            internal_api_endpoints=internal_endpoints,
            mock=mock,
            gateway_endpoint=args.openshell_gateway_endpoint,
            openshell_client_secret=client_secret,
            allow_cross_node=args.allow_cross_node,
            agent_nodes=[resume.agent_nodes[index - 1] for index in resume.pending],
            agent_indices=resume.pending,
            simulated_ttft_ms=args.simulated_ttft,
            simulated_itl_ms=args.simulated_itl,
            sandbox_cpu_limit=experiment.sandbox_cpu_limit,
            sandbox_images=[images[index - 1] for index in resume.pending]
            if images is not None
            else None,
            swe_command_maps=[
                experiment.swe_command_maps_by_agent[index - 1]
                for index in resume.pending
            ],
        )
    if resume.missing:
        deploy_agents(
            cluster,
            len(resume.missing),
            reuse=False,
            workspace_prefix=storage.workspace_prefix,
            deployment_prefix=storage.agent_prefix,
            shared_workspace_pvcs=storage.pvcs_by_node,
            appworld_endpoint=appworld_endpoint,
            internal_api_endpoints=internal_endpoints,
            mock=mock,
            gateway_endpoint=args.openshell_gateway_endpoint,
            openshell_client_secret=client_secret,
            allow_cross_node=args.allow_cross_node,
            agent_nodes=[resume.agent_nodes[index - 1] for index in resume.missing],
            agent_indices=resume.missing,
            simulated_ttft_ms=args.simulated_ttft,
            simulated_itl_ms=args.simulated_itl,
            sandbox_cpu_limit=experiment.sandbox_cpu_limit,
            sandbox_images=[images[index - 1] for index in resume.missing]
            if images is not None
            else None,
            swe_command_maps=[
                experiment.swe_command_maps_by_agent[index - 1]
                for index in resume.missing
            ],
        )
    bindings = _retry_cluster_read_stage(
        "agent binding inventory",
        lambda: _collect_owned_agent_bindings(
            cluster, storage.agent_prefix, storage.workspace_prefix, args.agents
        ),
        args.cluster_retry_timeout,
        args.cluster_retry_interval,
    )
    # A resumed run normally reconciles every existing agent to the fresh
    # run-scoped mock service. Once that reconciliation has completed, retries
    # of the same run can trust the owned inventory and avoid another 100-slot
    # rewrite that adds no experiment value.
    if args.skip_resume_agent_reconcile:
        # Keep warm reuse read-only. The live endpoint verifier below is
        # authoritative and avoids serial gateway rollouts.
        log_phase(
            "deployment: reusing warm agents without rollout; verifying live routing"
        )
    else:
        log_phase("deployment: reconciling existing agents to the run-scoped mock LLM")
        reconcile_indices = args.selected_agent_indices or list(
            range(1, args.agents + 1)
        )
        # A targeted recovery queue must not perform 100 per-Deployment reads
        # and Service applies merely to refresh a sparse subset. The batch
        # inventory above already established the complete, ordered fleet;
        # reconcile only the selected slots, then refresh that inventory with
        # two list calls.
        deploy_agents(
            cluster,
            len(reconcile_indices),
            reuse=True,
            workspace_prefix=storage.workspace_prefix,
            deployment_prefix=storage.agent_prefix,
            shared_workspace_pvcs=storage.pvcs_by_node,
            appworld_endpoint=appworld_endpoint,
            internal_api_endpoints=internal_endpoints,
            mock=mock,
            gateway_endpoint=args.openshell_gateway_endpoint,
            openshell_client_secret=client_secret,
            allow_cross_node=args.allow_cross_node,
            # The binding inventory can temporarily omit a non-running existing
            # Deployment. Resume inventory is the authoritative complete 1..N
            # placement map and preserves that slot's node.
            agent_nodes=[bindings[index - 1][2] for index in reconcile_indices],
            agent_indices=reconcile_indices,
            reconcile_indices=reconcile_indices,
            reuse_existing_workspaces=True,
            simulated_ttft_ms=args.simulated_ttft,
            simulated_itl_ms=args.simulated_itl,
            sandbox_cpu_limit=experiment.sandbox_cpu_limit,
            sandbox_images=[images[index - 1] for index in reconcile_indices]
            if images is not None
            else None,
            swe_command_maps=[
                experiment.swe_command_maps_by_agent[index - 1]
                for index in reconcile_indices
            ],
        )
        bindings = _retry_cluster_read_stage(
            "post-reconcile agent binding inventory",
            lambda: _collect_owned_agent_bindings(
                cluster, storage.agent_prefix, storage.workspace_prefix, args.agents
            ),
            args.cluster_retry_timeout,
            args.cluster_retry_interval,
        )
    write_deployment_plan(
        args,
        workloads.allocation,
        experiment.swe_task_images_by_agent,
        len(experiment.queue),
        [node for _, _, node in bindings],
    )
    return bindings
