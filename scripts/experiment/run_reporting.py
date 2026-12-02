"""Persist the deployment plan and experiment manifest for one run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from trace_replay_sim.cluster_planning import balanced_node_assignments
from trace_replay_sim.workloads import WORKLOADS

from .config import LOG
from .run_state import Experiment, Fleet, Workloads


def has_measured_traces(out: Path) -> bool:
    """Whether this run directory already holds a successful trace.

    A resume may rewrite workload backends only while nothing has been
    measured; after the first successful trace a backend restart would change
    a variable inside numbers the operator is about to compare.
    """
    attempts = out / "attempts.jsonl"
    if not attempts.exists():
        return False
    for line in attempts.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and record.get("ok") is True:
            return True
    return False


def write_deployment_plan(
    args: argparse.Namespace,
    allocation: dict[str, int],
    swe_task_images: list[str | None],
    traces: int,
    agent_nodes: list[str],
) -> dict[str, list[int]]:
    """Persist the agent-to-node placement plan and return groups by node."""
    node_groups: dict[str, list[int]] = {node: [] for node in args.target_nodes}
    warm_slots_by_node: dict[str, list[int]] = {node: [] for node in args.target_nodes}
    for index, node in enumerate(agent_nodes, start=1):
        node_groups[node].append(index)
        if index <= args.warm_pool_size:
            warm_slots_by_node[node].append(index)
    (args.out / "deployment_plan.json").write_text(
        json.dumps(
            {
                "schema": "agentic.trace-replay.deployment-plan.v2",
                "agents": args.agents,
                "traces": traces,
                "workload_allocation": allocation,
                "target_nodes": list(args.target_nodes),
                "agent_node_assignments": {
                    str(index): node for index, node in enumerate(agent_nodes, start=1)
                },
                "agent_indices_by_node": node_groups,
                "warm_pool_size": args.warm_pool_size,
                "warm_pool_slots_by_node": warm_slots_by_node,
                "workspace_access_mode": args.workspace_access_mode,
                "workspace_storage_class": args.workspace_storage_class,
                "controlled_node_placement": not args.allow_cross_node,
                "swe_task_images_by_agent": {
                    str(index + 1): image
                    for index, image in enumerate(swe_task_images)
                    if image
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return node_groups


def write_plan(
    args: argparse.Namespace, workloads: Workloads, experiment: Experiment
) -> int:
    """Write the cluster-free deployment plan."""
    agent_nodes = list(balanced_node_assignments(args.agents, args.target_nodes))
    node_groups = write_deployment_plan(
        args,
        workloads.allocation,
        experiment.swe_task_images_by_agent,
        len(experiment.queue),
        agent_nodes,
    )
    for workload in WORKLOADS:
        LOG.info(
            "  %s: %d traces / %d agents / backend=%s",
            workload,
            sum(item["workload"] == workload for item in experiment.queue),
            workloads.allocation.get(workload, 0),
            workloads.backends[workload].name,
        )
    for node in args.target_nodes:
        LOG.info("  node %s: %d agent slots", node, len(node_groups[node]))
    return 0


def write_experiment_json(
    args: argparse.Namespace,
    experiment: Experiment,
    fleet: Fleet,
    agent_nodes: list[str],
) -> None:
    """Persist the experiment-level manifest."""
    (args.out / "experiment.json").write_text(
        json.dumps(
            {
                "agents": args.agents,
                "traces": len(experiment.queue),
                "workloads": WORKLOADS,
                "node": args.target_nodes[0],
                "nodes": list(args.target_nodes),
                "agent_node_assignments": {
                    str(index): node for index, node in enumerate(agent_nodes, start=1)
                },
                "allow_cross_node": args.allow_cross_node,
                "tool_cpu_ids": list(args.tool_cpu_ids),
                "tool_cgroup_quota": args.tool_cgroup_quota or None,
                "tool_cgroup_period_us": (
                    args.tool_cgroup_period_us if args.tool_cgroup_quota else None
                ),
                "warm_pool_size": fleet.warm_pool_size,
                "warm_pool_policy": "agent-scoped warm reuse with measured cold-start fallback",
                "model_pacing": {
                    "simulator_topology": fleet.mock.topology,
                    "requested_ttft_ms": args.simulated_ttft,
                    "requested_itl_ms": args.simulated_itl,
                    "source": "explicit_override" if (
                        args.simulated_ttft is not None or args.simulated_itl is not None
                    ) else "simulator_configuration",
                },
                "attached_agents": [
                    {
                        "name": agent.name,
                        "deployment": agent.deployment,
                        "service": agent.service,
                        "node": agent.node,
                        "workspace": agent.workspace,
                        "rebind": agent.rebind,
                    }
                    for agent in fleet.attached
                ],
                "measurement_caveat": (
                    "includes cross-node scheduling and network latency"
                    if args.allow_cross_node
                    else None
                ),
            },
            indent=2,
        )
    )
