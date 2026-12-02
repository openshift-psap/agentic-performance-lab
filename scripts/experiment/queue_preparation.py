"""Build the replay queue and per-agent staging state for one run."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from trace_replay_sim.backend_registry import plan_payload
from trace_replay_sim.swe_manifest import manifest_sha256

from .config import ConfigError, log_phase
from .run_state import Experiment, Workloads
from .trace_manager import (
    _swe_command_map,
    build_queue,
    prepare_appworld_corpus,
    prepare_workload_corpus,
)


def prepare_queue(args: argparse.Namespace, workloads: Workloads) -> Experiment:
    """Build the replay queue and the per-agent SWE staging state."""
    args.out.mkdir(parents=True, exist_ok=True)
    corpus = args.corpus
    if args.appworld:
        if set(workloads.allocation) != {"personal_assistant"}:
            raise ConfigError(
                "--appworld is only valid for an AppWorld-only allocation"
            )
        endpoint = (
            args.appworld_endpoint
            or f"{workloads.backends['personal_assistant'].base_url}/execute"
        )
        corpus = prepare_appworld_corpus(
            args.corpus,
            args.out / "appworld-corpus.json",
            endpoint,
            args.appworld_task_map,
        )
    initial_queue = build_queue(
        corpus,
        args.out,
        workloads.allocation,
        args.session_id,
        args.selected_session_ids or None,
        args.max_traces,
        args.trace_offset,
    )
    if not initial_queue:
        raise ConfigError(f"session not found in corpus: {args.session_id}")
    selected_ids = {
        str(item["session"].get("session_id") or "") for item in initial_queue
    }
    if not args.appworld:
        corpus = prepare_workload_corpus(
            corpus,
            args.out / "workload-backend-corpus.json",
            workloads.backends,
            workloads.swe_manifest,
            selected_session_ids=selected_ids,
            tool_cpu_ids=args.tool_cpu_ids,
            tool_cgroup_quota=args.tool_cgroup_quota,
        )
        queue = build_queue(
            corpus, args.out, workloads.allocation, session_ids=selected_ids
        )
    else:
        queue = initial_queue
    expected_queue = (
        sum(workloads.allocation.values())
        if args.session_id is None
        and not args.selected_session_ids
        and args.max_traces is None
        else None
    )
    if expected_queue is not None and len(queue) != expected_queue:
        raise ConfigError(
            f"workload plan requires exactly {expected_queue} traces, found {len(queue)}"
        )
    if args.require_traces is not None and len(queue) != args.require_traces:
        raise ConfigError(
            f"expected exactly {args.require_traces} traces, found {len(queue)}"
        )
    if args.selected_agent_indices and len(args.selected_agent_indices) != len(queue):
        raise ConfigError(
            "--agent-indices must contain exactly one agent index per selected trace"
        )
    refuse_cold_swe_slots(args, queue)
    swe_task_images_by_agent: list[str | None] = [None] * args.agents
    swe_tasks_by_agent: dict[int, dict[str, Any]] = {}
    swe_items_by_agent: dict[int, dict[str, Any]] = {}
    swe_script_dirs_by_agent: dict[int, Path] = {}
    swe_command_maps_by_agent: list[dict[str, list[str]] | None] = [None] * args.agents
    swe_assignments: dict[int, str] = {}
    for position, item in enumerate(queue):
        binding_index = (
            (args.selected_agent_indices[position] - 1)
            if args.selected_agent_indices
            else ((position + args.agent_offset) % args.agents)
        )
        task = item["session"].get("swe_task") or {}
        if item["workload"] != "software_engineering_qa":
            continue
        image = str(task.get("image") or "")
        session_id = str(item["session"].get("session_id") or "")
        if not image:
            raise ConfigError(f"SWE trace {session_id} has no pinned task image")
        previous = swe_assignments.get(binding_index)
        if previous and previous != session_id:
            raise ConfigError(
                f"agent {binding_index + 1} would run multiple SWE repositories; "
                "use one agent per SWE trace so its OpenShell task image remains pinned"
            )
        swe_assignments[binding_index] = session_id
        swe_task_images_by_agent[binding_index] = image
        swe_tasks_by_agent[binding_index] = dict(task)
        swe_items_by_agent[binding_index] = item
        swe_command_maps_by_agent[binding_index] = _swe_command_map(item["session"])
        swe_script_dirs_by_agent[binding_index] = (
            args.out
            / "swe-tool-scripts"
            / hashlib.sha256(session_id.encode()).hexdigest()[:16]
        )
    if args.allow_cross_node and any(swe_command_maps_by_agent):
        raise ConfigError(
            "recorded SWE bash commands require the node-pinned OpenShell SSH adapter"
        )
    runtime_corpus = args.out / "runtime-replay-corpus.json"
    runtime_corpus.parent.mkdir(parents=True, exist_ok=True)
    runtime_payload = {
        "dataset": "Exgentic/agent-llm-traces",
        "tool_backend": "workload-backends",
        "backend_plan": plan_payload(workloads.backends, workloads.allocation),
        "sessions": [item["session"] for item in queue],
    }
    if workloads.swe_manifest:
        runtime_payload["swe_task_manifest"] = str(args.swe_task_manifest)
        runtime_payload["swe_task_manifest_sha256"] = manifest_sha256(
            args.swe_task_manifest
        )
        runtime_payload["swe_tasks"] = {
            session_id: session.get("swe_task")
            for session_id, session in (
                (str(item["session"].get("session_id") or ""), item["session"])
                for item in queue
            )
            if session.get("swe_task")
        }
    runtime_corpus.write_text(json.dumps(runtime_payload, indent=2), encoding="utf-8")
    (args.out / "backend_plan.json").write_text(
        json.dumps(plan_payload(workloads.backends, workloads.allocation), indent=2)
        + "\n",
        encoding="utf-8",
    )
    log_phase(
        f"queue: {len(queue)} traces "
        f"({', '.join(f'{workload}={count}' for workload, count in workloads.allocation.items())}), "
        f"{args.agents} agents"
    )
    return Experiment(
        queue=queue,
        runtime_corpus=runtime_corpus,
        runtime_payload=runtime_payload,
        tool_cpu_ids=args.tool_cpu_ids,
        tool_cgroup_quota=args.tool_cgroup_quota,
        sandbox_cpu_limit=args.sandbox_cpu_limit,
        swe_task_images_by_agent=swe_task_images_by_agent,
        swe_tasks_by_agent=swe_tasks_by_agent,
        swe_items_by_agent=swe_items_by_agent,
        swe_script_dirs_by_agent=swe_script_dirs_by_agent,
        swe_command_maps_by_agent=swe_command_maps_by_agent,
    )


def refuse_cold_swe_slots(
    args: argparse.Namespace, queue: list[dict[str, Any]]
) -> None:
    """Refuse a SWE trace on a slot the run still presents as a cold sandbox.

    SWE repository transfer creates the OpenShell sandbox before measurement, so
    such a slot cannot also be a cold sample, whatever warm-pool ratio was
    asked for.  An adopted agent has no run-owned pool at all: its sandbox
    already exists in its own workspace, so there is no cold sample to spoil.
    """
    if getattr(args, "attached_agents", None):
        return
    for position, item in enumerate(queue):
        slot = (
            (args.selected_agent_indices[position] - 1)
            if args.selected_agent_indices
            else ((position + args.agent_offset) % args.agents)
        )
        if (
            item["workload"] == "software_engineering_qa"
            and slot >= args.warm_pool_size
        ):
            raise ConfigError(
                f"SWE agent slot {slot + 1} must be in the warm pool because repository staging "
                "creates its sandbox before measurement; increase --warm-pool-size or change the cohort"
            )
