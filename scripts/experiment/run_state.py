"""Scheduling value objects shared by the run lifecycle and dispatcher."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from trace_replay_sim.mock_plan import MockPlan

from .attach import AttachedAgent


@dataclass(frozen=True)
class Workloads:
    """Selected workloads and their real backends."""

    allocation: dict[str, int]
    backends: dict[str, Any]
    swe_manifest: dict[str, Any]

    @property
    def appworld_selected(self) -> bool:
        return (
            "personal_assistant" in self.allocation
            and self.backends["personal_assistant"].benchmark == "appworld"
        )


@dataclass
class Experiment:
    """Replay corpus, queue, and per-agent SWE staging state."""

    queue: list[dict[str, Any]]
    runtime_corpus: Path
    runtime_payload: dict[str, Any]
    tool_cpu_ids: tuple[int, ...]
    tool_cgroup_quota: str
    sandbox_cpu_limit: Any
    swe_task_images_by_agent: list[str | None]
    swe_tasks_by_agent: dict[int, dict[str, Any]]
    swe_items_by_agent: dict[int, dict[str, Any]]
    swe_script_dirs_by_agent: dict[int, Path]
    swe_command_maps_by_agent: list[dict[str, list[str]] | None]


@dataclass(frozen=True)
class Targets:
    """Placement and storage targets for this run."""

    nodes: tuple[str, ...]
    workspace_pvcs: dict[str, str]


@dataclass(frozen=True)
class RunIdentity:
    """Names derived from the output directory."""

    run_hash: str
    run_stem: str
    backend_run_id: str
    auxiliary_job_node: str


@dataclass(frozen=True)
class Storage:
    """Workspace naming and the PVC backing each node."""

    workspace_prefix: str
    agent_prefix: str
    workspace_names: list[str]
    pvcs_by_node: dict[str, str]


@dataclass(frozen=True)
class ResumeLayout:
    """Owned fleet slots preserved by a partial resume."""

    agent_nodes: list[str]
    pending: list[int]
    missing: list[int]


@dataclass
class Fleet:
    """Deployed agents and their mock LLM wiring."""

    agent_nodes: list[str]
    agent_bindings: list[tuple[str, str, str]]
    mock: MockPlan
    warm_pool_size: int
    warm_slots_by_node: dict[str, list[int]]
    attached: list[AttachedAgent] = field(default_factory=list)
