"""Tests for the scheduling value objects."""

from __future__ import annotations

from typing import Any

from experiment.run_state import Fleet, Workloads
from trace_replay_sim.mock_plan import MockPlan


def _backend(benchmark: str) -> Any:
    class _Backend:
        def __init__(self, name: str) -> None:
            self.benchmark = name

    return _Backend(benchmark)


def test_appworld_selected_needs_allocation_and_benchmark() -> None:
    assert Workloads(
        {"personal_assistant": 1}, {"personal_assistant": _backend("appworld")}, {}
    ).appworld_selected
    assert not Workloads(
        {"personal_assistant": 1},
        {"personal_assistant": _backend("browsecompplus")},
        {},
    ).appworld_selected
    assert not Workloads(
        {"software_engineering_qa": 1},
        {"software_engineering_qa": _backend("appworld")},
        {},
    ).appworld_selected


def test_fleet_starts_without_attached_agents() -> None:
    fleet = Fleet(
        agent_nodes=["node-a"],
        agent_bindings=[("agent", "workspace", "node-a")],
        mock=MockPlan("shared", "agents", "mock-run"),
        warm_pool_size=1,
        warm_slots_by_node={"node-a": [1]},
    )
    assert fleet.attached == []
