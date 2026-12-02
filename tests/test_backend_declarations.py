"""Backends declare the fields the collector admits -- and emit nothing else.

These tests import the deployed scripts directly: they are the emitters, and
their ``/health`` payload is the promise the preflight checks in the cluster.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import appworld_service
import domain_backend
from trace_replay_sim.backend_contract import (
    SCHEMA,
    can_prove_identity,
    missing_declarations,
)


def _declared(module) -> list[str]:
    return sorted(module.EVENT_TEMPLATE)


def test_domain_backend_declares_the_contract() -> None:
    assert domain_backend.EVENT_SCHEMA == SCHEMA
    assert missing_declarations(_declared(domain_backend)) == []
    assert can_prove_identity(_declared(domain_backend))


def test_appworld_backend_declares_the_contract() -> None:
    assert appworld_service.EVENT_SCHEMA == SCHEMA
    assert missing_declarations(_declared(appworld_service)) == []
    assert can_prove_identity(_declared(appworld_service))


@pytest.mark.parametrize(
    "workload,benchmark,tool,arguments",
    [
        ("software_engineering_qa", "swebench", "mcp__environment__bash", {"command": "pwd"}),
        ("research_deep_search", "browsecompplus", "mcp__environment__search", {"query": "agents"}),
        ("customer_support_ops", "tau2_airline", "book_flight", {"route": "A-B"}),
    ],
)
def test_domain_backend_emits_only_declared_fields(
    tmp_path: Path, workload: str, benchmark: str, tool: str, arguments: dict
) -> None:
    backend = domain_backend.DomainBackend(workload, tmp_path / workload)
    backend.execute(
        {
            "session_id": "s1",
            "benchmark": benchmark,
            "tool": tool,
            "arguments": arguments,
            "turn": 0,
            "call": 0,
        }
    )
    emitted = set(backend.events[-1])
    declared = set(_declared(domain_backend)) | set(domain_backend.EVENT_OPTIONAL_FIELDS)
    assert emitted <= declared, sorted(emitted - declared)


def test_appworld_backend_emits_only_declared_fields(tmp_path: Path, monkeypatch) -> None:
    class FakeWorld:
        def __init__(self, task_id, experiment_name):
            self.task = SimpleNamespace(supervisor={"email": "tester@example.com"})

        def execute(self, code):
            return json.dumps({"ok": True})

    monkeypatch.setitem(sys.modules, "appworld", SimpleNamespace(AppWorld=FakeWorld))
    mapping = tmp_path / "task-map.json"
    mapping.write_text(json.dumps({"s1": "task-1"}), encoding="utf-8")
    adapter = appworld_service.AppWorldAdapter(str(tmp_path), str(mapping))
    adapter.execute(
        {
            "session_id": "s1",
            "run_key": "a" * 32,
            "trace_id": "t1",
            "tool": "mcp__environment__calendar__list_events",
            "arguments": {},
            "turn": 0,
            "call": 0,
        }
    )
    emitted = set(adapter.events[-1])
    declared = set(_declared(appworld_service)) | set(appworld_service.EVENT_OPTIONAL_FIELDS)
    assert emitted <= declared, sorted(emitted - declared)
