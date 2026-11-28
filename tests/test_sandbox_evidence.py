"""Unit tests for sandbox evidence collection."""

from __future__ import annotations

import json
from pathlib import Path

from experiment.sandbox_evidence import collect_facts, sandbox_predates_trace


def _trace_dir(tmp_path: Path) -> Path:
    trace_dir = tmp_path / "out" / "traces" / "000-session__workload"
    trace_dir.mkdir(parents=True)
    return trace_dir


def _collect(trace_dir: Path, **overrides):
    kwargs = dict(
        trace_dir=trace_dir,
        summary={},
        records=(),
        agent="agent-0",
        workspace="trace-replay-ws",
        prewarm_requested=False,
        warm_pool_slot=None,
        warm_pool_size=0,
        target_node="node-a",
        openclaw_node="node-a",
        conversational=False,
        recovered=False,
        start=1_000.0,
    )
    kwargs.update(overrides)
    return collect_facts(**kwargs)


def _record(**overrides) -> dict:
    record = {
        "pod": "trace-replay-ws--abc",
        "node": "node-a",
        "phase": "Running",
        "created_unix": 900.0,
        "ready_unix": 910.0,
        "ready": True,
        "observed_unix": 900.0,
        "last_observed_unix": 1_000.0,
    }
    record.update(overrides)
    return record


def test_new_pod_during_warmup_sets_cold_fill_facts(tmp_path: Path) -> None:
    trace_dir = _trace_dir(tmp_path)
    facts = _collect(
        trace_dir,
        prewarm_requested=True,
        summary={
            "ok": 1,
            "warmup": {
                "start_unix": 100.0,
                "end_unix": 110.0,
                "duration_ms": 10_000.0,
                "ok": True,
            },
        },
        records=(
            _record(created_unix=105.0, ready_unix=110.0),
            _record(pod="trace-replay-ws--pending", ready=False, ready_unix=None),
        ),
    )
    assert facts.warmup_ok is True
    assert facts.warmup_ms == 10_000.0
    assert facts.new_pod_during_warmup is True
    assert facts.has_ready_pod is True
    assert facts.observed_any_pod is True
    assert facts.created_to_ready_ms == 5_000.0
    assert facts.driver_ok is True


def test_pod_created_before_trace_predates_it(tmp_path: Path) -> None:
    trace_dir = _trace_dir(tmp_path)
    facts = _collect(trace_dir, records=(_record(created_unix=400.0),))
    assert facts.sandbox_predates_trace is True


def test_pod_created_after_trace_start_is_not_reuse(tmp_path: Path) -> None:
    trace_dir = _trace_dir(tmp_path)
    facts = _collect(
        trace_dir, records=(_record(created_unix=1_001.0, ready_unix=1_010.0),)
    )
    assert facts.sandbox_predates_trace is False


def test_slot_ready_requires_matching_pool_evidence(tmp_path: Path) -> None:
    trace_dir = _trace_dir(tmp_path)
    evidence = tmp_path / "out" / "warm_pool_evidence.json"
    evidence.write_text(
        json.dumps(
            [
                {
                    "status": "ready",
                    "agent": "agent-0",
                    "workspace": "trace-replay-ws",
                }
            ]
        ),
        encoding="utf-8",
    )
    facts = _collect(trace_dir, warm_pool_slot=1, records=(_record(),))
    assert facts.slot_ready is True

    evidence.write_text(
        json.dumps(
            [
                {
                    "status": "ready",
                    "agent": "agent-0",
                    "workspace": "trace-replay-other",
                }
            ]
        ),
        encoding="utf-8",
    )
    facts = _collect(trace_dir, warm_pool_slot=1, records=(_record(),))
    assert facts.slot_ready is False


def test_assigned_slot_without_evidence_stays_ready(tmp_path: Path) -> None:
    facts = _collect(_trace_dir(tmp_path), warm_pool_slot=2)
    assert facts.slot_ready is True


def test_no_slot_is_never_ready(tmp_path: Path) -> None:
    facts = _collect(_trace_dir(tmp_path), warm_pool_slot=None)
    assert facts.slot_ready is False


def test_driver_failure_and_pending_pod_are_reported(tmp_path: Path) -> None:
    trace_dir = _trace_dir(tmp_path)
    facts = _collect(
        trace_dir,
        summary={"ok": 0},
        records=(_record(ready=False, ready_unix=None),),
    )
    assert facts.driver_ok is False
    assert facts.has_ready_pod is False
    assert facts.observed_any_pod is True
    assert facts.created_to_ready_ms is None


def test_recovered_flag_is_carried_into_facts(tmp_path: Path) -> None:
    facts = _collect(_trace_dir(tmp_path), recovered=True)
    assert facts.recovered is True


def test_predates_trace_tolerance() -> None:
    start = 1_000.0
    assert sandbox_predates_trace({"created_unix": 400.0}, start)
    assert not sandbox_predates_trace({"created_unix": start - 1.0}, start)
    assert not sandbox_predates_trace({"created_unix": start + 1.0}, start)
    assert not sandbox_predates_trace({}, start)
