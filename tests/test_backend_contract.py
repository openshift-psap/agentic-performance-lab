"""The backend event contract: one admission rule, stated once."""

from __future__ import annotations

from typing import Any

from trace_replay_sim.backend_contract import Admission, admit

RUN_KEY = "a" * 32
WINDOW = (1000.0, 1002.0)


def _event(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "event": "tau2_tool",
        "session_id": "s1",
        "turn": 0,
        "call": 0,
        "tool": "mcp__environment__lookup",
        "trace_id": "",
        "run_key": "",
        "timestamp_unix_ns": 1001 * 10**9,
    }
    payload.update(overrides)
    return payload


def test_trace_id_admits_without_a_run_key() -> None:
    event = _event(trace_id="t1")
    admission = admit([event], trace_ids={"t1"})
    assert admission.events == [event]
    assert admission.candidates == 1


def test_run_key_admits_only_inside_the_collection_window() -> None:
    inside = _event(run_key=RUN_KEY)
    stale = _event(run_key=RUN_KEY, timestamp_unix_ns=900 * 10**9)
    admission = admit([inside, stale], trace_ids={"t1"}, run_key=RUN_KEY, window=WINDOW)
    assert admission.events == [inside]
    assert [rejection.reason for rejection in admission.rejected] == [
        "timestamp_outside_collection_window"
    ]


def test_run_key_alone_never_overrides_a_foreign_trace_id() -> None:
    """A trace id is the strong identity; the run key cannot excuse it."""
    admission = admit(
        [_event(trace_id="t-other", run_key=RUN_KEY)],
        trace_ids={"t1"},
        run_key=RUN_KEY,
        window=WINDOW,
    )
    assert admission.events == []
    assert admission.rejected[0].reason == "trace_id_not_in_current_trace"


def test_missing_call_fields_are_reported_as_a_declaration_gap() -> None:
    event = _event(trace_id="t1")
    del event["call"]
    admission = admit([event], trace_ids={"t1"})
    assert admission.events == []
    assert admission.rejected[0].reason == "missing_fields"
    assert admission.rejected[0].detail == ("call",)


def test_latest_duplicate_wins_across_sources() -> None:
    early = _event(trace_id="t1", timestamp_unix_ns=1001 * 10**9, result_bytes=1)
    late = _event(trace_id="t1", timestamp_unix_ns=1002 * 10**9, result_bytes=2)
    admission = admit([early, late], trace_ids={"t1"})
    assert [event["result_bytes"] for event in admission.events] == [2]


def test_a_backend_that_recorded_nothing_is_not_a_contract_failure() -> None:
    assert admit([], trace_ids={"t1"}).admissible
    assert not admit([_event(trace_id="other")], trace_ids={"t1"}).admissible


def test_report_carries_the_rule_that_was_applied() -> None:
    report = Admission(accepted=(), candidates=2).report(backend="b", session_id="s1")
    assert report["accepted"] == 0
    assert report["candidates"] == 2
    assert report["contract"]["identity_rules"] == [
        ["trace_id"],
        ["run_key", "timestamp_unix_ns"],
    ]
