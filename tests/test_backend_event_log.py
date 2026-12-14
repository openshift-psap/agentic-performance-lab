"""Log decoding for the shared backend event stream."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from experiment.metrics import _collect_backend_events, _decode_json_log_events
from trace_replay_sim.backend_contract import BackendEventContractError

EVENT_NAME = "browsecompplus_tool"


def _event(**overrides: Any) -> dict[str, Any]:
    payload = {
        "event": EVENT_NAME,
        "session_id": "s1",
        "turn": 0,
        "call": 0,
        "tool": "mcp__environment__search",
    }
    payload.update(overrides)
    return payload


def _line(payload: dict[str, Any]) -> str:
    return json.dumps(payload, separators=(",", ":"))


def test_decodes_single_event() -> None:
    event = _event()
    assert _decode_json_log_events(_line(event), "s1", EVENT_NAME) == [event]


def test_keeps_timestamp_prefixed_event() -> None:
    event = _event()
    text = f"2026-11-28T17:00:00.000000000Z {_line(event)}"
    assert _decode_json_log_events(text, "s1", EVENT_NAME) == [event]


def test_decodes_interleaved_events_on_one_line() -> None:
    foreign = _event(session_id="other", run_key="other-run")
    own = _event(turn=9, run_key="this-run")
    text = _line(foreign) + _line(own)
    assert _decode_json_log_events(text, "s1", EVENT_NAME) == [own]


def test_keeps_decoded_objects_before_a_truncated_tail() -> None:
    event = _event()
    text = _line(event) + '{"event":"browsecom'
    assert _decode_json_log_events(text, "s1", EVENT_NAME) == [event]


def test_ignores_other_events_and_sessions() -> None:
    text = "\n".join(
        [
            _line(_event(event="appworld_tool")),
            _line(_event(session_id="other")),
            _line(_event(turn=2)),
        ]
    )
    assert _decode_json_log_events(text, "s1", EVENT_NAME) == [_event(turn=2)]


def _cluster(logs: str, endpoint: str) -> Any:
    class _Cluster:
        def run(self, args: list[str], check: bool = True) -> str:
            return endpoint if "exec" in args else logs

    return _Cluster()


def test_merges_endpoint_events_into_a_partial_log_read() -> None:
    """A log read taken mid-flush must not truncate this trace's events."""
    visible = _event(turn=0, call=0, trace_id="t1")
    only_in_endpoint = _event(turn=0, call=1, trace_id="t1")
    backend = SimpleNamespace(
        namespace="ns", name="backend", event_name=EVENT_NAME, port=9000
    )
    admission = _collect_backend_events(
        _cluster(_line(visible), json.dumps({"events": [visible, only_in_endpoint]})),
        backend,
        "s1",
        100.0,
        {"t1"},
    )
    assert sorted(event["call"] for event in admission.events) == [0, 1]
    assert admission.sources == {"log": 1, "endpoint": 2}


def test_keeps_log_events_when_the_endpoint_is_unavailable() -> None:
    visible = _event(turn=0, call=0, trace_id="t1")
    backend = SimpleNamespace(
        namespace="ns", name="backend", event_name=EVENT_NAME, port=9000
    )
    admission = _collect_backend_events(
        _cluster(_line(visible), "exec failed"), backend, "s1", 100.0, {"t1"}
    )
    assert admission.events == [visible]


def test_admits_run_scoped_backend_events_without_jaeger_trace_ids() -> None:
    run_key = "a" * 32
    event = _event(trace_id="", run_key=run_key, timestamp_unix_ns=102_000_000_000)
    backend = SimpleNamespace(
        namespace="ns", name="backend", event_name=EVENT_NAME, port=9000
    )

    admission = _collect_backend_events(
        _cluster(_line(event), json.dumps({"events": [event]})),
        backend,
        "s1",
        100.0,
        set(),
        run_key=run_key,
        end=105.0,
    )

    assert admission.events == [event]


def test_foreign_events_fail_the_trace_and_leave_a_report(tmp_path) -> None:
    """Events recorded by another trace are a contract failure, not silence."""
    foreign = _event(turn=0, call=0, trace_id="t-other")
    backend = SimpleNamespace(
        namespace="ns", name="backend", event_name=EVENT_NAME, port=9000
    )
    report = tmp_path / "data" / "backend" / "collection_report.json"
    with pytest.raises(BackendEventContractError) as failure:
        _collect_backend_events(
            _cluster(_line(foreign), "exec failed"),
            backend,
            "s1",
            100.0,
            {"t1"},
            report_path=report,
        )
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["candidates"] == 1
    assert payload["accepted"] == 0
    assert payload["rejected"] == [
        {"reason": "trace_id_not_in_current_trace", "count": 1, "detail": []}
    ]
    assert json.loads(json.dumps(failure.value.report)) == payload


def test_an_empty_backend_is_not_a_contract_failure(tmp_path) -> None:
    """No recorded event means the call never ran; validation reports that."""
    backend = SimpleNamespace(
        namespace="ns", name="backend", event_name=EVENT_NAME, port=9000
    )
    report = tmp_path / "collection_report.json"
    admission = _collect_backend_events(
        _cluster("backend ready", "exec failed"),
        backend,
        "s1",
        100.0,
        {"t1"},
        report_path=report,
    )
    assert admission.admissible and admission.events == []
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["candidates"] == 0 and payload["accepted"] == 0
