"""Log decoding for the shared backend event stream."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

from experiment.metrics import _collect_backend_events, _decode_json_log_events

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
    events = _collect_backend_events(
        _cluster(_line(visible), json.dumps({"events": [visible, only_in_endpoint]})),
        backend,
        "s1",
        100.0,
        {"t1"},
    )
    assert sorted(event["call"] for event in events) == [0, 1]


def test_keeps_log_events_when_the_endpoint_is_unavailable() -> None:
    visible = _event(turn=0, call=0, trace_id="t1")
    backend = SimpleNamespace(
        namespace="ns", name="backend", event_name=EVENT_NAME, port=9000
    )
    events = _collect_backend_events(
        _cluster(_line(visible), "exec failed"), backend, "s1", 100.0, {"t1"}
    )
    assert events == [visible]
