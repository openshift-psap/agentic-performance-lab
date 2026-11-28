"""Log decoding for the shared backend event stream."""

from __future__ import annotations

import json
from typing import Any

from experiment.metrics import _decode_json_log_events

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
