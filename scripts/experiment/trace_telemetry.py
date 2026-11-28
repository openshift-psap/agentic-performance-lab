"""Jaeger filtering and trace-derived telemetry helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from trace_replay_sim.jaeger_export import compute_timing_segments, extract_per_turn


def load_traces(path: Path) -> list[dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return payload if isinstance(payload, list) else []


def has_session(trace: dict[str, Any], session_id: str) -> bool:
    return session_id in json.dumps(trace, separators=(",", ":"))


def overlaps_window(trace: dict[str, Any], start_us: int, end_us: int) -> bool:
    for span in trace.get("spans") or []:
        span_start = int(span.get("startTime") or 0)
        span_end = span_start + int(span.get("duration") or 0)
        if span_start <= end_us and span_end >= start_us:
            return True
    return False


def rewrite_filtered_jaeger(
    trace_dir: Path,
    raw: list[dict[str, Any]],
    session_id: str,
    start_us: int,
    end_us: int,
) -> list[dict[str, Any]]:
    """Keep this driver invocation's traces and rewrite derived telemetry."""
    traces_dir = trace_dir / "data/shell/traces"
    edge_path = trace_dir / "data/shell/mock_edges.jsonl"
    edge_trace_ids: set[str] = set()
    warmup_trace_ids: set[str] = set()
    if edge_path.exists():
        for line in edge_path.read_text(encoding="utf-8").splitlines():
            try:
                edge = json.loads(line)
                edge_trace_id = str(edge.get("trace_id") or "")
            except json.JSONDecodeError:
                continue
            if edge_trace_id:
                if edge.get("warmup"):
                    warmup_trace_ids.add(edge_trace_id)
                else:
                    edge_trace_ids.add(edge_trace_id)
    # A session can be retried, so an old mock edge is not sufficient identity.
    # Anchor Jaeger data to this driver's session and execution interval first;
    # edge IDs are only a narrowing hint.
    interval_traces = [
        trace
        for trace in raw
        if has_session(trace, session_id) and overlaps_window(trace, start_us, end_us)
    ]
    if edge_trace_ids:
        narrowed = [
            trace
            for trace in interval_traces
            if str(trace.get("traceID") or "") in edge_trace_ids
        ]
        filtered = narrowed or interval_traces
    else:
        filtered = interval_traces
    warmup_filtered = [
        trace for trace in raw if str(trace.get("traceID") or "") in warmup_trace_ids
    ]
    (traces_dir / "raw_traces.json").write_text(
        json.dumps(filtered, indent=2), encoding="utf-8"
    )
    (traces_dir / "warmup_raw_traces.json").write_text(
        json.dumps(warmup_filtered, indent=2), encoding="utf-8"
    )
    per_turn, per_tool, sessions = extract_per_turn(filtered)
    (traces_dir / "per_turn_segments.json").write_text(
        json.dumps(per_turn, indent=2), encoding="utf-8"
    )
    (traces_dir / "per_tool_segments.json").write_text(
        json.dumps(per_tool, indent=2), encoding="utf-8"
    )
    (traces_dir / "session_summary.json").write_text(
        json.dumps(sessions, indent=2), encoding="utf-8"
    )
    (traces_dir / "timing_segments.json").write_text(
        json.dumps(compute_timing_segments(filtered), indent=2), encoding="utf-8"
    )
    return filtered


def first_openshell_action_ms(
    traces: list[dict[str, Any]],
) -> float | None:
    """Return the first real OpenClaw-to-OpenShell action span."""
    candidates: list[tuple[int, float]] = []
    for payload in traces:
        for span in payload.get("spans") or []:
            if span.get("operationName") != "openclaw.exec":
                continue
            try:
                candidates.append(
                    (
                        int(span.get("startTime") or 0),
                        float(span.get("duration") or 0.0) / 1000.0,
                    )
                )
            except (TypeError, ValueError):
                continue
    return (
        round(min(candidates, key=lambda item: item[0])[1], 3) if candidates else None
    )


def conversational_trace(trace_dir: Path) -> bool:
    """True when the recorded session has zero tool calls."""
    try:
        payload = json.loads(
            (trace_dir / "input_corpus.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        return False
    sessions = payload.get("sessions") or []
    if len(sessions) != 1:
        return False
    return not any(turn.get("tool_calls") for turn in sessions[0].get("turns") or [])
