"""Concurrency analysis: session overlap from measured driver windows."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import CONCURRENCY_SCHEMA


def write_concurrency_timeline(rows: list[dict[str, Any]], out: Path) -> dict[str, Any]:
    """Measure session overlap from driver windows, not requested workers."""
    events: list[tuple[float, int, str]] = []
    missing: list[str] = []
    for row in rows:
        try:
            start = float(row["measured_start_unix"])
            end = float(row["measured_end_unix"])
        except (KeyError, TypeError, ValueError):
            missing.append(str(row.get("trace") or ""))
            continue
        if end <= start:
            missing.append(str(row.get("trace") or ""))
            continue
        trace = str(row.get("trace") or "")
        events.extend(((start, 1, trace), (end, -1, trace)))
    events.sort(key=lambda event: (event[0], event[1]))
    intervals: list[dict[str, Any]] = []
    active = 0
    previous_time: float | None = None
    for timestamp, change, trace in events:
        if previous_time is not None and timestamp > previous_time:
            intervals.append({
                "start_unix": previous_time, "end_unix": timestamp,
                "duration_s": timestamp - previous_time, "active_sessions": active,
            })
        active += change
        previous_time = timestamp
    wall_s = sum(interval["duration_s"] for interval in intervals)
    weighted_s = sum(interval["duration_s"] * interval["active_sessions"] for interval in intervals)
    summary = {
        "schema": CONCURRENCY_SCHEMA,
        "measured_sessions": len(events) // 2,
        "missing_session_windows": missing,
        "peak_active_sessions": max((interval["active_sessions"] for interval in intervals), default=0),
        "mean_active_sessions": weighted_s / wall_s if wall_s else 0.0,
        "wall_window_s": wall_s,
        "source": "driver summary start_unix/end_unix; excludes preparation and collection",
    }
    summary["intervals"] = intervals
    (out / "observed_concurrency.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
