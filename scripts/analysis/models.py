"""Shared vocabulary for run analysis: constants, row shapes, and primitives."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypedDict

REQUIRED_PER_AGENT_TABLES = (
    "per_turn_latency.csv", "per_turn_efficiency.csv", "per_tool_latency.csv",
    "stage_latency_summary.csv", "resource_samples.csv", "resource_summary.csv",
)

RESOURCE_COMPONENTS = ("agent_container", "openclaw_gateway", "openshell_sandbox")
RESOURCE_METRICS = ("cpu_cores", "memory_mib")
RESOURCE_STAT_NAMES = ("p50", "mean", "p95", "peak")

CONCURRENCY_SCHEMA = "agentic.trace-replay.observed-concurrency.v1"


class ConcurrencyInterval(TypedDict):
    """One wall-clock slice of the run with a constant number of live sessions."""

    start_unix: float
    end_unix: float
    duration_s: float
    active_sessions: int


class ConcurrencySummary(TypedDict):
    """Observed session overlap for one run, written to observed_concurrency.json."""

    schema: str
    measured_sessions: int
    missing_session_windows: list[str]
    peak_active_sessions: int
    mean_active_sessions: float
    wall_window_s: float
    source: str
    intervals: list[ConcurrencyInterval]


def load(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round((len(ordered) - 1) * fraction))]
