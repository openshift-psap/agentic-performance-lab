"""Latency statistics: per-turn stage distributions for a run."""

from __future__ import annotations

import statistics
from typing import Any

from .models import percentile

STAGES = (
    "context_assembly_ms",
    "response_processing_ms",
    "openshell_execution_ms",
    "agent_tool_execution_ms",
)


def latency_distribution(
    rows: list[dict[str, Any]], stages: tuple[str, ...] = STAGES
) -> list[dict[str, Any]]:
    """Count and summarize each stage per workload, plus the whole run.

    Turns without a measured value are excluded from the count, so `n` reports
    the sample the statistics were computed from rather than the row count.
    """
    result: list[dict[str, Any]] = []
    for workload in ["all", *sorted({str(row["workload"]) for row in rows})]:
        selected = rows if workload == "all" else [row for row in rows if row["workload"] == workload]
        for stage in stages:
            values = []
            for row in selected:
                try:
                    values.append(float(row[stage]))
                except (KeyError, TypeError, ValueError):
                    continue
            result.append({
                "workload": workload,
                "stage": stage,
                "n": len(values),
                "mean": round(statistics.mean(values), 1) if values else "",
                "p50": round(statistics.median(values), 1) if values else "",
                "p95": round(percentile(values, 0.95), 1) if values else "",
                "min": round(min(values), 1) if values else "",
                "max": round(max(values), 1) if values else "",
            })
    return result
