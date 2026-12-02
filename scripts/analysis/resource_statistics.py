"""Resource statistics: component cgroup samples and their distributions."""

from __future__ import annotations

import csv
import math
import statistics
from bisect import bisect_left
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from .models import (
    RESOURCE_COMPONENTS,
    RESOURCE_METRICS,
    RESOURCE_STAT_NAMES,
    load,
    percentile,
)


def prom_values(path: Path) -> list[float]:
    payload = load(path, {})
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict):
        return []
    return [
        float(value)
        for series in data.get("result") or []
        for _, value in series.get("values") or []
        if value not in ("NaN", "Inf", "+Inf", "-Inf")
    ]


def cgroup_stats(
    path: Path, *, start_unix: float | None = None, end_unix: float | None = None,
) -> dict[str, float | int | None]:
    """Summarize cgroup samples in the measured driver window only."""
    optional_memory = {
        "memory_working_set_bytes": "working_set",
        "memory_inactive_file_bytes": "inactive_file",
        "memory_anon_bytes": "anon",
        "memory_file_bytes": "file",
    }
    try:
        rows = []
        extra: dict[str, list[float]] = {name: [] for name in optional_memory.values()}
        with path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                try:
                    epoch = float(row["epoch_ns"])
                    cpu = float(row["cpu_usage_usec"])
                    memory = float(row["memory_bytes"])
                except (KeyError, TypeError, ValueError):
                    # A partially interleaved sampler row must not invalidate
                    # the valid measurements around it.
                    continue
                if epoch > 0 and cpu >= 0 and memory >= 0:
                    timestamp = epoch / 1e9
                    if start_unix is not None and timestamp < start_unix:
                        continue
                    if end_unix is not None and timestamp > end_unix:
                        continue
                    rows.append((timestamp, cpu, memory))
                    for column, name in optional_memory.items():
                        value = row.get(column)
                        if value not in (None, ""):
                            try:
                                extra[name].append(float(value) / 1024 / 1024)
                            except ValueError:
                                pass
    except (OSError, UnicodeDecodeError, csv.Error):
        return {"samples": 0, "cpu_peak_cores": None, "cpu_mean_cores": None, "memory_peak_mib": None, "memory_mean_mib": None}
    if len(rows) < 2:
        return {"samples": len(rows), "cpu_peak_cores": None, "cpu_mean_cores": None, "memory_peak_mib": None, "memory_mean_mib": None}
    cpu = []
    for previous, current in zip(rows, rows[1:]):
        delta_s = current[0] - previous[0]
        delta_cpu = current[1] - previous[1]
        if delta_s > 0 and delta_cpu >= 0:
            cpu.append(delta_cpu / (delta_s * 1_000_000))
    memory = [row[2] / 1024 / 1024 for row in rows]
    result = {
        "samples": len(rows),
        "cpu_peak_cores": max(cpu) if cpu else None,
        "cpu_mean_cores": statistics.mean(cpu) if cpu else None,
        "memory_peak_mib": max(memory),
        "memory_mean_mib": statistics.mean(memory),
    }
    for name, values in extra.items():
        result[f"memory_{name}_peak_mib"] = max(values) if values else None
        result[f"memory_{name}_mean_mib"] = statistics.mean(values) if values else None
    return result


def resource_stat_fields() -> list[str]:
    """Columns carrying one statistic per resource metric, per component."""
    return [
        f"{component}_{metric}_{name}"
        for component in RESOURCE_COMPONENTS
        for metric in RESOURCE_METRICS
        for name in RESOURCE_STAT_NAMES
    ]


def resource_sample_count_fields() -> list[str]:
    return [f"{component}_{metric}_samples" for component in RESOURCE_COMPONENTS for metric in RESOURCE_METRICS]


def resource_component_status_fields() -> list[str]:
    return [f"{component}_resource_status" for component in RESOURCE_COMPONENTS]


def _epoch_ns(value: Any) -> int | None:
    try:
        number = Decimal(str(value))
        return int(number * 1_000_000) if number.is_finite() and number > 0 else None
    except (InvalidOperation, ValueError, TypeError):
        return None


def turn_resource_stats(trace_dir: Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Summarize timestamped cgroup samples within each measured model turn."""
    source = trace_dir / "data/shell/profile-v2/tables/resource_samples.csv"
    turns = load(trace_dir / "data/shell/profile-v2/per_turn.json", [])
    if not source.exists() or not isinstance(turns, list):
        return {}
    samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with source.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            component = row.get("component")
            try:
                epoch_ns = int(row.get("epoch_ns") or "")
            except (TypeError, ValueError):
                continue
            if component in RESOURCE_COMPONENTS and epoch_ns > 0:
                row["_epoch_ns"] = epoch_ns
                samples[component].append(row)
    epochs: dict[str, list[int]] = {}
    for component, component_rows in samples.items():
        component_rows.sort(key=lambda row: row["_epoch_ns"])
        previous: dict[str, int] = {}
        for row in component_rows:
            instance = str(row.get("instance") or component)
            row["_previous_epoch_ns"] = previous.get(instance)
            previous[instance] = row["_epoch_ns"]
        epochs[component] = [row["_epoch_ns"] for row in component_rows]

    result: dict[tuple[str, int], dict[str, Any]] = {}
    ambiguous: set[tuple[str, int]] = set()
    for index, turn in enumerate(turns):
        if not isinstance(turn, dict):
            continue
        try:
            key = (str(turn["trace_id"]), int(turn["turn"]))
        except (KeyError, TypeError, ValueError):
            continue
        stats: dict[str, Any] = {field: "" for field in resource_stat_fields() + resource_sample_count_fields() + resource_component_status_fields()}
        stats["resource_window_status"] = "unavailable"
        if key in result or key in ambiguous:
            ambiguous.add(key)
            result[key] = stats
            continue
        result[key] = stats
        start = _epoch_ns(turn.get("context_start_ms"))
        model_start = _epoch_ns(turn.get("model_start_ms"))
        model_end = _epoch_ns(turn.get("model_end_ms"))
        next_turn = turns[index + 1] if index + 1 < len(turns) else None
        if isinstance(next_turn, dict) and next_turn.get("trace_id") == turn.get("trace_id"):
            end = _epoch_ns(next_turn.get("context_start_ms"))
        else:
            run_start = _epoch_ns(turn.get("request_start_ms"))
            try:
                duration = Decimal(str(turn.get("harness_ms")))
                end = run_start + int(duration * 1_000_000) if run_start and duration.is_finite() and duration > 0 else None
            except (InvalidOperation, ValueError, TypeError):
                end = None
        if not all(x is not None for x in (start, model_start, model_end, end)) or not start <= model_start <= model_end <= end or end <= start:
            continue
        stats["resource_window_status"] = "bounded"
        for component in RESOURCE_COMPONENTS:
            component_rows = samples.get(component, [])
            timestamps = epochs.get(component, [])
            selected = component_rows[bisect_left(timestamps, start):bisect_left(timestamps, end)]
            selected = [row for row in selected if str(row.get("within_measured_window", "")).lower() != "false"]
            status_key = f"{component}_resource_status"
            if len({str(row.get("instance") or component) for row in selected}) > 1:
                stats[status_key] = "multiple_instances"
                continue
            stats[status_key] = "sampled" if selected else "no_samples"
            for metric in RESOURCE_METRICS:
                values = []
                for row in selected:
                    # CPU rates span the interval ending at this sample. Exclude
                    # intervals crossing the turn boundary; memory is a snapshot.
                    previous = row.get("_previous_epoch_ns")
                    if metric == "cpu_cores" and (previous is None or previous < start or previous >= row["_epoch_ns"]):
                        continue
                    try:
                        value = float(row[metric])
                    except (KeyError, TypeError, ValueError):
                        continue
                    if math.isfinite(value) and value >= 0:
                        values.append(value)
                prefix = f"{component}_{metric}"
                stats[f"{prefix}_samples"] = len(values)
                if not values:
                    continue
                stats[f"{prefix}_p50"] = round(statistics.median(values), 3)
                stats[f"{prefix}_mean"] = round(statistics.mean(values), 3)
                stats[f"{prefix}_p95"] = round(percentile(values, 0.95), 3)
                stats[f"{prefix}_peak"] = round(max(values), 3)
    return result
