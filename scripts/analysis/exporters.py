"""Export: the single per-run table and its readme."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

from .latency_statistics import latency_distribution
from .resource_statistics import resource_component_status_fields, resource_sample_count_fields, resource_stat_fields, turn_resource_stats


BUCKET_SIZE = 5
BUCKET_SOURCE_FIELDS = (
    "context_assembly_ms",
    "response_processing_ms",
    "agent_tool_execution_ms",
    "agent_container_cpu_cores_p95",
    "agent_container_memory_mib_p95",
    "openclaw_gateway_cpu_cores_p95",
    "openclaw_gateway_memory_mib_p95",
    "openshell_sandbox_cpu_cores_p95",
    "openshell_sandbox_memory_mib_p95",
)
BUCKET_FIELDS = (
    "turn_bucket", "bucket_first_turn", "bucket_last_turn", "bucket_turn_count",
    *(f"{field}_buckets" for field in BUCKET_SOURCE_FIELDS),
)


def _add_turn_buckets(rows: list[dict[str, Any]]) -> None:
    """Assign consecutive groups of up to five turns within each trajectory."""
    by_trace: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_trace.setdefault(str(row["trace"]), []).append(row)
    for trace, trace_rows in by_trace.items():
        try:
            ordered = sorted(trace_rows, key=lambda row: int(row["turn"]))
            turn_numbers = [int(row["turn"]) for row in ordered]
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"cannot bucket trace {trace}: invalid turn number") from None
        if len(set(turn_numbers)) != len(turn_numbers):
            raise ValueError(f"cannot bucket trace {trace}: duplicate turn numbers")
        for bucket_index, position in enumerate(range(0, len(ordered), BUCKET_SIZE)):
            bucket = ordered[position:position + BUCKET_SIZE]
            length = len(bucket)
            maxima: dict[str, float | str] = {}
            for field in BUCKET_SOURCE_FIELDS:
                values = []
                for row in bucket:
                    try:
                        value = float(row[field])
                    except (KeyError, TypeError, ValueError):
                        break
                    if not math.isfinite(value):
                        break
                    values.append(value)
                maxima[f"{field}_buckets"] = max(values) if len(values) == len(bucket) else ""
            for row in bucket:
                row.update({
                    "turn_bucket": bucket_index + 1,
                    "bucket_first_turn": int(bucket[0]["turn"]),
                    "bucket_last_turn": int(bucket[-1]["turn"]),
                    "bucket_turn_count": length,
                    **maxima,
                })


def _ordered_agent_turns(
    items: list[dict[str, str]], *, trace: str
) -> list[dict[str, str]]:
    """Order native measurements by their explicit replay index when present."""
    raw_indices = [str(item.get("replay_index") or "").strip() for item in items]
    if not any(raw_indices):
        return items
    if any(not raw_index for raw_index in raw_indices):
        raise ValueError(f"cannot export trace {trace}: incomplete replay_index values")
    try:
        indexed_items = [
            (int(raw_index), item) for raw_index, item in zip(raw_indices, items)
        ]
    except ValueError:
        raise ValueError(f"cannot export trace {trace}: invalid replay_index value") from None
    indices = [index for index, _ in indexed_items]
    if any(index < 0 for index in indices) or len(set(indices)) != len(indices):
        raise ValueError(f"cannot export trace {trace}: replay_index values must be unique and non-negative")
    return [item for _, item in sorted(indexed_items, key=lambda pair: pair[0])]


def write_combined_tables(experiment: Path, rows: list[dict[str, Any]], out: Path) -> None:
    """Write the one exported table of a run: per turn, all traces, with resource distributions."""
    fields = [
        *BUCKET_FIELDS,
        "trace", "session_id", "workload", "agent", "measurement_source",
        "trace_id", "turn", "replay_index", "agent_turn_id",
        "context_assembly_ms", "response_processing_ms", "openshell_execution_ms",
        "agent_tool_execution_ms",
        "input_tokens", "output_tokens", "prompt_chars", "request_bytes",
        "input_messages", "input_message_chars", "tool_count",
        *resource_stat_fields(),
        "resource_window_status", *resource_sample_count_fields(), *resource_component_status_fields(),
    ]
    combined: list[dict[str, Any]] = []
    for summary in rows:
        trace_dir = experiment / "traces" / str(summary["trace"])
        source = trace_dir / "data/shell/profile-v2/tables/per_turn_latency.csv"
        if summary.get("measurement_source") == "agent_native":
            source = trace_dir / "data/shell/profile-v2/tables/agent_per_turn.csv"
            if not source.exists():
                continue
            measurement_source = "agent_native"
            stats_by_turn = {}
        elif source.exists():
            measurement_source = "jaeger"
            stats_by_turn = turn_resource_stats(trace_dir)
        else:
            continue
        with source.open(encoding="utf-8", newline="") as handle:
            items = list(csv.DictReader(handle))
        if measurement_source == "agent_native":
            items = _ordered_agent_turns(items, trace=str(summary["trace"]))
        for index, item in enumerate(items):
            try:
                replay_index = int(item["replay_index"])
            except (KeyError, TypeError, ValueError):
                replay_index = index
            record = {
                "trace": summary["trace"], "session_id": summary["session_id"],
                "workload": summary["workload"], "agent": summary["agent"],
                "measurement_source": measurement_source, **item,
            }
            record["replay_index"] = replay_index
            if measurement_source == "agent_native":
                record.update({
                    "trace_id": "",
                    "turn": replay_index,
                    "agent_turn_id": item.get("turn_id", ""),
                    "openshell_execution_ms": "",
                    "agent_tool_execution_ms": item.get("tool_execution_ms", ""),
                    "resource_window_status": "unavailable",
                })
            else:
                try:
                    resource_key = (str(item["trace_id"]), int(item["turn"]))
                except (KeyError, TypeError, ValueError):
                    resource_key = ("", -1)
                record.update(stats_by_turn.get(resource_key, {"resource_window_status": "unavailable"}))
            combined.append(record)
    _add_turn_buckets(combined)
    with (out / "per_turn_latency.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(combined)

    distribution = [
        "| workload | stage | n | mean | p50 | p95 | min | max |",
        "|---|---|---|---|---|---|---|---|",
        *[
            f"| {row['workload']} | {row['stage']} | {row['n']} | {row['mean']} | "
            f"{row['p50']} | {row['p95']} | {row['min']} | {row['max']} |"
            for row in latency_distribution(combined)
        ],
    ]
    (out / "README.md").write_text(
        "# Experiment measurement table\n\n"
        "One CSV per run: `per_turn_latency.csv`, one row per recorded model turn across every "
        "trace in the run, whether the run holds one trace or many.\n\n"
        "- Identity and sizes: `trace`, `session_id`, `workload`, `agent`, `trace_id`, `turn`, "
        "`input_tokens`, `output_tokens`, `prompt_chars`, `request_bytes`, `input_messages`, "
        "`input_message_chars`. Sizes are growth evidence, not durations.\n"
        "- `context_assembly_ms`: the observed pre-model interval from the prior tool span end "
        "(or initial harness start) to complete request-body receipt at the simulator. This "
        "includes request transfer, excludes simulated model response time, and cannot isolate "
        "preparation that overlaps the preceding tool span. Missing boundaries remain blank. "
        "The separate model-call and context-to-model-end timings remain in each trace's "
        "`per_turn_latency.csv`, alongside `context_boundary_events.csv`.\n"
        "- `response_processing_ms` and `openshell_execution_ms` keep their source-profile "
        "boundaries; `agent_tool_execution_ms` contains agent-reported tool durations and is "
        "not a sandbox-only timing; `tool_count` is the turn's recorded tool calls. Native "
        "agent turns have no Jaeger trace ID or per-turn resource window, so those fields remain "
        "blank or unavailable.\n"
        "- Resource columns summarize cgroup samples for each recorded model turn, per component "
        "(`agent_container`, `openclaw_gateway`, `openshell_sandbox`) and metric "
        "(`cpu_cores`, `memory_mib`): "
        "`p50`, `mean`, `p95`, `peak`, and sample count. The window starts at the turn's context "
        "boundary and ends at the next context boundary in that harness run, or the harness end "
        "for its last turn. CPU rates spanning a boundary are excluded; memory values are cgroup "
        "samples, including cache. Percentiles and peaks describe samples, not instantaneous maxima. "
        "A blank value means the boundary or samples are unavailable, not zero usage. "
        "`resource_window_status` is `bounded` when the window is known and `unavailable` otherwise. "
        "Component status identifies missing samples or multiple instances, which are not pooled.\n\n"
        "- Bucket columns group each recorded trajectory into consecutive groups of five turns; "
        "the last group can contain fewer. `turn_bucket`, `bucket_first_turn`, "
        "`bucket_last_turn`, and `bucket_turn_count` identify the group. Each `*_buckets` column "
        "repeats the maximum of its corresponding per-turn metric across that bucket. For CPU "
        "and memory, this is the maximum of per-turn p95 values, not a pooled bucket p95. "
        "If any turn in a bucket lacks that metric, the bucket value is blank rather than "
        "presenting an incomplete maximum.\n\n"
        "## Latency distribution\n\n"
        + "\n".join(distribution)
        + "\n\nRaw telemetry, tool spans, backend calls, concurrency intervals, and the per-trace "
        "tables stay beside each trace for audit; `*.json` siblings in this directory keep the "
        "run-level summaries.\n",
        encoding="utf-8",
    )
