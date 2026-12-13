import csv
import json

import pytest

from scripts.analysis.exporters import BUCKET_FIELDS, BUCKET_SOURCE_FIELDS, _add_turn_buckets, write_combined_tables
from scripts.analysis.resource_statistics import resource_component_status_fields, resource_sample_count_fields, resource_stat_fields

SOURCE_FIELDS = (
    "trace_id", "turn", "context_assembly_ms", "context_to_model_end_ms",
    "model_call_ms", "response_processing_ms", "openshell_execution_ms",
    "input_tokens", "output_tokens", "prompt_chars", "request_bytes",
    "input_messages", "input_message_chars", "tool_count",
)
EXPORT_FIELDS = [
    *BUCKET_FIELDS,
    "trace", "session_id", "workload", "agent", "measurement_source",
    "trace_id", "turn", "replay_index", "agent_turn_id",
    "context_assembly_ms", "response_processing_ms", "openshell_execution_ms",
    "agent_tool_execution_ms",
    "input_tokens", "output_tokens", "prompt_chars", "request_bytes",
    "input_messages", "input_message_chars", "tool_count", *resource_stat_fields(),
    "resource_window_status", *resource_sample_count_fields(), *resource_component_status_fields(),
]
SAMPLE_FIELDS = ("component", "instance", "epoch_ns", "cpu_cores", "memory_mib", "within_measured_window")


def write_trace(experiment, name, turns, samples, boundaries):
    source = experiment / "traces" / name / "data/shell/profile-v2/tables"
    source.mkdir(parents=True)
    with (source / "per_turn_latency.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SOURCE_FIELDS)
        writer.writeheader()
        writer.writerows(turns)
    with (source / "resource_samples.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SAMPLE_FIELDS)
        writer.writeheader()
        writer.writerows(samples)
    (source.parent / "per_turn.json").write_text(json.dumps(boundaries), encoding="utf-8")


def export(experiment, names):
    out = experiment / "analysis"
    out.mkdir()
    write_combined_tables(experiment, [
        {"trace": name, "session_id": name, "workload": "software_engineering_qa", "agent": name}
        for name in names
    ], out)
    with (out / "per_turn_latency.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def sample(component, ms, cpu, memory, in_window=True):
    return {"component": component, "instance": component, "epoch_ns": ms * 1_000_000,
            "cpu_cores": cpu, "memory_mib": memory, "within_measured_window": str(in_window)}


def boundary(turn, start, model_start, model_end, trace="otel-a"):
    return {"trace_id": trace, "turn": turn, "context_start_ms": start,
            "model_start_ms": model_start, "model_end_ms": model_end,
            "request_start_ms": 1000, "harness_ms": 600}


def test_resource_distributions_are_scoped_to_each_turn(tmp_path):
    experiment = tmp_path / "experiment"
    turns = [
        {"trace_id": "otel-a", "turn": 0, "context_assembly_ms": 20, "context_to_model_end_ms": 100},
        {"trace_id": "otel-a", "turn": 1, "context_assembly_ms": 30, "context_to_model_end_ms": 120},
    ]
    samples = [
        sample("openclaw_gateway", 900, "", 490, False),
        sample("openclaw_gateway", 1050, 99, 500),
        sample("openclaw_gateway", 1100, 1, 600),
        sample("openclaw_gateway", 1200, 3, 700),
        sample("openclaw_gateway", 1300, 99, 800),
        sample("openclaw_gateway", 1400, 5, 900),
        sample("openclaw_gateway", 1500, 7, 1000),
        sample("openshell_sandbox", 1100, "", 250),
        sample("openshell_sandbox", 1200, 0.5, 300),
    ]
    write_trace(experiment, "trace-a", turns, samples,
                [boundary(0, 1000, 1010, 1150), boundary(1, 1300, 1310, 1500)])
    fields, rows = export(experiment, ["trace-a"])

    assert fields == EXPORT_FIELDS
    assert rows[0]["context_assembly_ms"] == "20"
    assert rows[0]["openclaw_gateway_cpu_cores_mean"] == "2.0"
    assert rows[0]["openclaw_gateway_cpu_cores_p50"] == "2.0"
    assert rows[0]["openclaw_gateway_cpu_cores_p95"] == "3.0"
    assert rows[0]["openclaw_gateway_cpu_cores_peak"] == "3.0"
    assert rows[0]["openclaw_gateway_memory_mib_peak"] == "700.0"
    assert rows[0]["openclaw_gateway_cpu_cores_samples"] == "2"
    assert rows[0]["openshell_sandbox_cpu_cores_mean"] == "0.5"
    assert rows[1]["openclaw_gateway_cpu_cores_mean"] == "6.0"
    assert rows[1]["openclaw_gateway_memory_mib_mean"] == "900.0"
    assert rows[1]["openclaw_gateway_cpu_cores_samples"] == "2"
    assert rows[1]["resource_window_status"] == "bounded"
    assert rows[0]["context_assembly_ms_buckets"] == "30.0"
    assert rows[1]["context_assembly_ms_buckets"] == "30.0"


def test_missing_next_boundary_leaves_resource_values_blank(tmp_path):
    experiment = tmp_path / "experiment"
    turns = [{"trace_id": "otel-a", "turn": i} for i in range(2)]
    write_trace(experiment, "trace-a", turns, [sample("openclaw_gateway", 1100, 1, 500)],
                [boundary(0, 1000, 1010, 1150), boundary(1, None, 1310, 1500)])
    _, rows = export(experiment, ["trace-a"])
    assert [row["resource_window_status"] for row in rows] == ["unavailable", "unavailable"]
    assert all(row["openclaw_gateway_memory_mib_mean"] == "" for row in rows)


def test_missing_samples_remain_blank_with_zero_sample_count(tmp_path):
    experiment = tmp_path / "experiment"
    write_trace(experiment, "trace-a", [{"trace_id": "otel-a", "turn": 0}], [],
                [boundary(0, 1000, 1010, 1150)])
    _, rows = export(experiment, ["trace-a"])
    assert rows[0]["openclaw_gateway_cpu_cores_p95"] == ""
    assert rows[0]["openclaw_gateway_cpu_cores_samples"] == "0"


def test_missing_pre_model_boundary_does_not_fall_back_to_model_completion(tmp_path):
    experiment = tmp_path / "experiment"
    write_trace(experiment, "trace-a", [{"trace_id": "otel-a", "turn": 0,
                                        "context_assembly_ms": "", "context_to_model_end_ms": 900}], [],
                [boundary(0, 1000, 1010, 1150)])
    _, rows = export(experiment, ["trace-a"])
    assert rows[0]["context_assembly_ms"] == ""


def test_separate_harness_runs_do_not_include_time_between_them(tmp_path):
    experiment = tmp_path / "experiment"
    a = boundary(0, 1000, 1010, 1100, "a")
    a["harness_ms"] = 200
    b = boundary(1, 1400, 1410, 1500, "b")
    b["request_start_ms"] = 1400
    b["harness_ms"] = 200
    turns = [{"trace_id": "a", "turn": 0}, {"trace_id": "b", "turn": 1}]
    samples = [sample("openclaw_gateway", 1100, "", 100),
               sample("openclaw_gateway", 1300, 1, 9999),
               sample("openclaw_gateway", 1500, 1, 200)]
    write_trace(experiment, "trace-a", turns, samples, [a, b])
    _, rows = export(experiment, ["trace-a"])
    assert rows[0]["openclaw_gateway_memory_mib_mean"] == "100.0"
    assert rows[1]["openclaw_gateway_memory_mib_mean"] == "200.0"


def test_multiple_sandbox_instances_are_not_pooled_as_one(tmp_path):
    experiment = tmp_path / "experiment"
    a = sample("openshell_sandbox", 1100, "", 100)
    b = sample("openshell_sandbox", 1150, "", 200)
    a["instance"] = "sandbox-a"
    b["instance"] = "sandbox-b"
    write_trace(experiment, "trace-a", [{"trace_id": "otel-a", "turn": 0}], [a, b],
                [boundary(0, 1000, 1010, 1200)])
    _, rows = export(experiment, ["trace-a"])
    assert rows[0]["openshell_sandbox_resource_status"] == "multiple_instances"
    assert rows[0]["openshell_sandbox_memory_mib_mean"] == ""


def test_agent_native_turns_are_exported_without_jaeger_resource_windows(tmp_path):
    experiment = tmp_path / "experiment"
    trace_name = "trace-hermes"
    tables = experiment / "traces" / trace_name / "data/shell/profile-v2/tables"
    tables.mkdir(parents=True)
    with (tables / "agent_per_turn.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "agent", "session_id", "turn_id", "replay_index", "context_assembly_ms",
                "model_call_ms", "response_processing_ms", "tool_execution_ms",
                "tool_count", "tool_failures",
            ),
        )
        writer.writeheader()
        writer.writerows(
            [
                {"session_id": "session-a", "turn_id": "turn-2", "replay_index": 1,
                 "context_assembly_ms": 12, "model_call_ms": 22, "response_processing_ms": 4,
                 "tool_execution_ms": 9, "tool_count": 1},
                {"session_id": "session-a", "turn_id": "turn-10", "replay_index": 0,
                 "context_assembly_ms": 10, "model_call_ms": 20, "response_processing_ms": 3,
                 "tool_execution_ms": 7, "tool_count": 1},
            ]
        )
    out = experiment / "analysis"
    out.mkdir()
    write_combined_tables(
        experiment,
        [{
            "trace": trace_name,
            "session_id": "session-a",
            "workload": "customer_support_ops",
            "agent": "hermes",
            "measurement_source": "agent_native",
        }],
        out,
    )

    with (out / "per_turn_latency.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["agent_turn_id"] for row in rows] == ["turn-10", "turn-2"]
    assert [row["turn"] for row in rows] == ["0", "1"]
    assert [row["replay_index"] for row in rows] == ["0", "1"]
    assert [row["agent_tool_execution_ms"] for row in rows] == ["7", "9"]
    assert all(row["measurement_source"] == "agent_native" for row in rows)
    assert all(row["trace_id"] == "" and row["openshell_execution_ms"] == "" for row in rows)
    assert all(row["resource_window_status"] == "unavailable" for row in rows)


def _bucket_rows(trace, count):
    return [{"trace": trace, "turn": turn, **{key: turn for key in BUCKET_SOURCE_FIELDS}}
            for turn in range(count)]


def test_five_equal_buckets_repeat_the_maximum_per_metric():
    rows = _bucket_rows("a", 25)
    for row, value in zip(rows[:5], [2, 5, 10, 2, 4]):
        row["context_assembly_ms"] = value
        row["response_processing_ms"] = value * 2
        row["openclaw_gateway_cpu_cores_p95"] = value / 10
        row["openclaw_gateway_memory_mib_p95"] = value * 100
    _add_turn_buckets(rows)
    assert [row["context_assembly_ms_buckets"] for row in rows[:5]] == [10.0] * 5
    assert [row["response_processing_ms_buckets"] for row in rows[:5]] == [20.0] * 5
    assert [row["openclaw_gateway_cpu_cores_p95_buckets"] for row in rows[:5]] == [1.0] * 5
    assert [row["openclaw_gateway_memory_mib_p95_buckets"] for row in rows[:5]] == [1000.0] * 5
    assert [row["openshell_sandbox_cpu_cores_p95_buckets"] for row in rows[:5]] == [4.0] * 5
    assert [row["openshell_sandbox_memory_mib_p95_buckets"] for row in rows[:5]] == [4.0] * 5
    assert [row["turn_bucket"] for row in rows] == [b for b in range(1, 6) for _ in range(5)]


def test_twenty_turns_split_into_four_buckets_of_five():
    rows = _bucket_rows("a", 20)
    _add_turn_buckets(rows)
    assert [row["bucket_turn_count"] for row in rows] == [5] * 20
    assert [row["context_assembly_ms_buckets"] for row in rows] == [v for v in (4, 9, 14, 19) for _ in range(5)]


def test_unequal_lengths_short_traces_and_separate_trajectories():
    rows = list(reversed(_bucket_rows("a", 22))) + _bucket_rows("b", 3)
    _add_turn_buckets(rows)
    ordered = sorted((row for row in rows if row["trace"] == "a"), key=lambda row: row["turn"])
    assert [ordered[i]["bucket_turn_count"] for i in (0, 5, 10, 15, 20)] == [5, 5, 5, 5, 2]
    short = [row for row in rows if row["trace"] == "b"]
    assert [row["turn_bucket"] for row in short] == [1, 1, 1]
    assert [row["context_assembly_ms_buckets"] for row in short] == [2.0, 2.0, 2.0]


def test_missing_values_do_not_create_a_misleading_maximum():
    rows = _bucket_rows("a", 10)
    rows[1]["context_assembly_ms"] = ""
    rows[3]["openclaw_gateway_cpu_cores_p95"] = float("nan")
    _add_turn_buckets(rows)
    assert [row["context_assembly_ms_buckets"] for row in rows[:2]] == ["", ""]
    assert [row["openclaw_gateway_cpu_cores_p95_buckets"] for row in rows[2:4]] == ["", ""]
    assert [row["response_processing_ms_buckets"] for row in rows[:5]] == [4.0] * 5


def test_duplicate_turns_are_rejected():
    rows = _bucket_rows("a", 2)
    rows[1]["turn"] = 0
    with pytest.raises(ValueError, match="duplicate turn numbers"):
        _add_turn_buckets(rows)
