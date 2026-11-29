import csv

from scripts.analyze_multi_agent_results import resource_stat_fields, write_combined_tables

SOURCE_FIELDS = (
    "trace_id", "turn", "context_assembly_ms", "context_to_model_end_ms",
    "model_call_ms", "response_processing_ms", "openshell_execution_ms",
    "input_tokens", "output_tokens", "prompt_chars", "request_bytes",
    "input_messages", "input_message_chars", "tool_count",
)

EXPORT_FIELDS = [
    "trace", "session_id", "workload", "agent", "trace_id", "turn",
    "context_assembly_ms", "response_processing_ms", "openshell_execution_ms",
    "input_tokens", "output_tokens", "prompt_chars", "request_bytes",
    "input_messages", "input_message_chars", "tool_count",
    *resource_stat_fields(),
]

SAMPLE_FIELDS = ("component", "epoch_ns", "cpu_cores", "memory_mib", "within_measured_window")


def write_trace(experiment, name, turns, samples):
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


def read_export(out):
    with (out / "per_turn_latency.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def test_one_export_table_uses_combined_context_boundary_and_resource_distributions(tmp_path):
    experiment = tmp_path / "experiment"
    write_trace(
        experiment,
        "trace-a",
        [{
            "trace_id": "otel-a", "turn": 3, "context_assembly_ms": 20,
            "context_to_model_end_ms": 5203, "model_call_ms": 5000,
            "response_processing_ms": 10, "openshell_execution_ms": 300,
            "input_tokens": 2000, "output_tokens": 100,
            "prompt_chars": 8000, "request_bytes": 8500,
            "input_messages": 7, "input_message_chars": 4000, "tool_count": 2,
        }],
        [
            {"component": "openclaw_gateway", "epoch_ns": 1, "cpu_cores": 1.0, "memory_mib": 500, "within_measured_window": "True"},
            {"component": "openclaw_gateway", "epoch_ns": 2, "cpu_cores": 2.0, "memory_mib": 600, "within_measured_window": "True"},
            {"component": "openclaw_gateway", "epoch_ns": 3, "cpu_cores": 3.0, "memory_mib": 700, "within_measured_window": "True"},
            {"component": "openclaw_gateway", "epoch_ns": 4, "cpu_cores": 99.0, "memory_mib": 9999, "within_measured_window": "False"},
            {"component": "openshell_sandbox", "epoch_ns": 1, "cpu_cores": 0.5, "memory_mib": 250, "within_measured_window": "True"},
        ],
    )
    out = experiment / "analysis"
    out.mkdir()
    write_combined_tables(experiment, [{
        "trace": "trace-a", "session_id": "session-a",
        "workload": "software_engineering_qa", "agent": "aharush-agent",
    }], out)

    fields, rows = read_export(out)
    assert fields == EXPORT_FIELDS
    assert [path.name for path in sorted(out.iterdir())] == ["README.md", "per_turn_latency.csv"]

    row = rows[0]
    assert row["context_assembly_ms"] == "5203"
    assert row["response_processing_ms"] == "10"
    assert row["openshell_execution_ms"] == "300"
    assert row["tool_count"] == "2"
    assert row["openclaw_gateway_cpu_cores_p50"] == "2.0"
    assert row["openclaw_gateway_cpu_cores_mean"] == "2.0"
    assert row["openclaw_gateway_cpu_cores_p95"] == "3.0"
    assert row["openclaw_gateway_cpu_cores_peak"] == "3.0"
    assert row["openclaw_gateway_memory_mib_peak"] == "700.0"
    assert row["openshell_sandbox_cpu_cores_peak"] == "0.5"
    assert row["openshell_sandbox_memory_mib_p50"] == "250.0"


def test_many_traces_still_produce_a_single_table(tmp_path):
    experiment = tmp_path / "experiment"
    for index in range(3):
        write_trace(
            experiment,
            f"trace-{index}",
            [{
                "trace_id": f"otel-{index}", "turn": 0,
                "context_assembly_ms": 5, "context_to_model_end_ms": 100 + index,
                "model_call_ms": 90, "response_processing_ms": 10,
                "openshell_execution_ms": "", "input_tokens": 10,
                "output_tokens": 5, "prompt_chars": 100, "request_bytes": 120,
                "input_messages": 1, "input_message_chars": 60, "tool_count": 0,
            }],
            [{"component": "openclaw_gateway", "epoch_ns": 1, "cpu_cores": 1.0, "memory_mib": 100, "within_measured_window": "True"}],
        )
    out = experiment / "analysis"
    out.mkdir()
    write_combined_tables(experiment, [
        {"trace": f"trace-{index}", "session_id": f"session-{index}",
         "workload": "personal_assistant", "agent": "aharush-agent"}
        for index in range(3)
    ], out)

    assert [path.name for path in sorted(out.iterdir())] == ["README.md", "per_turn_latency.csv"]
    fields, rows = read_export(out)
    assert fields == EXPORT_FIELDS
    assert [row["trace"] for row in rows] == ["trace-0", "trace-1", "trace-2"]


def test_missing_resource_samples_leave_statistics_blank(tmp_path):
    experiment = tmp_path / "experiment"
    write_trace(
        experiment,
        "trace-a",
        [{
            "trace_id": "otel-a", "turn": 0, "context_assembly_ms": 5,
            "context_to_model_end_ms": 50, "model_call_ms": 40,
            "response_processing_ms": 10, "openshell_execution_ms": "",
            "input_tokens": 10, "output_tokens": 5, "prompt_chars": 100,
            "request_bytes": 120, "input_messages": 1,
            "input_message_chars": 60, "tool_count": 0,
        }],
        [],
    )
    out = experiment / "analysis"
    out.mkdir()
    write_combined_tables(experiment, [{
        "trace": "trace-a", "session_id": "session-a",
        "workload": "personal_assistant", "agent": "aharush-agent",
    }], out)

    _, rows = read_export(out)
    assert rows[0]["openclaw_gateway_cpu_cores_p95"] == ""
    assert rows[0]["openshell_sandbox_memory_mib_peak"] == ""
