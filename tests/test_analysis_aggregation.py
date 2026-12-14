from __future__ import annotations

import csv
import json
from pathlib import Path

from scripts.analysis.aggregation import summarize_trace


def write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_agent_native_profile_is_included_in_trace_summary(tmp_path: Path) -> None:
    trace = tmp_path / "trace-hermes"
    shell = trace / "data/shell"
    tables = shell / "profile-v2/tables"
    (tables.parent / "agent_profile.json").parent.mkdir(parents=True)
    (tables.parent / "agent_profile.json").write_text(
        json.dumps(
            {
                "schema": "agentic-performance-lab.agent-profile.v1",
                "agent": "hermes",
                "turns": [
                    {
                        "context_assembly_ms": 10,
                        "model_call_ms": 20,
                        "response_processing_ms": 3,
                        "tool_failures": 0,
                    }
                ],
                "tool_calls": [
                    {"duration_ms": 7, "status": "ok"},
                    {"duration_ms": 9, "status": "error"},
                ],
            }
        ),
        encoding="utf-8",
    )
    write_csv(tables / "agent_per_turn.csv", ("turn_id",), [{"turn_id": "turn-1"}])
    write_csv(tables / "agent_per_tool.csv", ("tool_call_id",), [{"tool_call_id": "tool-1"}])
    write_csv(tables / "resource_samples.csv", ("component", "epoch_ns"), [])
    write_csv(trace / "data/backend/backend_calls.csv", ("event",), [{"event": "tool"}])
    (trace / "data/backend/events.jsonl").write_text(
        json.dumps({"elapsed_ms": 11}) + "\n", encoding="utf-8"
    )
    (trace / "trace.json").write_text(
        json.dumps({"agent": "hermes", "session_id": "session-a"}),
        encoding="utf-8",
    )

    summary = summarize_trace(trace)

    assert summary["measurement_source"] == "agent_native"
    assert summary["turns"] == 1
    assert summary["tool_calls"] == 2
    assert summary["tool_errors"] == 1
    assert summary["successful_tool_calls"] == 1
    assert summary["context_total_ms"] == 10
    assert summary["model_total_ms"] == 20
    assert summary["response_total_ms"] == 3
    assert summary["sandbox_total_ms"] is None
    assert summary["per_agent_table_status"] == "complete"
