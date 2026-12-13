import csv
import json
from pathlib import Path

from trace_replay_sim.functional_conformance import (
    arguments_sha256,
    backend_bound_calls,
    verify_trace,
    write_report,
)


def _make_trace(tmp_path: Path, *, wrong_hash: bool = False, wrong_tool: bool = False) -> Path:
    trace = tmp_path / "trace"
    (trace / "data/shell/profile-v2/tables").mkdir(parents=True)
    (trace / "data/shell").mkdir(exist_ok=True)
    (trace / "data/appworld").mkdir(parents=True)
    session = {
        "session_id": "session-1",
        "turns": [
            {"index": 0, "tool_calls": [{"name": "TodoWrite", "arguments": {}}]},
            {"index": 1, "tool_calls": [{"name": "mcp__environment__finish", "arguments": {"access_token": "secret"}}]},
        ],
    }
    (trace / "input_corpus.json").write_text(json.dumps({"sessions": [session]}))
    (trace / "data/shell/mock_edges.jsonl").write_text(
        "\n".join(json.dumps({"session_id": "session-1", "turn_seq": i, "n_tool_calls": 1, "miss": False, "exhausted": False}) for i in range(2)) + "\n"
    )
    fields = ["turn", "prompt_boundary_ms", "sandbox_init_ms", "response_processing_ms", "tool_dispatch_overhead_ms", "openshell_exec_ms", "tool_failure_ms"]
    with (trace / "data/shell/profile-v2/tables/per_turn_efficiency.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow({"turn": 0, "prompt_boundary_ms": 10, "sandbox_init_ms": 20, "response_processing_ms": 0, "tool_dispatch_overhead_ms": 0, "openshell_exec_ms": 0, "tool_failure_ms": 0})
        writer.writerow({"turn": 1, "prompt_boundary_ms": 5, "sandbox_init_ms": 0, "response_processing_ms": 2, "tool_dispatch_overhead_ms": 3, "openshell_exec_ms": 4, "tool_failure_ms": 0})
    event = {
        "event": "appworld_tool",
        "session_id": "session-1",
        "task_id": "task-1",
        "tool": "mcp__environment__finish" if not wrong_tool else "mcp__environment__other",
        "turn": 1,
        "call": 0,
        "arguments_sha256": arguments_sha256({"access_token": "secret"}) if not wrong_hash else "bad",
    }
    (trace / "data/appworld/events.jsonl").write_text(json.dumps(event) + "\n")
    return trace


def test_functional_conformance_passes_without_persisting_secrets(tmp_path):
    trace = _make_trace(tmp_path)
    report = verify_trace(trace)
    assert report["status"] == "PASS"
    assert all("secret" not in json.dumps(check) for check in report["checks"])
    assert write_report(trace, report).exists()


def test_functional_conformance_rejects_wrong_backend_tool(tmp_path):
    report = verify_trace(_make_trace(tmp_path, wrong_tool=True))
    assert report["status"] == "FAIL"
    assert "stateful_backend_tool_sequence" in [check["name"] for check in report["checks"] if check["status"] == "FAIL"]


def test_functional_conformance_rejects_wrong_arguments(tmp_path):
    report = verify_trace(_make_trace(tmp_path, wrong_hash=True))
    assert report["status"] == "FAIL"
    assert "stateful_backend_arguments" in [check["name"] for check in report["checks"] if check["status"] == "FAIL"]


def test_functional_conformance_warns_on_empty_request_after_recorded_turns(tmp_path):
    trace = _make_trace(tmp_path)
    with (trace / "data/shell/mock_edges.jsonl").open("a") as edges_file:
        edges_file.write(json.dumps({
            "session_id": "session-1",
            "turn_seq": 2,
            "n_tool_calls": 0,
            "recorded_tool_calls": 0,
            "input_tokens": 0,
            "exhausted": True,
            "miss": False,
        }) + "\n")

    report = verify_trace(trace)

    assert report["status"] == "PASS_WITH_WARNINGS"
    assert report["passed"] is True
    assert report["observed_model_turns"] == 2
    check = next(check for check in report["checks"] if check["name"] == "empty_post_trajectory_exhaustion")
    assert check["status"] == "WARN"
    assert check["observed"] == {"requests": 1, "turn_indices": [2]}


def test_functional_conformance_rejects_nonempty_request_after_recorded_turns(tmp_path):
    trace = _make_trace(tmp_path)
    with (trace / "data/shell/mock_edges.jsonl").open("a") as edges_file:
        edges_file.write(json.dumps({
            "session_id": "session-1",
            "turn_seq": 2,
            "n_tool_calls": 0,
            "recorded_tool_calls": 0,
            "input_tokens": 1,
            "exhausted": True,
            "miss": False,
        }) + "\n")

    report = verify_trace(trace)

    assert report["status"] == "FAIL"
    failed_checks = [check["name"] for check in report["checks"] if check["status"] == "FAIL"]
    assert "model_turn_sequence" in failed_checks


def test_swe_conformance_rejects_new_missing_dependency_even_with_zero_exit(tmp_path):
    trace = tmp_path / "swe-trace"
    (trace / "data/shell/profile-v2/tables").mkdir(parents=True)
    (trace / "data/shell").mkdir(exist_ok=True)
    arguments = {"command": "python3 -m pytest tests/ | tail -3"}
    session = {"session_id": "swe-1", "swe_task": {"base_commit": "abc"},
               "turns": [{"index": 0, "tool_calls": [{"name": "mcp__environment__bash",
                                                "arguments": arguments,
                                                "recorded_result": json.dumps({"output": "2 passed", "returncode": 0})}]}]}
    (trace / "input_corpus.json").write_text(json.dumps({"sessions": [session]}))
    (trace / "data/shell/mock_edges.jsonl").write_text(json.dumps({
        "session_id": "swe-1", "turn_seq": 0, "n_tool_calls": 1,
    }) + "\n")
    fields = ["turn", "response_processing_ms", "tool_dispatch_overhead_ms",
              "openshell_exec_ms", "tool_failure_ms"]
    with (trace / "data/shell/profile-v2/tables/per_turn_efficiency.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(dict.fromkeys(fields, 0))
    event = {"event": "swebench_tool", "session_id": "swe-1", "tool": "mcp__environment__bash",
             "turn": 0, "call": 0, "arguments_sha256": arguments_sha256(arguments),
             "execution_mode": "sandbox", "sandbox_base_commit": "abc",
             "sandbox_returncode": 0, "sandbox_dependency_failure": True}
    report = verify_trace(trace, backend_kind="swebench", backend_event_name="swebench_tool",
                          backend_events=[event])
    assert report["status"] == "FAIL"
    assert "swe_dependency_failures" in [check["name"] for check in report["checks"] if check["status"] == "FAIL"]


def _verify_swe_trace(tmp_path: Path, *, sandbox_exit_codes: list[int]):
    trace = tmp_path / "swe-trace"
    (trace / "data/shell/profile-v2/tables").mkdir(parents=True)
    (trace / "data/shell").mkdir(exist_ok=True)
    arguments = [{"command": f"python3 -m pytest tests/test_{turn}.py"} for turn in range(len(sandbox_exit_codes))]
    session = {
        "session_id": "swe-1",
        "swe_task": {"base_commit": "abc"},
        "turns": [
            {"index": turn, "tool_calls": [{"name": "mcp__environment__bash",
                                            "arguments": call_arguments,
                                            "recorded_result": json.dumps({"output": "2 passed", "returncode": 0})}]}
            for turn, call_arguments in enumerate(arguments)
        ],
    }
    (trace / "input_corpus.json").write_text(json.dumps({"sessions": [session]}))
    (trace / "data/shell/mock_edges.jsonl").write_text("\n".join(json.dumps({
        "session_id": "swe-1", "turn_seq": turn, "n_tool_calls": 1,
    }) for turn in range(len(arguments))) + "\n")
    fields = ["turn", "response_processing_ms", "tool_dispatch_overhead_ms",
              "openshell_exec_ms", "tool_failure_ms"]
    with (trace / "data/shell/profile-v2/tables/per_turn_efficiency.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for turn in range(len(arguments)):
            writer.writerow({**dict.fromkeys(fields, 0), "turn": turn})
    events = [
        {"event": "swebench_tool", "session_id": "swe-1", "tool": "mcp__environment__bash",
         "turn": turn, "call": 0, "arguments_sha256": arguments_sha256(call_arguments),
         "execution_mode": "sandbox", "sandbox_base_commit": "abc",
         "sandbox_returncode": code, "sandbox_dependency_failure": False}
        for turn, (call_arguments, code) in enumerate(zip(arguments, sandbox_exit_codes))
    ]
    return verify_trace(trace, backend_kind="swebench", backend_event_name="swebench_tool",
                        backend_events=events)


def test_swe_matching_exit_codes_pass(tmp_path):
    report = _verify_swe_trace(tmp_path, sandbox_exit_codes=[0, 0])
    assert report["status"] == "PASS"
    exit_code_check = next(check for check in report["checks"] if check["name"] == "swe_recorded_exit_codes")
    assert exit_code_check["status"] == "PASS"


def test_swe_exit_code_mismatch_warns_without_failing(tmp_path):
    report = _verify_swe_trace(tmp_path, sandbox_exit_codes=[0, 1])
    assert report["status"] == "PASS_WITH_WARNINGS"
    assert report["passed"] is True
    exit_code_check = next(check for check in report["checks"] if check["name"] == "swe_recorded_exit_codes")
    assert exit_code_check["status"] == "WARN"
    assert exit_code_check["mismatched_turns"] == 1
    assert exit_code_check["mismatched_turn_indices"] == [1]
    assert "1 of 2 measured turns" in exit_code_check["details"]
    assert report["warnings"] == ["swe_recorded_exit_codes"]


def test_backend_bound_calls_excludes_local_tools():
    """A local tool such as TodoWrite never crosses the backend boundary."""
    session = {
        "turns": [
            {"index": 0, "tool_calls": [{"name": "TodoWrite", "arguments": {}}]},
            {"index": 1, "tool_calls": [{"name": "mcp__environment__finish", "arguments": {}}]},
            {"index": 2, "tool_calls": [{"name": "TodoWrite", "arguments": {}}]},
        ]
    }

    assert [call["name"] for call in backend_bound_calls(session, "appworld")] == [
        "mcp__environment__finish"
    ]


def test_backend_bound_calls_keeps_every_call_of_a_shell_backend():
    """SWE replays every recorded shell call through its backend."""
    session = {
        "turns": [
            {"index": 0, "tool_calls": [{"name": "mcp__environment__bash", "arguments": {}}]},
            {"index": 1, "tool_calls": [{"name": "TodoWrite", "arguments": {}}]},
        ]
    }

    assert len(backend_bound_calls(session, "swebench")) == 2
