"""Unit tests for trace collection helpers."""

from __future__ import annotations

import pytest

from experiment import trace_manager


class FakeCluster:
    namespace = "ns"

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[list[str]] = []

    def run(self, args: list[str], check: bool = True) -> str:
        self.calls.append(args)
        return self.responses.pop(0)


def test_gateway_target_reads_pod_and_node_in_one_call() -> None:
    cluster = FakeCluster(["gateway-0 node-a"])
    pod, node = trace_manager._gateway_target(cluster, "app=agent-0")
    assert (pod, node) == ("gateway-0", "node-a")
    assert len(cluster.calls) == 1


def test_wait_for_results_polls_name_and_phase_together(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cluster = FakeCluster(["pod-1 Running", "", "pod-1 Succeeded"])
    monkeypatch.setattr(trace_manager.time, "sleep", lambda _: None)
    pod, completed = trace_manager._wait_for_results(cluster, "job-1")
    assert (pod, completed) == ("pod-1", True)
    assert len(cluster.calls) == 3
    first = cluster.calls[0]
    assert "jsonpath={.items[0].metadata.name} {.items[0].status.phase}" in first


def test_wait_for_results_detects_ready_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cluster = FakeCluster(["pod-1 Running", "ready"])
    monkeypatch.setattr(trace_manager.time, "sleep", lambda _: None)
    assert trace_manager._wait_for_results(cluster, "job-1") == ("pod-1", False)
    assert len(cluster.calls) == 2


def test_wait_for_results_raises_on_failed_pod() -> None:
    cluster = FakeCluster(["pod-1 Failed"])
    with pytest.raises(RuntimeError, match="entered Failed"):
        trace_manager._wait_for_results(cluster, "job-1")


def test_read_mock_edges_filters_inside_container() -> None:
    cluster = FakeCluster(['{"session_id":"s-1"}\n'])
    assert trace_manager._read_mock_edges(cluster, "mock", "s-1", None) == (
        '{"session_id":"s-1"}\n'
    )
    assert "grep -F s-1 /edges/mock_edges.jsonl" in cluster.calls[0]
    assert len(cluster.calls) == 1


def test_read_mock_edges_falls_back_to_full_read() -> None:
    cluster = FakeCluster(["", '{"session_id":"s-1"}\n'])
    assert trace_manager._read_mock_edges(cluster, "mock", "s-1", None) == (
        '{"session_id":"s-1"}\n'
    )
    assert cluster.calls[1][-2:] == ["cat", "/edges/mock_edges.jsonl"]
    assert len(cluster.calls) == 2


def test_session_edges_match_trace_id_or_run_key() -> None:
    lines = [
        '{"session_id": "s-1", "trace_id": "keep"}',
        '{"session_id": "s-1", "trace_id": "old"}',
        '{"session_id": "s-2", "trace_id": "keep"}',
        '{"session_id": "s-1", "trace_id": "", "replay_run_key": "run-1"}',
        "not json",
    ]
    assert trace_manager._session_edges("\n".join(lines), "s-1", {"keep"}) == [lines[0]]
    assert trace_manager._session_edges("\n".join(lines), "s-1", set(), "run-1") == [lines[3]]


def test_read_summary_accepts_only_objects(tmp_path) -> None:
    shell = tmp_path / "shell"
    shell.mkdir()
    (shell / "summary.json").write_text('{"ok": 1}', encoding="utf-8")
    assert trace_manager._read_summary(shell) == {"ok": 1}
    (shell / "summary.json").write_text("[1, 2]", encoding="utf-8")
    assert trace_manager._read_summary(shell) == {}
    (shell / "summary.json").unlink()
    assert trace_manager._read_summary(shell) == {}
