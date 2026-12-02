import json
from types import SimpleNamespace

import pytest

from experiment.trace_dispatcher import TraceDispatcher


def test_run_summary_propagates_failed_trace(tmp_path, monkeypatch):
    dispatcher = TraceDispatcher.__new__(TraceDispatcher)
    dispatcher.args = SimpleNamespace(
        out=tmp_path,
        execution_workers=1,
        tool_cpu_ids=[],
        tool_cgroup_quota=None,
        job_dispatch_interval=0,
        target_nodes=["node-a"],
    )
    dispatcher.fleet = SimpleNamespace(
        agent_bindings=[("agent", "workspace", "node-a")], warm_pool_size=0
    )
    dispatcher.experiment = SimpleNamespace(queue=[{"session": "s"}])
    dispatcher.errors_path = tmp_path / "errors.jsonl"
    monkeypatch.setattr(
        dispatcher, "_run_one", lambda position, item: {"ok": False}
    )

    with pytest.raises(RuntimeError, match="1 traces failed"):
        dispatcher.run_all()

    summary = json.loads((tmp_path / "run_summary.json").read_text())
    assert (summary["total"], summary["completed"], summary["failed"]) == (1, 0, 1)
