"""AppWorld adapter: run-scoped worlds and main-thread execution."""

import json
import signal
import sys
import threading
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from appworld_service import (
    AppWorldAdapter,
    ExecutionDomain,
    ExecutionOverload,
    build_handler,
    start_server,
)


def install_fake_world(monkeypatch, execute):
    created = []

    class FakeWorld:
        def __init__(self, task_id, experiment_name):
            created.append((task_id, experiment_name))
            self.task = SimpleNamespace(supervisor={"email": "tester@example.com"})

        def execute(self, code):
            return execute(code)

    monkeypatch.setitem(sys.modules, "appworld", SimpleNamespace(AppWorld=FakeWorld))
    return created


def build_adapter(tmp_path, monkeypatch, execute):
    created = install_fake_world(monkeypatch, execute)
    mapping = tmp_path / "task-map.json"
    mapping.write_text(json.dumps({"same": "task-1"}), encoding="utf-8")
    return AppWorldAdapter(str(tmp_path), str(mapping)), created


def call_request(run_key, **overrides):
    payload = {
        "session_id": "same",
        "run_key": run_key,
        "tool": "mcp__environment__calendar__list_events",
        "arguments": {},
        "turn": 0,
        "call": 0,
    }
    payload.update(overrides)
    return payload


def get_json(port, path):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as response:
        return json.loads(response.read())


def post_json(port, path, payload):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.loads(response.read())


def test_appworld_worlds_are_run_scoped(tmp_path, monkeypatch):
    adapter, created = build_adapter(
        tmp_path, monkeypatch, lambda code: json.dumps({"ok": True})
    )
    for key in ("a" * 32, "b" * 32):
        reply = adapter.execute(call_request(key))
        assert reply["ok"]
    assert len(created) == 2
    assert created[0][1] != created[1][1]
    assert len(adapter.worlds) == 2
    assert all(event["queue_wait_ms"] >= 0 for event in adapter.events)


def test_execution_domain_runs_tool_calls_on_the_main_thread():
    """AppWorld installs SIGALRM handlers, so the call must be on the main thread."""
    domain = ExecutionDomain(capacity=1)
    seen = {}

    def work():
        seen["thread"] = threading.current_thread()
        signal.signal(signal.SIGALRM, lambda *_: None)
        signal.alarm(0)
        return "ok"

    results = []
    submitter = threading.Thread(target=lambda: results.append(domain.run(work, wait_seconds=5)))
    submitter.start()
    domain.serve_forever(max_jobs=1)
    submitter.join(timeout=5)

    assert results == ["ok"]
    assert seen["thread"] is threading.main_thread()


def test_execution_domain_refuses_work_it_cannot_admit():
    domain = ExecutionDomain(capacity=1)
    with pytest.raises(ExecutionOverload):
        domain.run(lambda: "never runs", wait_seconds=0.01)
    # The abandoned job still occupies the single slot; a second call is
    # refused immediately instead of queueing without bound.
    with pytest.raises(ExecutionOverload):
        domain.run(lambda: "never runs", wait_seconds=0.01)
    health = domain.health()
    assert health["rejected"] == 2
    assert health["queue_depth"] == 1
    with pytest.raises(ValueError):
        ExecutionDomain(capacity=0)


def test_health_answers_while_a_tool_call_executes(tmp_path, monkeypatch):
    """Only execution is serialized; the HTTP server keeps serving."""
    started = threading.Event()
    release = threading.Event()

    def execute(code):
        started.set()
        assert release.wait(timeout=5)
        return json.dumps({"ok": True})

    adapter, _ = build_adapter(tmp_path, monkeypatch, execute)
    domain = ExecutionDomain(capacity=2)
    server = start_server("127.0.0.1", 0, build_handler(adapter, domain))
    port = server.server_address[1]
    try:
        replies = []
        caller = threading.Thread(
            target=lambda: replies.append(
                post_json(port, "/execute", call_request("c" * 32))
            )
        )
        health = {}

        def probe():
            assert started.wait(timeout=5)
            health.update(get_json(port, "/health"))
            release.set()

        prober = threading.Thread(target=probe)
        caller.start()
        prober.start()
        domain.serve_forever(max_jobs=1)
        caller.join(timeout=5)
        prober.join(timeout=5)

        assert replies and replies[0]["ok"]
        assert health["event_fields"]
        # The probe was answered while the call held the execution domain.
        assert health["execution_domain"]["in_flight"] == 1
    finally:
        server.shutdown()
        server.server_close()
