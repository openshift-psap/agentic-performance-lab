"""The run refuses to measure a backend that cannot declare its contract."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from experiment.sandbox_manager import assert_backend_contract
from trace_replay_sim.backend_contract import SCHEMA

BACKEND = SimpleNamespace(namespace="example-agentic-cpu", name="example-swebench-backend", port=8092)


def _cluster(health):
    class _Cluster:
        def run(self, args, check=False):
            return json.dumps(health) if "exec" in args else ""

    return _Cluster()


def _health(**overrides):
    payload = {
        "event_schema": SCHEMA,
        "event_fields": [
            "call",
            "event",
            "run_key",
            "session_id",
            "timestamp_unix_ns",
            "tool",
            "trace_id",
            "turn",
        ],
    }
    payload.update(overrides)
    return payload


def test_a_declared_backend_passes() -> None:
    health = _health()
    assert assert_backend_contract(_cluster(health), BACKEND) == health


def test_a_backend_that_predates_the_contract_is_named() -> None:
    with pytest.raises(RuntimeError) as failure:
        assert_backend_contract(_cluster({"status": "ok"}), BACKEND)
    assert "example-agentic-cpu/example-swebench-backend" in str(failure.value)
    assert "predates the event contract" in str(failure.value)


def test_a_declaration_without_identity_is_refused() -> None:
    health = _health(event_fields=["call", "event", "session_id", "tool", "turn"])
    with pytest.raises(RuntimeError) as failure:
        assert_backend_contract(_cluster(health), BACKEND)
    assert "run_key" in str(failure.value)


def test_a_declaration_from_another_schema_is_refused() -> None:
    with pytest.raises(RuntimeError) as failure:
        assert_backend_contract(_cluster(_health(event_schema="v0")), BACKEND)
    assert SCHEMA in str(failure.value)


def test_an_unreachable_backend_is_refused() -> None:
    with pytest.raises(RuntimeError) as failure:
        assert_backend_contract(_cluster({}), BACKEND)
    assert "did not answer /health" in str(failure.value)


def _workloads(spec: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(
        allocation={spec.workload: 1}, backends={spec.workload: spec}
    )


def test_a_selected_workload_without_a_backend_deployment_stops_the_run() -> None:
    from experiment.preflight_phase import verify_backends

    spec = SimpleNamespace(
        workload="personal_assistant",
        namespace="ns",
        name="acme-appworld-backend",
        service="acme-appworld-backend",
    )

    class _Cluster:
        def run(self, args, check=False):
            return "acme-appworld-backend" if "service" in args else ""

    with pytest.raises(RuntimeError, match="backend deployment is missing"):
        verify_backends(_Cluster(), _workloads(spec))


def test_a_deployed_backend_is_waited_for_and_contract_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from experiment import preflight_phase

    spec = SimpleNamespace(
        workload="appworld",
        namespace="ns",
        name="acme-appworld-backend",
        service="acme-appworld-backend",
    )
    waited = []
    checked = []

    class _Cluster:
        def run(self, args, check=False):
            return "acme-appworld-backend"

        def wait_rollout_in(self, namespace, name):
            waited.append((namespace, name))

    monkeypatch.setattr(
        preflight_phase,
        "assert_backend_contract",
        lambda cluster, backend: checked.append(backend.name),
    )

    preflight_phase.verify_backends(_Cluster(), _workloads(spec))

    assert waited == [("ns", "acme-appworld-backend")]
    assert checked == ["acme-appworld-backend"]


def _reserve_args() -> SimpleNamespace:
    from experiment.run_state import Workloads

    return SimpleNamespace(
        appworld_task_map=None,
        workloads=Workloads({}, {}, {}),
    )


def _resume() -> SimpleNamespace:
    return SimpleNamespace(agent_nodes=["node-a"])


def test_a_resume_repairs_backends_before_any_trace_was_measured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from experiment import preflight_phase

    calls = []
    monkeypatch.setattr(
        preflight_phase,
        "ensure_workload_backends",
        lambda *a, **k: calls.append("ensure") or {},
    )
    monkeypatch.setattr(
        preflight_phase, "verify_backends", lambda *a, **k: calls.append("verify")
    )
    monkeypatch.setattr(preflight_phase, "log_phase", lambda *a, **k: None)

    nodes = preflight_phase.reserve_backends(
        _reserve_args(),
        None,
        _reserve_args().workloads,
        None,
        SimpleNamespace(backend_run_id="run-1"),
        _resume(),
        None,
        True,
    )

    assert calls == ["ensure"]
    assert nodes == ["node-a"]


def test_a_resume_after_measured_traces_only_verifies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from experiment import preflight_phase

    calls = []
    monkeypatch.setattr(
        preflight_phase,
        "ensure_workload_backends",
        lambda *a, **k: calls.append("ensure") or {},
    )
    monkeypatch.setattr(
        preflight_phase, "verify_backends", lambda *a, **k: calls.append("verify")
    )

    preflight_phase.reserve_backends(
        _reserve_args(),
        None,
        _reserve_args().workloads,
        None,
        SimpleNamespace(backend_run_id="run-1"),
        _resume(),
        None,
        False,
    )

    assert calls == ["verify"]


@pytest.mark.parametrize("owned, repair, expected_restarts", [
    (True, True, 1), (True, False, 0), (False, True, 0),
])
def test_attach_preflight_restarts_only_an_owned_backend_with_explicit_repair(
    monkeypatch, owned, repair, expected_restarts,
):
    from experiment import preflight_phase

    spec = SimpleNamespace(
        workload="swe", namespace="trace-replay", name="trace-replay-swe",
        service="trace-replay-swe", deployment_mode="managed",
    )
    restarts = []

    class Cluster:
        def run(self, args, check=True):
            if "restart" in args:
                restarts.append(args)
            return "present"

        def json(self, args):
            return {"metadata": {"labels": {
                "managed-by": "trace-replay-experiment" if owned else "other",
            }}}

        def wait_rollout_in(self, namespace, name):
            pass

    def check(_cluster, _backend):
        if not restarts:
            raise RuntimeError("unhealthy")

    monkeypatch.setattr(preflight_phase, "assert_backend_contract", check)
    if expected_restarts:
        preflight_phase.verify_backends(Cluster(), _workloads(spec), restart_unhealthy=repair)
    else:
        with pytest.raises(RuntimeError, match="unhealthy"):
            preflight_phase.verify_backends(Cluster(), _workloads(spec), restart_unhealthy=repair)
    assert len(restarts) == expected_restarts
