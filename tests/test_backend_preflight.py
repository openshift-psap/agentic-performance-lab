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

BACKEND = SimpleNamespace(namespace="aharush-agentic-cpu", name="aharush-swebench-backend", port=8092)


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
    assert "aharush-agentic-cpu/aharush-swebench-backend" in str(failure.value)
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
