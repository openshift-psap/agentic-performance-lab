"""Unit tests for pure sandbox lifecycle classification."""

from __future__ import annotations

import itertools
from dataclasses import replace

import pytest

from experiment.lifecycle import (
    DECISIONS,
    Facts,
    Scenario,
    annotate_first_action,
    classify,
    render,
)


def _facts(**overrides) -> Facts:
    base = Facts(
        prewarm_requested=False,
        warmup_ok=False,
        warmup_ms=0.0,
        warmup_start_unix=0.0,
        warmup_end_unix=0.0,
        slot_ready=False,
        has_ready_pod=False,
        observed_any_pod=False,
        sandbox_predates_trace=False,
        new_pod_during_warmup=False,
        created_to_ready_ms=None,
        created_unix=None,
        ready_unix=None,
        driver_ok=True,
        conversational=False,
        recovered=False,
        warm_pool_size=0,
        warm_pool_slot=None,
        workspace="trace-replay-ws",
        target_node="node-a",
        openclaw_node="node-a",
        pods=(),
    )
    return replace(base, **overrides)


@pytest.mark.parametrize(
    ("facts", "expected"),
    [
        (
            _facts(
                prewarm_requested=True,
                warmup_ok=True,
                has_ready_pod=True,
                observed_any_pod=True,
                new_pod_during_warmup=True,
            ),
            Scenario.PREWARM_COLD_FILL,
        ),
        (
            _facts(
                prewarm_requested=True,
                warmup_ok=True,
                has_ready_pod=True,
                observed_any_pod=True,
            ),
            Scenario.PREWARM_WARM_REUSE_POD,
        ),
        (
            _facts(prewarm_requested=True, warmup_ok=True),
            Scenario.PREWARM_WARM_REUSE,
        ),
        (
            _facts(prewarm_requested=True),
            Scenario.PREWARM_UNAVAILABLE,
        ),
        (
            _facts(prewarm_requested=True, observed_any_pod=True),
            Scenario.PREWARM_UNAVAILABLE,
        ),
        (
            _facts(slot_ready=True),
            Scenario.SLOT_READY,
        ),
        (
            _facts(has_ready_pod=True, sandbox_predates_trace=True),
            Scenario.WARM_REUSE_POD,
        ),
        (
            _facts(has_ready_pod=True, observed_any_pod=True),
            Scenario.COLD_FALLBACK,
        ),
        (
            _facts(),
            Scenario.WARM_REUSE,
        ),
        (
            _facts(observed_any_pod=True),
            Scenario.COLD_UNOBSERVED,
        ),
    ],
)
def test_classify_scenarios(facts: Facts, expected: Scenario) -> None:
    assert classify(facts) is expected


def test_every_scenario_is_reachable_and_decided() -> None:
    reachable = set()
    for (
        prewarm,
        warmup_ok,
        slot,
        ready,
        observed,
        predates,
        during,
    ) in itertools.product((False, True), repeat=7):
        scenario = classify(
            _facts(
                prewarm_requested=prewarm,
                warmup_ok=warmup_ok,
                slot_ready=slot,
                has_ready_pod=ready,
                observed_any_pod=observed,
                sandbox_predates_trace=predates,
                new_pod_during_warmup=during,
            )
        )
        assert scenario in DECISIONS
        reachable.add(scenario)
    assert reachable == set(Scenario)


def test_prewarm_cold_fill_renders_pool_fill_cost() -> None:
    facts = _facts(
        prewarm_requested=True,
        warmup_ok=True,
        warmup_ms=4200.0,
        warmup_start_unix=100.0,
        warmup_end_unix=104.2,
        has_ready_pod=True,
        observed_any_pod=True,
        new_pod_during_warmup=True,
        created_to_ready_ms=3100.0,
        created_unix=101.0,
        ready_unix=104.1,
        warm_pool_size=10,
        warm_pool_slot=1,
    )
    lifecycle = render(facts, classify(facts))
    assert lifecycle["status"] == "ready"
    assert lifecycle["provisioning_mode"] == "cold_pool_fill"
    assert lifecycle["sandbox_init_ms"] == 0.0
    assert lifecycle["prewarm_request_ms"] == 4200.0
    assert lifecycle["prewarm_status"] == "measured"
    assert lifecycle["readiness_evidence"] == (
        "sandbox_pod_ready_observed_during_pool_prewarm"
    )
    assert lifecycle["created_to_ready_ms"] == 3100.0


def test_cold_fallback_uses_create_to_ready_clock() -> None:
    facts = _facts(
        has_ready_pod=True,
        observed_any_pod=True,
        created_to_ready_ms=987.5,
        created_unix=10.0,
        ready_unix=10.9875,
    )
    lifecycle = render(facts, classify(facts))
    assert lifecycle["provisioning_mode"] == "cold_fallback"
    assert lifecycle["sandbox_init_ms"] == 987.5
    assert lifecycle["sandbox_reuse_ms"] is None


def test_warm_reuse_without_prewarm_is_ready_with_zero_init() -> None:
    facts = _facts()
    lifecycle = render(facts, classify(facts))
    assert lifecycle["status"] == "ready"
    assert lifecycle["provisioning_mode"] == "warm_reused_without_prewarm"
    assert lifecycle["sandbox_init_ms"] == 0.0
    assert lifecycle["sandbox_reuse_ms"] == 0.0


def test_driver_failure_marks_lifecycle_not_ready() -> None:
    facts = _facts(driver_ok=False)
    lifecycle = render(facts, classify(facts))
    assert lifecycle["status"] == "not_ready"


def test_prewarm_unavailable_is_never_ready() -> None:
    facts = _facts(prewarm_requested=True, driver_ok=True, observed_any_pod=True)
    lifecycle = render(facts, classify(facts))
    assert lifecycle["status"] == "not_ready"
    assert lifecycle["provisioning_mode"] == "warm_pool_unavailable"


def test_slot_ready_requires_driver_success() -> None:
    assert render(_facts(slot_ready=True), Scenario.SLOT_READY)["status"] == "ready"
    assert (
        render(_facts(slot_ready=True, driver_ok=False), Scenario.SLOT_READY)["status"]
        == "not_ready"
    )


def test_conversational_warm_reuse_marks_execution_not_applicable() -> None:
    facts = _facts(slot_ready=True, conversational=True)
    lifecycle = render(facts, classify(facts))
    assert lifecycle["provisioning_mode"] == "warm_reused_without_prewarm"
    assert lifecycle["conversational_trace"] is True
    assert lifecycle["openshell_execution"] == "not_applicable"
    assert lifecycle["sandbox_request_to_first_action_ms"] is None
    assert lifecycle["sandbox_reuse_ms"] is None


def test_recovered_trace_uses_recovery_evidence() -> None:
    facts = _facts(
        prewarm_requested=True,
        warmup_ok=True,
        warmup_ms=10.0,
        has_ready_pod=True,
        observed_any_pod=True,
        new_pod_during_warmup=True,
        recovered=True,
    )
    lifecycle = render(facts, classify(facts))
    assert lifecycle["readiness_evidence"] == (
        "completed_pod_result_copy_after_prewarm"
    )
    assert "completed-pod recovery" in lifecycle["sandbox_init_measurement"]


def test_first_action_annotation_sets_measurement() -> None:
    lifecycle = render(_facts(slot_ready=True), Scenario.SLOT_READY)
    assert annotate_first_action(lifecycle, Scenario.SLOT_READY, 123.4, "s") is True
    assert lifecycle["sandbox_request_to_first_action_ms"] == 123.4
    assert lifecycle["sandbox_reuse_ms"] is None
    assert "request-to-first-action" in lifecycle["sandbox_reuse_measurement"]


def test_first_action_annotation_raises_without_span() -> None:
    lifecycle = render(_facts(slot_ready=True), Scenario.SLOT_READY)
    with pytest.raises(RuntimeError, match="no first OpenShell action"):
        annotate_first_action(lifecycle, Scenario.SLOT_READY, None, "session-1")


def test_first_action_annotation_ignores_cold_paths() -> None:
    lifecycle = render(_facts(has_ready_pod=True), Scenario.COLD_FALLBACK)
    assert annotate_first_action(lifecycle, Scenario.COLD_FALLBACK, 5.0, "s") is False
    assert "sandbox_request_to_first_action_ms" not in lifecycle
