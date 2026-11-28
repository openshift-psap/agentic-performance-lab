"""Sandbox lifecycle facts, classification, and rendering."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class Scenario(Enum):
    PREWARM_COLD_FILL = "prewarm_cold_fill"
    PREWARM_WARM_REUSE_POD = "prewarm_warm_reuse_pod"
    PREWARM_WARM_REUSE = "prewarm_warm_reuse"
    PREWARM_UNAVAILABLE = "prewarm_unavailable"
    SLOT_READY = "slot_ready"
    WARM_REUSE_POD = "warm_reuse_pod"
    COLD_FALLBACK = "cold_fallback"
    WARM_REUSE = "warm_reuse"
    COLD_UNOBSERVED = "cold_unobserved"


class InitClock(Enum):
    ZERO = "zero"
    CREATE_TO_READY = "create_to_ready"


class ReadyWhen(Enum):
    WARMUP = "warmup"
    DRIVER = "driver"
    NEVER = "never"


class PrewarmStatus(Enum):
    MEASURED = "measured"
    MEASURED_OR_MISSING = "measured_or_missing"
    NOT_REQUESTED = "not_requested"


@dataclass(frozen=True)
class Facts:
    prewarm_requested: bool
    warmup_ok: bool
    warmup_ms: float
    warmup_start_unix: float
    warmup_end_unix: float
    slot_ready: bool
    has_ready_pod: bool
    observed_any_pod: bool
    sandbox_predates_trace: bool
    new_pod_during_warmup: bool
    created_to_ready_ms: float | None
    created_unix: float | None
    ready_unix: float | None
    driver_ok: bool
    conversational: bool
    recovered: bool
    warm_pool_size: int
    warm_pool_slot: int | None
    workspace: str
    target_node: str
    openclaw_node: str
    pods: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class Decision:
    mode: str
    evidence: str
    measurement: str
    init_clock: InitClock
    ready_when: ReadyWhen
    reuse_ms: float | None
    prewarm_status: PrewarmStatus
    needs_first_action: bool = False
    conversational_mode: str | None = None
    recovered_evidence: str | None = None
    recovered_measurement: str | None = None


WARM_REUSE_MEASUREMENT = (
    "already-ready warm reuse; cold sandbox initialization is absent from the "
    "measured trace path; OpenShell tool execution measured separately"
)
POOL_FILL_MEASUREMENT = (
    "sandbox filled before the measured trace; one-time pool-fill cost is in "
    "prewarm_request_ms"
)
RECOVERED_MEASUREMENT = (
    "completed-pod recovery; cold sandbox initialization is outside the measured "
    "trace path"
)

DECISIONS: dict[Scenario, Decision] = {
    Scenario.PREWARM_COLD_FILL: Decision(
        mode="cold_pool_fill",
        evidence="sandbox_pod_ready_observed_during_pool_prewarm",
        measurement=POOL_FILL_MEASUREMENT,
        init_clock=InitClock.ZERO,
        ready_when=ReadyWhen.WARMUP,
        reuse_ms=None,
        prewarm_status=PrewarmStatus.MEASURED_OR_MISSING,
        recovered_evidence="completed_pod_result_copy_after_prewarm",
        recovered_measurement=RECOVERED_MEASUREMENT,
    ),
    Scenario.PREWARM_WARM_REUSE_POD: Decision(
        mode="warm_reused",
        evidence="sandbox_pod_ready_observed_during_pool_prewarm",
        measurement=WARM_REUSE_MEASUREMENT,
        init_clock=InitClock.ZERO,
        ready_when=ReadyWhen.WARMUP,
        reuse_ms=None,
        prewarm_status=PrewarmStatus.MEASURED_OR_MISSING,
        needs_first_action=True,
        conversational_mode="warm_reused_without_prewarm",
        recovered_evidence="completed_pod_result_copy_after_prewarm",
        recovered_measurement=RECOVERED_MEASUREMENT,
    ),
    Scenario.PREWARM_WARM_REUSE: Decision(
        mode="warm_reused",
        evidence="successful_open_shell_prewarm_no_new_pod",
        measurement=WARM_REUSE_MEASUREMENT,
        init_clock=InitClock.ZERO,
        ready_when=ReadyWhen.WARMUP,
        reuse_ms=None,
        prewarm_status=PrewarmStatus.MEASURED_OR_MISSING,
        needs_first_action=True,
        conversational_mode="warm_reused_without_prewarm",
        recovered_evidence="completed_pod_result_copy_after_prewarm",
        recovered_measurement=RECOVERED_MEASUREMENT,
    ),
    Scenario.PREWARM_UNAVAILABLE: Decision(
        mode="warm_pool_unavailable",
        evidence="sandbox_pod_not_ready",
        measurement=POOL_FILL_MEASUREMENT,
        init_clock=InitClock.ZERO,
        ready_when=ReadyWhen.NEVER,
        reuse_ms=None,
        prewarm_status=PrewarmStatus.MEASURED_OR_MISSING,
    ),
    Scenario.SLOT_READY: Decision(
        mode="warm_reused",
        evidence="verified_ready_pool_slot_before_measured_trace",
        measurement=(
            "sandbox pool filled before measured request; "
            "request-to-first-action is separate"
        ),
        init_clock=InitClock.ZERO,
        ready_when=ReadyWhen.DRIVER,
        reuse_ms=None,
        prewarm_status=PrewarmStatus.MEASURED,
        needs_first_action=True,
        conversational_mode="warm_reused_without_prewarm",
        recovered_evidence="completed_pod_result_copy_after_ready_pool_fill",
        recovered_measurement=(
            "completed-pod recovery after a verified ready pool slot"
        ),
    ),
    Scenario.WARM_REUSE_POD: Decision(
        mode="warm_reused_without_prewarm",
        evidence="sandbox_pod_ready_before_trace_start",
        measurement=(
            "existing agent-scoped sandbox ready before the measured trace; "
            "OpenShell tool execution measured separately"
        ),
        init_clock=InitClock.ZERO,
        ready_when=ReadyWhen.DRIVER,
        reuse_ms=0.0,
        prewarm_status=PrewarmStatus.NOT_REQUESTED,
    ),
    Scenario.COLD_FALLBACK: Decision(
        mode="cold_fallback",
        evidence="sandbox_pod_ready_observed_without_prewarm",
        measurement=(
            "Kubernetes sandbox pod create-to-ready after warm-pool exhaustion"
        ),
        init_clock=InitClock.CREATE_TO_READY,
        ready_when=ReadyWhen.DRIVER,
        reuse_ms=None,
        prewarm_status=PrewarmStatus.NOT_REQUESTED,
        recovered_evidence="completed_pod_result_copy_without_prewarm",
    ),
    Scenario.WARM_REUSE: Decision(
        mode="warm_reused_without_prewarm",
        evidence="successful_open_shell_tool_no_new_pod",
        measurement=(
            "existing agent-scoped sandbox reused without synthetic prewarm; "
            "OpenShell tool execution measured separately"
        ),
        init_clock=InitClock.ZERO,
        ready_when=ReadyWhen.DRIVER,
        reuse_ms=0.0,
        prewarm_status=PrewarmStatus.NOT_REQUESTED,
    ),
    Scenario.COLD_UNOBSERVED: Decision(
        mode="cold_fallback_unobserved",
        evidence="sandbox_pod_not_ready",
        measurement="missing sandbox lifecycle evidence",
        init_clock=InitClock.ZERO,
        ready_when=ReadyWhen.NEVER,
        reuse_ms=None,
        prewarm_status=PrewarmStatus.NOT_REQUESTED,
    ),
}

CONVERSATIONAL_ANNOTATION: dict[str, Any] = {
    "sandbox_request_to_first_action_ms": None,
    "sandbox_request_to_first_action_measurement": (
        "not_applicable: conversational trace performed no OpenShell tool execution"
    ),
    "sandbox_reuse_ms": None,
    "sandbox_reuse_measurement": "not_applicable: no OpenShell tool execution",
    "openshell_execution": "not_applicable",
    "conversational_trace": True,
}

FIRST_ACTION_MEASUREMENT = (
    "first measured openclaw.exec span: OpenClaw request to a ready OpenShell "
    "sandbox through completion of the first real agent action"
)


def classify(facts: Facts) -> Scenario:
    """Map observed facts to one named lifecycle scenario."""
    match facts:
        case Facts(
            prewarm_requested=True, has_ready_pod=True, new_pod_during_warmup=True
        ):
            return Scenario.PREWARM_COLD_FILL
        case Facts(prewarm_requested=True, has_ready_pod=True):
            return Scenario.PREWARM_WARM_REUSE_POD
        case Facts(prewarm_requested=True, observed_any_pod=False, warmup_ok=True):
            return Scenario.PREWARM_WARM_REUSE
        case Facts(prewarm_requested=True):
            return Scenario.PREWARM_UNAVAILABLE
        case Facts(slot_ready=True):
            return Scenario.SLOT_READY
        case Facts(has_ready_pod=True, sandbox_predates_trace=True):
            return Scenario.WARM_REUSE_POD
        case Facts(has_ready_pod=True):
            return Scenario.COLD_FALLBACK
        case Facts(observed_any_pod=False, driver_ok=True):
            return Scenario.WARM_REUSE
        case _:
            return Scenario.COLD_UNOBSERVED


def _is_ready(facts: Facts, rule: ReadyWhen) -> bool:
    match rule:
        case ReadyWhen.WARMUP:
            return facts.warmup_ok
        case ReadyWhen.DRIVER:
            return facts.driver_ok
        case ReadyWhen.NEVER:
            return False


def _prewarm_status(facts: Facts, rule: PrewarmStatus) -> str:
    match rule:
        case PrewarmStatus.MEASURED:
            return "measured"
        case PrewarmStatus.MEASURED_OR_MISSING:
            return "measured" if facts.warmup_ms > 0 else "missing"
        case PrewarmStatus.NOT_REQUESTED:
            return "not_requested"


def render(facts: Facts, scenario: Scenario) -> dict[str, Any]:
    """Render the lifecycle record for one scenario."""
    decision = DECISIONS[scenario]
    conversational = facts.conversational and decision.conversational_mode is not None
    mode = (
        decision.conversational_mode
        if conversational and decision.conversational_mode
        else decision.mode
    )
    lifecycle: dict[str, Any] = {
        "schema": "agentic.trace-replay.sandbox-lifecycle.v1",
        "status": ("ready" if _is_ready(facts, decision.ready_when) else "not_ready"),
        "prewarm_requested": facts.prewarm_requested,
        "prewarm_status": _prewarm_status(facts, decision.prewarm_status),
        "prewarm_start_unix": facts.warmup_start_unix or None,
        "prewarm_end_unix": facts.warmup_end_unix or None,
        "prewarm_request_ms": round(facts.warmup_ms, 3)
        if facts.warmup_ms > 0
        else None,
        "sandbox_init_ms": (
            0.0
            if decision.init_clock is InitClock.ZERO
            else (facts.created_to_ready_ms or 0.0)
        ),
        "sandbox_reuse_ms": decision.reuse_ms,
        "sandbox_init_measurement": (
            decision.recovered_measurement
            if facts.recovered and decision.recovered_measurement
            else decision.measurement
        ),
        "provisioning_mode": mode,
        "warm_pool_size": facts.warm_pool_size,
        "warm_pool_slot": facts.warm_pool_slot,
        "readiness_evidence": (
            decision.recovered_evidence
            if facts.recovered and decision.recovered_evidence
            else decision.evidence
        ),
        "workspace": facts.workspace,
        "target_node": facts.target_node,
        "openclaw_node": facts.openclaw_node,
        "created_unix": facts.created_unix,
        "ready_unix": facts.ready_unix,
        "created_to_ready_ms": facts.created_to_ready_ms,
        "pods": sorted(facts.pods, key=lambda item: str(item.get("pod") or "")),
    }
    if conversational:
        lifecycle.update(CONVERSATIONAL_ANNOTATION)
    return lifecycle


def annotate_first_action(
    lifecycle: dict[str, Any],
    scenario: Scenario,
    first_action_ms: float | None,
    session_id: str,
) -> bool:
    """Add request-to-first-action timing for measured warm reuse."""
    if not DECISIONS[scenario].needs_first_action:
        return False
    if first_action_ms is None or first_action_ms <= 0:
        raise RuntimeError(
            "warm pool was ready but no first OpenShell action span was "
            f"captured for {session_id}"
        )
    lifecycle["sandbox_request_to_first_action_ms"] = first_action_ms
    lifecycle["sandbox_request_to_first_action_measurement"] = FIRST_ACTION_MEASUREMENT
    lifecycle["sandbox_reuse_ms"] = None
    lifecycle["sandbox_reuse_measurement"] = (
        "gateway telemetry measures request-to-first-action, not lookup alone"
    )
    return True
