"""Collect sandbox lifecycle facts from trace artifacts."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .config import SANDBOX_REUSE_TOLERANCE_SECONDS
from .lifecycle import Facts


def sandbox_predates_trace(record: dict[str, Any], start: float) -> bool:
    """Whether a ready sandbox pod existed before this trace started."""
    created = record.get("created_unix")
    return bool(created) and float(created) < start - SANDBOX_REUSE_TOLERANCE_SECONDS


def _ready_records(pods: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        pod
        for pod in pods
        if pod.get("ready") and pod.get("created_unix") and pod.get("ready_unix")
    ]


def _slot_ready(
    trace_dir: Path,
    agent: str,
    workspace: str,
    slot: int | None,
) -> bool:
    # An assigned slot is assumed ready until the durable pool evidence says
    # otherwise; pool fill raises before dispatch, so missing evidence is not a
    # reason to downgrade the trace to a cold start.
    if slot is None:
        return False
    try:
        evidence = json.loads(
            (trace_dir.parent.parent / "warm_pool_evidence.json").read_text(
                encoding="utf-8"
            )
        )
    except (OSError, json.JSONDecodeError):
        return True
    return any(
        isinstance(record, dict)
        and record.get("status") == "ready"
        and record.get("agent") == agent
        and record.get("workspace") == workspace
        for record in evidence
    )


def collect_facts(
    *,
    trace_dir: Path,
    summary: dict[str, Any],
    records: Iterable[dict[str, Any]],
    agent: str,
    workspace: str,
    prewarm_requested: bool,
    warm_pool_slot: int | None,
    warm_pool_size: int,
    target_node: str,
    openclaw_node: str,
    conversational: bool,
    recovered: bool,
    start: float,
) -> Facts:
    """Build immutable facts from the summary, pod records, and pool evidence."""
    pods = tuple(records)
    ready = _ready_records(pods)
    warmup = summary.get("warmup") or {}
    warmup_start = float(warmup.get("start_unix") or 0.0)
    warmup_end = float(warmup.get("end_unix") or 0.0)
    created_during_warmup = bool(
        ready
        and warmup_start
        and warmup_end
        and warmup_start - 1.0 <= float(ready[0]["created_unix"]) <= warmup_end + 1.0
    )
    created_to_ready_ms = (
        round(
            max(0.0, float(ready[0]["ready_unix"]) - float(ready[0]["created_unix"]))
            * 1000.0,
            3,
        )
        if ready
        else None
    )
    return Facts(
        prewarm_requested=prewarm_requested,
        warmup_ok=warmup.get("ok") is True,
        warmup_ms=float(warmup.get("duration_ms") or 0.0),
        warmup_start_unix=warmup_start,
        warmup_end_unix=warmup_end,
        slot_ready=_slot_ready(trace_dir, agent, workspace, warm_pool_slot),
        has_ready_pod=bool(ready),
        observed_any_pod=bool(pods),
        sandbox_predates_trace=bool(ready) and sandbox_predates_trace(ready[0], start),
        new_pod_during_warmup=created_during_warmup,
        created_to_ready_ms=created_to_ready_ms,
        created_unix=float(ready[0]["created_unix"]) if ready else None,
        ready_unix=float(ready[0]["ready_unix"]) if ready else None,
        driver_ok=int(summary.get("ok") or 0) > 0,
        conversational=conversational,
        recovered=recovered,
        warm_pool_size=warm_pool_size,
        warm_pool_slot=warm_pool_slot,
        workspace=workspace,
        target_node=target_node,
        openclaw_node=openclaw_node,
        pods=pods,
    )
