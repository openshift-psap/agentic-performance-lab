"""The event contract shared by workload backends and the collector.

A workload backend declares the fields it emits for a replayed call in its
``/health`` response (``event_fields``).  The collector admits an event only
when that declaration covers the required call fields and the event carries an
identity it can tie to the trace being measured:

* a Jaeger ``trace_id`` belonging to the current trace, or
* the replay ``run_key`` plus a ``timestamp_unix_ns`` inside the collection
  window.

The rule lives here and only here.  Emitters do not import this module: their
``/health`` payload is the declaration, and the collector verifies it before
the run starts (``assert_backend_contract``).  Keeping the two sides apart is
the point -- the fields are a public promise, not a private arrangement
between two files.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping, Sequence

SCHEMA = "trace-replay.backend-events.v1"

# An accepted event always says which replayed call produced it.  ``turn`` and
# ``call`` may be zero; only a missing value disqualifies the event.
REQUIRED_CALL_FIELDS: tuple[str, ...] = ("event", "session_id", "turn", "call", "tool")

# Identity alternatives, in precedence order.  A backend may rely on either
# one; the trace id is the strong identity because the controller knows the
# exact set of traces it started.
IDENTITY_RULES: tuple[tuple[str, ...], ...] = (
    ("trace_id",),
    ("run_key", "timestamp_unix_ns"),
)

IDENTITY_FIELDS: tuple[str, ...] = ("trace_id", "run_key", "timestamp_unix_ns")

# Backend and controller clocks are not synchronized.  The window is a coarse
# guard that keeps an earlier attempt's events out, not a latency measure.
WINDOW_SLACK_SECONDS = 5.0


def declared_fields(template: Mapping[str, Any]) -> list[str]:
    """The field names a backend promises for every accepted event."""
    return sorted(str(name) for name in template)


def missing_declarations(fields: Iterable[str]) -> list[str]:
    """Fields the declaration omits that the contract requires."""
    declared = set(fields)
    required = set(REQUIRED_CALL_FIELDS) | set(IDENTITY_FIELDS)
    return sorted(required - declared)


def can_prove_identity(fields: Iterable[str]) -> bool:
    """Whether a declared field set supports at least one identity rule."""
    declared = set(fields)
    return any(set(rule) <= declared for rule in IDENTITY_RULES)


def _timestamp_ns(event: Mapping[str, Any]) -> int:
    try:
        return int(event.get("timestamp_unix_ns") or 0)
    except (TypeError, ValueError):
        return 0


def _rejection(
    event: Mapping[str, Any],
    trace_ids: set[str],
    run_key: str,
    window: tuple[float, float] | None,
) -> str | None:
    """Return the reason this event is not this trace's event, or None."""
    trace_id = str(event.get("trace_id") or "")
    if trace_id:
        return None if trace_id in trace_ids else "trace_id_not_in_current_trace"
    if not run_key:
        return "no_trace_id_and_no_run_key"
    if str(event.get("run_key") or "") != run_key:
        return "run_key_mismatch"
    if window is None:
        return "run_key_without_collection_window"
    stamp = _timestamp_ns(event)
    if not stamp:
        return "missing_event_timestamp"
    start, end = window
    if not (
        (start - WINDOW_SLACK_SECONDS) * 1e9
        <= stamp
        <= (end + WINDOW_SLACK_SECONDS) * 1e9
    ):
        return "timestamp_outside_collection_window"
    return None


@dataclass(frozen=True)
class Rejection:
    """Events rejected for one reason, aggregated for the run report."""

    reason: str
    count: int
    detail: tuple[str, ...] = ()


@dataclass(frozen=True)
class Admission:
    """The collector's decision for one session's candidate events."""

    accepted: tuple[dict[str, Any], ...] = ()
    rejected: tuple[Rejection, ...] = ()
    candidates: int = 0
    sources: Mapping[str, int] = field(default_factory=dict)

    @property
    def events(self) -> list[dict[str, Any]]:
        return list(self.accepted)

    @property
    def admissible(self) -> bool:
        """True when the backend proved it emitted this trace's calls.

        A backend that recorded nothing at all is not a contract failure: the
        call never executed, and output validation reports the missing rows.
        A backend that recorded events the contract cannot tie to this trace
        is a contract failure.
        """
        return bool(self.accepted) or self.candidates == 0

    def report(self, **context: Any) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "contract": {
                "required_call_fields": list(REQUIRED_CALL_FIELDS),
                "identity_rules": [list(rule) for rule in IDENTITY_RULES],
                "window_slack_seconds": WINDOW_SLACK_SECONDS,
            },
            **context,
            "candidates": self.candidates,
            "accepted": len(self.accepted),
            "sources": dict(self.sources),
            "rejected": [asdict(rejection) for rejection in self.rejected],
        }


class BackendEventContractError(RuntimeError):
    """A backend emitted events that cannot be admitted for this trace."""

    def __init__(self, message: str, report: Mapping[str, Any]):
        super().__init__(message)
        self.report = dict(report)


def admit(
    candidates: Sequence[Mapping[str, Any]],
    *,
    trace_ids: Iterable[str],
    run_key: str = "",
    window: tuple[float, float] | None = None,
    sources: Mapping[str, int] | None = None,
) -> Admission:
    """Apply the contract to the candidate events of one session.

    Candidates are already filtered by session and event name.  Duplicate
    ``(turn, call, tool)`` keys keep the latest event, because a shared backend
    retains earlier attempts with the same dataset session.
    """
    traces = {str(value) for value in trace_ids if value}
    latest: dict[tuple[Any, Any, str], dict[str, Any]] = {}
    reasons: dict[tuple[str, tuple[str, ...]], int] = {}
    for candidate in candidates:
        event = dict(candidate)
        missing = tuple(
            name for name in REQUIRED_CALL_FIELDS if event.get(name) is None
        )
        if missing:
            key = ("missing_fields", missing)
            reasons[key] = reasons.get(key, 0) + 1
            continue
        reason = _rejection(event, traces, run_key, window)
        if reason is not None:
            key = (reason, ())
            reasons[key] = reasons.get(key, 0) + 1
            continue
        identity = (event.get("turn"), event.get("call"), str(event.get("tool") or ""))
        previous = latest.get(identity)
        if previous is None or _timestamp_ns(event) >= _timestamp_ns(previous):
            latest[identity] = event
    return Admission(
        accepted=tuple(latest.values()),
        rejected=tuple(
            Rejection(reason=reason, count=count, detail=detail)
            for (reason, detail), count in sorted(reasons.items())
        ),
        candidates=len(candidates),
        sources=dict(sources or {}),
    )
