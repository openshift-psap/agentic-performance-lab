"""Agent-owned telemetry adapters and the Hermes observer implementation."""

from __future__ import annotations

import csv
import json
import math
import re
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

HERMES_OBSERVER_SCHEMA = "agentic-performance-lab.hermes-observer.v1"
AGENT_PROFILE_SCHEMA = "agentic-performance-lab.agent-profile.v1"
_HERMES_HOOKS = frozenset(
    {
        "pre_llm_call",
        "post_llm_call",
        "pre_api_request",
        "post_api_request",
        "api_request_error",
        "on_tool_start",
        "post_tool_call",
    }
)


class AgentTelemetryError(ValueError):
    """An agent telemetry stream does not satisfy its declared contract."""


@dataclass(frozen=True)
class ToolMeasurement:
    """One measured tool invocation reported by an agent observer."""

    tool_call_id: str
    tool_name: str
    duration_ms: float
    status: str


@dataclass(frozen=True)
class TurnMeasurement:
    """Normalized internal timings for one agent turn."""

    agent: str
    session_id: str
    turn_id: str
    context_assembly_ms: float | None
    model_call_ms: float | None
    response_processing_ms: float | None
    tool_execution_ms: float | None
    tool_count: int
    tool_failures: int
    context_status: str
    model_status: str
    response_status: str
    tools: tuple[ToolMeasurement, ...] = field(default_factory=tuple)
    replay_index: int | None = None


class AgentTelemetryAdapter(ABC):
    """Convert one agent's observer records into shared turn measurements."""

    @abstractmethod
    def normalize(
        self, records: Iterable[Mapping[str, object]]
    ) -> tuple[TurnMeasurement, ...]:
        """Validate and normalize agent-specific telemetry records."""


@dataclass
class _ApiRequestState:
    session_id: str
    turn_id: str
    context_assembly_ms: float | None
    request_started_ns: int
    model_started_ns: int | None
    model_call_ms: float | None = None
    model_status: str = "missing_boundary"
    response_started_ns: int | None = None
    response_processing_ms: float | None = None
    tool_started_ns: dict[str, tuple[int, str]] = field(default_factory=dict)
    tool_call_ids: set[str] = field(default_factory=set)
    tools: list[ToolMeasurement] = field(default_factory=list)


@dataclass
class _TurnState:
    session_id: str
    turn_id: str
    context_started_ns: int | None = None
    started: bool = False
    completed: bool = False
    pending_response_id: str | None = None
    api_requests: list[_ApiRequestState] = field(default_factory=list)
    api_requests_by_id: dict[str, _ApiRequestState] = field(default_factory=dict)


class HermesObserverTelemetryAdapter(AgentTelemetryAdapter):
    """Normalize the sanitized JSONL records written by the Hermes plugin."""

    def normalize(
        self, records: Iterable[Mapping[str, object]]
    ) -> tuple[TurnMeasurement, ...]:
        states: dict[tuple[str, str], _TurnState] = {}
        ordered_records = sorted(
            (
                record
                for record in (self._validated_record(row) for row in records)
                if record.get("warmup") is not True
            ),
            key=lambda record: (
                str(record["session_id"]),
                str(record["turn_id"]),
                self._timestamp(record),
            ),
        )
        for record in ordered_records:
            session_id = str(record["session_id"])
            turn_id = str(record["turn_id"])
            state = states.setdefault(
                (session_id, turn_id), _TurnState(session_id, turn_id)
            )
            self._apply_event(state, record)

        ordered_requests = sorted(
            (
                request
                for state in states.values()
                for request in state.api_requests
            ),
            key=lambda request: (
                request.request_started_ns,
                request.session_id,
                request.turn_id,
            ),
        )
        return tuple(
            self._measurement(request, replay_index)
            for replay_index, request in enumerate(ordered_requests)
        )

    @staticmethod
    def _timestamp(record: Mapping[str, object]) -> int:
        timestamp = record.get("timestamp_monotonic_ns")
        if not isinstance(timestamp, int) or isinstance(timestamp, bool) or timestamp <= 0:
            raise AgentTelemetryError(
                "Hermes observer record requires a positive integer timestamp_monotonic_ns"
            )
        warmup = record.get("warmup")
        if warmup is not None and not isinstance(warmup, bool):
            raise AgentTelemetryError("Hermes observer field 'warmup' must be boolean")
        return timestamp

    @staticmethod
    def _validated_record(record: Mapping[str, object]) -> dict[str, object]:
        if record.get("schema") != HERMES_OBSERVER_SCHEMA:
            raise AgentTelemetryError(
                f"unsupported agent telemetry schema: {record.get('schema')!r}"
            )
        if record.get("agent") != "hermes":
            raise AgentTelemetryError(
                f"Hermes telemetry adapter received agent {record.get('agent')!r}"
            )
        hook = record.get("hook")
        if not isinstance(hook, str) or hook not in _HERMES_HOOKS:
            raise AgentTelemetryError(f"unsupported Hermes observer hook: {hook!r}")
        for field_name in ("session_id", "turn_id"):
            value = record.get(field_name)
            if not isinstance(value, str) or not value.strip():
                raise AgentTelemetryError(
                    f"Hermes observer record requires a non-empty {field_name}"
                )
        timestamp = HermesObserverTelemetryAdapter._timestamp(record)
        validated = dict(record)
        validated["hook"] = str(hook)
        validated["timestamp_monotonic_ns"] = timestamp
        return validated

    @staticmethod
    def _duration_ms(started_ns: int | None, ended_ns: int) -> float | None:
        if started_ns is None:
            return None
        if ended_ns < started_ns:
            raise AgentTelemetryError(
                f"Hermes observer timestamps moved backwards: {started_ns} to {ended_ns}"
            )
        return round((ended_ns - started_ns) / 1_000_000, 3)

    @staticmethod
    def _required_id(record: Mapping[str, object], field_name: str) -> str:
        value = record.get(field_name)
        if not isinstance(value, str) or not value.strip():
            raise AgentTelemetryError(
                f"Hermes {record.get('hook')!r} event requires a non-empty {field_name}"
            )
        return value

    def _apply_event(
        self, state: _TurnState, record: Mapping[str, object]
    ) -> None:
        hook = str(record["hook"])
        timestamp_ns = self._timestamp(record)

        if hook == "pre_llm_call":
            if state.started:
                raise AgentTelemetryError(
                    f"duplicate Hermes pre_llm_call for turn {state.turn_id!r}"
                )
            state.started = True
            state.context_started_ns = timestamp_ns
            return

        if hook == "post_llm_call":
            if state.started and not state.completed:
                self._close_pending_response(state, timestamp_ns)
                state.completed = True
            return

        if not state.started or state.completed:
            return

        if hook == "pre_api_request":
            self._close_pending_response(state, timestamp_ns)
            api_request_id = self._required_id(record, "api_request_id")
            if api_request_id in state.api_requests_by_id:
                raise AgentTelemetryError(
                    f"duplicate Hermes api_request_id {api_request_id!r} in turn {state.turn_id}"
                )
            context_duration = self._duration_ms(
                state.context_started_ns, timestamp_ns
            )
            request = _ApiRequestState(
                session_id=state.session_id,
                turn_id=api_request_id,
                context_assembly_ms=context_duration,
                request_started_ns=timestamp_ns,
                model_started_ns=timestamp_ns,
            )
            state.api_requests.append(request)
            state.api_requests_by_id[api_request_id] = request
            state.context_started_ns = None
            return

        if hook in {"post_api_request", "api_request_error"}:
            api_request_id = self._required_id(record, "api_request_id")
            request = state.api_requests_by_id.get(api_request_id)
            if request is None:
                raise AgentTelemetryError(
                    f"Hermes {hook} has no matching pre_api_request for {api_request_id!r}"
                )
            if request.model_started_ns is None:
                raise AgentTelemetryError(
                    f"duplicate Hermes model completion for {api_request_id!r}"
                )
            model_duration = self._duration_ms(
                request.model_started_ns, timestamp_ns
            )
            request.model_started_ns = None
            request.model_call_ms = model_duration
            if hook == "post_api_request":
                request.response_started_ns = timestamp_ns
                request.model_status = "measured"
                state.pending_response_id = api_request_id
            else:
                request.model_status = "error"
            return

        if hook == "on_tool_start":
            api_request_id = self._required_id(record, "api_request_id")
            request = state.api_requests_by_id.get(api_request_id)
            if request is None or request.model_status != "measured":
                raise AgentTelemetryError(
                    f"Hermes tool dispatch has no completed model response for {api_request_id!r}"
                )
            tool_call_id = self._required_id(record, "tool_call_id")
            if tool_call_id in request.tool_call_ids:
                raise AgentTelemetryError(
                    f"duplicate Hermes tool_call_id {tool_call_id!r} in turn {state.turn_id}"
                )
            if request.response_started_ns is not None:
                request.response_processing_ms = self._duration_ms(
                    request.response_started_ns, timestamp_ns
                )
                request.response_started_ns = None
                if state.pending_response_id == api_request_id:
                    state.pending_response_id = None
            elif request.response_processing_ms is None:
                raise AgentTelemetryError(
                    f"Hermes tool dispatch has no response-processing boundary for {api_request_id!r}"
                )
            request.tool_call_ids.add(tool_call_id)
            request.tool_started_ns[tool_call_id] = (
                timestamp_ns,
                str(record.get("tool_name") or "unknown"),
            )
            return

        if hook == "post_tool_call":
            api_request_id = self._required_id(record, "api_request_id")
            request = state.api_requests_by_id.get(api_request_id)
            if request is None:
                raise AgentTelemetryError(
                    f"Hermes tool completion has no matching model request for {api_request_id!r}"
                )
            tool_call_id = self._required_id(record, "tool_call_id")
            started = request.tool_started_ns.pop(tool_call_id, None)
            duration = self._non_negative_number(record.get("duration_ms"))
            if duration is None and started is not None:
                duration = self._duration_ms(started[0], timestamp_ns)
            if duration is None:
                raise AgentTelemetryError(
                    f"Hermes tool completion {tool_call_id!r} has no usable duration"
                )
            request.tools.append(
                ToolMeasurement(
                    tool_call_id=tool_call_id,
                    tool_name=str(
                        record.get("tool_name")
                        or (started[1] if started is not None else "unknown")
                    ),
                    duration_ms=duration,
                    status=str(record.get("status") or "unknown"),
                )
            )
            state.context_started_ns = timestamp_ns

    def _close_pending_response(
        self, state: _TurnState, timestamp_ns: int
    ) -> None:
        api_request_id = state.pending_response_id
        if api_request_id is None:
            return
        request = state.api_requests_by_id[api_request_id]
        request.response_processing_ms = self._duration_ms(
            request.response_started_ns, timestamp_ns
        )
        request.response_started_ns = None
        state.pending_response_id = None

    @staticmethod
    def _non_negative_number(value: object) -> float | None:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return None
        number = float(value)
        return round(number, 3) if math.isfinite(number) and number >= 0 else None

    @staticmethod
    def _sum(values: list[float]) -> float | None:
        return round(sum(values), 3) if values else None

    def _measurement(
        self, request: _ApiRequestState, replay_index: int
    ) -> TurnMeasurement:
        return TurnMeasurement(
            agent="hermes",
            session_id=request.session_id,
            turn_id=request.turn_id,
            context_assembly_ms=request.context_assembly_ms,
            model_call_ms=request.model_call_ms,
            response_processing_ms=request.response_processing_ms,
            tool_execution_ms=self._sum([tool.duration_ms for tool in request.tools]),
            tool_count=len(request.tools),
            tool_failures=sum(tool.status != "ok" for tool in request.tools),
            context_status=(
                "measured" if request.context_assembly_ms is not None else "missing_boundary"
            ),
            model_status=request.model_status,
            response_status=(
                "measured"
                if request.response_processing_ms is not None
                else "missing_boundary"
            ),
            tools=tuple(request.tools),
            replay_index=replay_index,
        )


def load_observer_jsonl(path: Path) -> list[dict[str, object]]:
    """Load sanitized observer rows and report malformed line numbers."""
    try:
        contents = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise AgentTelemetryError(f"cannot read observer telemetry {path}: {exc}") from exc
    return parse_observer_jsonl(contents)


def parse_observer_jsonl(contents: str) -> list[dict[str, object]]:
    """Parse observer records before deciding which run-scoped rows to persist."""
    rows: list[dict[str, object]] = []
    lines = contents.splitlines()
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AgentTelemetryError(
                f"invalid JSON on observer telemetry line {line_number}: {exc}"
            ) from exc
        if not isinstance(payload, dict):
            raise AgentTelemetryError(
                f"observer telemetry line {line_number} must be a JSON object"
            )
        rows.append(payload)
    return rows


def load_driver_agent_session_ids(path: Path) -> frozenset[str]:
    """Read the run-scoped agent sessions from measured driver requests."""
    session_ids: set[str] = set()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise AgentTelemetryError(f"cannot read driver requests {path}: {exc}") from exc
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AgentTelemetryError(
                f"invalid JSON in driver requests line {line_number}: {exc}"
            ) from exc
        if not isinstance(record, dict):
            raise AgentTelemetryError(
                f"driver requests line {line_number} must be a JSON object"
            )
        session_id = record.get("agent_session_id")
        if isinstance(session_id, str) and session_id.strip():
            session_ids.add(session_id)
    if not session_ids:
        raise AgentTelemetryError(
            "driver requests contain no agent_session_id values; use requests "
            "recorded by a driver run with an agent adapter"
        )
    return frozenset(session_ids)


def load_driver_replay_run_key(path: Path) -> str:
    """Read the single replay key shared by requests in one driver run."""
    keys: set[str] = set()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise AgentTelemetryError(f"cannot read driver requests {path}: {exc}") from exc
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AgentTelemetryError(
                f"invalid JSON in driver requests line {line_number}: {exc}"
            ) from exc
        if not isinstance(record, dict):
            raise AgentTelemetryError(
                f"driver requests line {line_number} must be a JSON object"
            )
        value = record.get("replay_run_key")
        if value:
            if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{32}", value):
                raise AgentTelemetryError(
                    f"driver requests line {line_number} has an invalid replay_run_key"
                )
            keys.add(value)
    if len(keys) > 1:
        raise AgentTelemetryError(
            "driver requests contain multiple replay_run_key values for one trace"
        )
    return next(iter(keys), "")


def write_agent_profile(
    measurements: tuple[TurnMeasurement, ...], out: Path, *, agent: str
) -> dict[str, object]:
    """Write the shared JSON profile schema for an agent telemetry stream."""
    tool_rows = [
        {"agent": agent, "session_id": turn.session_id, "turn_id": turn.turn_id, **asdict(tool)}
        for turn in measurements
        for tool in turn.tools
    ]
    profile: dict[str, object] = {
        "schema": AGENT_PROFILE_SCHEMA,
        "agent": agent,
        "turns": [
            {key: value for key, value in asdict(turn).items() if key != "tools"}
            for turn in measurements
        ],
        "tool_calls": tool_rows,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    tables = out.parent / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    turn_fields = (
        "agent", "session_id", "turn_id", "replay_index", "context_assembly_ms", "model_call_ms",
        "response_processing_ms", "tool_execution_ms", "tool_count", "tool_failures",
        "context_status", "model_status", "response_status",
    )
    with (tables / "agent_per_turn.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=turn_fields)
        writer.writeheader()
        writer.writerows(profile["turns"])
    tool_fields = (
        "agent", "session_id", "turn_id", "tool_call_id", "tool_name",
        "duration_ms", "status",
    )
    with (tables / "agent_per_tool.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=tool_fields)
        writer.writeheader()
        writer.writerows(tool_rows)
    return profile
