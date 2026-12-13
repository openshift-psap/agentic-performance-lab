"""Example Hermes plugin that writes privacy-filtered replay telemetry JSONL."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from atexit import register as register_exit_handler
from pathlib import Path
from typing import Callable, Mapping, Protocol

SCHEMA = "agentic-performance-lab.hermes-observer.v1"
_OUTPUT_LOCK = threading.Lock()
_WARMUP_STATE_LOCK = threading.Lock()
_OUTPUT_PATH: str | None = None
_OUTPUT_FD: int | None = None
_WARNED_MISSING_PATH = False
_LOG = logging.getLogger(__name__)
_SAFE_STRING_FIELDS = (
    "session_id",
    "conversation_id",
    "turn_id",
    "task_id",
    "api_request_id",
    "tool_call_id",
    "tool_name",
    "status",
    "error_type",
    "model",
    "provider",
    "api_mode",
)
_SAFE_NUMBER_FIELDS = (
    "api_call_count",
    "approx_input_tokens",
    "request_char_count",
    "duration_ms",
)
_SAFE_BOOL_FIELDS = ("warmup",)
_OBSERVER_HOOKS = (
    "pre_llm_call",
    "post_llm_call",
    "pre_api_request",
    "post_api_request",
    "api_request_error",
    "on_tool_start",
    "post_tool_call",
)


class ObserverContext(Protocol):
    """Registration surface exposed to Hermes Python plugins."""

    def register_hook(self, name: str, callback: Callable[..., None]) -> None:
        """Register a callback for one Hermes lifecycle event."""


def _observer_record(hook: str, fields: Mapping[str, object]) -> dict[str, object]:
    """Build one allowlisted event without copying prompt or tool content."""
    record: dict[str, object] = {
        "schema": SCHEMA,
        "agent": "hermes",
        "hook": hook,
        "timestamp_unix_ns": time.time_ns(),
        "timestamp_monotonic_ns": time.monotonic_ns(),
    }
    for field_name in _SAFE_STRING_FIELDS:
        value = fields.get(field_name)
        if isinstance(value, str) and value:
            record[field_name] = value
    for field_name in _SAFE_NUMBER_FIELDS:
        value = fields.get(field_name)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            record[field_name] = value
    for field_name in _SAFE_BOOL_FIELDS:
        value = fields.get(field_name)
        if isinstance(value, bool):
            record[field_name] = value
    usage = fields.get("usage")
    if isinstance(usage, Mapping):
        safe_usage = {
            key: usage[key]
            for key in ("input_tokens", "output_tokens", "total_tokens")
            if isinstance(usage.get(key), int)
            and not isinstance(usage.get(key), bool)
        }
        if safe_usage:
            record["usage"] = safe_usage
    return record


class HermesExample:
    """Register passive timing hooks and write a sanitized JSONL event stream."""

    def __init__(self) -> None:
        self._warmup_by_turn: dict[tuple[str, str], bool] = {}
        self._warmup_lock = threading.Lock()

    def register(self, context: ObserverContext) -> None:
        """Connect the example's observers to the Hermes plugin context."""
        for hook in _OBSERVER_HOOKS:
            context.register_hook(hook, self._callback_for(hook))
        context.register_hook("on_session_end", self._clear_session_state)

    def _callback_for(self, hook: str) -> Callable[..., None]:
        def callback(**fields: object) -> None:
            self._write_event(hook, **fields)

        return callback

    def _write_event(self, hook: str, **fields: object) -> None:
        global _WARNED_MISSING_PATH
        configured_path = os.environ.get("TRACE_REPLAY_TELEMETRY_FILE", "").strip()
        if not configured_path:
            if not _WARNED_MISSING_PATH:
                _LOG.warning(
                    "TRACE_REPLAY_TELEMETRY_FILE is unset; Hermes telemetry events are skipped"
                )
                _WARNED_MISSING_PATH = True
            return

        turn_key = self._turn_key(fields)
        event_fields = dict(fields)
        if turn_key is not None:
            with self._warmup_lock:
                if hook == "pre_llm_call":
                    user_message = fields.get("user_message")
                    self._warmup_by_turn[turn_key] = (
                        isinstance(user_message, str)
                        and any(
                            line.strip() == "REPLAY_WARMUP=1"
                            for line in user_message.splitlines()[:3]
                        )
                    )
                event_fields["warmup"] = self._warmup_by_turn.get(turn_key, False)
                if hook == "post_llm_call":
                    self._warmup_by_turn.pop(turn_key, None)

        record = _observer_record(hook, event_fields)
        encoded_record = (json.dumps(record, separators=(",", ":")) + "\n").encode(
            "utf-8"
        )
        try:
            with _OUTPUT_LOCK:
                file_descriptor = _open_output(Path(configured_path).expanduser())
                remaining = memoryview(encoded_record)
                while remaining:
                    written = os.write(file_descriptor, remaining)
                    if written <= 0:
                        raise OSError("short write while recording Hermes telemetry")
                    remaining = remaining[written:]
        except OSError as exc:
            with _OUTPUT_LOCK:
                _close_output()
            _LOG.warning(
                "could not write Hermes replay telemetry to %s: %s",
                configured_path,
                exc,
            )

    @staticmethod
    def _turn_key(fields: Mapping[str, object]) -> tuple[str, str] | None:
        session_id = fields.get("session_id")
        turn_id = fields.get("turn_id")
        if isinstance(session_id, str) and isinstance(turn_id, str):
            return session_id, turn_id
        return None

    def _clear_session_state(self, **fields: object) -> None:
        session_id = fields.get("session_id")
        if not isinstance(session_id, str):
            return
        with self._warmup_lock:
            for turn_key in tuple(self._warmup_by_turn):
                if turn_key[0] == session_id:
                    self._warmup_by_turn.pop(turn_key, None)


def _open_output(output_path: Path) -> int:
    global _OUTPUT_FD, _OUTPUT_PATH
    normalized_path = str(output_path)
    if _OUTPUT_FD is not None and _OUTPUT_PATH == normalized_path:
        return _OUTPUT_FD
    _close_output()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _OUTPUT_FD = os.open(output_path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
    _OUTPUT_PATH = normalized_path
    return _OUTPUT_FD


def _close_output() -> None:
    global _OUTPUT_FD, _OUTPUT_PATH
    if _OUTPUT_FD is not None:
        os.close(_OUTPUT_FD)
    _OUTPUT_FD = None
    _OUTPUT_PATH = None


def register(context: ObserverContext) -> None:
    """Hermes plugin entry point."""
    HermesExample().register(context)


register_exit_handler(_close_output)
