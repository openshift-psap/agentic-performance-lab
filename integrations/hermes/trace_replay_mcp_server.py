"""Expose one run-scoped workload tool through Hermes's MCP stdio interface."""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any
from urllib.parse import urlsplit, urlunsplit

try:
    from .openshell_runtime import (
        OpenShellRuntime,
        OpenShellRuntimeError,
        active_mock_base_url,
    )
except ImportError:
    from openshell_runtime import (
        OpenShellRuntime,
        OpenShellRuntimeError,
        active_mock_base_url,
    )

MAX_MESSAGE_BYTES = 1_048_576
MAX_TOOL_DATA_BYTES = 65_536
TOOL_NAME = "execute_recorded_tool"
TOOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "session_id": {"type": "string", "minLength": 1, "maxLength": 256},
        "turn": {"type": "integer", "minimum": 0},
        "call": {"type": "integer", "minimum": 0},
        "recorded_tool_name": {"type": "string", "minLength": 1, "maxLength": 256},
        "trace_id": {"type": "string", "pattern": "^[a-f0-9]{32}$"},
        "run_key": {"type": "string", "pattern": "^[a-f0-9]{32}$"},
    },
    "required": ["session_id", "turn", "call", "recorded_tool_name"],
    "additionalProperties": False,
}


class ReplayToolError(ValueError):
    """The replay MCP request or its run-scoped backend call is invalid."""


def _service_url(path: str) -> str:
    """Append an internal route to the exact mock Service configured for this run."""
    base_url = active_mock_base_url()
    if base_url is None:
        raise ReplayToolError("Hermes is not configured for this run's in-cluster mock")
    endpoint = urlsplit(base_url)
    return urlunsplit((endpoint.scheme, endpoint.netloc, path, "", ""))


def _validated_tool_arguments(
    arguments: dict[str, object],
) -> tuple[str, int, int, str, str, str]:
    session_id = arguments.get("session_id")
    turn = arguments.get("turn")
    call_index = arguments.get("call")
    recorded_tool_name = arguments.get("recorded_tool_name")
    trace_id = arguments.get("trace_id", "")
    run_key = arguments.get("run_key", "")
    if not isinstance(session_id, str) or not session_id or len(session_id) > 256:
        raise ReplayToolError("session_id must be a non-empty string of at most 256 characters")
    if not isinstance(turn, int) or isinstance(turn, bool) or turn < 0:
        raise ReplayToolError("turn must be a non-negative integer")
    if not isinstance(call_index, int) or isinstance(call_index, bool) or call_index < 0:
        raise ReplayToolError("call must be a non-negative integer")
    if (
        not isinstance(recorded_tool_name, str)
        or not recorded_tool_name
        or len(recorded_tool_name) > 256
    ):
        raise ReplayToolError(
            "recorded_tool_name must be a non-empty string of at most 256 characters"
        )
    for field_name, value in (("trace_id", trace_id), ("run_key", run_key)):
        if not isinstance(value, str):
            raise ReplayToolError(f"{field_name} must be a string")
        if value and not re.fullmatch(r"[a-f0-9]{32}", value):
            raise ReplayToolError(f"{field_name} must be 32 lowercase hexadecimal characters")
    return session_id, turn, call_index, recorded_tool_name, trace_id, run_key


def _fetch_tool_call(arguments: dict[str, object]) -> dict[str, Any]:
    session_id, turn, call_index, tool_name, _, _ = _validated_tool_arguments(arguments)
    query = urllib.parse.urlencode(
        {
            "session_id": session_id,
            "turn": turn,
            "call": call_index,
            "tool_name": tool_name,
        }
    )
    request = urllib.request.Request(
        f"{_service_url('/v1/tool-call')}?{query}",
        headers={"Accept": "application/json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            body = response.read(MAX_TOOL_DATA_BYTES + 1)
    except (urllib.error.URLError, OSError) as exc:
        raise ReplayToolError("run mock did not return the recorded tool call") from exc
    if len(body) > MAX_TOOL_DATA_BYTES:
        raise ReplayToolError("recorded tool arguments exceed the 64 KiB limit")
    try:
        details = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ReplayToolError("run mock returned invalid recorded tool data") from exc
    if not isinstance(details, dict):
        raise ReplayToolError("run mock returned a non-object tool call")
    if (
        details.get("session_id") != session_id
        or details.get("replay_turn") != turn
        or details.get("call") != call_index
        or details.get("tool") != tool_name
    ):
        raise ReplayToolError("run mock returned a different recorded tool call")
    if not isinstance(details.get("arguments"), dict):
        raise ReplayToolError("run mock returned invalid recorded tool arguments")
    expected_workload = os.environ.get("TRACE_REPLAY_WORKLOAD", "").strip()
    expected_benchmark = os.environ.get("TRACE_REPLAY_BENCHMARK", "").strip()
    if (
        not expected_workload
        or not expected_benchmark
        or details.get("workload") != expected_workload
        or details.get("benchmark") != expected_benchmark
    ):
        raise ReplayToolError("recorded tool does not belong to this run's configured workload")
    return details


def _backend_execute_url() -> str:
    namespace = os.environ.get("TRACE_REPLAY_NAMESPACE", "").strip()
    service = os.environ.get("TRACE_REPLAY_BACKEND_SERVICE", "").strip()
    port_text = os.environ.get("TRACE_REPLAY_BACKEND_PORT", "").strip()
    if (
        not re.fullmatch(r"[a-z0-9]([-a-z0-9]*[a-z0-9])?", namespace)
        or not re.fullmatch(r"[a-z0-9]([-a-z0-9]*[a-z0-9])?", service)
    ):
        raise ReplayToolError("run-scoped workload backend Service is not configured")
    try:
        port = int(port_text)
    except ValueError as exc:
        raise ReplayToolError("TRACE_REPLAY_BACKEND_PORT must be an integer") from exc
    if not 1 <= port <= 65535:
        raise ReplayToolError("TRACE_REPLAY_BACKEND_PORT must be between 1 and 65535")
    host = f"{service}.{namespace}.svc.cluster.local:{port}"
    return f"http://{host}/execute"


def _execute_workload_tool(
    details: dict[str, Any], *, trace_id: str, run_key: str
) -> str:
    request_body: dict[str, object] = {
        "session_id": details["session_id"],
        "workload": details["workload"],
        "benchmark": details["benchmark"],
        "turn": details["turn"],
        "call": details["call"],
        "tool": details["tool"],
        "arguments": details["arguments"],
    }
    if details.get("recorded_result_bytes") is not None:
        result_size = details["recorded_result_bytes"]
        if (
            not isinstance(result_size, int)
            or isinstance(result_size, bool)
            or result_size < 0
        ):
            raise ReplayToolError("run mock returned an invalid recorded result size")
        request_body["recorded_result_bytes"] = result_size
    if trace_id:
        request_body["trace_id"] = trace_id
    if run_key:
        request_body["run_key"] = run_key
    request = urllib.request.Request(
        _backend_execute_url(),
        data=json.dumps(request_body).encode("utf-8"),
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            body = response.read(MAX_TOOL_DATA_BYTES + 1)
    except urllib.error.HTTPError as exc:
        body = exc.read(MAX_TOOL_DATA_BYTES + 1) if exc.fp else b""
        detail = body.decode("utf-8", errors="replace")[:500]
        raise ReplayToolError(f"workload backend returned HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, OSError) as exc:
        raise ReplayToolError("run-scoped workload backend could not execute the tool") from exc
    if len(body) > MAX_TOOL_DATA_BYTES:
        raise ReplayToolError("workload backend response exceeds the 64 KiB limit")
    try:
        response_body = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ReplayToolError("workload backend returned invalid JSON") from exc
    if not isinstance(response_body, dict):
        raise ReplayToolError("workload backend returned a non-object response")
    if response_body.get("ok") is False:
        error = response_body.get("error") or "workload tool execution failed"
        raise ReplayToolError(str(error)[:500])
    result = response_body.get("result", response_body.get("error", response_body))
    return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)


def _json_rpc_error(request_id: object, code: int, message: str) -> dict[str, object]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": code, "message": message},
    }


def _handle_message(message: object) -> dict[str, object] | None:
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        return _json_rpc_error(None, -32600, "invalid JSON-RPC message")
    method = message.get("method")
    request_id = message.get("id")
    if not isinstance(method, str):
        return _json_rpc_error(request_id, -32600, "method must be a string")
    if method.startswith("notifications/"):
        return None
    if method == "initialize":
        params = message.get("params")
        client_version = params.get("protocolVersion") if isinstance(params, dict) else None
        protocol_version = client_version if isinstance(client_version, str) else "2024-11-05"
        result: dict[str, object] = {
            "protocolVersion": protocol_version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "trace-replay-workload-bridge", "version": "1.0.0"},
        }
        return {"jsonrpc": "2.0", "id": request_id, "result": result}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": request_id, "result": {}}
    if method == "tools/list":
        tool = {
            "name": TOOL_NAME,
            "description": (
                "Execute the selected saved tool call against this replay run's "
                "isolated workload backend and return its result."
            ),
            "inputSchema": TOOL_SCHEMA,
        }
        return {"jsonrpc": "2.0", "id": request_id, "result": {"tools": [tool]}}
    if method == "tools/call":
        params = message.get("params")
        if not isinstance(params, dict) or params.get("name") != TOOL_NAME:
            return _json_rpc_error(request_id, -32602, "unsupported replay tool")
        arguments = params.get("arguments")
        if not isinstance(arguments, dict):
            return _json_rpc_error(request_id, -32602, "tool arguments must be an object")
        try:
            _, _, _, _, trace_id, run_key = _validated_tool_arguments(arguments)
            details = _fetch_tool_call(arguments)
            result_text = _execute_workload_tool(
                details,
                trace_id=trace_id,
                run_key=run_key,
            )
        except (ReplayToolError, OpenShellRuntimeError) as exc:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "content": [{"type": "text", "text": str(exc)}],
                    "isError": True,
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "content": [{"type": "text", "text": result_text}],
                "isError": False,
            },
        }
    return _json_rpc_error(request_id, -32601, f"unsupported method: {method}")


def serve_stdio() -> int:
    """Serve one newline-delimited JSON-RPC message per stdio line."""
    while True:
        raw_message = sys.stdin.buffer.readline(MAX_MESSAGE_BYTES + 1)
        if not raw_message:
            return 0
        if len(raw_message) > MAX_MESSAGE_BYTES:
            response = _json_rpc_error(None, -32700, "MCP message exceeds the 1 MiB limit")
        else:
            try:
                message = json.loads(raw_message)
            except (json.JSONDecodeError, UnicodeDecodeError):
                response = _json_rpc_error(None, -32700, "invalid JSON")
            else:
                response = _handle_message(message)
        if response is not None:
            sys.stdout.write(json.dumps(response, separators=(",", ":")) + "\n")
            sys.stdout.flush()


def main() -> int:
    try:
        OpenShellRuntime().execute_probe()
        return serve_stdio()
    except OpenShellRuntimeError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
