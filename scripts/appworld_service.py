#!/usr/bin/env python3
"""HTTP adapter from replayed environment tool calls to stateful AppWorld APIs."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import queue
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, NoReturn, TypeVar

T = TypeVar("T")


_SAFE_TOOL_COMPONENT = re.compile(r"^[a-z][a-z0-9_]*$")
MAX_REQUEST_BYTES = 1_048_576
_VOLATILE_KEYS = {"access_token", "api_key", "authorization", "password", "refresh_token", "token"}

# Published on /health.  A tool call is admissible only when the event carries
# the driver's trace id (or its run key plus a timestamp inside the collection
# window); a deployment that predates this declaration must fail the preflight
# rather than let a trace end with an empty event table.
EVENT_SCHEMA = "trace-replay.backend-events.v1"
EVENT_TEMPLATE = {
    "event": "appworld_tool",
    "timestamp_unix_ns": 0,
    "trace_id": "",
    "run_key": "",
    "session_id": "",
    "task_id": "",
    "tool": "",
    "turn": 0,
    "call": 0,
    "arguments_sha256": "",
    "elapsed_ms": 0.0,
    "queue_wait_ms": 0.0,
    "result_bytes": 0,
}
EVENT_OPTIONAL_FIELDS: tuple[str, ...] = ()

# AppWorld installs SIGALRM handlers for its tool timeouts.  A call that waits
# longer than this is refused with 503 instead of hanging the agent's client.
EXECUTION_WAIT_SECONDS = 120.0
EXECUTION_QUEUE_CAPACITY = 16


class ExecutionOverload(RuntimeError):
    """The execution domain could not admit a tool call in time."""


class ExecutionDomain:
    """Run tool calls on the interpreter's main thread.

    ``signal.signal`` only works on the main thread, and AppWorld relies on it
    for tool timeouts.  A threaded HTTP server therefore cannot call the
    library directly; it hands each call to this domain while the main thread
    runs :meth:`serve_forever`.  The requirement is a type here, not a warning
    in a docstring: a call either runs on the main thread or fails loudly.

    Capacity is bounded and every wait has a deadline.  A saturated backend
    answers 503 with a reason, which the replay sees as a failed tool call;
    it cannot quietly execute calls out of order or stamp an event for a call
    the agent never received.
    """

    def __init__(self, capacity: int = EXECUTION_QUEUE_CAPACITY):
        if capacity < 1:
            raise ValueError("execution domain capacity must be positive")
        self._queue: queue.Queue[_Job | None] = queue.Queue(maxsize=capacity)
        self._lock = threading.Lock()
        self._stats = {
            "queued": 0,
            "in_flight": 0,
            "completed": 0,
            "failed": 0,
            "rejected": 0,
        }

    def run(self, work: Callable[[], T], *, wait_seconds: float = EXECUTION_WAIT_SECONDS) -> T:
        """Submit work and wait for its result on this thread."""
        job = _Job(work=work)
        deadline = time.monotonic() + wait_seconds
        try:
            self._queue.put(job, timeout=wait_seconds)
        except queue.Full:
            self._reject("execution queue is full")
        with self._lock:
            self._stats["queued"] += 1
        if not job.done.wait(timeout=max(0.0, deadline - time.monotonic())):
            self._reject("execution did not complete before the client deadline")
        if job.error is not None:
            raise job.error
        return job.result  # type: ignore[return-value]

    def serve_forever(self, *, max_jobs: int | None = None) -> None:
        """Execute queued work on the calling (main) thread."""
        served = 0
        while max_jobs is None or served < max_jobs:
            job = self._queue.get()
            if job is None:
                return
            with self._lock:
                self._stats["in_flight"] += 1
            try:
                job.result = job.work()
            except Exception as exc:  # noqa: BLE001 - reported to the waiting caller
                job.error = exc
                with self._lock:
                    self._stats["failed"] += 1
            finally:
                with self._lock:
                    self._stats["in_flight"] -= 1
                    self._stats["completed"] += 1
                job.done.set()
            served += 1

    def stop(self) -> None:
        self._queue.put(None)

    def health(self) -> dict[str, Any]:
        with self._lock:
            stats = dict(self._stats)
        stats.update({"queue_depth": self._queue.qsize(), "capacity": self._queue.maxsize})
        return stats

    def _reject(self, reason: str) -> NoReturn:
        with self._lock:
            self._stats["rejected"] += 1
        raise ExecutionOverload(reason)


class _Job:
    __slots__ = ("work", "done", "result", "error")

    def __init__(self, work: Callable[[], Any]):
        self.work = work
        self.done = threading.Event()
        self.result: Any = None
        self.error: BaseException | None = None


def _canonical_arguments(value, key=None):
    if key and str(key).lower() in _VOLATILE_KEYS:
        return "<redacted>"
    if isinstance(value, dict):
        return {str(name): _canonical_arguments(value[name], name) for name in sorted(value)}
    if isinstance(value, list):
        return [_canonical_arguments(item) for item in value]
    return value


def _arguments_sha256(arguments):
    payload = json.dumps(_canonical_arguments(arguments or {}), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _render_call(expression: str, arguments: dict) -> str:
    """Bind tool arguments through json.loads; JSON literals are not Python."""
    return expression.replace("**arguments", f"**json.loads({json.dumps(arguments)!r})")


class AppWorldAdapter:
    def __init__(self, root: str, mapping_path: str):
        os.environ["APPWORLD_ROOT"] = root
        from appworld import AppWorld

        self.AppWorld = AppWorld
        self.mapping = json.loads(Path(mapping_path).read_text(encoding="utf-8"))
        self.worlds: dict[tuple[str, str], object] = {}
        self.tokens: dict[tuple[str, str], dict[str, str]] = {}
        self.world_locks: dict[tuple[str, str], threading.Lock] = {}
        # Keep a bounded-in-practice, read-only audit stream for the
        # experiment controller.  The controller filters this by session ID
        # after each trace; no benchmark state is changed by the read path.
        self.events: list[dict[str, object]] = []
        self.lock = threading.Lock()

    @staticmethod
    def _clock_ns() -> int:
        return time.clock_gettime_ns(getattr(time, "CLOCK_MONOTONIC_RAW", time.CLOCK_MONOTONIC))

    def _world(self, key: tuple[str, str], task_id: str):
        world = self.worlds.get(key)
        if world is None:
            run_key, _ = key
            experiment_name = f"trace-replay-{run_key[:12]}" if run_key else "trace-replay"
            world = self.AppWorld(task_id=task_id, experiment_name=experiment_name)
            self.worlds[key] = world
        return world

    @staticmethod
    def _account_password(world, app_name: str) -> str | None:
        output = world.execute("response = apis.supervisor.show_account_passwords()\nprint(json.dumps(response))")
        for line in reversed((output or "").splitlines()):
            try:
                accounts = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(accounts, list):
                for account in accounts:
                    if account.get("account_name") == app_name:
                        return str(account.get("password") or "")
        return None

    def _translate_arguments(self, key: tuple[str, str], world, app_name: str, api_name: str, arguments: dict) -> dict:
        translated = json.loads(json.dumps(arguments))
        if api_name == "login":
            translated["username"] = world.task.supervisor.get("email")
            password = self._account_password(world, app_name)
            if password:
                translated["password"] = password
        token = self.tokens.get(key, {}).get(app_name)
        if token:
            for key in ("access_token", "token"):
                if key in translated:
                    translated[key] = token
        return translated

    def execute(self, request: dict, *, enqueued_ns: int | None = None) -> dict:
        session_id = str(request.get("session_id") or "")
        run_key = str(request.get("run_key") or "")
        if run_key and not re.fullmatch(r"[0-9a-f]{32}", run_key):
            return {"ok": False, "error": "invalid replay run key"}
        state_key = (run_key, session_id)
        task_id = self.mapping.get(session_id)
        def reject(error: str) -> dict:
            print(json.dumps({
                "event": "appworld_reject",
                "session_id": session_id,
                "tool": str(request.get("tool") or ""),
                "error": error,
            }), flush=True)
            return {"ok": False, "error": error}
        if not task_id:
            return reject(f"no AppWorld task mapping for session {session_id}")
        name = str(request.get("tool") or "")
        original_arguments = dict(request.get("arguments") or {})
        prefix = "mcp__environment__"
        if not name.startswith(prefix):
            return reject(f"unsupported tool name: {name}")
        if name == "mcp__environment__finish":
            app_name, api_name = "supervisor", "complete_task"
            expression = "response = apis.supervisor.complete_task(**arguments)"
        else:
            parts = name[len(prefix):].split("__", 1)
            if len(parts) != 2:
                return reject(f"cannot map AppWorld tool: {name}")
            app_name, api_name = parts
            if not all(_SAFE_TOOL_COMPONENT.fullmatch(part) for part in (app_name, api_name)):
                return reject(f"invalid AppWorld tool component: {name}")
            expression = f"response = apis.{app_name}.{api_name}(**arguments)"

        queued_ns = enqueued_ns if enqueued_ns is not None else self._clock_ns()
        with self.lock:
            world_lock = self.world_locks.setdefault(state_key, threading.Lock())
        with world_lock:
            started_ns = self._clock_ns()
            world = self._world(state_key, task_id)
            arguments = self._translate_arguments(
                state_key, world, app_name, api_name, dict(request.get("arguments") or {})
            )
            code = "import json\n" + _render_call(expression, arguments) + "\nprint(json.dumps(response, default=str))"
            output = world.execute(code)
            if api_name == "login":
                for line in reversed((output or "").splitlines()):
                    try:
                        result = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(result, dict) and result.get("access_token"):
                        self.tokens.setdefault(state_key, {})[app_name] = result["access_token"]
                        break
            elapsed_ms = (self._clock_ns() - started_ns) / 1e6
        event = {
            **EVENT_TEMPLATE,
            "timestamp_unix_ns": time.time_ns(),
            "session_id": session_id,
            "run_key": run_key,
            "trace_id": str(request.get("trace_id") or ""),
            "task_id": task_id,
            "tool": name,
            "turn": request.get("turn"),
            "call": request.get("call"),
            "arguments_sha256": _arguments_sha256(original_arguments),
            "elapsed_ms": round(elapsed_ms, 3),
            "queue_wait_ms": round((started_ns - queued_ns) / 1e6, 3),
            "result_bytes": len((output or "").encode("utf-8")),
        }
        with self.lock:
            self.events.append(event)
        print(json.dumps(event), flush=True)
        return {"ok": True, "session_id": session_id, "task_id": task_id, "tool": name, "result": output}


def build_handler(
    adapter: AppWorldAdapter, domain: ExecutionDomain, auth_token: str = ""
) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path == "/events":
                with adapter.lock:
                    self.send_json(200, {"events": list(adapter.events)})
                return
            if self.path != "/health":
                self.send_error(404)
                return
            self.send_json(200, {
                "ok": True,
                "service": "appworld",
                "event_schema": EVENT_SCHEMA,
                "event_fields": sorted(EVENT_TEMPLATE),
                "event_optional_fields": list(EVENT_OPTIONAL_FIELDS),
                "execution_domain": domain.health(),
            })

        def do_POST(self):  # noqa: N802
            if self.path != "/execute":
                self.send_error(404)
                return
            if auth_token:
                expected = f"Bearer {auth_token}"
                if not hmac.compare_digest(self.headers.get("Authorization", ""), expected):
                    self.send_error(401, "authorization required")
                    return
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                self.send_error(400, "invalid Content-Length")
                return
            if length <= 0 or length > MAX_REQUEST_BYTES:
                self.send_error(413, "request is too large")
                return
            try:
                request = json.loads(self.rfile.read(length))
            except json.JSONDecodeError:
                self.send_error(400, "invalid JSON body")
                return
            # The call waits in the domain queue, so its queueing time is
            # measured from arrival here, not from the moment it starts.
            enqueued_ns = AppWorldAdapter._clock_ns()
            try:
                response = domain.run(
                    lambda: adapter.execute(request, enqueued_ns=enqueued_ns),
                    wait_seconds=EXECUTION_WAIT_SECONDS,
                )
            except ExecutionOverload as exc:
                print(json.dumps({"event": "appworld_busy", "error": str(exc)}), flush=True)
                self.send_json(503, {"ok": False, "error": f"backend busy: {exc}"})
                return
            except Exception as exc:  # noqa: BLE001
                print(json.dumps({"event": "appworld_error", "error": str(exc)}), flush=True)
                self.send_error(500, "internal server error")
                return
            self.send_json(200 if response.get("ok") else 400, response)

        def log_message(self, format, *args):
            return

    return Handler


def start_server(
    host: str, port: int, handler: type[BaseHTTPRequestHandler]
) -> ThreadingHTTPServer:
    """Serve HTTP on worker threads; the caller keeps its main thread free."""
    server = ThreadingHTTPServer((host, port), handler)
    threading.Thread(target=server.serve_forever, name="appworld-http", daemon=True).start()
    return server


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--root", default=os.environ.get("APPWORLD_ROOT", ""))
    parser.add_argument("--task-map", default=os.environ.get("APPWORLD_TASK_MAP", ""))
    parser.add_argument("--auth-token", default=os.environ.get("APPWORLD_AUTH_TOKEN", ""))
    args = parser.parse_args()
    if not args.root or not args.task_map:
        raise SystemExit("APPWORLD_ROOT and APPWORLD_TASK_MAP are required")
    adapter = AppWorldAdapter(args.root, args.task_map)
    domain = ExecutionDomain()
    server = start_server(args.host, args.port, build_handler(adapter, domain, args.auth_token))
    print(f"AppWorld adapter listening on {args.host}:{args.port}", flush=True)
    try:
        domain.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
