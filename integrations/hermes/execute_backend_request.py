"""Send a replay workload request from inside its OpenShell sandbox."""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

MAX_REQUEST_BYTES = 131_072
MAX_RESPONSE_BYTES = 65_536
REQUEST_TIMEOUT_SECONDS = 180


class BackendRequestError(RuntimeError):
    """The sandbox could not send or validate the workload backend response."""


def execute_backend_request(request_body: dict[str, object], backend_url: str) -> bytes:
    """POST the request from this sandbox process and return the backend body."""
    request = urllib.request.Request(
        backend_url,
        data=json.dumps(request_body, separators=(",", ":")).encode("utf-8"),
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            body = response.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        raise BackendRequestError(f"workload backend returned HTTP {exc.code}") from exc
    except (urllib.error.URLError, OSError) as exc:
        raise BackendRequestError("workload backend request failed inside OpenShell") from exc
    if len(body) > MAX_RESPONSE_BYTES:
        raise BackendRequestError("workload backend response exceeds the 64 KiB limit")
    return body


def main() -> int:
    backend_url = os.environ.get("TRACE_REPLAY_BACKEND_URL", "").strip()
    if not backend_url:
        print("TRACE_REPLAY_BACKEND_URL is required", file=sys.stderr)
        return 2
    request_bytes = sys.stdin.buffer.read(MAX_REQUEST_BYTES + 1)
    if len(request_bytes) > MAX_REQUEST_BYTES:
        print("workload backend request exceeds the 128 KiB limit", file=sys.stderr)
        return 2
    try:
        request_body = json.loads(request_bytes)
    except (json.JSONDecodeError, UnicodeDecodeError):
        print("workload backend request is not valid JSON", file=sys.stderr)
        return 2
    if not isinstance(request_body, dict):
        print("workload backend request must be a JSON object", file=sys.stderr)
        return 2
    try:
        response_body = execute_backend_request(request_body, backend_url)
    except BackendRequestError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    sys.stdout.buffer.write(response_body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
