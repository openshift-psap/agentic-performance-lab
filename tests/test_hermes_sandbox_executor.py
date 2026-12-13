from __future__ import annotations

import json
from urllib.parse import urlsplit

from integrations.hermes import execute_backend_request


def test_sandbox_executor_posts_the_request_from_its_runtime(monkeypatch):
    captured = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self, limit: int) -> bytes:
            captured["read_limit"] = limit
            return b'{"ok":true,"result":{"status":"ok"}}'

    def fake_open(request, timeout):
        parsed = urlsplit(request.full_url)
        captured["host"] = parsed.hostname
        captured["path"] = parsed.path
        captured["method"] = request.method
        captured["body"] = json.loads(request.data)
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr(execute_backend_request.urllib.request, "urlopen", fake_open)
    request_body = {"session_id": "session-1", "tool": "lookup"}

    response = execute_backend_request.execute_backend_request(
        request_body,
        "http://trace-replay-tau2-backend.agentic-performance-lab.svc.cluster.local:8094/execute",
    )

    assert captured["host"] == (
        "trace-replay-tau2-backend.agentic-performance-lab.svc.cluster.local"
    )
    assert captured["path"] == "/execute"
    assert captured["method"] == "POST"
    assert captured["body"] == request_body
    assert captured["timeout"] == execute_backend_request.REQUEST_TIMEOUT_SECONDS
    assert captured["read_limit"] == execute_backend_request.MAX_RESPONSE_BYTES + 1
    assert response == b'{"ok":true,"result":{"status":"ok"}}'
