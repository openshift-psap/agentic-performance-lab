"""Connectors: how the framework talks to an agent it did not deploy.

An agent is not a benchmark target until something can speak its protocol,
read the model it serves, and say what the run may do to it.  That something is
a wrapper.  The two shipped wrappers cover the OpenAI Responses API (OpenClaw)
and the OpenAI chat-completions shape that most other harnesses expose, so an
unrelated agent can be measured without new driver code.

Probing first asks for the served models and any protocol capabilities. If no
adapter identifies itself there, it sends one small request down each supported
protocol path.

    detect("http://hermes-gateway:18790")
    -> Detection(harness="openai-compatible", model="hermes/alpha", ...)
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

from trace_replay_sim.harnesses import available_harnesses, get_harness

PROBE_PROMPT = "ping"
MODELS_PATH = "/v1/models"
CAPABILITIES_PATH = "/v1/capabilities"


@dataclass(frozen=True)
class Detection:
    """What an endpoint turned out to speak."""

    harness: str | None
    model: str | None
    models: tuple[str, ...]
    evidence: tuple[str, ...]

    @property
    def recognized(self) -> bool:
        return self.harness is not None

    def describe(self) -> str:
        if not self.recognized:
            tried = ", ".join(available_harnesses())
            return (
                "no wrapper answered (tried "
                f"{tried}); declare the harness in the profile or add an adapter"
            )
        served = f" serving {', '.join(self.models)}" if self.models else ""
        return f"{self.harness} ({self.model}){served}"


_Opener = Callable[..., Any]


def _request(
    url: str,
    *,
    token: str | None,
    timeout: float,
    opener: _Opener,
    body: dict[str, Any] | None = None,
) -> tuple[int, str]:
    headers = {"Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, data=data, headers=headers, method="GET" if data is None else "POST")
    try:
        with opener(request, timeout=timeout) as response:
            return int(response.status), response.read(4096).decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read(4096).decode("utf-8", "replace") if exc.fp else ""
    except (urllib.error.URLError, OSError, ValueError):
        return 0, ""


def _served_models(
    base_url: str, *, token: str | None, timeout: float, opener: _Opener
) -> tuple[str, ...]:
    status, text = _request(
        base_url.rstrip("/") + MODELS_PATH,
        token=token,
        timeout=timeout,
        opener=opener,
    )
    if not 200 <= status < 300:
        return ()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return ()
    entries = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        return ()
    return tuple(
        str(entry.get("id")).strip()
        for entry in entries
        if isinstance(entry, dict) and str(entry.get("id") or "").strip()
    )


def _capabilities(
    base_url: str, *, token: str | None, timeout: float, opener: _Opener
) -> tuple[int, dict[str, object] | None]:
    status, text = _request(
        base_url.rstrip("/") + CAPABILITIES_PATH,
        token=token,
        timeout=timeout,
        opener=opener,
    )
    if not 200 <= status < 300:
        return status, None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return status, None
    return status, payload if isinstance(payload, dict) else None


def detect(
    base_url: str,
    *,
    token: str | None = None,
    timeout: float = 5.0,
    opener: _Opener | None = None,
) -> Detection:
    """Identify the wrapper an endpoint speaks, and the model it serves."""
    open_url = opener or urllib.request.urlopen
    models = _served_models(base_url, token=token, timeout=timeout, opener=open_url)
    evidence: list[str] = [f"models: {', '.join(models)}"] if models else ["models: none"]
    capability_status, capabilities = _capabilities(
        base_url, token=token, timeout=timeout, opener=open_url
    )
    evidence.append(f"capabilities: {capability_status or 'unreachable'}")
    if capabilities is not None:
        for name in available_harnesses():
            adapter = get_harness(name)
            if not adapter.matches_capabilities(capabilities):
                continue
            return Detection(
                harness=adapter.name,
                model=models[0] if models else adapter.default_model,
                models=models,
                evidence=tuple(evidence),
            )
    for name in available_harnesses():
        adapter = get_harness(name)
        url, body = adapter.build_request(
            base_url=base_url,
            model=models[0] if models else adapter.default_model,
            prompt=PROBE_PROMPT,
            stream=False,
            previous_response_id=None,
        )
        status, _ = _request(url, token=token, timeout=timeout, opener=open_url, body=body)
        evidence.append(f"{name}: {status or 'unreachable'}")
        if 200 <= status < 300:
            # Prefer the wrapper's own default when the endpoint serves it: a
            # gateway may expose several models, and the agent's baseline is
            # the one the benchmark should measure.
            served = adapter.default_model if adapter.default_model in models else None
            return Detection(
                harness=adapter.name,
                model=served or (models[0] if models else adapter.default_model),
                models=models,
                evidence=tuple(evidence),
            )
    return Detection(harness=None, model=models[0] if models else None, models=models, evidence=tuple(evidence))


def token_hint(detection: "Detection") -> str:
    """A short explanation when a probe was refused rather than unanswered."""
    if detection.recognized:
        return ""
    if any("401" in item for item in detection.evidence):
        return "the endpoint answered 401; it needs a token"
    return ""


def wrapper_names() -> tuple[str, ...]:
    """Wrappers a profile may name explicitly."""
    return available_harnesses()
