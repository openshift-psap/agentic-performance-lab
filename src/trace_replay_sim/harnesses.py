"""Agent API adapters used by the replay driver.

Each adapter owns the protocol details that differ between agent APIs: request
URL and body, authentication headers, conversation continuity, and optional
capability-based identification. The replay and measurement code stays shared.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Mapping
from urllib.parse import urljoin

from trace_replay_sim.agent_telemetry import (
    AgentTelemetryAdapter,
    HermesObserverTelemetryAdapter,
)


@dataclass(frozen=True)
class AgentAdapter(ABC):
    """Protocol contract for a remotely hosted agent API."""

    name: str
    display_name: str
    default_model: str
    path: str
    default_port: int = 18790

    def endpoint(self, base_url: str) -> str:
        """Return the request URL from a service root or an existing API URL."""
        base = base_url.rstrip("/") + "/"
        return urljoin(base, self.path.lstrip("/"))

    @abstractmethod
    def build_request(
        self,
        *,
        base_url: str,
        model: str,
        prompt: str,
        stream: bool,
        previous_response_id: str | None,
    ) -> tuple[str, dict[str, object]]:
        """Build the request URL and JSON body for one replay message."""

    def request_headers(
        self, *, token: str, conversation_id: str | None
    ) -> dict[str, str]:
        """Return adapter-specific headers for auth and session continuity."""
        headers: dict[str, str] = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def matches_capabilities(self, payload: Mapping[str, object]) -> bool:
        """Whether an API capabilities document identifies this adapter."""
        return False

    def telemetry_adapter(self) -> AgentTelemetryAdapter | None:
        """Return the optional normalizer for this agent's telemetry contract."""
        return None


class OpenAIResponsesAdapter(AgentAdapter):
    """Adapter for the OpenAI Responses API used by OpenClaw."""

    def request_headers(
        self, *, token: str, conversation_id: str | None
    ) -> dict[str, str]:
        headers = super().request_headers(token=token, conversation_id=conversation_id)
        if token:
            headers["x-openclaw-token"] = token
        return headers

    def build_request(
        self,
        *,
        base_url: str,
        model: str,
        prompt: str,
        stream: bool,
        previous_response_id: str | None,
    ) -> tuple[str, dict[str, object]]:
        payload: dict[str, object] = {
            "model": model,
            "input": prompt,
            "stream": stream,
        }
        if previous_response_id:
            payload["previous_response_id"] = previous_response_id
        return self.endpoint(base_url), payload


class OpenAIChatCompletionsAdapter(AgentAdapter):
    """Adapter for agents that expose OpenAI Chat Completions."""

    def build_request(
        self,
        *,
        base_url: str,
        model: str,
        prompt: str,
        stream: bool,
        previous_response_id: str | None,
    ) -> tuple[str, dict[str, object]]:
        payload: dict[str, object] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": stream,
        }
        return self.endpoint(base_url), payload


class HermesAdapter(OpenAIChatCompletionsAdapter):
    """Adapter for the Hermes Agent API server."""

    def request_headers(
        self, *, token: str, conversation_id: str | None
    ) -> dict[str, str]:
        headers = super().request_headers(token=token, conversation_id=conversation_id)
        if conversation_id is None or not conversation_id.strip():
            return headers
        if len(conversation_id) > 256 or any(
            ord(character) < 32 or ord(character) == 127
            for character in conversation_id
        ):
            raise ValueError(
                "Hermes conversation_id must be at most 256 characters and "
                "contain no control characters"
            )
        headers["X-Hermes-Session-Id"] = conversation_id
        return headers

    def matches_capabilities(self, payload: Mapping[str, object]) -> bool:
        return (
            payload.get("platform") == "hermes-agent"
            or payload.get("object") == "hermes.api_server.capabilities"
        )

    def telemetry_adapter(self) -> AgentTelemetryAdapter:
        return HermesObserverTelemetryAdapter()


_HARNESSES: dict[str, AgentAdapter] = {
    "openclaw": OpenAIResponsesAdapter(
        name="openclaw",
        display_name="OpenClaw",
        default_model="openclaw/perf_agent",
        path="/v1/responses",
        default_port=18790,
    ),
    "openai-compatible": OpenAIChatCompletionsAdapter(
        name="openai-compatible",
        display_name="OpenAI-compatible agent",
        default_model="agent",
        path="/v1/chat/completions",
        default_port=18790,
    ),
    "hermes": HermesAdapter(
        name="hermes",
        display_name="Hermes Agent",
        default_model="hermes-agent",
        path="/v1/chat/completions",
        default_port=8642,
    ),
}

_ALIASES = {
    "generic": "openai-compatible",
    "openai": "openai-compatible",
}


def available_harnesses() -> tuple[str, ...]:
    """Return names accepted by the CLI (aliases are intentionally omitted)."""
    return tuple(_HARNESSES)


def get_harness(name: str | None) -> AgentAdapter:
    normalized = str(name or "openclaw").strip().lower()
    normalized = _ALIASES.get(normalized, normalized)
    try:
        return _HARNESSES[normalized]
    except KeyError as exc:
        choices = ", ".join(available_harnesses())
        raise ValueError(f"unknown harness {name!r}; choose one of: {choices}") from exc
