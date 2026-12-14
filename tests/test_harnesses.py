import inspect
import json
from unittest.mock import patch

import pytest

from trace_replay_sim import driver
from trace_replay_sim.agent_telemetry import HermesObserverTelemetryAdapter
from trace_replay_sim.driver import RequestResult, run_one
from trace_replay_sim.harnesses import AgentAdapter, get_harness


def test_agent_adapter_is_an_abstract_contract():
    assert inspect.isabstract(AgentAdapter)


def test_openclaw_uses_responses_api_and_previous_response_id():
    adapter = get_harness("openclaw")
    url, body = adapter.build_request(
        base_url="http://openclaw:18790",
        model="openclaw/perf_agent",
        prompt="hello",
        stream=True,
        previous_response_id="resp-1",
    )
    assert url == "http://openclaw:18790/v1/responses"
    assert body["input"] == "hello"
    assert body["previous_response_id"] == "resp-1"


def test_openclaw_adapter_retains_its_gateway_token_header():
    headers = get_harness("openclaw").request_headers(
        token="secret", conversation_id=None
    )

    assert headers["Authorization"] == "Bearer secret"
    assert headers["x-openclaw-token"] == "secret"


def test_generic_openai_compatible_alias_is_available():
    adapter = get_harness("generic")
    assert adapter.name == "openai-compatible"
    assert adapter.default_model == "agent"
    url, body = adapter.build_request(
        base_url="http://agent:9000",
        model="agent",
        prompt="hello",
        stream=False,
        previous_response_id="ignored-by-chat",
    )
    assert url == "http://agent:9000/v1/chat/completions"
    assert body["messages"] == [{"role": "user", "content": "hello"}]
    assert "previous_response_id" not in body


def test_hermes_uses_chat_completions_and_a_run_scoped_session_header():
    adapter = get_harness("hermes")
    assert adapter.default_port == 8642
    assert adapter.default_model == "hermes-agent"
    url, body = adapter.build_request(
        base_url="http://hermes:8642",
        model="hermes-agent",
        prompt="continue",
        stream=True,
        previous_response_id="ignored-by-chat",
    )
    headers = adapter.request_headers(
        token="secret", conversation_id="trace-replay-abcd"
    )

    assert url == "http://hermes:8642/v1/chat/completions"
    assert body["messages"] == [{"role": "user", "content": "continue"}]
    assert "previous_response_id" not in body
    assert headers == {
        "Authorization": "Bearer secret",
        "X-Hermes-Session-Id": "trace-replay-abcd",
    }


def test_hermes_rejects_invalid_session_header_values():
    adapter = get_harness("hermes")
    with pytest.raises(ValueError, match="at most 256 characters"):
        adapter.request_headers(token="", conversation_id="x" * 257)
    with pytest.raises(ValueError, match="control characters"):
        adapter.request_headers(token="", conversation_id="trace-replay\nother")


def test_hermes_adapter_exposes_its_observer_telemetry_normalizer():
    adapter = get_harness("hermes")

    assert isinstance(adapter.telemetry_adapter(), HermesObserverTelemetryAdapter)


class _Response:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self):
        return b'{"id":"chatcmpl-1","choices":[{"message":{"content":"ok"}}]}'


def test_driver_sends_chat_completions_request():
    session = {"session_id": "s1", "user_prompt": "hello"}
    with patch("trace_replay_sim.driver.urllib.request.urlopen", return_value=_Response()) as open_url:
        result = run_one(
            session,
            layer="shell",
            harness="openai-compatible",
            url="http://agent:9000",
            model=None,
            token="test-key",
            timeout=2,
            stream=False,
            export_spans=False,
        )
    request = open_url.call_args.args[0]
    assert request.full_url == "http://agent:9000/v1/chat/completions"
    assert request.get_header("Authorization") == "Bearer test-key"
    assert json.loads(request.data)["model"] == "agent"
    assert result.ok and result.harness == "openai-compatible"


def test_driver_sends_hermes_session_continuity_header():
    session = {"session_id": "s1", "user_prompt": "hello"}
    with patch("trace_replay_sim.driver.urllib.request.urlopen", return_value=_Response()) as open_url:
        result = run_one(
            session,
            layer="shell",
            harness="hermes",
            url="http://hermes:8642",
            model=None,
            token="test-key",
            timeout=2,
            stream=False,
            export_spans=False,
            conversation_id="trace-replay-session-1",
        )
    request = open_url.call_args.args[0]
    assert request.full_url == "http://hermes:8642/v1/chat/completions"
    assert request.get_header("Authorization") == "Bearer test-key"
    assert request.get_header("X-hermes-session-id") == "trace-replay-session-1"
    request_body = json.loads(request.data)
    assert "REPLAY_HARNESS=hermes" in request_body["messages"][0]["content"]
    assert result.ok and result.harness == "hermes"
    assert result.agent_session_id == "trace-replay-session-1"


def test_client_turns_reuse_one_agent_conversation_id(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus.json"
    corpus.write_text(
        json.dumps(
            {
                "sessions": [
                    {
                        "session_id": "trace-1",
                        "user_prompt": "start",
                        "client_events": [
                            {"turn_index": 0, "content": "start"},
                            {"turn_index": 3, "content": "continue"},
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    conversation_ids = []

    def fake_run_one(session, **request_options):
        conversation_ids.append(request_options["conversation_id"])
        return RequestResult(
            session_id=session["session_id"],
            layer=request_options["layer"],
            ok=True,
            status=200,
            error="",
            e2e_ms=1.0,
            ttft_ms=1.0,
            harness=request_options["harness"],
        )

    monkeypatch.setattr(driver, "run_one", fake_run_one)
    driver.drive_client_turns(
        corpus=corpus,
        out_dir=tmp_path / "results",
        layer="shell",
        url="http://hermes:8642",
        model=None,
        token="",
        timeout=2,
        stream=False,
        export_spans=False,
        harness="hermes",
    )

    assert len(conversation_ids) == 2
    assert conversation_ids[0] == conversation_ids[1]
    assert conversation_ids[0].startswith("trace-replay-")
