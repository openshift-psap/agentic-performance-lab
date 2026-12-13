from __future__ import annotations

import json
from pathlib import Path

import pytest

from integrations.hermes.trace_replay_observer import (
    HermesExample,
    _observer_record,
    register,
)
from trace_replay_sim.agent_telemetry import (
    HERMES_OBSERVER_SCHEMA,
    AgentTelemetryError,
    HermesObserverTelemetryAdapter,
    load_driver_agent_session_ids,
    load_driver_replay_run_key,
    load_observer_jsonl,
    write_agent_profile,
)
from trace_replay_sim.cli import main


def observer_event(hook: str, timestamp_ms: int, **fields: object) -> dict[str, object]:
    return {
        "schema": HERMES_OBSERVER_SCHEMA,
        "agent": "hermes",
        "hook": hook,
        "timestamp_unix_ns": timestamp_ms * 1_000_000,
        "timestamp_monotonic_ns": timestamp_ms * 1_000_000,
        "session_id": "run-scoped-session",
        "turn_id": "turn-1",
        **fields,
    }


def test_hermes_observer_events_produce_common_phase_measurements() -> None:
    events = [
        observer_event("pre_llm_call", 100),
        observer_event("pre_api_request", 110, api_request_id="api-1"),
        observer_event("post_api_request", 140, api_request_id="api-1"),
        observer_event(
            "on_tool_start",
            145,
            api_request_id="api-1",
            tool_call_id="tool-1",
            tool_name="terminal",
        ),
        observer_event(
            "post_tool_call",
            165,
            api_request_id="api-1",
            tool_call_id="tool-1",
            tool_name="terminal",
            duration_ms=18,
            status="ok",
        ),
        observer_event("pre_api_request", 175, api_request_id="api-2"),
        observer_event("post_api_request", 200, api_request_id="api-2"),
        observer_event("post_llm_call", 208),
        observer_event(
            "pre_api_request",
            210,
            turn_id="background-request",
            api_request_id="background-api-1",
        ),
        observer_event(
            "post_api_request",
            220,
            turn_id="background-request",
            api_request_id="background-api-1",
        ),
    ]

    first, second = HermesObserverTelemetryAdapter().normalize(events)

    assert first.turn_id == "api-1"
    assert first.context_assembly_ms == 10
    assert first.model_call_ms == 30
    assert first.response_processing_ms == 5
    assert first.tool_execution_ms == 18
    assert first.tool_count == 1
    assert first.tool_failures == 0
    assert first.tools[0].tool_name == "terminal"
    assert first.tools[0].status == "ok"
    assert second.turn_id == "api-2"
    assert second.context_assembly_ms == 10
    assert second.model_call_ms == 25
    assert second.response_processing_ms == 8
    assert second.tool_execution_ms is None
    assert second.tool_count == 0


def test_multiple_tools_share_one_response_boundary_and_keep_call_identity() -> None:
    events = [
        observer_event("pre_llm_call", 100),
        observer_event("pre_api_request", 110, api_request_id="api-1"),
        observer_event("post_api_request", 140, api_request_id="api-1"),
        observer_event(
            "on_tool_start", 145, api_request_id="api-1", tool_call_id="tool-1",
            tool_name="lookup",
        ),
        observer_event(
            "on_tool_start", 146, api_request_id="api-1", tool_call_id="tool-2",
            tool_name="update",
        ),
        observer_event(
            "post_tool_call", 170, api_request_id="api-1", tool_call_id="tool-2",
            tool_name="update", duration_ms=20, status="ok",
        ),
        observer_event(
            "post_tool_call", 180, api_request_id="api-1", tool_call_id="tool-1",
            tool_name="lookup", duration_ms=30, status="ok",
        ),
        observer_event("post_llm_call", 190),
    ]

    (measurement,) = HermesObserverTelemetryAdapter().normalize(events)

    assert measurement.response_processing_ms == 5
    assert measurement.tool_count == 2
    assert {tool.tool_call_id for tool in measurement.tools} == {"tool-1", "tool-2"}
    assert measurement.tool_execution_ms == 50


def test_hermes_measurements_keep_replay_order_when_turn_ids_sort_differently() -> None:
    events = [
        observer_event("pre_llm_call", 100, turn_id="turn-2"),
        observer_event("pre_api_request", 110, turn_id="turn-2", api_request_id="api-2"),
        observer_event("post_api_request", 120, turn_id="turn-2", api_request_id="api-2"),
        observer_event("post_llm_call", 125, turn_id="turn-2"),
        observer_event("pre_llm_call", 200, turn_id="turn-10"),
        observer_event("pre_api_request", 210, turn_id="turn-10", api_request_id="api-10"),
        observer_event("post_api_request", 220, turn_id="turn-10", api_request_id="api-10"),
        observer_event("post_llm_call", 225, turn_id="turn-10"),
    ]

    measurements = HermesObserverTelemetryAdapter().normalize(events)

    assert [measurement.turn_id for measurement in measurements] == ["api-2", "api-10"]
    assert [measurement.replay_index for measurement in measurements] == [0, 1]


def test_hermes_observer_adapter_requires_api_request_identity() -> None:
    events = [
        observer_event("pre_llm_call", 100),
        observer_event("pre_api_request", 110),
    ]

    with pytest.raises(AgentTelemetryError, match="requires a non-empty api_request_id"):
        HermesObserverTelemetryAdapter().normalize(events)


def test_hermes_observer_adapter_rejects_unknown_schema_and_missing_identity() -> None:
    adapter = HermesObserverTelemetryAdapter()
    valid = observer_event("pre_llm_call", 100)

    with pytest.raises(AgentTelemetryError, match="unsupported agent telemetry schema"):
        adapter.normalize([{**valid, "schema": "unknown"}])
    with pytest.raises(AgentTelemetryError, match="requires a non-empty turn_id"):
        adapter.normalize([{**valid, "turn_id": ""}])


def test_hermes_observer_adapter_excludes_explicit_warmup_turns() -> None:
    events = [
        observer_event("pre_llm_call", 100, warmup=True),
        observer_event("pre_api_request", 110, api_request_id="api-1", warmup=True),
        observer_event("post_api_request", 130, api_request_id="api-1", warmup=True),
        observer_event("post_llm_call", 135, warmup=True),
    ]

    assert HermesObserverTelemetryAdapter().normalize(events) == ()


def test_hermes_observer_plugin_filters_content_and_emits_jsonl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    safe = _observer_record(
        "post_tool_call",
        {
            "session_id": "session",
            "turn_id": "turn",
            "tool_call_id": "tool-id",
            "tool_name": "terminal",
            "duration_ms": 12.5,
            "status": "ok",
            "args": {"command": "do not store"},
            "result": "do not store",
            "user_message": "do not store",
        },
    )
    assert safe["schema"] == HERMES_OBSERVER_SCHEMA
    assert "args" not in safe
    assert "result" not in safe
    assert "user_message" not in safe

    output_path = tmp_path / "hermes" / "events.jsonl"
    monkeypatch.setenv("TRACE_REPLAY_TELEMETRY_FILE", str(output_path))
    callbacks: dict[str, object] = {}

    class PluginContext:
        def register_hook(self, name: str, callback: object) -> None:
            callbacks[name] = callback

    register(PluginContext())
    callback = callbacks["pre_llm_call"]
    assert callable(callback)
    callback(session_id="session", turn_id="turn", user_message="private")
    tool_start = callbacks["on_tool_start"]
    assert callable(tool_start)
    tool_start(
        session_id="session",
        turn_id="turn",
        tool_call_id="tool-id",
        tool_name="terminal",
        args={"command": "do not store"},
    )
    callback(
        session_id="session",
        turn_id="warmup-turn",
        user_message="REPLAY_SESSION_ID=s1\nREPLAY_WARMUP=1\nSay hello.",
    )

    records = load_observer_jsonl(output_path)
    assert len(records) == 3
    assert records[0]["hook"] == "pre_llm_call"
    assert records[0]["warmup"] is False
    assert "user_message" not in records[0]
    assert records[1]["hook"] == "on_tool_start"
    assert "args" not in records[1]
    assert records[2]["warmup"] is True


def test_hermes_example_registers_non_blocking_tool_observer() -> None:
    callbacks: dict[str, object] = {}

    class PluginContext:
        def register_hook(self, name: str, callback: object) -> None:
            callbacks[name] = callback

    HermesExample().register(PluginContext())

    assert "on_tool_start" in callbacks
    assert "pre_tool_call" not in callbacks
    assert "post_tool_call" in callbacks


def test_agent_profile_writer_uses_shared_schema(tmp_path: Path) -> None:
    measurement = HermesObserverTelemetryAdapter().normalize(
        [
            observer_event("pre_llm_call", 100),
            observer_event("pre_api_request", 110, api_request_id="api-1"),
            observer_event("post_api_request", 130, api_request_id="api-1"),
            observer_event("post_llm_call", 135),
        ]
    )
    output_path = tmp_path / "profile" / "agent_profile.json"

    profile = write_agent_profile(measurement, output_path, agent="hermes")

    assert output_path.exists()
    assert profile["schema"] == "agentic-performance-lab.agent-profile.v1"
    assert json.loads(output_path.read_text(encoding="utf-8"))["turns"][0]["model_call_ms"] == 20


def test_observer_jsonl_reports_bad_json_line(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    path.write_text('{"schema":"ok"}\nnot-json\n', encoding="utf-8")

    with pytest.raises(AgentTelemetryError, match="line 2"):
        load_observer_jsonl(path)


def test_driver_requests_select_the_current_run_scoped_agent_session(
    tmp_path: Path,
) -> None:
    path = tmp_path / "requests.jsonl"
    path.write_text(
        json.dumps({"agent_session_id": "run-current"})
        + "\n"
        + json.dumps({"agent_session_id": ""})
        + "\n",
        encoding="utf-8",
    )

    assert load_driver_agent_session_ids(path) == frozenset({"run-current"})


def test_driver_requests_load_one_replay_run_key(tmp_path: Path) -> None:
    path = tmp_path / "requests.jsonl"
    replay_run_key = "a" * 32
    path.write_text(
        json.dumps({"replay_run_key": replay_run_key})
        + "\n"
        + json.dumps({"replay_run_key": replay_run_key})
        + "\n",
        encoding="utf-8",
    )

    assert load_driver_replay_run_key(path) == replay_run_key


def test_driver_requests_reject_multiple_replay_run_keys(tmp_path: Path) -> None:
    path = tmp_path / "requests.jsonl"
    path.write_text(
        json.dumps({"replay_run_key": "a" * 32})
        + "\n"
        + json.dumps({"replay_run_key": "b" * 32})
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(AgentTelemetryError, match="multiple replay_run_key"):
        load_driver_replay_run_key(path)


def test_cli_profiles_hermes_observer_stream(tmp_path: Path) -> None:
    event_path = tmp_path / "events.jsonl"
    output_path = tmp_path / "agent-profile.json"
    event_path.write_text(
        "\n".join(
            json.dumps(event)
            for event in (
                observer_event("pre_llm_call", 100),
                observer_event("pre_api_request", 110, api_request_id="api-1"),
                observer_event("post_api_request", 130, api_request_id="api-1"),
                observer_event("post_llm_call", 135),
            )
        )
        + "\n",
        encoding="utf-8",
    )

    result = main(
        [
            "profile-agent-telemetry",
            "--agent",
            "hermes",
            "--events",
            str(event_path),
            "--out",
            str(output_path),
        ]
    )

    assert result == 0
    profile = json.loads(output_path.read_text(encoding="utf-8"))
    assert profile["agent"] == "hermes"
    assert profile["turns"][0]["context_assembly_ms"] == 10


def test_cli_filters_old_hermes_sessions_using_driver_requests(tmp_path: Path) -> None:
    event_path = tmp_path / "events.jsonl"
    requests_path = tmp_path / "requests.jsonl"
    output_path = tmp_path / "agent-profile.json"
    events = [
        observer_event("pre_llm_call", 100, session_id="current-run"),
        observer_event("pre_api_request", 110, session_id="current-run", api_request_id="api-1"),
        observer_event("post_api_request", 130, session_id="current-run", api_request_id="api-1"),
        observer_event("post_llm_call", 135, session_id="current-run"),
        observer_event("pre_llm_call", 200, session_id="older-run"),
        observer_event("pre_api_request", 210, session_id="older-run", api_request_id="api-2"),
        observer_event("post_api_request", 230, session_id="older-run", api_request_id="api-2"),
        observer_event("post_llm_call", 235, session_id="older-run"),
    ]
    event_path.write_text(
        "\n".join(json.dumps(event) for event in events) + "\n",
        encoding="utf-8",
    )
    requests_path.write_text(
        json.dumps({"agent_session_id": "current-run"}) + "\n",
        encoding="utf-8",
    )

    main(
        [
            "profile-agent-telemetry",
            "--agent",
            "hermes",
            "--events",
            str(event_path),
            "--driver-requests",
            str(requests_path),
            "--out",
            str(output_path),
        ]
    )

    profile = json.loads(output_path.read_text(encoding="utf-8"))
    assert [turn["session_id"] for turn in profile["turns"]] == ["current-run"]
