from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiment.agent_telemetry_collection import collect_agent_telemetry
from trace_replay_sim.agent_telemetry import AgentTelemetryError, HERMES_OBSERVER_SCHEMA


class FakeCluster:
    namespace = "benchmark"

    def __init__(self, contents: str) -> None:
        self.contents = contents
        self.calls: list[list[str]] = []

    def run(self, args: list[str], *, check: bool = True) -> str:
        assert check
        self.calls.append(args)
        return self.contents


def _event(
    hook: str,
    timestamp_ns: int,
    session_id: str,
    **fields: object,
) -> dict[str, object]:
    return {
        "schema": HERMES_OBSERVER_SCHEMA,
        "agent": "hermes",
        "hook": hook,
        "timestamp_monotonic_ns": timestamp_ns,
        "timestamp_unix_ns": timestamp_ns,
        "session_id": session_id,
        "turn_id": "turn-1",
        **fields,
    }


def _event_stream() -> str:
    events = [
        _event("pre_llm_call", 100_000_000, "current-session"),
        _event(
            "pre_api_request", 110_000_000, "current-session", api_request_id="api-1"
        ),
        _event(
            "post_api_request", 130_000_000, "current-session", api_request_id="api-1"
        ),
        _event("post_llm_call", 135_000_000, "current-session"),
        _event("pre_llm_call", 200_000_000, "old-session"),
    ]
    return "\n".join(json.dumps(event) for event in events) + "\n"


def test_collect_agent_telemetry_filters_sessions_and_writes_shared_profile(
    tmp_path: Path,
) -> None:
    shell_dir = tmp_path / "data" / "shell"
    shell_dir.mkdir(parents=True)
    (shell_dir / "requests.jsonl").write_text(
        json.dumps({"agent_session_id": "current-session"}) + "\n",
        encoding="utf-8",
    )
    cluster = FakeCluster(_event_stream())

    profile_path = collect_agent_telemetry(
        cluster,
        pod="hermes-0",
        container="hermes",
        remote_file="/var/lib/hermes/events.jsonl",
        harness="hermes",
        shell_dir=shell_dir,
    )

    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    assert profile["agent"] == "hermes"
    assert [turn["session_id"] for turn in profile["turns"]] == ["current-session"]
    assert profile["turns"][0]["context_assembly_ms"] == 10
    assert (shell_dir / "profile-v2/tables/agent_per_turn.csv").is_file()
    assert (shell_dir / "profile-v2/tables/agent_per_tool.csv").is_file()
    saved_events = [
        json.loads(line)
        for line in (shell_dir / "agent_telemetry.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(saved_events) == 4
    assert {event["session_id"] for event in saved_events} == {"current-session"}
    assert cluster.calls == [
        [
            "-n",
            "benchmark",
            "exec",
            "hermes-0",
            "-c",
            "hermes",
            "--",
            "cat",
            "/var/lib/hermes/events.jsonl",
        ]
    ]


def test_collect_agent_telemetry_fails_if_no_sessions_match(tmp_path: Path) -> None:
    shell_dir = tmp_path / "shell"
    shell_dir.mkdir()
    (shell_dir / "requests.jsonl").write_text(
        json.dumps({"agent_session_id": "current-session"}) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(AgentTelemetryError, match="no agent telemetry events matched"):
        collect_agent_telemetry(
            FakeCluster(
                json.dumps(_event("pre_llm_call", 100_000_000, "old-session")) + "\n"
            ),
            pod="hermes-0",
            container="hermes",
            remote_file="/var/lib/hermes/events.jsonl",
            harness="hermes",
            shell_dir=shell_dir,
        )
    assert not (shell_dir / "agent_telemetry.jsonl").exists()


def test_collect_agent_telemetry_rejects_empty_configured_file(tmp_path: Path) -> None:
    shell_dir = tmp_path / "shell"
    shell_dir.mkdir()
    (shell_dir / "requests.jsonl").write_text(
        json.dumps({"agent_session_id": "current-session"}) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(AgentTelemetryError, match="is empty"):
        collect_agent_telemetry(
            FakeCluster(""),
            pod="hermes-0",
            container="hermes",
            remote_file="/var/lib/hermes/events.jsonl",
            harness="hermes",
            shell_dir=shell_dir,
        )


def test_collect_agent_telemetry_requires_a_harness_normalizer(tmp_path: Path) -> None:
    shell_dir = tmp_path / "shell"
    shell_dir.mkdir()
    (shell_dir / "requests.jsonl").write_text(
        json.dumps({"agent_session_id": "current-session"}) + "\n",
        encoding="utf-8",
    )
    cluster = FakeCluster("")

    with pytest.raises(AgentTelemetryError, match="does not provide a telemetry adapter"):
        collect_agent_telemetry(
            cluster,
            pod="agent-0",
            container="agent",
            remote_file="/var/lib/agent/events.jsonl",
            harness="openai-compatible",
            shell_dir=shell_dir,
        )
    assert cluster.calls == []
