"""Collect agent-owned telemetry from an attached agent container."""

from __future__ import annotations

import json
from pathlib import Path

from trace_replay_sim.agent_telemetry import (
    AgentTelemetryError,
    load_driver_agent_session_ids,
    parse_observer_jsonl,
    write_agent_profile,
)
from trace_replay_sim.harnesses import get_harness

from .kubernetes import Cluster


def collect_agent_telemetry(
    cluster: Cluster,
    *,
    pod: str,
    container: str,
    remote_file: str,
    harness: str,
    shell_dir: Path,
) -> Path:
    """Read, scope, and normalize telemetry for the current driver sessions."""
    api_adapter = get_harness(harness)
    telemetry_adapter = api_adapter.telemetry_adapter()
    if telemetry_adapter is None:
        raise AgentTelemetryError(
            f"agent harness {harness!r} does not provide a telemetry adapter"
        )

    session_ids = load_driver_agent_session_ids(shell_dir / "requests.jsonl")
    try:
        contents = cluster.run(
            [
                "-n",
                cluster.namespace,
                "exec",
                pod,
                "-c",
                container,
                "--",
                "cat",
                remote_file,
            ]
        )
    except RuntimeError as exc:
        raise AgentTelemetryError(
            f"cannot read configured telemetry file {remote_file!r} from "
            f"{harness} pod {pod!r}: {exc}"
        ) from exc
    if not contents.strip():
        raise AgentTelemetryError(
            f"configured telemetry file {remote_file!r} is empty for {harness} pod {pod!r}"
        )

    records = parse_observer_jsonl(contents)
    matching_records = [
        record
        for record in records
        if isinstance(record.get("session_id"), str)
        and record["session_id"] in session_ids
    ]
    if not matching_records:
        raise AgentTelemetryError(
            "no agent telemetry events matched the measured driver sessions"
        )

    event_file = shell_dir / "agent_telemetry.jsonl"
    event_file.write_text(
        "".join(
            json.dumps(record, separators=(",", ":")) + "\n"
            for record in matching_records
        ),
        encoding="utf-8",
    )
    measurements = telemetry_adapter.normalize(matching_records)
    if not measurements:
        raise AgentTelemetryError("no measured agent telemetry turns were available")

    profile_path = shell_dir / "profile-v2" / "agent_profile.json"
    write_agent_profile(measurements, profile_path, agent=api_adapter.name)
    return profile_path
