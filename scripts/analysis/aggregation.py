"""Aggregation: raw span parsing, per-trace summaries, and the quality gate."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from .models import REQUIRED_PER_AGENT_TABLES, load, percentile
from .resource_statistics import cgroup_stats, prom_values


def summarize_trace(trace: Path) -> dict[str, Any]:
    shell = trace / "data/shell"
    timing = load(shell / "traces/timing_segments.json", [])
    tools = load(shell / "traces/per_tool_segments.json", [])
    agent_profile = load(shell / "profile-v2/agent_profile.json", None)
    has_agent_profile = (
        isinstance(agent_profile, dict)
        and agent_profile.get("schema")
        == "agentic-performance-lab.agent-profile.v1"
        and isinstance(agent_profile.get("turns"), list)
        and isinstance(agent_profile.get("tool_calls"), list)
    )
    agent_turns = agent_profile["turns"] if has_agent_profile else []
    agent_tools = agent_profile["tool_calls"] if has_agent_profile else []
    raw_traces = load(shell / "traces/raw_traces.json", [])
    if isinstance(raw_traces, dict):
        raw_traces = raw_traces.get("data") or raw_traces.get("traces") or []
    raw_spans = [span for payload in raw_traces for span in payload.get("spans") or []]
    openshell_exec_span_count = sum(span.get("operationName") == "openclaw.exec" for span in raw_spans)
    lifecycle = load(shell / "sandbox_lifecycle.json", {})
    metadata = load(trace / "trace.json", {})
    driver_summary = load(shell / "summary.json", {})
    measured_start = driver_summary.get("start_unix")
    measured_end = driver_summary.get("end_unix")
    try:
        measured_window = {"start_unix": float(measured_start), "end_unix": float(measured_end)}
    except (TypeError, ValueError):
        measured_window = {}
    appworld_events_path = trace / "data/appworld/events.jsonl"
    generic_backend_events_path = trace / "data/backend/events.jsonl"
    if appworld_events_path.exists():
        backend_kind = "appworld"
        events_path = appworld_events_path
        backend_table = trace / "data/appworld/backend_calls.csv"
    elif generic_backend_events_path.exists():
        backend_kind = "workload"
        events_path = generic_backend_events_path
        backend_table = trace / "data/backend/backend_calls.csv"
    else:
        backend_kind = "missing"
        events_path = None
        backend_table = None
    events = []
    if events_path:
        for line in events_path.read_text(encoding="utf-8").splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    prom = shell / "prometheus"
    cgroup = prom / "cgroup"
    agent_cgroup_path = cgroup / "agent_container.csv"
    if not agent_cgroup_path.exists():
        agent_cgroup_path = cgroup / "openclaw_gateway.csv"
    cgroup_agent = cgroup_stats(agent_cgroup_path, **measured_window)
    cgroup_openclaw = cgroup_stats(cgroup / "openclaw_gateway.csv", **measured_window)
    cgroup_sandbox = cgroup_stats(cgroup / "openshell_sandbox.csv", **measured_window)
    cgroup_openshell_gw = cgroup_stats(cgroup / "openshell_gateway.csv", **measured_window)
    tables = shell / "profile-v2/tables"
    lifecycle_reuse_raw = lifecycle.get("sandbox_reuse_ms")
    lifecycle_reuse_measurement = str(
        lifecycle.get("sandbox_reuse_measurement") or ""
    )
    # Older runs used 0 as a placeholder for "not measured". Do not carry
    # that sentinel into the report as a real warm-reuse measurement.
    lifecycle_reuse_ms = (
        float(lifecycle_reuse_raw)
        if lifecycle_reuse_raw is not None
        and (float(lifecycle_reuse_raw) > 0.0 or lifecycle_reuse_measurement)
        else None
    )
    required_tables = (
        (
            "agent_per_turn.csv",
            "agent_per_tool.csv",
            "resource_samples.csv",
        )
        if has_agent_profile
        else REQUIRED_PER_AGENT_TABLES
    )
    missing_tables = [
        name
        for name in required_tables
        if not (tables / name).exists() or (tables / name).stat().st_size == 0
    ]
    if backend_table is None or not backend_table.exists() or backend_table.stat().st_size == 0:
        missing_tables.append("backend_calls.csv")
    measured_tools = agent_tools if has_agent_profile else tools
    tool_ms = [float(row.get("duration_ms") or 0) for row in measured_tools]
    app_ms = [float(row.get("elapsed_ms") or 0) for row in events]
    tool_errors = (
        sum(str(row.get("status") or "") != "ok" for row in measured_tools)
        if has_agent_profile
        else sum(row.get("error_category") not in (None, "") for row in measured_tools)
    )
    measured_turns = agent_turns if has_agent_profile else timing
    turns_count = len(measured_turns)
    tool_count = len(measured_tools)
    target_url = str(driver_summary.get("target_url") or "")
    target_host = target_url.split("//", 1)[-1].split(":", 1)[0]
    agent = str(metadata.get("agent") or target_host or "trace-replay-openclaw-agent-1")
    agent = agent.split(".trace-replay.svc.cluster.local", 1)[0]
    session = str(metadata.get("session_id") or driver_summary.get("session_id") or trace.name.split("__", 1)[0].split("-", 1)[-1])
    workload = trace.name.split("__", 1)[1] if "__" in trace.name else "unknown"
    backend_fidelity = {
        "software_engineering_qa": "staged_source_checkout_not_task_image_dependencies",
        "personal_assistant": "stateful_appworld_api",
        "research_deep_search": "generated_local_response_size_matched_where_available",
        "customer_support_ops": "generated_local_response_size_matched_where_available",
    }.get(workload, "unknown")
    return {
        "attempt_number": int(metadata.get("attempt_number") or 1),
        "benchmark_eligible": metadata.get("benchmark_eligible", True) is True,
        "measured_start_unix": driver_summary.get("start_unix"),
        "measured_end_unix": driver_summary.get("end_unix"),
        "trace": trace.name,
        "measurement_source": "agent_native" if has_agent_profile else "jaeger",
        "session_id": session,
        "workload": workload,
        "backend_fidelity": backend_fidelity,
        "agent": agent,
        "turns": turns_count,
        "tool_calls": tool_count,
        "tool_errors": tool_errors,
        "successful_tool_calls": max(0, len(measured_tools) - tool_errors),
        "tool_failure_calls": tool_errors,
        "openshell_exec_span_count": openshell_exec_span_count,
        "backend_kind": backend_kind,
        "backend_event_count": len(events),
        # Keep the legacy key for existing report consumers; the quality gate
        # and new plots use backend_event_count so every workload is treated
        # according to its selected stateful backend.
        "appworld_event_count": len(events) if backend_kind == "appworld" else 0,
        "sandbox_init_status": str(lifecycle.get("status") or "not_instrumented"),
        "sandbox_init_ms": float(lifecycle.get("sandbox_init_ms") or 0.0),
        "sandbox_reuse_ms": lifecycle_reuse_ms,
        "sandbox_reuse_measurement": lifecycle_reuse_measurement or "not separately observed",
        "sandbox_prewarm_ms": float(lifecycle.get("prewarm_request_ms") or 0.0),
        "sandbox_created_to_ready_ms": float(lifecycle.get("created_to_ready_ms") or 0.0),
        "sandbox_provisioning_mode": str(lifecycle.get("provisioning_mode") or "unknown"),
        "conversational_trace": bool(lifecycle.get("conversational_trace")),
        "sandbox_request_to_first_action_ms": lifecycle.get("sandbox_request_to_first_action_ms"),
        "per_agent_table_status": "complete" if not missing_tables else "incomplete",
        "missing_per_agent_tables": ";".join(missing_tables),
        "harness_ms": (
            max((float(row.get("harness_total_ms") or 0) for row in timing), default=0)
            if not has_agent_profile
            else None
        ),
        "model_total_ms": sum(
            float(row.get("model_call_ms" if has_agent_profile else "model_call_total_ms") or 0)
            for row in measured_turns
        ),
        "context_total_ms": sum(
            float(row.get("context_assembly_ms") or 0) for row in measured_turns
        ),
        "response_total_ms": sum(
            float(row.get("response_processing_ms") or 0) for row in measured_turns
        ),
        "sandbox_total_ms": (
            None
            if has_agent_profile
            else sum(float(row.get("sandbox_exec_ms") or 0) for row in timing)
        ),
        "tool_p50_ms": statistics.median(tool_ms) if tool_ms else None,
        "tool_p95_ms": percentile(tool_ms, 0.95),
        "backend_mean_ms": statistics.mean(app_ms) if app_ms else None,
        "backend_p95_ms": percentile(app_ms, 0.95),
        "appworld_mean_ms": statistics.mean(app_ms) if backend_kind == "appworld" and app_ms else None,
        "appworld_p95_ms": percentile(app_ms, 0.95) if backend_kind == "appworld" else None,
        "openclaw_cpu_peak_cores": max(prom_values(prom / "cpu_openclaw.json"), default=None),
        "openclaw_cpu_mean_cores": statistics.mean(prom_values(prom / "cpu_openclaw.json")) if prom_values(prom / "cpu_openclaw.json") else None,
        "openclaw_memory_peak_mib": (max(prom_values(prom / "memory_openclaw.json"), default=0) / 1024 / 1024) or None,
        "openshell_cpu_peak_cores": max(prom_values(prom / "cpu_openshell.json"), default=None),
        "openshell_cpu_mean_cores": statistics.mean(prom_values(prom / "cpu_openshell.json")) if prom_values(prom / "cpu_openshell.json") else None,
        "openshell_memory_peak_mib": (max(prom_values(prom / "memory_openshell.json"), default=0) / 1024 / 1024) or None,
        "sandbox_cpu_peak_cores": max(prom_values(prom / "cpu_sandbox.json"), default=None),
        "sandbox_cpu_mean_cores": statistics.mean(prom_values(prom / "cpu_sandbox.json")) if prom_values(prom / "cpu_sandbox.json") else None,
        "sandbox_memory_peak_mib": (max(prom_values(prom / "memory_sandbox.json"), default=0) / 1024 / 1024) or None,
        "cgroup_openclaw_cpu_peak_cores": cgroup_openclaw["cpu_peak_cores"],
        "cgroup_openclaw_cpu_mean_cores": cgroup_openclaw["cpu_mean_cores"],
        "cgroup_openclaw_memory_peak_mib": cgroup_openclaw["memory_peak_mib"],
        "cgroup_openclaw_memory_mean_mib": cgroup_openclaw["memory_mean_mib"],
        "cgroup_openclaw_working_set_peak_mib": cgroup_openclaw.get("memory_working_set_peak_mib"),
        "cgroup_openclaw_anon_peak_mib": cgroup_openclaw.get("memory_anon_peak_mib"),
        "cgroup_openclaw_inactive_file_peak_mib": cgroup_openclaw.get("memory_inactive_file_peak_mib"),
        "cgroup_agent_container_cpu_peak_cores": cgroup_agent["cpu_peak_cores"],
        "cgroup_agent_container_cpu_mean_cores": cgroup_agent["cpu_mean_cores"],
        "cgroup_agent_container_memory_peak_mib": cgroup_agent["memory_peak_mib"],
        "cgroup_agent_container_memory_mean_mib": cgroup_agent["memory_mean_mib"],
        "cgroup_agent_container_working_set_peak_mib": cgroup_agent.get("memory_working_set_peak_mib"),
        "cgroup_agent_container_anon_peak_mib": cgroup_agent.get("memory_anon_peak_mib"),
        "cgroup_agent_container_inactive_file_peak_mib": cgroup_agent.get("memory_inactive_file_peak_mib"),
        "cgroup_openshell_sandbox_cpu_peak_cores": cgroup_sandbox["cpu_peak_cores"],
        "cgroup_openshell_sandbox_cpu_mean_cores": cgroup_sandbox["cpu_mean_cores"],
        "cgroup_openshell_sandbox_memory_peak_mib": cgroup_sandbox["memory_peak_mib"],
        "cgroup_openshell_sandbox_working_set_peak_mib": cgroup_sandbox.get("memory_working_set_peak_mib"),
        "cgroup_openshell_sandbox_anon_peak_mib": cgroup_sandbox.get("memory_anon_peak_mib"),
        "cgroup_openshell_sandbox_inactive_file_peak_mib": cgroup_sandbox.get("memory_inactive_file_peak_mib"),
        "cgroup_openshell_gateway_cpu_peak_cores": cgroup_openshell_gw["cpu_peak_cores"],
        "cgroup_openshell_gateway_cpu_mean_cores": cgroup_openshell_gw["cpu_mean_cores"],
        "cgroup_openshell_gateway_memory_peak_mib": cgroup_openshell_gw["memory_peak_mib"],
        "cgroup_openshell_gateway_working_set_peak_mib": cgroup_openshell_gw.get("memory_working_set_peak_mib"),
        "cgroup_openshell_sandbox_memory_mean_mib": cgroup_sandbox["memory_mean_mib"],
        "cgroup_openclaw_samples": cgroup_openclaw["samples"],
        "cgroup_agent_container_samples": cgroup_agent["samples"],
        "cgroup_openshell_sandbox_samples": cgroup_sandbox["samples"],
        "functional_conformance_status": str(load(trace / "functional_conformance.json", {}).get("status") or "MISSING"),
        "functional_conformance_failures": ";".join(
            check.get("name", "")
            for check in load(trace / "functional_conformance.json", {}).get("checks", [])
            if check.get("status") == "FAIL"
        ),
    }


def write_quality_gate(rows: list[dict[str, Any]], out: Path) -> None:
    """Reject runs that cannot support a real sandbox/backend conclusion."""
    checks = []
    for row in rows:
        reasons = []
        # Conversational traces (zero recorded tool calls) have no tool stage
        # by design: OpenShell execution and sandbox-acquisition metrics are
        # not applicable and are excluded from tool-stage aggregates. Their
        # lifecycle, tables, and functional conformance must still pass.
        conversational = bool(row.get("conversational_trace"))
        if row.get("benchmark_eligible") is False:
            reasons.append("successful diagnostic retry is excluded from benchmark scoring")
        if not conversational and int(row.get("successful_tool_calls") or 0) <= 0:
            reasons.append("no successful tool call")
        if not conversational and int(row.get("backend_event_count") or 0) <= 0:
            reasons.append(f"no {row.get('backend_kind') or 'workload'} backend event records")
        if int(row.get("cgroup_openshell_sandbox_samples") or 0) <= 0:
            reasons.append("no OpenShell sandbox cgroup samples")
        if str(row.get("sandbox_init_status") or "") != "ready":
            reasons.append("sandbox create-to-ready lifecycle not captured")
        if str(row.get("per_agent_table_status") or "") != "complete":
            reasons.append(f"missing per-agent tables: {row.get('missing_per_agent_tables')}")
        if str(row.get("functional_conformance_status") or "") not in {"PASS", "PASS_WITH_WARNINGS"}:
            reasons.append(f"functional conformance: {row.get('functional_conformance_status')}: {row.get('functional_conformance_failures')}")
        checks.append({"trace": row.get("trace"), "passed": not reasons, "reasons": reasons, "conversational_trace": conversational})
    failures = [item for item in checks if not item["passed"]]
    workload_population: dict[str, dict[str, int]] = {}
    for row in rows:
        workload = str(row.get("workload") or "unknown")
        population = workload_population.setdefault(workload, {"total": 0, "tool_rich": 0, "conversational": 0})
        population["total"] += 1
        if bool(row.get("conversational_trace")):
            population["conversational"] += 1
        else:
            population["tool_rich"] += 1
    payload = {
        "schema": "agentic.trace-replay.quality-gate.v1",
        "status": "PASS" if not failures else "FAIL",
        "valid_for_sandbox_overhead_claim": not failures,
        "workload_population": workload_population,
        "requirements": [
            "at least one successful tool call per trace",
            "at least one selected workload-backend event record per trace",
            "OpenShell sandbox cgroup samples present when resource profiling is claimed",
            "measured prewarm readiness for warm-pool slots or Kubernetes create-to-ready evidence for cold fallback",
            "functional conformance report passes turn/tool/backend/state checks",
        ],
        "sandbox_lifecycle": {
            "warm_initialization": "MEASURED_BY_PREWARM_REQUEST",
            "cold_fallback": "MEASURED_BY_KUBERNETES_CREATE_TO_READY",
            "evidence": [
                "driver prewarm request timestamped before the first replay turn",
                "harmless OpenShell exec completes before measured trace execution",
                "pod create-to-ready retained separately to distinguish cold creation from warm reuse",
            ],
            "interpretation": "prewarm_request_ms is the one-time pool-fill/readiness path; sandbox_init_ms is reserved for cold provisioning on the measured trace path, while warm reuse is reported separately and OpenShell tool execution remains independent",
        },
        "checks": checks,
        "failure_count": len(failures),
    }
    (out / "quality_gate.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
