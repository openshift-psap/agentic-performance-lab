"""Dispatch queued traces to their bound agents and record results."""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .attach import AttachedAgent
from .cleanup import cleanup_trace_resources, driver_token_secret_name
from .config import LOG, log_phase, safe_name
from .kubernetes import Cluster
from .metrics import JaegerPortForward
from .progress import RunObserver
from .run_state import Experiment, Fleet, RunIdentity, Storage, Workloads
from .sandbox_manager import stage_swe_repositories
from .sandbox_probe import PodListingCache
from .trace_manager import collect_trace, create_trace_job
from .validation import exit_code_warnings


class TraceDispatcher:
    """Execute every queued trace against its bound agent."""

    def __init__(
        self,
        *,
        args: argparse.Namespace,
        cluster: Cluster,
        workloads: Workloads,
        experiment: Experiment,
        storage: Storage | None,
        fleet: Fleet,
        identity: RunIdentity,
        jaeger: JaegerPortForward,
        observer: RunObserver | None = None,
    ) -> None:
        self.args = args
        self.cluster = cluster
        self.workloads = workloads
        self.experiment = experiment
        self.storage = storage
        self.fleet = fleet
        self.identity = identity
        self.jaeger = jaeger
        self.observer = observer or RunObserver()
        self.errors_path = args.out / "errors.jsonl"
        self.errors_path.unlink(missing_ok=True)
        self._errors_lock = threading.Lock()
        self._dispatch_lock = threading.Lock()
        self._next_dispatch_at = 0.0
        self._jaeger_io_lock = threading.Lock()
        self._sandbox_listing = PodListingCache(cluster, args.openshell_namespace)

    def _wait_for_job_dispatch_slot(self) -> None:
        """Rate-limit only Job admission; agent execution stays concurrent."""
        if self.args.job_dispatch_interval <= 0:
            return
        with self._dispatch_lock:
            now = time.monotonic()
            delay = max(0.0, self._next_dispatch_at - now)
            self._next_dispatch_at = (
                max(now, self._next_dispatch_at) + self.args.job_dispatch_interval
            )
        if delay > 0:
            time.sleep(delay)

    def run_all(self) -> None:
        """Dispatch the whole queue and persist the run summary."""
        execution_workers = self.args.execution_workers or min(
            16, len(self.fleet.agent_bindings)
        )
        log_phase(
            f"trace controller concurrency: {execution_workers} workers for "
            f"{len(self.fleet.agent_bindings)} deployed agents"
        )
        with ThreadPoolExecutor(
            max_workers=execution_workers, thread_name_prefix="trace-replay-agent"
        ) as pool:
            futures = [
                pool.submit(self._run_one, position, item)
                for position, item in enumerate(self.experiment.queue)
            ]
            results = [future.result() for future in as_completed(futures)]
        failed = [result for result in results if not result.get("ok")]
        warnings = exit_code_warnings(self.args.out)
        if warnings:
            LOG.warning(
                "recorded exit codes differ in %d of %d replayed sessions "
                "(%d turns ended with a different exit code): %s",
                len(warnings),
                len(results),
                sum(item["mismatched_turns"] for item in warnings),
                "; ".join(
                    f"{item['session_id']}={item['mismatched_turns']} turn(s) {item['turn_indices']}"
                    for item in warnings
                ),
            )
        (self.args.out / "run_summary.json").write_text(
            json.dumps(
                {
                    "total": len(results),
                    "completed": len(results) - len(failed),
                    "failed": len(failed),
                    "exit_code_warnings": warnings,
                    "agents": len(self.fleet.agent_bindings),
                    "execution_workers": execution_workers,
                    "tool_cpu_ids": list(self.args.tool_cpu_ids),
                    "tool_cgroup_quota": self.args.tool_cgroup_quota or None,
                    "tool_cgroup_period_us": (
                        self.args.tool_cgroup_period_us
                        if self.args.tool_cgroup_quota
                        else None
                    ),
                    "job_dispatch_interval_seconds": self.args.job_dispatch_interval,
                    "warm_pool_size": self.fleet.warm_pool_size,
                    "cold_start_fallback": True,
                    "target_nodes": list(self.args.target_nodes),
                    "agent_workspaces": {
                        agent: {"workspace": workspace, "node": node}
                        for agent, workspace, node in self.fleet.agent_bindings
                    },
                },
                indent=2,
            )
        )
        if failed:
            raise RuntimeError(f"{len(failed)} traces failed; see {self.errors_path}")

    def _run_one(self, position: int, item: dict[str, Any]) -> dict[str, Any]:
        """Run one queue entry, retrying transient trace failures."""
        args = self.args
        binding_index = (
            (args.selected_agent_indices[position] - 1)
            if args.selected_agent_indices
            else ((position + args.agent_offset) % len(self.fleet.agent_bindings))
        )
        agent, workspace, agent_node = self.fleet.agent_bindings[binding_index]
        attached = self.fleet.attached[binding_index] if self.fleet.attached else None
        warm_pool_slot = (
            binding_index + 1 if binding_index < self.fleet.warm_pool_size else None
        )
        # The pool is filled before measurement; the driver sends only the real client request.
        prewarm_requested = False
        session_id = str(item["session"].get("session_id") or "")
        for attempt in range(args.retries + 1):
            job = ""
            corpus_configmap = ""
            trace_dir: Path | None = None
            try:
                log_phase(
                    f"trace {position + 1}/{len(self.experiment.queue)}: {session_id} "
                    f"workload={item['workload']} agent={agent} attempt={attempt + 1}"
                )
                self.observer.trace_started(
                    position=position,
                    total=len(self.experiment.queue),
                    session_id=session_id,
                    workload=str(item["workload"]),
                    agent=agent,
                    attempt=attempt + 1,
                )
                start = time.time()
                if attempt > 0 and item["workload"] == "software_engineering_qa":
                    assert self.storage is not None
                    # The preceding attempt may have edited the staged
                    # repository without moving HEAD. Recopy the pinned
                    # snapshot into this run-owned workspace before any
                    # diagnostic retry, bypassing the clean-stage cache.
                    stage_swe_repositories(
                        self.cluster,
                        args.openshell_namespace,
                        self.identity.run_hash,
                        {
                            binding_index: self.experiment.swe_tasks_by_agent[
                                binding_index
                            ]
                        },
                        self.storage.workspace_names,
                        self.fleet.agent_nodes,
                        self.storage.pvcs_by_node,
                        staging_node=self.identity.auxiliary_job_node,
                        checkpoint_dir=None,
                        scripts_by_agent={
                            binding_index: self.experiment.swe_script_dirs_by_agent[
                                binding_index
                            ]
                        },
                    )
                # Kubernetes Jobs are immutable; include a per-process suffix
                # so reruns never reuse a completed Job name. The suffix must
                # also be unique when several experiment controllers run
                # concurrently (concurrency sweeps launch one process per task
                # and they frequently start in the same second), so mix in a
                # stable hash of the output directory instead of the start time
                # alone.
                out_key = hashlib.sha256(
                    str(args.out.resolve()).encode("utf-8")
                ).hexdigest()[:6]
                run_id = f"{safe_name(args.out.name)[:6] or 'run'}-{int(start) % 1000000:06d}-{out_key}"
                self._wait_for_job_dispatch_slot()
                job, corpus_configmap, trace_dir, session_id = create_trace_job(
                    self.cluster,
                    item,
                    agent,
                    args.out / "traces",
                    args.system_namespace,
                    run_id,
                    attempt,
                    allow_cross_node=args.allow_cross_node,
                    prewarm_requested=prewarm_requested,
                    warm_pool_slot=warm_pool_slot,
                    warm_pool_size=self.fleet.warm_pool_size,
                    agent_node=agent_node,
                    placement_node=self.identity.auxiliary_job_node,
                    user_key=(
                        f"trace-replay:{session_id}:swe-prewarm-{self.identity.run_hash}"
                        if item["workload"] == "software_engineering_qa"
                        else None
                    ),
                    client_gap_ms=args.client_gap_ms,
                    driver_url=(
                        attached.driver_url(args.namespace) if attached else None
                    ),
                    driver_model=attached.model if attached else None,
                    driver_token=attached.token if attached else None,
                    driver_token_secret=attached.token_secret if attached else None,
                    driver_harness=attached.harness if attached else None,
                )
                self._collect(
                    job,
                    trace_dir,
                    session_id,
                    start,
                    agent,
                    workspace,
                    agent_node,
                    warm_pool_slot,
                    item,
                    binding_index,
                    attached,
                )
                metadata_path = trace_dir / "trace.json"
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                metadata["attempt_number"] = attempt + 1
                metadata["attempts_requested"] = args.retries + 1
                metadata["benchmark_eligible"] = attempt == 0
                metadata_path.write_text(
                    json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
                )
                self._record_attempt(
                    {
                        "session_id": session_id,
                        "position": position,
                        "agent": agent,
                        "attempt": attempt + 1,
                        "ok": True,
                        "start_unix": start,
                        "end_unix": time.time(),
                    }
                )
                log_phase(f"trace complete: {trace_dir}")
                self.observer.trace_finished(
                    position=position,
                    session_id=session_id,
                    workload=str(item["workload"]),
                    agent=agent,
                    seconds=time.time() - start,
                    ok=True,
                    attempt=attempt + 1,
                )
                return {
                    "position": position,
                    "session_id": session_id,
                    "agent": agent,
                    "ok": True,
                    "attempt": attempt + 1,
                }
            except Exception as exc:  # noqa: BLE001
                self._record_attempt(
                    {
                        "session_id": session_id,
                        "position": position,
                        "agent": agent,
                        "attempt": attempt + 1,
                        "ok": False,
                        "start_unix": locals().get("start"),
                        "end_unix": time.time(),
                        "error": str(exc),
                    }
                )
                if trace_dir is not None and job:
                    self._preserve_failed_logs(job, trace_dir)
                if attempt >= args.retries:
                    error = {
                        "position": position,
                        "session_id": session_id,
                        "agent": agent,
                        "ok": False,
                        "attempts": attempt + 1,
                        "error": str(exc),
                    }
                    with self._errors_lock:
                        with self.errors_path.open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps(error) + "\n")
                    LOG.error("trace failed permanently: %s", error)
                    self.observer.trace_finished(
                        position=position,
                        session_id=session_id,
                        workload=str(item["workload"]),
                        agent=agent,
                        seconds=time.time() - float(locals().get("start") or time.time()),
                        ok=False,
                        attempt=attempt + 1,
                    )
                    return error
                LOG.warning(
                    "trace failed; retrying: session=%s error=%s", session_id, exc
                )
            finally:
                token_secret = driver_token_secret_name(job) if job and attached and attached.token else ""
                cleanup_trace_resources(self.cluster, job, corpus_configmap, token_secret)
        raise AssertionError("unreachable")

    def _collect(
        self,
        job: str,
        trace_dir: Path,
        session_id: str,
        start: float,
        agent: str,
        workspace: str,
        agent_node: str,
        warm_pool_slot: int | None,
        item: dict[str, Any],
        binding_index: int,
        attached: AttachedAgent | None = None,
    ) -> None:
        """Collect one trace, restoring the owned Jaeger forward if it breaks."""
        args = self.args

        def collect() -> None:
            collect_trace(
                self.cluster,
                job,
                trace_dir,
                session_id,
                start,
                args.system_namespace,
                self.jaeger.url,
                agent,
                workspace,
                args.openshell_namespace,
                self.workloads.backends[item["workload"]],
                self.fleet.mock.recorder(binding_index + 1, agent),
                allow_cross_node=args.allow_cross_node,
                prewarm_requested=False,
                warm_pool_slot=warm_pool_slot,
                warm_pool_size=self.fleet.warm_pool_size,
                expected_node=agent_node,
                jaeger_supplier=self.jaeger.ensure,
                jaeger_io_lock=self._jaeger_io_lock,
                expected_cgroup_quota=self.experiment.tool_cgroup_quota,
                pod_selector=attached.pod_selector if attached else None,
                gateway_container=attached.container if attached else "gateway",
                otel_service=(
                    attached.jaeger_service if attached else "openclaw-gateway-shell"
                ),
                pod_listing=self._sandbox_listing,
                swe_staged_run_key=item.get("swe_staged_run_key", ""),
            )

        try:
            collect()
        except Exception as exc:  # noqa: BLE001
            message = str(exc).lower()
            if not any(
                token in message
                for token in ("jaeger", "connection refused", "urlopen error")
            ):
                raise
            LOG.warning(
                "Jaeger collection failed; restoring the owned port-forward: %s", exc
            )
            with self._jaeger_io_lock:
                self.jaeger.ensure(force=True)
            collect()

    def _record_attempt(self, record: dict[str, Any]) -> None:
        with self._errors_lock:
            with (self.args.out / "attempts.jsonl").open(
                "a", encoding="utf-8"
            ) as handle:
                handle.write(json.dumps(record) + "\n")

    def _preserve_failed_logs(self, job: str, trace_dir: Path) -> None:
        try:
            failure_log = self.cluster.run(
                [
                    "-n",
                    self.cluster.namespace,
                    "logs",
                    f"job/{job}",
                    "--all-containers=true",
                ],
                check=False,
            )
            if failure_log:
                (trace_dir / "failed-job.log").write_text(failure_log, encoding="utf-8")
        except Exception as log_exc:  # noqa: BLE001
            LOG.warning("unable to preserve failed Job logs for %s: %s", job, log_exc)
