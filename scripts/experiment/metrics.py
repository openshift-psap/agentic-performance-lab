"""Telemetry samplers and backend event collection."""

from __future__ import annotations

import csv
import json
import signal
import subprocess
import threading
import time
import urllib.request
from bisect import bisect_right
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import BASE_JAEGER, CGROUP_SAMPLE_COLUMNS, ROOT, log_phase
from .kubernetes import Cluster, _free_local_port, _wait_for_jaeger
from trace_replay_sim.backend_contract import Admission, BackendEventContractError, admit


def _start_cgroup_sampler(
    cluster: Cluster, namespace: str, pod: str, container: str, output: Path
) -> tuple[subprocess.Popen[str], Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    # `oc cp` requires tar in the destination container. OpenShell sandbox
    # images intentionally do not include tar, so stream the sampler through
    # stdin instead. This works with the minimal sandbox image as long as sh
    # and cat are present, and avoids changing the image or cluster state.
    sampler = (ROOT / "scripts/cgroup_sampler.sh").read_text(encoding="utf-8")
    cluster.run(
        [
            "-n",
            namespace,
            "exec",
            "-i",
            pod,
            "-c",
            container,
            "--",
            "sh",
            "-c",
            "cat > /tmp/trace-replay-cgroup-sampler.sh && chmod 700 /tmp/trace-replay-cgroup-sampler.sh",
        ],
        input_text=sampler,
    )
    handle = output.open("w", encoding="utf-8")
    process = subprocess.Popen(
        [
            "oc",
            "-n",
            namespace,
            "exec",
            pod,
            "-c",
            container,
            "--",
            "env",
            "CGROUP_SAMPLE_INTERVAL=0.100",
            "sh",
            "/tmp/trace-replay-cgroup-sampler.sh",
        ],
        env=cluster.env,
        stdout=handle,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    return process, handle


def _start_shared_gateway_sampler(
    cluster: Cluster,
    openshell_ns: str,
    out: Path,
) -> list[tuple[subprocess.Popen[str], Any]]:
    """Sample the shared gateway once for the run, never once per agent."""
    pod = cluster.run(
        [
            "-n",
            openshell_ns,
            "get",
            "pod",
            "-l",
            "app=openshell",
            "-o",
            "jsonpath={.items[0].metadata.name}",
        ],
        check=False,
    ).strip()
    if not pod:
        return []
    container = (
        cluster.run(
            [
                "-n",
                openshell_ns,
                "get",
                "pod",
                pod,
                "-o",
                "jsonpath={.spec.containers[0].name}",
            ],
            check=False,
        ).strip()
        or "gateway"
    )
    return [
        _start_cgroup_sampler(
            cluster,
            openshell_ns,
            pod,
            container,
            out / "shared_openshell_gateway_cgroup.csv",
        )
    ]


def _stop_cgroup_samplers(samplers: list[tuple[subprocess.Popen[str], Any]]) -> None:
    for process, _ in samplers:
        process.terminate()
    for process, handle in samplers:
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        handle.close()


def _cpu_quota_ratio(quota: str | None, period: str | None) -> float | None:
    """Return the CPU-time rate encoded by ``cpu.max``, or None if unbounded."""
    try:
        quota_us = int(str(quota).strip())
        period_us = int(str(period).strip())
    except (TypeError, ValueError):
        return None
    if quota_us <= 0 or period_us <= 0:
        return None
    return quota_us / period_us


def _merge_sandbox_cgroup_samples(cgroup_dir: Path, expected_quota: str = "") -> None:
    """Merge one file per sandbox into the canonical resource series.

    Multiple OpenShell sandboxes can be observed during one trace.  Writing
    all samplers directly to one file lets concurrent stdout streams
    interleave and corrupt rows.  Keep each sampler isolated, then merge only
    complete numeric rows after sampling stops.  Rows from older samplers that
    lack the throttling or PSI columns are padded with zeroes so downstream
    readers see one stable schema.

    When ``expected_quota`` is set, every sample must show that CPU rate.  The
    limit is applied to the sandbox pod at creation; this gate makes a silently
    unbounded sandbox fail the run instead of producing invalid measurements.
    """
    raw_dir = cgroup_dir / "sandbox_samples"
    sources: dict[str, list[dict[str, str]]] = {}
    expected_ratio = (
        _cpu_quota_ratio(*expected_quota.split()) if expected_quota else None
    )
    if expected_quota and expected_ratio is None:
        raise ValueError(f"invalid expected sandbox CPU quota: {expected_quota!r}")
    for path in sorted(raw_dir.glob("*.csv")) if raw_dir.exists() else []:
        try:
            with path.open(encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    try:
                        epoch_ns = int(row.get("epoch_ns") or 0)
                        cpu_usage_usec = int(row.get("cpu_usage_usec") or 0)
                        memory_bytes = int(row.get("memory_bytes") or 0)
                    except ValueError:
                        continue
                    if not (epoch_ns > 0 and cpu_usage_usec >= 0 and memory_bytes >= 0):
                        continue
                    if expected_ratio is not None:
                        observed_ratio = _cpu_quota_ratio(
                            row.get("cpu_quota"), row.get("cpu_period")
                        )
                        if (
                            observed_ratio is None
                            or abs(observed_ratio - expected_ratio) > 1e-6
                        ):
                            raise RuntimeError(
                                f"sandbox CPU quota mismatch in {path.name}: "
                                f"expected {expected_quota}, observed "
                                f"{row.get('cpu_quota')} {row.get('cpu_period')}"
                            )
                    merged = {
                        column: (row.get(column) or "0")
                        for column in CGROUP_SAMPLE_COLUMNS
                    }
                    merged["epoch_ns"] = str(epoch_ns)
                    merged["cpu_usage_usec"] = str(cpu_usage_usec)
                    merged["memory_bytes"] = str(memory_bytes)
                    sources.setdefault(path.name, []).append(merged)
        except OSError:
            continue
    if expected_ratio is not None and not any(sources.values()):
        raise RuntimeError(
            f"sandbox CPU quota {expected_quota} was not observed in any cgroup sample"
        )
    for source_rows in sources.values():
        source_rows.sort(key=lambda row: int(row["epoch_ns"]))
        if any(
            int(current["cpu_usage_usec"]) < int(previous["cpu_usage_usec"])
            for previous, current in zip(source_rows, source_rows[1:])
        ):
            raise RuntimeError("sandbox CPU counter reset within one sampler series")

    if len(sources) <= 1:
        rows = next(iter(sources.values()), [])
    else:
        # A cumulative counter cannot be concatenated across cgroups: a rate
        # computed between pod A and pod B would be meaningless. Interpolate
        # each pod's counter on the union of timestamps, subtract its initial
        # value, then sum the increments. Before its first sample a pod adds
        # zero; after its last sample its counter remains constant.
        counter_columns = (
            "cpu_usage_usec",
            "user_usec",
            "system_usec",
            "nr_throttled",
            "throttled_usec",
            "cpu_pressure_some_total",
            "cpu_pressure_full_total",
        )
        gauge_columns = (
            "cpu_pressure_some_avg10",
            "cpu_pressure_full_avg10",
            "memory_pressure_some_avg10",
            "memory_pressure_full_avg10",
            "io_pressure_some_avg10",
        )
        timelines = [
            ([int(row["epoch_ns"]) for row in source_rows], source_rows)
            for source_rows in sources.values()
            if source_rows
        ]
        timestamps = sorted(
            {timestamp for times, _ in timelines for timestamp in times}
        )
        rows = []
        for timestamp in timestamps:
            aggregate: dict[str, str] = {
                column: "0" for column in CGROUP_SAMPLE_COLUMNS
            }
            aggregate["epoch_ns"] = str(timestamp)
            counters = {column: 0.0 for column in counter_columns}
            gauges = {column: 0.0 for column in gauge_columns}
            memory = 0
            working_set = 0
            inactive_file = 0
            memory_anon = 0
            memory_file = 0
            quota_cores = 0.0
            for times, source_rows in timelines:
                position = bisect_right(times, timestamp) - 1
                if position < 0:
                    continue
                first = source_rows[0]
                before = source_rows[position]
                after = (
                    source_rows[position + 1]
                    if position + 1 < len(source_rows)
                    else before
                )
                fraction = (
                    (timestamp - times[position])
                    / (times[position + 1] - times[position])
                    if position + 1 < len(times)
                    and times[position + 1] > times[position]
                    else 0.0
                )
                for column in counter_columns:
                    left = float(before[column])
                    right = float(after[column])
                    baseline = float(first[column])
                    counters[column] += max(
                        0.0, left + fraction * (right - left) - baseline
                    )
                if timestamp <= times[-1]:
                    memory += int(before["memory_bytes"])
                    working_set += int(before["memory_working_set_bytes"])
                    inactive_file += int(before["memory_inactive_file_bytes"])
                    memory_anon += int(before["memory_anon_bytes"])
                    memory_file += int(before["memory_file_bytes"])
                    quota_cores += (
                        _cpu_quota_ratio(
                            before.get("cpu_quota"), before.get("cpu_period")
                        )
                        or 0.0
                    )
                    for column in gauge_columns:
                        gauges[column] = max(gauges[column], float(before[column]))
            aggregate["memory_bytes"] = str(memory)
            aggregate["memory_working_set_bytes"] = str(working_set)
            aggregate["memory_inactive_file_bytes"] = str(inactive_file)
            aggregate["memory_anon_bytes"] = str(memory_anon)
            aggregate["memory_file_bytes"] = str(memory_file)
            aggregate["cpu_quota"] = (
                str(round(quota_cores * 100000)) if quota_cores else "max"
            )
            aggregate["cpu_period"] = "100000"
            aggregate.update(
                {column: str(round(value)) for column, value in counters.items()}
            )
            aggregate.update({column: str(value) for column, value in gauges.items()})
            rows.append(aggregate)
        (cgroup_dir / "openshell_sandbox_merge.json").write_text(
            json.dumps(
                {
                    "schema": "agentic.trace-replay.sandbox-cgroup-merge.v1",
                    "sources": sorted(sources),
                    "method": "sum per-sandbox baseline-subtracted counters at union timestamps; sum active memory gauges",
                    "pressure_avg10_method": "max of active sources; inspect raw sandbox_samples for per-pod values",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    output = cgroup_dir / "openshell_sandbox.csv"
    with output.open("w", encoding="utf-8") as handle:
        handle.write(",".join(CGROUP_SAMPLE_COLUMNS) + "\n")
        for row in rows:
            handle.write(
                ",".join(row[column] for column in CGROUP_SAMPLE_COLUMNS) + "\n"
            )


def _valid_cgroup_row_count(path: Path) -> int:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return 0
    count = 0
    for line in lines[1:]:
        fields = line.split(",")
        if len(fields) < 3:
            continue
        try:
            epoch_ns, cpu_usage_usec, memory_bytes = (
                int(field) for field in fields[:3]
            )
        except ValueError:
            continue
        if epoch_ns > 0 and cpu_usage_usec >= 0 and memory_bytes >= 0:
            count += 1
    return count


def _epoch_from_k8s(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _decode_json_log_events(
    text: str, session_id: str, event_name: str
) -> list[dict[str, Any]]:
    """Extract this session's events from a shared backend log stream.

    The backend may emit JSON events to stdout. Several controllers share the
    same backend, and concurrent writes can interleave two complete events on
    one log line. Decode every JSON object on a line instead of one object per
    line, so an interleaved write cannot hide this run's event.
    """
    events: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()
    for line in text.splitlines():
        cursor = line.find("{")
        while cursor >= 0:
            try:
                value, offset = decoder.raw_decode(line[cursor:])
            except json.JSONDecodeError:
                # Keep any objects that already decoded earlier on this line;
                # a truncated tail must not discard them.
                break
            cursor = line.find("{", cursor + offset)
            if (
                isinstance(value, dict)
                and value.get("event") == event_name
                and str(value.get("session_id") or "") == session_id
            ):
                events.append(value)
    return events


def _collect_backend_events(
    cluster: Cluster,
    backend: Any,
    session_id: str,
    start: float,
    trace_ids: set[str],
    *,
    run_key: str = "",
    end: float | None = None,
    report_path: Path | None = None,
) -> Admission:
    """Collect only the current session from the resolved backend deployment.

    Workload pods emit canonical events to stdout, and the backends also keep
    the same events in their read-only ``/events`` endpoint.  Read the bounded
    log window and merge that endpoint, so a partially flushed log cannot drop
    events for this session; this changes no backend or cluster state.

    Admission is decided by :mod:`trace_replay_sim.backend_contract`.  When the
    backend recorded events but none of them can be tied to this trace, the
    backend does not honour the contract of this commit and the run fails with
    a report instead of writing a header-only CSV.
    """
    if not trace_ids and not run_key:
        raise ValueError(
            "current Jaeger trace IDs or a replay run key are required for backend event collection"
        )
    since = (
        datetime.fromtimestamp(max(0.0, start - 5.0), timezone.utc)
        .isoformat()
        .replace("+00:00", "Z")
    )
    window = (start, end) if end is not None else None

    def decide(candidates: list[dict[str, Any]]) -> Admission:
        return admit(candidates, trace_ids=trace_ids, run_key=run_key, window=window)

    # Concurrent experiment controllers read the same shared backend log
    # stream.  A transient API/stream failure would otherwise look like "this
    # session emitted no events" and fail output validation, so retry an empty
    # read before consulting the read-only /events endpoint.
    log_events: list[dict[str, Any]] = []
    for attempt in range(3):
        logs = cluster.run(
            [
                "-n",
                backend.namespace,
                "logs",
                f"deployment/{backend.name}",
                "--timestamps",
                "--since-time",
                since,
            ],
            check=False,
        )
        log_events = _decode_json_log_events(logs, session_id, backend.event_name)
        if decide(log_events).accepted:
            break
        if logs.strip() or attempt == 2:
            break
        time.sleep(2.0)

    # A log stream can be read mid-flush: earlier events of this trace are
    # visible while the tail is not. Merge the endpoint, then admit once so a
    # duplicate seen in both sources keeps the latest copy.
    endpoint_events = _backend_events_from_endpoint(cluster, backend, session_id)
    admission = admit(
        log_events + endpoint_events,
        trace_ids=trace_ids,
        run_key=run_key,
        window=window,
        sources={"log": len(log_events), "endpoint": len(endpoint_events)},
    )
    report = admission.report(
        backend=backend.name,
        namespace=backend.namespace,
        session_id=session_id,
        run_key=run_key,
        trace_ids=sorted(trace_ids),
        window={"start": start, "end": end},
    )
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not admission.admissible:
        reasons = ", ".join(
            f"{rejection.reason}={rejection.count}" for rejection in admission.rejected
        )
        raise BackendEventContractError(
            f"backend {backend.namespace}/{backend.name} emitted "
            f"{admission.candidates} event(s) for session {session_id} and admitted none "
            f"({reasons}); the deployed backend does not honour the event contract "
            f"declared by this commit",
            report,
        )
    return admission


_PROBE_SCRIPT = (
    "for py in python python3 /opt/venv/bin/python; do"
    ' command -v "$py" >/dev/null 2>&1'
    ' && "$py" -c "$0" 2>/dev/null && exit 0; done; exit 1'
)


def fetch_backend_json(
    cluster: Cluster, backend: Any, path: str
) -> dict[str, Any]:
    """Read a JSON document from a backend's loopback listener.

    The probe runs inside the backend pod because the listener is not exposed
    outside it, and images differ in which interpreter is on ``PATH`` (the
    AppWorld image only ships a virtualenv Python), so the probe tries the
    usual ones.  An unreachable document yields ``{}``; callers decide whether
    that is fatal.
    """
    port = int(getattr(backend, "port", 0) or 0)
    if not port:
        return {}
    code = (
        "import json,urllib.request;"
        f"print(json.dumps(json.load(urllib.request.urlopen('http://127.0.0.1:{port}{path}'))))"
    )
    raw = cluster.run(
        [
            "-n",
            backend.namespace,
            "exec",
            f"deployment/{backend.name}",
            "--",
            "sh",
            "-c",
            _PROBE_SCRIPT,
            code,
        ],
        check=False,
    )
    for line in reversed(str(raw).splitlines()):
        candidate = line.strip()
        if not candidate.startswith("{"):
            continue
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    return {}


def _backend_events_from_endpoint(
    cluster: Cluster, backend: Any, session_id: str
) -> list[dict[str, Any]]:
    """Read this session's events from the backend's loopback ``/events`` URL.

    The domain backend exposes ``/events`` on its loopback listener.  Read it
    from the existing deployment so the controller does not need a new
    Service, port-forward, or pod mutation.
    """
    payload = fetch_backend_json(cluster, backend, "/events")
    if not isinstance(payload.get("events"), list):
        return []
    return [
        event
        for event in payload["events"]
        if isinstance(event, dict)
        and event.get("event") == backend.event_name
        and str(event.get("session_id") or "") == session_id
    ]


class JaegerPortForward:
    """Keep a controller-owned local port-forward to the Jaeger service alive."""

    def __init__(self, cluster: Cluster, system_namespace: str) -> None:
        self.cluster = cluster
        self.system_namespace = system_namespace
        self._lock = threading.Lock()
        self._process = self._start()

    def _start(self) -> tuple[subprocess.Popen[str], str]:
        port = _free_local_port()
        process = subprocess.Popen(
            [
                "oc",
                "-n",
                self.system_namespace,
                "port-forward",
                f"svc/{BASE_JAEGER}",
                f"{port}:16686",
            ],
            env=self.cluster.env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return process, f"http://127.0.0.1:{port}"

    @property
    def url(self) -> str:
        return self._process[1]

    def ensure(self, *, force: bool = False) -> str:
        """Return a reachable Jaeger URL, restarting the forward when needed."""
        with self._lock:
            process, url = self._process
            if not force and process.poll() is None:
                try:
                    with urllib.request.urlopen(f"{url}/api/services", timeout=2):
                        return url
                except Exception:  # noqa: BLE001
                    pass
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)
            self._process = self._start()
            _wait_for_jaeger(self._process[1], self._process[0])
            log_phase(f"telemetry: Jaeger port-forward restored at {self._process[1]}")
            return self._process[1]

    def wait_ready(self) -> None:
        """Wait for the very first forward to serve requests."""
        _wait_for_jaeger(self.url, self._process[0])

    def close(self) -> None:
        process, _ = self._process
        process.send_signal(signal.SIGTERM)
        process.wait(timeout=10)
