"""Sandbox pod discovery, cgroup sampling, and lifecycle observation."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from .config import LOG, SANDBOX_POLL_INTERVAL_SECONDS, safe_name
from .kubernetes import Cluster
from .metrics import (
    _epoch_from_k8s,
    _merge_sandbox_cgroup_samples,
    _start_cgroup_sampler,
    _stop_cgroup_samplers,
)


class PodListingCache:
    """Share one namespace pod listing across concurrently collecting traces."""

    def __init__(
        self,
        cluster: Cluster,
        namespace: str,
        ttl: float = SANDBOX_POLL_INTERVAL_SECONDS,
    ) -> None:
        self._cluster = cluster
        self._namespace = namespace
        self._ttl = ttl
        self._lock = threading.Lock()
        self._listed_at = 0.0
        self._payload: dict[str, Any] | None = None

    def get(self) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            if self._payload is not None and now - self._listed_at < self._ttl:
                return self._payload
            self._payload = self._cluster.json(["-n", self._namespace, "get", "pods"])
            self._listed_at = now
            return self._payload


def sandbox_matches(pod: dict[str, Any], pod_name: str, workspace: str) -> bool:
    """Match only this run's sandbox, without assuming pod-name syntax.

    OpenShell versions have used both ``<workspace>--<id>`` and
    ``<workspace>-<id>`` pod names. Checking names, labels, and annotations
    keeps collection version-tolerant while excluding unrelated sandboxes.
    """
    metadata = pod.get("metadata") or {}
    values = [pod_name]
    values.extend(str(value) for value in (metadata.get("labels") or {}).values())
    values.extend(str(value) for value in (metadata.get("annotations") or {}).values())

    # Workspace names are prefixes of OpenShell pod names. Require a delimiter
    # after the full workspace so ``...-1`` cannot match ``...-10``.
    def has_workspace_boundary(value: str) -> bool:
        start = value.find(workspace)
        while start >= 0:
            end = start + len(workspace)
            if end == len(value) or not value[end].isalnum():
                return True
            start = value.find(workspace, start + 1)
        return False

    return any(has_workspace_boundary(value) for value in values)


class SandboxWatcher:
    """Observe the trace's sandbox pod and sample its cgroup."""

    def __init__(
        self,
        cluster: Cluster,
        namespace: str,
        workspace: str,
        cgroup_dir: Path,
        *,
        expected_node: str | None = None,
        allow_cross_node: bool = False,
        interval: float = SANDBOX_POLL_INTERVAL_SECONDS,
        pod_listing: PodListingCache | None = None,
    ) -> None:
        self._cluster = cluster
        self._namespace = namespace
        self._workspace = workspace
        self._cgroup_dir = cgroup_dir
        self._expected_node = expected_node or cluster.node
        self._allow_cross_node = allow_cross_node
        self._interval = interval
        self._pod_listing = pod_listing or PodListingCache(cluster, namespace)
        self.records: dict[str, dict[str, Any]] = {}
        self.errors: list[str] = []
        self._samplers: list[Any] = []
        self._sampler_started: set[str] = set()
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._closed = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._run,
            name="trace-replay-sandbox-cgroup-watcher",
            daemon=True,
        )
        self._thread.start()

    def snapshot(self) -> tuple[dict[str, Any], ...]:
        with self._lock:
            return tuple(dict(record) for record in self.records.values())

    def stop(self, expected_quota: str = "") -> None:
        self._stop_event.set()
        with self._lock:
            self._closed = True
            samplers, self._samplers = self._samplers, []
        _stop_cgroup_samplers(samplers)
        if self._thread is not None:
            self._thread.join(timeout=5)
        _merge_sandbox_cgroup_samples(self._cgroup_dir, expected_quota)

    def _run(self) -> None:
        while not self._stop_event.wait(self._interval):
            try:
                pods = self._pod_listing.get()
            except Exception as exc:  # noqa: BLE001
                self.errors.append(str(exc))
                return
            for pod in pods.get("items", []):
                if not self._observe(pod):
                    return

    def _observe(self, pod: dict[str, Any]) -> bool:
        metadata = pod.get("metadata") or {}
        name = str(metadata.get("name") or "")
        if name == "openshell-0" or not sandbox_matches(pod, name, self._workspace):
            return True
        spec = pod.get("spec") or {}
        status = pod.get("status") or {}
        conditions = status.get("conditions") or []
        ready_condition = next(
            (condition for condition in conditions if condition.get("type") == "Ready"),
            {},
        )
        created_unix = _epoch_from_k8s(metadata.get("creationTimestamp"))
        ready_unix = (
            (_epoch_from_k8s(ready_condition.get("lastTransitionTime")) or time.time())
            if ready_condition.get("status") == "True"
            else None
        )
        with self._lock:
            record = self.records.setdefault(
                name, {"pod": name, "observed_unix": time.time()}
            )
            record.update(
                {
                    "node": spec.get("nodeName"),
                    "phase": status.get("phase"),
                    "created_unix": created_unix,
                    "started_unix": _epoch_from_k8s(status.get("startTime")),
                    "ready_unix": ready_unix,
                    "ready": ready_condition.get("status") == "True",
                    "ready_reason": ready_condition.get("reason"),
                    "last_observed_unix": time.time(),
                }
            )
        # A Pending pod has no nodeName yet. Enforce the node constraint only
        # after Kubernetes has assigned one.
        assigned_node = spec.get("nodeName")
        if (
            not self._allow_cross_node
            and assigned_node
            and assigned_node != self._expected_node
        ):
            self.errors.append(
                f"sandbox {name} scheduled on {assigned_node}, "
                f"expected {self._expected_node}"
            )
            return False
        containers = [str(item.get("name")) for item in spec.get("containers", [])]
        container = (
            "agent" if "agent" in containers else (containers[0] if containers else "")
        )
        if (
            status.get("phase") == "Running"
            and container
            and name not in self._sampler_started
        ):
            self._start_sampler(name, container)
        return True

    def _start_sampler(self, pod_name: str, container: str) -> None:
        sampler_path = (
            self._cgroup_dir / "sandbox_samples" / f"{safe_name(pod_name)}.csv"
        )
        try:
            sampler = _start_cgroup_sampler(
                self._cluster,
                self._namespace,
                pod_name,
                container,
                sampler_path,
            )
        except Exception as exc:  # noqa: BLE001
            # A transient exec failure under concurrent load must not kill the
            # watcher; retry on the next poll.
            LOG.debug("cgroup sampler for %s not started yet: %s", pod_name, exc)
            return
        with self._lock:
            if self._closed:
                _stop_cgroup_samplers([sampler])
                return
            self._samplers.append(sampler)
        self._sampler_started.add(pod_name)
