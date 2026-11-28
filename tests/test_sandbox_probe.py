"""Unit tests for sandbox pod discovery and cgroup sampling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from experiment.sandbox_probe import PodListingCache, SandboxWatcher, sandbox_matches


class FakeCluster:
    def __init__(self, listing: dict[str, Any] | None = None) -> None:
        self.node = "node-a"
        self.listing = listing or {"items": []}
        self.calls = 0

    def json(self, args: list[str]) -> dict[str, Any]:
        self.calls += 1
        return self.listing


def _pod(
    name: str,
    *,
    labels: dict[str, str] | None = None,
    annotations: dict[str, str] | None = None,
    node: str = "node-a",
    phase: str = "Running",
    ready: bool = True,
    container: str = "agent",
) -> dict[str, Any]:
    return {
        "metadata": {
            "name": name,
            "labels": labels or {},
            "annotations": annotations or {},
            "creationTimestamp": "2026-11-26T10:00:00Z",
        },
        "spec": {
            "nodeName": node,
            "containers": [{"name": container}],
        },
        "status": {
            "phase": phase,
            "startTime": "2026-11-26T10:00:01Z",
            "conditions": [
                {
                    "type": "Ready",
                    "status": "True" if ready else "False",
                    "lastTransitionTime": "2026-11-26T10:00:03Z",
                }
            ],
        },
    }


def test_matches_pod_name_with_double_dash() -> None:
    assert sandbox_matches(
        _pod("trace-replay-ws--abc"), "trace-replay-ws--abc", "trace-replay-ws"
    )


def test_matches_single_dash_pod_name() -> None:
    assert sandbox_matches(
        _pod("trace-replay-ws-abc"), "trace-replay-ws-abc", "trace-replay-ws"
    )


def test_matches_label_value() -> None:
    pod = _pod("openshell-sandbox", labels={"workspace": "trace-replay-ws"})
    assert sandbox_matches(pod, "openshell-sandbox", "trace-replay-ws")


def test_matches_annotation_value() -> None:
    pod = _pod("sandbox", annotations={"agent.openclaw/workspace": "trace-replay-ws"})
    assert sandbox_matches(pod, "sandbox", "trace-replay-ws")


def test_requires_workspace_boundary() -> None:
    assert not sandbox_matches(
        _pod("trace-replay-ws-10"), "trace-replay-ws-10", "trace-replay-ws-1"
    )
    assert not sandbox_matches(_pod("unrelated"), "unrelated", "trace-replay-ws")


def test_pod_listing_cache_reuses_payload_within_ttl() -> None:
    cluster = FakeCluster()
    cache = PodListingCache(cluster, "openshell", ttl=60.0)
    first = cache.get()
    second = cache.get()
    assert first is second
    assert cluster.calls == 1


def test_pod_listing_cache_refreshes_after_ttl() -> None:
    cluster = FakeCluster()
    cache = PodListingCache(cluster, "openshell", ttl=0.0)
    cache.get()
    cache.get()
    assert cluster.calls == 2


def _watcher(
    cluster: FakeCluster,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    allow_cross_node: bool = False,
) -> tuple[SandboxWatcher, list[list[Any]]]:
    started: list[list[Any]] = []

    def fake_sampler(cluster_arg, namespace, pod, container, output):
        started.append([pod, container, output])
        return ("sampler", None)

    monkeypatch.setattr("experiment.sandbox_probe._start_cgroup_sampler", fake_sampler)
    watcher = SandboxWatcher(
        cluster,
        "openshell",
        "trace-replay-ws",
        tmp_path / "cgroup",
        allow_cross_node=allow_cross_node,
        interval=0.01,
        pod_listing=PodListingCache(cluster, "openshell", ttl=60.0),
    )
    return watcher, started


def test_watcher_records_ready_pod_and_starts_sampler_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster = FakeCluster()
    watcher, started = _watcher(cluster, tmp_path, monkeypatch)
    pod = _pod("trace-replay-ws--abc")
    assert watcher._observe(pod) is True
    assert watcher._observe(pod) is True
    assert watcher.records["trace-replay-ws--abc"]["ready"] is True
    assert started == [
        [
            "trace-replay-ws--abc",
            "agent",
            tmp_path / "cgroup" / "sandbox_samples" / "trace-replay-ws--abc.csv",
        ]
    ]


def test_watcher_reports_wrong_node_and_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster = FakeCluster()
    watcher, started = _watcher(cluster, tmp_path, monkeypatch)
    assert watcher._observe(_pod("trace-replay-ws--abc", node="node-b")) is False
    assert "expected node-a" in watcher.errors[0]
    assert started == []


def test_watcher_allows_cross_node_when_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster = FakeCluster()
    watcher, _ = _watcher(cluster, tmp_path, monkeypatch, allow_cross_node=True)
    assert watcher._observe(_pod("trace-replay-ws--abc", node="node-b")) is True
    assert watcher.errors == []


def test_watcher_ignores_openshell_controller_pod(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster = FakeCluster()
    watcher, _ = _watcher(cluster, tmp_path, monkeypatch)
    assert (
        watcher._observe(_pod("openshell-0", labels={"workspace": "trace-replay-ws"}))
        is True
    )
    assert watcher.records == {}


def test_watcher_snapshot_is_a_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster = FakeCluster()
    watcher, _ = _watcher(cluster, tmp_path, monkeypatch)
    watcher._observe(_pod("trace-replay-ws--abc"))
    snapshot = watcher.snapshot()
    assert snapshot[0]["pod"] == "trace-replay-ws--abc"
    snapshot[0]["ready"] = False
    assert watcher.records["trace-replay-ws--abc"]["ready"] is True


def test_watcher_stop_stops_samplers_and_merges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster = FakeCluster()
    watcher, _ = _watcher(cluster, tmp_path, monkeypatch)
    watcher._observe(_pod("trace-replay-ws--abc"))
    stopped: list[list[Any]] = []
    merged: list[tuple[Path, str]] = []
    monkeypatch.setattr(
        "experiment.sandbox_probe._stop_cgroup_samplers",
        lambda samplers: stopped.extend(samplers),
    )
    monkeypatch.setattr(
        "experiment.sandbox_probe._merge_sandbox_cgroup_samples",
        lambda path, quota: merged.append((path, quota)),
    )
    watcher.stop("2 4")
    assert stopped == [("sampler", None)]
    assert merged == [(tmp_path / "cgroup", "2 4")]
