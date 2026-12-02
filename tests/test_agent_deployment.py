"""Tests for the per-agent deployment builder building blocks."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest

from experiment.agent_deployment import AgentDeploymentContext, clone_agent_config
from experiment.config import OPENSHELL_GATEWAY_NAME
from trace_replay_sim.mock_plan import MockPlan


class _Cluster:
    namespace = "agents"

    def __init__(self, configmap: dict[str, Any]) -> None:
        self.configmap = configmap
        self.applied: list[dict[str, Any]] = []

    def json(self, args: list[str]) -> dict[str, Any]:
        return json.loads(json.dumps(self.configmap))

    def apply_json(self, payload: dict[str, Any]) -> None:
        self.applied.append(payload)


def _configmap(*, workspace: str = "/sandbox/old") -> dict[str, Any]:
    raw = {
        "plugins": {
            "entries": {
                "openshell": {
                    "config": {
                        "workspace": workspace,
                        "gatewayEndpoint": "http://old-gateway:8080",
                    }
                }
            }
        },
        "models": {
            "providers": {"main": {"baseUrl": "http://old-mock/v1", "apiKey": "x"}}
        },
        "agents": {
            "defaults": {"models": {"default": {"params": {"contextLength": 1000}}}},
            "list": [{"models": {"other": {"params": {}}}}],
        },
    }
    return {
        "metadata": {
            "name": "base-config",
            "uid": "uid-1",
            "resourceVersion": "42",
            "creationTimestamp": "then",
            "managedFields": [{"manager": "kubectl"}],
        },
        "data": {"openclaw.json": json.dumps(raw)},
    }


def _context(**overrides: Any) -> AgentDeploymentContext:
    values: dict[str, Any] = {
        "cluster": _Cluster(_configmap()),
        "reuse": False,
        "workspace_prefix": "ws",
        "deployment_prefix": "run",
        "appworld_endpoint": None,
        "internal_api_endpoints": None,
        "mock": None,
        "gateway_endpoint": None,
        "openshell_client_secret": None,
        "allow_cross_node": False,
        "reuse_existing_workspaces": False,
        "sandbox_cpu_limit": None,
        "openshell_cli_version": "0.1.3",
        "simulated_ttft_ms": None,
        "simulated_itl_ms": None,
        "planned_nodes": ("node-a", "node-b"),
        "shared_workspace_pvc": None,
        "shared_workspace_pvcs": None,
        "sandbox_images": None,
        "swe_command_maps": None,
        "global_indices": (1, 2),
    }
    values.update(overrides)
    return AgentDeploymentContext(**values)


def test_helpers_map_slot_to_planned_inputs() -> None:
    context = _context(
        sandbox_images=["image-a", None],
        swe_command_maps=[{"a": ["bash"]}, None],
        shared_workspace_pvcs={"node-a": "pvc-a", "node-b": "pvc-b"},
    )
    assert context.node_for(2) == "node-b"
    assert context.global_index_for(2) == 2
    assert context.sandbox_image_for(1) == "image-a"
    assert context.sandbox_image_for(2) is None
    assert context.swe_command_map_for(1) == {"a": ["bash"]}
    assert context.swe_command_map_for(2) is None
    assert context.workspace_pvc_for("node-b") == "pvc-b"


def test_workspace_pvc_falls_back_to_single_pvc() -> None:
    context = _context(shared_workspace_pvc="shared-pvc")
    assert context.workspace_pvc_for("node-a") == "shared-pvc"


def test_workspace_pvc_names_the_unmapped_node() -> None:
    context = _context(shared_workspace_pvcs={"node-a": "pvc-a"})
    with pytest.raises(ValueError, match="node-b"):
        context.workspace_pvc_for("node-b")


def test_clone_config_rewrites_experiment_owned_fields(monkeypatch) -> None:
    monkeypatch.delenv("TRACE_REPLAY_OPEN_SHELL_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("TRACE_REPLAY_REPLAY_CONTEXT_LENGTH", raising=False)
    cluster = _Cluster(_configmap())
    mock = MockPlan("shared", "agents", "mock-run", services=("mock-a",))

    digest = clone_agent_config(
        cluster,
        "base-config",
        "run-config-01",
        "ws-1",
        pin_sandbox=True,
        shared_workspace_pvc="pvc-a",
        mock=mock,
        agent_index=1,
        gateway_endpoint="https://gateway:8080",
    )

    assert len(cluster.applied) == 1
    applied = cluster.applied[0]
    assert applied["metadata"]["name"] == "run-config-01"
    assert applied["metadata"]["labels"] == {
        "app": "run-config-01",
        "managed-by": "trace-replay-experiment",
    }
    for key in ("uid", "resourceVersion", "creationTimestamp", "managedFields"):
        assert key not in applied["metadata"]

    raw = json.loads(applied["data"]["openclaw.json"])
    entry = raw["plugins"]["entries"]["openshell"]["config"]
    assert entry["command"] == "/opt/openshell/bin/openshell-pinned"
    assert "workspace" not in entry
    assert "gatewayEndpoint" not in entry
    assert entry["gateway"] == OPENSHELL_GATEWAY_NAME
    assert entry["remoteWorkspaceDir"] == "/sandbox/openclaw/workspace"
    assert entry["timeoutSeconds"] == 900
    assert raw["models"]["providers"]["main"]["baseUrl"] == mock.endpoint(1)
    assert raw["models"]["providers"]["main"]["apiKey"]
    for models in (
        raw["agents"]["defaults"]["models"],
        raw["agents"]["list"][0]["models"],
    ):
        for model_config in models.values():
            assert model_config["params"]["contextLength"] == 262144
    assert (
        digest == hashlib.sha256(applied["data"]["openclaw.json"].encode()).hexdigest()
    )


def test_clone_config_leaves_wrapper_unpinned_when_cross_node(monkeypatch) -> None:
    monkeypatch.delenv("TRACE_REPLAY_OPEN_SHELL_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("TRACE_REPLAY_REPLAY_CONTEXT_LENGTH", raising=False)
    cluster = _Cluster(_configmap())

    clone_agent_config(
        cluster,
        "base-config",
        "run-config-01",
        "ws-1",
        pin_sandbox=False,
    )

    raw = json.loads(cluster.applied[0]["data"]["openclaw.json"])
    entry = raw["plugins"]["entries"]["openshell"]["config"]
    assert entry["command"] == "/opt/openshell/bin/openshell"
    assert "gateway" not in entry
    assert raw["models"]["providers"]["main"]["baseUrl"] == "http://old-mock/v1"
