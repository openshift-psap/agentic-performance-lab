"""Tests for the idempotent OpenClaw deployment patches."""

from __future__ import annotations

import hashlib
from typing import Any

import pytest

from experiment.agent_patches import (
    install_local_mock_sidecar,
    install_plugin_compat_shim,
    install_swe_preflight_allowlist,
    pin_openshell_cli_version,
    pin_openshell_plugin_version,
)
from experiment.config import (
    EXPERIMENT_OPENCLAW_IMAGE,
    EXPERIMENT_OPENSHELL_PLUGIN_VERSION,
)
from trace_replay_sim.mock_plan import MockPlan


def _deployment(
    *,
    init_args: str = "node openclaw.mjs doctor\n",
    gateway_image: str = EXPERIMENT_OPENCLAW_IMAGE,
) -> dict[str, Any]:
    return {
        "spec": {
            "template": {
                "spec": {
                    "containers": [
                        {
                            "name": "gateway",
                            "image": gateway_image,
                            "env": [],
                            "args": [],
                        }
                    ],
                    "initContainers": [{"name": "init-config", "args": [init_args]}],
                }
            }
        }
    }


def _init_args(deployment: dict[str, Any]) -> str:
    return deployment["spec"]["template"]["spec"]["initContainers"][0]["args"][0]


def test_pin_cli_version_updates_once() -> None:
    deployment = _deployment()
    deployment["spec"]["template"]["spec"]["initContainers"].append(
        {"name": "install-openshell-cli", "args": ['ver = "0.1.2"\n']}
    )
    assert pin_openshell_cli_version(deployment, "0.1.3") is True
    script = deployment["spec"]["template"]["spec"]["initContainers"][1]["args"][0]
    assert script == 'ver = "0.1.3"\n'
    assert pin_openshell_cli_version(deployment, "0.1.3") is False


def test_pin_cli_version_requires_installer_container() -> None:
    with pytest.raises(RuntimeError, match="install-openshell-cli"):
        pin_openshell_cli_version(_deployment(), "0.1.3")


def test_pin_cli_version_requires_recognized_version() -> None:
    deployment = _deployment()
    deployment["spec"]["template"]["spec"]["initContainers"].append(
        {"name": "install-openshell-cli", "args": ["echo no-version\n"]}
    )
    with pytest.raises(RuntimeError, match="no recognized OpenShell CLI version"):
        pin_openshell_cli_version(deployment, "0.1.3")


def test_pin_plugin_version_pins_release_once() -> None:
    deployment = _deployment(
        init_args="npm install @openclaw/openshell-sandbox@9.9.9\nnode openclaw.mjs doctor\n"
    )
    assert pin_openshell_plugin_version(deployment) is True
    assert (
        f"@openclaw/openshell-sandbox@{EXPERIMENT_OPENSHELL_PLUGIN_VERSION}"
        in _init_args(deployment)
    )
    assert pin_openshell_plugin_version(deployment) is False


def test_plugin_compat_shim_inserts_once() -> None:
    deployment = _deployment()
    assert install_plugin_compat_shim(deployment) is True
    assert "# trace-replay-compat-isPathInside-v2-openshell-name" in _init_args(
        deployment
    )
    assert install_plugin_compat_shim(deployment) is False


def test_plugin_compat_shim_requires_doctor_step() -> None:
    with pytest.raises(RuntimeError, match="no doctor step"):
        install_plugin_compat_shim(_deployment(init_args="echo hello\n"))


def test_swe_preflight_is_disabled_without_command_map() -> None:
    assert install_swe_preflight_allowlist(_deployment(), None) is False


def test_swe_preflight_rejects_invalid_hashes() -> None:
    with pytest.raises(ValueError, match="invalid SWE command hash allowlist"):
        install_swe_preflight_allowlist(_deployment(), {"not-a-hash": ["bash"]})


def test_swe_preflight_patches_once() -> None:
    digest = hashlib.sha256(b"command").hexdigest()
    deployment = _deployment()
    assert (
        install_swe_preflight_allowlist(deployment, {digest: ["bash", "-lc", "true"]})
        is True
    )
    spec = deployment["spec"]["template"]["spec"]
    annotation = deployment["spec"]["template"]["metadata"]["annotations"][
        "trace-replay.openai.com/swe-preflight-hashes"
    ]
    assert annotation == hashlib.sha256(digest.encode()).hexdigest()
    gateway = spec["containers"][0]
    env = {item["name"]: item["value"] for item in gateway["env"]}
    assert env["TRACE_REPLAY_SWE_ALLOWED_COMMAND_HASHES"] == digest
    assert {mount["mountPath"] for mount in gateway["volumeMounts"]} == {
        "/app/dist/bash-tools-BoFtiF3w.js",
        "/app/dist/ssh-backend-Bu8TBAEJ.js",
    }
    assert install_swe_preflight_allowlist(deployment, {digest: ["bash"]}) is False


def test_swe_preflight_requires_pinned_image() -> None:
    digest = hashlib.sha256(b"command").hexdigest()
    with pytest.raises(RuntimeError, match="pinned OpenClaw image"):
        install_swe_preflight_allowlist(
            _deployment(gateway_image="example/openclaw:1"), {digest: ["bash"]}
        )


class _Cluster:
    namespace = "agents"

    def __init__(self, configmap_names: list[str]) -> None:
        self._names = configmap_names

    def json(self, args: list[str]) -> dict[str, Any]:
        return {"items": [{"metadata": {"name": name}} for name in self._names]}


def _sidecar_plan() -> MockPlan:
    return MockPlan("sidecar", "agents", "run-1")


def test_local_mock_sidecar_is_disabled_without_sidecar_plan() -> None:
    assert (
        install_local_mock_sidecar(
            _deployment(),
            cluster=_Cluster([]),
            mock=None,
            simulated_ttft_ms=None,
            simulated_itl_ms=None,
        )
        is False
    )


def test_local_mock_sidecar_adds_mock_container_once() -> None:
    deployment = _deployment()
    cluster = _Cluster(["run-1-corpus-000", "run-1-corpus-001"])
    assert (
        install_local_mock_sidecar(
            deployment,
            cluster=cluster,
            mock=_sidecar_plan(),
            simulated_ttft_ms=None,
            simulated_itl_ms=None,
        )
        is True
    )
    spec = deployment["spec"]["template"]["spec"]
    assert [container["name"] for container in spec["containers"]] == [
        "gateway",
        "mock-llm",
    ]
    assert {volume["name"] for volume in spec["volumes"]} == {
        "mock-src",
        "mock-corpus-000",
        "mock-corpus-001",
        "mock-edges",
    }
    assert (
        install_local_mock_sidecar(
            deployment,
            cluster=cluster,
            mock=_sidecar_plan(),
            simulated_ttft_ms=None,
            simulated_itl_ms=None,
        )
        is False
    )


def test_local_mock_sidecar_requires_corpus_assets() -> None:
    with pytest.raises(RuntimeError, match="local mock assets missing"):
        install_local_mock_sidecar(
            _deployment(),
            cluster=_Cluster([]),
            mock=_sidecar_plan(),
            simulated_ttft_ms=None,
            simulated_itl_ms=None,
        )
