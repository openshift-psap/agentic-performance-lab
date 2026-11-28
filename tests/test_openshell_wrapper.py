"""Characterization tests for the OpenShell sandbox wrapper installer."""

from __future__ import annotations

import json
from typing import Any

import pytest

from experiment.openshell_wrapper import install_pinned_openshell_wrapper


def _deployment() -> dict[str, Any]:
    return {
        "spec": {
            "template": {
                "spec": {
                    "containers": [{"name": "gateway", "env": [], "args": []}],
                    "initContainers": [{"name": "init-config", "args": [""]}],
                }
            }
        }
    }


def _gateway(deployment: dict[str, Any]) -> dict[str, Any]:
    return deployment["spec"]["template"]["spec"]["containers"][0]


def _wrapper_script(deployment: dict[str, Any]) -> str:
    return deployment["spec"]["template"]["spec"]["initContainers"][0]["args"][0]


def test_wrapper_is_deterministic_for_the_same_inputs() -> None:
    first, second = _deployment(), _deployment()
    for deployment in (first, second):
        assert (
            install_pinned_openshell_wrapper(
                deployment,
                "node-a",
                "workspace-a",
                "pvc-a",
                gateway_endpoint="https://gateway:8080",
                sandbox_image="sandbox:1",
                sandbox_cpu_limit="500m",
            )
            is True
        )
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_wrapper_wires_workspace_gateway_and_path() -> None:
    deployment = _deployment()
    install_pinned_openshell_wrapper(
        deployment,
        "node-a",
        "workspace-a",
        None,
        gateway_endpoint="https://gateway:8080",
    )
    env = {item["name"]: item["value"] for item in _gateway(deployment)["env"]}
    assert env["OPENSHELL_WORKSPACE"] == "workspace-a"
    assert env["OPENSHELL_GATEWAY_ENDPOINT"] == "https://gateway:8080"
    assert env["PATH"].startswith("/opt/openshell/bin")
    init_names = {
        container["name"]
        for container in deployment["spec"]["template"]["spec"]["initContainers"]
    }
    assert "aharush-install-openssh-client" in init_names


def test_wrapper_marker_changes_with_gateway_endpoint() -> None:
    def marker(endpoint: str) -> str:
        deployment = _deployment()
        install_pinned_openshell_wrapper(
            deployment, "node-a", "workspace-a", None, gateway_endpoint=endpoint
        )
        line = next(
            item
            for item in _wrapper_script(deployment).splitlines()
            if "trace-replay-openshell-node-selector" in item
        )
        return line.strip()

    assert marker("https://gateway-a:8080") != marker("https://gateway-b:8080")


def test_wrapper_rejects_deployment_without_init_container() -> None:
    deployment = {
        "spec": {"template": {"spec": {"containers": [], "initContainers": []}}}
    }
    with pytest.raises(RuntimeError, match="no init-config container"):
        install_pinned_openshell_wrapper(deployment, "node-a", "workspace-a", None)
