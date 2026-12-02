"""Characterization tests for the OpenShell sandbox wrapper installer."""

from __future__ import annotations

import hashlib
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


def test_wrapper_embeds_the_swe_ssh_adapter() -> None:
    """A recorded SWE command map must resolve the adapter file and inline it."""
    deployment = _deployment()
    install_pinned_openshell_wrapper(
        deployment,
        "node-a",
        "workspace-a",
        None,
        gateway_endpoint="https://gateway:8080",
        swe_command_map={"abc123": ["python3", "run.py"]},
    )
    install = next(
        container
        for container in deployment["spec"]["template"]["spec"]["initContainers"]
        if container["name"] == "aharush-install-openssh-client"
    )
    script = install["args"][0]
    assert "TRACE_REPLAY_SWE_SSH_ADAPTER" in script
    assert "__SWE_MAP_BASE64__" not in script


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


def _rich_deployment() -> dict[str, Any]:
    """Deployment whose gateway command exercises the endpoint rewrite path."""
    return {
        "spec": {
            "template": {
                "spec": {
                    "containers": [
                        {
                            "name": "gateway",
                            "env": [],
                            "args": [
                                'set -e\nEP="https://old:8080"\nexec openclaw gateway\n'
                            ],
                        }
                    ],
                    "initContainers": [{"name": "init-config", "args": [""]}],
                }
            }
        }
    }


def test_wrapper_output_is_byte_identical_to_recorded_rendering() -> None:
    """Golden hash of every string this function writes into the deployment.

    The value was recorded before the embedded scripts moved into template
    files, so a mismatch means the rendered deployment changed.
    """
    deployment = _rich_deployment()
    changed = install_pinned_openshell_wrapper(
        deployment,
        "node-a",
        "workspace-a",
        "pvc-a",
        appworld_endpoint="http://appworld:9000",
        internal_api_endpoints=["http://internal:8080"],
        gateway_endpoint="https://gateway:8080",
        sandbox_image="sandbox:1",
        sandbox_cpu_limit="500m",
    )
    spec = deployment["spec"]["template"]["spec"]
    payload = {
        "changed": changed,
        "init_scripts": {
            container["name"]: container.get("args")
            for container in sorted(
                spec["initContainers"], key=lambda item: item["name"]
            )
        },
        "gateway_env": spec["containers"][0].get("env"),
        "gateway_args": spec["containers"][0].get("args"),
        "volumes": spec.get("volumes"),
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
    assert digest == "32724ad46002355c8a19e1b0bebd1a04b4339009d56cfd747f92c585d2e367cd"


def test_wrapper_rejects_deployment_without_init_container() -> None:
    deployment = {
        "spec": {"template": {"spec": {"containers": [], "initContainers": []}}}
    }
    with pytest.raises(RuntimeError, match="no init-config container"):
        install_pinned_openshell_wrapper(deployment, "node-a", "workspace-a", None)
