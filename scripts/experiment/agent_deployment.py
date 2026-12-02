"""Build one OpenClaw agent deployment for an experiment slot.

The per-agent builder lives outside :mod:`agent_manager` so the deployment
object can be shaped without running the full allocation and reconciliation
flow.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from typing import Callable

from trace_replay_sim.mock_plan import MockPlan

from .agent_patches import (
    install_local_mock_sidecar,
    install_plugin_compat_shim,
    install_swe_preflight_allowlist,
    pin_openshell_cli_version,
    pin_openshell_plugin_version,
)
from .config import (
    BASE_OPENCLAW,
    BASE_OPENCLAW_CONFIG,
    EXPERIMENT_OPENCLAW_IMAGE,
    OPENSHELL_GATEWAY_NAME,
    RESOURCE_PREFIX,
    safe_name,
    workspace_name,
)
from .kubernetes import Cluster
from .openshell_wrapper import install_pinned_openshell_wrapper
from .sandbox_manager import _ensure_openshell_workspace


def clone_agent_config(
    cluster: Cluster,
    source: str,
    target: str,
    workspace: str,
    *,
    pin_sandbox: bool = True,
    shared_workspace_pvc: str | None = None,
    mock: MockPlan | None = None,
    agent_index: int = 1,
    gateway_endpoint: str | None = None,
) -> str:
    config = cluster.json(["-n", cluster.namespace, "get", "configmap", source])
    for key in ("uid", "resourceVersion", "creationTimestamp", "managedFields"):
        config.get("metadata", {}).pop(key, None)
    config["metadata"]["name"] = target
    config["metadata"]["labels"] = {
        "app": target,
        "managed-by": "trace-replay-experiment",
    }
    raw = json.loads(config["data"]["openclaw.json"])
    entry = (
        raw.setdefault("plugins", {})
        .setdefault("entries", {})
        .setdefault("openshell", {})
    )
    # Use a per-agent wrapper that injects the Kubernetes driver configuration
    # at sandbox-create time. The OpenShell sandbox pod is created by the
    # gateway after the workspace exists, so setting a nodeSelector only on the
    # OpenClaw deployment does not constrain the sandbox pod itself.
    entry["config"]["command"] = (
        "/opt/openshell/bin/openshell-pinned"
        if pin_sandbox
        else "/opt/openshell/bin/openshell"
    )
    # The supported plugin version for the public OpenClaw image reads the
    # workspace from OPENSHELL_WORKSPACE.  Keeping it out of plugin config also
    # lets the init container validate the config before the plugin is installed.
    entry["config"].pop("workspace", None)
    # OpenClaw remote mode seeds and clears remoteWorkspaceDir on first use.
    # Keep its two remote roots below a dedicated PVC mount so seeding cannot
    # erase the staged SWE repository mounted at /sandbox/.openshell/workspace.
    # These paths also exist as writable mounts before the OpenClaw plugin
    # connects, avoiding mkdir attempts against the sandbox image filesystem.
    entry["config"]["remoteWorkspaceDir"] = "/sandbox/openclaw/workspace"
    entry["config"]["remoteAgentWorkspaceDir"] = "/sandbox/openclaw/agent"
    if gateway_endpoint:
        # Address the gateway by registered name (see OPENSHELL_GATEWAY_NAME).
        # The name is registered in the CLI config by the gateway container's
        # startup script, which is what lets SSH proxying (and therefore
        # workspace seeding) work; passing the bare endpoint URL is not
        # resolvable.  Drop any endpoint left over from the base config so the
        # two identities cannot disagree.
        entry["config"].pop("gatewayEndpoint", None)
        entry["config"]["gateway"] = OPENSHELL_GATEWAY_NAME
    # Long research traces can legitimately spend several minutes crossing
    # repeated model/tool boundaries.  The base deployment carries a 180s
    # sandbox timeout for ordinary interactive use; raise it only in this
    # experiment-owned config so a long recorded session is not truncated.
    entry["config"]["timeoutSeconds"] = int(
        os.environ.get("TRACE_REPLAY_OPEN_SHELL_TIMEOUT_SECONDS", "900")
    )
    if mock:
        for provider in raw.get("models", {}).get("providers", {}).values():
            if isinstance(provider, dict) and provider.get("baseUrl"):
                provider["baseUrl"] = mock.endpoint(agent_index)
                # OpenClaw requires a credential for endpoint providers even
                # when the in-cluster mock does not authenticate requests.
                # Without this field it fails before contacting the simulator.
                provider["apiKey"] = "change-me-gateway-token"
    # The replay corpus contains deliberately long research/tool-output
    # histories.  The experiment uses a deterministic simulator, so there is
    # no inference-memory trade-off here; the harness must still accept the
    # recorded context in order to measure its assembly and OpenShell path.
    # Keep this override scoped to experiment-owned OpenClaw configs.
    context_limit = int(os.environ.get("TRACE_REPLAY_REPLAY_CONTEXT_LENGTH", "262144"))
    model_sets = [raw.get("agents", {}).get("defaults", {}).get("models", {})]
    model_sets.extend(
        agent.get("models", {})
        for agent in raw.get("agents", {}).get("list", [])
        if isinstance(agent, dict)
    )
    for models in model_sets:
        if not isinstance(models, dict):
            continue
        for model_config in models.values():
            if not isinstance(model_config, dict):
                continue
            params = model_config.setdefault("params", {})
            if isinstance(params, dict):
                params["contextLength"] = context_limit
    rendered_config = json.dumps(raw, sort_keys=True, separators=(",", ":"))
    config["data"]["openclaw.json"] = rendered_config
    cluster.apply_json(config)
    return hashlib.sha256(rendered_config.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AgentDeploymentContext:
    """Everything one agent build needs besides its slot index."""

    cluster: Cluster
    reuse: bool
    workspace_prefix: str
    deployment_prefix: str | None
    appworld_endpoint: str | None
    internal_api_endpoints: list[str] | None
    mock: MockPlan | None
    gateway_endpoint: str | None
    openshell_client_secret: str | None
    allow_cross_node: bool
    reuse_existing_workspaces: bool
    sandbox_cpu_limit: str | None
    openshell_cli_version: str
    simulated_ttft_ms: float | None
    simulated_itl_ms: float | None
    planned_nodes: tuple[str, ...]
    shared_workspace_pvc: str | None
    shared_workspace_pvcs: dict[str, str] | None
    sandbox_images: list[str | None] | None
    swe_command_maps: list[dict[str, list[str]] | None] | None
    global_indices: tuple[int, ...]

    def node_for(self, index: int) -> str:
        return self.planned_nodes[index - 1]

    def global_index_for(self, index: int) -> int:
        return self.global_indices[index - 1]

    def sandbox_image_for(self, index: int) -> str | None:
        return (
            self.sandbox_images[index - 1] if self.sandbox_images is not None else None
        )

    def swe_command_map_for(self, index: int) -> dict[str, list[str]] | None:
        return (
            self.swe_command_maps[index - 1]
            if self.swe_command_maps is not None
            else None
        )

    def workspace_pvc_for(self, node: str) -> str | None:
        if self.shared_workspace_pvcs:
            try:
                return self.shared_workspace_pvcs[node]
            except KeyError as exc:
                raise ValueError(
                    f"no workspace PVC configured for target node {node}"
                ) from exc
        return self.shared_workspace_pvc


def create_agent(
    ctx: AgentDeploymentContext,
    index: int,
    *,
    pin_existing: Callable[..., bool],
) -> tuple[str, str, str]:
    """Create or refresh one OpenClaw agent deployment for a slot.

    ``pin_existing`` is the resume-only reconciler supplied by the caller,
    so a reused deployment keeps the same pinning as a new one.
    """
    cluster = ctx.cluster
    reuse = ctx.reuse
    workspace_prefix = ctx.workspace_prefix
    deployment_prefix = ctx.deployment_prefix
    allow_cross_node = ctx.allow_cross_node
    mock = ctx.mock
    gateway_endpoint = ctx.gateway_endpoint
    reuse_existing_workspaces = ctx.reuse_existing_workspaces
    openshell_client_secret = ctx.openshell_client_secret
    simulated_ttft_ms = ctx.simulated_ttft_ms
    simulated_itl_ms = ctx.simulated_itl_ms
    openshell_cli_version = ctx.openshell_cli_version
    appworld_endpoint = ctx.appworld_endpoint
    internal_api_endpoints = ctx.internal_api_endpoints
    sandbox_cpu_limit = ctx.sandbox_cpu_limit
    node_for = ctx.node_for
    global_index_for = ctx.global_index_for
    sandbox_image_for = ctx.sandbox_image_for
    swe_command_map_for = ctx.swe_command_map_for
    workspace_pvc_for = ctx.workspace_pvc_for
    pin_existing_deployment = pin_existing

    target_node = node_for(index)
    target_workspace_pvc = workspace_pvc_for(target_node)
    global_index = global_index_for(index)
    if reuse:
        if deployment_prefix:
            stem = safe_name(deployment_prefix)
            name = f"{stem}-{global_index:02d}"
            config = f"{stem}-config-{global_index:02d}"
        else:
            name = f"{RESOURCE_PREFIX}-openclaw-agent-{global_index}"
            config = f"{RESOURCE_PREFIX}-openclaw-config-{global_index}"
    else:
        stem = safe_name(deployment_prefix or f"{RESOURCE_PREFIX}-openclaw-agent")
        name = f"{stem}-{global_index:02d}"
        config = f"{stem}-config-{global_index:02d}"
    service = name
    workspace = workspace_name(workspace_prefix, global_index)
    existing = cluster.run(
        ["-n", cluster.namespace, "get", "deployment", name], check=False
    ).strip()
    if reuse and existing:
        deployment_obj = cluster.json(
            ["-n", cluster.namespace, "get", "deployment", name]
        )
        labels = deployment_obj.get("metadata", {}).get("labels") or {}
        if labels.get("managed-by") != "trace-replay-experiment":
            raise RuntimeError(
                f"refusing to reuse unowned deployment {cluster.namespace}/{name}"
            )
        config_obj = cluster.json(["-n", cluster.namespace, "get", "configmap", config])
        config_labels = config_obj.get("metadata", {}).get("labels") or {}
        if config_labels.get("managed-by") != "trace-replay-experiment":
            raise RuntimeError(
                f"refusing to reuse unowned ConfigMap {cluster.namespace}/{config}"
            )
        config_sha256 = clone_agent_config(
            cluster,
            BASE_OPENCLAW_CONFIG,
            config,
            workspace,
            pin_sandbox=not allow_cross_node,
            shared_workspace_pvc=target_workspace_pvc,
            mock=mock,
            agent_index=index,
            gateway_endpoint=gateway_endpoint,
        )
        pin_existing_deployment(
            name,
            workspace,
            target_node,
            target_workspace_pvc,
            index,
            config_sha256=config_sha256,
        )
        cluster.run(
            ["-n", cluster.namespace, "rollout", "restart", f"deployment/{name}"]
        )
        cluster.wait_rollout(name)
        service_obj = {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {
                "name": service,
                "labels": {"app": name, "managed-by": "trace-replay-experiment"},
            },
            "spec": {
                "clusterIP": "None",
                "selector": {"app": name},
                "ports": [{"name": "gateway", "port": 18790, "targetPort": 18790}],
            },
        }
        cluster.apply_json(service_obj)
        deployed = cluster.json(["-n", cluster.namespace, "get", "deployment", name])
        gateway = next(
            (
                container
                for container in deployed["spec"]["template"]["spec"].get(
                    "containers", []
                )
                if container.get("name") == "gateway"
            ),
            {},
        )
        configured_workspace = next(
            (
                item.get("value")
                for item in gateway.get("env", [])
                if item.get("name") == "OPENSHELL_FLEET_WORKSPACE"
            ),
            None,
        )
        if configured_workspace:
            workspace = str(configured_workspace)
        if not reuse_existing_workspaces or workspace.startswith(f"{RESOURCE_PREFIX}-"):
            _ensure_openshell_workspace(
                cluster,
                name,
                workspace,
                gateway_endpoint
                or "http://openshell.openshell-tracesim.svc.cluster.local:8080",
            )
        return service, workspace, target_node
    if existing:
        raise RuntimeError(
            f"refusing to modify existing fresh-run deployment {cluster.namespace}/{name}; "
            "use a new output directory/run identity"
        )
    if cluster.run(
        ["-n", cluster.namespace, "get", "configmap", config], check=False
    ).strip():
        raise RuntimeError(
            f"refusing to modify existing fresh-run ConfigMap {cluster.namespace}/{config}; "
            "use a new output directory/run identity"
        )
    if cluster.run(
        ["-n", cluster.namespace, "get", "service", service], check=False
    ).strip():
        raise RuntimeError(
            f"refusing to modify existing fresh-run Service {cluster.namespace}/{service}; "
            "use a new output directory/run identity"
        )
    clone_agent_config(
        cluster,
        BASE_OPENCLAW_CONFIG,
        config,
        workspace,
        pin_sandbox=not allow_cross_node,
        shared_workspace_pvc=target_workspace_pvc,
        mock=mock,
        agent_index=index,
        gateway_endpoint=gateway_endpoint,
    )
    deployment = cluster.json(
        [
            "-n",
            cluster.namespace,
            "get",
            "deployment",
            name if existing else BASE_OPENCLAW,
        ]
    )
    for key in (
        "uid",
        "resourceVersion",
        "generation",
        "creationTimestamp",
        "managedFields",
        "status",
    ):
        deployment.get("metadata", {}).pop(key, None)
    deployment["metadata"]["name"] = name
    deployment["metadata"]["labels"] = {
        "app": name,
        "managed-by": "trace-replay-experiment",
    }
    spec = deployment["spec"]
    spec["replicas"] = 1
    spec["selector"]["matchLabels"] = {"app": name}
    template = spec["template"]
    template["metadata"]["labels"] = {
        "app": name,
        "managed-by": "trace-replay-experiment",
    }
    template["metadata"].setdefault("annotations", {})[
        "trace-replay.experiment/reconciled-at"
    ] = str(time.time())
    if allow_cross_node:
        template["spec"].pop("nodeSelector", None)
    else:
        template["spec"]["nodeSelector"] = {"kubernetes.io/hostname": target_node}
    for volume in template["spec"].get("volumes", []):
        if volume.get("name") == "openclaw-shell-home":
            volume.clear()
            volume.update({"name": "openclaw-shell-home", "emptyDir": {}})
        if volume.get("name") == "config-template":
            volume["configMap"] = {"name": config}
        if volume.get("name") == "openshell-mtls" and openshell_client_secret:
            volume.setdefault("secret", {})["secretName"] = openshell_client_secret
    for container in template["spec"].get("containers", []):
        if container.get("name") == "gateway":
            container["image"] = EXPERIMENT_OPENCLAW_IMAGE
            env = [
                item
                for item in container.setdefault("env", [])
                if item.get("name") != "OPENSHELL_FLEET_WORKSPACE"
            ]
            env.append({"name": "OPENSHELL_FLEET_WORKSPACE", "value": workspace})
            container["env"] = env
    for container in template["spec"].get("initContainers", []):
        if container.get("name") == "init-config":
            container["image"] = EXPERIMENT_OPENCLAW_IMAGE
    install_local_mock_sidecar(
        deployment,
        cluster=cluster,
        mock=mock,
        simulated_ttft_ms=simulated_ttft_ms,
        simulated_itl_ms=simulated_itl_ms,
    )
    install_plugin_compat_shim(deployment)
    pin_openshell_cli_version(deployment, openshell_cli_version)
    pin_openshell_plugin_version(deployment)
    install_swe_preflight_allowlist(deployment, swe_command_map_for(index))
    if not allow_cross_node:
        install_pinned_openshell_wrapper(
            deployment,
            target_node,
            workspace,
            target_workspace_pvc,
            appworld_endpoint,
            internal_api_endpoints=internal_api_endpoints,
            gateway_endpoint=gateway_endpoint,
            sandbox_image=sandbox_image_for(index),
            swe_command_map=swe_command_map_for(index),
            sandbox_cpu_limit=sandbox_cpu_limit,
        )
    cluster.apply_json(deployment)
    service_obj = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {
            "name": service,
            "labels": {"app": name, "managed-by": "trace-replay-experiment"},
        },
        "spec": {
            "clusterIP": "None",
            "selector": {"app": name},
            "ports": [{"name": "gateway", "port": 18790, "targetPort": 18790}],
        },
    }
    cluster.apply_json(service_obj)
    cluster.wait_rollout(name)
    _ensure_openshell_workspace(
        cluster,
        name,
        workspace,
        gateway_endpoint
        or "http://openshell.openshell-tracesim.svc.cluster.local:8080",
    )
    return service, workspace, target_node
