"""Agent deployments, mock LLM wiring, and OpenClaw plugin setup."""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import os
import re
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from trace_replay_sim.cluster_planning import (
    is_allowed_node,
)
from trace_replay_sim.mock_plan import MockPlan, mock_plan

from .agent_deployment import (
    AgentDeploymentContext,
    clone_agent_config,
    create_agent,
)
from .agent_patches import (
    install_local_mock_sidecar,
    install_plugin_compat_shim,
    install_swe_preflight_allowlist,
    pin_openshell_cli_version,
    pin_openshell_plugin_version,
    simulated_timing_env,
)
from .config import (
    BASE_JAEGER,
    BASE_MOCK_LLM,
    BASE_OPENCLAW,
    BASE_OPENCLAW_CONFIG,
    MOCK_CORPUS_CHUNK_BYTES,
    RESOURCE_PREFIX,
    ROOT,
    log_phase,
    pack_mock_corpus_sessions,
    safe_name,
    workspace_name,
)
from .kubernetes import Cluster
from .openshell_wrapper import install_pinned_openshell_wrapper
from .sandbox_manager import _ensure_openshell_workspace


def _ensure_openshell_client_secret(
    cluster: Cluster,
    source_namespace: str,
    source_name: str,
    target_name: str,
    *,
    oidc_secret: str | None = None,
    oidc_namespace: str | None = None,
) -> str:
    """Copy the gateway client bundle into the agent namespace under an owned name.

    OpenShell's Kubernetes TLS Secret is namespaced. The gateway and OpenClaw
    agent usually live in separate namespaces, so a fresh run publishes a
    run-scoped copy for the agent pod. Secret data is never logged.
    """
    source = cluster.json(["-n", source_namespace, "get", "secret", source_name])
    data = dict(source.get("data") or {})
    if oidc_secret:
        namespace = oidc_namespace or cluster.namespace
        oidc_source = cluster.json(["-n", namespace, "get", "secret", oidc_secret])
        oidc_value = (oidc_source.get("data") or {}).get("oidc_token.json")
        if not oidc_value:
            raise RuntimeError(f"OIDC Secret {namespace}/{oidc_secret} has no oidc_token.json key")
        data["oidc_token.json"] = oidc_value

    # The agent is cloned from this Deployment, which can require additional
    # authentication files beyond the TLS Secret used by other environments.
    template = cluster.json(["-n", cluster.namespace, "get", "deployment", BASE_OPENCLAW])
    pod_spec = template.get("spec", {}).get("template", {}).get("spec", {})
    needs_oidc = any(
        "oidc_token.json" in str(part)
        for container in pod_spec.get("containers", [])
        if container.get("name") == "gateway"
        for part in (container.get("command") or []) + (container.get("args") or [])
    )
    encoded_oidc = data.get("oidc_token.json")
    if needs_oidc and not encoded_oidc:
        raise RuntimeError(
            "OpenClaw gateway template references oidc_token.json but the client Secret "
            "does not contain it; set openshell.oidc_secret to a Secret containing that key"
        )
    if encoded_oidc:
        _validate_oidc_token(encoded_oidc)
    existing = cluster.run(
        ["-n", cluster.namespace, "get", "secret", target_name], check=False
    ).strip()
    if existing:
        current = cluster.json(["-n", cluster.namespace, "get", "secret", target_name])
        labels = current.get("metadata", {}).get("labels", {})
        if labels.get("managed-by") != "trace-replay-experiment":
            raise RuntimeError(
                f"refusing to modify unowned client Secret {cluster.namespace}/{target_name}"
            )
    target = {
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": {
            "name": target_name,
            "namespace": cluster.namespace,
            "labels": {"managed-by": "trace-replay-experiment"},
        },
        "type": source.get("type", "Opaque"),
        "data": data,
    }
    cluster.upsert_owned_secret(cluster.namespace, target)
    return target_name


def _validate_oidc_token(encoded: str) -> None:
    """Reject missing or expired token material without logging its contents."""
    try:
        value = json.loads(base64.b64decode(encoded, validate=True))
    except (ValueError, TypeError, binascii.Error, UnicodeDecodeError):
        raise RuntimeError("oidc_token.json is not valid base64-encoded JSON") from None
    if not isinstance(value, dict) or not isinstance(value.get("access_token"), str) or not value["access_token"].strip():
        raise RuntimeError("oidc_token.json has no access_token")

    def check_expiry(expiry: Any, label: str) -> None:
        if expiry is None:
            return
        try:
            timestamp = float(expiry)
        except (TypeError, ValueError):
            raise RuntimeError(f"{label} is not a valid expiration timestamp") from None
        if not timestamp > time.time():
            raise RuntimeError(f"{label} has expired; refresh the OIDC Secret")

    check_expiry(value.get("expires_at"), "OIDC token metadata")
    parts = value["access_token"].split(".")
    if len(parts) == 3:
        try:
            claims = json.loads(base64.urlsafe_b64decode(parts[1] + "=" * (-len(parts[1]) % 4)))
        except (ValueError, TypeError, binascii.Error, UnicodeDecodeError):
            claims = None
        if isinstance(claims, dict):
            check_expiry(claims.get("exp"), "OIDC access token")


def deploy_agents(
    cluster: Cluster,
    agents: int,
    *,
    reuse: bool,
    workspace_prefix: str,
    deployment_prefix: str | None = None,
    shared_workspace_pvc: str | None = None,
    appworld_endpoint: str | None = None,
    internal_api_endpoints: list[str] | None = None,
    mock: MockPlan | None = None,
    gateway_endpoint: str | None = None,
    openshell_client_secret: str | None = None,
    allow_cross_node: bool = False,
    agent_nodes: list[str] | tuple[str, ...] | None = None,
    shared_workspace_pvcs: dict[str, str] | None = None,
    sandbox_images: list[str | None] | None = None,
    swe_command_maps: list[dict[str, list[str]] | None] | None = None,
    agent_indices: list[int] | tuple[int, ...] | None = None,
    reconcile_indices: list[int] | tuple[int, ...] | None = None,
    reuse_existing_workspaces: bool = False,
    simulated_ttft_ms: float | None = None,
    simulated_itl_ms: float | None = None,
    sandbox_cpu_limit: str | None = None,
) -> list[tuple[str, str, str]]:
    log_phase(
        f"deployment: preparing {agents} OpenClaw agents with isolated OpenShell workspaces"
    )
    planned_nodes = tuple(agent_nodes or (cluster.node,))
    if len(planned_nodes) != agents:
        raise ValueError(
            "agent_nodes must contain exactly one node assignment per agent"
        )
    if sandbox_images is not None and len(sandbox_images) != agents:
        raise ValueError(
            "sandbox_images must contain exactly one image assignment per agent"
        )
    if swe_command_maps is not None and len(swe_command_maps) != agents:
        raise ValueError("swe_command_maps must contain exactly one mapping per agent")
    global_indices = tuple(agent_indices or range(1, agents + 1))
    if (
        len(global_indices) != agents
        or len(set(global_indices)) != agents
        or any(index < 1 for index in global_indices)
    ):
        raise ValueError(
            "agent_indices must contain unique positive global agent indices"
        )
    reconcile_set = set(reconcile_indices or global_indices)
    if not reconcile_set.issubset(global_indices):
        raise ValueError(
            "reconcile_indices must refer to deployed global agent indices"
        )
    log_phase(
        f"deployment: workspace storage map={shared_workspace_pvcs or shared_workspace_pvc or 'per-sandbox-default'}"
    )

    openshell_cli_version = os.environ.get(
        "TRACE_REPLAY_OPENSHELL_CLI_VERSION", "0.1.8"
    ).strip()
    if not re.fullmatch(r"\d+\.\d+\.\d+", openshell_cli_version):
        raise ValueError(f"invalid OpenShell CLI version: {openshell_cli_version!r}")

    ctx = AgentDeploymentContext(
        cluster=cluster,
        reuse=reuse,
        workspace_prefix=workspace_prefix,
        deployment_prefix=deployment_prefix,
        appworld_endpoint=appworld_endpoint,
        internal_api_endpoints=internal_api_endpoints,
        mock=mock,
        gateway_endpoint=gateway_endpoint,
        openshell_client_secret=openshell_client_secret,
        allow_cross_node=allow_cross_node,
        reuse_existing_workspaces=reuse_existing_workspaces,
        sandbox_cpu_limit=sandbox_cpu_limit,
        openshell_cli_version=openshell_cli_version,
        simulated_ttft_ms=simulated_ttft_ms,
        simulated_itl_ms=simulated_itl_ms,
        planned_nodes=planned_nodes,
        shared_workspace_pvc=shared_workspace_pvc,
        shared_workspace_pvcs=shared_workspace_pvcs,
        sandbox_images=sandbox_images,
        swe_command_maps=swe_command_maps,
        global_indices=global_indices,
    )
    node_for = ctx.node_for
    global_index_for = ctx.global_index_for
    sandbox_image_for = ctx.sandbox_image_for
    swe_command_map_for = ctx.swe_command_map_for
    workspace_pvc_for = ctx.workspace_pvc_for

    def pin_existing_deployment(
        name: str,
        workspace: str,
        node: str,
        workspace_pvc: str | None,
        index: int,
        config_sha256: str | None = None,
    ) -> bool:
        """Refresh node and sandbox pinning on an explicitly owned deployment."""
        deployment_obj = cluster.json(
            ["-n", cluster.namespace, "get", "deployment", name]
        )
        shim_changed = install_plugin_compat_shim(deployment_obj)
        cli_changed = pin_openshell_cli_version(deployment_obj, openshell_cli_version)
        plugin_changed = pin_openshell_plugin_version(deployment_obj)
        sidecar_changed = install_local_mock_sidecar(
            deployment_obj,
            cluster=cluster,
            mock=mock,
            simulated_ttft_ms=simulated_ttft_ms,
            simulated_itl_ms=simulated_itl_ms,
        )
        preflight_changed = install_swe_preflight_allowlist(
            deployment_obj, swe_command_map_for(index)
        )
        template = deployment_obj.setdefault("spec", {}).setdefault("template", {})
        template_metadata = template.setdefault("metadata", {})
        template_annotations = template_metadata.setdefault("annotations", {})
        config_hash_changed = False
        if config_sha256:
            annotation = "trace-replay.openai.com/openclaw-config-sha256"
            config_hash_changed = template_annotations.get(annotation) != config_sha256
            template_annotations[annotation] = config_sha256
        template_spec = template.setdefault("spec", {})
        startup_changed = False
        if allow_cross_node:
            template_spec.pop("nodeSelector", None)
        else:
            template_spec["nodeSelector"] = {"kubernetes.io/hostname": node}
            startup_changed = install_pinned_openshell_wrapper(
                deployment_obj,
                node,
                workspace,
                workspace_pvc,
                appworld_endpoint,
                internal_api_endpoints=internal_api_endpoints,
                gateway_endpoint=gateway_endpoint,
                sandbox_image=sandbox_image_for(index),
                swe_command_map=swe_command_map_for(index),
                sandbox_cpu_limit=sandbox_cpu_limit,
            )
        for container in template_spec.get("containers", []):
            if container.get("name") != "gateway":
                continue
            # Explicitly reused fleets may be pinned to a compatible OpenClaw
            # build.  Do not replace that image with the mutable experiment
            # `latest` tag: a restart can then reject the fleet's state DB
            # schema.  Fresh deployments set EXPERIMENT_OPENCLAW_IMAGE in
            # create_agent() below.
            env = container.setdefault("env", [])
            workspace_entry = next(
                (
                    item
                    for item in env
                    if item.get("name") == "OPENSHELL_FLEET_WORKSPACE"
                ),
                None,
            )
            if workspace_entry is None:
                env.append({"name": "OPENSHELL_FLEET_WORKSPACE", "value": workspace})
            else:
                workspace_entry["value"] = workspace
        cluster.apply_json(deployment_obj)
        return (
            shim_changed
            or config_hash_changed
            or sidecar_changed
            or cli_changed
            or plugin_changed
            or startup_changed
            or preflight_changed
        )

    if reuse and deployment_prefix:
        # A recovery run may reuse one explicitly named, experiment-owned
        # fleet. Refresh those deployments concurrently so a validation fix
        # does not require another long serial rollout. Every object is
        # ownership-checked before it is changed.
        def refresh_existing(index: int) -> tuple[str, str, str]:
            # ``index`` is the local position in this reconciliation batch;
            # ``global_index`` is the original fleet slot.  Resume calls can
            # pass a sparse ``agent_indices`` list (for example, [74]) while
            # providing a one-element ``agent_nodes`` list.  Using the global
            # slot to index the local node list misroutes that case and can
            # raise IndexError before any trace Jobs are created.
            global_index = global_index_for(index)
            stem = safe_name(deployment_prefix)
            name = f"{stem}-{global_index:02d}"
            config = f"{stem}-config-{global_index:02d}"
            workspace = workspace_name(workspace_prefix, global_index)
            target_node = node_for(index)
            target_workspace_pvc = workspace_pvc_for(target_node)
            log_phase(
                f"deployment slot {global_index:02d}: node={target_node} "
                f"workspace={workspace} pvc={target_workspace_pvc or 'per-sandbox-default'}"
            )
            if not cluster.run(
                ["-n", cluster.namespace, "get", "deployment", name], check=False
            ).strip():
                raise RuntimeError(
                    f"expected owned deployment is missing: {cluster.namespace}/{name}"
                )
            deployment_obj = cluster.json(
                ["-n", cluster.namespace, "get", "deployment", name]
            )
            if (deployment_obj.get("metadata", {}).get("labels") or {}).get(
                "managed-by"
            ) != "trace-replay-experiment":
                raise RuntimeError(
                    f"refusing to reuse unowned deployment {cluster.namespace}/{name}"
                )
            if global_index not in reconcile_set:
                gateway = next(
                    (
                        container
                        for container in deployment_obj.get("spec", {})
                        .get("template", {})
                        .get("spec", {})
                        .get("containers", [])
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
                return name, str(configured_workspace or workspace), target_node
            # The wrapper and its driver configuration are rendered into the
            # gateway container filesystem by the deployment template.  Only
            # restart when reconciliation actually changes the init script;
            # this keeps resume idempotent and avoids needlessly rolling an
            # already-fixed fleet on every retry.
            needs_restart = True
            init_config_text = "\n".join(
                str(item)
                for container in deployment_obj.get("spec", {})
                .get("template", {})
                .get("spec", {})
                .get("initContainers", [])
                if container.get("name") == "init-config"
                for item in (container.get("args") or [])
            )
            # Applying a changed Deployment template starts a new ReplicaSet
            # asynchronously.  The trace watcher must not race that rollout;
            # otherwise it can try to exec into a gateway container that is
            # still in init (or no longer exists).
            wrapper_needs_rollout = (
                "trace-replay-openshell-node-selector-v31-" not in init_config_text
                or "sleep 2147483647" not in init_config_text
                or "openshell-pinned"
                not in "\n".join(
                    str(container)
                    for container in deployment_obj.get("spec", {})
                    .get("template", {})
                    .get("initContainers", [])
                )
            )
            config_obj = cluster.json(
                ["-n", cluster.namespace, "get", "configmap", config]
            )
            config_name_is_expected = config == f"{stem}-config-{global_index:02d}"
            if (config_obj.get("metadata", {}).get("labels") or {}).get(
                "managed-by"
            ) != "trace-replay-experiment" and not config_name_is_expected:
                raise RuntimeError(
                    f"refusing to reuse unowned ConfigMap {cluster.namespace}/{config}"
                )
            # The init container materializes the plugin and config into the
            # pod's emptyDir home. Reconcile the template first and restart
            # only when the rendered gateway actually changed. Rebooting an
            # already-correct reused fleet adds avoidable rollout/API load and
            # can spend most of the experiment window waiting for readiness.
            # (The ConfigMap is mounted only by init-config; updating it does
            # not restart an existing pod.)
            needs_restart = False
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
            deployment_changed = pin_existing_deployment(
                name,
                workspace,
                target_node,
                target_workspace_pvc,
                index,
                config_sha256=config_sha256,
            )
            if deployment_changed or wrapper_needs_rollout:
                needs_restart = True
            if needs_restart:
                cluster.run(
                    [
                        "-n",
                        cluster.namespace,
                        "rollout",
                        "restart",
                        f"deployment/{name}",
                    ]
                )
                cluster.wait_rollout(name)
            cluster.apply_json(
                {
                    "apiVersion": "v1",
                    "kind": "Service",
                    "metadata": {
                        "name": name,
                        "labels": {
                            "app": name,
                            "managed-by": "trace-replay-experiment",
                        },
                    },
                    "spec": {
                        "clusterIP": "None",
                        "selector": {"app": name},
                        "ports": [
                            {"name": "gateway", "port": 18790, "targetPort": 18790}
                        ],
                    },
                }
            )
            deployed = cluster.json(
                ["-n", cluster.namespace, "get", "deployment", name]
            )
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
            if not reuse_existing_workspaces or workspace.startswith(
                f"{RESOURCE_PREFIX}-"
            ):
                _ensure_openshell_workspace(
                    cluster,
                    name,
                    workspace,
                    gateway_endpoint
                    or "http://openshell.openshell-tracesim.svc.cluster.local:8080",
                )
            return name, workspace, target_node

        with ThreadPoolExecutor(max_workers=min(8, agents)) as pool:
            bindings = list(pool.map(refresh_existing, range(1, agents + 1)))
        return bindings

    def build(index: int) -> tuple[str, str, str]:
        return create_agent(ctx, index, pin_existing=pin_existing_deployment)

    with ThreadPoolExecutor(max_workers=min(8, agents)) as pool:
        return list(pool.map(build, range(1, agents + 1)))


def verify_agent_mock_endpoints(
    cluster: Cluster,
    agent_bindings: list[tuple[str, str, str]],
    mock: MockPlan,
    agent_indices: list[int] | tuple[int, ...] | None = None,
) -> None:
    """Prove that each selected running gateway loaded this run's mock URL.

    Updating the per-agent ConfigMap is not sufficient: the ConfigMap is read
    by an init container and an already-running gateway keeps its old rendered
    config.  Read the live file from the gateway so trace dispatch cannot begin
    with a stale data-plane endpoint.
    """
    indices = list(agent_indices or range(1, len(agent_bindings) + 1))

    def verify(index: int) -> None:
        expected = mock.endpoint(index)
        try:
            agent = agent_bindings[index - 1][0]
        except IndexError as exc:
            raise RuntimeError(
                f"agent endpoint verification references missing slot {index}"
            ) from exc
        rendered = cluster.run(
            [
                "-n",
                cluster.namespace,
                "exec",
                f"deployment/{agent}",
                "-c",
                "gateway",
                "--",
                "cat",
                "/home/node/.openclaw/openclaw.json",
            ]
        )
        try:
            payload = json.loads(rendered)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"agent {agent} has an unreadable live OpenClaw config"
            ) from exc
        urls = {
            str(provider.get("baseUrl") or "")
            for provider in (
                payload.get("models", {}).get("providers", {}) or {}
            ).values()
            if isinstance(provider, dict) and provider.get("baseUrl")
        }
        if urls != {expected}:
            raise RuntimeError(
                f"agent {agent} live mock endpoint mismatch: expected {expected}, observed {sorted(urls)}"
            )

    with ThreadPoolExecutor(max_workers=min(8, len(indices))) as pool:
        list(pool.map(verify, indices))
    log_phase(
        f"deployment: verified live mock endpoint on {len(indices)} selected agents"
    )


def _resume_agent_layout(
    cluster: Cluster,
    deployment_prefix: str,
    agents: int,
    preferred_node: str,
    planned_nodes: list[str] | tuple[str, ...] | None = None,
) -> tuple[list[str], list[int], list[int]]:
    """Inspect an owned partial fleet without changing cluster state.

    Running agents retain their observed node. Existing non-running agents
    retain the node selector already recorded on their Deployment; only
    absent slots are returned for controlled placement on ``preferred_node``.
    The caller performs the only mutations after capacity and ownership checks.
    """
    stem = safe_name(deployment_prefix)
    deployment_items = (
        cluster.json(
            [
                "-n",
                cluster.namespace,
                "get",
                "deploy",
                "-l",
                "managed-by=trace-replay-experiment",
            ]
        ).get("items")
        or []
    )
    deployments = {
        str(item.get("metadata", {}).get("name") or ""): item
        for item in deployment_items
        if str(item.get("metadata", {}).get("name") or "").startswith(f"{stem}-")
    }
    pod_items = (
        cluster.json(
            [
                "-n",
                cluster.namespace,
                "get",
                "pods",
                "-l",
                "managed-by=trace-replay-experiment",
            ]
        ).get("items")
        or []
    )
    running_pods_by_app: dict[str, dict[str, Any]] = {}
    for pod in pod_items:
        labels = pod.get("metadata", {}).get("labels") or {}
        app = str(labels.get("app") or "")
        if (
            app.startswith(f"{stem}-")
            and pod.get("status", {}).get("phase") == "Running"
        ):
            running_pods_by_app[app] = pod
    assignments: list[str] = []
    pending: list[int] = []
    missing: list[int] = []
    for index in range(1, agents + 1):
        name = f"{stem}-{index:02d}"
        deployment = deployments.get(name)
        if deployment is None:
            assignments.append(
                planned_nodes[index - 1]
                if planned_nodes is not None
                else preferred_node
            )
            missing.append(index)
            continue
        labels = deployment.get("metadata", {}).get("labels") or {}
        if labels.get("managed-by") != "trace-replay-experiment":
            raise RuntimeError(
                f"refusing to resume unowned deployment {cluster.namespace}/{name}"
            )
        pod = running_pods_by_app.get(name)
        if pod is not None:
            node = str(pod.get("spec", {}).get("nodeName") or "")
            if not is_allowed_node(node):
                raise RuntimeError(
                    f"owned deployment {name} is running on an unapproved node: {node or '<none>'}"
                )
            assignments.append(node)
            continue
        node_selector = (
            ((deployment.get("spec") or {}).get("template") or {})
            .get("spec", {})
            .get("nodeSelector", {})
        )
        node = str(node_selector.get("kubernetes.io/hostname") or preferred_node)
        if not is_allowed_node(node):
            raise RuntimeError(
                f"owned deployment {name} has an unapproved node selector: {node}"
            )
        assignments.append(node)
        pending.append(index)
    return assignments, pending, missing


def _collect_owned_agent_bindings(
    cluster: Cluster,
    deployment_prefix: str,
    workspace_prefix: str,
    agents: int,
) -> list[tuple[str, str, str]]:
    """Return the post-resume fleet in stable global agent-index order."""
    stem = safe_name(deployment_prefix)
    deployment_items = (
        cluster.json(
            [
                "-n",
                cluster.namespace,
                "get",
                "deploy",
                "-l",
                "managed-by=trace-replay-experiment",
            ]
        ).get("items")
        or []
    )
    deployments = {
        str(item.get("metadata", {}).get("name") or ""): item
        for item in deployment_items
        if str(item.get("metadata", {}).get("name") or "").startswith(f"{stem}-")
    }
    pod_items = (
        cluster.json(
            [
                "-n",
                cluster.namespace,
                "get",
                "pods",
                "-l",
                "managed-by=trace-replay-experiment",
            ]
        ).get("items")
        or []
    )
    running_pods_by_app: dict[str, dict[str, Any]] = {}
    for pod in pod_items:
        labels = pod.get("metadata", {}).get("labels") or {}
        app = str(labels.get("app") or "")
        if (
            app.startswith(f"{stem}-")
            and pod.get("status", {}).get("phase") == "Running"
        ):
            running_pods_by_app[app] = pod
    bindings: list[tuple[str, str, str]] = []
    for index in range(1, agents + 1):
        name = f"{stem}-{index:02d}"
        deployment = deployments.get(name)
        if deployment is None:
            raise RuntimeError(
                f"resumed agent deployment is missing: {cluster.namespace}/{name}"
            )
        labels = deployment.get("metadata", {}).get("labels") or {}
        if labels.get("managed-by") != "trace-replay-experiment":
            raise RuntimeError(
                f"refusing to collect unowned deployment {cluster.namespace}/{name}"
            )
        pod = running_pods_by_app.get(name)
        if pod is None:
            raise RuntimeError(
                f"resumed agent is not Running: {cluster.namespace}/{name}"
            )
        node = str(pod.get("spec", {}).get("nodeName") or "")
        if not is_allowed_node(node):
            raise RuntimeError(
                f"resumed deployment {name} is running on an unapproved node: {node or '<none>'}"
            )
        workspace = workspace_name(workspace_prefix, index)
        for container in (
            deployment.get("spec", {})
            .get("template", {})
            .get("spec", {})
            .get("containers", [])
        ):
            if container.get("name") != "gateway":
                continue
            for entry in container.get("env", []):
                if entry.get("name") == "OPENSHELL_FLEET_WORKSPACE" and entry.get(
                    "value"
                ):
                    workspace = str(entry["value"])
                    break
        bindings.append((name, workspace, node))
    return bindings


def ensure_driver_config(cluster: Cluster) -> None:
    """Publish the driver and its local package as one owned ConfigMap.

    Trace jobs use the stock Python image.  Mounting only ``driver.py`` is not
    sufficient because the driver imports the benchmark package from ``src``.
    A small source archive keeps the job reproducible without requiring an
    image build or a registry push.
    """
    name = f"{RESOURCE_PREFIX}-experiment-driver"
    bundle = io.BytesIO()
    package_root = ROOT / "src/trace_replay_sim"
    with tarfile.open(fileobj=bundle, mode="w:gz") as archive:
        archive.add(ROOT / "src/trace_replay_sim/driver.py", arcname="driver.py")
        for source in sorted(package_root.rglob("*.py")):
            archive.add(
                source,
                arcname=str(
                    Path("trace_replay_sim") / source.relative_to(package_root)
                ),
            )
    cluster.upsert_owned_configmap(
        cluster.namespace,
        {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {
                "name": name,
                "labels": {"managed-by": "trace-replay-experiment"},
            },
            "binaryData": {
                "source_bundle.tgz": base64.b64encode(bundle.getvalue()).decode("ascii")
            },
        },
    )


def ensure_mock_llm_config(
    cluster: Cluster,
    replay_corpus: Path,
    system_ns: str,
    run_token: str,
    agents: int,
    topology: str,
    *,
    simulated_ttft_ms: float | None = None,
    simulated_itl_ms: float | None = None,
) -> MockPlan:
    """Create the run-owned mock corpus and the mocks for one topology."""
    # Keep the run hash in the resource name.  Truncating only the beginning
    # caused different runs with the same long output prefix to overwrite one
    # another's mock corpus and Deployment.
    token = safe_name(run_token).strip("-")
    token = f"{token[:14].rstrip('-')}-{token[-8:]}" if len(token) > 8 else token
    prefix = f"{RESOURCE_PREFIX}-{token}"
    source_name = f"{prefix}-mock-src"
    replay_payload = json.loads(replay_corpus.read_text(encoding="utf-8"))
    sessions = replay_payload.get("sessions") or []
    if not sessions:
        raise RuntimeError("owned mock corpus is empty")
    replay_code = (ROOT / "src/trace_replay_sim/mock_llm.py").read_text(
        encoding="utf-8"
    )
    corpus_revision = hashlib.sha256(
        (
            replay_code
            + "\n"
            + json.dumps(replay_payload, sort_keys=True, separators=(",", ":"))
        ).encode("utf-8")
    ).hexdigest()
    cluster.upsert_owned_configmap(
        system_ns,
        {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {
                "name": source_name,
                "labels": {"managed-by": "trace-replay-experiment", "run": prefix},
            },
            "data": {"mock_llm.py": replay_code},
        },
    )
    corpus_volumes: list[dict[str, Any]] = []
    corpus_mounts: list[dict[str, Any]] = []
    corpus_parts = pack_mock_corpus_sessions(sessions)
    log_phase(
        f"mock corpus: packing {len(sessions)} sessions into "
        f"{len(corpus_parts)} ConfigMaps (limit={MOCK_CORPUS_CHUNK_BYTES} bytes)"
    )
    for index, part_sessions in enumerate(corpus_parts):
        part_name = f"{prefix}-corpus-{index:03d}"
        cluster.upsert_owned_configmap(
            system_ns,
            {
                "apiVersion": "v1",
                "kind": "ConfigMap",
                "metadata": {
                    "name": part_name,
                    "labels": {"managed-by": "trace-replay-experiment", "run": prefix},
                },
                "data": {
                    "replay.json": json.dumps(
                        {"sessions": part_sessions}, separators=(",", ":")
                    )
                },
            },
        )
        volume_name = f"corpus-{index:03d}"
        mount_path = f"/data/corpus/part-{index:03d}"
        corpus_volumes.append({"name": volume_name, "configMap": {"name": part_name}})
        corpus_mounts.append(
            {"name": volume_name, "mountPath": mount_path, "readOnly": True}
        )
    plan = mock_plan(topology, system_ns, prefix, agents)
    for service_name in plan.services:
        base = cluster.json(["-n", system_ns, "get", "deployment", BASE_MOCK_LLM])
        for key in (
            "uid",
            "resourceVersion",
            "generation",
            "creationTimestamp",
            "managedFields",
            "status",
        ):
            base.get("metadata", {}).pop(key, None)
        base["metadata"]["name"] = service_name
        base["metadata"]["labels"] = {
            "app": service_name,
            "managed-by": "trace-replay-experiment",
            "run": prefix,
        }
        spec = base["spec"]
        spec["replicas"] = 1
        spec["selector"]["matchLabels"] = {"app": service_name}
        template = spec["template"]
        template["metadata"]["labels"] = {
            "app": service_name,
            "managed-by": "trace-replay-experiment",
            "run": prefix,
        }
        # The mock process loads its corpus once at startup.  A resumed invocation
        # can keep the same run-scoped Service name while changing the selected
        # sessions, so make the corpus revision part of the pod template.  This
        # forces a bounded rollout instead of silently serving the previous
        # in-memory corpus through an apparently healthy Service.
        template["metadata"].setdefault("annotations", {})[
            "trace-replay.openai.com/mock-corpus-sha256"
        ] = corpus_revision
        template["spec"]["nodeSelector"] = {"kubernetes.io/hostname": cluster.node}
        for container in template["spec"].get("containers", []):
            if container.get("name") != "mock-llm":
                continue
            env = {
                item["name"]: item.get("value", "")
                for item in container.get("env", [])
                if item.get("name")
            }
            env.update(
                {
                    "REPLAY_CORPUS": "/data/corpus",
                    "MOCK_EDGES_PATH": "/edges/mock_edges.jsonl",
                    "OTLP_ENDPOINT": f"http://{BASE_JAEGER}.{system_ns}.svc.cluster.local:4318",
                }
            )
            env.update(simulated_timing_env(simulated_ttft_ms, simulated_itl_ms))
            container["env"] = [
                {"name": name, "value": value} for name, value in env.items()
            ]
            mounts = [
                mount
                for mount in container.get("volumeMounts", [])
                if mount.get("name") not in {"src", "corpus", "edges"}
            ]
            mounts.extend(
                [
                    {"name": "src", "mountPath": "/app", "readOnly": True},
                    *corpus_mounts,
                    {"name": "edges", "mountPath": "/edges"},
                ]
            )
            container["volumeMounts"] = mounts
        template["spec"]["volumes"] = [
            {"name": "src", "configMap": {"name": source_name}},
            *corpus_volumes,
            {"name": "edges", "emptyDir": {}},
        ]
        cluster.apply_json_in_with_retry(system_ns, base)
        cluster.apply_json_in_with_retry(
            system_ns,
            {
                "apiVersion": "v1",
                "kind": "Service",
                "metadata": {
                    "name": service_name,
                    "labels": {
                        "app": service_name,
                        "managed-by": "trace-replay-experiment",
                        "run": prefix,
                    },
                },
                "spec": {
                    "selector": {"app": service_name},
                    "ports": [{"name": "http", "port": 8080, "targetPort": 8080}],
                },
            },
        )
        cluster.wait_rollout_in(system_ns, service_name)
    mocks = ", ".join(plan.services) if plan.services else "in-pod sidecars"
    log_phase(f"deployment: mock LLM ready ({mocks}, {len(corpus_parts)} corpus parts)")
    return plan
