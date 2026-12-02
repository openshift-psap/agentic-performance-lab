"""Create or reuse the workspace PVCs that back one run."""

from __future__ import annotations

import argparse
import hashlib

from .config import (
    RESOURCE_PREFIX,
    ConfigError,
    agent_name_prefix,
    log_phase,
    workspace_name,
    workspace_prefix_for,
)
from .kubernetes import Cluster
from .run_state import RunIdentity, Storage, Targets
from .sandbox_manager import ensure_shared_workspace, shared_claim_exists


def provision_storage(
    args: argparse.Namespace,
    cluster: Cluster,
    targets: Targets,
    identity: RunIdentity,
    node_groups: dict[str, list[int]],
) -> Storage:
    """Create or validate the workspace PVCs and derive workspace names."""
    workspace_prefix = args.reuse_existing_workspace_prefix or workspace_prefix_for(
        identity.run_hash
    )
    agent_prefix = args.reuse_existing_agent_prefix or agent_name_prefix(
        args.out.name, identity.run_hash
    )
    log_phase(
        f"deployment: workspace prefix={workspace_prefix} agent prefix={agent_prefix}"
    )
    workspace_names = [
        workspace_name(workspace_prefix, index) for index in range(1, args.agents + 1)
    ]
    # RWX uses one shared workspace across nodes. RWO uses one PVC per node,
    # which keeps every sandbox and its block volume on the same node and does
    # not depend on CephFS. A single user-supplied RWO PVC is intentionally
    # rejected for multi-node runs because it cannot be mounted safely on both
    # nodes.
    pvcs_by_node: dict[str, str] = {}
    # A resumed fleet that names no claim either kept the run-scoped controller
    # PVC or never had one (gateway-managed workspaces).  The claim itself says
    # which, so resolve it from the cluster rather than from the flags.
    resolved_gateway_managed = False
    if args.resolve_existing_workspaces:
        run_claim = f"{RESOURCE_PREFIX}-openshell-workspaces-{identity.run_hash}"
        resolved_gateway_managed = not shared_claim_exists(
            cluster, args.openshell_namespace, run_claim
        )
    if resolved_gateway_managed:
        log_phase(
            "storage: reusing gateway-managed OpenShell workspaces (no controller PVC)"
        )
    elif args.workspace_access_mode == "ReadWriteMany":
        pvc_name = (
            args.workspace_pvc
            or f"{RESOURCE_PREFIX}-openshell-workspaces-{identity.run_hash}"
        )
        ensure_shared_workspace(
            cluster,
            args.openshell_namespace,
            pvc_name,
            args.workspace_storage_class,
            workspace_names,
            args.workspace_access_mode,
            target_node=targets.nodes[0],
            allow_shared=args.allow_shared_workspace_pvc,
        )
        pvcs_by_node = {node: pvc_name for node in targets.nodes}
    else:
        if len(targets.nodes) > 1 and args.workspace_pvc:
            raise ConfigError(
                "--workspace-pvc cannot be a single RWO PVC for a multi-node run; "
                "omit it for per-node PVCs"
            )
        if args.resume_existing_run or args.reuse_existing_agent_prefix:
            # A resumed or explicitly reused fleet already owns and mounts
            # these RWO PVCs. Validate the explicit node-to-PVC map and reuse
            # it as-is; launching a redundant prep Job can block behind the
            # existing attachment (or be evicted under node disk pressure).
            if set(targets.workspace_pvcs) != set(targets.nodes):
                raise RuntimeError(
                    "reusing ReadWriteOnce workspaces requires an explicit owned PVC for every target node"
                )
            for node in targets.nodes:
                pvc_name = targets.workspace_pvcs[node]
                pvc = cluster.json(
                    ["-n", args.openshell_namespace, "get", "pvc", pvc_name]
                )
                labels = pvc.get("metadata", {}).get("labels") or {}
                if labels.get("managed-by") != "trace-replay-experiment":
                    raise RuntimeError(
                        f"refusing to reuse unowned workspace PVC {args.openshell_namespace}/{pvc_name}"
                    )
                spec = pvc.get("spec", {})
                if "ReadWriteOnce" not in (spec.get("accessModes") or []) or (
                    args.workspace_storage_class
                    and spec.get("storageClassName") != args.workspace_storage_class
                ):
                    raise RuntimeError(
                        f"existing PVC {args.openshell_namespace}/{pvc_name} has incompatible workspace settings"
                    )
                if pvc.get("status", {}).get("phase") != "Bound":
                    raise RuntimeError(
                        f"existing workspace PVC {args.openshell_namespace}/{pvc_name} is not Bound"
                    )
                pvcs_by_node[node] = pvc_name
            log_phase(
                f"storage: reusing existing node-local workspaces ({len(pvcs_by_node)} PVCs)"
            )
        else:
            for node in targets.nodes:
                node_hash = hashlib.sha256(node.encode("utf-8")).hexdigest()[:6]
                pvc_name = (
                    targets.workspace_pvcs.get(node)
                    or args.workspace_pvc
                    or f"{RESOURCE_PREFIX}-openshell-workspaces-{identity.run_hash}-{node_hash}"
                )
                node_workspaces = [
                    workspace_names[index - 1] for index in node_groups[node]
                ]
                ensure_shared_workspace(
                    cluster,
                    args.openshell_namespace,
                    pvc_name,
                    args.workspace_storage_class,
                    node_workspaces,
                    args.workspace_access_mode,
                    target_node=node,
                    allow_shared=args.allow_shared_workspace_pvc,
                )
                pvcs_by_node[node] = pvc_name
    return Storage(workspace_prefix, agent_prefix, workspace_names, pvcs_by_node)
