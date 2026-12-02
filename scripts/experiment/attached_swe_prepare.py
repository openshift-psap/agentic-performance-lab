"""Prepare an existing benchmark agent's compatible SWE workspace."""

from __future__ import annotations

import os
import subprocess
import uuid
from pathlib import Path
from typing import Any

from .attach import AttachError, AttachedAgent
from .config import RESOURCE_PREFIX, assert_owned_target, log_phase
from .preparation_check import SWE_WORKSPACE, find_sandbox, verify_prepared_swe


def _backup_workspace(
    cluster: Any, namespace: str, pod: str, container: str, out: Path
) -> Path:
    directory = out / "attached-workspace-backups"
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    backup = directory / f"{pod}-{uuid.uuid4().hex}.tar.gz"
    fd = os.open(backup, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            result = subprocess.run(
                [
                    "oc",
                    "-n",
                    namespace,
                    "exec",
                    pod,
                    "-c",
                    container,
                    "--",
                    "tar",
                    "-C",
                    SWE_WORKSPACE,
                    "-czf",
                    "-",
                    ".",
                ],
                stdout=stream,
                stderr=subprocess.PIPE,
                env=cluster.env,
                timeout=1800,
            )
        if result.returncode != 0 or backup.stat().st_size == 0:
            raise RuntimeError("could not back up the existing SWE workspace")
    except Exception:
        backup.unlink(missing_ok=True)
        raise
    return backup


def initialize_attached_swe(
    cluster: Any,
    experiment: Any,
    agents: list[AttachedAgent],
    openshell_ns: str,
    out: Path,
) -> None:
    """Reset compatible, owned SWE workspaces after preserving their contents.

    A different task image or command map needs a separately prepared sandbox;
    this function refuses to replace those resources.
    """
    if not experiment.swe_tasks_by_agent:
        return
    pods = cluster.json(["-n", openshell_ns, "get", "pods"]).get("items") or []
    for index, task in sorted(experiment.swe_tasks_by_agent.items()):
        agent = agents[index]
        assert_owned_target(cluster.namespace, agent.deployment)
        assert_owned_target(openshell_ns, agent.workspace)
        if not agent.deployment.startswith(
            RESOURCE_PREFIX + "-"
        ) or not agent.workspace.startswith(RESOURCE_PREFIX + "-"):
            raise AttachError(
                f"refusing to initialize unowned workspace for {agent.name}"
            )
        deployment = cluster.json(
            ["-n", cluster.namespace, "get", "deployment", agent.deployment]
        )
        if (deployment.get("metadata", {}).get("labels") or {}).get(
            "managed-by"
        ) != "trace-replay-experiment":
            raise AttachError(
                f"refusing to initialize {agent.name}: deployment is not benchmark-owned"
            )
        containers = (
            ((deployment.get("spec") or {}).get("template") or {}).get("spec") or {}
        ).get("containers") or []
        gateway = next((c for c in containers if c.get("name") == agent.container), {})
        workspaces = {
            e.get("value")
            for e in gateway.get("env") or []
            if e.get("name") in ("OPENSHELL_WORKSPACE", "OPENSHELL_FLEET_WORKSPACE")
            and e.get("value")
        }
        if workspaces != {agent.workspace}:
            raise AttachError(
                f"refusing to initialize {agent.name}: workspace does not match its deployment"
            )
        matches = [p for p in pods if find_sandbox([p], agent.workspace)]
        if len(matches) != 1:
            raise AttachError(
                f"cannot initialize {agent.name}: expected one running sandbox"
            )
        pod, container = find_sandbox(matches, agent.workspace)
        name = str((pod.get("metadata") or {}).get("name") or "")
        assert_owned_target(openshell_ns, name)
        if not name.startswith(RESOURCE_PREFIX + "-"):
            raise AttachError(
                f"refusing to initialize unowned sandbox for {agent.name}"
            )
        if (pod.get("spec") or {}).get(
            "nodeName"
        ) != agent.node or agent.node not in cluster.nodes:
            raise AttachError(
                f"refusing to initialize {agent.name}: sandbox is on an unapproved node"
            )
        expected_image = experiment.swe_task_images_by_agent[index]
        observed_image = next(
            (
                c.get("image")
                for c in pod["spec"].get("containers", [])
                if c.get("name") == container
            ),
            None,
        )
        if expected_image and observed_image != expected_image:
            raise AttachError(
                f"cannot initialize {agent.name}: sandbox task image does not match"
            )
        prefix = [
            "-n",
            openshell_ns,
            "exec",
            name,
            "-c",
            container,
            "--",
            "git",
            "--no-optional-locks",
            "-c",
            f"safe.directory={SWE_WORKSPACE}",
            "-C",
            SWE_WORKSPACE,
        ]
        head = cluster.run(prefix + ["rev-parse", "HEAD"]).strip()
        expected_commit = str(task.get("base_commit") or "")
        if not expected_commit:
            raise AttachError(
                f"cannot initialize {agent.name}: trajectory has no pinned commit"
            )
        if head != expected_commit:
            try:
                cluster.run(prefix + ["cat-file", "-e", expected_commit + "^{commit}"])
            except Exception as exc:
                raise AttachError(
                    f"cannot initialize {agent.name}: pinned commit is not available in the sandbox"
                ) from exc
        try:
            verify_prepared_swe(
                cluster,
                openshell_ns,
                name,
                container,
                agent,
                experiment.swe_command_maps_by_agent[index] or {},
                experiment.swe_script_dirs_by_agent[index],
                allow_dirty=True,
            )
        except ValueError as exc:
            raise AttachError(f"cannot initialize {agent.name}: {exc}") from exc
        if (
            head != expected_commit
            or cluster.run(prefix + ["status", "--porcelain"]).strip()
        ):
            backup = _backup_workspace(cluster, openshell_ns, name, container, out)
            log_phase(f"SWE workspace backup for {agent.name}: {backup}")
            cluster.run(prefix + ["reset", "--hard", expected_commit])
            cluster.run(prefix + ["clean", "-fd"])
            if cluster.run(prefix + ["status", "--porcelain"]).strip():
                raise AttachError(
                    f"could not initialize {agent.name}: workspace remains dirty; backup: {backup}"
                )
            if cluster.run(prefix + ["rev-parse", "HEAD"]).strip() != expected_commit:
                raise AttachError(
                    f"could not initialize {agent.name}: checkout mismatch; backup: {backup}"
                )
