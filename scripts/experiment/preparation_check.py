"""Prove a fleet can run the workloads the queue assigns to it.

The run knows which agent gets which trace before it starts any of them.  A
workload whose prerequisites live outside the agent (AppWorld's backend, the
BrowseComp+ service, Tau2) is covered by `verify_backends`.  SWE is the one
that needs something in the agent itself: the pinned OpenShell task image and
the trajectory's base commit checked out at ``/sandbox/.openshell/workspace``.

So ask the cluster, instead of assuming: an agent this tool deployed was staged
by `_stage_swe`, and an adopted agent keeps whatever its own deployment gave it.
Either way the answer is one `oc exec` and one image comparison per SWE slot,
and it is available before the first trace Job rather than inside it.
"""

from __future__ import annotations

import base64
import hashlib
import inspect
import json
import re
from pathlib import Path
from typing import Any, Iterable

from .attach import AttachedAgent
from .kubernetes import Cluster
from .sandbox_policy import probe_backend
from .run_state import Experiment

#: Where the OpenShell sandbox mounts the workspace that holds the checkout.
SWE_WORKSPACE = "/sandbox/.openshell/workspace"

#: How to fix a fleet that cannot run its queue.
REMEDY = (
    "Deploy a fleet for these workloads first (config/run-profiles/predeploy-agents.json) "
    "and point this profile at it, or drop the workload from run.traces: an adopted agent "
    "keeps the sandbox image it was deployed with, and SWE needs the pinned task image."
)


def find_sandbox(
    pods: Iterable[dict[str, Any]], workspace: str
) -> tuple[dict[str, Any], str] | None:
    """Find the running OpenShell sandbox pod that mounts one workspace.

    Unlike `_sandbox_for_workspace`, the claim name is not known for an adopted
    agent, so the workspace's subPath mount is what identifies it.
    """
    for pod in pods:
        if (pod.get("status") or {}).get("phase") != "Running":
            continue
        for container in pod.get("spec", {}).get("containers") or []:
            for mount in container.get("volumeMounts") or []:
                if mount.get("subPath") == workspace:
                    return pod, str(container.get("name") or "agent")
    return None


def swe_preparation_problems(
    cluster: Cluster,
    experiment: Experiment,
    bindings: Iterable[tuple[str, str, str]],
    openshell_ns: str,
    *,
    attached: list[AttachedAgent] | None = None,
    backend_endpoints: dict[str, str] | None = None,
) -> list[str]:
    """Return one line per SWE slot whose sandbox cannot run its trace."""
    if not experiment.swe_tasks_by_agent:
        return []
    pods = cluster.json(["-n", openshell_ns, "get", "pods"]).get("items") or []
    bindings = list(bindings)
    problems: list[str] = []
    for index, task in sorted(experiment.swe_tasks_by_agent.items()):
        name, workspace, _ = bindings[index]
        commit = str(task.get("base_commit") or "")
        expected_image = (
            experiment.swe_task_images_by_agent[index]
            if experiment.swe_task_images_by_agent
            else None
        )
        found = find_sandbox(pods, workspace)
        if found is None:
            problems.append(
                f"agent {index + 1} ({name}): no running OpenShell sandbox mounts "
                f"workspace {workspace}"
            )
            continue
        pod, container = found
        sandbox = str((pod.get("metadata") or {}).get("name") or "")
        observed_image = next(
            (
                str(item.get("image") or "")
                for item in pod.get("spec", {}).get("containers") or []
                if item.get("name") == container
            ),
            "",
        )
        if expected_image and observed_image != expected_image:
            problems.append(
                f"agent {index + 1} ({name}): sandbox {sandbox} runs {observed_image or 'no image'}, "
                f"but this SWE trace needs {expected_image}"
            )
            continue
        observed = cluster.run(
            [
                "-n",
                openshell_ns,
                "exec",
                sandbox,
                "-c",
                container,
                "--",
                "sh",
                "-lc",
                f"git -c safe.directory={SWE_WORKSPACE} -C {SWE_WORKSPACE} rev-parse HEAD",
            ],
            check=False,
        ).strip()
        if observed != commit:
            problems.append(
                f"agent {index + 1} ({name}): workspace {workspace} holds "
                f"{observed or 'no checkout'}, the trace needs {commit}"
            )
            continue
        if attached is not None:
            agent = attached[index]
            try:
                run_key = verify_prepared_swe(
                    cluster, openshell_ns, sandbox, container, agent,
                    experiment.swe_command_maps_by_agent[index] or {},
                    experiment.swe_script_dirs_by_agent[index],
                )
            except ValueError as exc:
                problems.append(f"agent {index + 1} ({name}): {exc}")
                continue
            endpoint = (backend_endpoints or {}).get("software_engineering_qa")
            if endpoint and probe_backend(
                cluster, cluster.namespace, agent.deployment, workspace, endpoint
            ):
                problems.append(
                    f"agent {index + 1} ({name}): sandbox cannot reach the SWE backend at {endpoint}"
                )
                continue
            experiment.swe_items_by_agent[index]["swe_staged_run_key"] = run_key
    return problems


def _script_identity(source: str) -> tuple[str, str]:
    """Hash the launcher with its predeployment correlation key normalized."""
    payload_match = re.search(r"base64\.b64decode\('([A-Za-z0-9+/=]+)'\)", source)
    if not payload_match:
        raise ValueError("SWE launcher has no replay payload")
    payload = json.loads(base64.b64decode(payload_match[1], validate=True))
    run_key = payload.get("run_key")
    if not isinstance(run_key, str) or not re.fullmatch(r"[a-f0-9]{32}", run_key):
        raise ValueError("SWE launcher has no valid run key")
    payload["run_key"] = ""
    normalized = base64.b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode()
    source = source[:payload_match.start(1)] + normalized + source[payload_match.end(1):]
    return run_key, hashlib.sha256(source.encode()).hexdigest()


def verify_prepared_swe(
    cluster: Cluster,
    openshell_ns: str,
    sandbox: str,
    sandbox_container: str,
    agent: AttachedAgent,
    expected_map: dict[str, list[str]],
    script_dir: Path,
    *,
    allow_dirty: bool = False,
) -> str:
    """Verify the installed command map, pristine checkout and staged scripts."""
    if expected_map:
        expected = base64.b64encode(
            json.dumps(expected_map, sort_keys=True).encode()
        ).decode()
        adapter_check = (
            "import fs from 'node:fs';"
            "const source=fs.readFileSync('/opt/openshell/bin/ssh','utf8');"
            "const claims='/tmp/trace-replay-swe-claims';"
            "if(source.includes(process.argv[1]) && "
            "(!fs.existsSync(claims) || fs.readdirSync(claims).length===0)) console.log('ready');"
        )
        status = cluster.run(
            ["-n", cluster.namespace, "exec", f"deployment/{agent.deployment}",
             "-c", agent.container, "--", "node", "--input-type=module", "-e",
             adapter_check, expected],
            check=False,
        ).strip()
        if status != "ready":
            raise ValueError("SWE command map is missing, differs from the trace, or has already been used")

    probe = (
        "import base64, hashlib, json, re, subprocess\n"
        "from pathlib import Path\n"
        + inspect.getsource(_script_identity) +
        "\nstate = subprocess.check_output(["
        "'git', '-c', 'safe.directory=" + SWE_WORKSPACE + "', '-C', '" + SWE_WORKSPACE +
        "', '--no-optional-locks', 'status', '--porcelain'], text=True)\n"
        + ("" if allow_dirty else "if state.strip(): raise ValueError('workspace already has changes')\n")
        + "root = Path('/tmp/trace-replay-tool-calls')\n"
        "print(json.dumps({p.name: _script_identity(p.read_text(encoding='utf-8')) "
        "for p in root.glob('*.py')}))"
    )
    output = cluster.run(
        ["-n", openshell_ns, "exec", sandbox, "-c", sandbox_container, "--",
         "python3", "-c", probe],
        check=False,
    ).strip()
    try:
        installed = json.loads(output)
        expected = {p.name: _script_identity(p.read_text(encoding="utf-8"))[1]
                    for p in script_dir.glob("*.py")}
        observed = {name: digest for name, (_key, digest) in installed.items()}
        keys = {key for key, _digest in installed.values()}
    except (ValueError, AttributeError, TypeError, OSError) as exc:
        raise ValueError("could not verify staged SWE launchers and a clean workspace") from exc
    if observed != expected or not expected or len(keys) != 1:
        raise ValueError("staged SWE launchers do not match this trace and backend")
    key = keys.pop()
    if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{32}", key):
        raise ValueError("staged SWE launchers returned an invalid correlation key")
    return key
