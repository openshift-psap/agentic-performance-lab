"""Idempotent patches applied to OpenClaw agent deployment objects."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from trace_replay_sim.mock_plan import MockPlan

from .config import (
    BASE_JAEGER,
    EXPERIMENT_OPENCLAW_IMAGE,
    EXPERIMENT_OPENSHELL_PLUGIN_VERSION,
)
from .kubernetes import Cluster


def pin_openshell_cli_version(
    deployment_obj: dict[str, Any], openshell_cli_version: str
) -> bool:
    """Keep the agent-side CLI aligned with the upstream gateway release."""
    for init_container in (
        deployment_obj.get("spec", {})
        .get("template", {})
        .get("spec", {})
        .get("initContainers", [])
    ):
        if init_container.get("name") != "install-openshell-cli":
            continue
        args = init_container.setdefault("args", [])
        for index, arg in enumerate(args):
            script, count = re.subn(
                r'(?m)^(\s*ver\s*=\s*)["\'][^"\']+["\']',
                rf'\g<1>"{openshell_cli_version}"',
                str(arg),
                count=1,
            )
            if count:
                changed = script != arg
                args[index] = script
                return changed
        raise RuntimeError(
            "OpenClaw deployment has no recognized OpenShell CLI version in install-openshell-cli"
        )
    raise RuntimeError(
        "OpenClaw deployment has no install-openshell-cli init container"
    )


def pin_openshell_plugin_version(deployment_obj: dict[str, Any]) -> bool:
    """Match the external plugin release to the OpenClaw runtime API."""
    spec = deployment_obj.get("spec", {}).get("template", {}).get("spec", {})
    for init_container in spec.get("initContainers", []):
        if init_container.get("name") != "init-config":
            continue
        args = init_container.setdefault("args", [""])
        command = str(args[0] if args else "")
        replacement = (
            f"@openclaw/openshell-sandbox@{EXPERIMENT_OPENSHELL_PLUGIN_VERSION}"
        )
        updated, count = re.subn(
            r"@openclaw/openshell-sandbox(?:@[^\s]+)?",
            replacement,
            command,
            count=1,
        )
        if not count:
            raise RuntimeError(
                "OpenClaw init-config has no OpenShell plugin install command"
            )
        args[0] = updated
        return updated != command
    raise RuntimeError("OpenClaw deployment has no init-config container")


def install_plugin_compat_shim(deployment_obj: dict[str, Any]) -> bool:
    """Patch the public image's stale SDK export in the shared OpenClaw home."""
    # OpenShell's Kubernetes API in this environment enforces a 19-character
    # sandbox-name limit, while the pinned plugin's generated name can be
    # up to 50 characters (``openclaw-<scope>-<hash>``).  Keep the first
    # readable character and retain the hash suffix for per-session
    # uniqueness.  Bump the marker so an already-deployed experiment fleet
    # receives this fix on the next idempotent reconciliation.
    marker = "# trace-replay-compat-isPathInside-v2-openshell-name"
    shim = (
        "              # trace-replay-compat-isPathInside-v1\n"
        '              node --input-type=module -e \'import fs from "node:fs"; import { execFileSync } from "node:child_process"; const files=execFileSync("find",["/home/node/.openclaw/npm/projects","-path","*/@openclaw/openshell-sandbox/dist/index.js","-print"],{encoding:"utf8"}).trim().split("\\n").filter(Boolean); for (const file of files) { let text=fs.readFileSync(file,"utf8"); if (text.includes("trace-replay-compat-isPathInside-v1")) continue; const needle="import { isPathInside, root } from \\"openclaw/plugin-sdk/file-access-runtime\\";"; if (!text.includes(needle)) continue; const replacement="import { root } from \\"openclaw/plugin-sdk/file-access-runtime\\";\\n// trace-replay-compat-isPathInside-v1\\nconst isPathInside=(basePath,candidatePath)=>{const base=path.resolve(basePath);const candidate=path.resolve(candidatePath);return candidate===base||candidate.startsWith(base+path.sep);};"; fs.writeFileSync(file,text.replace(needle,replacement)); }\'\n'
    )
    # Use a shell-native, idempotent replacement here.  Keeping the
    # compatibility edit on the shared OpenClaw home avoids modifying the
    # base image and works for both fresh and resumed deployments.
    shim = (
        "              # trace-replay-compat-isPathInside-v2-openshell-name\n"
        "              find /home/node/.openclaw/npm/projects -path '*/@openclaw/openshell-sandbox/dist/index.js' -exec sed -i 's@import { isPathInside, root } from \"openclaw/plugin-sdk/file-access-runtime\";@import { root } from \"openclaw/plugin-sdk/file-access-runtime\"; /* trace-replay-compat-isPathInside-v1 */ const isPathInside=(basePath,candidatePath)=>{const base=path.resolve(basePath);const candidate=path.resolve(candidatePath);return candidate===base||candidate.startsWith(base+path.sep);};@' {} +\n"
        "              # The upstream plugin builds names as openclaw-<scope>-<hash>\n"
        "              # (up to 50 chars); this gateway accepts at most 19.\n"
        "              find /home/node/.openclaw/npm/projects -path '*/@openclaw/openshell-sandbox/dist/index.js' -exec sed -i 's@slice(0, 32)@slice(0, 1)@g' {} +\n"
    )
    for init_container in (
        deployment_obj.get("spec", {})
        .get("template", {})
        .get("spec", {})
        .get("initContainers", [])
    ):
        if init_container.get("name") != "init-config":
            continue
        args = init_container.setdefault("args", [""])
        command = str(args[0] if args else "")
        if marker in command:
            return False
        anchor = "node openclaw.mjs doctor"
        anchor_pos = command.find(anchor)
        if anchor_pos < 0:
            raise RuntimeError(
                "base OpenClaw deployment init-config has no doctor step"
            )
        line_start = command.rfind("\n", 0, anchor_pos) + 1
        args[0] = command[:line_start] + shim + command[line_start:]
        return True
    raise RuntimeError("base OpenClaw deployment has no init-config container")


def install_swe_preflight_allowlist(
    deployment_obj: dict[str, Any], command_map: dict[str, list[str]] | None
) -> bool:
    """Permit only corpus-pinned SWE commands past OpenClaw's exec guards.

    OpenClaw still receives each original bash command and routes exec to
    its OpenShell sandbox. The SSH adapter then maps the command to its
    staged script. The pinned 2026.8.1-beta.2 bundle otherwise rejects
    recorded heredoc/interpreter combinations and rejects two recorded
    shell strings with unclosed quotes before the adapter runs. The
    experiment-owned overlay changes these guards only for exact command
    hashes present in this session's validated command map. The original
    shell string is never executed: the SSH adapter selects its script.
    """
    if not command_map:
        return False
    hashes = sorted(command_map)
    if not all(re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes):
        raise ValueError("invalid SWE command hash allowlist")
    spec = deployment_obj["spec"]["template"]["spec"]
    bundle = "bash-tools-BoFtiF3w.js"
    volume_name = "swe-preflight-patch"
    if not any(volume.get("name") == volume_name for volume in spec.get("volumes", [])):
        spec.setdefault("volumes", []).append({"name": volume_name, "emptyDir": {}})
    patch_program = """
const fs = require("node:fs");
const source = "/app/dist/bash-tools-BoFtiF3w.js";
const destination = "/swe-preflight-patch/bash-tools-BoFtiF3w.js";
let code = fs.readFileSync(source, "utf8");
const needle = 'if (hasInterpreterInvocation && hasComplexSyntax && (hasInterpreterSegmentScriptHint || hasInterpreterPipelineScriptHint || hasProcessSubstitution && isDirectInterpreterCommand)) throw new Error("exec preflight:';
const replacement = 'if (hasInterpreterInvocation && hasComplexSyntax && (hasInterpreterSegmentScriptHint || hasInterpreterPipelineScriptHint || hasProcessSubstitution && isDirectInterpreterCommand) && !String(process.env.TRACE_REPLAY_SWE_ALLOWED_COMMAND_HASHES || "").split(",").includes(crypto.createHash("sha256").update(params.command).digest("hex"))) throw new Error("exec preflight:';
if (code.split(needle).length !== 2) throw new Error("pinned OpenClaw preflight bundle changed");
code = code.replace(needle, replacement);
fs.writeFileSync(destination, code);
const sshSource = "/app/dist/ssh-backend-Bu8TBAEJ.js";
const sshDestination = "/swe-preflight-patch/ssh-backend-Bu8TBAEJ.js";
let sshCode = fs.readFileSync(sshSource, "utf8");
const sshNeedle = 'function buildValidatedExecRemoteCommand(params) {\\n\\tassertValidExecRemoteCommand(params.command);';
const sshReplacement = 'function buildValidatedExecRemoteCommand(params) {\\n\\tif (!String(process.env.TRACE_REPLAY_SWE_ALLOWED_COMMAND_HASHES || "").split(",").includes(hashTextSha256(params.command))) assertValidExecRemoteCommand(params.command);';
if (sshCode.split(sshNeedle).length !== 2) throw new Error("pinned OpenClaw SSH backend changed");
sshCode = sshCode.replace(sshNeedle, sshReplacement);
fs.writeFileSync(sshDestination, sshCode);
"""
    marker = "# trace-replay-swe-preflight-allowlist-v1"
    for container in spec.get("initContainers", []):
        if container.get("name") != "init-config":
            continue
        mounts = container.setdefault("volumeMounts", [])
        if not any(mount.get("name") == volume_name for mount in mounts):
            mounts.append({"name": volume_name, "mountPath": "/swe-preflight-patch"})
        args = container.setdefault("args", [""])
        command = str(args[0] if args else "")
        if marker not in command:
            anchor = "node openclaw.mjs doctor"
            anchor_pos = command.find(anchor)
            if anchor_pos < 0:
                raise RuntimeError("base OpenClaw init-config has no doctor step")
            line_start = command.rfind("\n", 0, anchor_pos) + 1
            insertion = (
                marker
                + "\nnode <<'TRACE_REPLAY_SWE_PATCH'\n"
                + patch_program
                + "\nTRACE_REPLAY_SWE_PATCH\n"
            )
            args[0] = command[:line_start] + insertion + command[line_start:]
        break
    else:
        raise RuntimeError("base OpenClaw deployment has no init-config container")
    for container in spec.get("containers", []):
        if container.get("name") != "gateway":
            continue
        if container.get("image") != EXPERIMENT_OPENCLAW_IMAGE:
            raise RuntimeError(
                "SWE preflight overlay requires the pinned OpenClaw image"
            )
        env = container.setdefault("env", [])
        env[:] = [
            item
            for item in env
            if item.get("name") != "TRACE_REPLAY_SWE_ALLOWED_COMMAND_HASHES"
        ]
        env.append(
            {
                "name": "TRACE_REPLAY_SWE_ALLOWED_COMMAND_HASHES",
                "value": ",".join(hashes),
            }
        )
        mounts = container.setdefault("volumeMounts", [])
        if not any(mount.get("name") == volume_name for mount in mounts):
            mounts.append(
                {
                    "name": volume_name,
                    "mountPath": f"/app/dist/{bundle}",
                    "subPath": bundle,
                    "readOnly": True,
                }
            )
        ssh_bundle = "ssh-backend-Bu8TBAEJ.js"
        if not any(
            mount.get("mountPath") == f"/app/dist/{ssh_bundle}" for mount in mounts
        ):
            mounts.append(
                {
                    "name": volume_name,
                    "mountPath": f"/app/dist/{ssh_bundle}",
                    "subPath": ssh_bundle,
                    "readOnly": True,
                }
            )
        break
    else:
        raise RuntimeError("base OpenClaw deployment has no gateway container")
    annotation = "trace-replay.openai.com/swe-preflight-hashes"
    revision = hashlib.sha256(",".join(hashes).encode()).hexdigest()
    metadata = deployment_obj["spec"]["template"].setdefault("metadata", {})
    annotations = metadata.setdefault("annotations", {})
    changed = annotations.get(annotation) != revision
    annotations[annotation] = revision
    return changed


def simulated_timing_env(ttft_ms: float | None, itl_ms: float | None) -> dict[str, str]:
    """Build the same explicit pacing override for every simulator topology."""
    if ttft_ms is None and itl_ms is None:
        return {}
    return {
        "REPLAY_TIMING": "humaneval-vllm-c1",
        "SIMULATED_TIMING_OVERRIDE": "1",
        "SIMULATED_TTFT_MS": str(ttft_ms if ttft_ms is not None else 0),
        "SIMULATED_ITL_MS": str(itl_ms if itl_ms is not None else 0),
    }


def install_local_mock_sidecar(
    deployment_obj: dict[str, Any],
    *,
    cluster: Cluster,
    mock: MockPlan | None,
    simulated_ttft_ms: float | None,
    simulated_itl_ms: float | None,
) -> bool:
    """Run an isolated replay simulator beside this OpenClaw gateway."""
    if not mock or not mock.sidecar:
        return False
    prefix = mock.prefix
    source_name = f"{prefix}-mock-src"
    configmaps = cluster.json(
        ["-n", cluster.namespace, "get", "configmaps", "-l", f"run={prefix}"]
    ).get("items", [])
    corpus_names = sorted(
        str(x.get("metadata", {}).get("name") or "")
        for x in configmaps
        if "-corpus-" in str(x.get("metadata", {}).get("name") or "")
    )
    if not corpus_names:
        raise RuntimeError(f"local mock assets missing for {prefix}")
    template = deployment_obj.setdefault("spec", {}).setdefault("template", {})
    metadata = template.setdefault("metadata", {}).setdefault("annotations", {})
    revision = hashlib.sha256(
        (prefix + ":" + ",".join(corpus_names)).encode()
    ).hexdigest()
    changed = metadata.get("trace-replay.openai.com/local-mock-sha256") != revision
    if simulated_ttft_ms is not None or simulated_itl_ms is not None:
        changed = True  # env-var timing override requires a deployment update
    metadata["trace-replay.openai.com/local-mock-sha256"] = revision
    spec = template.setdefault("spec", {})
    managed = {
        "mock-src",
        "mock-edges",
        *(f"mock-corpus-{i:03d}" for i in range(len(corpus_names))),
    }
    spec["volumes"] = [
        v for v in spec.get("volumes", []) if v.get("name") not in managed
    ]
    spec["volumes"].extend(
        [
            {"name": "mock-src", "configMap": {"name": source_name}},
            *[
                {"name": f"mock-corpus-{i:03d}", "configMap": {"name": name}}
                for i, name in enumerate(corpus_names)
            ],
            {"name": "mock-edges", "emptyDir": {}},
        ]
    )
    spec["containers"] = [
        c for c in spec.get("containers", []) if c.get("name") != "mock-llm"
    ]
    _mock_env = [
        {"name": "REPLAY_CORPUS", "value": "/data/corpus"},
        {"name": "REPLAY_MODE", "value": "turns"},
        {"name": "REPLAY_TIMING", "value": "humaneval-vllm-c1"},
        {"name": "MAP_TOOLS_TO_SANDBOX", "value": "1"},
        {"name": "MOCK_EDGES_PATH", "value": "/edges/mock_edges.jsonl"},
        {
            "name": "OTLP_ENDPOINT",
            "value": f"http://{BASE_JAEGER}.{cluster.namespace}.svc.cluster.local:4318",
        },
    ]
    timing = simulated_timing_env(simulated_ttft_ms, simulated_itl_ms)
    if timing:
        _mock_env = [item for item in _mock_env if item["name"] not in timing]
        _mock_env.extend({"name": name, "value": value} for name, value in timing.items())
    spec["containers"].append(
        {
            "name": "mock-llm",
            "image": "python:3.12-slim",
            "command": ["python", "/app/mock_llm.py"],
            "ports": [{"name": "mock", "containerPort": 8080}],
            "env": _mock_env,
            "resources": {
                "requests": {"cpu": "50m", "memory": "128Mi"},
                "limits": {"cpu": "1", "memory": "512Mi"},
            },
            "readinessProbe": {
                "httpGet": {"path": "/health", "port": "mock"},
                "initialDelaySeconds": 1,
                "periodSeconds": 2,
                "failureThreshold": 30,
            },
            "volumeMounts": [
                {"name": "mock-src", "mountPath": "/app", "readOnly": True},
                *[
                    {
                        "name": f"mock-corpus-{i:03d}",
                        "mountPath": f"/data/corpus/part-{i:03d}",
                        "readOnly": True,
                    }
                    for i in range(len(corpus_names))
                ],
                {"name": "mock-edges", "mountPath": "/edges"},
            ],
        }
    )
    return changed
