"""OpenShell sandbox wrapper installation for agent deployments."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shlex
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .config import EXPERIMENT_OPENCLAW_IMAGE, OPENSHELL_GATEWAY_NAME


def install_pinned_openshell_wrapper(
    deployment: dict[str, Any],
    node: str,
    workspace: str,
    shared_workspace_pvc: str | None,
    appworld_endpoint: str | None = None,
    internal_api_endpoints: list[str] | None = None,
    gateway_endpoint: str | None = None,
    sandbox_image: str | None = None,
    sandbox_cpu_limit: str | None = None,
    swe_command_map: dict[str, list[str]] | None = None,
) -> bool:
    """Install a wrapper that pins and storage-wires sandbox pods at create time."""
    kubernetes_config: dict[str, Any] = {
        "pod": {"node_selector": {"kubernetes.io/hostname": node}},
    }
    if shared_workspace_pvc:
        kubernetes_config.update(
            {
                "volumes": [
                    {
                        "name": "trace-replay-shared-workspace",
                        "persistent_volume_claim": {
                            "claim_name": shared_workspace_pvc,
                            "read_only": False,
                        },
                    }
                ],
                "containers": {
                    "agent": {
                        "volume_mounts": [
                            {
                                "name": "trace-replay-shared-workspace",
                                # Keep the staged repo separate from OpenClaw's
                                # remote-mode seed and agent workspace directories.
                                "mount_path": "/sandbox/.openshell/workspace",
                                "sub_path": workspace,
                                "read_only": False,
                            },
                            {
                                "name": "trace-replay-shared-workspace",
                                "mount_path": "/sandbox/openclaw",
                                "sub_path": f"{workspace}-oclaw",
                                "read_only": False,
                            },
                        ],
                    },
                },
            }
        )
    driver_config_json = json.dumps(
        {"kubernetes": kubernetes_config}, separators=(",", ":")
    )
    if sandbox_image is not None:
        if not re.fullmatch(r"[A-Za-z0-9._/:@-]+", sandbox_image):
            raise ValueError(f"unsupported sandbox image reference: {sandbox_image!r}")
    endpoints = list(internal_api_endpoints or [])
    if appworld_endpoint and appworld_endpoint not in endpoints:
        endpoints.append(appworld_endpoint)
    network_policies: list[str] = []
    for index, endpoint in enumerate(endpoints, start=1):
        parsed = urlparse(endpoint)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or "\n" in endpoint
        ):
            raise ValueError(
                f"unsupported internal API endpoint for sandbox policy: {endpoint}"
            )
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        tls_line = "\n        tls: terminate" if parsed.scheme == "https" else ""
        policy_name = f"trace-replay_internal_api_{index}"
        network_policies.append(
            f"  {policy_name}:\n"
            f"    name: {policy_name}\n"
            "    endpoints:\n"
            f"      - host: {parsed.hostname}\n"
            f"        port: {port}\n"
            "        protocol: rest\n"
            "        enforcement: enforce\n"
            "        access: read-write"
            f"{tls_line}\n"
            "    binaries:\n"
            # SWE task images vary by Python minor version and installation
            # prefix. Keep backend access scoped to Python 3 interpreters and
            # the single backend endpoint declared above.
            # The OpenShell sandbox image resolves `python3` through a
            # uv-managed venv (/sandbox/.venv/bin/python3 ->
            # /sandbox/.uv/python/cpython-*/bin/python3.*). The supervisor
            # matches the resolved executable path, so without these entries
            # the in-sandbox call is refused with
            # `transparent_tcp_policy_denied` even when the Kubernetes
            # NetworkPolicy allows the destination.
            "      - path: /sandbox/.venv/bin/python3\n"
            "      - path: /sandbox/.venv/bin/python3.*\n"
            "      - path: /sandbox/.uv/python/*/bin/python3\n"
            "      - path: /sandbox/.uv/python/*/bin/python3.*\n"
            "      - path: /usr/sbin/python3\n"
            "      - path: /usr/sbin/python3.*\n"
            "      - path: /usr/bin/python3\n"
            "      - path: /usr/bin/python3.*\n"
            "      - path: /usr/bin/python3.13\n"
            "      - path: /usr/local/bin/python3\n"
            "      - path: /usr/local/bin/python3.*\n"
            "      - path: /opt/conda/bin/python3\n"
            "      - path: /opt/conda/bin/python3.*\n"
            "      - path: /opt/conda/envs/testbed/bin/python3\n"
            "      - path: /opt/conda/envs/testbed/bin/python3.*\n"
            "      - path: /opt/miniconda3/bin/python3\n"
            "      - path: /opt/miniconda3/bin/python3.*\n"
            "      - path: /opt/miniconda3/envs/testbed/bin/python3\n"
            "      - path: /opt/miniconda3/envs/testbed/bin/python3.*\n"
        )
    policy_yaml = ""
    if network_policies:
        policy_yaml = (
            "version: 1\n"
            "filesystem_policy:\n"
            "  include_workdir: true\n"
            "  read_only:\n"
            "    - /usr\n"
            "    - /lib\n"
            "    - /etc\n"
            "    - /app\n"
            "    - /opt/miniconda3\n"
            "    - /opt/miniconda\n"
            "    - /opt/conda\n"
            "    - /opt/venv\n"
            "    - /venv\n"
            "    - /var/log\n"
            "    - /proc\n"
            "    - /dev/urandom\n"
            "  read_write:\n"
            "    - /tmp\n"
            "    - /dev/null\n"
            "    - /sandbox/.openshell/workspace\n"
            "    - /sandbox/openclaw\n"
            "landlock:\n"
            "  compatibility: best_effort\n"
            "network_policies:\n" + "".join(network_policies)
        )
    policy_literal = json.dumps(policy_yaml)
    # The init container keeps the wrapper in its command script. Include the
    # effective driver configuration in the marker so a reused deployment is
    # refreshed when its node, workspace, PVC, policy, or endpoint changes.
    wrapper_fingerprint = hashlib.sha256(
        "\n".join(
            (
                driver_config_json,
                policy_yaml,
                gateway_endpoint or "",
                sandbox_image or "",
                sandbox_cpu_limit or "",
                json.dumps(swe_command_map or {}, sort_keys=True),
            )
        ).encode()
    ).hexdigest()[:12]
    # Bump the marker whenever wrapper semantics change so a reused agent
    # cannot retain an older wrapper that would duplicate an existing --from
    # flag or otherwise skip the refreshed driver configuration.
    # The published plugin currently creates the sandbox with a terminal
    # ``true`` command.  On this OpenShell gateway that command is the sandbox
    # process itself, so the pod exits immediately and later ``sandbox exec``
    # calls fail with exit 127.  Keep the experiment-owned sandbox alive until
    # the OpenClaw agent is finished; this is limited to the generated wrapper
    # and does not modify the gateway or any cluster infrastructure.
    # v27 installs a pinned OpenSSH client in the experiment pod. OpenClaw's
    # OpenShell backend uses the OpenShell SSH proxy for remote commands and
    # workspace transfers; replacing the SSH client with a `sandbox exec`
    # shim breaks that protocol.
    # v29 forces OpenShell sandbox creation to detach. The pinned CLI supports
    # `--detach`, but the OpenClaw plugin's capability check can miss it and
    # otherwise wait forever while attached to its persistent main process.
    # Keep `sleep infinity` as that process; later tool commands use separate
    # SSH execution channels.
    # v24 mounts its remote roots on writable, experiment-owned PVC storage,
    # separate from the staged SWE repository.
    # v30 makes file uploads copy into the destination directory (0.0.116
    # otherwise replaces a directory with the uploaded file, corrupting the
    # OpenClaw workspace seed).
    marker = f"# trace-replay-openshell-node-selector-v31-{wrapper_fingerprint}"
    policy_injection = ""
    if policy_yaml:
        policy_injection = (
            f"  fs.writeFileSync('/tmp/trace-replay-appworld-policy.yaml', {policy_literal});\n"
            "  injected.push('--policy', '/tmp/trace-replay-appworld-policy.yaml');\n"
        )
    wrapper = "".join(
        [
            f"\n              {marker}\n",
            "              cat > /opt/openshell/bin/openshell-pinned <<'TRACE_REPLAY_OPEN_SHELL_WRAPPER'\n",
            "#!/usr/bin/env node\n",
            "const { spawnSync } = require('child_process');\n",
            "const fs = require('fs');\n",
            "const args = process.argv.slice(2);\n",
            "const sandboxIndex = args.indexOf('sandbox');\n",
            "const workspace = process.env.OPENSHELL_FLEET_WORKSPACE || process.env.OPENSHELL_WORKSPACE || 'aharush-default';\n",
            "const safeWorkspace = workspace.replace(/[^A-Za-z0-9-]/g, '-');\n",
            "const sandboxName = safeWorkspace.startsWith('aharush-') ? safeWorkspace.slice(0, 19) : ('aharush-' + safeWorkspace).slice(0, 19);\n",
            # OpenClaw's upstream backend calls `get` before `create`, then uses
            # the same runtime name for `ssh-config`. Keep these names aligned
            # with the experiment's Kubernetes-safe shortened create name.
            "if (sandboxIndex >= 0 && ['get', 'ssh-config'].includes(args[sandboxIndex + 1]) && args[sandboxIndex + 2]) {\n",
            "  args[sandboxIndex + 2] = sandboxName;\n",
            "}\n",
            # The OpenClaw plugin may already add a driver-config-json argument
            # (for example, its own node selector).  That argument must not mask
            # the experiment's storage wiring: on this cluster the default
            # per-sandbox PVC has no provisioner, while the approved node-local
            # workspace PVC is supplied by this wrapper.  Replace any existing
            # driver config for the create call, preserving the experiment-owned
            # node/PVC/policy configuration deterministically.
            "if (sandboxIndex >= 0 && args[sandboxIndex + 1] === 'create') {\n",
            f"  const sandboxImage = {json.dumps(sandbox_image)};\n",
            f"  const sandboxCpu = {json.dumps(sandbox_cpu_limit)};\n",
            f"  const injected = ['--driver-config-json', {json.dumps(driver_config_json)}];\n",
            "  for (let i = args.length - 1; i >= 0; i--) {\n",
            "    if (args[i] === '--driver-config-json') { args.splice(i, 2); continue; }\n",
            "    if (args[i].startsWith('--driver-config-json=')) { args.splice(i, 1); }\n",
            "    if (args[i] === '--policy') { args.splice(i, 2); continue; }\n",
            "    if (args[i].startsWith('--policy=')) { args.splice(i, 1); }\n",
            "    if (args[i] === '--name') { args.splice(i, 2); continue; }\n",
            "    if (args[i].startsWith('--name=')) { args.splice(i, 1); }\n",
            "    if (args[i] === '--cpu') { args.splice(i, 2); continue; }\n",
            "    if (args[i].startsWith('--cpu=')) { args.splice(i, 1); }\n",
            "  }\n",
            "  injected.unshift('--name', sandboxName);\n",
            "  if (sandboxImage) {\n",
            "    const fromIndex = args.indexOf('--from');\n",
            "    const fromEqualsIndex = args.findIndex((arg) => arg.startsWith('--from='));\n",
            "    if (fromIndex >= 0 && fromIndex + 1 < args.length) args[fromIndex + 1] = sandboxImage;\n",
            "    else if (fromEqualsIndex >= 0) args[fromEqualsIndex] = '--from=' + sandboxImage;\n",
            "    else injected.unshift('--from', sandboxImage);\n",
            "  }\n",
            "  if (sandboxCpu) injected.push('--cpu', sandboxCpu);\n",
            policy_injection,
            "  args.splice(sandboxIndex + 2, 0, ...injected);\n",
            "}\n",
            # OpenClaw seeds its remote workspace through `sandbox upload` using
            # the plugin's full runtime name. Match it to the shortened run name.
            "if (sandboxIndex >= 0 && args[sandboxIndex + 1] === 'upload' && args[sandboxIndex + 3]) {\n",
            "  args[sandboxIndex + 3] = sandboxName;\n",
            "  // CLI 0.0.116 treats the remote argument as an exact destination path,\n",
            "  // so uploading a single file replaces an existing directory with that\n",
            "  // file.  The plugin uploads each workspace entry separately and expects\n",
            "  // copy-into-directory semantics; normalize file sources to\n",
            "  // <dest>/<basename> so workspace seeding cannot clobber the seed roots.\n",
            "  const uploadRemote = args[args.length - 1];\n",
            "  const uploadLocal = args[args.length - 2];\n",
            "  if (uploadRemote && uploadLocal && !uploadRemote.startsWith('-')) {\n",
            "    let uploadIsFile = false;\n",
            "    try { uploadIsFile = fs.lstatSync(uploadLocal).isFile(); } catch (err) { uploadIsFile = false; }\n",
            "    const uploadBase = uploadLocal.replace(/\\/+$/, '').split('/').pop();\n",
            "    const uploadRemoteBase = uploadRemote.replace(/\\/+$/, '').split('/').pop();\n",
            "    if (uploadIsFile && uploadBase && uploadBase !== uploadRemoteBase) {\n",
            "      args[args.length - 1] = uploadRemote.replace(/\\/+$/, '') + '/' + uploadBase;\n",
            "    }\n",
            "  }\n",
            "}\n",
            "if (sandboxIndex >= 0 && args[sandboxIndex + 1] === 'exec') {\n",
            "  for (let i = args.length - 1; i >= 0; i--) {\n",
            "    if (args[i] === '--name' && i + 1 < args.length) { args[i + 1] = sandboxName; continue; }\n",
            "    if (args[i].startsWith('--name=')) { args[i] = '--name=' + sandboxName; continue; }\n",
            "    if (args[i] === '--policy') { args.splice(i, 2); continue; }\n",
            "    if (args[i].startsWith('--policy=')) { args.splice(i, 1); }\n",
            "  }\n",
            "}\n",
            "if (sandboxIndex >= 0 && args[sandboxIndex + 1] === 'create') {\n",
            "  let separator = args.indexOf('--', sandboxIndex + 2);\n",
            "  if (separator >= 0 && args[separator + 1] === 'true') {\n",
            "    args.splice(separator + 1, 1, 'sh', '-c', 'exec sleep 2147483647');\n",
            "    separator = args.indexOf('--', sandboxIndex + 2);\n",
            "  }\n",
            "  if (!args.includes('--detach')) {\n",
            "    if (separator >= 0) args.splice(separator, 0, '--detach');\n",
            "    else args.push('--detach');\n",
            "  }\n",
            "}\n",
            "const result = spawnSync('/opt/openshell/bin/openshell', args, { stdio: 'inherit' });\n",
            "process.exit(result.status ?? 1);\n",
            "TRACE_REPLAY_OPEN_SHELL_WRAPPER\n",
            "              chmod 755 /opt/openshell/bin/openshell-pinned\n",
        ]
    )
    # Install the real SSH client into the existing per-pod OpenShell CLI
    # volume. The base OpenClaw image is Debian 12 and already contains the
    # client's shared-library dependencies. Pin and verify the Debian package
    # so this run does not rely on a mutable image push or an unpinned package.
    ssh_install_script = """set -eu
tmp=/tmp/aharush-openssh-client
mkdir -p "$tmp/lists/partial" "$tmp/cache/archives/partial" "$tmp/pkg" "$tmp/root"
timeout 120s apt-get -o Dir::State::lists="$tmp/lists" -o Dir::Cache="$tmp/cache" -o APT::Get::List-Cleanup=0 update
(cd "$tmp/pkg" && timeout 60s apt-get -o Dir::State::lists="$tmp/lists" -o Dir::Cache="$tmp/cache" download 'openssh-client=1:9.2p1-2+deb12u10')
pkg=$(find "$tmp/pkg" -maxdepth 1 -type f -name 'openssh-client_*.deb' -print -quit)
test -n "$pkg"
printf '%s  %s\\n' '42c250b8b9110382488c53c066a960bc564ddac2cb9e449f47b6cdbb5fc1cb60' "$pkg" | sha256sum -c -
dpkg-deb -x "$pkg" "$tmp/root"
cp "$tmp/root/usr/bin/ssh" /opt/openshell/bin/ssh
chmod 755 /opt/openshell/bin/ssh
/opt/openshell/bin/ssh -V
"""
    if swe_command_map:
        adapter_path = Path(__file__).with_name("swe_ssh_adapter.cjs")
        adapter_source = adapter_path.read_text(encoding="utf-8")
        encoded_map = base64.b64encode(
            json.dumps(swe_command_map, sort_keys=True).encode()
        ).decode()
        adapter_source = adapter_source.replace("__SWE_MAP_BASE64__", encoded_map)
        ssh_install_script += (
            "mv /opt/openshell/bin/ssh /opt/openshell/bin/ssh-real\n"
            "cat > /opt/openshell/bin/ssh <<'TRACE_REPLAY_SWE_SSH_ADAPTER'\n"
            + adapter_source
            + "\nTRACE_REPLAY_SWE_SSH_ADAPTER\n"
            "chmod 755 /opt/openshell/bin/ssh\n"
        )
    init_containers = deployment["spec"]["template"]["spec"].setdefault(
        "initContainers", []
    )
    init_containers[:] = [
        item
        for item in init_containers
        if item.get("name")
        not in {
            "install-ssh-wrapper",
            "install-openssh-client",
            "aharush-install-openssh-client",
        }
    ]
    init_containers.append(
        {
            "name": "aharush-install-openssh-client",
            "image": EXPERIMENT_OPENCLAW_IMAGE,
            "command": ["/bin/sh", "-lc"],
            "args": [ssh_install_script],
            "volumeMounts": [{"mountPath": "/opt/openshell", "name": "openshell-cli"}],
        }
    )
    startup_changed = False
    if gateway_endpoint:
        endpoint_literal = json.dumps(gateway_endpoint)
        endpoint_cert_key = re.sub(r"[^A-Za-z0-9._-]", "_", gateway_endpoint)
        endpoint_cert_dir = (
            f"/home/node/.config/openshell/gateways/{endpoint_cert_key}/mtls"
        )
        alias_cert_dir = (
            f"/home/node/.config/openshell/gateways/{OPENSHELL_GATEWAY_NAME}/mtls"
        )
        endpoint_cert_marker = (
            "# trace-replay-openshell-endpoint-certs-v2-"
            + hashlib.sha256(gateway_endpoint.encode("utf-8")).hexdigest()[:10]
        )
    for container in deployment["spec"]["template"]["spec"].get("containers", []):
        if container.get("name") == "gateway":
            env = container.setdefault("env", [])
            path_env = next((item for item in env if item.get("name") == "PATH"), None)
            if path_env is None:
                env.append(
                    {
                        "name": "PATH",
                        "value": "/opt/openshell/bin:/usr/local/bin:/usr/bin:/bin",
                    }
                )
            else:
                path_env["value"] = "/opt/openshell/bin:/usr/local/bin:/usr/bin:/bin"
            workspace_env = next(
                (item for item in env if item.get("name") == "OPENSHELL_WORKSPACE"),
                None,
            )
            if workspace_env is None:
                env.append({"name": "OPENSHELL_WORKSPACE", "value": workspace})
            else:
                workspace_env["value"] = workspace
            if gateway_endpoint:
                gateway_endpoint_env = next(
                    (
                        item
                        for item in env
                        if item.get("name") == "OPENSHELL_GATEWAY_ENDPOINT"
                    ),
                    None,
                )
                if gateway_endpoint_env is None:
                    env.append(
                        {
                            "name": "OPENSHELL_GATEWAY_ENDPOINT",
                            "value": gateway_endpoint,
                        }
                    )
                else:
                    gateway_endpoint_env["value"] = gateway_endpoint
        if container.get("name") != "gateway":
            continue
        for index, arg in enumerate(container.get("args", [])):
            if not isinstance(arg, str) or "openshell" not in arg:
                continue
            updated_arg = arg
            if gateway_endpoint and "EP=" in updated_arg:
                updated_arg = re.sub(
                    r'EP=\\?"[^"\n]+\\?"',
                    f"EP={endpoint_literal}",
                    updated_arg,
                    count=1,
                )
            if (
                gateway_endpoint
                and endpoint_cert_marker not in updated_arg
                and "trace-replay-openshell-mtls-endpoint-dir-v1" not in updated_arg
            ):
                mtls_setup = "\n".join(
                    [
                        endpoint_cert_marker,
                        f'mkdir -p "{endpoint_cert_dir}"',
                        f'mkdir -p "{alias_cert_dir}"',
                        f'cp /openshell-mtls/ca.crt /openshell-mtls/tls.crt /openshell-mtls/tls.key "{endpoint_cert_dir}/"',
                        f'cp /openshell-mtls/ca.crt /openshell-mtls/tls.crt /openshell-mtls/tls.key "{alias_cert_dir}/"',
                        f'chmod 600 "{endpoint_cert_dir}/tls.key"',
                        f'chmod 600 "{alias_cert_dir}/tls.key"',
                    ]
                )
                # Older OpenShell-enabled agent deployments materialize a
                # gateway alias directly instead of assigning `EP` and using
                # `gateway add`.  Put a second copy of the mTLS bundle at the
                # CLI's URL-derived location in either form.
                ep_pattern = re.compile(r'(?m)^([ \t]*EP=\\?"[^"\n]+\\?"[ \t]*)$')
                if ep_pattern.search(updated_arg):
                    updated_arg, injected = ep_pattern.subn(
                        lambda match: match.group(1) + "\n" + mtls_setup,
                        updated_arg,
                        count=1,
                    )
                else:
                    alias_chmod = re.compile(
                        r"(?m)^([ \t]*chmod 600 /home/node/\.config/openshell/gateways/openshell/mtls/tls\.key[ \t]*)$"
                    )
                    updated_arg, injected = alias_chmod.subn(
                        lambda match: match.group(1) + "\n" + mtls_setup,
                        updated_arg,
                        count=1,
                    )
                if not injected:
                    raise RuntimeError(
                        "OpenClaw gateway command has neither an endpoint assignment nor the expected mTLS alias setup"
                    )
            if gateway_endpoint:
                # The plugin addresses the gateway by name (`--gateway <name>`),
                # and the CLI only builds an SSH proxy for a registered name.
                # Register this run's endpoint before OpenClaw starts so
                # workspace seeding (SSH upload) can resolve the gateway.
                registry_marker = (
                    "# trace-replay-openshell-gateway-registry-v1-"
                    + OPENSHELL_GATEWAY_NAME
                )
                if registry_marker not in updated_arg:
                    registry_line = " ".join(
                        [
                            "timeout 30s /opt/openshell/bin/openshell gateway add",
                            "--local",
                            f"--name {shlex.quote(OPENSHELL_GATEWAY_NAME)}",
                            shlex.quote(gateway_endpoint),
                            ">/dev/null 2>&1",
                            "|| /opt/openshell/bin/openshell gateway list 2>/dev/null",
                            f"| grep -q {shlex.quote(OPENSHELL_GATEWAY_NAME)}",
                        ]
                    )
                    updated_arg, injected_registry = re.subn(
                        r"(?m)^(exec )",
                        registry_marker + "\n" + registry_line + "\n" + r"\1",
                        updated_arg,
                        count=1,
                    )
                    if not injected_registry:
                        raise RuntimeError(
                            "OpenClaw gateway command has no exec line for gateway registration"
                        )
            startup_changed = startup_changed or updated_arg != arg
            container["args"][index] = updated_arg
            break
    for init_container in deployment["spec"]["template"]["spec"].get(
        "initContainers", []
    ):
        if init_container.get("name") != "init-config":
            continue
        args = init_container.setdefault("args", [""])
        if marker not in args[0]:
            args[0] += wrapper
            # The wrapper marker includes a fingerprint of the effective
            # driver config (including the shared PVC and subPath).  Report
            # this change so callers that reuse an existing Deployment roll
            # its pod before sending sandbox-create requests; otherwise the
            # Deployment template is updated but the old pod keeps using its
            # previous wrapper.
            startup_changed = True
        return startup_changed
    raise RuntimeError("base OpenClaw deployment has no init-config container")
