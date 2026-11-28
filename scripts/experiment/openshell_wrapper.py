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
from .templating import render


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
        network_policies.append(
            render(
                "openshell_network_policy.yaml",
                name=policy_name,
                host=parsed.hostname,
                port=port,
                tls_line=tls_line,
            )
        )
    policy_yaml = ""
    if network_policies:
        policy_yaml = render(
            "openshell_policy.yaml",
            network_policies="".join(network_policies),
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
    wrapper = render(
        "openshell_wrapper.js",
        marker=marker,
        sandbox_image=json.dumps(sandbox_image),
        sandbox_cpu=json.dumps(sandbox_cpu_limit),
        driver_config=json.dumps(driver_config_json),
        policy_injection=policy_injection,
    )
    # Install the real SSH client into the existing per-pod OpenShell CLI
    # volume. The base OpenClaw image is Debian 12 and already contains the
    # client's shared-library dependencies. Pin and verify the Debian package
    # so this run does not rely on a mutable image push or an unpinned package.
    ssh_install_script = render("openshell_ssh_install.sh")
    if swe_command_map:
        # The adapter ships next to the scripts package, not inside
        # scripts/experiment; resolving it from this module's parent keeps SWE
        # runs from failing on a path that never contained the file.
        adapter_path = Path(__file__).resolve().parents[1] / "swe_ssh_adapter.cjs"
        if not adapter_path.is_file():
            raise RuntimeError(f"SWE SSH adapter is missing: {adapter_path}")
        adapter_source = adapter_path.read_text(encoding="utf-8")
        encoded_map = base64.b64encode(
            json.dumps(swe_command_map, sort_keys=True).encode()
        ).decode()
        adapter_source = adapter_source.replace("__SWE_MAP_BASE64__", encoded_map)
        ssh_install_script += render(
            "openshell_swe_ssh_adapter.sh", adapter=adapter_source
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
