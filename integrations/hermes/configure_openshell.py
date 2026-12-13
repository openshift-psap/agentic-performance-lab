"""Register the run-scoped OpenShell gateway for the Hermes container."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

OPEN_SHELL_CLI = Path(os.environ.get("OPENSHELL_CLI", "/opt/openshell/bin/openshell"))
CERTIFICATE_SOURCE = Path(os.environ.get("OPENSHELL_MTLS_DIR", "/openshell-mtls"))
HOME_DIRECTORY = Path(os.environ.get("HOME", "/opt/data"))
GATEWAY_ALIAS = "openshell"


def _certificate_directories(endpoint: str) -> tuple[Path, Path]:
    endpoint_key = re.sub(r"[^A-Za-z0-9._-]", "_", endpoint)
    config_root = HOME_DIRECTORY / ".config/openshell/gateways"
    return (
        config_root / endpoint_key / "mtls",
        config_root / GATEWAY_ALIAS / "mtls",
    )


def _install_certificates(endpoint: str) -> None:
    certificate_names = ("ca.crt", "tls.crt", "tls.key")
    for directory in _certificate_directories(endpoint):
        directory.mkdir(parents=True, exist_ok=True)
        for certificate_name in certificate_names:
            source = CERTIFICATE_SOURCE / certificate_name
            if not source.is_file():
                raise RuntimeError(f"OpenShell client Secret is missing {certificate_name}")
            destination = directory / certificate_name
            shutil.copyfile(source, destination)
            os.chmod(destination, 0o600 if certificate_name == "tls.key" else 0o640)
        os.chmod(directory, 0o700)


def _ensure_workspace() -> None:
    workspace = os.environ.get("OPENSHELL_WORKSPACE", "").strip()
    if not workspace:
        raise RuntimeError("OPENSHELL_WORKSPACE is required")
    command = [str(OPEN_SHELL_CLI), "workspace", "get", workspace]
    result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=30)
    if result.returncode == 0:
        return
    diagnostic = f"{result.stderr}\n{result.stdout}".lower()
    if not any(phrase in diagnostic for phrase in ("not found", "does not exist")):
        raise RuntimeError(
            "OpenShell workspace check failed: "
            + (diagnostic.strip().replace("\n", " ")[:300] or "no CLI diagnostic")
        )
    create = subprocess.run(
        [str(OPEN_SHELL_CLI), "workspace", "create", "--name", workspace],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if create.returncode != 0:
        diagnostic = (create.stderr or create.stdout).strip().replace("\n", " ")[:300]
        raise RuntimeError(
            "OpenShell workspace creation failed: "
            + (diagnostic or "no CLI diagnostic")
        )


def main() -> int:
    endpoint = os.environ.get("OPENSHELL_GATEWAY_ENDPOINT", "").strip()
    if not endpoint:
        print("OPENSHELL_GATEWAY_ENDPOINT is required", file=sys.stderr)
        return 1
    try:
        _install_certificates(endpoint)
        _ensure_workspace()
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    result = subprocess.run(
        [
            str(OPEN_SHELL_CLI),
            "gateway",
            "add",
            endpoint,
            "--local",
            "--name",
            GATEWAY_ALIAS,
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=45,
    )
    if result.returncode != 0:
        diagnostic = (result.stderr or result.stdout).strip().replace("\n", " ")[:300]
        print(
            "OpenShell gateway registration failed: "
            + (diagnostic or "no CLI diagnostic"),
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
