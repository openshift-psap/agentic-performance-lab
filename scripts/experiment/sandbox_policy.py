"""Check backend reachability without changing an existing sandbox policy."""

from __future__ import annotations

from .kubernetes import Cluster


def probe_backend(
    cluster: Cluster,
    agent_namespace: str,
    agent_deployment: str,
    workspace: str,
    endpoint: str,
) -> str:
    """Call one backend's health endpoint from inside the sandbox.

    Empty string means the sandbox reached it; anything else is the error the
    sandbox reported.  This runs with the interpreter the tool scripts use, so
    it fails exactly where they would.
    """
    code = (
        "import urllib.request;"
        f"urllib.request.urlopen({endpoint + '/health'!r}, timeout=10).read();"
        "print('reachable')"
    )
    output = cluster.run(
        [
            "-n",
            agent_namespace,
            "exec",
            f"deployment/{agent_deployment}",
            "--",
            "openshell",
            "sandbox",
            "exec",
            "-n",
            workspace,
            "--",
            "python3",
            "-c",
            code,
        ],
        check=False,
    ).strip()
    if output == "reachable":
        return ""
    return output or "the sandbox did not answer the probe"
