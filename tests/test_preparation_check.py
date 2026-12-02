"""One `oc exec` per SWE slot, instead of a failed trace Job later.

The check exists because the two halves of a SWE trace live in different
places: the audit boundary is a backend service, but the repository and the
python that runs it are inside the agent's OpenShell sandbox, which an adopted
agent brings along from whatever deployment created it.
"""

from types import SimpleNamespace

from scripts.experiment.preparation_check import (
    find_sandbox,
    swe_preparation_problems,
)

COMMIT = "0123456789abcdef"
IMAGE = "ghcr.io/acme/swe-task:1"


class FakeCluster:
    """Cluster stub: pods are given, exec returns the recorded HEAD."""

    def __init__(self, pods, head=COMMIT):
        self.pods = pods
        self.head = head
        self.calls = []

    def json(self, args):
        assert "pods" in args
        return {"items": self.pods}

    def run(self, args, *, input_text=None, check=True):
        self.calls.append(args)
        return self.head


def _pod(workspace="ws-1", image=IMAGE, name="ws-1--ws-1", phase="Running"):
    return {
        "metadata": {"name": name},
        "status": {"phase": phase},
        "spec": {
            "containers": [
                {
                    "name": "agent",
                    "image": image,
                    "volumeMounts": [{"name": "workspace", "subPath": workspace}],
                }
            ]
        },
    }


def _experiment(tasks=None, images=None):
    return SimpleNamespace(
        swe_tasks_by_agent=({0: {"base_commit": COMMIT}} if tasks is None else tasks),
        swe_task_images_by_agent=[IMAGE] if images is None else images,
    )


BINDINGS = [("agent-1", "ws-1", "node-a")]


def test_a_staged_agent_needs_nothing():
    cluster = FakeCluster([_pod()])

    assert swe_preparation_problems(cluster, _experiment(), BINDINGS, "shell") == []
    command = cluster.calls[0][-1]
    assert "/sandbox/.openshell/workspace rev-parse HEAD" in command


def test_a_workspace_without_the_trace_checkout_is_named():
    cluster = FakeCluster([_pod()], head="deadbeef")

    problems = swe_preparation_problems(cluster, _experiment(), BINDINGS, "shell")

    assert len(problems) == 1
    assert "agent-1" in problems[0]
    assert "ws-1 holds deadbeef" in problems[0]
    assert COMMIT in problems[0]


def test_an_empty_workspace_is_reported_as_no_checkout():
    cluster = FakeCluster([_pod()], head="")

    problems = swe_preparation_problems(cluster, _experiment(), BINDINGS, "shell")

    assert "holds no checkout" in problems[0]


def test_a_sandbox_with_another_image_is_reported_without_exec():
    cluster = FakeCluster([_pod(image="openclaw-openshell:latest")])

    problems = swe_preparation_problems(cluster, _experiment(), BINDINGS, "shell")

    assert "runs openclaw-openshell:latest" in problems[0]
    assert IMAGE in problems[0]
    assert not [call for call in cluster.calls if "exec" in call]


def test_a_workspace_without_a_running_sandbox_is_reported():
    cluster = FakeCluster([_pod(workspace="someone-else")])

    problems = swe_preparation_problems(cluster, _experiment(), BINDINGS, "shell")

    assert "no running OpenShell sandbox mounts workspace ws-1" in problems[0]


def test_workloads_that_need_nothing_cost_nothing():
    cluster = FakeCluster([_pod()])

    assert swe_preparation_problems(cluster, _experiment(tasks={}), BINDINGS, "shell") == []
    assert cluster.calls == []


def test_find_sandbox_skips_terminated_pods():
    cluster = FakeCluster([_pod(phase="Succeeded"), _pod(name="live")])

    found = find_sandbox(cluster.pods, "ws-1")

    assert found is not None
    assert found[0]["metadata"]["name"] == "live"


def test_reused_swe_scripts_match_only_when_the_trace_and_backend_match(tmp_path):
    import base64
    import json

    import pytest

    from scripts.experiment.preparation_check import _script_identity, verify_prepared_swe

    def launcher(key, endpoint):
        payload = base64.b64encode(json.dumps(
            {"session_id": "trace-a", "run_key": key}, separators=(",", ":")
        ).encode()).decode()
        return f"p=base64.b64decode('{payload}'); endpoint={endpoint!r}"

    expected_key = "a" * 32
    staged_key = "b" * 32
    script = tmp_path / "0000-000.py"
    script.write_text(launcher(expected_key, "http://backend"), encoding="utf-8")

    class Cluster:
        namespace = "agents"
        ready = "ready"
        observed = launcher(staged_key, "http://backend")

        def run(self, args, *, check=True):
            assert "exec" in args
            if "node" in args:
                return self.ready
            return json.dumps({script.name: _script_identity(self.observed)})

    cluster = Cluster()
    agent = SimpleNamespace(deployment="swe-agent", container="gateway")
    args = (cluster, "shell", "sandbox", "agent", agent, {"hash": [script.name]}, tmp_path)
    assert verify_prepared_swe(*args) == staged_key

    cluster.observed = launcher(staged_key, "http://wrong-backend")
    with pytest.raises(ValueError, match="launchers do not match"):
        verify_prepared_swe(*args)

    cluster.ready = ""
    with pytest.raises(ValueError, match="command map"):
        verify_prepared_swe(*args)
