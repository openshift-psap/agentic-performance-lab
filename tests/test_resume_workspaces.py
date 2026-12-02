"""A resumed fleet keeps the workspace storage that fleet already has.

The run-scoped shared claim is named after the run hash, so it can be resolved
from the cluster; per-node block claims cannot, and must be named.  Getting
this wrong silently lands the new agents on a different volume than the ones
that were already running, which the experiment cannot detect afterwards.
"""

import argparse
import json
from pathlib import Path

import pytest

from experiment import config, storage_provisioning
from experiment.run_state import RunIdentity, Targets


class _Cluster:
    node = "node-a"

    def __init__(self, claims: dict[str, dict] | None = None) -> None:
        self.claims = claims or {}
        self.applied: list[dict] = []

    def run(self, args, *, input_text=None, check=True):
        if "get" in args and "pvc" in args:
            name = args[args.index("pvc") + 1]
            if name not in self.claims:
                return ""
            if "-o" in args:
                return json.dumps(self.claims[name])
            return f"persistentvolumeclaim/{name}"
        return ""

    def apply_json_in(self, namespace: str, value: dict) -> None:
        self.applied.append(value)

    def delete_owned(self, namespace: str, kind: str, name: str) -> None:
        return None


def _claim(access_mode: str = "ReadWriteMany") -> dict:
    return {
        "metadata": {
            "labels": {
                "managed-by": "trace-replay-experiment",
                "component": "openshell-shared-workspace",
                "openshell.ai/sandbox-attachable": "true",
            }
        },
        "spec": {
            "accessModes": [access_mode],
            "storageClassName": "cephfs-fast",
        },
    }


def _args(**overrides: object) -> argparse.Namespace:
    base: dict[str, object] = {
        "agents": 2,
        "reuse_existing_agent_prefix": "acme-run-1234abcd-openclaw",
        "reuse_existing_workspace_prefix": "acme-1234abc",
        "workspace_pvc": None,
        "workspace_pvcs": {},
        "workspace_access_mode": "ReadWriteMany",
        "openshell_namespace": "openshell-test",
        "workspace_storage_class": "cephfs-fast",
        "allow_shared_workspace_pvc": True,
        "resolve_existing_workspaces": True,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def _identity() -> RunIdentity:
    return RunIdentity(
        run_hash="1234abcd",
        run_stem="mixed-warm",
        backend_run_id="mixed-warm-1234abcd",
        auxiliary_job_node="node-a",
    )


def _provision(cluster: _Cluster, args: argparse.Namespace, monkeypatch):
    monkeypatch.setattr(storage_provisioning, "RESOURCE_PREFIX", "acme")
    targets = Targets(nodes=("node-a",), workspace_pvcs={})
    return storage_provisioning.provision_storage(
        args, cluster, targets, _identity(), {"node-a": [1, 2]}
    )


def _pvc_applied(cluster: _Cluster) -> list[dict]:
    return [item for item in cluster.applied if item["kind"] == "PersistentVolumeClaim"]


def test_resume_accepts_a_shared_readwritemany_workspace():
    args = config.parse_args(
        [
            "--out",
            "/tmp/mixed-warm",
            "--corpus",
            "/tmp/corpus.json",
            "--nodes",
            "node-a",
            "--plan",
            "--resume-existing-run",
            "--reuse-existing-agent-prefix",
            "acme-run-1234abcd-openclaw",
            "--reuse-existing-workspace-prefix",
            "acme-1234abc",
            "--resume-preferred-node",
            "node-a",
            "--workspace-access-mode",
            "ReadWriteMany",
        ]
    )

    assert args.resolve_existing_workspaces


def _resume_argv(**overrides: str) -> list[str]:
    values = {
        "--out": "/tmp/mixed-warm",
        "--corpus": "/tmp/corpus.json",
        "--nodes": "node-a",
    }
    values.update(overrides)
    argv = [
        "--plan",
        "--resume-existing-run",
        "--workspace-access-mode",
        "ReadWriteMany",
    ]
    for flag, value in values.items():
        argv.extend([flag, value])
    return argv


def test_resume_derives_its_fleet_names_from_the_run_directory(monkeypatch):
    monkeypatch.setattr(config, "RESOURCE_PREFIX", "acme")
    monkeypatch.setattr(config, "STRICT_OWNERSHIP", False)

    args = config.parse_args(_resume_argv())

    run_hash = config.run_hash_for(args.out)
    assert args.reuse_existing_agent_prefix == f"acme-mixed-warm-{run_hash}-openclaw"
    assert args.reuse_existing_workspace_prefix == f"replay-{run_hash}"
    assert args.resume_preferred_node == "node-a"
    assert args.derived_resume_prefixes


def test_resume_refuses_unapplied_sidecar_pacing(monkeypatch):
    monkeypatch.setattr(config, "STRICT_OWNERSHIP", False)
    monkeypatch.setenv("TRACE_REPLAY_MOCK_TOPOLOGY", "sidecar")
    argv = _resume_argv() + ["--skip-resume-agent-reconcile", "--simulated-ttft", "85", "--simulated-itl", "5"]
    with pytest.raises(config.ConfigError, match="requires agent reconciliation"):
        config.parse_args(argv)


def test_explicit_prefixes_win_over_the_derived_ones():
    args = config.parse_args(
        _resume_argv(
            **{
                "--reuse-existing-agent-prefix": "acme-other-1234abcd-openclaw",
                "--reuse-existing-workspace-prefix": "acme-1234abc",
            }
        )
    )

    assert args.reuse_existing_agent_prefix == "acme-other-1234abcd-openclaw"
    assert args.reuse_existing_workspace_prefix == "acme-1234abc"
    assert not args.derived_resume_prefixes


def test_resume_on_several_nodes_still_names_the_placement_node():
    with pytest.raises(config.ConfigError, match="resume-preferred-node"):
        config.parse_args(_resume_argv(**{"--nodes": "node-a,node-b"}))


class _ResumeCluster:
    namespace = "run-ns"

    def json(self, args):
        return {"items": []}


def test_resume_without_a_recorded_fleet_refuses_to_deploy_one():
    from experiment.fleet_deployment import resume_layout

    args = argparse.Namespace(
        resume_existing_run=True,
        out=Path("/tmp/mixed-warm"),
        agents=2,
        target_nodes=("node-a",),
        reuse_existing_agent_prefix="acme-mixed-warm-1234abcd-openclaw",
        resume_preferred_node="node-a",
        derived_resume_prefixes=True,
        cluster_retry_timeout=0,
        cluster_retry_interval=0.01,
    )
    experiment = argparse.Namespace(swe_tasks_by_agent={})

    with pytest.raises(RuntimeError, match="no owned fleet recorded"):
        resume_layout(args, _ResumeCluster(), experiment)


def test_resume_names_the_per_node_claims_it_reuses():
    with pytest.raises(config.ConfigError, match="workspace-pvcs"):
        config.parse_args(
            [
                "--out",
                "/tmp/mixed-warm",
                "--corpus",
                "/tmp/corpus.json",
                "--nodes",
                "node-a",
                "--plan",
                "--resume-existing-run",
                "--reuse-existing-agent-prefix",
                "acme-run-1234abcd-openclaw",
                "--reuse-existing-workspace-prefix",
                "acme-1234abc",
                "--resume-preferred-node",
                "node-a",
                "--workspace-access-mode",
                "ReadWriteOnce",
            ]
        )


def test_resume_reuses_the_run_scoped_claim_the_cluster_holds(monkeypatch):
    name = "acme-openshell-workspaces-1234abcd"
    cluster = _Cluster({name: _claim()})

    storage = _provision(cluster, _args(), monkeypatch)

    assert storage.pvcs_by_node == {"node-a": name}
    assert _pvc_applied(cluster) == []


def test_resume_without_a_run_scoped_claim_stays_gateway_managed(monkeypatch):
    cluster = _Cluster()

    storage = _provision(cluster, _args(), monkeypatch)

    assert storage.pvcs_by_node == {}
    assert cluster.applied == []
