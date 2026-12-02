from types import SimpleNamespace

import pytest

from scripts.experiment import attached_swe_prepare as prepare
from scripts.experiment.attach import AttachError


class Cluster:
    namespace = "agents"
    nodes = ("node-a",)

    def __init__(self):
        self.dirty = True
        self.calls = []
        self.owner = "trace-replay-experiment"
        self.node = "node-a"

    def json(self, args):
        if "deployment" in args:
            return {
                "metadata": {"labels": {"managed-by": self.owner}},
                "spec": {
                    "template": {
                        "spec": {
                            "containers": [
                                {
                                    "name": "gateway",
                                    "env": [
                                        {
                                            "name": "OPENSHELL_FLEET_WORKSPACE",
                                            "value": f"{prepare.RESOURCE_PREFIX}-workspace",
                                        }
                                    ],
                                }
                            ]
                        }
                    }
                },
            }
        if "pods" in args:
            return {
                "items": [
                    {
                        "metadata": {"name": f"{prepare.RESOURCE_PREFIX}-sandbox"},
                        "status": {"phase": "Running"},
                        "spec": {
                            "nodeName": self.node,
                            "containers": [
                                {
                                    "name": "agent",
                                    "image": "task-image",
                                    "volumeMounts": [
                                        {
                                            "subPath": f"{prepare.RESOURCE_PREFIX}-workspace"
                                        }
                                    ],
                                }
                            ],
                        },
                    }
                ]
            }
        raise AssertionError(args)

    def run(self, args, **kwargs):
        self.calls.append(args)
        if "rev-parse" in args:
            return "commit"
        if "status" in args:
            return " M changed.py" if self.dirty else ""
        if "reset" in args:
            self.dirty = False
        return ""


def inputs(tmp_path):
    prefix = prepare.RESOURCE_PREFIX
    agent = SimpleNamespace(
        name="one",
        deployment=f"{prefix}-agent",
        workspace=f"{prefix}-workspace",
        container="gateway",
        node="node-a",
    )
    experiment = SimpleNamespace(
        swe_tasks_by_agent={0: {"base_commit": "commit"}},
        swe_task_images_by_agent=["task-image"],
        swe_command_maps_by_agent=[{}],
        swe_script_dirs_by_agent={0: tmp_path},
    )
    return agent, experiment


def test_dirty_workspace_is_backed_up_before_reset(monkeypatch, tmp_path):
    cluster = Cluster()
    agent, experiment = inputs(tmp_path)
    monkeypatch.setattr(prepare, "verify_prepared_swe", lambda *a, **kw: "key")

    def backup(*args):
        assert not any("reset" in call for call in cluster.calls)
        return tmp_path / "backup.tar.gz"

    monkeypatch.setattr(prepare, "_backup_workspace", backup)
    prepare.initialize_attached_swe(cluster, experiment, [agent], "shell", tmp_path)
    assert any("reset" in call for call in cluster.calls)
    assert any("clean" in call for call in cluster.calls)


@pytest.mark.parametrize("problem", ["owner", "node", "image", "mapping", "backup"])
def test_unsafe_preparation_never_resets(monkeypatch, tmp_path, problem):
    cluster = Cluster()
    agent, experiment = inputs(tmp_path)
    if problem == "owner":
        cluster.owner = "someone-else"
    if problem == "node":
        cluster.node = "node-b"
    if problem == "image":
        experiment.swe_task_images_by_agent = ["different-image"]

    def verify(*args, **kwargs):
        if problem == "mapping":
            raise ValueError("wrong mapping")
        return "key"

    def backup(*args):
        if problem == "backup":
            raise RuntimeError("backup failed")
        return tmp_path / "backup.tar.gz"

    monkeypatch.setattr(prepare, "verify_prepared_swe", verify)
    monkeypatch.setattr(prepare, "_backup_workspace", backup)
    with pytest.raises((AttachError, RuntimeError)):
        prepare.initialize_attached_swe(cluster, experiment, [agent], "shell", tmp_path)
    assert not any("reset" in call or "clean" in call for call in cluster.calls)


def test_clean_compatible_workspace_needs_no_backup_or_reset(monkeypatch, tmp_path):
    cluster = Cluster()
    cluster.dirty = False
    agent, experiment = inputs(tmp_path)
    monkeypatch.setattr(prepare, "verify_prepared_swe", lambda *a, **kw: "key")
    monkeypatch.setattr(
        prepare, "_backup_workspace", lambda *args: pytest.fail("unexpected backup")
    )
    prepare.initialize_attached_swe(cluster, experiment, [agent], "shell", tmp_path)
    assert not any("reset" in call or "clean" in call for call in cluster.calls)


def test_workspace_backup_is_private_and_failed_archives_are_removed(monkeypatch, tmp_path):
    cluster = SimpleNamespace(env={})

    def stream_backup(*args, stdout, **kwargs):
        stdout.write(b"backup-data")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(prepare.subprocess, "run", stream_backup)
    backup = prepare._backup_workspace(cluster, "shell", "owned-pod", "agent", tmp_path)
    assert backup.read_bytes() == b"backup-data"
    assert backup.stat().st_mode & 0o777 == 0o600

    def failed_backup(*args, stdout, **kwargs):
        stdout.write(b"incomplete")
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(prepare.subprocess, "run", failed_backup)
    with pytest.raises(RuntimeError, match="back up"):
        prepare._backup_workspace(cluster, "shell", "owned-pod", "agent", tmp_path)
    assert list(backup.parent.iterdir()) == [backup]
