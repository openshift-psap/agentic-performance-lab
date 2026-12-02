import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from experiment import sandbox_manager
from run_experiment import verify_appworld_data


class _MissingPvcCluster:
    def __init__(self):
        self.run_calls = []

    def run(self, args, **_kwargs):
        self.run_calls.append(args)
        return ""

    def delete_owned(self, *_args, **_kwargs):
        raise AssertionError("nothing should be deleted for a missing PVC")


def test_verify_appworld_data_requires_the_configured_pvc():
    cluster = _MissingPvcCluster()

    with pytest.raises(RuntimeError, match="customer-appworld-data.*missing"):
        verify_appworld_data(cluster, "trace-replay", "node-a", "customer-appworld-data")

    assert cluster.run_calls == [["-n", "trace-replay", "get", "pvc", "customer-appworld-data"]]


class _BackendCluster:
    """A cluster whose AppWorld backend pod already holds a data claim."""

    def __init__(self, pod="", claim="", present=""):
        self.pod = pod
        self.claim = claim
        self.present = present
        self.run_calls = []
        self.json_calls = []

    def run(self, args, **_kwargs):
        self.run_calls.append(args)
        if "exec" in args:
            return self.present
        if "pod" in args and any("jsonpath" in arg for arg in args):
            return self.pod
        return ""

    def json(self, args):
        self.json_calls.append(args)
        if "pod" in args:
            return {
                "spec": {
                    "volumes": [
                        {"name": "task-map"},
                        {
                            "name": "appworld-data",
                            "persistentVolumeClaim": {"claimName": self.claim},
                        },
                    ]
                }
            }
        return {}


def test_an_explicit_claim_overrides_whatever_the_backend_mounts():
    cluster = _BackendCluster(pod="backend-1", claim="ignored-claim")

    claim = sandbox_manager.resolve_appworld_data_claim(
        cluster, "ns", "customer-appworld-data"
    )

    assert claim == "customer-appworld-data"
    assert cluster.run_calls == []


def test_the_running_backend_names_the_claim_to_reuse():
    cluster = _BackendCluster(pod="backend-1", claim="acme-appworld-data")

    claim = sandbox_manager.resolve_appworld_data_claim(cluster, "ns", None)

    assert claim == "acme-appworld-data"


def test_the_default_claim_carries_the_run_prefix(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(sandbox_manager, "RESOURCE_PREFIX", "acme")
    cluster = _BackendCluster()

    claim = sandbox_manager.resolve_appworld_data_claim(cluster, "ns", None)

    assert claim == "acme-appworld-data"


def test_a_populated_claim_on_the_running_backend_needs_no_staging():
    cluster = _BackendCluster(
        pod="backend-1", claim="acme-appworld-data", present="PRESENT"
    )

    assert sandbox_manager.appworld_data_ready(cluster, "ns", "acme-appworld-data")


def test_a_backend_mounting_another_claim_is_not_evidence_for_this_one():
    cluster = _BackendCluster(
        pod="backend-1", claim="other-claim", present="PRESENT"
    )

    assert not sandbox_manager.appworld_data_ready(
        cluster, "ns", "acme-appworld-data"
    )


def test_a_missing_backend_cannot_vouch_for_a_claim():
    assert not sandbox_manager.appworld_data_ready(
        _BackendCluster(), "ns", "acme-appworld-data"
    )
