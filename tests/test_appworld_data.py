import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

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
