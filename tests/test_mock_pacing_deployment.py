import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from experiment.agent_manager import ensure_mock_llm_config
from experiment.agent_patches import install_local_mock_sidecar
from experiment.run_reporting import write_experiment_json
from trace_replay_sim.mock_plan import mock_plan


class FakeCluster:
    namespace = "benchmark"
    node = "node-a"

    def __init__(self):
        self.applied = []
        self.configmaps = []

    def upsert_owned_configmap(self, namespace, value):
        self.configmaps.append(value)

    def json(self, args):
        if "configmaps" in args:
            return {"items": copy.deepcopy(self.configmaps)}
        return {
            "metadata": {"name": "base"},
            "spec": {"selector": {"matchLabels": {}}, "template": {
                "metadata": {}, "spec": {"containers": [{
                    "name": "mock-llm", "env": [{"name": "REPLAY_TIMING", "value": "instant"}],
                }]}
            }},
        }

    def apply_json_in_with_retry(self, namespace, value):
        self.applied.append(copy.deepcopy(value))

    def wait_rollout_in(self, namespace, name):
        pass


@pytest.mark.parametrize("topology,count", [("shared", 1), ("per_agent", 2)])
def test_external_simulators_receive_pacing_overrides(tmp_path, topology, count):
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps({"sessions": [{"session_id": "one", "turns": []}]}))
    cluster = FakeCluster()
    ensure_mock_llm_config(cluster, corpus, "benchmark", "run-12345678", 2, topology,
                           simulated_ttft_ms=0, simulated_itl_ms=5)
    deployments = [item for item in cluster.applied if "template" in item.get("spec", {})]
    assert len(deployments) == count
    for deployment in deployments:
        container = deployment["spec"]["template"]["spec"]["containers"][0]
        env = {item["name"]: item["value"] for item in container["env"]}
        assert env["REPLAY_TIMING"] == "humaneval-vllm-c1"
        assert env["SIMULATED_TIMING_OVERRIDE"] == "1"
        assert env["SIMULATED_TTFT_MS"] == "0"
        assert env["SIMULATED_ITL_MS"] == "5"


def test_sidecar_receives_the_same_pacing():
    cluster = FakeCluster()
    cluster.configmaps = [{"metadata": {"name": "run-corpus-000"}}]
    deployment = {"spec": {"template": {"spec": {"containers": [], "volumes": []}}}}
    plan = mock_plan("sidecar", "benchmark", "run", 1)
    assert install_local_mock_sidecar(deployment, cluster=cluster, mock=plan,
                                      simulated_ttft_ms=0, simulated_itl_ms=5)
    container = deployment["spec"]["template"]["spec"]["containers"][0]
    env = {item["name"]: item["value"] for item in container["env"]}
    assert env["SIMULATED_TTFT_MS"] == "0"
    assert env["SIMULATED_ITL_MS"] == "5"
    assert env["REPLAY_TIMING"] == "humaneval-vllm-c1"


def test_omitted_pacing_preserves_existing_external_simulator_settings(tmp_path):
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps({"sessions": [{"session_id": "one", "turns": []}]}))
    cluster = FakeCluster()
    ensure_mock_llm_config(cluster, corpus, "benchmark", "run-12345678", 1, "shared")
    deployment = next(item for item in cluster.applied if "template" in item.get("spec", {}))
    env = {item["name"]: item["value"] for item in deployment["spec"]["template"]["spec"]["containers"][0]["env"]}
    assert env["REPLAY_TIMING"] == "instant"
    assert "SIMULATED_TIMING_OVERRIDE" not in env


def test_run_manifest_records_requested_pacing(tmp_path):
    args = SimpleNamespace(out=tmp_path, agents=1, target_nodes=["node-a"],
                           allow_cross_node=False, tool_cpu_ids=[], tool_cgroup_quota=None,
                           simulated_ttft=85, simulated_itl=0)
    fleet = SimpleNamespace(warm_pool_size=1, attached=[], mock=mock_plan("shared", "benchmark", "run", 1))
    write_experiment_json(args, SimpleNamespace(queue=[{}]), fleet, ["node-a"])
    report = json.loads((tmp_path / "experiment.json").read_text())
    assert report["model_pacing"] == {"simulator_topology": "shared", "requested_ttft_ms": 85,
                                      "requested_itl_ms": 0, "source": "explicit_override"}
