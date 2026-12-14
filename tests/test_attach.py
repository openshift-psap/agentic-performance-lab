import json
import base64
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import run_experiment  # noqa: F401
from experiment import attach
from experiment.config import ConfigError, parse_args
from experiment.scheduler import _attached_fleet


def _manifest(tmp_path: Path, **overrides) -> Path:
    agent = {
        "deployment": "my-agent",
        "model": "openclaw/perf_agent",
        "token": "change-me-gateway-token",
        "workspace": "my-workspace",
        "model_endpoint": {
            "configmap": "my-agent-config",
            "key": "openclaw.json",
            "path": "models.providers.*.baseUrl",
            "live_file": "/home/node/.openclaw/openclaw.json",
        },
    }
    agent.update(overrides)
    path = tmp_path / "agent.json"
    path.write_text(
        json.dumps({"schema": attach.SCHEMA, "agents": [agent]}), encoding="utf-8"
    )
    return path


class FakeCluster:
    """Cluster stub that keeps ConfigMaps in memory."""

    def __init__(self, namespace: str = "ns", nodes: tuple[str, ...] = ("node-a",)):
        self.namespace = namespace
        self.nodes = nodes
        self.configmaps: dict[str, dict] = {}
        self.services: set[str] = set()
        self.pods: list[dict] = []
        self.calls: list[list[str]] = []
        self.restarts = 0

    def json(self, args: list[str]) -> dict:
        self.calls.append(args)
        if "configmap" in args:
            return json.loads(
                json.dumps(self.configmaps[args[args.index("configmap") + 1]])
            )
        if "deployment" in args:
            return {
                "metadata": {"labels": {"managed-by": "trace-replay-experiment"}},
                "spec": {"template": {"spec": {"volumes": [
                    {"configMap": {"name": f"{args[-1]}-config"}},
                ]}}},
            }
        if "pods" in args:
            return {"items": self.pods}
        return {"metadata": {"name": args[-1]}}

    def run(
        self, args: list[str], *, input_text: str | None = None, check: bool = True
    ) -> str:
        self.calls.append(args)
        if "patch" in args:
            name = args[args.index("configmap") + 1]
            payload = json.loads(input_text)
            self.configmaps[name].setdefault("data", {}).update(payload["data"])
            return ""
        if "rollout" in args and "restart" in args:
            self.restarts += 1
            return ""
        if "exec" in args:
            deployment = args[args.index("exec") + 1].split("/", 1)[1]
            return self.configmaps[f"{deployment}-config"]["data"]["openclaw.json"]
        if "service" in args:
            return "svc" if args[-1] in self.services else ""
        if "deployment" in args:
            return f"deployment/{args[-1]}"
        return ""

    def wait_rollout_in(self, namespace: str, deployment: str) -> None:
        self.calls.append(["wait", deployment])


def _cluster_with_config(
    tmp_path: Path, mock_url: str = "http://old:8080/v1"
) -> tuple[FakeCluster, str]:
    cluster = FakeCluster()
    agent = attach.load_attached_agents(_manifest(tmp_path))[0]
    config = {
        "models": {
            "providers": {
                "first": {"baseUrl": mock_url},
                "second": {"baseUrl": mock_url},
            }
        }
    }
    original = json.dumps(config, indent=2)
    cluster.configmaps[attach._require_endpoint(agent).configmap] = {
        "metadata": {"name": attach._require_endpoint(agent).configmap,
                     "labels": {"managed-by": "trace-replay-experiment"}},
        "data": {attach._require_endpoint(agent).key: original},
    }
    cluster.services.add(agent.service)
    return cluster, original


def test_manifest_parses_agent_and_defaults(tmp_path):
    agent = attach.load_attached_agents(_manifest(tmp_path))[0]
    assert agent.name == "my-agent"
    assert agent.service == "my-agent"
    assert agent.port == 18790
    assert agent.rebind == "none"
    assert agent.pod_selector == "app=my-agent"
    assert agent.container == "gateway"
    assert agent.jaeger_service == "openclaw-gateway-shell"
    assert agent.telemetry_file is None
    assert agent.driver_url("ns") == "http://my-agent.ns.svc.cluster.local:18790"


def test_manifest_accepts_absolute_agent_telemetry_path(tmp_path):
    agent = attach.load_attached_agents(
        _manifest(tmp_path, harness="hermes", telemetry_file="/var/lib/hermes/events.jsonl")
    )[0]

    assert agent.telemetry_file == "/var/lib/hermes/events.jsonl"


@pytest.mark.parametrize(
    "telemetry_file",
    ["events.jsonl", "", 42, "/var/lib/../events.jsonl", "/var/lib/\x00events.jsonl"],
)
def test_manifest_rejects_invalid_agent_telemetry_path(tmp_path, telemetry_file):
    with pytest.raises(attach.AttachError, match="telemetry_file"):
        attach.load_attached_agents(_manifest(tmp_path, telemetry_file=telemetry_file))


@pytest.mark.parametrize("field", ["deployment"])
def test_manifest_requires_connection_fields(tmp_path, field):
    path = _manifest(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["agents"][0].pop(field)
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(attach.AttachError, match=field):
        attach.load_attached_agents(path)


def test_hermes_defaults_come_from_its_adapter(tmp_path):
    path = _manifest(tmp_path, harness="hermes")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["agents"][0].pop("model")
    path.write_text(json.dumps(payload), encoding="utf-8")

    agent = attach.load_attached_agents(path)[0]

    assert agent.harness == "hermes"
    assert agent.model == "hermes-agent"
    assert agent.port == 8642


def test_hermes_requires_api_server_key_source():
    with pytest.raises(attach.AttachError, match="API_SERVER_KEY"):
        attach.parse_attached_agents([{"deployment": "agent", "harness": "hermes"}])


def test_hermes_accepts_api_server_key_secret_reference():
    [agent] = attach.parse_attached_agents(
        [
            {
                "deployment": "agent",
                "harness": "hermes",
                "token_secret": {"name": "hermes-auth", "key": "api-server-key"},
            }
        ]
    )

    assert agent.token_secret == attach.TokenSecret("hermes-auth", "api-server-key")


def test_manifest_rejects_unknown_harness(tmp_path):
    with pytest.raises(attach.AttachError, match="unsupported harness"):
        attach.load_attached_agents(_manifest(tmp_path, harness="unknown-agent"))


def test_manifest_rejects_rebind_without_endpoint(tmp_path):
    path = _manifest(tmp_path, rebind="restore")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["agents"][0].pop("model_endpoint")
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(attach.AttachError, match="without model_endpoint"):
        attach.load_attached_agents(path)


def test_manifest_rejects_duplicate_deployments(tmp_path):
    path = _manifest(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["agents"].append(dict(payload["agents"][0], name="second"))
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(attach.AttachError, match="repeats a deployment"):
        attach.load_attached_agents(path)


def test_manifest_rejects_unsupported_path(tmp_path):
    path = _manifest(
        tmp_path,
        model_endpoint={
            "configmap": "cm",
            "live_file": "/f",
            "path": "models..baseUrl",
        },
    )
    with pytest.raises(attach.AttachError, match="unsupported model_endpoint.path"):
        attach.load_attached_agents(path)


def test_json_path_updates_every_provider():
    document = {
        "models": {"providers": {"a": {"baseUrl": "one"}, "b": {"baseUrl": "two"}}}
    }
    assert attach._set_json_path(document, "models.providers.*.baseUrl", "mock") == 2
    assert attach._get_json_path(document, "models.providers.*.baseUrl") == [
        "mock",
        "mock",
    ]


def test_json_path_missing_raises():
    with pytest.raises(attach.AttachError, match="does not exist"):
        attach._set_json_path({"models": {}}, "models.providers.*.baseUrl", "mock")


def test_rebind_and_restore_round_trip(tmp_path):
    cluster, original = _cluster_with_config(tmp_path)
    agent = attach.load_attached_agents(_manifest(tmp_path, rebind="restore"))[0]
    previous = attach.rebind_model_endpoint(cluster, agent, "http://mock:8080/v1")
    assert previous == original
    assert cluster.configmaps["my-agent-config"]["data"]["openclaw.json"] != original
    assert attach.live_base_urls(cluster, agent) == ["http://mock:8080/v1"] * 2
    assert cluster.restarts == 1
    attach.restore_model_endpoint(cluster, agent, previous)
    assert cluster.configmaps["my-agent-config"]["data"]["openclaw.json"] == original
    assert cluster.restarts == 2


def test_live_base_urls_accepts_hermes_yaml_config(tmp_path):
    expected_base_url = "http://mock:8080/v1"
    agent = attach.load_attached_agents(
        _manifest(
            tmp_path,
            harness="hermes",
            model_endpoint={
                "configmap": "my-agent-config",
                "key": "config.yaml",
                "path": "model.base_url",
                "live_file": "/opt/data/config.yaml",
            },
        )
    )[0]
    cluster = FakeCluster()
    cluster.run = lambda _args, **_kwargs: f"model:\n  base_url: {expected_base_url}\n"

    assert attach.live_base_urls(cluster, agent) == [expected_base_url]


@pytest.mark.parametrize("policy", ["none", "forbid"])
def test_unmodified_policy_verifies_endpoint_without_writes(tmp_path, policy):
    cluster, _ = _cluster_with_config(tmp_path, mock_url="http://mock:8080/v1")
    agent = attach.load_attached_agents(_manifest(tmp_path, rebind=policy))[0]
    with attach.model_endpoint_lease(cluster, agent, "http://mock:8080/v1"):
        pass
    assert not [call for call in cluster.calls if "patch" in call or "rollout" in call]


@pytest.mark.parametrize("policy", ["none", "forbid"])
def test_unmodified_policy_refuses_wrong_endpoint(tmp_path, policy):
    cluster, _ = _cluster_with_config(tmp_path)
    agent = attach.load_attached_agents(_manifest(tmp_path, rebind=policy))[0]
    with pytest.raises(attach.AttachError, match="does not use the run mock"):
        with attach.model_endpoint_lease(cluster, agent, "http://mock:8080/v1"):
            pytest.fail("replay must not start")
    assert not [call for call in cluster.calls if "patch" in call or "rollout" in call]


def test_default_policy_requires_endpoint_to_verify(tmp_path):
    path = _manifest(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["agents"][0].pop("model_endpoint")
    path.write_text(json.dumps(payload), encoding="utf-8")
    agent = attach.load_attached_agents(path)[0]
    with pytest.raises(attach.AttachError, match="declare it in fleet.agents"):
        with attach.model_endpoint_lease(FakeCluster(), agent, "http://mock:8080/v1"):
            pytest.fail("replay must not start")


def test_verify_rejects_stale_endpoint(tmp_path):
    cluster, _ = _cluster_with_config(tmp_path, mock_url="http://old:8080/v1")
    agent = attach.load_attached_agents(_manifest(tmp_path))[0]
    with pytest.raises(attach.AttachError, match="does not use the run mock"):
        attach.verify_live_base_urls(cluster, agent, "http://mock:8080/v1")


def test_resolve_records_ready_pod_node(tmp_path):
    cluster, _ = _cluster_with_config(tmp_path)
    cluster.pods = [
        {
            "metadata": {"name": "pod"},
            "spec": {"nodeName": "node-a"},
            "status": {
                "phase": "Running",
                "conditions": [{"type": "Ready", "status": "True"}],
            },
        }
    ]
    agent = attach.resolve_attached_agents(
        cluster, attach.load_attached_agents(_manifest(tmp_path))
    )[0]
    assert agent.node == "node-a"


def test_resolve_rejects_pod_outside_target_nodes(tmp_path):
    cluster, _ = _cluster_with_config(tmp_path)
    cluster.pods = [
        {
            "metadata": {"name": "pod"},
            "spec": {"nodeName": "node-b"},
            "status": {
                "phase": "Running",
                "conditions": [{"type": "Ready", "status": "True"}],
            },
        }
    ]
    with pytest.raises(attach.AttachError, match="outside --nodes"):
        attach.resolve_attached_agents(
            cluster, attach.load_attached_agents(_manifest(tmp_path))
        )


def _parse(tmp_path, *extra):
    return parse_args(
        [
            "--execute",
            "--corpus",
            str(tmp_path / "corpus.json"),
            "--out",
            str(tmp_path / "out"),
            "--nodes",
            "node-a",
            "--attach-agent",
            str(_manifest(tmp_path, rebind="restore")),
            *extra,
        ]
    )


def test_parse_args_derives_fleet_size(tmp_path):
    args = _parse(tmp_path)
    assert args.agents == 1
    assert args.warm_pool_size == 0
    assert args.attached_agents[0].deployment == "my-agent"


def test_parse_args_rejects_agent_count_mismatch(tmp_path):
    with pytest.raises(ConfigError, match="does not match"):
        _parse(tmp_path, "--agents", "2")


@pytest.mark.parametrize(
    "extra, message",
    [
        (("--warm-pool-size", "1"), "prewarm"),
        (("--workspace-pvc", "pvc"), "existing workspace"),
        (("--reuse-agents",), "reuse"),
        (("--deployment-only",), "nothing to deploy"),
    ],
)
def test_parse_args_rejects_deployment_flags(tmp_path, extra, message):
    with pytest.raises(ConfigError, match=message):
        _parse(tmp_path, *extra)


def test_parse_args_rejects_sidecar_mock(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_REPLAY_MOCK_TOPOLOGY", "sidecar")
    with pytest.raises(ConfigError, match="inside an agent"):
        _parse(tmp_path)


def test_existing_sandbox_predates_trace_with_tolerance():
    from experiment.sandbox_evidence import sandbox_predates_trace

    start = 1_000.0
    assert sandbox_predates_trace({"created_unix": 400.0}, start)
    assert not sandbox_predates_trace({"created_unix": start - 1.0}, start)
    assert not sandbox_predates_trace({"created_unix": start + 1.0}, start)
    assert not sandbox_predates_trace({}, start)


def test_attached_fleet_reuses_agent_workspaces(tmp_path):
    agent = attach.load_attached_agents(_manifest(tmp_path))[0]
    from trace_replay_sim.mock_plan import mock_plan

    fleet = _attached_fleet([agent], mock_plan("shared", "ns", "run", 1))
    assert fleet.agent_bindings == [("my-agent", "my-workspace", "")]
    assert fleet.warm_pool_size == 0
    assert fleet.attached == [agent]


def test_reject_url_only_agents():
    with pytest.raises(attach.AttachError, match="deployment"):
        attach.parse_attached_agents(
            [{"name": "remote", "endpoint": "https://agent.example.com", "model": "replay"}]
        )


def test_reject_endpoint_override_for_in_cluster_agent():
    with pytest.raises(attach.AttachError, match="in-cluster Service"):
        attach.parse_attached_agents(
            [{"deployment": "agent", "endpoint": "https://agent.example.com", "model": "replay"}]
        )


def test_gateway_token_can_be_loaded_in_memory(monkeypatch):
    monkeypatch.setenv("REPLAY_TEST_TOKEN", "fixture-token")
    [agent] = attach.parse_attached_agents(
        [{"deployment": "agent", "model": "replay", "token_env": "REPLAY_TEST_TOKEN"}]
    )
    assert agent.token == "fixture-token"
    assert "fixture-token" not in repr(agent)


def test_agent_secret_is_checked_without_exposing_token():
    [agent] = attach.parse_attached_agents([{
        "deployment": "agent", "model": "replay",
        "token_secret": {"name": "agent-auth", "key": "gateway-token"},
    }])
    class SecretCluster:
        namespace = "ns"
        def json(self, args):
            assert args == ["-n", "ns", "get", "secret", "agent-auth"]
            return {"data": {"gateway-token": base64.b64encode(b"fixture-token").decode()}}

    attach.validate_agent_credentials(SecretCluster(), [agent])
    assert agent.token == ""
    assert "fixture-token" not in repr(agent)


@pytest.mark.parametrize("entry", [
    {"token_secret": {"name": "invalid/name", "key": "token"}},
    {"token_secret": {"name": "invalid..name", "key": "token"}},
    {"token_secret": {"name": "auth", "key": ""}},
    {"token_secret": {"name": "auth", "key": "token", "namespace": "other"}},
    {"token_secret": {"name": "auth", "key": "token"}, "token_env": "TEST_TOKEN"},
    {"token_secret": {"name": "auth", "key": "token"}, "token": "value"},
])
def test_invalid_or_conflicting_token_secret_rejected(entry):
    with pytest.raises(attach.AttachError):
        attach.parse_attached_agents([{"deployment": "agent", "model": "replay", **entry}])


@pytest.mark.parametrize("data", [{}, {"token": ""}, {"token": "not-base64"}, {"token": "IA=="}])
def test_missing_or_invalid_secret_value_fails_before_run(data):
    [agent] = attach.parse_attached_agents([{
        "deployment": "agent", "model": "replay",
        "token_secret": {"name": "agent-auth", "key": "token"},
    }])
    class SecretCluster:
        namespace = "ns"
        def json(self, args):
            return {"data": data}
    with pytest.raises(attach.AttachError, match="no valid non-empty key"):
        attach.validate_agent_credentials(SecretCluster(), [agent])


def test_missing_or_inaccessible_secret_fails_without_disclosing_error():
    [agent] = attach.parse_attached_agents([{
        "deployment": "agent", "model": "replay",
        "token_secret": {"name": "agent-auth", "key": "token"},
    }])
    class SecretCluster:
        namespace = "ns"
        def json(self, args):
            raise RuntimeError("sensitive server error")
    with pytest.raises(attach.AttachError, match="cannot read token Secret") as error:
        attach.validate_agent_credentials(SecretCluster(), [agent])
    assert "sensitive server error" not in str(error.value)


def test_rebind_refuses_an_unowned_configmap_before_changing_it(tmp_path):
    cluster, _ = _cluster_with_config(tmp_path)
    [agent] = attach.load_attached_agents(_manifest(tmp_path, rebind="restore"))
    cluster.configmaps[agent.model_endpoint.configmap]["metadata"]["labels"] = {}
    with pytest.raises(attach.AttachError, match="benchmark-owned"):
        with attach.model_endpoint_lease(cluster, agent, "http://mock:8080/v1"):
            pytest.fail("unowned agent was rebound")
    assert not any("patch" in args for args in cluster.calls)
    assert cluster.restarts == 0
