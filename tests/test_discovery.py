"""Discovery and probing: find a live agent, learn what it speaks, adopt it.

Both halves are exercised against real HTTP (a local server) and a fake
cluster, so the contract is "what does the tool believe about this endpoint"
rather than "did urllib get called".
"""

import contextlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from scripts.experiment import discover, wrappers
from scripts.experiment.discover import Candidate, list_candidates, resolve_fleet
from scripts.experiment.launch import LaunchError
from scripts.experiment.wrappers import detect


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self._respond()

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        self._respond()

    def _respond(self):
        status, body = self.server.routes.get(self.path, (404, {"error": "no route"}))
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def endpoint():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.routes = {}
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", server
    finally:
        server.shutdown()


def test_an_openai_compatible_agent_is_recognized(endpoint):
    url, server = endpoint
    server.routes["/v1/models"] = (200, {"data": [{"id": "hermes/alpha"}]})
    server.routes["/v1/chat/completions"] = (200, {"choices": []})

    detection = detect(url)

    assert detection.harness == "openai-compatible"
    assert detection.model == "hermes/alpha"
    assert detection.models == ("hermes/alpha",)
    assert "openai-compatible: 200" in detection.evidence


def test_hermes_is_recognized_from_its_capabilities_document(endpoint):
    url, server = endpoint
    server.routes["/v1/models"] = (200, {"data": [{"id": "team-hermes"}]})
    server.routes["/v1/capabilities"] = (
        200,
        {
            "object": "hermes.api_server.capabilities",
            "platform": "hermes-agent",
            "model": "team-hermes",
            "features": {"chat_completions": True},
        },
    )

    detection = detect(url)

    assert detection.harness == "hermes"
    assert detection.model == "team-hermes"
    assert "capabilities: 200" in detection.evidence


def test_an_openclaw_agent_is_recognized(endpoint):
    url, server = endpoint
    server.routes["/v1/models"] = (200, {"data": [{"id": "openclaw/perf_agent"}]})
    server.routes["/v1/responses"] = (200, {"id": "resp_1"})

    detection = detect(url)

    assert detection.harness == "openclaw"
    assert detection.model == "openclaw/perf_agent"


def test_a_served_model_is_used_when_the_wrapper_default_is_absent(endpoint):
    url, server = endpoint
    server.routes["/v1/models"] = (
        200,
        {"data": [{"id": "openclaw"}, {"id": "openclaw/default"}]},
    )
    server.routes["/v1/responses"] = (200, {"id": "resp_1"})

    detection = detect(url)

    # The endpoint does not serve the wrapper's baseline, so the first model
    # it does serve is the honest choice.
    assert detection.model == "openclaw"


def test_an_agent_that_speaks_neither_is_reported_as_unknown(endpoint):
    url, _ = endpoint

    detection = detect(url)

    assert detection.harness is None
    assert detection.recognized is False
    assert "no wrapper answered" in detection.describe()


def test_an_unreachable_endpoint_does_not_raise():
    detection = detect("http://127.0.0.1:1")

    assert detection.harness is None
    assert detection.model is None


def test_a_401_is_explained_as_a_missing_token():
    detection = wrappers.Detection(
        harness=None,
        model=None,
        models=(),
        evidence=("models: none", "openclaw: 401", "openai-compatible: 401"),
    )

    assert "needs a token" in wrappers.token_hint(detection)
    assert (
        wrappers.token_hint(wrappers.Detection("openclaw", "openclaw/default", (), ()))
        == ""
    )


class _FakeCluster:
    """Just enough of `Cluster` for discovery: read-only JSON queries."""

    namespace = "acme-agents"
    env = {}

    def __init__(self, deployments, services, pods, configmaps=None):
        self._deployments = {item["metadata"]["name"]: item for item in deployments}
        self._configmaps = configmaps or {}
        self._payloads = {
            "deploy": {"items": deployments},
            "svc": {"items": services},
            "pods": {"items": pods},
        }

    def json(self, args):
        for verb, table in (("cm", self._configmaps), ("deploy", self._deployments)):
            if verb in args:
                rest = args[args.index(verb) + 1 :]
                if rest and rest[0] != "-o":
                    return table.get(rest[0], {})
        for verb, payload in self._payloads.items():
            if verb in args:
                return payload
        return {"items": []}


def _deployment(
    name,
    ready=1,
    labels=None,
    container_port=18790,
    env=None,
    config_map=None,
):
    spec = {
        "containers": [
            {
                "name": "gateway",
                "ports": [{"containerPort": container_port}],
                "env": [
                    {"name": key, "value": value} for key, value in (env or {}).items()
                ],
            }
        ]
    }
    if config_map:
        spec["volumes"] = [{"name": "config", "configMap": {"name": config_map}}]
    return {
        "metadata": {"name": name, "labels": labels or {}},
        "spec": {"template": {"spec": spec}},
        "status": {"readyReplicas": ready},
    }


def _config_map(name, token):
    return {
        "metadata": {"name": name},
        "data": {
            "openclaw.json": json.dumps(
                {"gateway": {"auth": {"mode": "token", "token": token}}}
            )
        },
    }


def _pod(name, phase="Running"):
    return {
        "metadata": {"name": f"{name}-abc", "labels": {"app": name}},
        "status": {"phase": phase},
    }


def _service(name, selector, port=8080, target_port=18790):
    return {
        "metadata": {"name": name},
        "spec": {
            "selector": selector,
            "ports": [{"port": port, "targetPort": target_port}],
        },
    }


def test_discovery_resolves_the_service_in_front_of_a_running_agent():
    cluster = _FakeCluster(
        deployments=[_deployment("hermes-gateway")],
        services=[_service("hermes-gateway", {"app": "hermes-gateway"})],
        pods=[_pod("hermes-gateway")],
    )

    candidates = list_candidates(cluster, namespace="acme-agents")

    assert len(candidates) == 1
    candidate = candidates[0]
    assert (candidate.deployment, candidate.service, candidate.port) == (
        "hermes-gateway",
        "hermes-gateway",
        8080,
    )
    assert candidate.pod_selector == "app=hermes-gateway"
    assert candidate.owned is False


def test_discovery_skips_agents_that_are_not_ready_or_do_not_match():
    cluster = _FakeCluster(
        deployments=[
            _deployment("hermes-a"),
            _deployment("hermes-b", ready=0),
            _deployment("other-agent"),
        ],
        services=[_service("hermes-a", {"app": "hermes-a"})],
        pods=[_pod("hermes-a"), _pod("hermes-b"), _pod("other-agent")],
    )

    candidates = list_candidates(
        cluster, namespace="acme-agents", name_prefix="hermes-"
    )

    assert [candidate.name for candidate in candidates] == ["hermes-a"]


def test_an_agent_without_a_service_is_still_reachable():
    cluster = _FakeCluster(
        deployments=[_deployment("solo-agent")],
        services=[],
        pods=[_pod("solo-agent")],
    )

    candidate = list_candidates(cluster, namespace="acme-agents")[0]

    assert candidate.service == ""
    assert candidate.port == 18790


def test_discovery_uses_the_adapter_port_when_no_port_is_declared():
    cluster = _FakeCluster(
        deployments=[_deployment("hermes-gateway", container_port=0)],
        services=[],
        pods=[_pod("hermes-gateway")],
    )

    candidate = list_candidates(
        cluster, namespace="acme-agents", default_port=8642
    )[0]

    assert candidate.port == 8642


def test_the_workspace_comes_from_the_agent_container():
    cluster = _FakeCluster(
        deployments=[
            _deployment(
                "openclaw-01",
                labels={"managed-by": "trace-replay-experiment"},
                env={"OPENSHELL_FLEET_WORKSPACE": "acme-abc-1"},
            )
        ],
        services=[_service("openclaw-01", {"app": "openclaw-01"})],
        pods=[_pod("openclaw-01")],
    )

    candidate = list_candidates(cluster, namespace="acme-agents")[0]

    assert candidate.workspace == "acme-abc-1"
    assert candidate.attach_entry()["workspace"] == "acme-abc-1"


def test_the_gateway_token_is_read_from_the_agents_own_config():
    cluster = _FakeCluster(
        deployments=[_deployment("openclaw-01", config_map="openclaw-01-config")],
        services=[],
        pods=[_pod("openclaw-01")],
        configmaps={
            "openclaw-01-config": _config_map("openclaw-01-config", "s3cret")
        },
    )

    token, source = discover.config_token(cluster, "acme-agents", "openclaw-01")

    assert (token, source) == ("s3cret", "openclaw-01-config")


def test_an_agent_without_a_readable_config_has_no_token():
    cluster = _FakeCluster(
        deployments=[_deployment("openclaw-01")],
        services=[],
        pods=[_pod("openclaw-01")],
    )

    assert discover.config_token(cluster, "acme-agents", "openclaw-01") == ("", "")


def _profile(discover_block, agents=None):
    fleet = {
        "mode": "discover",
        "discover": {
            "probe": False,
            "harness": "openai-compatible",
            "model": "hermes/alpha",
            **discover_block,
        },
    }
    if agents is not None:
        fleet["agents"] = agents
    return {"cluster": {"nodes": ["node-a"], "namespace": "acme-agents"}, "fleet": fleet}


def _hermes_cluster():
    return _FakeCluster(
        deployments=[
            _deployment(
                "hermes-gateway",
                env={"OPENSHELL_WORKSPACE": "acme-abc-1"},
                config_map="hermes-gateway-config",
            )
        ],
        services=[_service("hermes-gateway", {"app": "hermes-gateway"})],
        pods=[_pod("hermes-gateway")],
        configmaps={
            "hermes-gateway-config": _config_map("hermes-gateway-config", "s3cret")
        },
    )


def test_discovery_adopts_what_it_finds_with_the_declared_wrapper():
    entries, notes = resolve_fleet(_profile({}), cluster=_hermes_cluster())

    assert len(entries) == 1
    assert entries[0]["deployment"] == "hermes-gateway"
    assert entries[0]["harness"] == "openai-compatible"
    assert entries[0]["model"] == "hermes/alpha"
    assert entries[0]["rebind"] == "none"
    assert entries[0]["workspace"] == "acme-abc-1"
    assert entries[0]["token"] == "s3cret"
    assert notes == ["hermes-gateway: token from hermes-gateway-config"]


def test_probing_names_the_wrapper_and_the_served_model(monkeypatch):
    detection = wrappers.Detection(
        harness="openai-compatible",
        model="hermes/beta",
        models=("hermes/beta",),
        evidence=("openai-compatible: 200",),
    )

    @contextlib.contextmanager
    def fake_tunnel(cluster, candidate, timeout=10.0):
        yield "http://tunnel"

    monkeypatch.setattr(discover, "tunnel", fake_tunnel)
    monkeypatch.setattr(discover, "detect", lambda url, token=None: detection)

    entries, notes = resolve_fleet(
        _profile({"probe": True, "model": None}), cluster=_hermes_cluster()
    )

    assert entries[0]["model"] == "hermes/beta"
    assert "hermes-gateway: openai-compatible (hermes/beta) serving hermes/beta" in notes


def test_probing_carries_the_token_the_probe_needed(monkeypatch):
    cluster = _FakeCluster(
        deployments=[
            _deployment(
                "openclaw-01",
                env={"OPENSHELL_WORKSPACE": "acme-abc-1"},
                config_map="openclaw-01-config",
            )
        ],
        services=[_service("openclaw-01", {"app": "openclaw-01"})],
        pods=[_pod("openclaw-01")],
        configmaps={"openclaw-01-config": _config_map("openclaw-01-config", "s3cret")},
    )

    @contextlib.contextmanager
    def fake_tunnel(cluster, candidate, timeout=10.0):
        yield "http://tunnel"

    seen = {}

    def fake_detect(url, token=None):
        seen["token"] = token
        return wrappers.Detection(
            harness="openclaw",
            model="openclaw/default",
            models=("openclaw/default",),
            evidence=("openclaw: 200",),
        )

    monkeypatch.setattr(discover, "tunnel", fake_tunnel)
    monkeypatch.setattr(discover, "detect", fake_detect)

    entries, notes = resolve_fleet(
        _profile({"probe": True, "model": None}), cluster=cluster
    )

    assert seen["token"] == "s3cret"
    assert entries[0]["token"] == "s3cret"
    assert any("token from openclaw-01-config" in note for note in notes)


def test_a_discovered_agent_without_a_token_is_refused(monkeypatch):
    cluster = _FakeCluster(
        deployments=[
            _deployment("openclaw-01", env={"OPENSHELL_WORKSPACE": "acme-abc-1"})
        ],
        services=[_service("openclaw-01", {"app": "openclaw-01"})],
        pods=[_pod("openclaw-01")],
    )

    @contextlib.contextmanager
    def fake_tunnel(cluster, candidate, timeout=10.0):
        yield "http://tunnel"

    monkeypatch.setattr(discover, "tunnel", fake_tunnel)
    monkeypatch.setattr(
        discover,
        "detect",
        lambda url, token=None: wrappers.Detection(
            "openclaw", "openclaw/default", (), ()
        ),
    )

    with pytest.raises(LaunchError, match="no token"):
        resolve_fleet(_profile({"probe": True, "model": None}), cluster=cluster)


def test_a_discovered_agent_without_a_model_is_refused():
    cluster = _FakeCluster(
        deployments=[
            _deployment("hermes-gateway", env={"OPENSHELL_WORKSPACE": "acme-abc-1"})
        ],
        services=[_service("hermes-gateway", {"app": "hermes-gateway"})],
        pods=[_pod("hermes-gateway")],
    )

    with pytest.raises(LaunchError, match="no model name"):
        resolve_fleet(
            _profile({"probe": False, "harness": "openai-compatible", "model": None}),
            cluster=cluster,
        )


def test_an_empty_discovery_is_refused_with_the_search_that_failed():
    cluster = _FakeCluster(deployments=[], services=[], pods=[])

    with pytest.raises(LaunchError, match="nothing to benchmark"):
        resolve_fleet(_profile({"name_prefix": "hermes-"}), cluster=cluster)


def test_attach_entries_do_not_rebind_unless_asked():
    candidate = Candidate(
        name="ours-01",
        deployment="ours-01",
        service="ours-01",
        port=18790,
        pod_selector="app=ours-01",
        container="gateway",
        owned=True,
        node="node-a",
    )

    assert candidate.attach_entry()["rebind"] == "none"
    assert candidate.attach_entry("restore")["rebind"] == "restore"


def _openclaw_cluster(*names, owned=False, config_map=True, env=None):
    """Openclaw agents that mount their config the way a real fleet does."""
    deployments, services, pods, configmaps = [], [], [], {}
    for name in names:
        config = f"{name}-config" if config_map else None
        deployments.append(
            _deployment(
                name,
                labels={"managed-by": "trace-replay-experiment"} if owned else {},
                env={"OPENSHELL_WORKSPACE": f"acme-{name}", **(env or {})},
                config_map=config,
            )
        )
        services.append(_service(name, {"app": name}))
        pods.append(_pod(name))
        if config:
            configmaps[config] = _config_map(config, "s3cret")
    return _FakeCluster(deployments, services, pods, configmaps)


def _openclaw_profile(block, agents=None):
    return _profile(
        {"probe": False, "harness": "openclaw", "model": "openclaw/perf_agent", **block},
        agents=agents,
    )


def _declared(name):
    entry = {
        "name": name,
        "deployment": name,
        "service": name,
        "port": 8080,
        "rebind": "none",
        "workspace": f"acme-{name}",
        "model": "openclaw/perf_agent",
        "harness": "openclaw",
        "token": "s3cret",
    }
    entry["model_endpoint"] = {
        "configmap": f"{name}-config",
        "key": "openclaw.json",
        "path": "models.providers.*.baseUrl",
        "live_file": "/home/node/.openclaw/openclaw.json",
    }
    return entry


def test_a_discovered_agent_carries_the_endpoint_fields_its_mount_implies():
    entries, notes = resolve_fleet(
        _openclaw_profile({}), cluster=_openclaw_cluster("openclaw-01")
    )

    assert entries[0]["model_endpoint"] == {
        "configmap": "openclaw-01-config",
        "key": "openclaw.json",
        "path": "models.providers.*.baseUrl",
        "live_file": "/home/node/.openclaw/openclaw.json",
    }
    assert "openclaw-01: model_endpoint from ConfigMap openclaw-01-config" in notes


def test_agents_beyond_the_profile_are_reported_not_adopted():
    entries, notes = resolve_fleet(
        _openclaw_profile(
            {"name_prefix": "openclaw-"},
            agents=[_declared("openclaw-01")],
        ),
        cluster=_openclaw_cluster("openclaw-01", "openclaw-02"),
    )

    assert [entry["name"] for entry in entries] == ["openclaw-01"]
    assert "1 agent(s) in acme-agents are not in fleet.agents: openclaw-02" in notes
    paste = next(note for note in notes if note.startswith("openclaw-02: paste into fleet.agents"))
    assert json.dumps(
        {
            "name": "openclaw-02",
            "deployment": "openclaw-02",
            "service": "openclaw-02",
            "port": 8080,
            "pod_selector": "app=openclaw-02",
            "container": "gateway",
            "rebind": "none",
            "workspace": "acme-openclaw-02",
            "harness": "openclaw",
            "model": "openclaw/perf_agent",
            "model_endpoint": {
                "configmap": "openclaw-02-config",
                "key": "openclaw.json",
                "path": "models.providers.*.baseUrl",
                "live_file": "/home/node/.openclaw/openclaw.json",
            },
        }
    ) in paste
    assert "not benchmark-owned" in paste


def test_a_reported_benchmark_owned_agent_is_offered_with_restore():
    _, notes = resolve_fleet(
        _openclaw_profile(
            {"name_prefix": "ours-"}, agents=[_declared("openclaw-01")]
        ),
        cluster=_openclaw_cluster("ours-02", owned=True),
    )

    paste = next(note for note in notes if note.startswith("ours-02: paste into fleet.agents"))
    assert '"rebind": "restore"' in paste
    assert "benchmark-owned" in paste


def test_a_reported_agent_without_a_readable_config_says_why():
    _, notes = resolve_fleet(
        _openclaw_profile(
            {"name_prefix": "openclaw-"}, agents=[_declared("openclaw-01")]
        ),
        cluster=_openclaw_cluster("openclaw-02", config_map=False),
    )

    paste = next(note for note in notes if note.startswith("openclaw-02: paste into fleet.agents"))
    assert '"model_endpoint"' not in paste
    assert "add model_endpoint by hand: no mounted ConfigMap carries openclaw.json" in paste


def test_the_live_config_path_comes_from_the_agents_own_environment():
    entries, _ = resolve_fleet(
        _openclaw_profile({}),
        cluster=_openclaw_cluster("openclaw-01", env={"OPENCLAW_CONFIG_DIR": "/srv/openclaw"}),
    )

    assert entries[0]["model_endpoint"]["live_file"] == "/srv/openclaw/openclaw.json"


def test_the_live_config_path_falls_back_to_the_agents_home():
    entries, _ = resolve_fleet(
        _openclaw_profile({}),
        cluster=_openclaw_cluster("openclaw-01", env={"HOME": "/home/agent"}),
    )

    assert entries[0]["model_endpoint"]["live_file"] == "/home/agent/.openclaw/openclaw.json"


def test_a_declared_agent_is_matched_by_its_deployment_too():
    declared = _declared("openclaw-01")
    declared["name"] = "bench-01"

    entries, notes = resolve_fleet(
        _openclaw_profile({"name_prefix": "openclaw-"}, agents=[declared]),
        cluster=_openclaw_cluster("openclaw-01"),
    )

    assert [entry["name"] for entry in entries] == ["bench-01"]
    assert not [note for note in notes if "not in fleet.agents" in note]
