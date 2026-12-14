import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from integrations.hermes import openshell_runtime, trace_replay_mcp_server


def _write_config(path: Path, base_url: str) -> None:
    path.write_text(json.dumps({"model": {"base_url": base_url}}), encoding="utf-8")


def _configure_mock_url(monkeypatch, config_path: Path) -> None:
    monkeypatch.setattr(openshell_runtime, "CONFIG_PATH", config_path)
    monkeypatch.setenv("TRACE_REPLAY_NAMESPACE", "agentic-performance-lab")
    monkeypatch.setenv("TRACE_REPLAY_RESOURCE_PREFIX", "trace-replay")


def test_sandbox_is_created_before_the_controller_rebinds_the_mock(monkeypatch):
    environment = {
        "OPENSHELL_WORKSPACE": "trace-replay",
        "TRACE_REPLAY_SANDBOX_NAME": "trace-replay",
        "TRACE_REPLAY_WORKSPACE_PVC": "trace-replay-workspace-pvc",
        "TRACE_REPLAY_NODE": "replace-with-target-node",
        "TRACE_REPLAY_RESOURCE_PREFIX": "trace-replay",
        "TRACE_REPLAY_NAMESPACE": "agentic-performance-lab",
    }
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    runtime = openshell_runtime.OpenShellRuntime()
    created_sandboxes = []
    monkeypatch.setattr(runtime, "_sandbox_exists", lambda: False)
    monkeypatch.setattr(runtime, "_create_sandbox", lambda: created_sandboxes.append(True))

    runtime.configure_for_current_model_endpoint()

    assert created_sandboxes == [True]


@pytest.mark.parametrize("name_variable", ["OPENSHELL_WORKSPACE", "TRACE_REPLAY_SANDBOX_NAME"])
def test_runtime_rejects_openshell_names_over_the_cli_limit(monkeypatch, name_variable):
    environment = {
        "OPENSHELL_WORKSPACE": "trace-replay",
        "TRACE_REPLAY_SANDBOX_NAME": "trace-replay",
        "TRACE_REPLAY_WORKSPACE_PVC": "trace-replay-workspace-pvc",
        "TRACE_REPLAY_NODE": "replace-with-target-node",
        "TRACE_REPLAY_RESOURCE_PREFIX": "trace-replay",
        "TRACE_REPLAY_NAMESPACE": "agentic-performance-lab",
    }
    environment[name_variable] = "x" * 20
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    with pytest.raises(
        openshell_runtime.OpenShellRuntimeError,
        match=f"{name_variable} exceeds OpenShell's 19-character name limit",
    ):
        openshell_runtime.OpenShellRuntime()


def test_active_mock_url_accepts_the_run_scoped_service(monkeypatch, tmp_path):
    config_path = tmp_path / "config.json"
    _write_config(
        config_path,
        "http://trace-replay-run-02-4f8c13a9-mock-llm.agentic-performance-lab.svc.cluster.local:8080/v1",
    )
    _configure_mock_url(monkeypatch, config_path)

    assert openshell_runtime.active_mock_base_url() == (
        "http://trace-replay-run-02-4f8c13a9-mock-llm.agentic-performance-lab.svc.cluster.local:8080/v1"
    )

    _write_config(
        config_path,
        "http://other-run-02-4f8c13a9-mock-llm.agentic-performance-lab.svc.cluster.local:8080/v1",
    )
    assert openshell_runtime.active_mock_base_url() is None

    _write_config(
        config_path,
        "http://trace-replay-run-02-4f8c13a9-mock-llm.other-namespace.svc.cluster.local:8080/v1",
    )
    assert openshell_runtime.active_mock_base_url() is None


def test_active_mock_url_accepts_hermes_yaml_config(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    expected_url = (
        "http://trace-replay-run-02-4f8c13a9-mock-llm.agentic-performance-lab.svc.cluster.local:8080/v1"
    )
    config_path.write_text(f"model:\n  base_url: {expected_url}\n", encoding="utf-8")
    _configure_mock_url(monkeypatch, config_path)

    assert openshell_runtime.active_mock_base_url() == expected_url


def test_active_mock_url_rejects_malformed_port(monkeypatch, tmp_path):
    config_path = tmp_path / "config.json"
    _write_config(
        config_path,
        "http://trace-replay-run-02-4f8c13a9-mock-llm.agentic-performance-lab.svc.cluster.local:bad/v1",
    )
    _configure_mock_url(monkeypatch, config_path)

    with pytest.raises(openshell_runtime.OpenShellRuntimeError, match="valid URL"):
        openshell_runtime.active_mock_base_url()


def test_mock_tool_call_url_uses_the_active_run_mock(monkeypatch, tmp_path):
    config_path = tmp_path / "config.json"
    _write_config(
        config_path,
        "http://trace-replay-run-02-4f8c13a9-mock-llm.agentic-performance-lab.svc.cluster.local:8080/v1",
    )
    _configure_mock_url(monkeypatch, config_path)

    assert trace_replay_mcp_server._service_url("/v1/tool-call") == (
        "http://trace-replay-run-02-4f8c13a9-mock-llm.agentic-performance-lab.svc.cluster.local:8080/v1/tool-call"
    )


def test_fetch_tool_call_matches_identity_and_expected_workload(monkeypatch, tmp_path):
    config_path = tmp_path / "config.json"
    _write_config(
        config_path,
        "http://trace-replay-run-02-4f8c13a9-mock-llm.agentic-performance-lab.svc.cluster.local:8080/v1",
    )
    _configure_mock_url(monkeypatch, config_path)
    monkeypatch.setenv("TRACE_REPLAY_WORKLOAD", "customer_support_ops")
    monkeypatch.setenv("TRACE_REPLAY_BENCHMARK", "tau2")
    details = {
        "session_id": "session-1",
        "workload": "customer_support_ops",
        "benchmark": "tau2",
        "replay_turn": 3,
        "turn": 17,
        "call": 1,
        "tool": "lookup",
        "arguments": {"reservation_id": "R1"},
        "recorded_result_bytes": 12,
    }

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self, _limit):
            return json.dumps(details).encode("utf-8")

    def fake_open(request, timeout):
        parsed = urlsplit(request.full_url)
        assert parsed.path == "/v1/tool-call"
        assert timeout == 15
        assert parse_qs(parsed.query) == {
            "session_id": ["session-1"],
            "turn": ["3"],
            "call": ["1"],
            "tool_name": ["lookup"],
        }
        return Response()

    monkeypatch.setattr(trace_replay_mcp_server.urllib.request, "urlopen", fake_open)

    assert trace_replay_mcp_server._fetch_tool_call(
        {
            "session_id": "session-1",
            "turn": 3,
            "call": 1,
            "recorded_tool_name": "lookup",
        }
    ) == details


def test_execute_workload_tool_runs_backend_request_through_openshell(monkeypatch):
    monkeypatch.setenv("TRACE_REPLAY_NAMESPACE", "agentic-performance-lab")
    monkeypatch.setenv("TRACE_REPLAY_BACKEND_SERVICE", "trace-replay-tau2-backend")
    monkeypatch.setenv("TRACE_REPLAY_BACKEND_PORT", "8094")
    captured = {}

    class FakeOpenShellRuntime:
        def execute_workload_backend(self, request_body):
            captured["body"] = request_body
            return '{"ok":true,"result":{"status":"ok"}}'

    monkeypatch.setattr(
        trace_replay_mcp_server, "OpenShellRuntime", FakeOpenShellRuntime
    )
    result = trace_replay_mcp_server._execute_workload_tool(
        {
            "session_id": "session-1",
            "workload": "customer_support_ops",
            "benchmark": "tau2",
            "turn": 17,
            "call": 1,
            "tool": "lookup",
            "arguments": {"reservation_id": "R1"},
            "recorded_result_bytes": 12,
        },
        trace_id="a" * 32,
        run_key="b" * 32,
    )

    assert captured["body"]["trace_id"] == "a" * 32
    assert captured["body"]["run_key"] == "b" * 32
    assert captured["body"]["recorded_result_bytes"] == 12
    assert result == '{"status": "ok"}'


def test_execute_workload_tool_fails_when_openshell_is_unavailable(monkeypatch):
    class UnavailableOpenShellRuntime:
        def execute_workload_backend(self, _request_body):
            raise openshell_runtime.OpenShellRuntimeError("sandbox is stopped")

    monkeypatch.setattr(
        trace_replay_mcp_server, "OpenShellRuntime", UnavailableOpenShellRuntime
    )

    with pytest.raises(trace_replay_mcp_server.ReplayToolError, match="OpenShell sandbox"):
        trace_replay_mcp_server._execute_workload_tool(
            {
                "session_id": "session-1",
                "workload": "customer_support_ops",
                "benchmark": "tau2",
                "turn": 0,
                "call": 0,
                "tool": "lookup",
                "arguments": {"id": 7},
            },
            trace_id="",
            run_key="",
        )


def test_replay_mcp_config_passes_run_scoped_environment():
    config_path = Path(__file__).parents[1] / "integrations/hermes/replay-config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    server = config["mcp_servers"]["trace_replay"]
    expected_variables = {
        "OPENSHELL_CLI",
        "OPENSHELL_WORKSPACE",
        "TRACE_REPLAY_CONFIG_FILE",
        "TRACE_REPLAY_SANDBOX_NAME",
        "TRACE_REPLAY_WORKSPACE_PVC",
        "TRACE_REPLAY_NODE",
        "TRACE_REPLAY_RESOURCE_PREFIX",
        "TRACE_REPLAY_NAMESPACE",
        "TRACE_REPLAY_WORKLOAD",
        "TRACE_REPLAY_BENCHMARK",
        "TRACE_REPLAY_BACKEND_SERVICE",
        "TRACE_REPLAY_BACKEND_PORT",
    }

    assert server["command"] == "/opt/hermes/.venv/bin/python"
    assert server["env"] == {
        name: f"${{{name}}}" for name in expected_variables
    }
    assert config["platform_toolsets"]["api_server"] == ["hermes-api-server"]


def test_tool_call_executes_the_run_scoped_backend(monkeypatch):
    details = {
        "session_id": "session-1",
        "workload": "customer_support_ops",
        "benchmark": "tau2",
        "turn": 0,
        "call": 0,
        "tool": "lookup",
        "arguments": {"id": 7},
        "recorded_result_bytes": 12,
    }
    tool_calls = []
    monkeypatch.setattr(
        trace_replay_mcp_server,
        "_fetch_tool_call",
        lambda arguments: details,
    )
    monkeypatch.setattr(
        trace_replay_mcp_server,
        "_execute_workload_tool",
        lambda fetched, *, trace_id, run_key: tool_calls.append(
            (fetched, trace_id, run_key)
        ) or "backend result",
    )
    response = trace_replay_mcp_server._handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": trace_replay_mcp_server.TOOL_NAME,
                "arguments": {
                    "session_id": "session-1",
                    "turn": 0,
                    "call": 0,
                    "recorded_tool_name": "lookup",
                    "trace_id": "a" * 32,
                    "run_key": "b" * 32,
                },
            },
        },
    )

    assert tool_calls == [(details, "a" * 32, "b" * 32)]
    assert response["result"]["isError"] is False
    assert response["result"]["content"][0]["text"] == "backend result"


def test_tool_call_returns_a_clear_error_for_invalid_arguments(monkeypatch):
    def unexpected_fetch(_arguments):
        raise AssertionError("invalid arguments must fail before reading the mock")

    monkeypatch.setattr(trace_replay_mcp_server, "_fetch_tool_call", unexpected_fetch)
    response = trace_replay_mcp_server._handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": trace_replay_mcp_server.TOOL_NAME,
                "arguments": {"session_id": "", "turn": 0, "call": 0},
            },
        },
    )

    assert response["result"]["isError"] is True
    assert "session_id" in response["result"]["content"][0]["text"]
