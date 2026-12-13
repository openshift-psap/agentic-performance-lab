import json
import base64
import csv
import hashlib
import re
from collections import Counter
from pathlib import Path

import pytest

import sys

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import run_experiment as experiment


def test_node_assignment_balances_each_workload_without_changing_safe_slots():
    queue = [{"workload": workload} for _ in range(10) for workload in WORKLOADS]
    slots = ["node-a", "node-b"] * 20
    assigned = experiment._balance_workloads_across_nodes(queue, slots)
    assert Counter(assigned) == Counter(slots)
    for workload in WORKLOADS:
        counts = Counter(node for item, node in zip(queue, assigned) if item["workload"] == workload)
        assert abs(counts["node-a"] - counts["node-b"]) <= 1

from run_experiment import (
    install_pinned_openshell_wrapper,
    _swe_sandbox_command,
    _workload_command,
    _preflight_kueue_admission,
    agent_name_prefix,
    build_queue,
    create_trace_job,
    ensure_shared_workspace,
    pack_mock_corpus_sessions,
    parse_tool_cgroup_quota,
    tool_cgroup_quota_cpu_quantity,
    prepare_workload_corpus,
    workspace_name,
)
from trace_replay_sim.backend_registry import load_backends, parse_workload_plan
from trace_replay_sim.swe_manifest import SweTask
from trace_replay_sim.workloads import WORKLOADS


def _synthetic_100_session_corpus(path: Path) -> tuple[Path, dict[str, SweTask]]:
    sessions = []
    swe_tasks: dict[str, SweTask] = {}
    benchmarks = (
        ("software_engineering_qa", "swebench"),
        ("personal_assistant", "appworld"),
        ("research_deep_search", "browsecompplus"),
        ("customer_support_ops", "tau2_airline"),
    )
    for workload, benchmark in benchmarks:
        for index in range(25):
            session_id = f"{workload}-{index:02d}"
            tool_name = {
                "software_engineering_qa": "Read",
                "personal_assistant": "mcp__environment__search_notes",
                "research_deep_search": "search",
                "customer_support_ops": "lookup_policy",
            }[workload]
            session = {
                "session_id": session_id,
                "benchmark": benchmark,
                "turns": [
                    {"index": 0, "tool_calls": [{"name": tool_name, "arguments": {}}]},
                    {"index": 1, "tool_calls": [{"name": tool_name, "arguments": {}}]},
                ],
            }
            sessions.append(session)
            if workload == "software_engineering_qa":
                swe_tasks[session_id] = SweTask(
                    session_id=session_id,
                    instance_id=f"owner__repo-{index}",
                    repo="owner/repo",
                    repo_url="https://github.com/owner/repo.git",
                    base_commit="0123456789abcdef0123456789abcdef01234567",
                    environment_setup_commit="fedcba9876543210fedcba9876543210fedcba98",
                    image=f"swebench/task:{index}",
                    version="test",
                )
    path.write_text(json.dumps({"dataset": "readiness-test", "sessions": sessions}), encoding="utf-8")
    return path, swe_tasks


def test_single_agent_single_workload_plan_builds_one_trace(tmp_path):
    corpus, _ = _synthetic_100_session_corpus(tmp_path / "corpus.json")
    allocation = parse_workload_plan("software_engineering_qa=1", 1)
    assert allocation == {"software_engineering_qa": 1}

    queue = build_queue(corpus, tmp_path / "single", allocation)
    assert len(queue) == 1
    assert queue[0]["workload"] == "software_engineering_qa"


def test_100_agent_four_workload_plan_is_complete_without_cluster(tmp_path):
    corpus, swe_tasks = _synthetic_100_session_corpus(tmp_path / "corpus.json")
    allocation = parse_workload_plan(None, 100, default_per_workload=25)
    assert allocation == {workload: 25 for workload in WORKLOADS}

    queue = build_queue(corpus, tmp_path / "initial", allocation)
    assert len(queue) == 100
    assert Counter(item["workload"] for item in queue) == Counter(allocation)
    audit = json.loads((tmp_path / "initial" / "selected_trajectory_audit.json").read_text())
    assert audit["selected_sessions"] == 100
    assert len(audit["sessions"]) == 100

    mapped = prepare_workload_corpus(
        corpus,
        tmp_path / "mapped.json",
        load_backends(None),
        swe_tasks,
        selected_session_ids={item["session"]["session_id"] for item in queue},
    )
    mapped_queue = build_queue(mapped, tmp_path / "mapped-queue", allocation)
    assert len(mapped_queue) == 100
    assert Counter(item["workload"] for item in mapped_queue) == Counter(allocation)
    assert all(item["session"].get("swe_task") for item in mapped_queue if item["workload"] == "software_engineering_qa")
    swe_item = next(item for item in mapped_queue if item["workload"] == "software_engineering_qa")
    swe_session = swe_item["session"]
    swe_command = swe_session["turns"][0]["tool_calls"][0]["mapped_command"]
    assert swe_command == ["python3", "/tmp/trace-replay-tool-calls/0000-000.py"]
    script_dir = tmp_path / "swe-tool-scripts" / hashlib.sha256(
        swe_session["session_id"].encode()
    ).hexdigest()[:16]
    script = script_dir / "0000-000.py"
    assert script.exists()
    compile(script.read_text(encoding="utf-8"), str(script), "exec")
    assert all(
        tool.get("mapped_command")
        for item in mapped_queue
        for turn in item["session"].get("turns", [])
        for tool in turn.get("tool_calls", [])
    )


def test_mock_corpus_packing_preserves_sessions_and_bounds_objects():
    sessions = [
        {"session_id": f"session-{index}", "payload": "x" * 80}
        for index in range(20)
    ]
    parts = pack_mock_corpus_sessions(sessions, max_bytes=500)
    assert len(parts) > 1
    assert [session["session_id"] for part in parts for session in part] == [
        session["session_id"] for session in sessions
    ]
    assert all(
        len(json.dumps({"sessions": part}, separators=(",", ":")).encode("utf-8")) <= 500
        for part in parts
    )


def test_research_command_passes_only_recorded_result_size():
    command = _workload_command(
        "r1", "research_deep_search", "browsecompplus", 3, 0,
        "mcp__environment__get_document", {"docid": "47683"},
        "http://research-backend:8093", 7005,
    )
    encoded = re.search(r"base64\.b64decode\('([^']+)'\)", command[2]).group(1)
    payload = json.loads(base64.b64decode(encoded))
    assert payload["recorded_result_bytes"] == 7005
    assert payload["arguments"] == {"docid": "47683"}
    assert "recorded_result" not in payload


def test_swe_command_records_cpu_measurements_and_requested_affinity():
    task = SweTask(
        session_id="swe-1",
        instance_id="owner__repo-1",
        repo="owner/repo",
        repo_url="https://github.com/owner/repo.git",
        base_commit="0123456789abcdef0123456789abcdef01234567",
        environment_setup_commit="fedcba9876543210fedcba9876543210fedcba98",
        image="swebench/task:1",
        version="test",
    )
    command = _swe_sandbox_command(
        "swe-1", "software_engineering_qa", "swebench", 2, 3,
        "mcp__environment__bash", {"command": "python -m pytest tests/"},
        "http://backend:8092", task, (12, 14),
    )
    assert command[:2] == ["python3", "-c"]
    compile(command[2], "swe-sandbox-command", "exec")
    encoded = re.search(r"base64\.b64decode\('([^']+)'\)", command[2]).group(1)
    payload = json.loads(base64.b64decode(encoded))
    assert payload["tool_cpu_ids"] == [12, 14]
    assert payload["tool_cgroup_quota"] == ""
    assert "command_wall_ns" in command[2]
    assert "command_user_cpu_us" in command[2]


def test_swe_command_applies_cgroup_quota_and_captures_throttling():
    task = SweTask(
        session_id="swe-1",
        instance_id="owner__repo-1",
        repo="owner/repo",
        repo_url="https://github.com/owner/repo.git",
        base_commit="0123456789abcdef0123456789abcdef01234567",
        environment_setup_commit="fedcba9876543210fedcba9876543210fedcba98",
        image="swebench/task:1",
        version="test",
    )
    command = _swe_sandbox_command(
        "swe-1", "software_engineering_qa", "swebench", 2, 3,
        "mcp__environment__bash", {"command": "python -m pytest tests/"},
        "http://backend:8092", task, (12, 14), "50000 100000",
    )
    compile(command[2], "swe-sandbox-command", "exec")
    encoded = re.search(r"base64\.b64decode\('([^']+)'\)", command[2]).group(1)
    payload = json.loads(base64.b64decode(encoded))
    assert payload["tool_cgroup_quota"] == "50000 100000"
    assert "cpu.stat" in command[2]
    assert "cpu.pressure" in command[2]
    assert "command_cgroup_quota_requested" in command[2]
    assert "command_cgroup_throttled_usec" in command[2]
    assert "command_cgroup_pressure_some_usec" in command[2]
    assert "cpu.max" not in command[2]


def test_sandbox_cgroup_merge_enforces_expected_quota(tmp_path):
    raw = tmp_path / "sandbox_samples"
    raw.mkdir()
    header = ",".join(experiment.CGROUP_SAMPLE_COLUMNS)
    row = {column: "0" for column in experiment.CGROUP_SAMPLE_COLUMNS}
    row.update({
        "epoch_ns": "1",
        "cpu_usage_usec": "10",
        "memory_bytes": "20",
        "cpu_quota": "50000",
        "cpu_period": "100000",
    })
    sample = raw / "sandbox.csv"
    sample.write_text(
        header + "\n" + ",".join(row[column] for column in experiment.CGROUP_SAMPLE_COLUMNS) + "\n",
        encoding="utf-8",
    )

    experiment._merge_sandbox_cgroup_samples(tmp_path, "50000 100000")
    assert (tmp_path / "openshell_sandbox.csv").exists()

    row["cpu_quota"] = "max"
    sample.write_text(
        header + "\n" + ",".join(row[column] for column in experiment.CGROUP_SAMPLE_COLUMNS) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError):
        experiment._merge_sandbox_cgroup_samples(tmp_path, "50000 100000")

    sample.unlink()
    with pytest.raises(RuntimeError):
        experiment._merge_sandbox_cgroup_samples(tmp_path, "50000 100000")


def test_sandbox_cgroup_merge_sums_rates_without_cross_pod_spikes(tmp_path):
    raw = tmp_path / "sandbox_samples"
    raw.mkdir()
    header = ",".join(experiment.CGROUP_SAMPLE_COLUMNS)

    def write_source(name, samples):
        rows = []
        for timestamp, cpu in samples:
            row = {column: "0" for column in experiment.CGROUP_SAMPLE_COLUMNS}
            row.update({"epoch_ns": str(timestamp), "cpu_usage_usec": str(cpu),
                        "memory_bytes": "100", "cpu_quota": "50000", "cpu_period": "100000"})
            rows.append(",".join(row[column] for column in experiment.CGROUP_SAMPLE_COLUMNS))
        (raw / name).write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")

    write_source("a.csv", [(1_000_000_000, 100_000), (2_000_000_000, 600_000)])
    write_source("b.csv", [(1_050_000_000, 10_000), (2_050_000_000, 510_000)])

    experiment._merge_sandbox_cgroup_samples(tmp_path, "50000 100000")
    with (tmp_path / "openshell_sandbox.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rates = [
        (int(right["cpu_usage_usec"]) - int(left["cpu_usage_usec"]))
        / ((int(right["epoch_ns"]) - int(left["epoch_ns"])) / 1000)
        for left, right in zip(rows, rows[1:])
    ]
    assert len(rows) == 4
    assert max(rates) <= 1.01
    assert max(rates) >= 0.99
    assert int(rows[-1]["cpu_usage_usec"]) == 1_000_000


def test_tool_cgroup_quota_maps_to_kubernetes_cpu_quantity():
    assert tool_cgroup_quota_cpu_quantity("50000 100000") == "500m"
    assert tool_cgroup_quota_cpu_quantity("200000 100000") == "2000m"
    assert tool_cgroup_quota_cpu_quantity("50000 200000") == "250m"
    with pytest.raises(ValueError):
        tool_cgroup_quota_cpu_quantity("max 100000")


def test_sandbox_wrapper_injects_cpu_limit_at_create_time():
    deployment = {
        "spec": {
            "template": {
                "spec": {
                    "containers": [{"name": "gateway", "env": [], "args": []}],
                    "initContainers": [{"name": "init-config", "args": [""]}],
                }
            }
        }
    }
    changed = install_pinned_openshell_wrapper(
        deployment,
        "worker-example",
        "example-test",
        None,
        sandbox_cpu_limit="500m",
    )
    assert changed is True
    script = deployment["spec"]["template"]["spec"]["initContainers"][0]["args"][0]
    assert 'const sandboxCpu = "500m"' in script
    assert "injected.push('--cpu', sandboxCpu)" in script
    assert "args[i] === '--cpu'" in script


def test_tool_cgroup_quota_parses_cores_into_cpu_max():
    assert parse_tool_cgroup_quota("0.5") == "50000 100000"
    assert parse_tool_cgroup_quota("2") == "200000 100000"
    assert parse_tool_cgroup_quota("0.25", 200_000) == "50000 200000"
    assert parse_tool_cgroup_quota("8") == "800000 100000"
    with pytest.raises(ValueError):
        parse_tool_cgroup_quota("0")
    with pytest.raises(ValueError):
        parse_tool_cgroup_quota("-1")
    with pytest.raises(ValueError):
        parse_tool_cgroup_quota("2048")
    with pytest.raises(ValueError):
        parse_tool_cgroup_quota("2", 500)
    with pytest.raises(ValueError):
        parse_tool_cgroup_quota("0.001")


class _FakeCluster:
    def __init__(self, payloads):
        self.payloads = payloads

    def json(self, args):
        if args[args.index("get") + 1] == "service":
            return self.payloads["service"]
        if args[args.index("get") + 1] == "endpoints":
            return self.payloads["endpoints"]
        if args[args.index("get") + 1] == "endpointslice":
            return self.payloads.get("endpointslice", {"items": []})
        if args[args.index("get") + 1] == "pods":
            return self.payloads["pods"]
        raise AssertionError(args)


def test_kueue_admission_preflight_requires_ready_endpoint():
    healthy = _FakeCluster(
        {
            "service": {"spec": {"clusterIP": "172.30.0.10"}},
            "endpoints": {"subsets": [{"addresses": [{"ip": "10.0.0.1"}]}]},
            "pods": {
                "items": [
                    {
                        "metadata": {"name": "kueue-controller"},
                        "status": {"containerStatuses": [{"ready": True}]},
                    }
                ]
            },
        }
    )
    _preflight_kueue_admission(healthy)

    broken = _FakeCluster(
        {
            "service": {"spec": {"clusterIP": "172.30.0.10"}},
            "endpoints": {"subsets": []},
            "pods": {"items": []},
        }
    )
    with pytest.raises(RuntimeError, match="no ready endpoints"):
        _preflight_kueue_admission(broken)


class _FakeWorkspaceCluster:
    node = "node-a"

    def __init__(self):
        self.applied = []

    def run(self, args, *, input_text=None, check=True):
        return ""

    def json(self, args):
        raise AssertionError(args)

    def apply_json_in(self, namespace, value):
        self.applied.append(value)

    def delete_owned(self, namespace, kind, name):
        return None


def _workspace_pvc(storage_class):
    cluster = _FakeWorkspaceCluster()
    ensure_shared_workspace(
        cluster,
        "openshell-tracesim",
        "trace-replay-workspace",
        storage_class,
        ["agent-1"],
        "ReadWriteMany",
        target_node="node-a",
    )
    pvc = next(item for item in cluster.applied if item["kind"] == "PersistentVolumeClaim")
    return pvc["spec"]


def test_workspace_pvc_omits_storage_class_so_the_cluster_default_applies():
    assert "storageClassName" not in _workspace_pvc("")


def test_workspace_pvc_pins_an_explicit_storage_class():
    assert _workspace_pvc("cephfs-fast")["storageClassName"] == "cephfs-fast"


def _shared_workspace(name_count, **kwargs):
    cluster = _FakeWorkspaceCluster()
    ensure_shared_workspace(
        cluster,
        "openshell-tracesim",
        "trace-replay-workspace",
        "",
        [f"agent-{index}" for index in range(1, name_count + 1)],
        "ReadWriteMany",
        target_node="node-a",
        **kwargs,
    )
    return cluster


def test_shared_workspace_refuses_several_workspaces_per_claim_by_default():
    with pytest.raises(ValueError, match="allow-shared-workspace-pvc"):
        _shared_workspace(2)


def test_shared_workspace_allows_several_workspaces_per_claim_when_asked():
    cluster = _shared_workspace(2, allow_shared=True)
    pvc = next(item for item in cluster.applied if item["kind"] == "PersistentVolumeClaim")
    job = next(item for item in cluster.applied if item["kind"] == "Job")
    assert pvc["metadata"]["labels"] == {
        "managed-by": "trace-replay-experiment",
        "component": "openshell-shared-workspace",
        "openshell.ai/sandbox-attachable": "true",
    }
    assert "'agent-1','agent-2'" in job["spec"]["template"]["spec"]["containers"][0]["args"][0]


def test_shared_workspace_labels_a_single_workspace_claim():
    cluster = _shared_workspace(1)
    pvc = next(item for item in cluster.applied if item["kind"] == "PersistentVolumeClaim")
    assert pvc["metadata"]["labels"]["openshell.ai/sandbox-attachable-workspace"] == "agent-1"


class _RecordingTraceCluster:
    node = "node-a"
    namespace = "trace-replay"

    def __init__(self):
        self.configmaps: list[dict] = []
        self.jobs: list[dict] = []
        self.secrets: list[dict] = []

    def upsert_owned_configmap(self, namespace, value):
        self.configmaps.append(value)

    def upsert_owned_secret(self, namespace, value):
        self.secrets.append(value)

    def apply_json(self, value):
        self.jobs.append(value)


def _trace_job_driver_args(tmp_path, session):
    cluster = _RecordingTraceCluster()
    item = {"workload": "customer_support_ops", "index": 0, "session": session}
    create_trace_job(
        cluster,
        item,
        "agent-01",
        tmp_path,
        "trace-replay",
        "run1",
        prewarm_requested=False,
    )
    job = cluster.jobs[0]
    return job["spec"]["template"]["spec"]["containers"][0]["args"]


def test_trace_job_resource_names_fit_the_label_value_limit(tmp_path, monkeypatch):
    from experiment import trace_manager

    monkeypatch.setattr(trace_manager, "RESOURCE_PREFIX", "trace-replay")
    cluster = _RecordingTraceCluster()
    item = {
        "workload": "customer_support_ops",
        "index": 0,
        "session": {"session_id": "trace-name-fixture"},
    }

    create_trace_job(
        cluster,
        item,
        "trace-replay-hermes",
        tmp_path,
        "agentic-performance-lab",
        "results-930647-85e8f5",
        attempt=2,
        prewarm_requested=False,
    )

    job_name = cluster.jobs[0]["metadata"]["name"]
    corpus_name = cluster.configmaps[0]["metadata"]["name"]
    assert job_name.startswith("trace-replay-")
    assert corpus_name.startswith("trace-replay-")
    assert job_name.endswith("-r2")
    assert len(job_name) <= 63
    assert len(corpus_name) <= 63


def _multi_segment_corpus(path: Path, client_events: list[dict] | None) -> Path:
    session = {
        "session_id": "needs-boundary",
        "benchmark": "swebench",
        "turns": [
            {"index": 0, "tool_calls": [{"name": "Read", "arguments": {}}]},
            {"index": 1, "content": "Which file?", "tool_calls": []},
            {"index": 2, "tool_calls": [{"name": "Read", "arguments": {}}]},
        ],
    }
    if client_events is not None:
        session["client_events"] = client_events
    path.write_text(json.dumps({"sessions": [session]}), encoding="utf-8")
    return path


def test_queue_rejects_multi_segment_sessions_without_client_events(tmp_path):
    corpus = _multi_segment_corpus(tmp_path / "corpus.json", None)
    allocation = parse_workload_plan("software_engineering_qa=1", 1)

    with pytest.raises(RuntimeError, match="client_events"):
        build_queue(corpus, tmp_path / "out", allocation)


def test_queue_accepts_sessions_with_recorded_client_events(tmp_path):
    corpus = _multi_segment_corpus(tmp_path / "corpus.json", [
        {"turn_index": 0, "content": "Fix the build"},
        {"turn_index": 2, "content": "Which file?"},
    ])
    allocation = parse_workload_plan("software_engineering_qa=1", 1)

    queue = build_queue(corpus, tmp_path / "out", allocation)

    assert len(queue) == 1
    assert queue[0]["session"]["client_events"][1]["turn_index"] == 2


def test_trace_job_drives_client_boundaries_instead_of_model_turns(tmp_path):
    args = _trace_job_driver_args(tmp_path, {
        "session_id": "s1",
        "turns": [{"index": 0}, {"index": 1}, {"index": 2}],
        "client_events": [
            {"turn_index": 0, "content": "open the ticket"},
            {"turn_index": 2, "content": "close it"},
        ],
    })

    assert "--client-turns" in args
    assert "--session-turns" not in args


def test_trace_job_without_client_events_sends_one_user_request(tmp_path):
    args = _trace_job_driver_args(tmp_path, {
        "session_id": "s1",
        "turns": [{"index": 0}, {"index": 1}],
    })

    assert "--client-turns" not in args
    assert "--session-turns" not in args


def test_workspace_names_fit_the_openshell_limit():
    names = [workspace_name("replay-0123abcd", index) for index in range(1, 101)]

    assert all(len(name) <= 19 for name in names)
    assert len(set(names)) == 100


def test_workspace_names_compact_an_overlong_prefix():
    names = [workspace_name("client-boundary-smoke-20261103d", index) for index in range(1, 5)]

    assert all(len(name) <= 19 for name in names)
    assert len(set(names)) == 4


def test_agent_resource_names_fit_the_label_value_limit():
    prefix = agent_name_prefix("client-boundary-smoke-20261103e", "b6d25e89")

    assert len(f"{prefix}-config-01") <= 63
    assert len(f"{prefix}-01") <= 63


def test_strict_ownership_rejects_existing_cluster_names(monkeypatch):
    from experiment import config

    monkeypatch.setattr(config, "STRICT_OWNERSHIP", True)
    monkeypatch.setattr(config, "RESOURCE_PREFIX", "example")
    monkeypatch.setattr(config, "OWNED_NAMESPACES", {"example-agentic-cpu"})

    experiment.assert_owned_target("example-agentic-cpu", "example-swebench-backend")
    with pytest.raises(RuntimeError, match="strict ownership refused"):
        experiment.assert_owned_target("trace-replay", "example-swebench-backend")
    with pytest.raises(RuntimeError, match="strict ownership refused"):
        experiment.assert_owned_target("example-agentic-cpu", "trace-replay-swebench-backend")


def test_attached_job_uses_secret_reference_instead_of_token_in_args(tmp_path):
    cluster = _RecordingTraceCluster()
    item = {"workload": "customer_support_ops", "index": 0, "session": {"session_id": "fixture"}}
    create_trace_job(
        cluster, item, "agent-01", tmp_path, "trace-replay", "run1",
        driver_token="fixture-token",
    )
    assert "fixture-token" not in json.dumps(cluster.jobs)
    assert "fixture-token" not in json.dumps(cluster.configmaps)
    driver = cluster.jobs[0]["spec"]["template"]["spec"]["containers"][0]
    assert "--token" not in driver["args"]
    assert driver["env"] == [{
        "name": "OPENCLAW_TOKEN",
        "valueFrom": {"secretKeyRef": {
            "name": cluster.secrets[0]["metadata"]["name"], "key": "token",
        }},
    }]


def test_attached_job_uses_existing_secret_without_copying_it(tmp_path):
    from experiment.attach import TokenSecret

    cluster = _RecordingTraceCluster()
    item = {"workload": "customer_support_ops", "index": 0, "session": {"session_id": "fixture"}}
    create_trace_job(
        cluster, item, "agent-01", tmp_path, "trace-replay", "run1",
        driver_token_secret=TokenSecret("agent-auth", "gateway-token"),
    )
    driver = cluster.jobs[0]["spec"]["template"]["spec"]["containers"][0]
    assert driver["env"] == [{"name": "OPENCLAW_TOKEN", "valueFrom": {
        "secretKeyRef": {"name": "agent-auth", "key": "gateway-token"},
    }}]
    assert cluster.secrets == []
