"""One profile file, one controller invocation: these tests pin the contract.

The profile is the only input an operator edits before an experiment, so the
failure mode to design against is a field that is silently ignored or silently
defaulted.  Every key is checked, every missing one is named, and the mapping
to the controller's environment and flags is asserted rather than assumed.
"""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.experiment import launch
from scripts.experiment.launch import (
    ROOT,
    LaunchError,
    apply_environment,
    controller_argv,
    environment,
    load_profile,
    profile_path,
    resolve_path,
    validate,
)


def _profile(**overrides):
    """A complete, valid profile; tests override only what they exercise."""
    profile = {
        "schema": launch.SCHEMA,
        "cluster": {
            "nodes": ["node-a"],
            "namespace": "acme-agents",
            "system_namespace": "acme-agents",
        },
        "openshell": {
            "namespace": "acme-shell",
            "gateway_endpoint": "https://gw:8080",
            "gateway_name": "acme-shell",
            "client_secret": "openshell-client-tls",
            "cli_version": "0.1.3",
        },
        "agent_image": "quay.io/acme/agent:1",
        "ownership": {
            "prefix": "acme",
            "namespaces": ["acme-agents", "acme-shell"],
        },
        "storage": {"class": "rook-cephfs-fast", "allow_shared_pvc": True},
        "mock": {"topology": "shared"},
        "run": {
            "corpus": "corpus.json",
            "traces": {"swe": 1, "pa": 2},
            "out": "/tmp/run-x",
            "mode": "execute",
        },
        "fleet": {"mode": "deploy"},
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(profile.get(key), dict):
            profile[key] = {**profile[key], **value}
        else:
            profile[key] = value
    return copy.deepcopy(profile)


def _argv(**overrides):
    return controller_argv(validate(_profile(**overrides)))


def test_a_profile_maps_to_the_controller_environment():
    values = environment(validate(_profile()))

    assert values["TRACE_REPLAY_RESOURCE_PREFIX"] == "acme"
    assert values["TRACE_REPLAY_STRICT_OWNERSHIP"] == "1"
    assert values["TRACE_REPLAY_ALLOWED_NODES"] == "node-a"
    assert values["TRACE_REPLAY_ALLOWED_NODE"] == "node-a"
    assert values["TRACE_REPLAY_OWNED_NAMESPACES"] == "acme-agents,acme-shell"
    assert values["TRACE_REPLAY_EXTERNAL_SANDBOX_NAMESPACE"] == "acme-shell"
    assert values["TRACE_REPLAY_OPENCLAW_IMAGE"] == "quay.io/acme/agent:1"
    assert values["TRACE_REPLAY_OPENSHELL_CLI_VERSION"] == "0.1.3"
    assert values["TRACE_REPLAY_OPENSHELL_GATEWAY_NAME"] == "acme-shell"
    assert values["TRACE_REPLAY_MOCK_TOPOLOGY"] == "shared"
    assert values["TRACE_REPLAY_WORKSPACE_ACCESS_MODE"] == "ReadWriteMany"
    assert values["TRACE_REPLAY_WORKSPACE_STORAGE_CLASS"] == "rook-cephfs-fast"
    assert values["TRACE_REPLAY_ALLOW_SHARED_WORKSPACE_PVC"] == "1"


def test_environment_defaults_never_override_the_caller():
    environ = {"KUBECONFIG": "/mine"}
    profile = validate(_profile(cluster={"kubeconfig": "/theirs"}))
    expected = environment(profile)
    expected.pop("KUBECONFIG")

    ignored = apply_environment(profile, environ)

    assert ignored == ["KUBECONFIG"]
    assert environ == {"KUBECONFIG": "/mine", **expected}


def test_a_deploy_run_passes_the_trace_map_and_derives_the_fleet_size():
    argv = _argv()

    assert argv[argv.index("--namespace") + 1] == "acme-agents"
    assert argv[argv.index("--openshell-namespace") + 1] == "acme-shell"
    assert argv[argv.index("--workload-plan") + 1] == (
        "software_engineering_qa=1,personal_assistant=2"
    )
    # One trace per slot, so the trace map is also the agent split.
    assert argv[argv.index("--agents") + 1] == "3"
    assert argv[argv.index("--warm-pool-size") + 1] == "3"
    assert argv[-1] == "--execute"


@pytest.mark.parametrize("topology", ["shared", "per_agent", "sidecar"])
def test_profile_exposes_simulated_model_pacing(topology):
    argv = _argv(mock={"topology": topology, "ttft_ms": 200, "itl_ms": 5})
    assert argv[argv.index("--simulated-ttft") + 1] == "200"
    assert argv[argv.index("--simulated-itl") + 1] == "5"


def test_zero_model_pacing_is_not_dropped():
    argv = _argv(mock={"ttft_ms": 0, "itl_ms": 0})
    assert argv[argv.index("--simulated-ttft") + 1] == "0"
    assert argv[argv.index("--simulated-itl") + 1] == "0"


@pytest.mark.parametrize("timing", [
    {"ttft_ms": 5}, {"itl_ms": 5}, {"ttft_ms": -1, "itl_ms": 5},
    {"ttft_ms": True, "itl_ms": 5}, {"ttft_ms": float('nan'), "itl_ms": 5},
    {"ttft_ms": 5, "itl_ms": float('inf')},
])
def test_invalid_profile_pacing_is_rejected(timing):
    with pytest.raises(LaunchError, match="mock\\."):
        validate(_profile(mock=timing))


def test_profile_passes_the_oidc_secret_reference():
    argv = _argv(openshell={"oidc_secret": "agent-oidc", "oidc_secret_namespace": "acme-agents"})
    assert argv[argv.index("--openshell-oidc-secret") + 1] == "agent-oidc"
    assert argv[argv.index("--openshell-oidc-secret-namespace") + 1] == "acme-agents"


def test_oidc_namespace_requires_a_secret():
    with pytest.raises(LaunchError, match="oidc_secret_namespace requires"):
        validate(_profile(openshell={"oidc_secret_namespace": "acme-agents"}))


def test_warm_pool_is_whatever_the_profile_says():
    argv = _argv(run={"warm_pool": 1})

    assert argv[argv.index("--warm-pool-size") + 1] == "1"


def test_plan_mode_writes_a_plan_instead_of_executing():
    argv = _argv(run={"mode": "plan"})

    assert "--plan" in argv
    assert "--execute" not in argv


def test_resume_names_the_fleet_and_can_skip_the_agent_roll():
    argv = _argv(fleet={"mode": "deploy", "reuse": True, "reconcile_agents": False})

    assert "--resume-existing-run" in argv
    assert "--skip-resume-agent-reconcile" in argv
    assert "--execute" in argv


def test_resume_can_ask_for_backend_repair():
    argv = _argv(
        fleet={"mode": "deploy", "reuse": True, "reconcile_agents": True, "repair_backends": True}
    )

    assert "--repair-backends" in argv
    assert "--skip-resume-agent-reconcile" not in argv


def test_resume_without_a_run_directory_is_refused():
    payload = _profile(fleet={"mode": "deploy", "reuse": True})
    del payload["run"]["out"]

    with pytest.raises(LaunchError, match="run.out is required"):
        validate(payload)


def test_discover_mode_needs_something_to_look_for():
    with pytest.raises(LaunchError, match="needs a fleet.discover block"):
        validate(_profile(fleet={"mode": "discover"}))


def test_discover_mode_checks_the_wrapper_name():
    with pytest.raises(LaunchError, match="fleet.discover.harness must be"):
        validate(
            _profile(fleet={"mode": "discover", "discover": {"harness": "unknown-agent"}})
        )


def test_discover_mode_accepts_the_hermes_adapter():
    profile = validate(
        _profile(fleet={"mode": "discover", "discover": {"harness": "hermes"}})
    )

    assert profile["fleet"]["discover"]["harness"] == "hermes"


def test_sessions_are_resolved_through_the_corpus(tmp_path):
    corpus = tmp_path / "corpus.json"
    corpus.write_text(
        json.dumps(
            {
                "sessions": [
                    {"session_id": "a", "workload": "personal_assistant"},
                    {"session_id": "b", "workload": "research_deep_search"},
                    {"session_id": "c", "workload": "personal_assistant"},
                ]
            }
        ),
        encoding="utf-8",
    )
    profile = validate(
        _profile(
            run={"corpus": str(corpus), "sessions": ["a", "b", "c"], "traces": None}
        )
    )

    assert profile["run"]["traces"] == {
        "personal_assistant": 2,
        "research_deep_search": 1,
    }
    argv = controller_argv(profile)
    assert argv[argv.index("--session-ids") + 1] == "a,b,c"
    assert argv[argv.index("--require-traces") + 1] == "3"


def test_explicit_session_is_selected_from_same_workload(tmp_path):
    from scripts.experiment.trace_manager import build_queue
    from trace_replay_sim.workloads import select_tool_rich_sessions

    sessions = [
        {"session_id": name, "workload": "research_deep_search",
         "benchmark": "browsecompplus", "turns": [{"index": 0, "tool_calls": [{"name": "search"}]}]}
        for name in ("research-a", "research-b")
    ]
    auto_id = select_tool_rich_sessions(sessions, 1)[0]["session_id"]
    requested = next(s["session_id"] for s in sessions if s["session_id"] != auto_id)
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps({"sessions": sessions}), encoding="utf-8")
    profile = validate(_profile(run={"corpus": str(corpus), "sessions": [requested], "traces": None}))
    argv = controller_argv(profile)
    selected = set(argv[argv.index("--session-ids") + 1].split(","))
    queue = build_queue(corpus, tmp_path / "queue", profile["run"]["traces"], session_ids=selected)
    assert [entry["session"]["session_id"] for entry in queue] == [requested]


@pytest.mark.parametrize("selection", [["a", "a"], ["a,b"]])
def test_explicit_session_ids_must_be_unique_and_unambiguous(tmp_path, selection):
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps({"sessions": [{"session_id": "a", "workload": "personal_assistant"}]}))
    with pytest.raises(LaunchError, match="duplicate|commas"):
        validate(_profile(run={"corpus": str(corpus), "sessions": selection, "traces": None}))


def test_selected_id_must_not_be_duplicated_in_corpus(tmp_path):
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps({"sessions": [{"session_id": "a", "workload": "personal_assistant"}] * 2}))
    with pytest.raises(LaunchError, match="more than once"):
        validate(_profile(run={"corpus": str(corpus), "sessions": ["a"], "traces": None}))


@pytest.mark.parametrize("flag", ["--session-id", "--session-ids", "--max-traces", "--require-traces"])
def test_session_selection_cannot_be_overridden(tmp_path, flag):
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps({"sessions": [{"session_id": "a", "workload": "personal_assistant"}]}))
    with pytest.raises(LaunchError, match="cannot be combined"):
        validate(_profile(run={"corpus": str(corpus), "sessions": ["a"], "traces": None}, arguments={flag: "other"}))


def test_hand_picked_sessions_and_a_trace_map_are_mutually_exclusive():
    with pytest.raises(LaunchError, match="mutually exclusive"):
        validate(_profile(run={"sessions": ["a"]}))


def test_a_missing_session_names_the_corpus_gap(tmp_path):
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps({"sessions": []}), encoding="utf-8")

    with pytest.raises(LaunchError, match="session not in corpus: zz"):
        validate(_profile(run={"corpus": str(corpus), "sessions": ["zz"], "traces": None}))


def test_trace_aliases_are_merged_into_one_workload():
    profile = validate(_profile(run={"traces": {"swe": 1, "software": 2}}))

    assert profile["run"]["traces"] == {"software_engineering_qa": 3}


@pytest.mark.parametrize(
    "traces, message",
    [
        ({"unknown": 1}, "unknown workload"),
        ({"swe": 0}, "at least 1"),
        ({"swe": "many"}, "whole number"),
        ({"swe": True}, "whole number"),
        ({}, "run.traces is required"),
    ],
)
def test_a_bad_trace_map_is_named(traces, message):
    payload = _profile(run={"traces": traces})

    with pytest.raises(LaunchError, match=message):
        validate(payload)


@pytest.mark.parametrize(
    "section, key, value, message",
    [
        ("cluster", "namespacez", "x", "cluster has unknown keys: namespacez"),
        ("storage", "access_mode", "ReadWriteSometimes", "storage.access_mode must be"),
        ("fleet", "mode", "borrow", "fleet.mode must be"),
        ("run", "mode", "maybe", "run.mode must be"),
        ("mock", "topology", "sideways", "mock.topology must be"),
    ],
)
def test_a_bad_value_is_rejected_with_its_section(section, key, value, message):
    payload = _profile()
    payload[section][key] = value

    with pytest.raises(LaunchError, match=message):
        validate(payload)


def test_a_missing_field_is_named():
    payload = _profile()
    del payload["agent_image"]

    with pytest.raises(LaunchError, match="agent_image is required"):
        validate(payload)


def test_a_profile_with_the_old_schema_says_so():
    with pytest.raises(LaunchError, match="profile.schema must be"):
        validate({"schema": "trace-replay/site/v1", "cluster": {}})


def test_attach_agents_are_only_meaningful_in_attach_mode():
    with pytest.raises(LaunchError, match="only meaningful"):
        validate(_profile(fleet={"mode": "deploy", "agents": [{"name": "x"}]}))


def test_the_escape_hatch_wins_over_derived_flags():
    argv = _argv(arguments={"--agents": 9, "--cluster-api-workers": 4})

    assert argv[argv.index("--agents") + 1] == "9"
    assert argv[-3:] == ["--cluster-api-workers", "4", "--execute"]


def test_comments_are_allowed_and_never_touch_strings(tmp_path, monkeypatch):
    monkeypatch.setattr(launch, "PROFILE_DIR", tmp_path)
    body = json.dumps(_profile(), indent=2)
    commented = "// what this file is\n" + "\n".join(
        f"// note\n{line}" for line in body.splitlines()
    )
    (tmp_path / "commented.json").write_text(commented, encoding="utf-8")

    profile = load_profile("commented")

    assert profile["run"]["traces"] == {
        "software_engineering_qa": 1,
        "personal_assistant": 2,
    }
    # The `//` inside the endpoint is part of the value, not a comment.
    assert profile["openshell"]["gateway_endpoint"] == "https://gw:8080"


def test_a_block_comment_is_allowed_and_must_close(tmp_path, monkeypatch):
    monkeypatch.setattr(launch, "PROFILE_DIR", tmp_path)
    (tmp_path / "block.json").write_text(
        "/* the site */\n" + json.dumps(_profile()), encoding="utf-8"
    )
    assert load_profile("block")["cluster"]["nodes"] == ["node-a"]

    (tmp_path / "open.json").write_text("/* never closed\n{}", encoding="utf-8")
    with pytest.raises(LaunchError, match="unterminated comment"):
        load_profile("open")


def test_profile_names_resolve_in_the_profile_directory():
    assert profile_path("mixed-warm") == launch.PROFILE_DIR / "mixed-warm.json"
    with pytest.raises(LaunchError, match="invalid profile name"):
        profile_path("bad$name")


def test_a_profile_path_is_used_as_given(tmp_path):
    path = tmp_path / "custom.json"
    path.write_text("{}", encoding="utf-8")

    assert profile_path(str(path)) == path


def test_an_unknown_profile_lists_the_shipped_ones():
    with pytest.raises(LaunchError, match="available:"):
        load_profile("does-not-exist")


def test_a_profile_with_an_unknown_key_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(launch, "PROFILE_DIR", tmp_path)
    (tmp_path / "broken.json").write_text(json.dumps({"runn": {}}), encoding="utf-8")

    with pytest.raises(LaunchError, match="unknown keys: runn"):
        load_profile("broken")


def test_plan_attachment_passes_token_in_memory(tmp_path):
    from scripts.experiment.config import parse_args

    entries = [{"deployment": "example-agent", "model": "replay", "token": "fixture-token"}]
    out = tmp_path / "run"
    document = _profile(
        fleet={"mode": "agents", "agents": entries},
        run={"out": str(out), "mode": "plan"},
    )
    document["run"]["traces"] = {"swe": 1}
    profile = validate(document)
    argv = controller_argv(profile)
    parsed = parse_args(argv, attached_entries=entries)
    assert parsed.agents == 1
    assert parsed.attached_agents[0].token == "fixture-token"
    assert "fixture-token" not in argv
    assert not out.exists()


def test_profile_rejects_url_only_agent():
    with pytest.raises(LaunchError, match="in-cluster Service"):
        validate(_profile(fleet={
            "mode": "agents",
            "agents": [{"name": "remote", "endpoint": "https://agent.example.com"}],
        }))


def test_relative_paths_resolve_against_the_repository_root():
    assert resolve_path("results/x") == ROOT / "results" / "x"
    assert resolve_path("/abs/x") == Path("/abs/x")
    assert resolve_path(None) is None


def test_the_run_command_imports_the_controller_after_the_profile():
    """The controller snapshots the environment at import, so a profile applied
    afterwards would never reach the cluster settings."""
    code = (
        "import sys\n"
        "sys.path.insert(0, 'scripts')\n"
        "import run\n"
        "early = [n for n in ('experiment.config', 'experiment.scheduler') "
        "if n in sys.modules]\n"
        "assert not early, f'controller imported before the profile: {early}'\n"
    )
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)
