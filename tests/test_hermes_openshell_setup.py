import json
from pathlib import Path
from types import SimpleNamespace

from integrations.hermes import configure_openshell


def test_replay_config_disables_automatic_title_model_requests():
    config_path = Path(__file__).parents[1] / "integrations/hermes/replay-config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))

    assert config["auxiliary"]["title_generation"]["enabled"] is False


def test_workspace_setup_uses_cli_v018_get_arguments(monkeypatch):
    commands = []
    responses = iter(
        [
            SimpleNamespace(returncode=1, stderr="workspace not found", stdout=""),
            SimpleNamespace(returncode=0, stderr="", stdout=""),
        ]
    )

    def run(command, **_kwargs):
        commands.append(command)
        return next(responses)

    monkeypatch.setattr(configure_openshell, "OPEN_SHELL_CLI", Path("/opt/openshell/bin/openshell"))
    monkeypatch.setenv("OPENSHELL_WORKSPACE", "trace-replay")
    monkeypatch.setattr(configure_openshell.subprocess, "run", run)

    configure_openshell._ensure_workspace()

    assert commands == [
        ["/opt/openshell/bin/openshell", "workspace", "get", "trace-replay"],
        [
            "/opt/openshell/bin/openshell",
            "workspace",
            "create",
            "--name",
            "trace-replay",
        ],
    ]
