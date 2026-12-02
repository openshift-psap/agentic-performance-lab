"""Exercise the shipped profiles without deploying anything."""

import json
import subprocess
import sys

import pytest

from scripts.experiment.launch import PROFILE_DIR, ROOT, load_profile


@pytest.mark.parametrize("name", [
    "swe-check", "predeploy-agents", "attached-predeploy",
    "attached-agents", "fresh-agents", "mixed-warm",
])
def test_shipped_profile_runs_through_the_plan_cli(name, tmp_path):
    document = json.loads((PROFILE_DIR / f"{name}.json").read_text(encoding="utf-8"))
    out = tmp_path / "results"
    document["run"]["out"] = str(out)
    assert document["run"]["mode"] == "plan"
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps(document), encoding="utf-8")

    run = subprocess.run(
        [sys.executable, str(ROOT / "scripts/run.py"), str(profile)],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )

    assert run.returncode == 0, run.stdout + run.stderr
    plan = json.loads((out / "deployment_plan.json").read_text(encoding="utf-8"))
    assert plan["agents"] == sum(document["run"]["traces"].values())
    assert not (out / "attach" / "agents.json").exists()


def test_discovery_and_full_template_load():
    assert load_profile("adopt-running")["fleet"]["mode"] == "discover"
    assert load_profile("config/run-profile.template.json")["run"]["mode"] == "plan"
