"""The CLI workload selection must address the run's own backend objects.

``_select_workloads`` is the one place a run turns registry names into the
Deployment and Service it will apply and call.  Nothing else in the suite
executes it, so a call that names the wrong resolver -- which the controller
did, silently, until a live run hit it -- would only surface on the cluster.
"""

import argparse

import pytest

from experiment import scheduler
from experiment.config import ConfigError


def _args(**overrides: object) -> argparse.Namespace:
    base: dict[str, object] = {
        "appworld": False,
        "workload_plan": "software_engineering_qa=1,research_deep_search=1",
        "agents": 2,
        "traces_per_workload": 1,
        "backend_manifest": None,
        "system_namespace": "run-ns",
        "attached_agents": None,
        "swe_task_manifest": None,
        "appworld_data_pvc": None,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


@pytest.fixture()
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep selection independent of the manifest files a run would load."""
    monkeypatch.setattr(scheduler, "load_swe_manifest", lambda path: {})
    monkeypatch.setattr(scheduler, "STRICT_OWNERSHIP", False)
    monkeypatch.setattr(scheduler, "RESOURCE_PREFIX", "acme")


def test_selection_addresses_backends_in_the_run_namespace(offline: None) -> None:
    workloads = scheduler._select_workloads(_args())

    swe = workloads.backends["software_engineering_qa"]
    research = workloads.backends["research_deep_search"]
    assert swe.name == "acme-swebench-backend"
    assert swe.service == "acme-swebench-backend"
    assert swe.namespace == "run-ns"
    assert research.name == "acme-browsecompplus-backend"
    assert research.namespace == "run-ns"
    assert workloads.allocation == {
        "software_engineering_qa": 1,
        "research_deep_search": 1,
    }


def test_strict_ownership_rejects_a_namespace_outside_the_owned_set(
    offline: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(scheduler, "STRICT_OWNERSHIP", True)

    with pytest.raises(ConfigError, match="strict ownership refuses backend"):
        scheduler._select_workloads(_args())


def test_strict_ownership_rejects_an_unprefixed_appworld_data_pvc(
    offline: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(scheduler, "STRICT_OWNERSHIP", True)
    monkeypatch.setattr(scheduler, "OWNED_NAMESPACES", {"run-ns"})

    with pytest.raises(ConfigError, match="AppWorld data PVC"):
        scheduler._select_workloads(
            _args(
                workload_plan="personal_assistant=1",
                agents=1,
                appworld_data_pvc="trace-replay-appworld-data",
            )
        )


def test_a_prefixed_or_read_only_appworld_claim_passes_strict_ownership(
    offline: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(scheduler, "STRICT_OWNERSHIP", True)
    monkeypatch.setattr(scheduler, "OWNED_NAMESPACES", {"run-ns"})

    derived = scheduler._select_workloads(
        _args(workload_plan="personal_assistant=1", agents=1)
    )
    assert derived.allocation == {"personal_assistant": 1}

    owned = scheduler._select_workloads(
        _args(
            workload_plan="personal_assistant=1",
            agents=1,
            appworld_data_pvc="acme-appworld-data",
        )
    )
    assert owned.allocation == {"personal_assistant": 1}

    customer_owned = scheduler._select_workloads(
        _args(
            workload_plan="personal_assistant=1",
            agents=1,
            appworld_data_pvc="customer-appworld-data",
            skip_appworld_staging=True,
        )
    )
    assert customer_owned.allocation == {"personal_assistant": 1}
