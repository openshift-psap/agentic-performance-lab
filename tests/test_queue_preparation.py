"""The queue rules that depend on who owns the fleet.

SWE staging creates its sandbox before measurement, which is why a SWE trace
needs a warm slot -- and why an adopted agent, whose sandbox already lives in
its own workspace, does not need one.
"""

import argparse

import pytest

from scripts.experiment.config import ConfigError
from scripts.experiment.queue_preparation import refuse_cold_swe_slots


def _args(**overrides):
    base = {
        "agents": 4,
        "agent_offset": 0,
        "warm_pool_size": 0,
        "selected_agent_indices": None,
        "attached_agents": [],
    }
    base.update(overrides)
    return argparse.Namespace(**base)


SWE_FIRST = [
    {"workload": "software_engineering_qa"},
    {"workload": "research_deep_search"},
]


def test_a_cold_slot_refuses_a_swe_trace():
    with pytest.raises(ConfigError, match="SWE agent slot 1 must be in the warm pool"):
        refuse_cold_swe_slots(_args(), SWE_FIRST)


def test_a_warm_slot_accepts_a_swe_trace():
    refuse_cold_swe_slots(_args(warm_pool_size=4), SWE_FIRST)


def test_an_adopted_agent_needs_no_warm_pool():
    # No run-owned pool: the deployment run created this sandbox already.
    refuse_cold_swe_slots(_args(attached_agents=[object()]), SWE_FIRST)


def test_other_workloads_never_need_the_pool():
    refuse_cold_swe_slots(_args(), [{"workload": "research_deep_search"}])
