#!/usr/bin/env python3
"""Build experiment-level cross-agent/workload measurement tables."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# The analyzer is also invoked directly on macOS and in worker processes. Use
# a non-interactive backend so plot generation never aborts on GUI state.
os.environ.setdefault("MPLBACKEND", "Agg")

# Running this file as a script puts scripts/ on sys.path, not the repository
# root, so the analysis package is made importable from its parent explicitly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.analysis.aggregation import summarize_trace, write_quality_gate  # noqa: E402
from scripts.analysis.concurrency import write_concurrency_timeline  # noqa: E402
from scripts.analysis.exporters import write_combined_tables  # noqa: E402
from scripts.analysis.resource_statistics import cgroup_stats  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    args = parser.parse_args()
    rows = [summarize_trace(path) for path in sorted((args.experiment / "traces").glob("*")) if path.is_dir()]
    out = args.experiment / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / "cross_agent_summary.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    write_quality_gate(rows, out)
    write_concurrency_timeline(rows, out)
    shared_gateway_path = args.experiment / "shared_openshell_gateway_cgroup.csv"
    if shared_gateway_path.exists():
        shared_gateway = cgroup_stats(shared_gateway_path)
        shared_gateway["scope"] = "one shared OpenShell gateway for the whole experiment"
        shared_gateway["sampler_self_cost"] = "included; platform baseline not yet calibrated"
        (out / "shared_gateway_resource_summary.json").write_text(
            json.dumps(shared_gateway, indent=2) + "\n", encoding="utf-8"
        )
    if rows:
        write_combined_tables(args.experiment, rows, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
