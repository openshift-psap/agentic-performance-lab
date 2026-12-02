#!/usr/bin/env python3
"""Run one experiment from one profile file.

    python3 scripts/run.py mixed-warm

The argument is the only input: a profile name in `config/run-profiles/` or a
path to a JSON file.  It states the cluster and allowed nodes, the OpenShell
gateway and CLI version, the agent image, ownership, storage, mock topology,
the corpus, which traces to replay and how they split across agents, the run
directory, and whether the fleet already exists.  Editing that file is how a
run changes.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
for path in (str(ROOT / "src"), str(SCRIPTS)):
    if path not in sys.path:
        sys.path.insert(0, path)

from experiment.discover import resolve_fleet  # noqa: E402
from experiment.launch import (  # noqa: E402
    LaunchError,
    apply_environment,
    available_profiles,
    controller_argv,
    load_profile,
    trace_total,
)
from experiment.progress import EventHandler, LiveProgress, plural  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Run one experiment from one profile file.",
        epilog=(
            "examples:\n"
            "  run.py mixed-warm                      # config/run-profiles/mixed-warm.json\n"
            "  run.py config/run-profiles/mixed-warm.json\n"
            f"  profiles: {available_profiles()}\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument(
        "profile",
        metavar="PROFILE",
        help="profile name from config/run-profiles, or a path to a profile file",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        profile = load_profile(args.profile)
    except LaunchError as exc:
        parser.error(str(exc))
    apply_environment(profile, os.environ)
    # The controller reads its cluster settings from the environment once, when
    # it is imported, so this import must follow the profile.
    from experiment.config import ConfigError, build_parser as build_controller, parse_args
    from experiment.scheduler import run as run_experiment

    controller = build_controller()
    try:
        fleet_entries, notes = resolve_fleet(profile)
        for note in notes:
            print(f"fleet: {note}")
        runner_argv = controller_argv(profile)
        parsed = parse_args(runner_argv, controller, attached_entries=fleet_entries or None)
    except LaunchError as exc:
        controller.error(str(exc))
    except ConfigError as exc:
        controller.error(str(exc))

    run = profile["run"]
    if not Path(run["corpus"]).exists():
        controller.error(f"corpus not found: {run['corpus']}")
    planned = trace_total(profile)
    live = (
        None
        if not run["live"] or parsed.plan
        else LiveProgress(
            name=Path(run["out"]).name,
            total=planned,
            subtitle=(
                f"profile {args.profile} · {plural(planned, 'trace')} · "
                f"{plural(parsed.agents, 'agent')}"
            ),
        )
    )
    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    if live is not None:
        # The controller logs through logging; route those lines into the view
        # so they cannot land inside the status block.
        root.handlers = [EventHandler(live)]
    try:
        result = run_experiment(parsed, observer=live)
        if live is not None:
            live.finish()
        return result
    except ConfigError as exc:
        if live is not None:
            live.finish({"failed": True})
        print(f"run.py: error: {exc}", file=sys.stderr)
        return 2
    except Exception:
        if live is not None:
            live.finish({"failed": True})
        raise
    finally:
        root.handlers = saved_handlers
        if live is not None:
            live.close()


if __name__ == "__main__":
    raise SystemExit(main())
