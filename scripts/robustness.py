"""Robustness analyses for every analysed run, then the summary tables.

Usage (from fragtrust/): PYTHONPATH=src python scripts/robustness.py [RUN_DIR ...] [--reps 1000] [--force]
Writes results/runs/<run>/analysis/robustness.{json,log} and <tables>/robustness{,_sweep}.{md,csv}.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from pathlib import Path

from fragtrust.config import RunDir, done_runs
from fragtrust.report.tables import to_markdown
from fragtrust.runtime import read_json, setup_logging
from fragtrust.trust.robustness import RobustnessOptions, robustness, summary_table, sweep_table

log = logging.getLogger("fragtrust.robustness")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="*", type=Path, help="run directories (default: every DONE run with trust.json)")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--tables", type=Path, default=Path("paper/tables"))
    parser.add_argument("--reps", type=int, default=RobustnessOptions.reps)
    parser.add_argument("--force", action="store_true", help="recompute runs that already have robustness.json")
    args = parser.parse_args()
    opts = replace(RobustnessOptions(), reps=args.reps)

    runs = [RunDir(p) for p in args.runs] or done_runs(args.results)
    runs = [r for r in runs if (r.path / "analysis" / "trust.json").exists()]
    reports = []
    for i, run in enumerate(runs, 1):
        setup_logging()  # robustness() moves the log to the run's own file
        path = run.path / "analysis" / "robustness.json"
        if path.exists() and not args.force:
            log.info("[%d/%d] %s: %s exists, kept (--force recomputes)", i, len(runs), run.id, path)
            reports.append(read_json(path))
            continue
        log.info("[%d/%d] %s: start", i, len(runs), run.id)
        reports.append(robustness(run.path, opts))

    setup_logging()
    if not reports:
        log.info("no analysed runs found under %s", args.results)
        return
    args.tables.mkdir(parents=True, exist_ok=True)
    for name, table in (("robustness", summary_table(reports)), ("robustness_sweep", sweep_table(reports))):
        table.to_csv(args.tables / f"{name}.csv", index=False)
        (args.tables / f"{name}.md").write_text(to_markdown(table))
        log.info("wrote %s.{md,csv} (%d rows)", args.tables / name, len(table))


if __name__ == "__main__":
    main()
