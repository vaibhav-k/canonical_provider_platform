"""
Make a review queue from a run, and take the reviewers' answers back.

    npifinder-review queue --data-dir data --records data/no_npi_test.csv --runs runs
    npifinder-review apply runs/<run_id> runs/<run_id>/review_queue.csv

``queue`` matches the records, writes an audit row for each one, and writes the
records that need a person to ``review_queue.csv`` (open it in a spreadsheet and fill in
``chosen_npi``, ``reviewer`` and optionally ``note``). ``apply`` reads the filled-in
file, checks it, and writes ``final.csv`` and a growing ``labels.csv`` of what people
decided.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pandas as pd

from .audit import (
    audit_rows,
    compare_runs,
    new_run,
    summarise,
    write_run,
)
from .defaults import CANDIDATES, MIN_MARGIN, THRESHOLD
from .evaluate import decide, flag_deactivated
from .matchers import ensemble_plus, top_across
from .pipeline import load_data_dir, read_csv
from .review import (
    LABEL_COLUMNS,
    QUEUE_COLUMNS,
    RESULT_COLUMNS,
    ReviewError,
    apply_reviews,
    labels_from,
    merge_labels,
    review_queue,
    spot_check_estimate,
)
from .stress import as_dicts, rows_to_frame

APPROACH = "ensemble-plus"


def build_parser() -> argparse.ArgumentParser:
    """Define the two commands and their options."""
    parser = argparse.ArgumentParser(prog="npifinder-review", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    queue = commands.add_parser("queue", help="match records and make a review queue")
    queue.add_argument("--data-dir", type=Path, default=Path("data"))
    queue.add_argument("--records", type=Path, required=True, help="records to match")
    queue.add_argument("--runs", type=Path, default=Path("runs"))
    queue.add_argument("--threshold", type=float, default=THRESHOLD)
    queue.add_argument("--min-margin", type=float, default=MIN_MARGIN)
    queue.add_argument(
        "--spot-check", type=int, default=0, help="accepted answers to add for checking"
    )
    queue.add_argument("--seed", type=int, default=0)
    apply = commands.add_parser("apply", help="take the reviewers' answers back")
    apply.add_argument("run", type=Path, help="the run folder")
    apply.add_argument("reviewed", type=Path, help="the filled-in review queue")
    apply.add_argument("--data-dir", type=Path, default=Path("data"))
    apply.add_argument(
        "--labels", type=Path, help="labels file to add to (default: in the run folder)"
    )
    return parser


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, str]]) -> None:
    """Write dict rows as a CSV with the given column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows_to_frame(columns, rows).to_csv(path, index=False)


def _run_folders(runs: Path) -> list[Path]:
    """The run folders in ``runs``, oldest first (by the start time in the manifest)."""
    found: list[tuple[str, Path]] = []
    if not runs.exists():
        return []
    for folder in runs.iterdir():
        manifest = folder / "manifest.json"
        if manifest.exists():
            started = str(json.loads(manifest.read_text())["started"])
            found.append((started + folder.name, folder))
    return [folder for _, folder in sorted(found)]


def _previous_summary(folders: list[Path]) -> dict[str, object] | None:
    """The summary of the newest of ``folders``, if there is one."""
    if not folders or not (folders[-1] / "summary.json").exists():
        return None
    loaded: dict[str, object] = json.loads((folders[-1] / "summary.json").read_text())
    return loaded


def _run_queue(args: argparse.Namespace) -> None:
    """Handle ``queue``: match, audit, compare with the last run, write the queue."""
    data = load_data_dir(args.data_dir)
    registry, pool = data["npi_registry"], data["source_records"]
    records = read_csv(args.records)
    parts = ensemble_plus(registry, pool)
    decided = flag_deactivated(
        decide(parts.ensemble.predict(records), args.threshold, args.min_margin),
        registry,
    )
    earlier = _run_folders(args.runs)
    run = new_run(
        APPROACH,
        args.threshold,
        args.min_margin,
        registry,
        taken={p.name for p in earlier},
    )
    rows = audit_rows(decided, run)
    summary = summarise(rows)
    queue = review_queue(
        rows,
        records,
        top_across(parts.sources, records, CANDIDATES),
        registry,
        spot_check=args.spot_check,
        seed=args.seed,
    )
    previous = _previous_summary(earlier)
    folder = write_run(args.runs, run, rows, summary)
    _write_csv(folder / "review_queue.csv", QUEUE_COLUMNS, queue)
    print(
        f"run {run.run_id}: {summary['records']} records, {summary['accepted']} "
        f"accepted, {summary['review']} for review ({summary['reasons']})"
    )
    for alert in compare_runs(summary, previous) if previous else []:
        print(f"ALERT {alert}")
    print(f"{len(queue)} rows to look at: {folder / 'review_queue.csv'}")


def _read_dicts(path: Path) -> list[dict[str, str]]:
    """Read a CSV as text rows, tolerating a spreadsheet's byte-order mark."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _run_apply(args: argparse.Namespace) -> None:
    """Handle ``apply``: check the reviews, write the final answers and the labels."""
    audit = as_dicts(read_csv(args.run / "audit.csv"))[1]
    reviewed = _read_dicts(args.reviewed)
    registry = load_data_dir(args.data_dir)["npi_registry"]
    try:
        results = apply_reviews(audit, reviewed, registry)
    except ReviewError as exc:
        raise SystemExit(str(exc)) from exc
    _write_csv(args.run / "final.csv", RESULT_COLUMNS, results)
    counts = pd.Series([r["decision"] for r in results]).value_counts()
    print("decisions: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    estimate = spot_check_estimate(reviewed)
    if estimate["checked"]:
        print(
            f"spot check: {estimate['wrong']:.0f} wrong of {estimate['checked']:.0f} "
            f"accepted answers checked ({estimate['wrong_rate']:.1%}, 95% interval "
            f"{estimate['low']:.1%} to {estimate['high']:.1%})"
        )
    new = labels_from(results)
    if not new:
        print(f"nothing reviewed yet; {counts.get('pending', 0)} records still pending")
        return
    target = args.labels or args.run / "labels.csv"
    old = _read_dicts(target) if target.exists() else []
    _write_csv(target, LABEL_COLUMNS, merge_labels(old, new))
    print(f"labels: {len(new)} new, written to {target}")


def main(argv: list[str] | None = None) -> None:
    """Run ``queue`` or ``apply``."""
    args = build_parser().parse_args(argv)
    if args.command == "queue":
        _run_queue(args)
    else:
        _run_apply(args)


if __name__ == "__main__":
    main()
