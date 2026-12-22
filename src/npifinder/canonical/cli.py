"""
Make the demo data and build the canonical provider tables from it.

::

    npifinder-canonical slice --registry nppes.csv --out data/
    npifinder-canonical run --data data/ --out run1/
    npifinder-canonical run --data data/ --out run2/ --previous run1/ \
        --delta data/delta.csv --decisions decisions.csv
    npifinder-canonical report --run run1/ --data data/

``--registry`` is the CSV that ``npifinder-data nppes`` writes. ``--llm`` asks the Azure
OpenAI chat deployment named in ``.env`` about doubtful records.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from datetime import date
from pathlib import Path

from ..llm import AzureClient, BudgetedClient, LLMClient
from ..pipeline import read_csv
from ..settings import AdjudicatorSettings, SettingsError, load_settings
from ..stress import as_dicts, rows_to_frame
from ..synth import DEFAULT_AS_OF
from .evaluate import compare_approaches, report
from .incremental import run_incremental
from .pipeline import Run, run_full
from .slice import build_slice, refresh, write_slice
from .store import load_run, read_slice, save_run

_STATES = ("TX", "OK", "AR")
_REGISTRY = "registry.csv"


def build_parser() -> argparse.ArgumentParser:
    """Define the subcommands and their options."""
    parser = argparse.ArgumentParser(
        prog="npifinder-canonical",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)

    make = commands.add_parser("slice", help="write synthetic source records")
    make.add_argument("--registry", type=Path, required=True, help="NPPES CSV")
    make.add_argument("--out", type=Path, required=True, help="data folder to write")
    make.add_argument("--states", nargs="+", default=list(_STATES))
    make.add_argument("--neighbour-zips", nargs="*", default=[])
    make.add_argument("--providers", type=int, default=20_000)
    make.add_argument("--records", type=int, default=30, help="records per provider")
    make.add_argument("--seed", type=int, default=0)

    run = commands.add_parser("run", help="build the canonical tables")
    run.add_argument("--data", type=Path, required=True, help="folder from slice")
    run.add_argument("--out", type=Path, required=True, help="run folder to write")
    run.add_argument("--previous", type=Path, help="run folder to update")
    run.add_argument("--delta", type=Path, help="changed records since --previous")
    run.add_argument("--decisions", type=Path, help="every reviewer decision so far")
    run.add_argument("--llm", action="store_true", help="ask Azure OpenAI")
    run.add_argument("--as-of", type=date.fromisoformat, help="YYYY-MM-DD")

    check = commands.add_parser("report", help="measure a run")
    check.add_argument("--run", type=Path, required=True, help="run folder")
    check.add_argument("--data", type=Path, help="also compare matching approaches")
    return parser


def _model() -> tuple[LLMClient, AdjudicatorSettings | None]:
    """The Azure chat deployment of ``.env``, with its request budget."""
    azure = load_settings(need=("chat",))
    client = BudgetedClient(AzureClient(azure), azure.max_calls, azure.embed_batch)
    return client, azure.adjudicator


def _slice(args: argparse.Namespace) -> None:
    registry = read_csv(args.registry)
    data = build_slice(
        registry,
        states=args.states,
        neighbour_zips=set(args.neighbour_zips),
        providers=args.providers,
        records_per_provider=args.records,
        seed=args.seed,
    )
    write_slice(data, args.out)
    registry.to_csv(args.out / _REGISTRY, index=False)
    refresh(data).to_csv(args.out / "delta.csv", index=False)
    print(f"{len(data.records)} records written to {args.out}")


def _build(args: argparse.Namespace) -> Run:
    data = read_slice(args.data)
    registry = read_csv(args.data / _REGISTRY)
    client, settings = _model() if args.llm else (None, None)
    previous = None if args.previous is None else load_run(args.previous)
    decisions = None if args.decisions is None else read_csv(args.decisions)
    if previous is None:
        return run_full(
            data,
            registry=registry,
            client=client,
            as_of=args.as_of or DEFAULT_AS_OF,
            decisions=decisions,
            settings=settings,
        )
    if args.delta is None:
        delta = rows_to_frame([str(c) for c in data.records.columns], [])
    else:
        delta = read_csv(args.delta)
    newest = [date.fromisoformat(r["source_date"]) for r in as_dicts(delta)[1]]
    return run_incremental(
        previous,
        delta,
        inputs=data,
        registry=registry,
        client=client,
        decisions=previous.decisions if decisions is None else decisions,
        as_of=args.as_of or max([previous.as_of, *newest]),
        settings=settings,
    )


def _run(args: argparse.Namespace) -> None:
    if args.delta is not None and args.previous is None:
        raise ValueError("--delta needs --previous")
    run = _build(args)
    save_run(run, args.out)
    for name, value in run.summary.items():
        print(f"{name}: {value}")
    print(f"{len(run.canonical.provider)} providers written to {args.out}")


def _report(args: argparse.Namespace) -> None:
    run = load_run(args.run)
    figures = report(run, run.inputs)
    if args.data is not None:
        figures["comparison"] = compare_approaches(
            run.inputs.records,
            read_csv(args.data / _REGISTRY),
            run.inputs.answer_key,
        )
    text = json.dumps(figures, indent=2)
    (args.run / "evaluation.json").write_text(text, encoding="utf-8")
    print(text)


_COMMANDS: dict[str, Callable[[argparse.Namespace], None]] = {
    "slice": _slice,
    "run": _run,
    "report": _report,
}


def main(argv: list[str] | None = None) -> int:
    """Run one subcommand; 2 means the input or the settings were not usable."""
    args = build_parser().parse_args(argv)
    try:
        _COMMANDS[args.command](args)
    except (FileNotFoundError, SettingsError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
