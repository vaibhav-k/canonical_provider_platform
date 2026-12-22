"""
Make the demo data and build the canonical provider tables from it.

::

    npifinder-canonical slice --registry nppes.csv --out data/
    npifinder-canonical run --data data/ --out run1/
    npifinder-canonical run --data data/ --out run2/ --previous run1/ \
        --delta data/delta.csv --decisions decisions.csv
    npifinder-canonical report --run run1/ --data data/
    npifinder-canonical dac --file DAC_NationalDownloadableFile.csv \
        --registry nppes.csv --out dac1/ --clinicians 2000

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
from ..stress import rows_to_frame
from .dac import read_dac, score
from .evaluate import compare_approaches, report
from .lake import run_folder
from .match import match_records
from .slice import build_slice, refresh, write_slice
from .store import load_run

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
    public = commands.add_parser("dac", help="score matching on the CMS file")
    public.add_argument("--file", type=Path, required=True, help="CMS clinician CSV")
    public.add_argument("--registry", type=Path, required=True, help="NPPES CSV")
    public.add_argument("--out", type=Path, required=True, help="folder to write")
    public.add_argument("--states", nargs="+", default=list(_STATES))
    public.add_argument("--clinicians", type=int, default=2000)
    public.add_argument("--seed", type=int, default=0)
    public.add_argument("--llm", action="store_true", help="ask Azure OpenAI")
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


def _run(args: argparse.Namespace) -> None:
    if args.delta is not None and args.previous is None:
        raise ValueError("--delta needs --previous")
    client, settings = _model() if args.llm else (None, None)
    run = run_folder(
        args.data,
        args.out,
        previous=args.previous,
        delta=args.delta,
        decisions=args.decisions,
        client=client,
        settings=settings,
        as_of=args.as_of,
    )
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


def _dac(args: argparse.Namespace) -> None:
    records, truth = read_dac(
        args.file, states=args.states, clinicians=args.clinicians, seed=args.seed
    )
    if not truth:
        raise ValueError(f"no clinician of the file is in {args.states}")
    registry = read_csv(args.registry)
    client, settings = _model() if args.llm else (None, None)
    matches, _ = match_records(records, registry, client=client, settings=settings)
    args.out.mkdir(parents=True, exist_ok=True)
    records.to_csv(args.out / "records.csv", index=False)
    matches.to_csv(args.out / "matches.csv", index=False)
    answers = [{"record_id": k, "true_npi": v} for k, v in truth.items()]
    rows_to_frame(["record_id", "true_npi"], answers).to_csv(
        args.out / "truth.csv", index=False
    )
    text = json.dumps(score(matches, truth, registry), indent=2)
    (args.out / "score.json").write_text(text, encoding="utf-8")
    print(text)


_COMMANDS: dict[str, Callable[[argparse.Namespace], None]] = {
    "slice": _slice,
    "run": _run,
    "report": _report,
    "dac": _dac,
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
