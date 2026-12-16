"""
Prepare the files the matchers read: a registry from NPPES, then source records.

Two steps, run in order::

    npifinder-data nppes npidata_pfile_2005-2026.csv registry.csv --states TX OH GA
    npifinder-data synth registry.csv data/ --seed 1

``nppes`` reads the public NPPES download (the CSV, or the zip it comes in) and writes
the individual providers in the layout of ``npi_registry.csv``. ``synth`` writes
records for that registry, the two held-out test sets and the answer keys, so that
``npifinder --data-dir data/`` runs on it. NPPES stores taxonomy codes, not specialty
names; ``--taxonomy-map`` takes a CSV with ``code`` and ``specialty`` columns to turn
them into names.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .nppes import NppesError, read_nppes
from .pipeline import read_csv
from .stress import as_dicts
from .synth import SynthError, synthesize, write_dataset


def build_parser() -> argparse.ArgumentParser:
    """Define the two subcommands and their options."""
    parser = argparse.ArgumentParser(prog="npifinder-data", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    nppes = commands.add_parser("nppes", help="read an NPPES download into a registry")
    nppes.add_argument("source", type=Path, help="npidata_pfile_*.csv or its zip")
    nppes.add_argument("output", type=Path, help="registry CSV to write")
    nppes.add_argument("--states", nargs="+", default=[], help="keep these states")
    nppes.add_argument("--fraction", type=float, default=1.0, help="share to keep")
    nppes.add_argument("--limit", type=int, help="stop after this many providers")
    nppes.add_argument("--seed", type=int, default=0)
    nppes.add_argument("--taxonomy-map", type=Path, help="CSV: code,specialty")

    synth = commands.add_parser("synth", help="write source records for a registry")
    synth.add_argument("registry", type=Path, help="registry CSV (from nppes)")
    synth.add_argument("output", type=Path, help="data directory to write")
    synth.add_argument("--seed", type=int, default=0)
    synth.add_argument("--coverage", type=float, default=0.85)
    synth.add_argument("--hidden", type=int, default=400)
    synth.add_argument("--no-npi", type=int, default=300)
    synth.add_argument("--pairs", type=int, default=500)
    return parser


def _taxonomy(path: Path | None) -> dict[str, str]:
    """Read the ``code,specialty`` CSV, or an empty map."""
    if path is None:
        return {}
    rows = as_dicts(read_csv(path))[1]
    return {row["code"].strip(): row["specialty"].strip() for row in rows}


def _run_nppes(args: argparse.Namespace) -> None:
    """Handle the ``nppes`` subcommand."""
    registry = read_nppes(
        args.source,
        states=args.states,
        fraction=args.fraction,
        limit=args.limit,
        seed=args.seed,
        taxonomy_map=_taxonomy(args.taxonomy_map),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    registry.to_csv(args.output, index=False)
    print(f"Wrote {len(registry):,} providers to {args.output}")


def _run_synth(args: argparse.Namespace) -> None:
    """Handle the ``synth`` subcommand."""
    data = synthesize(
        read_csv(args.registry),
        seed=args.seed,
        coverage=args.coverage,
        hidden=args.hidden,
        no_npi=args.no_npi,
        pairs=args.pairs,
    )
    write_dataset(data, args.output)
    print(
        f"Wrote {len(data.npi_registry):,} registry rows, "
        f"{len(data.source_records):,} pool records, "
        f"{len(data.hidden_npi_test):,} hidden-NPI test, "
        f"{len(data.no_npi_test):,} no-NPI test and "
        f"{len(data.labelled_pairs):,} labelled pairs to {args.output}"
    )


def main(argv: list[str] | None = None) -> None:
    """
    Run one of the data commands.

    Args:
        argv: Command-line words after the program name; ``None`` reads ``sys.argv``.

    Raises:
        SystemExit: With a plain message when a file is missing or unusable.
    """
    args = build_parser().parse_args(argv)
    try:
        if args.command == "nppes":
            _run_nppes(args)
        else:
            _run_synth(args)
    except (FileNotFoundError, NppesError, SynthError) as exc:
        raise SystemExit(str(exc)) from exc
