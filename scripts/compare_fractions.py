"""
Run the matchers on registries of different sizes and print one comparison table.

A small share of NPPES keeps few same-name and shared-address neighbours, which
makes matching look easier than it is. This runs the same steps at several shares so
the effect shows::

    python scripts/compare_fractions.py NPPES.zip --fractions 0.05 0.25

For each fraction it reads the registry, writes the records and test sets under
``--work-dir``, runs the chosen approaches, and prints coverage, precision and wrong
rate per approach and test set. A fraction of 1 reads every provider in the states:
expect it to take far longer and use far more memory than 0.05.
"""

from __future__ import annotations

import argparse
import io
import re
import time
from contextlib import redirect_stdout
from pathlib import Path

from npifinder import cli
from npifinder.nppes import read_nppes
from npifinder.synth import synthesize, write_dataset

HEADING = re.compile(r"^== (\S+) on (\S+)$")


def parse_results(text: str) -> list[tuple[str, str, str, str, str]]:
    """Pick (approach, test set, coverage, precision, wrong rate) out of cli output."""
    rows: list[tuple[str, str, str, str, str]] = []
    approach = test = ""
    for line in text.splitlines():
        match = HEADING.match(line)
        if match:
            approach, test = match[1], match[2]
        elif line.split()[:1] == ["all"] and approach:
            _, _, coverage, precision, _, wrong = line.split()
            rows.append((approach, test, coverage, precision, wrong))
    return rows


def run_fraction(args: argparse.Namespace, fraction: float) -> list[str]:
    """Build the data for one fraction, run the matchers and return table lines."""
    started = time.perf_counter()
    registry = read_nppes(
        args.source, states=args.states, fraction=fraction, seed=args.seed
    )
    folder = args.work_dir / f"fraction_{fraction:g}"
    data = synthesize(registry, seed=args.seed)
    write_dataset(data, folder)
    prepared = time.perf_counter() - started
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        cli.main(["--data-dir", str(folder), "--approaches", *args.approaches])
    total = time.perf_counter() - started
    header = (
        f"fraction {fraction:g}: {len(registry):,} providers, "
        f"{len(data.source_records):,} pool records "
        f"(prepared in {prepared:.0f}s, all in {total:.0f}s)"
    )
    lines = [
        header,
        f"  {'approach':<18}{'test set':<14}{'coverage':>9}"
        f"{'precision':>10}{'wrong':>7}",
    ]
    lines += [
        f"  {a:<18}{t:<14}{c:>9}{p:>10}{w:>7}"
        for a, t, c, p, w in parse_results(buffer.getvalue())
    ]
    return lines


def main() -> None:
    """Parse the options and print the table for every fraction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="NPPES zip or npidata_pfile CSV")
    parser.add_argument("--states", nargs="+", default=["TX", "OH", "GA"])
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.05, 0.25])
    parser.add_argument(
        "--approaches",
        nargs="+",
        default=["registry", "pool", "ensemble-plus", "ensemble-guarded"],
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--work-dir", type=Path, default=Path("data_compare"))
    args = parser.parse_args()
    for fraction in args.fractions:
        print("\n".join(run_fraction(args, fraction)), flush=True)
        print()


if __name__ == "__main__":
    main()
