"""
Sweep data noise and records per provider, and compare ensemble-plus with ensemble-vote.

Each run builds a synthetic dataset from a random sample of a registry, scores both
approaches on the hidden-NPI and no-NPI tests, and appends one JSON line to
``--out``. Examples::

    python scripts/density_study.py sweep --registry R.csv --config base_d30
    python scripts/density_study.py correlated --registry R.csv

``sweep`` changes one setting at a time from the base case (30 records per provider).
``correlated`` makes a few providers carry one wrong NPI on most of their records and
reports the hidden-NPI result, to show what evidence counting does when errors repeat
instead of scattering. One run of the base case holds about half a million records
and needs roughly 1.5 GB of memory.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from npifinder.defaults import MIN_MARGIN, THRESHOLD
from npifinder.evaluate import decide, metrics
from npifinder.matchers import pool_matcher
from npifinder.pipeline import build_matcher, read_csv
from npifinder.synth import Dataset, synthesize, volume_noise

APPROACHES = ("ensemble-plus", "ensemble-vote")

# name: (records per provider, noise settings that differ from the volume default)
CONFIGS: dict[str, tuple[int, dict[str, Any]]] = {
    "base_d30": (30, {}),
    "dens3": (3, {}),
    "dens10": (10, {}),
    "wrong0": (30, {"wrong_owner_share": 0.0}),
    "wrong3": (30, {"wrong_owner_share": 0.03}),
    "wrong6": (30, {"wrong_owner_share": 0.06}),
    "lowNPI": (30, {"npi_present": {"A": 0.46, "B": 0.35, "C": 0.225}}),
    "messy": (30, {"tier_weights": {"A": 0.1, "B": 0.3, "C": 0.6}}),
}


def make_dataset(
    registry_path: Path, providers: int, density: int, over: dict[str, Any]
) -> Dataset:
    """Synthesize a dataset over a random sample of ``providers`` registry rows."""
    registry = read_csv(registry_path).sample(n=providers, random_state=7)
    noise = dataclasses.replace(volume_noise(density), **over)
    return synthesize(
        registry.reset_index(drop=True),
        seed=11,
        coverage=0.85,
        hidden=1500,
        no_npi=300,
        pairs=50,
        noise=noise,
    )


def score(predictions: pd.DataFrame, data: Dataset) -> dict[str, float]:
    """Coverage, correct and wrong rates after the default threshold and margin."""
    row = metrics(decide(predictions, THRESHOLD, MIN_MARGIN), data.answer_key).iloc[0]
    return {
        k: round(float(row[k]), 4) for k in ("coverage", "correct_rate", "wrong_rate")
    }


def peak_gb() -> float | None:
    """Peak memory of this process in GB, or None where it cannot be read (Windows)."""
    if sys.platform == "win32":
        return None
    import resource  # Unix only

    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576, 2)


def run_sweep(args: argparse.Namespace) -> dict[str, Any]:
    """Score both approaches on one configuration."""
    density, over = CONFIGS[args.config]
    data = make_dataset(args.registry, args.providers, density, over)
    out: dict[str, Any] = {
        "config": args.config,
        "records_per_provider": density,
        "overrides": over,
        "pool_records": len(data.source_records),
    }
    for approach in APPROACHES:
        matcher = build_matcher(approach, data.source_records, data.npi_registry)
        out[approach] = {
            "hidden": score(matcher.predict(data.hidden_npi_test), data),
            "no_npi": score(matcher.predict(data.no_npi_test), data),
        }
    out["peak_gb"] = peak_gb()
    return out


def pollute(data: Dataset, share: float, fraction: float) -> tuple[pd.DataFrame, int]:
    """
    Give ``share`` of the providers one wrong NPI on ``fraction`` of their records.

    Returns the changed source records and how many hidden-NPI test records belong to
    an affected provider.
    """
    rng = random.Random(5)  # noqa: S311  (not for security)
    truth = dict(
        zip(data.pool_truth["record_id"], data.pool_truth["true_npi"], strict=True)
    )
    npis = sorted(set(truth.values()))
    bad = set(rng.sample(npis, int(share * len(npis))))
    donor = {n: rng.choice([x for x in npis if x != n]) for n in bad}
    pool = data.source_records
    flipped = [
        (
            donor[truth[rid]]
            if truth.get(rid) in bad and npi and rng.random() < fraction
            else npi
        )
        for rid, npi in zip(pool["record_id"], pool["npi"], strict=True)
    ]
    changed = pd.DataFrame({str(c): pool[c].to_numpy() for c in pool.columns})
    changed["npi"] = flipped
    keyed = dict(
        zip(data.answer_key["record_id"], data.answer_key["true_npi"], strict=True)
    )
    affected = sum(keyed[r] in bad for r in data.hidden_npi_test["record_id"])
    return changed, affected


def run_correlated(args: argparse.Namespace) -> dict[str, Any]:
    """Score the pool alone and the full ensemble when errors repeat."""
    data = make_dataset(args.registry, args.providers, 30, {})
    pool, affected = pollute(data, share=0.03, fraction=args.fraction)
    out: dict[str, Any] = {
        "wrong_npi_on_share_of_records": args.fraction,
        "affected_test_records": affected,
    }
    tests = data.hidden_npi_test
    out["pool-plain"] = score(pool_matcher(pool).predict(tests), data)
    out["pool-vote"] = score(pool_matcher(pool, vote_ratio=3.0).predict(tests), data)
    for approach in APPROACHES:
        out[approach] = score(
            build_matcher(approach, pool, data.npi_registry).predict(tests), data
        )
    return out


def main() -> None:
    """Run one study and append its result to ``--out``."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("sweep", "correlated"):
        p = sub.add_parser(name)
        p.add_argument("--registry", type=Path, required=True)
        p.add_argument("--providers", type=int, default=20000)
        p.add_argument("--out", type=Path, default=Path("outputs/density_study.jsonl"))
    sub.choices["sweep"].add_argument(
        "--config", choices=sorted(CONFIGS), required=True
    )
    sub.choices["correlated"].add_argument("--fraction", type=float, default=0.8)
    args = parser.parse_args()
    result = run_sweep(args) if args.mode == "sweep" else run_correlated(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a") as handle:
        handle.write(json.dumps(result) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
