"""Compare ways of recovering missing NPIs on the hidden-NPI and no-NPI test files."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .adjudicate import describe_prompt
from .evaluate import (
    choose_operating_point,
    confidence_intervals,
    decide,
    metrics,
    split_records,
    threshold_sweep,
)
from .learned import MODELS
from .llm import AzureClient, BudgetedClient, check_deployments
from .pipeline import (
    APPROACHES,
    AZURE_APPROACHES,
    build_matcher,
    load_data_dir,
    read_csv,
)
from .settings import AzureSettings, SettingsError, load_settings
from .stress import PRESETS, stress_data

# The two test files, keyed by the name shown in the output.
TEST_FILES = {"hidden_npi": "hidden_npi_test.csv", "no_npi": "no_npi_test.csv"}


def _fmt(df: pd.DataFrame) -> str:
    """Format a results table as plain text with three decimals."""
    return df.to_string(index=False, float_format=lambda x: f"{x:.3f}")


def _report(
    raw: pd.DataFrame, answer_key: pd.DataFrame, args: argparse.Namespace
) -> pd.DataFrame:
    """
    Print the metrics for one approach on one test file and return its decisions.

    With ``--tune`` the records are split in two. The threshold and margin are chosen
    on the tuning half (most correct answers within the wrong-rate budget) and the
    figures are reported on the locked half only.
    """
    threshold, min_margin = args.threshold, args.min_margin
    if args.tune:
        tune, raw = split_records(raw, seed=args.seed)
        point = choose_operating_point(
            tune, answer_key, max_wrong_rate=args.max_wrong_rate
        )
        threshold, min_margin = point.threshold, point.min_margin
        print(
            f"tuned on {len(tune)} records: threshold {threshold}, margin {min_margin} "
            f"(tuning correct {point.correct_rate:.3f}, wrong {point.wrong_rate:.3f}); "
            f"reporting on the other {len(raw)}"
        )
    else:
        print(f"threshold {threshold}, margin {min_margin}")
    decided = decide(raw, threshold, min_margin)
    print(_fmt(metrics(decided, answer_key)))
    if args.slice_by:
        print(_fmt(metrics(decided, answer_key, by=args.slice_by)))
    if args.intervals:
        print("95% intervals (Wilson):")
        print(_fmt(confidence_intervals(decided, answer_key)))
    if args.sweep:
        sweep = threshold_sweep(
            raw, answer_key, [0.75, 0.8, 0.85, 0.9, 0.95], min_margin
        )
        print(_fmt(sweep))
    return decided


def _load_settings(args: argparse.Namespace, need: tuple[str, ...]) -> AzureSettings:
    """
    Read the Azure settings for ``need`` from ``--env-file`` and the environment.

    Problems are reported as one readable line and exit code 1 instead of a traceback.
    """
    try:
        return load_settings(dotenv=args.env_file, need=need)
    except SettingsError as exc:
        raise SystemExit(f"Azure OpenAI settings: {exc} (see .env.example)") from exc


def _azure_settings(args: argparse.Namespace) -> AzureSettings | None:
    """
    The settings a run needs, or ``None`` if it makes no Azure request.

    ``--check-azure`` needs both deployments; otherwise only the ones the chosen Azure
    approaches use (``ensemble-llm`` the chat deployment, ``embedding`` the embeddings
    deployment).
    """
    chosen = [a for a in args.approaches if a in AZURE_APPROACHES]
    if args.check_azure:
        return _load_settings(args, ("chat", "embedding"))
    if not chosen:
        return None
    need = {"chat" if a == "ensemble-llm" else "embedding" for a in chosen}
    return _load_settings(args, tuple(sorted(need)))


def _budgeted(settings: AzureSettings | None) -> BudgetedClient | None:
    """The Azure client wrapped in its request budget, or ``None`` without settings."""
    if settings is None:
        return None
    return BudgetedClient(
        AzureClient(settings), settings.max_calls, settings.embed_batch
    )


def _parser() -> argparse.ArgumentParser:
    """Define the command-line options."""
    parser = argparse.ArgumentParser(prog="npifinder", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--approaches",
        nargs="+",
        default=list(APPROACHES),
        choices=APPROACHES + AZURE_APPROACHES,
        help="approaches to run; the Azure ones (ensemble-llm, embedding) are opt-in",
    )
    parser.add_argument(
        "--model",
        choices=MODELS,
        default="logreg",
        help="classifier for the ml-* approaches",
    )
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--min-margin", type=float, default=0.03)
    parser.add_argument(
        "--slice",
        dest="slice_by",
        choices=["quality_tier", "case_type"],
        help="also report results split by this answer-key column",
    )
    parser.add_argument(
        "--sweep", action="store_true", help="show the threshold trade-off"
    )
    parser.add_argument(
        "--stress",
        choices=list(PRESETS),
        default="none",
        help="degrade the registry, pool and test records (see stress.py)",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="seed for --stress and --tune"
    )
    parser.add_argument(
        "--intervals",
        action="store_true",
        help="add 95%% confidence intervals for coverage, correct and wrong rate",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="choose threshold and margin on half the records, report on the rest",
    )
    parser.add_argument(
        "--max-wrong-rate",
        type=float,
        default=0.005,
        help="wrong-rate budget used by --tune",
    )
    parser.add_argument("--output-dir", type=Path, help="write predictions as CSV here")
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="settings file for the Azure approaches (see .env.example)",
    )
    parser.add_argument(
        "--check-azure",
        action="store_true",
        help="call both Azure OpenAI deployments once, report, and exit",
    )
    parser.add_argument(
        "--show-prompt",
        action="store_true",
        help="print the instructions and settings ensemble-llm would use, and exit",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """
    Run the chosen approaches on both test files and print the results.

    For each approach and test file it prints coverage, precision, correct rate and
    wrong rate. ``--slice`` adds the same split by a column of the answer key,
    ``--sweep`` adds the threshold trade-off, ``--intervals`` adds confidence
    intervals, ``--tune`` picks the threshold on a separate half of the records,
    ``--stress`` makes the data harder, and ``--output-dir`` saves the predictions
    as CSV. ``--check-azure`` and ``--show-prompt`` print and exit without running
    the comparison.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv`` (a list is for tests).
    """
    args = _parser().parse_args(argv)
    if args.show_prompt:
        print(describe_prompt(_load_settings(args, ()).adjudicator))
        return
    settings = _azure_settings(args)
    client = _budgeted(settings)
    if args.check_azure and client is not None:
        print("\n".join(check_deployments(client)))
        return
    data = load_data_dir(args.data_dir)
    tests = {
        name: read_csv(args.data_dir / filename)
        for name, filename in TEST_FILES.items()
    }
    registry, pool = data["npi_registry"], data["source_records"]
    if args.stress != "none":
        stressed = stress_data(
            PRESETS[args.stress],
            registry=registry,
            pool=pool,
            tests=tests,
            answer_key=data["answer_key"],
            seed=args.seed,
        )
        registry, pool, tests = stressed.registry, stressed.pool, stressed.tests
        print(
            f"stress '{args.stress}' (seed {args.seed}): "
            f"{stressed.recoverable:.1%} of test records still have their true NPI "
            "in the registry or the pool; that is the ceiling for correct rate."
        )
    # The guarded approach trains on pool records; keep the test providers out of it.
    held_out = frozenset(str(n) for n in data["answer_key"]["true_npi"].tolist())
    for approach in args.approaches:
        matcher = build_matcher(
            approach,
            pool,
            registry,
            labelled_pairs=data.get("labelled_pairs"),
            model=args.model,
            exclude_npis=held_out,
            client=client,
            threshold=args.threshold,
            min_margin=args.min_margin,
            adjudicator=settings.adjudicator if settings else None,
        )
        for test_name, records in tests.items():
            raw = matcher.predict(records)
            print(f"\n== {approach} on {test_name}")
            decided = _report(raw, data["answer_key"], args)
            if args.output_dir:
                args.output_dir.mkdir(parents=True, exist_ok=True)
                decided.to_csv(
                    args.output_dir / f"{approach}_{test_name}.csv", index=False
                )
        if getattr(matcher, "stopped_early", False):
            print(
                "warning: request budget used up; the rest kept their base predictions"
            )
    if client is not None:
        print(f"\nmodel requests used: {client.calls} of {client.max_calls}")


if __name__ == "__main__":
    main()
