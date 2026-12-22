"""Compare ways of recovering missing NPIs on the hidden-NPI and no-NPI test files."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .adjudicate import describe_prompt
from .defaults import MAX_WRONG_RATE, MIN_MARGIN, SWEEP_THRESHOLDS, THRESHOLD
from .evaluate import (
    choose_operating_point,
    confidence_intervals,
    decide,
    flag_deactivated,
    metrics,
    split_records,
    threshold_sweep,
)
from .learned import MODELS
from .llm import AzureClient, BudgetedClient, check_deployments
from .matchers import Matcher, ensemble_plus, top_across
from .pipeline import (
    APPROACHES,
    AZURE_APPROACHES,
    build_embedding,
    build_matcher,
    load_data_dir,
    read_csv,
)
from .recall import (
    KS,
    interleave,
    ranked_npis,
    reachable_npis,
    recall_table,
)
from .settings import AzureSettings, SettingsError, load_settings
from .stress import PRESETS, stress_data

# The two test files, keyed by the name shown in the output.
TEST_FILES = {"hidden_npi": "hidden_npi_test.csv", "no_npi": "no_npi_test.csv"}


def _fmt(df: pd.DataFrame) -> str:
    """Format a results table as plain text with three decimals."""
    return df.to_string(index=False, float_format=lambda x: f"{x:.3f}")


def _report(
    raw: pd.DataFrame,
    answer_key: pd.DataFrame,
    registry: pd.DataFrame,
    args: argparse.Namespace,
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
    decided = flag_deactivated(decide(raw, threshold, min_margin), registry)
    print(_fmt(metrics(decided, answer_key)))
    if args.slice_by:
        print(_fmt(metrics(decided, answer_key, by=args.slice_by)))
    if args.intervals:
        print("95% intervals (Wilson):")
        print(_fmt(confidence_intervals(decided, answer_key)))
    if args.sweep:
        sweep = threshold_sweep(raw, answer_key, list(SWEEP_THRESHOLDS), min_margin)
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
    deployment). ``--recall embedding`` needs the embeddings deployment only, and
    plain ``--recall`` makes no Azure request.
    """
    chosen = [a for a in args.approaches if a in AZURE_APPROACHES]
    if args.check_azure:
        return _load_settings(args, ("chat", "embedding"))
    if args.recall == "embedding":
        return _load_settings(args, ("embedding",))
    if not chosen or args.recall:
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


def build_parser() -> argparse.ArgumentParser:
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
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--min-margin", type=float, default=MIN_MARGIN)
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
        default=MAX_WRONG_RATE,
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
    parser.add_argument(
        "--recall",
        nargs="?",
        const="blocking",
        choices=["blocking", "embedding"],
        help=(
            "report how often the true NPI is among the top candidates, then exit; "
            "'embedding' also tries embedding retrieval (needs the Azure embeddings "
            "deployment)"
        ),
    )
    return parser


def _recall(
    registry: pd.DataFrame,
    pool: pd.DataFrame,
    answer_key: pd.DataFrame,
    tests: dict[str, pd.DataFrame],
    client: BudgetedClient | None,
) -> None:
    """
    Print retrieval recall for each test file (see ``npifinder.recall``).

    The registry and pool matchers give the blocking candidates. With
    ``--recall embedding`` the embedding matcher is added, along with the two merged by
    alternating ranks, which holds the same number of candidates as one source.
    """
    blocking = ensemble_plus(registry, pool).sources
    embedder = build_embedding(pool, registry, client) if client else None
    reachable = reachable_npis(registry, pool)
    key: dict[str, str] = {}
    for rid, npi in zip(
        answer_key["record_id"].tolist(),
        answer_key["true_npi"].tolist(),
        strict=True,
    ):
        key[str(rid)] = str(npi)
    for name, records in tests.items():
        found = ranked_npis(top_across(blocking, records, max(KS)))
        sources = {"blocking (registry + pool)": found}
        if embedder:
            similar = ranked_npis(embedder.top_candidates(records, max(KS)))
            sources["embedding"] = similar
            sources["blocking and embedding, alternating"] = interleave(found, similar)
        truth = {str(r): key[str(r)] for r in records["record_id"].tolist()}
        print(f"\n== candidate recall on {name} ({len(truth)} records)")
        print(_fmt(recall_table(sources, truth, reachable)))
    if client:
        print(f"\nmodel requests used: {client.calls} of {client.max_calls}")


def _apply_stress(
    args: argparse.Namespace,
    data: dict[str, pd.DataFrame],
    tests: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """
    Return the registry, pool and test frames, degraded if ``--stress`` asks for it.

    With a stress level it also prints the share of test records whose true NPI is still
    in the registry or the pool, the ceiling for the correct rate.
    """
    registry, pool = data["npi_registry"], data["source_records"]
    if args.stress == "none":
        return registry, pool, tests
    stressed = stress_data(
        PRESETS[args.stress],
        registry=registry,
        pool=pool,
        tests=tests,
        answer_key=data["answer_key"],
        seed=args.seed,
    )
    print(
        f"stress '{args.stress}' (seed {args.seed}): "
        f"{stressed.recoverable:.1%} of test records still have their true NPI "
        "in the registry or the pool; that is the ceiling for correct rate."
    )
    return stressed.registry, stressed.pool, stressed.tests


def _score_tests(
    approach: str,
    matcher: Matcher,
    tests: dict[str, pd.DataFrame],
    answer_key: pd.DataFrame,
    registry: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    """Score one approach on each test file, skipping a file with no records."""
    for test_name, records in tests.items():
        print(f"\n== {approach} on {test_name}")
        if records.empty:
            print(f"{test_name}: no records")
            continue
        decided = _report(matcher.predict(records), answer_key, registry, args)
        if args.output_dir:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            decided.to_csv(args.output_dir / f"{approach}_{test_name}.csv", index=False)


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
    args = build_parser().parse_args(argv)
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
    registry, pool, tests = _apply_stress(args, data, tests)
    if args.recall:
        _recall(registry, pool, data["answer_key"], tests, client)
        return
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
        _score_tests(approach, matcher, tests, data["answer_key"], registry, args)
        if getattr(matcher, "stopped_early", False):
            print(
                "warning: request budget used up; the rest kept their base predictions"
            )
    if client is not None:
        print(f"\nmodel requests used: {client.calls} of {client.max_calls}")


if __name__ == "__main__":
    main()
