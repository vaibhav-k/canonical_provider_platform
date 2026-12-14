"""
Load data and build an approach by name.

This is the one place that knows how each approach is assembled from the pieces in
``matchers`` and ``learned``. The command line and any notebook should go through
``build_matcher`` rather than assembling matchers by hand.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .abstain import GuardedMatcher
from .learned import (
    MODELS,
    LearnedScorer,
    ModelName,
    pairs_from_labelled,
    pairs_from_valid_npis,
)
from .matchers import EnsembleMatcher, Matcher, pool_matcher, registry_matcher
from .scoring import rule_scorer

# Approaches that use the hand-weighted rules.
RULE_APPROACHES = ("registry", "pool", "ensemble", "ensemble-plus")
# Approaches that train a classifier to do the scoring.
ML_APPROACHES = ("ml-labelled", "ml-distant")
# The ensemble-plus predictions with a learned estimate of whether each is right.
GUARDED_APPROACHES = ("ensemble-guarded",)
# Every approach name ``build_matcher`` accepts.
APPROACHES = RULE_APPROACHES + ML_APPROACHES + GUARDED_APPROACHES


def read_csv(path: Path) -> pd.DataFrame:
    """
    Read a CSV with every column as text and no value turned into NaN.

    Keeping NPIs, ZIP codes and phone numbers as text avoids losing leading zeros, and
    empty cells stay empty strings.
    """
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def build_matcher(
    approach: str,
    pool: pd.DataFrame,
    registry: pd.DataFrame,
    labelled_pairs: pd.DataFrame | None = None,
    model: ModelName = "logreg",
    exclude_npis: frozenset[str] = frozenset(),
) -> Matcher:
    """
    Build one of the approaches.

    * ``registry``: compare against the registry only.
    * ``pool``: copy from source records that already carry a valid NPI.
    * ``ensemble``: registry and pool together, with the rule scorer.
    * ``ensemble-plus``: the ensemble with the improved rule scorer (vetoes, and
      explained moves and name changes).
    * ``ml-labelled``: the ensemble with a classifier trained on ``labelled_pairs``.
    * ``ml-distant``: the same, trained from pool records that already carry a valid
      NPI, so it needs no hand labels.
    * ``ensemble-guarded``: ensemble-plus predictions whose score is a learned estimate
      of the chance they are right (see ``abstain``); trained from pool records that
      carry a valid NPI, so it needs no hand labels.

    Args:
        approach: One of ``APPROACHES``.
        pool: Source records; some carry a valid NPI and serve as the reference pool.
        registry: The registry, one row per NPI.
        labelled_pairs: Hand-labelled pairs (``record_id_a``, ``record_id_b``,
            ``label``); required by ``ml-labelled`` only.
        model: Classifier for the ``ml-*`` approaches; ignored by the others.
        exclude_npis: NPIs ``ensemble-guarded`` must not train on (an evaluation
            passes its test providers); ignored by the others.

    Returns:
        A matcher whose ``predict`` returns ``PREDICTION_COLUMNS``.

    Raises:
        ValueError: For an unknown approach or model, or for ``ml-labelled`` without
            ``labelled_pairs``.
    """
    if approach == "registry":
        return registry_matcher(registry)
    if approach == "pool":
        return pool_matcher(pool)
    if approach == "ensemble":
        return EnsembleMatcher([registry_matcher(registry), pool_matcher(pool)])
    if approach == "ensemble-plus":
        scorer = rule_scorer(plus=True)
        return EnsembleMatcher(
            [registry_matcher(registry, scorer), pool_matcher(pool, scorer)],
            name="ensemble-plus",
        )
    if approach in ML_APPROACHES:
        if model not in MODELS:
            raise ValueError(f"Unknown model {model!r}; choose from {MODELS}")
        if approach == "ml-labelled":
            if labelled_pairs is None:
                raise ValueError(
                    "ml-labelled needs labelled_pairs.csv in the data folder"
                )
            pairs, labels = pairs_from_labelled(labelled_pairs, pool)
        else:
            pairs, labels = pairs_from_valid_npis(pool, registry)
        scorer = LearnedScorer(model).fit(pairs, labels)
        matcher = EnsembleMatcher(
            [
                registry_matcher(registry, scorer, name=f"registry-{approach}"),
                pool_matcher(pool, scorer, name=f"pool-{approach}"),
            ]
        )
        matcher.name = f"{approach}-{model}"
        return matcher
    if approach == "ensemble-guarded":
        return GuardedMatcher(registry, pool, exclude_npis=exclude_npis)
    raise ValueError(f"Unknown approach {approach!r}; choose from {APPROACHES}")


def load_data_dir(data_dir: Path) -> dict[str, pd.DataFrame]:
    """
    Read the CSV files the synthetic dataset ships with.

    ``source_records.csv``, ``npi_registry.csv`` and ``answer_key.csv`` must exist.
    ``labelled_pairs.csv`` is read if present, and is needed only by ``ml-labelled``.
    The two test files are read separately by the command line.

    Returns:
        A dict from file stem (for example ``"npi_registry"``) to its table.
    """
    data = {
        name: read_csv(data_dir / f"{name}.csv")
        for name in ("source_records", "npi_registry", "answer_key")
    }
    labelled = data_dir / "labelled_pairs.csv"
    if labelled.exists():
        data["labelled_pairs"] = read_csv(labelled)
    return data
