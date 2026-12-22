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
from .adjudicate import LLMAdjudicator
from .defaults import MIN_MARGIN, THRESHOLD
from .embedding import EmbeddingMatcher
from .learned import (
    MODELS,
    LearnedScorer,
    ModelName,
    pairs_from_labelled,
    pairs_from_valid_npis,
)
from .llm import LLMClient
from .matchers import (
    EnsembleMatcher,
    Matcher,
    ensemble_plus,
    pool_matcher,
    registry_matcher,
    registry_reference,
)
from .normalize import prepare
from .npi import is_valid_npi
from .settings import AdjudicatorSettings

# Approaches that use the hand-weighted rules.
RULE_APPROACHES = ("registry", "pool", "ensemble", "ensemble-plus", "ensemble-vote")
# Approaches that train a classifier to do the scoring.
ML_APPROACHES = ("ml-labelled", "ml-distant")
# The ensemble-plus predictions with a learned estimate of whether each is right.
GUARDED_APPROACHES = ("ensemble-guarded",)
# Every offline approach: these need no Azure resources and run by default.
APPROACHES = RULE_APPROACHES + ML_APPROACHES + GUARDED_APPROACHES
# Approaches that call Azure OpenAI (``ensemble-llm`` the chat deployment, ``embedding``
# the embeddings deployment). They are never run by default; ask for them by name.
AZURE_APPROACHES = ("ensemble-llm", "embedding")


def read_csv(path: Path) -> pd.DataFrame:
    """
    Read a CSV with every column as text and no value turned into NaN.

    Keeping NPIs, ZIP codes and phone numbers as text avoids losing leading zeros, and
    empty cells stay empty strings.
    """
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def build_embedding(
    pool: pd.DataFrame, registry: pd.DataFrame, client: LLMClient
) -> EmbeddingMatcher:
    """
    Embed every registry row and every pool row with a valid NPI, once.

    This is the reference the ``embedding`` approach and ``--recall-embedding`` search.
    It costs one request per batch of reference rows.
    """
    reference = [r for r in prepare(registry_reference(registry)) if r["npi"]] + [
        r for r in prepare(pool) if is_valid_npi(r["npi"])
    ]
    return EmbeddingMatcher(reference, client)


def _build_azure(
    approach: str,
    pool: pd.DataFrame,
    registry: pd.DataFrame,
    client: LLMClient | None,
    threshold: float,
    min_margin: float,
    adjudicator: AdjudicatorSettings | None,
) -> Matcher:
    """Build ``ensemble-llm`` or ``embedding``; both need a model ``client``."""
    if client is None:
        raise ValueError(f"{approach} needs a model client (Azure OpenAI settings)")
    if approach == "embedding":
        return build_embedding(pool, registry, client)
    parts = ensemble_plus(registry, pool)
    return LLMAdjudicator(
        parts.ensemble,
        parts.registry,
        parts.pool,
        client,
        threshold=threshold,
        min_margin=min_margin,
        settings=adjudicator,
    )


def _build_rule(approach: str, pool: pd.DataFrame, registry: pd.DataFrame) -> Matcher:
    """Build one of the ``RULE_APPROACHES``."""
    if approach == "registry":
        return registry_matcher(registry)
    if approach == "pool":
        return pool_matcher(pool)
    if approach == "ensemble":
        return EnsembleMatcher([registry_matcher(registry), pool_matcher(pool)])
    return ensemble_plus(registry, pool, votes=approach == "ensemble-vote").ensemble


def build_matcher(
    approach: str,
    pool: pd.DataFrame,
    registry: pd.DataFrame,
    labelled_pairs: pd.DataFrame | None = None,
    model: ModelName = "logreg",
    exclude_npis: frozenset[str] = frozenset(),
    client: LLMClient | None = None,
    threshold: float = THRESHOLD,
    min_margin: float = MIN_MARGIN,
    adjudicator: AdjudicatorSettings | None = None,
) -> Matcher:
    """
    Build one of the approaches.

    * ``registry``: compare against the registry only.
    * ``pool``: copy from source records that already carry a valid NPI.
    * ``ensemble``: registry and pool together, with the rule scorer.
    * ``ensemble-plus``: the ensemble with the improved rule scorer (vetoes, and
      explained moves and name changes).
    * ``ensemble-vote``: ensemble-plus, but the pool counts the records behind each NPI,
      so one stray record carrying another provider's NPI no longer blocks an answer.
    * ``ml-labelled``: the ensemble with a classifier trained on ``labelled_pairs``.
    * ``ml-distant``: the same, trained from pool records that already carry a valid
      NPI, so it needs no hand labels.
    * ``ensemble-guarded``: ensemble-plus predictions whose score is a learned estimate
      of the chance they are right (see ``abstain``); trained from pool records that
      carry a valid NPI, so it needs no hand labels.
    * ``ensemble-llm``: ensemble-plus, with the predictions that would be rejected at
      ``threshold`` and ``min_margin`` settled by the chat deployment (see
      ``adjudicate``). Needs ``client``.
    * ``embedding``: nearest neighbour by embedding similarity (see ``embedding``).
      Needs ``client``.

    Args:
        approach: One of ``APPROACHES`` or ``AZURE_APPROACHES``.
        pool: Source records; some carry a valid NPI and serve as the reference pool.
        registry: The registry, one row per NPI.
        labelled_pairs: Hand-labelled pairs (``record_id_a``, ``record_id_b``,
            ``label``); required by ``ml-labelled`` only.
        model: Classifier for the ``ml-*`` approaches; ignored by the others.
        exclude_npis: NPIs ``ensemble-guarded`` must not train on (an evaluation
            passes its test providers); ignored by the others.
        client: Model service for the Azure approaches; ignored by the others.
        threshold: The score ``ensemble-llm`` treats as accepted; ignored by the others.
        min_margin: The margin ``ensemble-llm`` treats as accepted; ignored by the
            others.
        adjudicator: Prompt, candidate count, minimum score and confidence scores for
            ``ensemble-llm`` (from ``.env``); defaults are used when ``None``.

    Returns:
        A matcher whose ``predict`` returns ``PREDICTION_COLUMNS``.

    Raises:
        ValueError: For an unknown approach or model, for ``ml-labelled`` without
            ``labelled_pairs``, or for an Azure approach without ``client``.
    """
    if approach in RULE_APPROACHES:
        return _build_rule(approach, pool, registry)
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
    if approach in AZURE_APPROACHES:
        return _build_azure(
            approach, pool, registry, client, threshold, min_margin, adjudicator
        )
    raise ValueError(
        f"Unknown approach {approach!r}; choose from {APPROACHES + AZURE_APPROACHES}"
    )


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
