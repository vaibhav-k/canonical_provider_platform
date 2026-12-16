"""
Learned matchers: a classifier over the same similarity features the rule scorer uses.

The classifier answers "is this record the same provider as this candidate?" and its
probability replaces the hand-set weights. Two ways to get training labels:

* ``pairs_from_labelled``: pairs a person has labelled match or non-match (the SOW
  provides up to 500 hand-labelled hard-case pairs).
* ``pairs_from_valid_npis``: no hand labels. A record that already carries a valid NPI
  is a known match for the registry row with that NPI, and its look-alikes are
  non-matches.

Only the scoring step is learned. Candidate search, the margin rule and the threshold
are the same as in the rule-based approaches, so any difference in results comes from
the scorer. In testing on the synthetic data the learned scorers did not beat the
hand-tuned rules; see ``docs/results.md``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, Protocol, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from .matchers import BlockIndex, registry_reference, same_state
from .normalize import Row, prepare
from .npi import is_valid_npi
from .scoring import COMPARATORS, align_names, rule_scorer

# The classifiers on offer: logistic regression, or gradient-boosted trees.
ModelName = Literal["logreg", "gbm"]
MODELS: tuple[ModelName, ...] = ("logreg", "gbm")
# Two normalised records to be compared.
Pair = tuple[Row, Row]


def pair_features(a: Row, b: Row) -> list[float]:
    """
    Turn a pair of records into the numbers the classifier learns from.

    For each field in ``COMPARATORS`` (in that order) two values are returned: the
    similarity (0 when a side is missing) and a flag that is 1 when it was missing.
    The flag lets the model tell "no information" apart from "clearly different".

    A record whose first and last names were swapped is compared the way the rule
    scorer does, with the names put right first (see ``scoring.align_names``).

    Returns:
        A list of ``2 * len(COMPARATORS)`` numbers, each between 0 and 1.
    """
    a = align_names(a, b)
    values: list[float] = []
    for compare in COMPARATORS.values():
        similarity = compare(a, b)
        values.append(0.0 if similarity is None else similarity)
        values.append(1.0 if similarity is None else 0.0)
    return values


class Classifier(Protocol):
    """The slice of the scikit-learn estimator API this module relies on."""

    def fit(self, features: object, labels: object) -> object: ...

    def predict_proba(self, features: object) -> NDArray[np.float64]: ...


class LearnedScorer:
    """
    A trained pair classifier that can be plugged into a ``ReferenceMatcher``.

    Call ``fit`` once with labelled pairs, then use the object as a scorer: calling it
    with a record and its candidates returns the probability that each candidate is
    the same provider. It has the same signature as ``scoring.rule_scorer``'s result.
    """

    def __init__(self, model: ModelName = "logreg", seed: int = 0) -> None:
        """
        Create an untrained scorer.

        Args:
            model: ``"logreg"`` is simple and stable. ``"gbm"`` is more flexible, but
                gave more confident wrong answers in testing.
            seed: Random seed for the tree model, for repeatable runs.

        Raises:
            ValueError: If ``model`` is not one of ``MODELS``.
        """
        if model == "logreg":
            self._model: Classifier = cast(
                "Classifier", LogisticRegression(max_iter=1000)
            )
        elif model == "gbm":
            self._model = cast(
                "Classifier",
                HistGradientBoostingClassifier(
                    max_depth=3, max_iter=100, random_state=seed
                ),
            )
        else:
            raise ValueError(f"Unknown model {model!r}; choose from {MODELS}")

    def fit(self, pairs: Sequence[Pair], labels: Sequence[int]) -> LearnedScorer:
        """
        Train on labelled pairs.

        Args:
            pairs: Two normalised records per example.
            labels: 1 where the pair is the same provider, 0 where it is not.

        Returns:
            ``self``, so ``LearnedScorer().fit(...)`` can be passed straight on.

        Raises:
            ValueError: If the lengths differ, or only one class is present.
        """
        if len(pairs) != len(labels):
            raise ValueError("pairs and labels must be the same length")
        if len(set(labels)) < 2:
            raise ValueError("training needs both matches and non-matches")
        features = np.array([pair_features(a, b) for a, b in pairs])
        self._model.fit(features, np.array(labels))
        return self

    def __call__(self, record: Row, candidates: Sequence[Row]) -> list[float]:
        """Return, for each candidate, the probability it is the same provider."""
        features = np.array([pair_features(record, row) for row in candidates])
        probabilities = self._model.predict_proba(features)[:, 1]
        return [float(p) for p in probabilities.tolist()]


def pairs_from_labelled(
    labelled: pd.DataFrame, pool: pd.DataFrame
) -> tuple[list[Pair], list[int]]:
    """
    Turn a table of labelled record pairs into training pairs.

    ``labelled`` needs ``record_id_a``, ``record_id_b`` and ``label`` (match or
    non_match). The record ids must exist in ``pool``.
    """
    by_id = {row["record_id"]: row for row in prepare(pool)}
    ids = set(labelled["record_id_a"]) | set(labelled["record_id_b"])
    missing = sorted(ids - set(by_id))
    if missing:
        raise ValueError(
            f"{len(missing)} labelled record ids not in the pool, e.g. {missing[:3]}"
        )
    pairs = [
        (by_id[a], by_id[b])
        for a, b in zip(labelled["record_id_a"], labelled["record_id_b"], strict=True)
    ]
    labels = [int(label == "match") for label in labelled["label"]]
    return pairs, labels


def _hardest_first(scores: Sequence[float]) -> list[int]:
    """Return indices of ``scores`` from highest to lowest (numpy's tie order)."""
    ranked = np.argsort(np.asarray(scores, dtype=float))  # pyright: ignore[reportUnknownMemberType]
    return [int(i) for i in ranked[::-1].tolist()]  # pyright: ignore[reportUnknownMemberType]


def pairs_from_valid_npis(
    pool: pd.DataFrame, registry: pd.DataFrame, negatives_per_record: int = 4
) -> tuple[list[Pair], list[int]]:
    """
    Build training pairs without hand labels.

    For each pool record whose valid NPI is in the registry, the registry row with that
    NPI is a match. The ``negatives_per_record`` most similar registry rows with a
    different NPI are non-matches, so the model learns from hard cases. A small share of
    source NPIs belong to the wrong provider, which adds a little label noise.
    """
    reference = [r for r in prepare(registry_reference(registry)) if r["npi"]]
    blocks = BlockIndex(reference)
    by_npi = {row["npi"]: row for row in reference}
    rule = rule_scorer()
    pairs: list[Pair] = []
    labels: list[int] = []
    for record in prepare(pool):
        if not is_valid_npi(record["npi"]) or record["npi"] not in by_npi:
            continue
        pairs.append((record, by_npi[record["npi"]]))
        labels.append(1)
        rivals = [
            reference[i]
            for i in blocks.candidates(record)
            if reference[i]["npi"] != record["npi"] and same_state(record, reference[i])
        ]
        if rivals:
            scores = rule(record, rivals)
            order = _hardest_first(scores)
            for i in order[:negatives_per_record]:
                pairs.append((record, rivals[i]))
                labels.append(0)
    return pairs, labels
