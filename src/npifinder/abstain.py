"""
Learn when to answer and when to abstain.

The rule matchers report a score and a margin, and ``evaluate.decide`` accepts a
prediction when both clear a fixed bar. That bar cannot tell "the best candidate is
clearly the right provider" from "the right provider is not in the reference at all,
and this is the closest look-alike". On messy data (see ``stress``) most wrong merges
are the second kind.

``GuardedMatcher`` keeps the ensemble-plus predictions and replaces the score with an
estimate of how likely the prediction is to be right. A small classifier produces the
estimate from signals the rules throw away: how much evidence was actually compared,
how crowded the surname is, whether the registry and the pool agree, and so on.

Training needs no hand labels. Pool records that already carry a valid NPI are treated
as unlabelled test records: their NPI is hidden, they are taken out of the pool, and
the data is degraded at several levels with ``stress``. The hidden NPI says whether
the matcher got each one right. In production the same recipe would use Perspecta's
verified records.
"""

from __future__ import annotations

import random
from typing import cast

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .learned import Classifier
from .matchers import (
    PREDICTION_COLUMNS,
    EnsembleMatcher,
    ReferenceMatcher,
    pool_matcher,
    prediction_lookup,
    registry_matcher,
    registry_reference,
    require_unique_ids,
)
from .normalize import Row, prepare
from .npi import is_valid_npi
from .scoring import COMPARATORS, WEIGHTS, rule_scorer
from .stress import PRESETS, as_dicts, rows_to_frame, stress_data

# What the classifier sees for each record, in this order.
FEATURES = (
    "score",  # ensemble score and margin
    "margin",
    "registry_score",  # the registry matcher on its own
    "registry_margin",
    "pool_score",  # the pool matcher on its own
    "pool_margin",
    "sources_agree",  # registry and pool propose the same NPI
    "pool_has_answer",
    "evidence",  # total weight of the fields that could be compared
    "fields_agreeing",  # how many of those agree closely
    "surname_crowd",  # registry rows with the same surname and state
    "no_contact",  # the record has neither a phone nor a street
)

# Degradation levels used to build training data, so the classifier sees clean and
# messy conditions alike. Training on clean data alone made it overconfident.
TRAINING_LEVELS = ("none", "mild", "realistic", "harsh")


def _evidence(record: Row, reference: Row | None) -> tuple[float, float]:
    """Return the weight of the comparable fields and how many agree (>= 0.9)."""
    if reference is None:
        return 0.0, 0.0
    weight = agreeing = 0.0
    for field, compare in COMPARATORS.items():
        similarity = compare(record, reference)
        if similarity is not None:
            weight += WEIGHTS[field]
            agreeing += similarity >= 0.9
    return weight, agreeing


class Signals:
    """Computes the classifier's input features for a batch of records."""

    def __init__(self, registry: pd.DataFrame, pool: pd.DataFrame) -> None:
        scorer = rule_scorer(plus=True)
        self.registry_matcher: ReferenceMatcher = registry_matcher(registry, scorer)
        self.pool_matcher: ReferenceMatcher = pool_matcher(pool, scorer)
        self.ensemble = EnsembleMatcher(
            [self.registry_matcher, self.pool_matcher], name="ensemble-plus"
        )
        self._by_npi: dict[str, Row] = {}
        self._crowd: dict[tuple[str, str], int] = {}
        for row in prepare(registry_reference(registry)):
            self._by_npi[row["npi"]] = row
            key = (row["last"], row["state"])
            self._crowd[key] = self._crowd.get(key, 0) + 1

    def table(
        self, records: pd.DataFrame
    ) -> tuple[list[str], list[str], list[list[float]]]:
        """Return record ids, predicted NPIs and one feature row per record."""
        require_unique_ids(records)
        normalised = prepare(records)  # once, shared by both matchers
        reg = prediction_lookup(self.registry_matcher.predict_rows(normalised))
        pol = prediction_lookup(self.pool_matcher.predict_rows(normalised))
        ens = prediction_lookup(self.ensemble.combine([reg, pol]))
        rows = {r["record_id"]: r for r in normalised}
        ids = list(ens)
        npis: list[str] = []
        features: list[list[float]] = []
        for rid in ids:
            npi, score, margin = ens[rid]
            reg_npi, reg_score, reg_margin = reg[rid]
            pool_npi, pool_score, pool_margin = pol[rid]
            record = rows[rid]
            weight, agreeing = _evidence(record, self._by_npi.get(npi))
            npis.append(npi)
            features.append(
                [
                    score,
                    margin,
                    reg_score,
                    reg_margin,
                    pool_score,
                    pool_margin,
                    float(reg_npi == pool_npi != ""),
                    float(pool_npi != ""),
                    weight,
                    agreeing,
                    float(self._crowd.get((record["last"], record["state"]), 0)),
                    float(not record["phone"] and not record["street"]),
                ]
            )
        return ids, npis, features


def training_data(
    pool: pd.DataFrame,
    registry: pd.DataFrame,
    *,
    size: int = 3000,
    seed: int = 0,
    exclude_npis: frozenset[str] = frozenset(),
) -> tuple[list[list[float]], list[int]]:
    """
    Build (features, was-the-prediction-right) pairs from records that carry a NPI.

    A sample of pool records with a valid NPI becomes the labelled set. Their NPI is
    hidden, they leave the pool, and the registry, pool and records are degraded at each
    of ``TRAINING_LEVELS``. The matcher then predicts, and the hidden NPI says whether
    the prediction was right.

    Args:
        pool: Source records; those with a valid NPI can be sampled.
        registry: One row per NPI.
        size: How many pool records to sample.
        seed: Seed for the sample and the degradations.
        exclude_npis: NPIs never to sample. An evaluation passes its test providers
            here so the classifier is not trained on the providers it is scored on.

    Returns:
        Feature rows and labels (1 if the prediction was the hidden NPI).
    """
    columns, rows = as_dicts(pool)
    valid_rows = [
        i
        for i, r in enumerate(rows)
        if is_valid_npi(r["npi"]) and r["npi"] not in exclude_npis
    ]
    rng = random.Random(seed)  # noqa: S311  (reproducible sample, not security)
    chosen = set(rng.sample(valid_rows, min(size, len(valid_rows))))
    sample = [r for i, r in enumerate(rows) if i in chosen]
    remaining = rows_to_frame(
        columns, [r for i, r in enumerate(rows) if i not in chosen]
    )
    truth = {r["record_id"]: r["npi"] for r in sample}
    hidden = rows_to_frame(columns, [{**r, "npi": ""} for r in sample])
    key = pd.DataFrame({"record_id": list(truth), "true_npi": list(truth.values())})
    features: list[list[float]] = []
    labels: list[int] = []
    for level in TRAINING_LEVELS:
        degraded = stress_data(
            PRESETS[level],
            registry=registry,
            pool=remaining,
            tests={"train": hidden},
            answer_key=key,
            seed=seed,
        )
        signals = Signals(degraded.registry, degraded.pool)
        ids, npis, level_features = signals.table(degraded.tests["train"])
        features += level_features
        labels += [int(n == truth[i]) for i, n in zip(ids, npis, strict=True)]
    return features, labels


class GuardedMatcher:
    """
    The ensemble-plus matcher with a learned estimate of whether it is right.

    ``predict`` returns the same NPIs as ensemble-plus, but ``score`` is the estimated
    probability that the NPI is correct, and ``margin`` is 1 where there is an NPI
    (the classifier has already used the real margin). So ``evaluate.decide`` with
    ``--threshold 0.9`` means "answer when at least 90% sure".

    The estimate is only as good as the training conditions match real data. It is
    trained on degraded copies of the data (see ``stress``), so it inherits their
    guesses about what real messiness looks like.
    """

    def __init__(
        self,
        registry: pd.DataFrame,
        pool: pd.DataFrame,
        *,
        name: str = "ensemble-guarded",
        size: int = 3000,
        seed: int = 0,
        exclude_npis: frozenset[str] = frozenset(),
    ) -> None:
        """
        Build the matcher and train its classifier.

        Args:
            registry: One row per NPI.
            pool: Source records; ones with a valid NPI supply the training data.
            name: Reported as ``method``.
            size: Pool records sampled for training.
            seed: Seed for training data and the classifier.
            exclude_npis: NPIs kept out of training (see ``training_data``).

        Raises:
            ValueError: If the training data holds only right or only wrong predictions.
        """
        self.name = name
        features, labels = training_data(
            pool, registry, size=size, seed=seed, exclude_npis=exclude_npis
        )
        if len(set(labels)) < 2:
            raise ValueError("training needs both right and wrong predictions")
        self._model = cast(
            "Classifier",
            HistGradientBoostingClassifier(
                max_depth=3, max_iter=100, random_state=seed
            ),
        )
        self._model.fit(features, labels)
        self._signals = Signals(registry, pool)

    def predict(self, records: pd.DataFrame) -> pd.DataFrame:
        """
        Predict an NPI for each record, with the estimated chance it is right.

        Returns:
            One row per record with ``PREDICTION_COLUMNS``.
        """
        ids, npis, features = self._signals.table(records)
        probability: list[float] = (
            self._model.predict_proba(features)[:, 1].tolist() if features else []
        )
        rows = [
            (i, n, float(p) if n else 0.0, 1.0 if n else 0.0, self.name)
            for i, n, p in zip(ids, npis, probability, strict=True)
        ]
        return pd.DataFrame(rows, columns=pd.Index(PREDICTION_COLUMNS))
