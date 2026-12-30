"""
Matching approaches: find the best NPI for each record, and say how sure we are.

Every matcher has the same contract. ``predict`` takes a table of records and returns
one row per record with the columns in ``PREDICTION_COLUMNS``:

* ``predicted_npi``: the best candidate, or empty if none was found.
* ``score``: how alike the record and the best candidate are (0 to 1).
* ``margin``: how far ahead of the best candidate with a *different* NPI it is.
* ``method``: the matcher's name.

Matchers never decide. They always propose their best guess; ``evaluate.decide`` later
applies a score threshold and a minimum margin, and abstains when either is not met.
A small margin means two different providers look almost equally likely, which is the
signal that a wrong merge is possible.

Approaches here: ``registry_matcher`` (compare against a clean registry),
``pool_matcher`` (copy from other records that already have a valid NPI) and
``EnsembleMatcher`` (combine several).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import pandas as pd

from .defaults import CANDIDATES
from .normalize import Row, prepare
from .npi import is_valid_npi
from .scoring import BatchScorer, rule_scorer

# Columns of every matcher's output, in order.
PREDICTION_COLUMNS = ["record_id", "predicted_npi", "score", "margin", "method"]


def require_unique_ids(records: pd.DataFrame) -> None:
    """Raise ``ValueError`` if ``record_id`` repeats, since results are keyed on it."""
    if "record_id" in records and records["record_id"].duplicated().any():
        raise ValueError("record_id values must be unique")


class Matcher(Protocol):
    """
    Anything that can propose an NPI for each record.

    The ensemble and the pipeline depend only on this shape, so a new approach needs
    just a ``name`` and a ``predict`` that returns ``PREDICTION_COLUMNS``.
    """

    name: str

    def predict(self, records: pd.DataFrame) -> pd.DataFrame:
        """Return one prediction row per input record, as ``PREDICTION_COLUMNS``."""
        ...


def blocking_keys(row: Row) -> list[tuple[str, ...]]:
    """
    Cheap keys so that only plausible candidates are scored.

    Comparing a record with every reference row would be far too slow. Two rows are
    only compared if they share at least one key: same state and first three letters
    of the surname; same state and both initials, in either order (a few systems
    swap the first and last name); same phone; or same ZIP and house
    number. A provider whose records share none of these will not be found.
    """
    keys: list[tuple[str, ...]] = []
    if row["state"] and len(row["last"]) >= 3:
        keys.append(("last3", row["state"], row["last"][:3]))
    if row["state"] and row["last"] and row["first_raw"]:
        both = "".join(sorted(row["last"][0] + row["first_raw"][0]))
        keys.append(("initials", row["state"], both))
    if row["phone"]:
        keys.append(("phone", row["phone"]))
    if row["zip"] and row["number"]:
        keys.append(("address", row["zip"], row["number"]))
    return keys


# Surname letters the narrow rules compare, so a typo after them is still found.
SURNAME_PREFIX = 5


def narrow_blocking_keys(row: Row) -> list[tuple[str, ...]]:
    """
    Fewer keys, for a reference too large to compare on initials.

    Two rows are compared if they share the phone, or the ZIP and house number, or
    are in one state with the same surname start and first initial, or have the same
    two names in either order. Unlike ``blocking_keys``, the same initials or the
    same three letters of a surname are not enough on their own.

    A row lacking a first or last name keeps every key of ``blocking_keys``: with
    fewer to compare, a rival would go unseen and the only one left look certain.
    """
    if not (row["first_raw"] and row["last"]):
        return blocking_keys(row)
    keys = [k for k in blocking_keys(row) if k[0] in ("phone", "address")]
    state, first, last = row["state"], row["first_raw"], row["last"]
    if state:
        initials = {first[0], (row["first"] or first)[0]}
        keys += [("name", state, last[:SURNAME_PREFIX], i) for i in sorted(initials)]
        keys.append(("pair", state, *sorted((first, last))))
    return keys


BlockingKeys = Callable[[Row], list[tuple[str, ...]]]


def same_state(a: Row, b: Row) -> bool:
    """False only when both records name a state and the states differ."""
    return not (a["state"] and b["state"] and a["state"] != b["state"])


class BlockIndex:
    """Index reference rows by blocking key, to find plausible candidates quickly."""

    def __init__(self, rows: list[Row], keys: BlockingKeys = blocking_keys) -> None:
        """Index ``rows`` (normalised) by ``keys``; positions refer to this list."""
        self._keys = keys
        self._index: dict[tuple[str, ...], list[int]] = defaultdict(list)
        for i, row in enumerate(rows):
            # The usual keys stay indexed for the rows that are looked up by them.
            for key in dict.fromkeys([*blocking_keys(row), *keys(row)]):
                self._index[key].append(i)

    def candidates(self, record: Row, keys: BlockingKeys | None = None) -> list[int]:
        """
        Positions of reference rows that share a blocking key with ``record``.

        Args:
            record: A normalised record.
            keys: Look the record up by these instead of the index's own keys, for
                example ``blocking_keys`` on an index built with narrower ones.
        """
        by = keys or self._keys
        found = {i for key in by(record) for i in self._index.get(key, ())}
        return sorted(found)


# A row counts as evidence for its NPI when it scores within this of the best row.
VOTE_WINDOW = 0.05
# How much lower an outvoted rival NPI is ranked.
VOTE_DISCOUNT = 0.1
# The leader must have this many times a rival's votes to outrank it.
VOTE_RATIO = 3.0


# A reference column saying how many identical rows one row stands for.
ROW_COUNT = "row_count"


def _votes(npis: list[str], scores: list[float], sizes: list[int]) -> dict[str, int]:
    """Count, for each NPI, the rows that score within ``VOTE_WINDOW`` of the best."""
    floor = max(scores) - VOTE_WINDOW
    counts: dict[str, int] = {}
    for npi, score, size in zip(npis, scores, sizes, strict=True):
        if score >= floor:
            counts[npi] = counts.get(npi, 0) + size
    return counts


def _rank_by_votes(
    ranked: list[tuple[str, float, Row]], votes: dict[str, int], ratio: float
) -> list[tuple[str, float, Row]]:
    """
    Order NPIs best first, lowering any rival that the leader clearly outnumbers.

    The leader is the best score, then the most votes, then the lowest NPI, so the
    result never depends on row order. Its score is reported unchanged.
    """
    ordered = sorted(ranked, key=lambda r: (-r[1], -votes.get(r[0], 0), r[0]))
    lead_votes = votes.get(ordered[0][0], 0)
    adjusted = [ordered[0]]
    for npi, score, row in ordered[1:]:
        rival_votes = votes.get(npi, 0)
        outvoted = rival_votes > 0 and lead_votes >= ratio * rival_votes
        adjusted.append((npi, score - VOTE_DISCOUNT if outvoted else score, row))
    return sorted(adjusted, key=lambda r: (-r[1], r[0]))


# ``record_id`` to ``(npi, score, margin)``.
Predictions = dict[str, tuple[str, float, float]]


def _prediction(ranked: list[tuple[str, float, Row]]) -> tuple[str, float, float]:
    """The best NPI, its score and its lead over any other NPI."""
    if not ranked:
        return "", 0.0, 0.0
    runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
    return ranked[0][0], ranked[0][1], ranked[0][1] - runner_up


# What ``top_candidates`` returns: ``record_id`` to ``(npi, score, reference row)``.
Candidates = dict[str, list[tuple[str, float, Row]]]


class ReferenceMatcher:
    """
    Score a record against reference rows that carry an NPI and return the best NPI.

    This is the engine behind both ``registry_matcher`` and ``pool_matcher``; they
    differ only in what the reference rows are. For each record it finds candidates
    through the blocking index, drops those in a different state, scores the rest, and
    keeps the best score for each distinct NPI. The top NPI is the prediction.

    ``margin`` is the score gap to the best candidate with a *different* NPI, or the
    whole score if there is no other. Ties are broken by NPI so that the same input
    always gives the same output, whatever order the reference rows arrive in.

    The scorer is pluggable: the default is the hand-weighted rule scorer, and
    ``npifinder.learned`` provides trained ones.
    """

    def __init__(
        self,
        name: str,
        reference: pd.DataFrame,
        address_col: str = "address",
        weights: dict[str, float] | None = None,
        scorer: BatchScorer | None = None,
        vote_ratio: float = 0.0,
        keys: BlockingKeys = blocking_keys,
    ) -> None:
        """
        Prepare the reference rows and their blocking index.

        Args:
            name: Reported as ``method`` in the predictions.
            reference: Rows to match against. Rows without an NPI are ignored.
            address_col: Name of the street-address column in ``reference``.
            weights: Field weights for the default scorer; ignored if ``scorer`` is
                given.
            scorer: Scores one record against many candidates; defaults to the
                hand-weighted rule scorer.
            vote_ratio: Evidence counting, off at 0. When the best NPI is backed by at
                least this many times as many near-best rows as a rival NPI, the rival
                is treated as a probable data error and ranked ``VOTE_DISCOUNT``
                lower. This lets a provider with many records outrank one stray
                record that carries someone else's NPI. Equal support stays a tie.
            keys: The blocking keys that decide which rows are compared.
        """
        self.name = name
        self._vote_ratio = vote_ratio
        prepared = prepare(reference, address_col)
        self._kept = [i for i, row in enumerate(prepared) if row["npi"]]
        self._rows = [prepared[i] for i in self._kept]
        sizes = (
            reference[ROW_COUNT].tolist()
            if ROW_COUNT in reference
            else [1] * len(prepared)
        )
        self._sizes = [int(sizes[i]) for i in self._kept]
        self._source = reference
        self._blocks = BlockIndex(self._rows, keys)
        self._scorer = scorer or rule_scorer(weights)

    @property
    def row_count(self) -> int:
        """How many reference rows carry an NPI and can be matched against."""
        return len(self._rows)

    def clue_rows(self, record: Row) -> pd.DataFrame:
        """
        The reference rows that share a blocking key with ``record``, as given.

        These are exactly the rows ``_ranked`` goes on to score (before the state
        check), in the reference's own columns and order. A page that wants to show or
        re-run the scoring needs these and nothing else from a large reference.

        Args:
            record: A normalised record, as returned by ``prepare``.
        """
        positions = [self._kept[i] for i in self._blocks.candidates(record)]
        return self._source.take(positions)  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]

    def _ranked(
        self, record: Row, keys: BlockingKeys | None = None
    ) -> list[tuple[str, float, Row]]:
        """
        Score the plausible candidates and return the best row of each distinct NPI.

        The list is sorted best first, ties broken by NPI so the order never depends on
        the order the reference rows arrived in.
        """
        positions = [
            i
            for i in self._blocks.candidates(record, keys)
            if same_state(record, self._rows[i])
        ]
        candidates = [self._rows[i] for i in positions]
        scores = self._scorer(record, candidates) if candidates else []
        best_by_npi: dict[str, tuple[float, Row]] = {}
        for row, score in zip(candidates, scores, strict=True):
            if score > best_by_npi.get(row["npi"], (-1.0, row))[0]:
                best_by_npi[row["npi"]] = (score, row)
        ranked = [(npi, score, row) for npi, (score, row) in best_by_npi.items()]
        if self._vote_ratio > 0 and len(ranked) > 1:
            sizes = [self._sizes[i] for i in positions]
            votes = _votes([row["npi"] for row in candidates], scores, sizes)
            return _rank_by_votes(ranked, votes, self._vote_ratio)
        return sorted(ranked, key=lambda item: (-item[1], item[0]))

    def score_rows(
        self, rows: list[Row], k: int, keys: BlockingKeys | None = None
    ) -> tuple[Predictions, Candidates]:
        """
        Score each record once, for both its prediction and its ``k`` candidates.

        ``predict`` followed by ``top_candidates`` scores every record twice.

        Args:
            rows: Normalised records with unique ``record_id`` values.
            k: How many distinct NPIs to keep per record.
            keys: Blocking keys to use for this call instead of the matcher's own.

        Returns:
            As ``prediction_lookup`` of ``predict``, and as ``top_candidates``.
        """
        predictions: Predictions = {}
        candidates: Candidates = {}
        for record in rows:
            ranked = self._ranked(record, keys)
            predictions[record["record_id"]] = _prediction(ranked)
            candidates[record["record_id"]] = ranked[:k]
        return predictions, candidates

    def top_candidates(self, records: pd.DataFrame, k: int = CANDIDATES) -> Candidates:
        """
        The ``k`` best distinct NPIs for each record, with their reference rows.

        This is what an adjudicator needs to show a reviewer, human or model, the
        alternatives behind a borderline prediction.

        Args:
            records: Records to match; ``record_id`` values must be unique.
            k: How many distinct NPIs to keep per record.

        Returns:
            ``record_id`` to ``(npi, score, normalised reference row)``, best first.
        """
        require_unique_ids(records)
        return {
            record["record_id"]: self._ranked(record)[:k] for record in prepare(records)
        }

    def predict(self, records: pd.DataFrame) -> pd.DataFrame:
        """
        Propose an NPI for every record.

        Args:
            records: Records to match; ``record_id`` values must be unique.

        Returns:
            One row per record with ``PREDICTION_COLUMNS``. A record with no candidate
            gets an empty ``predicted_npi``, score 0 and margin 0.
        """
        require_unique_ids(records)
        return self.predict_rows(prepare(records))

    def predict_rows(self, rows: list[Row]) -> pd.DataFrame:
        """
        Propose an NPI for records that are already normalised.

        Callers that run several matchers over the same records normalise them once
        with ``normalize.prepare`` and pass the rows to each. The caller is
        responsible for unique ``record_id`` values (see ``require_unique_ids``).

        Args:
            rows: Normalised records from ``normalize.prepare``.

        Returns:
            As ``predict``.
        """
        out = [
            (record["record_id"], *_prediction(self._ranked(record)), self.name)
            for record in rows
        ]
        return pd.DataFrame(out, columns=PREDICTION_COLUMNS)


class CandidateSource(Protocol):
    """Anything that can list the best candidate NPIs for each record."""

    def top_candidates(self, records: pd.DataFrame, k: int = CANDIDATES) -> Candidates:
        """The ``k`` best distinct NPIs per record, best first."""
        ...


def top_across(
    sources: Sequence[CandidateSource], records: pd.DataFrame, k: int
) -> Candidates:
    """
    The ``k`` best distinct NPIs per record across several sources, best first.

    Each source lists its own best ``k``. An NPI that appears in more than one keeps its
    highest score, and ties are broken by NPI so the order never depends on source
    order. Scores must be comparable across sources, which holds for the rule-based
    registry and pool matchers but not for embedding similarities.
    """
    return best_of([source.top_candidates(records, k) for source in sources], k)


def best_of(found: Sequence[Candidates], k: int) -> Candidates:
    """The ``k`` best distinct NPIs per record from each source's candidates."""
    merged: dict[str, dict[str, tuple[float, Row]]] = {}
    for candidates in found:
        for record_id, ranked in candidates.items():
            best = merged.setdefault(record_id, {})
            for npi, score, row in ranked:
                if score > best.get(npi, (-1.0, row))[0]:
                    best[npi] = (score, row)
    return {
        record_id: [
            (npi, score, row)
            for npi, (score, row) in sorted(
                best.items(), key=lambda kv: (-kv[1][0], kv[0])
            )[:k]
        ]
        for record_id, best in merged.items()
    }


def registry_reference(registry: pd.DataFrame) -> pd.DataFrame:
    """
    Give registry columns the same names as source records.

    NPPES-style registries call the street ``practice_address``; source records call
    it ``address``. Renaming lets both go through the same normalisation.
    """
    renames = {"practice_address": "address", "practice_suite": "suite"}
    # Built column by column rather than with DataFrame.rename or .copy: the type
    # stubs for those methods differ between pandas-stubs versions, so type checkers
    # cannot always tell what they return. The result is the same frame, relabelled.
    return pd.DataFrame(
        {renames.get(str(c), str(c)): registry[c] for c in registry.columns}
    )


def registry_matcher(
    registry: pd.DataFrame,
    scorer: BatchScorer | None = None,
    name: str = "registry",
    keys: BlockingKeys = blocking_keys,
) -> ReferenceMatcher:
    """
    Match against a registry such as NPPES (one row per NPI).

    Works for records with no NPI at all, because the registry is the source of truth.
    Its weakness is that a provider who has moved, or who is missing from the registry,
    is hard to find.

    Args:
        registry: One row per NPI, with ``npi`` and the usual name and address columns.
        scorer: Optional replacement for the rule scorer (for example a learned one).
        name: Reported as ``method``.
        keys: The blocking keys; ``narrow_blocking_keys`` for a very large registry.
    """
    return ReferenceMatcher(
        name, registry_reference(registry), scorer=scorer, keys=keys
    )


def pool_matcher(
    pool: pd.DataFrame,
    scorer: BatchScorer | None = None,
    name: str = "pool",
    vote_ratio: float = 0.0,
    keys: BlockingKeys = blocking_keys,
) -> ReferenceMatcher:
    """
    Propagate NPIs from other source records that carry a valid one.

    The reference is the pool of source records whose NPI passes ``is_valid_npi``. It
    can find a provider the registry misses, but it inherits every wrong NPI in the
    pool, and a messy record has fewer clean neighbours to copy from.

    Args:
        pool: Source records, some with a valid NPI. Others are ignored as references.
        scorer: Optional replacement for the rule scorer (for example a learned one).
        name: Reported as ``method``.
        vote_ratio: Evidence counting; see ``ReferenceMatcher``. Off at 0.
        keys: The blocking keys; ``narrow_blocking_keys`` for a very large pool.
    """
    has_valid_npi = pool["npi"].map(is_valid_npi).to_numpy(dtype=bool)
    # Column by column, for the same stub-version reason as in registry_reference.
    valid = pd.DataFrame(
        {str(c): pool[c].to_numpy()[has_valid_npi] for c in pool.columns}
    )
    return ReferenceMatcher(
        name, valid, scorer=scorer, vote_ratio=vote_ratio, keys=keys
    )


def prediction_lookup(pred: pd.DataFrame) -> dict[str, tuple[str, float, float]]:
    """Map ``record_id`` to ``(predicted_npi, score, margin)`` as plain Python types."""
    ids: list[Any] = pred["record_id"].tolist()
    npis: list[Any] = pred["predicted_npi"].tolist()
    scores: list[Any] = pred["score"].tolist()
    margins: list[Any] = pred["margin"].tolist()
    return {
        str(i): (str(n), float(s), float(m))
        for i, n, s, m in zip(ids, npis, scores, margins, strict=True)
    }


class EnsembleMatcher:
    """
    Combine matchers: NPIs proposed by several approaches get an agreement bonus.

    Each matcher proposes its best NPI. An NPI proposed by more than one matcher gets
    its best score plus ``agreement_bonus`` for each extra matcher (capped at 1). The
    highest total wins.

    The margin is the smaller of two gaps: the winner's lead over the next NPI in the
    combined ranking, and a limit taken from the matchers that back the winner. The
    limit exists because a tie seen inside one matcher (two providers scoring
    identically) would otherwise be hidden when a second matcher agrees on one of them.
    ``margin_rule`` chooses how that limit is taken (see ``__init__``).
    """

    def __init__(
        self,
        matchers: list[Matcher],
        agreement_bonus: float = 0.05,
        margin_rule: Literal["min", "max"] = "min",
        name: str = "ensemble",
    ) -> None:
        """
        Combine ``matchers``; the first one's record ids define the output rows.

        Args:
            matchers: The approaches to combine, each returning ``PREDICTION_COLUMNS``.
            agreement_bonus: Added to the score for each extra matcher that proposes
                the same NPI.
            margin_rule: Which backing matcher's own margin limits the result.
                ``"min"`` (default): any backing matcher that saw a close rival blocks
                the answer. ``"max"``: one confident backing matcher is enough, which
                answers more records but makes more wrong merges where one matcher has
                not seen the rival.
            name: Reported as ``method``.

        Raises:
            ValueError: If ``margin_rule`` is not ``"min"`` or ``"max"``.
        """
        if margin_rule not in ("min", "max"):
            raise ValueError("margin_rule must be 'min' or 'max'")
        self.matchers = matchers
        self.agreement_bonus = agreement_bonus
        self.margin_rule = margin_rule
        self.name = name

    def predict(self, records: pd.DataFrame) -> pd.DataFrame:
        """
        Run every matcher and combine their proposals per record.

        Args:
            records: Records to match; ``record_id`` values must be unique.

        Returns:
            One row per record with ``PREDICTION_COLUMNS``; empty ``predicted_npi``
            when no matcher proposed anything.
        """
        require_unique_ids(records)
        return self.combine(
            [prediction_lookup(m.predict(records)) for m in self.matchers]
        )

    def combine(
        self, frames: list[dict[str, tuple[str, float, float]]]
    ) -> pd.DataFrame:
        """
        Combine each matcher's own predictions into the ensemble's.

        Args:
            frames: One ``prediction_lookup`` per matcher, in the order of
                ``matchers``; the first one's record ids define the output rows.

        Returns:
            One row per record with ``PREDICTION_COLUMNS``.
        """
        out: list[tuple[str, str, float, float, str]] = []
        for record_id in frames[0]:
            support: dict[str, list[float]] = defaultdict(list)
            margins: dict[str, list[float]] = defaultdict(list)
            for frame in frames:
                npi, score, margin = frame[record_id]
                if npi:
                    support[npi].append(score)
                    margins[npi].append(margin)
            if not support:
                out.append((record_id, "", 0.0, 0.0, self.name))
                continue
            totals = {  # capped at 1 so a score always reads as a similarity
                npi: min(1.0, max(scores) + self.agreement_bonus * (len(scores) - 1))
                for npi, scores in support.items()
            }
            ranked = sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))
            runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
            top_npi, top_score = ranked[0]
            # A matcher that saw a near-tie at the top has already said it is unsure.
            # Agreement from a second matcher must not hide that, and a matcher that
            # has simply never seen the rival (for example the other relative) is not
            # evidence that the rival is absent. So the margin is also capped by the
            # smallest margin among the matchers that back the winner.
            backing_margin = (min if self.margin_rule == "min" else max)(
                margins[top_npi]
            )
            out.append(
                (
                    record_id,
                    top_npi,
                    top_score,
                    min(top_score - runner_up, backing_margin),
                    self.name,
                )
            )
        return pd.DataFrame(out, columns=PREDICTION_COLUMNS)


@dataclass(frozen=True)
class EnsemblePlus:
    """
    The ensemble-plus matcher together with the two matchers it combines.

    Callers that only predict use ``ensemble``. Callers that need each source on its
    own (candidate lists, per-source features, the adjudicator) use ``registry`` and
    ``pool``, which are the very objects inside ``ensemble``.
    """

    registry: ReferenceMatcher
    pool: ReferenceMatcher
    ensemble: EnsembleMatcher

    @property
    def sources(self) -> list[ReferenceMatcher]:
        """The registry and pool matchers, in the order the ensemble uses them."""
        return [self.registry, self.pool]


def ensemble_plus(
    registry: pd.DataFrame,
    pool: pd.DataFrame,
    votes: bool = False,
    registry_keys: BlockingKeys = blocking_keys,
    pool_keys: BlockingKeys = blocking_keys,
) -> EnsemblePlus:
    """
    Build the improved rule-based matcher: registry and pool with the plus scorer.

    The plus scorer adds the suffix and middle-initial veto and the explained-change
    rule (see ``scoring.pair_score_plus``). This is the one place that recipe is
    written down; ``ensemble-plus``, ``ensemble-llm``, ``ensemble-guarded`` and the
    recall report all start from it.

    Args:
        registry: One row per NPI.
        pool: Source records; those with a valid NPI are used as a reference.
        votes: Count the evidence behind each NPI in the pool (see
            ``ReferenceMatcher``) and name the ensemble ``ensemble-vote``.
        registry_keys: The blocking keys of the registry side.
        pool_keys: The blocking keys of the pool side.

    Returns:
        The two matchers and the ensemble named ``ensemble-plus``.
    """
    scorer = rule_scorer(plus=True)
    registry_side = registry_matcher(registry, scorer, keys=registry_keys)
    pool_side = pool_matcher(
        pool, scorer, vote_ratio=VOTE_RATIO if votes else 0.0, keys=pool_keys
    )
    return EnsemblePlus(
        registry=registry_side,
        pool=pool_side,
        ensemble=EnsembleMatcher(
            [registry_side, pool_side],
            name="ensemble-vote" if votes else "ensemble-plus",
        ),
    )
