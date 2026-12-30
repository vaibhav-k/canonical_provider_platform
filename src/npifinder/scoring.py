"""
Pairwise record similarity: how alike are two normalised records?

This is the scoring step of every rule-based approach. A pair is compared field by
field; each comparator returns a similarity from 0 to 1, or ``None`` when either side
has no value for that field. Missing fields are skipped rather than counted as a
mismatch, so a sparse record is not punished for what it does not say.

Two scorers are provided, and ``rule_scorer`` wraps either for the matchers:

* ``pair_score``: a weighted average of the field similarities.
* ``pair_score_plus``: the same, plus rules for relatives and for providers who moved
  or changed name.

The comparators are also the features of the learned matchers in ``npifinder.learned``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler, Levenshtein

from .normalize import NICKNAMES, Row

# One field comparison: a similarity from 0 to 1, or None if either side is missing.
Comparator = Callable[[Row, Row], float | None]
# Scores one record against several candidate rows, returning one number per candidate.
BatchScorer = Callable[[Row, Sequence[Row]], list[float]]

# How much each field counts in ``pair_score``. A surname outweighs a ZIP code.
WEIGHTS = {
    "last": 3.0,
    "first": 2.0,
    "street": 2.0,
    "phone": 2.0,
    "suffix": 1.5,
    "specialty": 1.0,
    "zip": 0.5,
}


def first_similarity(a: Row, b: Row) -> float | None:
    """
    First-name similarity, aware of nicknames and initials.

    Equal after nickname mapping scores 1.0. If either side is just an initial, a
    matching letter scores 0.85 (plausible but not certain) and a different letter 0.
    Otherwise the Jaro-Winkler similarity of the canonical names is used.
    """
    if not a["first_raw"] or not b["first_raw"]:
        return None
    if a["first"] == b["first"]:
        return 1.0
    if len(a["first_raw"]) == 1 or len(b["first_raw"]) == 1:  # initial only
        return 0.85 if a["first_raw"][0] == b["first_raw"][0] else 0.0
    return JaroWinkler.similarity(a["first"], b["first"])


def last_similarity(a: Row, b: Row) -> float | None:
    """Surname similarity (Jaro-Winkler), tolerant of typos and spelling variants."""
    if not a["last"] or not b["last"]:
        return None
    return JaroWinkler.similarity(a["last"], b["last"])


def street_similarity(a: Row, b: Row) -> float | None:
    """
    Street-address similarity, ignoring word order.

    If both addresses start with a house number and the numbers differ, the score is
    capped at 0.3: "12 Oak St" and "14 Oak St" are different places however alike the
    words are.
    """
    if not a["street"] or not b["street"]:
        return None
    score = fuzz.token_set_ratio(a["street"], b["street"]) / 100
    if a["number"] and b["number"] and a["number"] != b["number"]:
        score = min(score, 0.3)
    return score


def phone_similarity(a: Row, b: Row) -> float | None:
    """
    Phone similarity: 1.0 if equal, 0.7 if within two edits, otherwise 0.

    The 0.7 allows for a mistyped or transposed digit without calling it a match.
    """
    if not a["phone"] or not b["phone"]:
        return None
    if a["phone"] == b["phone"]:
        return 1.0
    return (
        0.7 if Levenshtein.distance(a["phone"], b["phone"]) <= 2 else 0.0
    )  # typo or transposition


def suffix_similarity(a: Row, b: Row) -> float | None:
    """Generational suffix (Sr, Jr, III): equal scores 1.0, different scores 0."""
    if not a["suffix"] or not b["suffix"]:
        return None
    return 1.0 if a["suffix"] == b["suffix"] else 0.0  # Sr and Jr are different people


def specialty_similarity(a: Row, b: Row) -> float | None:
    """
    Specialty agreement: equal scores 1.0, a broader label of the same field 0.8.

    Source systems often write only the classification ("Internal Medicine") where the
    registry has the full name ("Internal Medicine, Cardiovascular Disease"). Those
    agree in part. Different classifications score 0, which is still taken as evidence
    of two different people.
    """
    if not a["specialty"] or not b["specialty"]:
        return None
    if a["specialty"] == b["specialty"]:
        return 1.0
    if a["specialty"].split(",")[0].strip() == b["specialty"].split(",")[0].strip():
        return 0.8
    return 0.0


def equality(field: str) -> Comparator:
    """Build a comparator scoring 1.0 when ``field`` is equal and 0 when it is not."""

    def compare(a: Row, b: Row) -> float | None:
        if not a[field] or not b[field]:
            return None
        return 1.0 if a[field] == b[field] else 0.0

    return compare


# Field name to comparator. Keys must match ``WEIGHTS``; ``learned`` uses this order.
COMPARATORS: dict[str, Comparator] = {
    "last": last_similarity,
    "first": first_similarity,
    "street": street_similarity,
    "phone": phone_similarity,
    "suffix": suffix_similarity,
    "specialty": specialty_similarity,
    "zip": equality("zip"),
}

# Both names must agree this closely, swapped, for a swap to be assumed.
SWAP_AGREEMENT = 0.9
# The surname as written must be this unlike the other record's for a swap to count.
SWAP_DISAGREEMENT = 0.8


def align_names(a: Row, b: Row) -> Row:
    """
    Return ``a``, with first and last name swapped if that is what makes it match ``b``.

    A few systems store the surname in the first-name field. The swap is assumed only
    when the names as written disagree and both agree closely once swapped.
    """
    if not (a["first_raw"] and a["last"] and b["first_raw"] and b["last"]):
        return a
    direct = last_similarity(a, b)
    if direct is None or direct >= SWAP_DISAGREEMENT:
        return a
    swapped = {
        **a,
        "first_raw": a["last"],
        "first": NICKNAMES.get(a["last"], a["last"]),
        "last": a["first_raw"],
    }
    first, last = first_similarity(swapped, b), last_similarity(swapped, b)
    if first is not None and last is not None and min(first, last) >= SWAP_AGREEMENT:
        return swapped
    return a


def _similarities(a: Row, b: Row) -> dict[str, float | None]:
    """Every field compared, for two rows whose names are already aligned."""
    return {field: compare(a, b) for field, compare in COMPARATORS.items()}


def _weighted(sims: dict[str, float | None], weights: dict[str, float]) -> float:
    """``pair_score`` of fields already compared, added up in field order."""
    total = weight_sum = 0.0
    for field, similarity in sims.items():
        if similarity is not None:
            total += weights[field] * similarity
            weight_sum += weights[field]
    return total / weight_sum if weight_sum else 0.0


def pair_score(a: Row, b: Row, weights: dict[str, float] | None = None) -> float:
    """
    Weighted mean similarity over the fields that both records have.

    Args:
        a, b: Normalised rows from ``normalize.prepare``.
        weights: Field weights; defaults to ``WEIGHTS``.

    Returns:
        A score from 0 to 1, or 0 if the records share no comparable field.
    """
    a = align_names(a, b)
    return _weighted(_similarities(a, b), weights or WEIGHTS)


# An explained change (moved or renamed) scores at most this much. It clears the usual
# 0.85 decision threshold only when everything that did not change agrees closely.
EXPLAINED_CHANGE_CAP = 0.9
# Fields that describe who the provider is, and where they practise.
NAME_FIELDS = ("last", "first", "suffix", "specialty")
LOCATION_FIELDS = ("street", "phone", "zip")


def has_hard_conflict(a: Row, b: Row) -> bool:
    """
    True if both records state a suffix, or a middle initial, and they differ.

    Sr and Jr at one address, or two different middle initials, mean two people.
    A record that leaves the field blank is not a conflict.
    """
    return any(a[f] and b[f] and a[f] != b[f] for f in ("suffix", "middle"))


def _mean(
    sims: dict[str, float | None], fields: Sequence[str], weights: dict[str, float]
) -> float:
    """Weighted mean of the given fields' similarities, skipping missing ones."""
    present = [f for f in fields if sims[f] is not None]
    total = sum(weights[f] * (sims[f] or 0.0) for f in present)
    weight = sum(weights[f] for f in present)
    return total / weight if weight else 0.0


def _name_agrees(sims: dict[str, float | None]) -> bool:
    """True if the surname matches closely and the first name does not contradict."""
    last, first = sims["last"], sims["first"]
    return last is not None and last >= 0.92 and (first is None or first >= 0.9)


def _name_conflicts(sims: dict[str, float | None]) -> bool:
    """True if the surname clearly differs although the first name matches."""
    last, first = sims["last"], sims["first"]
    return last is not None and last < 0.8 and first is not None and first >= 0.9


def _place_agrees(sims: dict[str, float | None]) -> bool:
    """True if the street matches closely or the phone is exactly the same."""
    street, phone = sims["street"], sims["phone"]
    return (street is not None and street >= 0.85) or (
        phone is not None and phone >= 1.0
    )


def _place_conflicts(sims: dict[str, float | None]) -> bool:
    """True if every comparable location field clearly differs."""
    values = [v for v in (sims["street"], sims["phone"]) if v is not None]
    return bool(values) and not _place_agrees(sims) and max(values) < 0.5


def _explained_change(
    sims: dict[str, float | None], weights: dict[str, float]
) -> float | None:
    """
    Score a pair as a moved provider or a changed name, if exactly one applies.

    A move: the location clearly differs while the surname and a first name or initial
    agree, so the score comes from the name fields. A name change: the surname clearly
    differs while the first name and the location agree, so the score comes from
    everything but the surname.

    Returns:
        The score for the fields that agree, or None if neither explanation fits (both
        groups differ, or both agree).
    """
    named = sims["first"] is not None  # a surname alone is too little for a move
    if named and _place_conflicts(sims) and _name_agrees(sims):  # moved
        return _mean(sims, NAME_FIELDS, weights)
    if _name_conflicts(sims) and _place_agrees(sims):  # changed name
        fields = [f for f in (*NAME_FIELDS, *LOCATION_FIELDS) if f != "last"]
        return _mean(sims, fields, weights)
    return None


def pair_score_plus(
    a: Row,
    b: Row,
    weights: dict[str, float] | None = None,
    vetoes: bool = True,
    explain_changes: bool = True,
) -> float:
    """
    ``pair_score`` plus two rules, each of which can be switched off.

    * ``vetoes``: records with different suffixes or middle initials are different
      people, so the score is 0 instead of a slightly lowered average.
    * ``explain_changes``: a mismatch is not always evidence of a different person. A
      provider who moved keeps their name; one who changed name keeps their address
      and phone. When exactly one group of fields disagrees and the other group agrees
      strongly, the disagreeing group is set aside and the score comes from the group
      that agrees, capped at ``EXPLAINED_CHANGE_CAP``.

    The "explained change" rule applies only when exactly one group disagrees: either
    the location (street and phone both clearly differ) while the surname and a first
    name or initial agree, or the surname differs while the first name and the location
    agree. If both groups differ, or the specialties differ, there is no explanation
    and the plain score stands. The result is never lower than the plain score.

    Args:
        a, b: Normalised rows from ``normalize.prepare``.
        weights: Field weights; defaults to ``WEIGHTS``.
        vetoes: Apply the suffix and middle-initial veto.
        explain_changes: Apply the moved-or-renamed rule.

    Returns:
        A score from 0 to 1; exactly 0 when the veto fires.
    """
    weights = weights or WEIGHTS
    if vetoes and has_hard_conflict(a, b):
        return 0.0
    sims = _similarities(align_names(a, b), b)
    base = _weighted(sims, weights)
    if not explain_changes:
        return base
    specialty = sims["specialty"]
    if specialty is not None and specialty <= 0.0:
        return base  # a different specialty is evidence of a different person
    explained = _explained_change(sims, weights)
    if explained is None:
        return base
    return max(base, min(EXPLAINED_CHANGE_CAP, explained))


def rule_scorer(
    weights: dict[str, float] | None = None,
    plus: bool = False,
    vetoes: bool = True,
    explain_changes: bool = True,
) -> BatchScorer:
    """
    The hand-weighted scorer, in the batch form the matchers use.

    This is the default scorer of ``ReferenceMatcher``. A learned scorer
    (``learned.LearnedScorer``) has the same call signature, so either can be plugged
    in.

    Args:
        weights: Field weights; defaults to ``WEIGHTS``.
        plus: Use ``pair_score_plus`` (vetoes and the one-change rule) instead of
            ``pair_score``.
        vetoes, explain_changes: Passed to ``pair_score_plus``; ignored unless
            ``plus`` is True.

    Returns:
        A function that takes one record and its candidate rows and returns one score
        per candidate, in the same order.
    """

    def score(record: Row, candidates: Sequence[Row]) -> list[float]:
        if plus:
            return [
                pair_score_plus(record, row, weights, vetoes, explain_changes)
                for row in candidates
            ]
        return [pair_score(record, row, weights) for row in candidates]

    return score
