"""``pair_score_plus`` compares each field once, and scores as it did."""

from __future__ import annotations

import random

import pytest

from npifinder import scoring
from npifinder.normalize import Row

_VALUES = {
    "first_raw": ["", "j", "john", "jon", "smith", "mary"],
    "last": ["", "smith", "smyth", "jones", "john"],
    "suffix": ["", "jr", "sr"],
    "middle": ["", "a", "b"],
    "street": ["", "12 oak st", "14 oak st", "9 elm rd"],
    "number": ["", "12", "14", "9"],
    "phone": ["", "5125550100", "5125550101", "2105551234"],
    "zip": ["", "78701", "78201"],
    "specialty": ["", "dentist", "counselor", "counselor, mental health"],
}


def _row(rng: random.Random) -> Row:
    row = {field: rng.choice(values) for field, values in _VALUES.items()}
    return row | {"first": row["first_raw"]}


def _spelled_out(a: Row, b: Row) -> float:
    """The score as first written: the plain mean, then the one-change rule."""
    if scoring.has_hard_conflict(a, b):
        return 0.0
    a = scoring.align_names(a, b)
    base = scoring.pair_score(a, b)
    sims = {field: compare(a, b) for field, compare in scoring.COMPARATORS.items()}
    if sims["specialty"] is not None and sims["specialty"] <= 0.0:
        return base
    explained = scoring._explained_change(sims, scoring.WEIGHTS)  # pyright: ignore[reportPrivateUsage]
    if explained is None:
        return base
    return max(base, min(scoring.EXPLAINED_CHANGE_CAP, explained))


def test_scores_are_exactly_as_before() -> None:
    rng = random.Random(0)  # noqa: S311
    for _ in range(20_000):
        a, b = _row(rng), _row(rng)
        assert scoring.pair_score_plus(a, b) == _spelled_out(a, b), (a, b)


def test_each_field_is_compared_once(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def counted(field: str, compare: scoring.Comparator) -> scoring.Comparator:
        def run(a: Row, b: Row) -> float | None:
            seen.append(field)
            return compare(a, b)

        return run

    for field, compare in list(scoring.COMPARATORS.items()):
        monkeypatch.setitem(scoring.COMPARATORS, field, counted(field, compare))
    rng = random.Random(1)  # noqa: S311
    row = _row(rng) | {"suffix": "", "middle": ""}
    scoring.pair_score_plus(row, dict(row))
    assert sorted(seen) == sorted(scoring.COMPARATORS)
