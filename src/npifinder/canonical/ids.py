"""Group the records nothing else could place, and give out IDs that stay put."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict

import pandas as pd

from ..defaults import THRESHOLD
from ..matchers import BlockIndex, same_state
from ..normalize import norm_name, norm_street, norm_zip, prepare
from ..scoring import pair_score_plus

Row = dict[str, str]

# A unit at the end of a street line. Its number has a digit or is one letter, so that
# a street named "Suite Dr" or "Unit Road" keeps its name.
_UNIT = re.compile(
    r"(?:\b(?:ste|suite|unit|apt)\b\.?|#)\s*#?\s*(?:[a-z0-9-]*\d[a-z0-9-]*|[a-z])\s*$",
    re.IGNORECASE,
)


class _Groups:
    """Union-find over record positions that never puts two suffixes together."""

    def __init__(self, rows: list[Row]) -> None:
        self._parent = list(range(len(rows)))
        self._suffixes = [{row["suffix"]} - {""} for row in rows]

    def find(self, i: int) -> int:
        while self._parent[i] != i:
            self._parent[i] = self._parent[self._parent[i]]
            i = self._parent[i]
        return i

    def join(self, i: int, j: int) -> None:
        a, b = sorted((self.find(i), self.find(j)))
        suffixes = self._suffixes[a] | self._suffixes[b]
        if a != b and len(suffixes) < 2:
            self._parent[b] = a
            self._suffixes[a] = suffixes


def cluster_unmatched(
    records: pd.DataFrame, *, threshold: float = THRESHOLD
) -> dict[str, str]:
    """
    Group records that look like one provider.

    Args:
        records: Records in the source layout.
        threshold: Lowest pair score that joins two records.

    Returns:
        Record id to cluster key, the smallest record id of its cluster.
    """
    rows = sorted(prepare(records), key=lambda r: r["record_id"])
    index = BlockIndex(rows)
    pairs: list[tuple[float, int, int]] = []
    for i, row in enumerate(rows):
        for j in index.candidates(row):
            if j <= i or not same_state(row, rows[j]):
                continue
            score = pair_score_plus(row, rows[j])
            if score >= threshold:
                pairs.append((-score, i, j))
    groups = _Groups(rows)
    for _, i, j in sorted(pairs):
        groups.join(i, j)
    return {
        r["record_id"]: rows[groups.find(i)]["record_id"] for i, r in enumerate(rows)
    }


def _hashed(prefix: str, text: str) -> str:
    return prefix + hashlib.sha256(text.encode()).hexdigest()[:14]


def provider_id(npi: str) -> str:
    """The ID first issued for an NPI, or for the key of a group without one."""
    return _hashed("P", npi)


def street_without_unit(address: str) -> str:
    """The normalised street line, less a suite or unit typed at its end."""
    before = _UNIT.sub("", address)
    return norm_street(before) or norm_street(address)


def location_id(address: str, city: str, state: str, zip_code: str) -> str:
    """The ID of a practice address. The suite is not part of it."""
    parts = (
        street_without_unit(address),
        norm_name(city),
        norm_name(state),
        norm_zip(zip_code),
    )
    return _hashed("L", "|".join(parts))


def assign_ids(
    groups: dict[str, str], previous: dict[str, str], first_seen: dict[str, str]
) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """
    Give every group a provider ID, keeping the IDs of earlier runs.

    Args:
        groups: Record id to group key (the NPI, or the cluster key).
        previous: Record id to the provider ID it had before.
        first_seen: Provider ID to the date it was first issued.

    Returns:
        Record id to provider ID, and the ``(old, new)`` pairs that were merged.
    """
    members: dict[str, list[str]] = defaultdict(list)
    for record, key in groups.items():
        members[key].append(record)
    held = {
        key: Counter(previous[r] for r in records if r in previous)
        for key, records in members.items()
    }
    # The group holding most records of an old ID chooses first, so a split is stable.
    order = sorted(members, key=lambda k: (-max(held[k].values(), default=0), k))
    taken: set[str] = set()
    chosen: dict[str, str] = {}
    for key in order:
        free = sorted(
            set(held[key]) - taken, key=lambda i: (first_seen.get(i, "9999"), i)
        )
        if free:
            chosen[key] = free[0]
        else:
            fresh = provider_id(key)
            used = taken | set(previous.values())
            chosen[key] = provider_id(f"{key}|split") if fresh in used else fresh
        taken.add(chosen[key])
    merged = {
        (old, chosen[key])
        for key, counts in held.items()
        for old in counts
        if old != chosen[key] and old not in taken
    }
    ids = {record: chosen[key] for record, key in groups.items()}
    return ids, sorted(merged)
