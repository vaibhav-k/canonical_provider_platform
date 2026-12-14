"""
Retrieval recall: how often the true provider is among the candidates at all.

Every approach picks its answer from a short list of candidates, so the list sets a
ceiling that no scoring, ranking or model judgement can lift. This module measures that
ceiling and how close each way of building the list gets to it, so that effort goes
where the loss actually is: into finding candidates, or into choosing among them.

Three numbers matter for each test file:

* the share of records whose true NPI exists anywhere in the registry or the pool
  (``reachable``): the absolute ceiling, the same figure ``--stress`` reports;
* the share whose true NPI is among the top ``k`` candidates, for several ``k``;
* the gap between the two at the largest ``k``: records a better retrieval step could
  still recover. The rest are lost whatever is done with the list.

Run it with ``npifinder --recall``; it is offline unless ``--recall-embedding`` is also
given.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from .matchers import Candidates

# Candidate-list sizes reported, smallest first.
KS = (1, 3, 5, 10)


def reachable_npis(registry: pd.DataFrame, pool: pd.DataFrame) -> set[str]:
    """
    NPIs that exist anywhere in the references: every registry row, and every pool row
    that carries an NPI. A record whose true NPI is not here cannot be answered
    correctly by any approach.
    """
    found = {str(n) for n in registry["npi"].tolist() if str(n)}
    found.update(str(n) for n in pool["npi"].tolist() if str(n) and str(n) != "nan")
    return found


def ranked_npis(candidates: Candidates) -> dict[str, list[str]]:
    """Keep only the NPIs of a ``Candidates`` mapping, best first."""
    return {rid: [npi for npi, _, _ in found] for rid, found in candidates.items()}


def interleave(
    first: Mapping[str, Sequence[str]], second: Mapping[str, Sequence[str]]
) -> dict[str, list[str]]:
    """
    Alternate two ranked lists (first, second, first, second, ...), skipping repeats.

    Its top ``k`` holds the best of each source for the same number of candidates as a
    single source's top ``k``, so the comparison shows whether a second source earns its
    place at equal cost, which is what the adjudicator pays for.
    """
    out: dict[str, list[str]] = {}
    for rid in first.keys() | second.keys():
        merged: list[str] = []
        a, b = first.get(rid, ()), second.get(rid, ())
        for i in range(max(len(a), len(b))):
            for found in (a[i : i + 1], b[i : i + 1]):
                merged += [n for n in found if n not in merged]
        out[rid] = merged
    return out


def recall_table(
    sources: Mapping[str, Mapping[str, Sequence[str]]],
    truth: Mapping[str, str],
    reachable: set[str],
    ks: Sequence[int] = KS,
) -> pd.DataFrame:
    """
    Share of records whose true NPI is among the first ``k`` candidates, per source.

    Args:
        sources: Source name to ``record_id`` to its ranked NPIs (best first). A source
            may hold fewer than ``k`` NPIs for a record; missing records count as
            misses.
        truth: ``record_id`` to the true NPI, for the records being scored.
        reachable: NPIs that exist in the references (see ``reachable_npis``).
        ks: Candidate-list sizes to report.

    Returns:
        One row per source with a column ``top<k>`` for each ``k``, plus a final row
        ``reachable`` giving the ceiling in every column.
    """
    total = len(truth)
    ceiling = sum(npi in reachable for npi in truth.values()) / total if total else 0.0
    rows: list[tuple[object, ...]] = []
    for name, ranked in sources.items():
        rows.append(
            (
                name,
                *(
                    (
                        sum(truth[rid] in ranked.get(rid, ())[:k] for rid in truth)
                        / total
                        if total
                        else 0.0
                    )
                    for k in ks
                ),
            )
        )
    rows.append(("reachable (ceiling)", *([ceiling] * len(ks))))
    return pd.DataFrame(rows, columns=["source", *(f"top{k}" for k in ks)])
