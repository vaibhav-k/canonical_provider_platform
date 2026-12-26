"""
How good a run is: accuracy, wrong merges, missed matches and what was left over.

Every figure comes from the synthetic answer key and holdout, so it says how the logic
behaves on that data, not how it will behave on real records.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import TypedDict

import pandas as pd

from ..defaults import MIN_MARGIN, THRESHOLD
from ..learned import LearnedScorer, pairs_from_valid_npis
from ..matchers import (
    EnsembleMatcher,
    ensemble_plus,
    pool_matcher,
    registry_matcher,
)
from ..npi import is_valid_npi
from ..stress import as_dicts, rows_to_frame
from .ids import location_id, provider_id
from .pipeline import Run
from .slice import Slice
from .survivorship import COLUMNS, Bands, Canonical, map_specialty

Row = dict[str, str]

DATA_NOTE = "Measured on synthetic data"
FIELDS = ("location", "phone", "specialty", "hours", "accepting_new_patients")

_SITE_VALUES = ("phone", "hours", "accepting_new_patients")
_HIDDEN = {"missing", "invalid_checksum"}
_PLACED = {"match", "clustered", "no_match"}
_JOINED = {"match", "clustered"}
_MAX_WRONG_MERGE = 0.005
_MAX_MISSED_MATCH = 0.05
_MIN_SITE_RECALL = 0.95
_SITE_RECALL_FIELDS = ("location", "phone")
_ACTIVE_PRECISION = 0.95
_UNCONFIRMED_PRECISION = 0.5
_SAMPLE = 5000


class Score(TypedDict):
    """How one matching approach did on the records without a usable NPI."""

    matched: float
    wrong: float


def baseline(
    records: pd.DataFrame,
    verified: pd.DataFrame,
    *,
    taxonomy: dict[str, str] | None = None,
) -> Canonical:
    """
    The simple method to beat: group by NPI and address, keep the newest record.

    Records without a usable NPI are left out, as that method cannot place them.
    """
    rows = as_dicts(records)[1] + as_dicts(verified)[1]
    sites: dict[tuple[str, str], Row] = {}
    providers: dict[str, Row] = {}
    for row in sorted(rows, key=lambda r: (r["source_date"], r["record_id"])):
        number = row["npi"].strip()
        if not is_valid_npi(number):
            continue
        place = location_id(row["address"], row["city"], row["state"], row["zip"])
        sites[number, place] = row
        providers[number] = row
    tables: dict[str, list[Row]] = {
        "provider": [
            dict.fromkeys(COLUMNS["provider"], "")
            | {"provider_id": provider_id(number), "npi": number}
            for number in providers
        ],
        "specialty": [
            {
                "provider_id": provider_id(number),
                "specialty": map_specialty(row["specialty"], taxonomy or {}),
                "band": "active",
            }
            for number, row in providers.items()
        ],
        "provider_at_location": [
            {name: row.get(name, "") for name in COLUMNS["provider_at_location"]}
            | {
                "provider_id": provider_id(number),
                "location_id": place,
                "band": "active",
            }
            for (number, place), row in sites.items()
        ],
    }
    return Canonical(
        **{
            name: rows_to_frame(columns, tables.get(name, []))
            for name, columns in COLUMNS.items()
        }
    )


def _same(field: str, left: str, right: str) -> bool:
    """Whether two values say the same, however they are written."""
    if field == "phone":
        return [c for c in left if c.isdigit()] == [c for c in right if c.isdigit()]
    return left.casefold() == right.casefold()


def _truth_sites(holdout: pd.DataFrame) -> dict[tuple[str, str], Row]:
    """The true values of each (NPI, location) in the holdout."""
    return {
        (
            row["npi"],
            location_id(row["address"], row["city"], row["state"], row["zip"]),
        ): row
        for row in as_dicts(holdout)[1]
    }


def _share(hits: int, total: int) -> float:
    return round(hits / total, 4) if total else 0.0


def field_accuracy(canonical: Canonical, holdout: pd.DataFrame) -> dict[str, float]:
    """
    The share of true holdout values the tables hold, field by field.

    ``location_precision`` is the other way round: the share of the sites listed for
    holdout providers that are true. Historical rows are not counted as listed.
    """
    truth = _truth_sites(holdout)
    numbers = {pair[0] for pair in truth}
    ids = {
        row["npi"]: row["provider_id"]
        for row in as_dicts(canonical.provider)[1]
        if row["npi"] in numbers
    }
    listed = {
        (row["provider_id"], row["location_id"]): row
        for row in as_dicts(canonical.provider_at_location)[1]
        if row["band"] != "historical"
    }
    specialties: dict[str, set[str]] = defaultdict(set)
    for row in as_dicts(canonical.specialty)[1]:
        if row["band"] != "historical":
            specialties[row["provider_id"]].add(row["specialty"].casefold())
    hits: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    for (number, place), true in truth.items():
        site = listed.get((ids.get(number, ""), place))
        totals["location"] += 1
        hits["location"] += site is not None
        for name in _SITE_VALUES:
            if true[name]:
                totals[name] += 1
                hits[name] += site is not None and _same(name, site[name], true[name])
    for number, name in {(r["npi"], r["specialty"]) for r in truth.values()}:
        if name:
            totals["specialty"] += 1
            hits["specialty"] += name.casefold() in specialties[ids.get(number, "")]
    figures = {name: _share(hits[name], totals[name]) for name in FIELDS}
    true_sites = {
        (ids[number], place) for (number, place), _ in truth.items() if number in ids
    }
    claimed = {key for key in listed if key[0] in set(ids.values())}
    figures["location_precision"] = _share(len(claimed & true_sites), len(claimed))
    return figures


def _identities(
    matches: list[Row], key: dict[str, Row]
) -> tuple[dict[str, str], dict[str, str]]:
    """
    Which true provider each issued ID stands for, and the main ID of each provider.

    Records with an NPI decide what an ID stands for; where it has none, all do. The
    main ID of a provider is the one holding most of its records with an NPI.
    """
    votes: dict[str, Counter[str]] = defaultdict(Counter)
    anyone: dict[str, Counter[str]] = defaultdict(Counter)
    for row in matches:
        if not row["provider_id"]:
            continue
        true = key[row["record_id"]]["true_provider_id"]
        anyone[row["provider_id"]][true] += 1
        if key[row["record_id"]]["npi_status"] not in _HIDDEN:
            votes[row["provider_id"]][true] += 1
    stands_for = {
        issued: (votes.get(issued) or counts).most_common(1)[0][0]
        for issued, counts in anyone.items()
    }
    weight = {
        issued: (votes.get(issued, Counter()).total(), counts.total())
        for issued, counts in anyone.items()
    }
    ordered = sorted(stands_for.items(), key=lambda pair: (weight[pair[0]], pair[0]))
    # The heaviest ID of a provider comes last, so it is the one kept.
    main = {true: issued for issued, true in ordered}
    return stands_for, main


def merge_errors(
    matches: pd.DataFrame, answer_key: pd.DataFrame
) -> tuple[float, float]:
    """
    Wrong merges and missed matches among the records without a usable NPI.

    A wrong merge is a record joined to another provider's records, as a share of
    those joined. A missed match is a record placed somewhere else although its
    provider has an ID, as a share of all such records. A record waiting for a
    reviewer is neither.
    """
    rows = as_dicts(matches)[1]
    key = {r["record_id"]: r for r in as_dicts(answer_key)[1]}
    stands_for, main = _identities(rows, key)
    size = Counter(r["provider_id"] for r in rows)
    merged = wrong = missed = 0
    hidden = [r for r in rows if key[r["record_id"]]["npi_status"] in _HIDDEN]
    for row in hidden:
        true = key[row["record_id"]]["true_provider_id"]
        issued = row["provider_id"]
        if issued and row["outcome"] in _JOINED and size[issued] > 1:
            merged += 1
            wrong += stands_for[issued] != true
        if row["outcome"] in _PLACED and true in main and issued != main[true]:
            missed += 1
    return _share(wrong, merged), _share(missed, len(hidden))


def wrong_npis(matches: pd.DataFrame, answer_key: pd.DataFrame) -> int:
    """Records that the matching gave another provider's NPI."""
    true = {r["record_id"]: r["true_npi"] for r in as_dicts(answer_key)[1]}
    return sum(
        r["outcome"] == "match" and r["npi"] != true.get(r["record_id"], r["npi"])
        for r in as_dicts(matches)[1]
    )


def reconcile(records: pd.DataFrame, run: Run) -> pd.DataFrame:
    """Every record that is in no provider, with the reason."""
    held = {r["record_id"] for r in as_dicts(run.canonical.bridge_record_provider)[1]}
    reasons = {r["record_id"]: r["reason"] for r in as_dicts(run.exceptions)[1]}
    left = [
        {
            "record_id": r["record_id"],
            "reason": reasons.get(r["record_id"], "unaccounted") or "needs review",
        }
        for r in as_dicts(records)[1]
        if r["record_id"] not in held
    ]
    return rows_to_frame(["record_id", "reason"], left)


def tune_bands(canonical: Canonical, holdout: pd.DataFrame) -> Bands:
    """
    The cutoffs the holdout supports.

    ``active`` is the lowest confidence from which values are right 95% of the time,
    and ``unconfirmed`` the lowest from which the rest below it are right half the
    time. Without holdout values to judge by, the defaults stand.
    """
    truth = _truth_sites(holdout)
    ids = {provider_id(number): number for (number, _), _ in truth.items()}
    judged: list[tuple[float, bool]] = []
    for row in as_dicts(canonical.lineage)[1]:
        issued, _, place = row["entity_id"].partition("|")
        number = ids.get(issued)
        name = row["field"]
        if number is None or not place or name not in ("location", *_SITE_VALUES):
            continue
        true = truth.get((number, place))
        if name == "location":
            judged.append((float(row["confidence"]), true is not None))
        elif true is not None:
            judged.append(
                (float(row["confidence"]), _same(name, row["value"], true[name]))
            )
    default = Bands()
    active = _cutoff(judged, _ACTIVE_PRECISION, default.active)
    below = [(c, right) for c, right in judged if c < active]
    unconfirmed = _cutoff(below, _UNCONFIRMED_PRECISION, default.unconfirmed)
    return Bands(active=active, unconfirmed=min(unconfirmed, active))


def _cutoff(judged: list[tuple[float, bool]], wanted: float, default: float) -> float:
    """The lowest confidence whose values and all above are right often enough."""
    for cutoff in sorted({c for c, _ in judged}):
        above = [right for c, right in judged if c >= cutoff]
        if sum(above) / len(above) >= wanted:
            return cutoff
    return default


def compare_approaches(
    records: pd.DataFrame,
    registry: pd.DataFrame,
    answer_key: pd.DataFrame,
    *,
    sample: int = _SAMPLE,
    seed: int = 0,
) -> dict[str, Score]:
    """
    The rule ensemble beside a learned scorer on the same records without an NPI.

    At most ``sample`` records are scored, and as many are used to train.
    """
    rng = random.Random(seed)  # noqa: S311  (a reproducible sample, not security)
    columns, rows = as_dicts(records)
    true = {r["record_id"]: r["true_npi"] for r in as_dicts(answer_key)[1]}
    usable = [r for r in rows if is_valid_npi(r["npi"])]
    unusable = [r for r in rows if not is_valid_npi(r["npi"])]
    tested = rows_to_frame(columns, rng.sample(unusable, min(sample, len(unusable))))
    pool = rows_to_frame(columns, usable)
    training = rows_to_frame(columns, rng.sample(usable, min(sample, len(usable))))
    scorer = LearnedScorer().fit(*pairs_from_valid_npis(training, registry))
    approaches = {
        "ensemble-vote": ensemble_plus(registry, pool, votes=True).ensemble,
        "ml-distant": EnsembleMatcher(
            [
                registry_matcher(registry, scorer, name="registry-ml"),
                pool_matcher(pool, scorer, name="pool-ml"),
            ]
        ),
    }
    found: dict[str, Score] = {}
    for name, matcher in approaches.items():
        accepted = [
            r
            for r in as_dicts(matcher.predict(tested))[1]
            if r["predicted_npi"]
            and float(r["score"]) >= THRESHOLD
            and float(r["margin"]) >= MIN_MARGIN
        ]
        right = sum(r["predicted_npi"] == true[r["record_id"]] for r in accepted)
        found[name] = Score(
            matched=_share(right, len(tested)),
            wrong=_share(len(accepted) - right, len(accepted)),
        )
    return found


def accuracy_gate(ours: dict[str, float], simple: dict[str, float]) -> bool:
    """
    Whether the tables are accurate enough beside the baseline.

    The baseline lists every reported site, so it loses no true one and lists many
    false ones. Locations and phones must reach a set recall with a location precision
    no lower than the baseline's; every other field must do at least as well as it.
    """
    others = (f for f in FIELDS if f not in _SITE_RECALL_FIELDS)
    return (
        all(ours[f] >= _MIN_SITE_RECALL for f in _SITE_RECALL_FIELDS)
        and ours["location_precision"] >= simple["location_precision"]
        and all(ours[f] >= simple[f] for f in others)
    )


def report(run: Run, inputs: Slice) -> dict[str, object]:
    """Every figure of one run, ready to write as JSON."""
    ours = field_accuracy(run.canonical, inputs.holdout)
    simple = field_accuracy(
        baseline(inputs.records, inputs.verified, taxonomy=inputs.taxonomy),
        inputs.holdout,
    )
    wrong, missed = merge_errors(run.matches, inputs.answer_key)
    records = len(run.matches)
    left = as_dicts(reconcile(run.inputs.records, run))[1]
    suggested = tune_bands(run.canonical, inputs.holdout)
    return {
        "data_note": DATA_NOTE,
        "as_of": run.as_of.isoformat(),
        "records": records,
        "providers": len(run.canonical.provider),
        "accuracy": ours,
        "baseline_accuracy": simple,
        "wrong_merge": wrong,
        "missed_match": missed,
        "wrong_npi": wrong_npis(run.matches, inputs.answer_key),
        "review_share": _share(int(run.summary["needs_review"]), records),
        "llm_calls_per_million": round(run.summary["llm_calls"] * 1e6 / records),
        "run_seconds": run.summary["run_seconds"],
        "id_changes": run.summary["merged_ids"],
        "unaccounted": sum(r["reason"] == "unaccounted" for r in left),
        "suggested_bands": {
            "active": suggested.active,
            "unconfirmed": suggested.unconfirmed,
        },
        "gates": {
            "wrong_merge": wrong <= _MAX_WRONG_MERGE,
            "missed_match": missed <= _MAX_MISSED_MATCH,
            "accuracy": accuracy_gate(ours, simple),
        },
    }
