# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
"""
``match_records`` on Spark, a state at a time, for more records than one machine holds.

The answers are those of ``match_records`` with no model and no earlier run. Records
and the reference rows they can reach travel to the same task, so nothing is shared
through files. Records that nobody can place come back to the driver to be grouped.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from math import ceil
from pathlib import Path
from time import perf_counter

import pandas as pd
from pyspark.sql import Column, DataFrame, SparkSession, Window
from pyspark.sql import functions as sf
from pyspark.sql.types import StringType, StructField, StructType

from ..defaults import THRESHOLD
from ..matchers import ROW_COUNT
from ..normalize import norm_phone
from ..npi import is_valid_npi
from ..pipeline import read_csv
from ..stress import as_dicts, rows_to_frame
from .ids import cluster_unmatched, provider_id
from .match import (
    MATCH_COLUMNS,
    SCORED_COLUMNS,
    in_other_states,
    match_records,
    score_partition,
    signatures,
    valid_npi_row,
)
from .npicheck import npi_status
from .partition import buckets, first_names, record_keys, row_keys
from .pipeline import standardise

# Columns added here and dropped before the result.
_STATUS, _STATE, _BUCKET, _KIND, _ORDER = "_status", "_state", "_bucket", "_k", "_o"
_PART, _SAME, _SIGNATURE = "_part", "_same", "_signature"
_CARRIED = "_carried"
# The columns of a record that ``prepare`` reads, so all that a pool row needs.
_POOL_COLUMNS = (
    "record_id",
    "npi",
    "first_name",
    "middle_name",
    "last_name",
    "suffix",
    "address",
    "zip",
    "phone",
    "specialty",
    "state",
)


class _Clock:
    """Note how long each stage took, when somebody asked."""

    def __init__(self, into: dict[str, float] | None) -> None:
        self.into = into
        self.last = perf_counter()

    def lap(self, stage: str, frame: DataFrame | None = None) -> None:
        """End ``stage``; ``frame`` is what it built, computed now to time it."""
        if self.into is None:
            return
        if frame is not None:
            frame.count()
        now = perf_counter()
        self.into[f"{stage}_seconds"] = round(now - self.last, 1)
        self.last = now

    def note(self, name: str, value: float) -> None:
        if self.into is not None:
            self.into[name] = value


def _strings(names: Iterable[str]) -> StructType:
    return StructType([StructField(n, StringType()) for n in names])


def _state_of(column: str) -> Column:
    """As ``partition.state_keys``."""
    return sf.upper(sf.trim(sf.coalesce(sf.col(column), sf.lit(""))))


def _text(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return frame[columns].fillna("").astype(str)


def _standardised(records: DataFrame, taxonomy: dict[str, str]) -> DataFrame:
    columns = records.columns

    def run(batches: Iterable[pd.DataFrame]) -> Iterable[pd.DataFrame]:
        for batch in batches:
            yield standardise(_text(batch, columns), taxonomy)[columns]

    return records.mapInPandas(run, _strings(columns))


def _usable(number: str | None) -> str:
    """The NPI as ``npi_status`` looks it up, or blank if it can never be valid."""
    text = (number or "").strip()
    return text if is_valid_npi(text) else ""


def _with_status(records: DataFrame, registry: DataFrame, parts: int) -> DataFrame:
    """
    Add each record's NPI status, meeting it with its registry entry.

    ``registry`` is numbered in its input order where it has been spread.
    """
    columns = records.columns
    held = [c for c in registry.columns if c != _ORDER]

    def run(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
        if left.empty:
            # pandas 3 cannot send an emptied Arrow column back to Spark.
            return pd.DataFrame(columns=[*columns, _STATUS])
        found = _text(left, columns)
        if _ORDER in right:
            # The later of two entries for an NPI wins, as it does on one machine.
            right = right.sort_values(_ORDER)
        found[_STATUS] = npi_status(found, _text(right, held)).to_numpy()
        return found

    def part(column: Column) -> Column:
        return sf.pmod(sf.hash(column), parts)

    # Only a well-formed NPI needs its registry entry. Every other record, most of
    # them blank, may go to any task, so they are spread instead of piling into one.
    usable = sf.udf(_usable, StringType(), useArrow=True)
    number = usable(sf.col("npi"))
    place = sf.when(number != "", number).otherwise(sf.col("record_id"))
    return (
        records.withColumn(_PART, part(place))
        .groupBy(_PART)
        .cogroup(registry.withColumn(_PART, part(number)).groupBy(_PART))
        .applyInPandas(run, _strings([*columns, _STATUS]))
    )


def _first_names(registry: DataFrame) -> set[str]:
    """``partition.first_names`` of the registry, worked out where its rows are."""
    columns = registry.columns

    def run(batches: Iterable[pd.DataFrame]) -> Iterable[pd.DataFrame]:
        for batch in batches:
            found = sorted(first_names(_text(batch, columns)))
            yield pd.DataFrame({"first": found}, dtype=str)

    found = registry.mapInPandas(run, _strings(["first"])).distinct().collect()
    return {row["first"] for row in found}


def _sharing_a_phone(registry: DataFrame, phones: set[str]) -> DataFrame:
    """The registry rows whose phone, as compared, is one of ``phones``."""
    columns = [c for c in registry.columns if c != _ORDER]

    def run(batches: Iterable[pd.DataFrame]) -> Iterable[pd.DataFrame]:
        for batch in batches:
            text = _text(batch, columns)
            text[_ORDER] = batch[_ORDER].to_numpy()
            yield text[text["phone"].map(norm_phone).isin(phones)]

    return registry.mapInPandas(run, _strings(columns).add(_ORDER, "long"))


def _marked(registry: DataFrame, valid: DataFrame) -> DataFrame:
    """Add to each registry row whether a record with a usable NPI holds its NPI."""
    held = valid.select(sf.trim("npi").alias(_CARRIED)).distinct()
    return (
        registry.join(held, sf.trim(registry["npi"]) == held[_CARRIED], "left")
        .withColumn(_CARRIED, sf.col(_CARRIED).isNotNull())
        .select(*registry.columns, _CARRIED)
    )


def _copies(rest: DataFrame) -> DataFrame:
    """``record_id`` and the ID of the first record that reads the same."""
    columns = rest.columns

    def run(batches: Iterable[pd.DataFrame]) -> Iterable[pd.DataFrame]:
        for batch in batches:
            yield pd.DataFrame(
                {
                    "record_id": batch["record_id"],
                    _SIGNATURE: signatures(_text(batch, columns)),
                }
            )

    alike = Window.partitionBy(_SIGNATURE)
    return rest.mapInPandas(run, _strings(["record_id", _SIGNATURE])).select(
        "record_id", sf.min("record_id").over(alike).alias(_SAME)
    )


def _collapsed(valid: DataFrame) -> DataFrame:
    """
    The pool: one row for the records of an NPI that read the same, and their number.

    The row kept is the first in input order, so ties fall as they did.
    """
    columns = [c for c in _POOL_COLUMNS if c in valid.columns]
    numbered = valid.select(columns).withColumn(
        _ORDER, sf.monotonically_increasing_id()
    )
    schema = _strings(columns).add(_ORDER, "long").add(_SIGNATURE, "string")

    def run(batches: Iterable[pd.DataFrame]) -> Iterable[pd.DataFrame]:
        for batch in batches:
            text = _text(batch, columns)
            text[_ORDER] = batch[_ORDER].to_numpy()
            text[_SIGNATURE] = signatures(text[columns])
            yield text

    alike = Window.partitionBy(_SIGNATURE, "npi")
    return (
        numbered.mapInPandas(run, schema)
        .withColumn(ROW_COUNT, sf.count(sf.lit(1)).over(alike).cast("string"))
        .withColumn("_first", sf.min(_ORDER).over(alike))
        .where(sf.col(_ORDER) == sf.col("_first"))
        .drop("_first", _SIGNATURE)
    )


def _keys(rest: DataFrame) -> DataFrame:
    """``partition.record_keys`` of every record, with its state."""
    columns = rest.columns

    def run(batches: Iterable[pd.DataFrame]) -> Iterable[pd.DataFrame]:
        for batch in batches:
            keys = record_keys(_text(batch, columns))
            states = dict(zip(batch["record_id"], batch[_STATE], strict=True))
            keys[_STATE] = keys["record_id"].map(states)
            yield keys[["record_id", "side", "key", "name", _STATE]]

    return rest.mapInPandas(run, _strings(["record_id", "side", "key", "name", _STATE]))


def _row_keys(rows: DataFrame, side: str) -> DataFrame:
    """``partition.row_keys`` of every reference row, by its order number."""
    columns = [c for c in rows.columns if c != _ORDER]

    def run(batches: Iterable[pd.DataFrame]) -> Iterable[pd.DataFrame]:
        for batch in batches:
            keys = row_keys(_text(batch, columns), side)
            keys[_ORDER] = batch[_ORDER].to_numpy()[keys["position"].to_numpy()]
            yield keys[[_ORDER, "key"]]

    return rows.mapInPandas(run, f"{_ORDER} long, key string")


def _deal(rest: DataFrame, keys: DataFrame, split: DataFrame) -> DataFrame:
    """
    Give each record a task of its state.

    Records are dealt in surname order, so that those that look for the same rows
    meet in one task. A record with no key at all is dealt too.
    """
    state = Window.partitionBy(_STATE)
    order = state.orderBy("name", "record_id")
    place = (sf.row_number().over(order) - 1) / sf.count(sf.lit(1)).over(state)
    names = keys.select("record_id", "name").distinct()
    return (
        rest.select("record_id", _STATE)
        .join(names, "record_id", "left")
        .fillna("", ["name"])
        .join(sf.broadcast(split), _STATE)
        .select("record_id", _STATE, sf.floor(place * sf.col("_n")).alias(_BUCKET))
    )


def _reference(registry: DataFrame, pool: DataFrame, wanted: DataFrame) -> DataFrame:
    """
    For each task, the rows ``partition.reachable`` would keep, by their number.

    ``wanted`` holds the state, task, side and key of every look a task takes. Only
    the order number and kind of each row are returned: a row is needed by many
    tasks, and its columns are joined on where it is scored.
    """

    def reached(rows: DataFrame, side: str) -> DataFrame:
        looks = wanted.where(sf.col("side") == side)
        found = (
            looks.join(_row_keys(rows, side), "key")
            .select(_STATE, _BUCKET, _ORDER)
            .distinct()
        )
        return (
            found.join(rows.select(_ORDER, _state_of("state").alias("_at")), _ORDER)
            .where(
                (sf.col(_STATE) == "")
                | (sf.col("_at") == sf.col(_STATE))
                | (sf.col("_at") == "")
            )
            .select(_STATE, _BUCKET, _ORDER)
        )

    near = reached(pool, "pool")
    numbers = pool.select(_ORDER, sf.trim("npi").alias("npi"))
    named = near.join(numbers, _ORDER).select("npi", _STATE, _BUCKET).distinct()
    entries = registry.select(_ORDER, "npi").join(named, "npi")
    held = (
        reached(registry, "registry")
        .unionByName(entries.select(_STATE, _BUCKET, _ORDER))
        .distinct()
    )
    return held.withColumn(_KIND, sf.lit("registry")).unionByName(
        near.withColumn(_KIND, sf.lit("pool"))
    )


def _with_rows(reference: DataFrame, registry: DataFrame, pool: DataFrame) -> DataFrame:
    """The columns of every row that ``_reference`` numbered."""

    def of(kind: str, rows: DataFrame) -> DataFrame:
        return reference.where(sf.col(_KIND) == kind).join(rows, _ORDER)

    return of("registry", registry).unionByName(
        of("pool", pool), allowMissingColumns=True
    )


def _renewed(frame: DataFrame) -> DataFrame:
    """The same frame with columns Spark does not mistake for another frame's."""
    return frame.select([sf.col(c).alias(c) for c in frame.columns])


def _finer(
    split: Mapping[str, int],
    counts: Mapping[str, int],
    sizes: Iterable[tuple[str, int]],
    limit: int,
) -> dict[str, int]:
    """
    More tasks for each state that has a task over ``limit`` reference rows.

    Raises:
        ValueError: A state already has one record in a task, and it is still over.
    """
    largest: dict[str, int] = {}
    for state, rows in sizes:
        if rows > limit:
            largest[state] = max(rows, largest.get(state, 0))
    for state, rows in largest.items():
        if split[state] >= counts[state]:
            raise ValueError(
                f"a task of state '{state}' needs {rows} reference rows, "
                f"more than {limit}"
            )
    return {
        state: min(counts[state], split[state] * ceil(rows / limit))
        for state, rows in largest.items()
    }


def _fitted(
    spark: SparkSession,
    distinct: DataFrame,
    keys: DataFrame,
    registry: DataFrame,
    pool: DataFrame,
    counts: Mapping[str, int],
    per_task: int,
    max_reference_rows: int,
    clock: _Clock,
) -> tuple[DataFrame, DataFrame]:
    """
    Deal the records into tasks that each need no more than ``max_reference_rows``.

    A state with a task over the limit is split further and everything is dealt
    again. The results do not depend on how the records are split.

    Returns:
        The task of each record, and the reference row numbers of each task, both
        stored.
    """
    split = buckets(counts, per_task)
    while True:
        dealt = _deal(
            distinct,
            keys,
            spark.createDataFrame(list(split.items()), f"{_STATE} string, _n int"),
        ).persist()
        wanted = (
            keys.join(dealt.select("record_id", _BUCKET), "record_id")
            .select(_STATE, _BUCKET, "side", "key")
            .distinct()
        )
        reference = _reference(registry, pool, wanted).persist()
        sizes = [
            (r[_STATE], r["count"])
            for r in reference.groupBy(_STATE, _BUCKET).count().collect()
        ]
        finer = _finer(split, counts, sizes, max_reference_rows)
        if not finer:
            break
        reference.unpersist()
        dealt.unpersist()
        split |= finer
    clock.note("tasks", sum(split.values()))
    clock.note("largest_task_reference_rows", max((n for _, n in sizes), default=0))
    return dealt, reference


def _score_rest(
    spark: SparkSession,
    rest: DataFrame,
    valid: DataFrame,
    registry: DataFrame,
    names: set[str],
    per_task: int,
    max_reference_rows: int,
    clock: _Clock,
) -> DataFrame:
    """
    ``score_partition`` over the records without a usable NPI, a task at a time.

    ``registry`` is numbered in its input order, which the joins do not keep.

    Records that read the same are dealt and scored as one, then each gets the row.
    """
    copies = _copies(rest).persist()
    firsts = copies.where(sf.col("record_id") == sf.col(_SAME)).select("record_id")
    distinct = rest.join(firsts, "record_id", "left_semi")
    counts = {r[_STATE]: r["count"] for r in distinct.groupBy(_STATE).count().collect()}
    schema = _strings(SCORED_COLUMNS)
    clock.note("distinct_records", sum(counts.values()))
    clock.note("largest_state_records", max(counts.values(), default=0))
    if not counts:
        clock.note("tasks", 0)
        return spark.createDataFrame([], schema)
    columns = rest.drop(_STATUS, _STATE).columns
    held = [c for c in registry.columns if c != _ORDER]
    numbered = _marked(registry, valid).persist()
    pool = _collapsed(valid).persist()
    kept = [c for c in pool.columns if c != _ORDER]
    if clock.into is not None:
        clock.note("valid_records", valid.count())
        clock.note("pool_rows", pool.count())
    keys = _keys(distinct).persist()
    dealt, reference = _fitted(
        spark,
        distinct,
        keys,
        numbered,
        pool,
        counts,
        per_task,
        max_reference_rows,
        clock,
    )

    def score(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
        ordered = right.sort_values(_ORDER)
        entries = ordered[ordered[_KIND] == "registry"]
        marked = entries[_CARRIED].fillna(False).astype(bool)
        return score_partition(
            _text(left, columns),
            _text(entries, held),
            _text(ordered[ordered[_KIND] == "pool"], kept),
            across_states=False,
            carried=set(entries.loc[marked, "npi"].str.strip()),
            names=names,
        )

    clock.lap("reference")
    scored = (
        distinct.join(dealt.select("record_id", _BUCKET), "record_id")
        .groupBy(_STATE, _BUCKET)
        .cogroup(
            _renewed(_with_rows(reference, numbered, pool)).groupBy(_STATE, _BUCKET)
        )
        .applyInPandas(score, schema)
    )
    result = (
        scored.withColumnRenamed("record_id", _SAME)
        .join(copies, _SAME)
        .select(*SCORED_COLUMNS)
        .persist()
    )
    # Computed now, so that what it was built from need not stay stored.
    result.count()
    for frame in (reference, dealt, keys, pool, numbered, copies):
        frame.unpersist()
    return result


def match_spark(
    spark: SparkSession,
    records: DataFrame,
    registry: DataFrame,
    taxonomy: dict[str, str],
    *,
    per_task: int = 1_000,
    max_reference_rows: int = 3_000_000,
    max_loose: int = 500_000,
    timings: dict[str, float] | None = None,
    held: list[DataFrame] | None = None,
) -> DataFrame:
    """
    Match every record of a fresh run.

    Args:
        spark: The session.
        records: Records in the source layout, all columns text.
        registry: NPPES rows, all columns text, one per NPI.
        taxonomy: Specialty spellings to standard names.
        per_task: Records of one state that one task scores. Each task is given
            only the reference rows its records can reach.
        max_reference_rows: Most reference rows a task may be given. A state with a
            task over it is split into more tasks.
        max_loose: Most records nobody can place that the driver will group.
        timings: Filled with the seconds of each stage and the size of the work.
            Asking computes each stage as it ends, which can add a little time.
        held: Filled with the stored tables the result reads. Call ``unpersist`` on
            each once the result is saved.

    Returns:
        ``MATCH_COLUMNS``, one row per record, in no particular order.

    Raises:
        ValueError: A record id repeats, one record alone needs more than
            ``max_reference_rows``, or ``max_loose`` is passed.
    """
    clock = _Clock(timings)
    if records.groupBy("record_id").count().where("count > 1").take(1):
        raise ValueError("record_id values must be unique")
    clock.lap("check_ids")
    columns = records.columns
    parts = int(spark.conf.get("spark.sql.shuffle.partitions") or "200")
    # A CSV file with quoted line breaks is read by one task, so the registry is
    # numbered in that order and then spread for the work that follows.
    ordered = (
        registry.withColumn(_ORDER, sf.monotonically_increasing_id())
        .repartition(2 * spark.sparkContext.defaultParallelism)
        .persist()
    )
    registry = ordered.drop(_ORDER)
    ready = _with_status(_standardised(records, taxonomy), ordered, parts).persist()
    valid = ready.where(sf.col(_STATUS) == "valid").select(columns)
    rest = ready.where(sf.col(_STATUS) != "valid").withColumn(
        _STATE, _state_of("state")
    )
    clock.lap("npi_status", ready)
    names = _first_names(registry)
    clock.lap("first_names")
    scored = _score_rest(
        spark, rest, valid, ordered, names, per_task, max_reference_rows, clock
    )
    clock.lap("score", scored)
    changed, ids = _group_loose(scored, rest.select(columns), ordered, max_loose)
    clock.lap("group_loose")
    ordered.unpersist()
    if held is not None:
        held += [ready, scored]
    return _finish(ready, scored, changed, ids)


def compare_with_single_process(
    spark: SparkSession, data: Path, *, per_task: int = 1_000
) -> dict[str, float]:
    """
    Match a data folder with ``match_spark`` and ``match_records``, without a model.

    Args:
        spark: The session.
        data: A folder with ``records.csv``, ``registry.csv`` and ``taxonomy.csv``.
        per_task: As in ``match_spark``.

    Returns:
        The records, the rows that differ between the two, the seconds of each,
        and the ``timings`` of ``match_spark``.
    """
    records = read_csv(data / "records.csv").fillna("")
    registry = read_csv(data / "registry.csv").fillna("")
    taxonomy = {
        r["source_value"]: r["standard"]
        for r in as_dicts(read_csv(data / "taxonomy.csv"))[1]
    }
    stages: dict[str, float] = {}
    started = perf_counter()
    sent = spark.createDataFrame(records), spark.createDataFrame(registry)
    stages["send_inputs_seconds"] = round(perf_counter() - started, 1)
    table = match_spark(spark, *sent, taxonomy, per_task=per_task, timings=stages)
    collecting = perf_counter()
    spread = {row["record_id"]: row.asDict() for row in table.collect()}
    stages["collect_seconds"] = round(perf_counter() - collecting, 1)
    spark_seconds = perf_counter() - started
    started = perf_counter()
    whole, _ = match_records(standardise(records, taxonomy), registry)
    single = {row["record_id"]: row for row in as_dicts(whole)[1]}
    single_seconds = perf_counter() - started
    differing = sum(
        spread.get(i) != single.get(i) for i in spread.keys() | single.keys()
    )
    return {
        "records": len(records),
        "differing": differing,
        "spark_seconds": round(spark_seconds, 1),
        "single_process_seconds": round(single_seconds, 1),
        **stages,
    }


def _finish(
    ready: DataFrame,
    scored: DataFrame,
    changed: dict[str, dict[str, str]],
    ids: dict[str, str],
) -> DataFrame:
    """Join the two kinds of record and give each its NPI status and provider ID."""

    def run(batches: Iterable[pd.DataFrame]) -> Iterable[pd.DataFrame]:
        for batch in batches:
            rows: list[dict[str, str]] = []
            for row in as_dicts(batch.fillna(""))[1]:
                record_id = row["record_id"]
                if row.pop(_STATUS) == "valid":
                    status = "valid"
                    row = valid_npi_row(row["npi"]) | {"record_id": record_id}
                else:
                    status = row.pop("_was")
                    row |= changed.get(record_id, {})
                found = ids.get(record_id) or (
                    provider_id(row["npi"]) if row["npi"] else ""
                )
                rows.append(row | {"npi_status": status, "provider_id": found})
            yield rows_to_frame(list(MATCH_COLUMNS), rows)

    was = ready.select("record_id", sf.col(_STATUS).alias("_was"))
    took = scored.join(was.where(sf.col("_was") != "valid"), "record_id")
    kept = ready.where(sf.col(_STATUS) == "valid").select("record_id", "npi", _STATUS)
    return (
        took.withColumn(_STATUS, sf.lit("scored"))
        .unionByName(kept, allowMissingColumns=True)
        .mapInPandas(run, _strings(MATCH_COLUMNS))
    )


def _group_loose(
    scored: DataFrame, rest: DataFrame, registry: DataFrame, max_loose: int
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """
    Deal with the records nobody could place, on the driver.

    Returns:
        Changed columns by record id, and the provider ID of each grouped record.
    """
    loose = scored.where(sf.col("outcome") == "clustered").select("record_id")
    found = loose.count()
    if found > max_loose:
        raise ValueError(f"{found} records nobody can place, more than {max_loose}")
    if not found:
        return {}, {}
    unplaced = _text(rest.join(loose, "record_id").toPandas(), rest.columns)
    phones = {norm_phone(value) for value in unplaced["phone"]} - {""}
    # Back in input order, which decides between providers that score alike.
    near = _sharing_a_phone(registry, phones).toPandas().sort_values(_ORDER)
    near = near.drop(columns=_ORDER).fillna("")
    changed = in_other_states(unplaced, near)
    left = unplaced[~unplaced["record_id"].isin(list(changed))]
    groups = cluster_unmatched(left, threshold=THRESHOLD)
    return changed, {i: provider_id(key) for i, key in groups.items()}
