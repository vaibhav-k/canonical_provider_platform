# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
"""
``match_records`` on Spark, a state at a time, for more records than one machine holds.

The answers are those of ``match_records`` with no model and no earlier run. Records
and the reference rows they can reach travel to the same task, so nothing is shared
through files. Records that nobody can place come back to the driver to be grouped.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from time import perf_counter

import pandas as pd
from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as sf
from pyspark.sql.types import StringType, StructField, StructType

from ..defaults import THRESHOLD
from ..pipeline import read_csv
from ..stress import as_dicts, rows_to_frame
from .ids import cluster_unmatched, provider_id
from .match import (
    MATCH_COLUMNS,
    SCORED_COLUMNS,
    in_other_states,
    match_records,
    score_partition,
    valid_npi_row,
)
from .npicheck import npi_status
from .partition import buckets, first_names
from .pipeline import standardise

# Columns added here and dropped before the result.
_STATUS, _STATE, _BUCKET, _KIND, _ORDER = "_status", "_state", "_bucket", "_k", "_o"
_PART = "_part"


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


def _with_status(records: DataFrame, registry: DataFrame, parts: int) -> DataFrame:
    """Add each record's NPI status, meeting it with its registry entry."""
    columns, held = records.columns, registry.columns

    def run(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
        found = _text(left, columns)
        found[_STATUS] = npi_status(found, _text(right, held)).to_numpy()
        return found

    def part(column: str) -> Column:
        return sf.pmod(sf.hash(sf.trim(sf.coalesce(sf.col(column), sf.lit("")))), parts)

    return (
        records.withColumn(_PART, part("npi"))
        .groupBy(_PART)
        .cogroup(registry.withColumn(_PART, part("npi")).groupBy(_PART))
        .applyInPandas(run, _strings([*columns, _STATUS]))
    )


def _reference(
    registry: DataFrame, pool: DataFrame, tasks: DataFrame
) -> tuple[DataFrame, DataFrame]:
    """
    For each state in ``tasks``, the rows ``partition.reference_for`` would keep.

    ``tasks`` has one row per state. The order column keeps the input order.
    """
    states = sf.broadcast(tasks.select(sf.col(_STATE).alias("_for")))
    near = pool.withColumn("_at", _state_of("state")).join(
        states,
        (sf.col("_for") == "")
        | (sf.col("_at") == sf.col("_for"))
        | (sf.col("_at") == ""),
    )
    placed = registry.withColumn("_at", _state_of("state"))
    own = placed.join(
        states,
        (sf.col("_for") == "")
        | (sf.col("_at") == sf.col("_for"))
        | (sf.col("_at") == ""),
    )
    named = near.select(sf.trim("npi").alias("npi"), "_for").distinct()
    entries = placed.join(named, "npi")
    held = own.unionByName(entries).dropDuplicates(["_for", _ORDER])
    return (
        held.drop("_at").withColumnRenamed("_for", _STATE),
        near.drop("_at").withColumnRenamed("_for", _STATE),
    )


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
    """``score_partition`` over the records without a usable NPI, a state at a time."""
    counts = {r[_STATE]: r["count"] for r in rest.groupBy(_STATE).count().collect()}
    schema = _strings(SCORED_COLUMNS)
    split = buckets(counts, per_task)
    clock.note("tasks", sum(split.values()))
    clock.note("largest_state_records", max(counts.values(), default=0))
    if not counts:
        return spark.createDataFrame([], schema)
    columns, held = valid.columns, registry.columns
    tasks = spark.createDataFrame(list(split.items()), f"{_STATE} string, _n int")
    near_registry, near_pool = _reference(
        registry.withColumn(_ORDER, sf.monotonically_increasing_id()),
        valid.withColumn(_ORDER, sf.monotonically_increasing_id()),
        tasks,
    )
    reference = near_registry.withColumn(_KIND, sf.lit("registry")).unionByName(
        near_pool.withColumn(_KIND, sf.lit("pool")), allowMissingColumns=True
    )
    sizes = reference.groupBy(_STATE).count().collect()
    clock.note("largest_state_reference_rows", max(r["count"] for r in sizes))
    for row in sizes:
        if row["count"] > max_reference_rows:
            raise ValueError(
                f"state '{row[_STATE]}' needs {row['count']} reference rows, "
                f"more than {max_reference_rows}"
            )
    numbers = sf.explode(sf.sequence(sf.lit(0), sf.col("_n") - 1)).alias(_BUCKET)
    copies = sf.broadcast(tasks.select(_STATE, numbers))
    dealt = rest.join(sf.broadcast(tasks), _STATE).withColumn(
        _BUCKET, sf.pmod(sf.hash("record_id"), sf.col("_n"))
    )
    carried = {r[0] for r in valid.select(sf.trim("npi")).distinct().collect()}

    def score(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
        ordered = right.sort_values(_ORDER)
        return score_partition(
            _text(left, columns),
            _text(ordered[ordered[_KIND] == "registry"], held),
            _text(ordered[ordered[_KIND] == "pool"], columns),
            across_states=False,
            carried=carried,
            names=names,
        )

    clock.lap("reference")
    return (
        dealt.groupBy(_STATE, _BUCKET)
        .cogroup(reference.join(copies, _STATE).groupBy(_STATE, _BUCKET))
        .applyInPandas(score, schema)
        .persist()
    )


def match_spark(
    spark: SparkSession,
    records: DataFrame,
    registry: DataFrame,
    taxonomy: dict[str, str],
    *,
    per_task: int = 20_000,
    max_reference_rows: int = 3_000_000,
    max_loose: int = 500_000,
    timings: dict[str, float] | None = None,
) -> DataFrame:
    """
    Match every record of a fresh run.

    Args:
        spark: The session.
        records: Records in the source layout, all columns text.
        registry: NPPES rows, all columns text, one per NPI.
        taxonomy: Specialty spellings to standard names.
        per_task: Records of one state that one task scores.
        max_reference_rows: Most reference rows a task may be given.
        max_loose: Most records nobody can place that the driver will group.
        timings: Filled with the seconds of each stage and the size of the work.
            Asking computes each stage as it ends, which can add a little time.

    Returns:
        ``MATCH_COLUMNS``, one row per record, in no particular order.

    Raises:
        ValueError: A record id repeats, or one of the two limits is passed.
    """
    clock = _Clock(timings)
    if records.groupBy("record_id").count().where("count > 1").take(1):
        raise ValueError("record_id values must be unique")
    clock.lap("check_ids")
    columns = records.columns
    parts = int(spark.conf.get("spark.sql.shuffle.partitions") or "200")
    ready = _with_status(_standardised(records, taxonomy), registry, parts).persist()
    valid = ready.where(sf.col(_STATUS) == "valid").select(columns)
    rest = ready.where(sf.col(_STATUS) != "valid").withColumn(
        _STATE, _state_of("state")
    )
    clock.lap("npi_status", ready)
    whole = registry.toPandas().fillna("")
    clock.lap("registry_to_driver")
    names = first_names(whole)
    clock.lap("first_names")
    scored = _score_rest(
        spark, rest, valid, registry, names, per_task, max_reference_rows, clock
    )
    clock.lap("score", scored)
    changed, ids = _group_loose(scored, rest.select(columns), whole, max_loose)
    clock.lap("group_loose")
    return _finish(ready, scored, changed, ids)


def compare_with_single_process(
    spark: SparkSession, data: Path, *, per_task: int = 20_000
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
    scored: DataFrame, rest: DataFrame, registry: pd.DataFrame, max_loose: int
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
    changed = in_other_states(unplaced, registry)
    left = unplaced[~unplaced["record_id"].isin(list(changed))]
    groups = cluster_unmatched(left, threshold=THRESHOLD)
    return changed, {i: provider_id(key) for i, key in groups.items()}
