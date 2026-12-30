# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportPrivateUsage=false
"""Matching on Spark gives the table that matching in one process gives."""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pyspark.sql")

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as sf

from canonical.hard_cases import raw_inputs
from canonical.registries import big_registry
from npifinder.canonical import spark_match
from npifinder.canonical.match import MATCH_COLUMNS, match_records
from npifinder.canonical.pipeline import standardise
from npifinder.canonical.spark_match import compare_with_single_process, match_spark
from npifinder.canonical.volume import block_records, taxonomy_for
from npifinder.canonical.volume_spark import (
    generate_records,
    read_table,
    time_spark_match,
)
from npifinder.npi import is_valid_npi
from npifinder.stress import as_dicts

pytestmark = [
    # Spark and py4j raise deprecation and unclosed-socket warnings of their own.
    pytest.mark.filterwarnings("ignore"),
    pytest.mark.skipif(
        not (shutil.which("java") or os.environ.get("JAVA_HOME")),
        reason="Spark needs Java",
    ),
    pytest.mark.skipif(
        sys.platform == "win32", reason="local Spark is not set up on Windows"
    ),
]


@pytest.fixture(scope="module")
def spark() -> Iterator[SparkSession]:
    src = str(Path(__file__).parents[2] / "src")
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYTHONPATH"] = os.pathsep.join([src, os.environ.get("PYTHONPATH", "")])
    session = (
        SparkSession.builder.master("local[2]")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


def _by_id(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return sorted(rows, key=lambda r: r["record_id"])


def _run(spark: SparkSession, **options: Any) -> list[dict[str, str]]:
    records, registry, taxonomy = raw_inputs()
    table = match_spark(
        spark,
        spark.createDataFrame(records),
        spark.createDataFrame(registry),
        taxonomy,
        **options,
    )
    assert table.columns == list(MATCH_COLUMNS)
    return _by_id([row.asDict() for row in table.collect()])


@pytest.mark.parametrize("per_task", [7, 20_000])
def test_every_column_matches_the_single_process_run(
    spark: SparkSession, per_task: int
) -> None:
    records, registry, taxonomy = raw_inputs()
    whole = match_records(standardise(records, taxonomy), registry)[0]

    assert _run(spark, per_task=per_task) == _by_id(as_dicts(whole)[1])


def test_copies_of_a_record_are_scored_once(spark: SparkSession) -> None:
    records, registry, taxonomy = raw_inputs()
    copies = records.assign(record_id="copy-" + records["record_id"])
    both = pd.concat([records, copies], ignore_index=True)
    reference = spark.createDataFrame(registry)
    once: dict[str, float] = {}
    twice: dict[str, float] = {}

    match_spark(
        spark, spark.createDataFrame(records), reference, taxonomy, timings=once
    ).count()
    table = match_spark(
        spark, spark.createDataFrame(both), reference, taxonomy, timings=twice
    )

    whole = match_records(standardise(both, taxonomy), registry)[0]
    spread = _by_id([row.asDict() for row in table.collect()])
    assert spread == _by_id(as_dicts(whole)[1])
    assert twice["distinct_records"] == once["distinct_records"] > 0


def test_a_state_too_large_for_a_task_is_refused(spark: SparkSession) -> None:
    with pytest.raises(ValueError, match=r"state '.*' needs \d+ reference rows"):
        _run(spark, max_reference_rows=10)


def test_too_many_unplaced_records_are_refused(spark: SparkSession) -> None:
    with pytest.raises(ValueError, match="records nobody can place"):
        _run(spark, max_loose=0)


def test_a_repeated_record_id_is_refused(spark: SparkSession) -> None:
    records, registry, taxonomy = raw_inputs()
    records = pd.concat([records, records.head(1)], ignore_index=True)
    sent = spark.createDataFrame(records)
    reference = spark.createDataFrame(registry)

    with pytest.raises(ValueError, match="record_id values must be unique"):
        match_spark(
            spark,
            sent,
            reference,
            taxonomy,
        )


def test_a_data_folder_is_matched_both_ways_and_compared(
    spark: SparkSession, tmp_path: Path
) -> None:
    records, registry, taxonomy = raw_inputs()
    records.to_csv(tmp_path / "records.csv", index=False)
    registry.to_csv(tmp_path / "registry.csv", index=False)
    names = pd.DataFrame(list(taxonomy.items()), columns=["source_value", "standard"])
    names.to_csv(tmp_path / "taxonomy.csv", index=False)

    result = compare_with_single_process(spark, tmp_path)

    assert (result["records"], result["differing"]) == (len(records), 0)
    assert result["spark_seconds"] > 0
    assert result["single_process_seconds"] >= 0  # rounded; a tiny run reads 0.0


def test_the_comparison_says_where_the_spark_time_went(
    spark: SparkSession, tmp_path: Path
) -> None:
    records, registry, taxonomy = raw_inputs()
    records.to_csv(tmp_path / "records.csv", index=False)
    registry.to_csv(tmp_path / "registry.csv", index=False)
    names = pd.DataFrame(list(taxonomy.items()), columns=["source_value", "standard"])
    names.to_csv(tmp_path / "taxonomy.csv", index=False)

    result = compare_with_single_process(spark, tmp_path, per_task=50)

    stages = (
        "send_inputs",
        "check_ids",
        "npi_status",
        "first_names",
        "reference",
        "score",
        "group_loose",
        "collect",
    )
    spent = [result[f"{stage}_seconds"] for stage in stages]
    assert sum(spent) == pytest.approx(result["spark_seconds"], abs=1.0)
    assert result["tasks"] > 1
    assert 0 < result["largest_state_records"] < len(records)
    assert result["largest_task_reference_rows"] > 0


def test_volume_records_are_generated_on_spark(spark: SparkSession) -> None:
    registry = spark.createDataFrame(big_registry(280))

    records = generate_records(spark, registry, 1_000, per_provider=5)

    rows = records.collect()
    assert len(rows) == 1_000
    assert len({r["record_id"] for r in rows}) == 1_000


def test_more_records_than_the_registry_can_hold_are_refused(
    spark: SparkSession,
) -> None:
    registry = spark.createDataFrame(big_registry(10))

    with pytest.raises(ValueError, match="at most 50 records"):
        generate_records(spark, registry, 51, per_provider=5)


def test_a_timed_volume_run_writes_one_match_for_each_record(
    spark: SparkSession, tmp_path: Path
) -> None:
    providers = big_registry(280)
    registry = spark.createDataFrame(providers)
    records = generate_records(spark, registry, 300, per_provider=5)

    result = time_spark_match(
        spark,
        records,
        registry,
        taxonomy_for(providers["specialty"]),
        str(tmp_path / "matches"),
    )

    assert result["records"] == 300
    assert spark.read.parquet(str(tmp_path / "matches")).count() == 300
    assert result["ms_per_record"] > 0
    assert result["write_seconds"] >= 0
    assert result["score_seconds"] >= 0


def test_a_written_csv_is_read_back_unchanged(
    spark: SparkSession, tmp_path: Path
) -> None:
    table = pd.DataFrame(
        {"specialty": ['Podiatrist, "Foot" Surgery'], "city": [""]}, dtype=str
    )
    table.to_csv(tmp_path / "t.csv", index=False)

    (row,) = read_table(spark, str(tmp_path / "t.csv")).collect()

    assert row.asDict() == {"specialty": 'Podiatrist, "Foot" Surgery', "city": ""}


def test_each_task_is_given_only_part_of_the_registry(spark: SparkSession) -> None:
    registry = spark.createDataFrame(big_registry(280))
    records = generate_records(spark, registry, 200, per_provider=5)
    taxonomy = taxonomy_for(big_registry(280)["specialty"])
    timings: dict[str, float] = {}

    table = match_spark(
        spark, records, registry, taxonomy, per_task=10, timings=timings
    )

    assert table.count() == 200
    assert timings["tasks"] > 3
    assert 0 < timings["largest_task_reference_rows"] < 280


def _cached(spark: SparkSession) -> int:
    context: Any = spark.sparkContext
    return context._jsc.getPersistentRDDs().size()


def test_repeated_pool_rows_are_collapsed_without_changing_results(
    spark: SparkSession,
) -> None:
    records, registry, taxonomy = raw_inputs()
    copies = records.assign(record_id="copy-" + records["record_id"])
    both = pd.concat([records, copies], ignore_index=True)
    timings: dict[str, float] = {}

    table = match_spark(
        spark,
        spark.createDataFrame(both),
        spark.createDataFrame(registry),
        taxonomy,
        timings=timings,
    )

    whole = match_records(standardise(both, taxonomy), registry)[0]
    spread = _by_id([row.asDict() for row in table.collect()])
    assert spread == _by_id(as_dicts(whole)[1])
    assert 0 < timings["pool_rows"] <= timings["valid_records"] / 2


def test_only_the_tables_the_result_needs_stay_stored(spark: SparkSession) -> None:
    records, registry, taxonomy = raw_inputs()
    spark.catalog.clearCache()
    held: list[DataFrame] = []

    table = match_spark(
        spark,
        spark.createDataFrame(records),
        spark.createDataFrame(registry),
        taxonomy,
        held=held,
    )
    table.count()

    assert _cached(spark) == len(held) == 2
    for frame in held:
        frame.unpersist(blocking=True)
    assert _cached(spark) == 0


def test_timing_a_match_leaves_nothing_stored(
    spark: SparkSession, tmp_path: Path
) -> None:
    records, registry, taxonomy = raw_inputs()
    spark.catalog.clearCache()

    time_spark_match(
        spark,
        spark.createDataFrame(records),
        spark.createDataFrame(registry),
        taxonomy,
        str(tmp_path / "matches"),
    )

    assert _cached(spark) == 0


def test_records_are_made_in_more_than_one_task(spark: SparkSession) -> None:
    registry = spark.createDataFrame(big_registry(5_000))

    made = generate_records(spark, registry, 4_000, per_provider=1)

    used = made.select(sf.spark_partition_id()).distinct().count()
    assert used > 1


def test_nothing_the_size_of_the_registry_comes_to_the_driver(
    spark: SparkSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    providers = 600
    registry = big_registry(providers)
    records = block_records(registry, 0, per_provider=4)
    taxonomy = taxonomy_for(registry["specialty"])
    sent = spark.createDataFrame(records), spark.createDataFrame(registry)
    brought: list[int] = []
    frames = type(sent[0])
    to_pandas, collect = frames.toPandas, frames.collect

    def seen_to_pandas(frame: DataFrame) -> pd.DataFrame:
        found = to_pandas(frame)
        brought.append(len(found))
        return found

    def seen_collect(frame: DataFrame) -> list[Any]:
        found = collect(frame)
        brought.append(len(found))
        return found

    monkeypatch.setattr(frames, "toPandas", seen_to_pandas)
    monkeypatch.setattr(frames, "collect", seen_collect)
    match_spark(spark, *sent, taxonomy)

    assert max(brought) < providers // 2


def test_a_task_over_the_limit_is_split_until_it_fits(spark: SparkSession) -> None:
    records, registry, taxonomy = raw_inputs()
    sent = spark.createDataFrame(records), spark.createDataFrame(registry)
    before: dict[str, float] = {}
    match_spark(spark, *sent, taxonomy, timings=before).count()
    limit = int(before["largest_task_reference_rows"]) - 1
    after: dict[str, float] = {}

    table = match_spark(spark, *sent, taxonomy, max_reference_rows=limit, timings=after)

    whole = match_records(standardise(records, taxonomy), registry)[0]
    spread = _by_id([row.asDict() for row in table.collect()])
    assert spread == _by_id(as_dicts(whole)[1])
    assert after["largest_task_reference_rows"] <= limit
    assert after["tasks"] > before["tasks"]


def test_records_no_registry_entry_can_match_are_not_piled_into_one_task(
    spark: SparkSession,
) -> None:
    records, registry, _ = raw_inputs()
    pattern = records.head(1).to_dict("records")[0]
    numbers = ["", "   ", "12345", "1234567890"]
    unmatched = pd.DataFrame(
        [pattern | {"record_id": f"U{i}", "npi": numbers[i % 4]} for i in range(400)]
    )
    sent = spark.createDataFrame(unmatched).repartition(4)
    spark.conf.set("spark.sql.adaptive.enabled", "false")
    try:
        found = spark_match._with_status(sent, spark.createDataFrame(registry), 4)
        rows = found.withColumn("_in", sf.spark_partition_id()).collect()
    finally:
        spark.conf.set("spark.sql.adaptive.enabled", "true")

    assert len(rows) == 400
    for number, status in zip(
        numbers, ["missing", "missing", "invalid", "invalid"], strict=True
    ):
        alike = [r for r in rows if r["npi"] == number]
        assert {r["_status"] for r in alike} == {status}
        assert len({r["_in"] for r in alike}) > 1, repr(number)


def test_a_registry_read_as_one_partition_is_spread_before_the_work(
    spark: SparkSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    records, registry, taxonomy = raw_inputs()
    spread: list[int] = []
    first_names = spark_match._first_names

    def seen_names(frame: DataFrame) -> set[str]:
        spread.append(frame.rdd.getNumPartitions())
        return first_names(frame)

    monkeypatch.setattr(spark_match, "_first_names", seen_names)
    sent = spark.createDataFrame(registry).coalesce(1)

    match_spark(spark, spark.createDataFrame(records), sent, taxonomy).count()

    assert spread[0] > 1


def test_rows_sharing_a_phone_come_back_in_registry_order(
    spark: SparkSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    records, registry, _ = raw_inputs()
    registry = registry.iloc[::-1].reset_index(drop=True).assign(phone="512-555-7777")
    near: list[pd.DataFrame] = []

    def seen(unplaced: pd.DataFrame, rows: pd.DataFrame) -> dict[str, dict[str, str]]:
        near.append(rows)
        return {}

    monkeypatch.setattr(spark_match, "in_other_states", seen)
    ordered = spark.createDataFrame(registry).coalesce(1)
    ordered = ordered.withColumn("_o", sf.monotonically_increasing_id()).repartition(8)
    loose = records[records["record_id"].isin(["X9", "Y1"])]
    scored = spark.createDataFrame(
        [(i, "clustered") for i in loose["record_id"]],
        "record_id string, outcome string",
    )

    spark_match._group_loose(scored, spark.createDataFrame(loose), ordered, 10)

    assert list(near[0].columns) == list(registry.columns)
    assert list(near[0]["npi"]) == list(registry["npi"])


def test_the_reference_is_kept_as_row_numbers_only(
    spark: SparkSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    records, registry, taxonomy = raw_inputs()
    kept: list[list[str]] = []
    fitted = spark_match._fitted

    def seen(*args: Any) -> tuple[DataFrame, DataFrame]:
        dealt, reference = fitted(*args)
        kept.append(reference.columns)
        return dealt, reference

    monkeypatch.setattr(spark_match, "_fitted", seen)

    match_spark(
        spark,
        spark.createDataFrame(records),
        spark.createDataFrame(registry),
        taxonomy,
    ).count()

    assert kept == [["_state", "_bucket", "_o", "_k"]]


def test_the_later_of_two_registry_entries_for_an_npi_still_wins(
    spark: SparkSession,
) -> None:
    records, registry, taxonomy = raw_inputs()
    standard = spark_match._standardised(spark.createDataFrame(records), taxonomy)
    entry = registry.head(1).to_dict("records")[0]
    person = standard.limit(1).toPandas().to_dict("records")[0]
    numbers = [
        next(f"{n}{d}" for d in range(10) if is_valid_npi(f"{n}{d}"))
        for n in range(100000000, 100000200)
    ]
    agreeing = {
        **entry,
        "first_name": person["first_name"],
        "last_name": person["last_name"],
        "status": "active",
    }
    rows = [{**agreeing, "npi": n, "last_name": "Somebody"} for n in numbers]
    rows += [{**agreeing, "npi": n} for n in numbers]
    mine = [{**person, "record_id": f"D{i}", "npi": n} for i, n in enumerate(numbers)]
    ordered = spark.createDataFrame(pd.DataFrame(rows)).withColumn(
        "_o", sf.monotonically_increasing_id()
    )
    spread = ordered.repartition(7)

    sent = spark.createDataFrame(pd.DataFrame(mine))

    found = spark_match._with_status(sent, spread, 4).collect()

    assert {row["_status"] for row in found} == {"valid"}
