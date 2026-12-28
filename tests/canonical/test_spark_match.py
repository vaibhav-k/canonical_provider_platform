# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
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
from pyspark.sql import SparkSession

from canonical.hard_cases import raw_inputs
from canonical.registries import big_registry
from npifinder.canonical.match import MATCH_COLUMNS, match_records
from npifinder.canonical.pipeline import standardise
from npifinder.canonical.spark_match import compare_with_single_process, match_spark
from npifinder.canonical.volume import taxonomy_for
from npifinder.canonical.volume_spark import (
    generate_records,
    read_table,
    time_spark_match,
)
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


def test_a_state_too_large_for_a_task_is_refused(spark: SparkSession) -> None:
    with pytest.raises(ValueError, match=r"state '.*' needs \d+ reference rows"):
        _run(spark, max_reference_rows=10)


def test_too_many_unplaced_records_are_refused(spark: SparkSession) -> None:
    with pytest.raises(ValueError, match="records nobody can place"):
        _run(spark, max_loose=0)


def test_a_repeated_record_id_is_refused(spark: SparkSession) -> None:
    records, registry, taxonomy = raw_inputs()
    records = pd.concat([records, records.head(1)], ignore_index=True)

    with pytest.raises(ValueError, match="record_id values must be unique"):
        match_spark(
            spark,
            spark.createDataFrame(records),
            spark.createDataFrame(registry),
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
    assert result["single_process_seconds"] > 0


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
        "registry_to_driver",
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
    assert result["largest_state_reference_rows"] > 0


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
