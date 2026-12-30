# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
"""Building provider records on Spark gives the tables that ``survive`` gives."""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Iterator
from datetime import date
from functools import cache
from pathlib import Path

import pytest

pytest.importorskip("pyspark.sql")

import pandas as pd
from pyspark.sql import DataFrame, SparkSession

from canonical.hard_cases import records_and_registry
from npifinder.canonical.match import match_records
from npifinder.canonical.slice import RECORD_COLUMNS
from npifinder.canonical.spark_survivorship import survive_spark
from npifinder.canonical.survivorship import COLUMNS, Canonical, survive
from npifinder.canonical.volume_spark import time_spark_survive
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

AS_OF = date(2026, 12, 21)
TAXONOMY = {"Family Medicine": "Family Practice"}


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


@cache
def _inputs() -> tuple[pd.DataFrame, ...]:
    """Records, matches, verified rows, feed groups and registry of a small run."""
    records, registry = records_and_registry()
    matches, _ = match_records(records, registry)
    # Verified rows are found by NPI, and one of them says something new.
    npi_of = {r["record_id"]: r["npi"] for r in as_dicts(matches)[1]}
    truths = [
        r | {"record_id": f"V{i}", "npi": npi_of[r["record_id"]], "phone": "1"}
        for i, r in enumerate(as_dicts(records)[1][::7])
        if npi_of[r["record_id"]]
    ]
    verified = pd.DataFrame(truths, columns=pd.Index(list(records.columns)))
    systems = sorted({str(s) for s in records["source_system"]})
    feeds = pd.DataFrame(
        {"source_system": systems, "feed_group": [s[:1] for s in systems]}
    )
    return records, matches, verified, feeds, registry


def _decisions() -> list[dict[str, str]]:
    matches = _inputs()[1]
    first = as_dicts(matches[matches["provider_id"] != ""])[1][0]
    return [
        {
            "entity_id": first["provider_id"],
            "field": "credential",
            "value": "DPM",
            "decision": "verify",
            "decided_at": "2026-12-20T10:00:00",
        }
    ]


def _send(spark: SparkSession, frame: pd.DataFrame) -> DataFrame:
    """A frame of text on Spark; the schema is given so that it may be empty."""
    return spark.createDataFrame(
        frame, ", ".join(f"`{column}` string" for column in frame.columns)
    )


def _single(decisions: list[dict[str, str]]) -> Canonical:
    records, matches, verified, feeds, registry = _inputs()
    return survive(
        records,
        matches,
        verified,
        feeds,
        None,
        AS_OF,
        taxonomy=TAXONOMY,
        decisions=decisions,
        registry_names={r["npi"]: r for r in as_dicts(registry)[1]},
    )


def _spread(
    spark: SparkSession, decisions: list[dict[str, str]], per_task: int
) -> dict[str, DataFrame]:
    records, matches, verified, feeds, registry = _inputs()
    return survive_spark(
        spark,
        _send(spark, records),
        _send(spark, matches),
        _send(spark, verified),
        _send(spark, feeds),
        _send(spark, registry),
        AS_OF,
        taxonomy=TAXONOMY,
        decisions=decisions,
        providers_per_task=per_task,
    )


def _sorted(rows: list[dict[str, str]]) -> list[tuple[str, ...]]:
    return sorted(tuple(r.values()) for r in rows)


@pytest.mark.parametrize("per_task", [1, 1_000])
def test_every_table_is_the_single_machine_table(
    spark: SparkSession, per_task: int
) -> None:
    whole = _single(_decisions())

    spread = _spread(spark, _decisions(), per_task)

    assert list(spread) == list(COLUMNS)
    for name, columns in COLUMNS.items():
        assert spread[name].columns == columns
        found = _sorted([row.asDict() for row in spread[name].collect()])
        assert found == _sorted(as_dicts(getattr(whole, name))[1]), name


def test_the_run_being_compared_is_not_trivial() -> None:
    whole = _single(_decisions())

    assert len(whole.provider) > 20
    assert len(whole.location) > 20
    assert "reviewer" in set(whole.lineage["source_system"])
    assert "verified_roster" not in set(whole.network_link["network"])
    assert "Family Practice" in set(whole.specialty["specialty"])
    assert set(RECORD_COLUMNS) >= set(_inputs()[0].columns) - {"quality_tier"}


def test_two_providers_at_one_address_share_one_location_row(
    spark: SparkSession,
) -> None:
    records, _, verified, feeds, registry = _inputs()
    first = as_dicts(records)[1][0]
    # Two providers whose records name one street with different cities.
    pair = [
        first | {"record_id": "T1", "city": "Zeta"},
        first | {"record_id": "T2", "city": "Alpha"},
    ]
    placed = [
        {"record_id": "T1", "provider_id": "PA", "npi": ""},
        {"record_id": "T2", "provider_id": "PB", "npi": ""},
    ]
    spread = survive_spark(
        spark,
        _send(spark, pd.DataFrame(pair)),
        _send(spark, pd.DataFrame(placed)),
        _send(spark, verified.iloc[0:0]),
        _send(spark, feeds),
        _send(spark, registry),
        AS_OF,
        taxonomy={},
        providers_per_task=1,
    )

    rows = spread["location"].collect()
    assert len({r["location_id"] for r in rows}) == len(rows)


def test_fewer_than_one_provider_a_task_is_refused(spark: SparkSession) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        _spread(spark, [], 0)


def test_building_the_records_is_timed_and_written(
    spark: SparkSession, tmp_path: Path
) -> None:
    records, matches, _, _, registry = _inputs()
    out = str(tmp_path / "canonical")

    result = time_spark_survive(
        spark,
        _send(spark, records),
        _send(spark, matches),
        _send(spark, registry),
        TAXONOMY,
        out,
        as_of=AS_OF,
    )

    assert result["records"] == len(records)
    assert result["providers"] == spark.read.parquet(f"{out}/provider").count()
    assert result["spark_seconds"] > 0
    assert result["ms_per_record"] > 0
    for name in COLUMNS:
        assert (tmp_path / "canonical" / name).is_dir(), name
