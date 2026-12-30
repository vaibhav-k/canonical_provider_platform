# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
"""
``survive`` on Spark, a group of providers at a time.

The tables are those of ``survive`` for a full run, with no earlier lineage. Everything
it decides is about one provider, except that two providers can practise at one
address, so the location table is narrowed to one row per location afterwards.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from math import ceil

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as sf
from pyspark.sql.types import StringType, StructField, StructType

from ..stress import as_dicts
from .survivorship import COLUMNS, Bands, survive

Row = dict[str, str]

# What a row of the combined input is, and which group of providers it belongs to.
_KIND, _BUCKET = "_kind", "_bucket"
# Added to records so that they do not clash with the columns records already have.
_PROVIDER, _NPI = "_provider", "_npi"
_FIRST, _LAST = "_first", "_last"
_TABLE = "_table"
# Every column of every output table, once.
_OUTPUT = list(dict.fromkeys(c for columns in COLUMNS.values() for c in columns))


def _gathered(
    records: DataFrame, matches: DataFrame, verified: DataFrame, registry: DataFrame
) -> DataFrame:
    """Every input row, tagged with its kind and the provider it is about."""
    placed = matches.where(sf.col("provider_id") != "").select(
        "record_id",
        sf.col("provider_id").alias(_PROVIDER),
        sf.col("npi").alias(_NPI),
    )
    numbered = placed.where(sf.col(_NPI) != "").select(_PROVIDER, _NPI).distinct()
    truths = verified.join(
        numbered.select(_PROVIDER, _NPI), verified["npi"] == sf.col(_NPI)
    )
    names = numbered.join(
        registry.select(
            sf.col("npi").alias(_NPI),
            sf.col("first_name").alias(_FIRST),
            sf.col("last_name").alias(_LAST),
        ),
        _NPI,
    )
    return (
        records.join(placed, "record_id")
        .withColumn(_KIND, sf.lit("record"))
        .unionByName(
            truths.drop(_NPI).withColumn(_KIND, sf.lit("verified")),
            allowMissingColumns=True,
        )
        .unionByName(names.withColumn(_KIND, sf.lit("name")), allowMissingColumns=True)
    )


def _text(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return frame[columns].fillna("").astype(str)


def survive_spark(
    spark: SparkSession,
    records: DataFrame,
    matches: DataFrame,
    verified: DataFrame,
    feeds: DataFrame,
    registry: DataFrame,
    as_of: date,
    bands: Bands | None = None,
    *,
    taxonomy: Mapping[str, str],
    decisions: Sequence[Row] = (),
    providers_per_task: int = 1_000,
) -> dict[str, DataFrame]:
    """
    Build the canonical tables of a full run.

    Args:
        spark: The session.
        records: Records in the source layout, all columns text.
        matches: ``record_id``, ``provider_id`` (empty while unplaced) and ``npi``.
        verified: Verified values, in the records layout.
        feeds: ``source_system`` to ``feed_group``.
        registry: NPPES rows, one per NPI; its names replace what sources say.
        as_of: The day the run describes.
        bands: Cutoffs of the confidence bands; the defaults if ``None``.
        taxonomy: Source spelling of a specialty to its standard name.
        decisions: Reviewer decisions on facts, as for ``survive``.
        providers_per_task: About how many providers one task builds.

    Returns:
        The tables of ``Canonical`` by name, rows in no particular order. They are
        stored; unpersist them once saved.

    Raises:
        ValueError: ``providers_per_task`` is below one.
    """
    if providers_per_task < 1:
        raise ValueError("providers_per_task must be at least 1")
    record_columns = records.columns
    verified_columns = verified.columns
    feed_rows = feeds.toPandas().fillna("")
    taxonomy, decisions = dict(taxonomy), list(decisions)

    def build(rows: pd.DataFrame) -> pd.DataFrame:
        kind = rows[_KIND]
        held = rows[kind == "record"]
        names = as_dicts(_text(rows[kind == "name"], [_NPI, _FIRST, _LAST]))[1]
        built = survive(
            _text(held, record_columns),
            pd.DataFrame(
                {
                    "record_id": held["record_id"],
                    "provider_id": held[_PROVIDER],
                    "npi": held[_NPI].fillna(""),
                }
            ),
            _text(rows[kind == "verified"], verified_columns),
            feed_rows,
            None,
            as_of,
            bands or Bands(),
            taxonomy=taxonomy,
            decisions=decisions,
            registry_names={
                r[_NPI]: {"first_name": r[_FIRST], "last_name": r[_LAST]} for r in names
            },
        )
        tables = [getattr(built, name).assign(**{_TABLE: name}) for name in COLUMNS]
        joined = pd.concat(tables, ignore_index=True)
        # Plain objects: the joined pandas 3 text columns are chunked, which Spark
        # cannot read back.
        return joined.reindex(columns=[_TABLE, *_OUTPUT]).fillna("").astype(object)

    combined = _gathered(records, matches, verified, registry).persist()
    providers = combined.select(_PROVIDER).distinct().count()
    parts = max(1, ceil(providers / providers_per_task))
    schema = StructType([StructField(n, StringType()) for n in (_TABLE, *_OUTPUT)])
    built = (
        combined.withColumn(_BUCKET, sf.pmod(sf.xxhash64(_PROVIDER), sf.lit(parts)))
        .groupBy(_BUCKET)
        .applyInPandas(build, schema)
        .persist()
    )
    tables = {
        name: built.where(sf.col(_TABLE) == name).select(*columns)
        for name, columns in COLUMNS.items()
    }
    # Two providers at one address may be in different tasks.
    first, *rest = COLUMNS["location"]
    tables["location"] = (
        tables["location"]
        .groupBy(first)
        .agg(sf.min(sf.struct(*rest)).alias("_place"))
        .select(first, "_place.*")
    )
    tables = {name: table.persist() for name, table in tables.items()}
    # Computed now, so that what they were built from need not stay stored.
    for table in tables.values():
        table.count()
    built.unpersist()
    combined.unpersist()
    return tables
