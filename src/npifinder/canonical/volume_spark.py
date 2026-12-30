# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
"""Make synthetic records on Spark and time the matching of them."""

from __future__ import annotations

from time import perf_counter

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as sf

from .slice import RECORD_COLUMNS
from .spark_match import match_spark
from .volume import BLOCK_PROVIDERS, block_records, providers_needed

_BLOCK = "_block"


def read_table(spark: SparkSession, path: str) -> DataFrame:
    """Read a CSV file as written by pandas: all columns text, blanks empty."""
    options = {"header": "true", "quote": '"', "escape": '"', "multiLine": "true"}
    return spark.read.options(**options).csv(path).fillna("")


def generate_records(
    spark: SparkSession,
    registry: DataFrame,
    records: int,
    *,
    per_provider: int = 30,
    seed: int = 0,
) -> DataFrame:
    """
    Build synthetic records for providers of a registry.

    Args:
        spark: The session.
        registry: NPPES rows, all columns text, one per NPI.
        records: Records wanted; rounded up to a whole number of providers.
        per_provider: Records of each provider.
        seed: The same registry, sizes and seed give the same records.

    Returns:
        The records in the source layout, all columns text.

    Raises:
        ValueError: The registry has too few active providers.
    """
    needed = providers_needed(records, per_provider)
    active = registry.where(sf.col("status") == "active")
    held = active.count()
    if held < needed:
        raise ValueError(
            f"{held:,} active providers give at most {held * per_provider:,} records"
            f" at {per_provider} each, not {records:,}"
        )
    blocks = -(-needed // BLOCK_PROVIDERS)
    chosen = active.orderBy(sf.xxhash64("npi", sf.lit(seed)), "npi").limit(needed)
    dealt = chosen.withColumn(
        _BLOCK, sf.pmod(sf.xxhash64("npi", sf.lit(seed + 1)), sf.lit(blocks))
    )

    def build(rows: pd.DataFrame) -> pd.DataFrame:
        return block_records(
            rows.drop(columns=_BLOCK),
            int(rows[_BLOCK].iloc[0]),
            per_provider=per_provider,
            seed=seed,
        )

    schema = ", ".join(f"{c} string" for c in RECORD_COLUMNS)
    spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")
    # The limit leaves every provider in one partition; without this, one task makes
    # all the records.
    spread = dealt.repartition(blocks, _BLOCK)
    return spread.groupBy(_BLOCK).applyInPandas(build, schema)


def time_spark_match(
    spark: SparkSession,
    records: DataFrame,
    registry: DataFrame,
    taxonomy: dict[str, str],
    out: str,
    *,
    per_task: int = 1_000,
) -> dict[str, float]:
    """
    Match records on Spark only, write the matches to ``out`` and time it.

    Args:
        spark: The session.
        records: Records in the source layout.
        registry: NPPES rows, all columns text, one per NPI.
        taxonomy: Specialty spellings to standard names.
        out: Folder for the matches, as parquet.
        per_task: As in ``match_spark``.

    Returns:
        The records, the seconds, the milliseconds per record and the ``timings``
        of ``match_spark``.
    """
    count = records.count()
    stages: dict[str, float] = {}
    held: list[DataFrame] = []
    started = perf_counter()
    table = match_spark(
        spark,
        records,
        registry,
        taxonomy,
        per_task=per_task,
        timings=stages,
        held=held,
    )
    writing = perf_counter()
    table.write.mode("overwrite").parquet(out)
    stages["write_seconds"] = round(perf_counter() - writing, 1)
    seconds = perf_counter() - started
    for frame in held:
        frame.unpersist()
    return {
        "records": count,
        "spark_seconds": round(seconds, 1),
        "ms_per_record": round(1000 * seconds / count, 3),
        **stages,
    }
