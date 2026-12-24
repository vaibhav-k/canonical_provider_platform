"""What the Fabric notebooks call: tables to save, search, detail and decisions."""

from __future__ import annotations

from datetime import date
from functools import cache
from pathlib import Path

import pandas as pd
import pytest

from canonical.registries import big_registry
from npifinder.canonical import lake
from npifinder.canonical.pipeline import Run, run_full
from npifinder.canonical.slice import Slice, build_slice, write_slice
from npifinder.canonical.store import load_run
from npifinder.canonical.survivorship import COLUMNS
from npifinder.settings import SettingsError
from npifinder.stress import as_dicts, rows_to_frame


@cache
def _slice() -> Slice:
    return build_slice(
        big_registry(80),
        states=("TX", "OK", "AR"),
        neighbour_zips={"71101"},
        providers=40,
        records_per_provider=8,
    )


@cache
def _run() -> Run:
    return run_full(
        _slice(), registry=big_registry(80), client=None, as_of=date(2026, 12, 21)
    )


class Writer:
    """Stands in for ``DataFrame.write`` and notes what was saved."""

    def __init__(self, spark: Spark, schema: str, rows: int):
        self._saved, self._options_of = spark.saved, spark.options
        self._schema, self._rows = schema, rows
        self._mode = ""
        self._options: dict[str, str] = {}

    def format(self, name: str) -> Writer:
        assert name == "delta"
        return self

    def mode(self, name: str) -> Writer:
        self._mode = name
        return self

    def option(self, key: str, value: str) -> Writer:
        self._options[key] = value
        return self

    def saveAsTable(self, name: str) -> None:  # noqa: N802 (Spark's name)
        self._saved[name] = (self._schema, self._rows, self._mode)
        self._options_of[name] = self._options


class Frame:
    def __init__(self, writer: Writer) -> None:
        self.write = writer


class Spark:
    def __init__(self) -> None:
        self.saved: dict[str, tuple[str, int, str]] = {}
        self.options: dict[str, dict[str, str]] = {}
        self.statements: list[str] = []

    def sql(self, statement: str) -> None:
        self.statements.append(statement)

    def createDataFrame(  # noqa: N802 (Spark's name)
        self, data: list[tuple[str, ...]], schema: str
    ) -> Frame:
        return Frame(Writer(self, schema, len(data)))


def test_silver_tables_hold_the_canonical_tables_and_the_run_log() -> None:
    tables = lake.silver_tables(_run())

    assert set(COLUMNS) < set(tables)
    assert {"matches", "exceptions", "decisions", "run_log"} <= set(tables)
    assert as_dicts(tables["run_log"])[1][0]["as_of"] == "2026-12-21"


def test_bronze_tables_hold_what_the_sources_sent() -> None:
    tables = lake.bronze_tables(_slice(), big_registry(80))

    assert len(tables["records"]) == len(_slice().records)
    assert set(tables) == {"records", "verified", "feeds", "taxonomy", "registry"}


def test_tables_are_saved_as_delta_with_text_columns() -> None:
    spark = Spark()
    tables = {
        "history": rows_to_frame(["a", "b"], [{"a": "1", "b": "2"}]),
        "exceptions": rows_to_frame(["record_id"], []),
    }

    lake.save_tables(spark, tables, "silver", append={"history"})

    assert spark.statements == ["CREATE SCHEMA IF NOT EXISTS silver"]
    assert spark.saved["silver.history"] == ("`a` STRING, `b` STRING", 1, "append")
    assert spark.saved["silver.exceptions"] == ("`record_id` STRING", 0, "overwrite")


def test_a_table_that_grows_accepts_new_columns() -> None:
    spark = Spark()
    tables = {
        "run_log": rows_to_frame(["a"], [{"a": "1"}]),
        "provider": rows_to_frame(["a"], [{"a": "1"}]),
    }

    lake.save_tables(spark, tables, "silver", append={"run_log"})

    # Without this Delta refuses the append: DELTA_METADATA_MISMATCH.
    assert spark.options["silver.run_log"] == {"mergeSchema": "true"}
    assert spark.options["silver.provider"] == {"overwriteSchema": "true"}


def test_a_schema_name_that_is_not_a_plain_word_is_refused() -> None:
    with pytest.raises(ValueError, match="schema"):
        lake.save_tables(Spark(), {}, "silver; drop")


def test_search_finds_an_active_site_by_name_and_state() -> None:
    found = lake.search_providers(_run(), state="TX")
    first = as_dicts(found)[1][0]

    again = lake.search_providers(
        _run(), name=first["name"].split()[-1].lower(), state="tx"
    )

    assert set(found["state"]) == {"TX"}
    assert first["provider_id"] in set(again["provider_id"])


def test_search_stops_at_the_limit_and_finds_nothing_for_an_unknown_name() -> None:
    assert len(lake.search_providers(_run(), limit=3)) == 3
    assert lake.search_providers(_run(), name="zzzz").empty


def test_provider_detail_shows_source_date_confidence_and_band() -> None:
    provider = as_dicts(lake.search_providers(_run(), limit=1))[1][0]["provider_id"]

    rows = as_dicts(lake.provider_detail(_run(), provider))[1]

    assert {"phone", "location"} <= {r["field"] for r in rows}
    assert all(r["source_system"] and r["band"] and r["confidence"] for r in rows)
    place = next(r for r in rows if r["field"] == "location")
    assert "Oak St" in place["value"]


def test_a_decision_is_saved_once(tmp_path: Path) -> None:
    waiting = as_dicts(_run().exceptions)[1][0]["record_id"]
    path = tmp_path / "decisions.csv"

    lake.add_decision(path, _run(), waiting, "match", "new_provider", reviewer="sam")

    with pytest.raises(ValueError, match="Already decided by sam"):
        lake.add_decision(path, _run(), waiting, "match", "new_provider", reviewer="al")
    assert len(pd.read_csv(path)) == 1


def test_the_model_needs_an_endpoint_and_a_deployment() -> None:
    with pytest.raises(SettingsError, match="AZURE_OPENAI"):
        lake.model("", "", "key")


def test_a_folder_is_run_and_then_updated_with_a_decision(tmp_path: Path) -> None:
    data, out = tmp_path / "data", tmp_path / "run"
    write_slice(_slice(), data)
    big_registry(80).to_csv(data / "registry.csv", index=False)

    first = lake.run_folder(data, out, as_of=date(2026, 12, 21))
    waiting = as_dicts(first.exceptions)[1][0]["record_id"]
    decisions = tmp_path / "decisions.csv"
    lake.add_decision(
        decisions, first, waiting, "match", "new_provider", reviewer="sam"
    )
    second = lake.run_folder(data, out, decisions=decisions, resume=True)

    assert waiting not in set(second.exceptions["record_id"])
    assert set(load_run(out).decisions["item_id"]) == {waiting}


def test_the_model_is_built_from_the_given_values() -> None:
    client, settings = lake.model("https://example.openai.azure.com/", "chat", "k")

    assert hasattr(client, "choose")
    assert settings is not None
