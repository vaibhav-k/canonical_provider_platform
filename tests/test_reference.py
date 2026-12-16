"""Tests for the reference files that ship with the repository."""

from __future__ import annotations

import re
from pathlib import Path

from npifinder.pipeline import read_csv
from npifinder.stress import as_dicts

TAXONOMY = Path(__file__).parent.parent / "reference" / "nucc_taxonomy_26_1.csv"


def test_the_taxonomy_list_has_every_code_of_version_26_1_once() -> None:
    columns, rows = as_dicts(read_csv(TAXONOMY))
    assert columns == ["code", "specialty"]
    codes = [row["code"] for row in rows]
    assert len(codes) == 883
    assert len(set(codes)) == 883
    assert all(re.fullmatch(r"[0-9]{3}[0-9A-Z]{6}X", code) for code in codes)
    assert all(row["specialty"].strip() for row in rows)


def test_the_taxonomy_list_names_common_specialties() -> None:
    names = {row["code"]: row["specialty"] for row in as_dicts(read_csv(TAXONOMY))[1]}
    assert names["207RC0000X"] == "Internal Medicine, Cardiovascular Disease"
    assert names["207N00000X"] == "Dermatology"
    assert names["207LP3000X"] == "Anesthesiology, Pediatric Anesthesiology"
