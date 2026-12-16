"""
End-to-end checks on a small slice of the real NPPES registry.

``tests/fixtures/nppes_registry_sample.csv`` holds 473 individual providers cut from
a real NPPES download: four Texas zip codes, so the slice keeps real shared addresses
and real specialty names, plus five pairs of providers who share a name but practise
elsewhere in Texas. The other tests build their data from ``factories``; these
check that the whole path (generate records, match, score) also works on real
registry rows, with sizes small enough to run in seconds.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from npifinder import cli
from npifinder.pipeline import read_csv
from npifinder.schema import REGISTRY_COLUMNS
from npifinder.synth import synthesize, write_dataset

SAMPLE = Path(__file__).parent / "fixtures" / "nppes_registry_sample.csv"


@pytest.fixture(scope="module")
def registry() -> pd.DataFrame:
    """The registry slice."""
    return read_csv(SAMPLE)


def test_the_slice_has_the_registry_layout_and_real_collisions(
    registry: pd.DataFrame,
) -> None:
    assert list(registry.columns) == REGISTRY_COLUMNS
    assert len(registry) == 473
    assert registry["npi"].is_unique
    assert registry["state"].eq("TX").all()
    shared = registry.groupby(registry["practice_address"].str.upper()).size()
    assert (shared > 1).sum() >= 30
    assert not registry["specialty"].str.fullmatch("[0-9]{3}[0-9A-Z]{6}X").any()


def test_records_built_from_the_slice_are_seeded_and_cover_the_cases(
    registry: pd.DataFrame,
) -> None:
    one = synthesize(registry, seed=3, hidden=20, no_npi=20, pairs=40)
    two = synthesize(registry, seed=3, hidden=20, no_npi=20, pairs=40)
    pd.testing.assert_frame_equal(one.source_records, two.source_records)
    assert len(one.hidden_npi_test) == 20
    assert len(one.no_npi_test) == 20
    cases = set(one.answer_key["case_type"]) | set(one.pool_truth["case_type"])
    assert {"standard", "group_practice", "same_name_diff_person"} <= cases


def test_the_command_line_runs_on_the_slice(
    registry: pd.DataFrame,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_dataset(
        synthesize(registry, seed=3, hidden=20, no_npi=20, pairs=40), tmp_path
    )
    cli.main(["--data-dir", str(tmp_path), "--approaches", "registry", "ensemble"])
    out = capsys.readouterr().out
    assert "registry" in out
    assert "ensemble" in out
