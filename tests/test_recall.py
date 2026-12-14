# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
"""Tests for retrieval recall: the table, the merge helpers and the CLI report."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from factories import LOPEZ_NPI, VALID_NPI, record, registry, training_pool
from test_azure import StubClient

from npifinder import cli
from npifinder.embedding import EmbeddingMatcher
from npifinder.matchers import pool_matcher, registry_matcher, top_across
from npifinder.normalize import prepare
from npifinder.pipeline import build_embedding
from npifinder.recall import (
    interleave,
    ranked_npis,
    reachable_npis,
    recall_table,
)


def test_reachable_counts_registry_and_pool_npis() -> None:
    """A pool NPI that is blank or missing does not make anything reachable."""
    pool = pd.DataFrame({"npi": [LOPEZ_NPI, "", float("nan")]})
    found = reachable_npis(registry(), pool)
    assert VALID_NPI in found
    assert LOPEZ_NPI in found
    assert "" not in found
    assert "nan" not in found


def test_recall_table_counts_hits_by_rank_and_reports_the_ceiling() -> None:
    """Truth at rank 2 is a hit for k >= 2; an unreachable truth caps every column."""
    ranked = {"a": ["x", "y"], "b": ["z", "x"], "c": []}
    truth = {"a": "x", "b": "x", "c": "w"}
    table = recall_table({"src": ranked}, truth, reachable={"x", "z"}, ks=(1, 2))
    src, ceiling = table.to_dict("records")
    assert src["top1"] == pytest.approx(1 / 3)
    assert src["top2"] == pytest.approx(2 / 3)
    assert ceiling["source"] == "reachable (ceiling)"
    assert ceiling["top1"] == ceiling["top2"] == pytest.approx(2 / 3)


def test_recall_table_with_no_records_is_zero_not_an_error() -> None:
    """An empty test set gives zeros instead of dividing by zero."""
    table = recall_table({"s": {}}, {}, set(), ks=(1,))
    assert table["top1"].tolist() == [0.0, 0.0]


def test_interleave_alternates_and_skips_repeats() -> None:
    """Equal-size comparison: first, second, first, second, without duplicates."""
    out = interleave({"r": ["a", "b", "c"]}, {"r": ["b", "d"], "s": ["z"]})
    assert out["r"] == ["a", "b", "d", "c"]
    assert out["s"] == ["z"]


def test_top_across_keeps_the_best_score_per_npi() -> None:
    """The same NPI from registry and pool appears once, sorted by score."""
    found = top_across(
        [registry_matcher(registry()), pool_matcher(training_pool())], record(), 5
    )["r1"]
    npis = [npi for npi, _, _ in found]
    assert len(npis) == len(set(npis))
    assert VALID_NPI in npis
    scores = [score for _, score, _ in found]
    assert scores == sorted(scores, reverse=True)


def test_embedding_top_candidates_lists_distinct_npis_best_first() -> None:
    """The nearest NPI comes first and no NPI is listed twice."""
    matcher = build_embedding(training_pool(), registry(), StubClient())
    found = matcher.top_candidates(record(), 3)["r1"]
    npis = [npi for npi, _, _ in found]
    assert npis[0] == VALID_NPI
    assert len(npis) == len(set(npis)) <= 3
    scores = [score for _, score, _ in found]
    assert scores == sorted(scores, reverse=True)


def test_embedding_top_candidates_rejects_duplicate_record_ids() -> None:
    """Same rule as the other matchers."""
    rows = prepare(registry())
    matcher = EmbeddingMatcher(rows, StubClient())
    both = pd.concat([record(), record()])
    with pytest.raises(ValueError, match="unique"):
        matcher.top_candidates(both)


def test_ranked_npis_drops_scores_and_rows() -> None:
    """Only the NPIs remain, in order."""
    found = top_across([registry_matcher(registry())], record(), 3)
    assert ranked_npis(found)["r1"][0] == VALID_NPI


def _write_data(folder: Path) -> None:
    """A tiny data folder: registry, pool, one test record and its answer."""
    reg = registry()
    reg.to_csv(folder / "npi_registry.csv", index=False)
    training_pool().to_csv(folder / "source_records.csv", index=False)
    test = record(record_id="t1")
    test.to_csv(folder / "hidden_npi_test.csv", index=False)
    test.to_csv(folder / "no_npi_test.csv", index=False)
    pd.DataFrame(
        {"record_id": ["t1"], "true_npi": [VALID_NPI], "case_type": ["standard"]}
    ).to_csv(folder / "answer_key.csv", index=False)


def test_cli_recall_prints_the_table_without_azure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--recall`` is offline: no endpoint is needed and no approach is run."""
    _write_data(tmp_path)
    cli.main(["--data-dir", str(tmp_path), "--recall", "--env-file", "none.env"])
    out = capsys.readouterr().out
    assert "candidate recall on hidden_npi" in out
    assert "blocking (registry + pool)" in out
    assert "reachable (ceiling)" in out
    assert "method" not in out
    assert "model requests" not in out
