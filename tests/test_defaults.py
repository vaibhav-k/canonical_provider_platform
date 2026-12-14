"""Tests that shared defaults and the dependency pins have one source of truth."""

from __future__ import annotations

import inspect
from pathlib import Path

import tomllib

from npifinder import defaults
from npifinder.adjudicate import LLMAdjudicator
from npifinder.cli import build_parser
from npifinder.evaluate import choose_operating_point
from npifinder.matchers import ReferenceMatcher
from npifinder.pipeline import build_matcher
from npifinder.settings import AdjudicatorSettings, AzureSettings

ROOT = Path(__file__).resolve().parents[1]


def _default(function: object, name: str) -> object:
    """The default value of parameter ``name`` of ``function``."""
    return inspect.signature(function).parameters[name].default  # type: ignore[arg-type]


def test_requirements_txt_matches_pyproject_dependencies() -> None:
    """``requirements.txt`` lists exactly the runtime dependencies of the package."""
    pinned = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]["dependencies"]
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    listed = [x.strip() for x in lines if x.strip() and not x.startswith("#")]
    assert sorted(listed) == sorted(pinned)


def test_the_decision_bar_has_one_source() -> None:
    """The CLI, ``build_matcher`` and the adjudicator share one threshold and margin."""
    args = build_parser().parse_args([])
    assert args.threshold == defaults.THRESHOLD
    assert args.min_margin == defaults.MIN_MARGIN
    for function in (build_matcher, LLMAdjudicator.__init__):
        assert _default(function, "threshold") == defaults.THRESHOLD
        assert _default(function, "min_margin") == defaults.MIN_MARGIN


def test_tuning_and_sweep_defaults_have_one_source() -> None:
    """``--tune``, ``--sweep`` and ``choose_operating_point`` agree."""
    assert build_parser().parse_args([]).max_wrong_rate == defaults.MAX_WRONG_RATE
    assert _default(choose_operating_point, "thresholds") == defaults.SWEEP_THRESHOLDS
    assert _default(choose_operating_point, "margins") == defaults.TUNE_MARGINS
    assert _default(choose_operating_point, "max_wrong_rate") == defaults.MAX_WRONG_RATE


def test_candidate_count_and_azure_limits_have_one_source() -> None:
    """Candidate lists and Azure limits start from the shared defaults."""
    assert _default(ReferenceMatcher.top_candidates, "k") == defaults.CANDIDATES
    assert AdjudicatorSettings().candidates == defaults.CANDIDATES
    azure = AzureSettings("https://x", "chat", "embed")
    assert azure.max_calls == defaults.MAX_LLM_CALLS
    assert azure.max_completion_tokens == defaults.MAX_COMPLETION_TOKENS
    assert azure.embed_batch == defaults.EMBED_BATCH
