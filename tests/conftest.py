"""Shared pytest configuration."""

from __future__ import annotations

import os

import pytest
from hypothesis import settings

# Matching is pure Python and fast, but the first call in a run pays import cost, so
# a per-example deadline would flake. The example count is what bounds the run time.
settings.register_profile("default", deadline=None, max_examples=100)
# ``HYPOTHESIS_PROFILE=thorough pytest`` searches harder (nightly, pre-release).
settings.register_profile("thorough", deadline=None, max_examples=2000)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))


@pytest.fixture(autouse=True)
def _hermetic_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Start every test without any Azure or npifinder variable from the real environment.

    A developer who has ``AZURE_OPENAI_*`` set for real runs would otherwise get
    different results from a machine that does not. Tests set what they need.
    """
    for name in list(os.environ):
        if name.startswith(("AZURE_OPENAI_", "NPIFINDER_")):
            monkeypatch.delenv(name)
