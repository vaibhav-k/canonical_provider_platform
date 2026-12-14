"""
Default values that more than one module needs, in one place.

Each of these used to be written out where it was used, and the copies could drift
apart (a changed ``--threshold`` default that ``build_matcher`` did not follow, say).
This module imports nothing from the package, so any module can import it without
creating a cycle.
"""

from __future__ import annotations

# The decision bar: ``evaluate.decide`` accepts a prediction whose score is at least
# ``THRESHOLD`` and whose margin over the next NPI is at least ``MIN_MARGIN``.
THRESHOLD = 0.85
MIN_MARGIN = 0.03

# Thresholds and margins tried by ``--sweep`` and ``--tune``.
SWEEP_THRESHOLDS = (0.75, 0.8, 0.85, 0.9, 0.95)
TUNE_MARGINS = (0.0, 0.03, 0.06, 0.1)

# The most wrong merges ``--tune`` allows: 0.5% of records.
MAX_WRONG_RATE = 0.005

# How many distinct NPIs a candidate list keeps per record.
CANDIDATES = 3

# Azure OpenAI limits (see ``settings`` for the environment variables that override
# them): requests one run may make, tokens a reply may use, texts per embedding request.
MAX_LLM_CALLS = 2000
MAX_COMPLETION_TOKENS = 4000
EMBED_BATCH = 256
