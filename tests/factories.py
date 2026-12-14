"""
Small hand-made tables shared by the tests.

The registry has three providers, including a Sr and Jr at one address, so each test
can state exactly what it expects. These are plain functions, not pytest fixtures, so
a test can change one field and compare.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from npifinder.llm import LLMError

VALID_NPI = "1234567893"  # standard NPI check-digit example
JR_NPI = "1000000004"  # Robert Patel Jr, who shares an address with VALID_NPI (Sr)
LOPEZ_NPI = "1000000012"  # Maria Lopez, in Austin
INVALID_NPI = "1234567894"  # VALID_NPI with the wrong check digit

# The repository root, for tests that read files shipped with the code.
REPO_ROOT = Path(__file__).resolve().parents[1]

# Azure settings that satisfy ``load_settings``, as the environment would hold them.
AZURE_ENV = {
    "AZURE_OPENAI_ENDPOINT": "https://res.openai.azure.com/",
    "AZURE_OPENAI_CHAT_DEPLOYMENT": "chat-dep",
    "AZURE_OPENAI_EMBEDDING_DEPLOYMENT": "embed-dep",
}


def registry() -> pd.DataFrame:
    """A three-provider registry; Robert Patel Sr and Jr share an address and phone."""
    return pd.DataFrame(
        [
            {
                "npi": VALID_NPI,
                "first_name": "Robert",
                "last_name": "Patel",
                "suffix": "Sr",
                "specialty": "Cardiology",
                "practice_address": "12 Oak Street",
                "city": "Dallas",
                "state": "TX",
                "zip": "75001",
                "phone": "214-555-0101",
            },
            {
                "npi": JR_NPI,
                "first_name": "Robert",
                "last_name": "Patel",
                "suffix": "Jr",
                "specialty": "Cardiology",
                "practice_address": "12 Oak Street",
                "city": "Dallas",
                "state": "TX",
                "zip": "75001",
                "phone": "214-555-0101",
            },
            {
                "npi": LOPEZ_NPI,
                "first_name": "Maria",
                "last_name": "Lopez",
                "suffix": "",
                "specialty": "Pediatrics",
                "practice_address": "9 Elm Avenue",
                "city": "Austin",
                "state": "TX",
                "zip": "78701",
                "phone": "512-555-0102",
            },
        ]
    )


def record_fields(**overrides: str) -> dict[str, str]:
    """The fields of one source record for Bob Patel Sr, with ``overrides`` applied."""
    base = {
        "record_id": "r1",
        "npi": "",
        "first_name": "Bob",
        "last_name": "Patel",
        "suffix": "Sr",
        "specialty": "Cardiology",
        "address": "12 OAK ST",
        "city": "Dallas",
        "state": "TX",
        "zip": "75001-1234",
        "phone": "(214) 555-0101",
    }
    return {**base, **overrides}


def record(**overrides: str) -> pd.DataFrame:
    """One source record for Bob Patel Sr; keyword arguments replace its fields."""
    return pd.DataFrame([record_fields(**overrides)])


def training_pool() -> pd.DataFrame:
    """Source records that carry valid NPIs, for the distant-supervision builder."""
    rows: list[dict[str, str]] = []
    for i, (npi, first, last) in enumerate(
        [
            (VALID_NPI, "Robert", "Patel"),
            (JR_NPI, "Robert", "Patel"),
            (LOPEZ_NPI, "Maria", "Lopez"),
        ]
    ):
        rows.append(
            {
                "record_id": f"p{i}",
                "npi": npi,
                "first_name": first,
                "last_name": last,
                "suffix": "",
                "specialty": "Cardiology",
                "address": "12 Oak Street",
                "suite": "",
                "city": "Dallas",
                "state": "TX",
                "zip": "75001",
                "phone": "214-555-0101",
            }
        )
    return pd.DataFrame(rows)


def azure_env_file_text() -> str:
    """``AZURE_ENV`` written as the lines of a ``.env`` file."""
    return "".join(f"{name}={value}\n" for name, value in AZURE_ENV.items())


def write_data_dir(
    directory: Path, pool: pd.DataFrame | None = None, tests: int = 1
) -> None:
    """
    Write the CSV files the command line reads.

    Each of the two test files holds ``tests`` copies of the same record, with ids
    ``t0``, ``t1`` and so on, all of whose true NPI is ``VALID_NPI``.
    """
    if pool is None:
        pool = record(record_id="p1", npi=VALID_NPI)
    ids = [f"t{i}" for i in range(tests)]
    test = pd.DataFrame([record_fields(record_id=i) for i in ids])
    key = pd.DataFrame(
        {
            "record_id": ids,
            "true_npi": [VALID_NPI] * tests,
            "quality_tier": ["A"] * tests,
            "case_type": ["standard"] * tests,
        }
    )
    frames = {
        "source_records": pool,
        "npi_registry": registry(),
        "answer_key": key,
        "hidden_npi_test": test,
        "no_npi_test": test,
    }
    for name, frame in frames.items():
        frame.to_csv(directory / f"{name}.csv", index=False)


class StubClient:
    """A model service that answers from fixed settings and records what it was sent."""

    def __init__(self, choice: str = "1", confidence: str = "high") -> None:
        """Answer every chat request with ``choice`` and ``confidence``."""
        self.choice = choice
        self.confidence = confidence
        self.systems: list[str] = []
        self.prompts: list[str] = []
        self.schemas: list[dict[str, Any]] = []
        self.fail = False

    def choose(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Record the request and return the canned answer."""
        if self.fail:
            raise LLMError("bad reply")
        self.systems.append(system)
        self.prompts.append(user)
        self.schemas.append(schema)
        return {"choice": self.choice, "confidence": self.confidence, "reason": "x"}

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed by hashing character trigrams into 64 buckets."""
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * 64
            for i in range(len(text) - 2):
                vec[sum(ord(c) for c in text[i : i + 3]) % 64] += 1.0
            out.append(vec)
        return out
