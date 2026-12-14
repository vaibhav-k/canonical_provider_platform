# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
# These three checks are relaxed in this module only: numpy's overloaded stubs for
# ``linalg.norm``, ``where`` and ``argsort`` report partly-unknown types that are a
# stub limitation, not a flaw here. Every other strict check still applies.
"""
Candidate retrieval by embedding similarity.

``EmbeddingMatcher`` turns every reference row (registry rows and pool rows that carry
a valid NPI) and every test record into a short text, embeds them with an Azure OpenAI
embeddings deployment, and proposes the NPI of the most similar reference row.

Unlike the rule matchers it needs no blocking key, so it can find a provider whose
surname has a typo in the first three letters. Its scores are cosine similarities, not
calibrated like the rule scores: pick the threshold with ``--sweep`` or ``--tune``
rather than assuming 0.85 is right. Reference rows are embedded once, when the matcher
is built, so a run costs one request per 256 reference rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .defaults import CANDIDATES
from .llm import LLMClient
from .matchers import PREDICTION_COLUMNS, Candidates
from .normalize import Row, prepare


def row_text(row: Row) -> str:
    """The fields that identify a provider, as one line of text to embed."""
    parts = [
        row["first_raw"],
        row["middle"],
        row["last"],
        row["suffix"],
        row["street"],
        row["zip"],
        row["state"],
        row["phone"],
        row["specialty"],
    ]
    return " ".join(p for p in parts if p) or "unknown"


def _unit(vectors: list[list[float]]) -> NDArray[np.float64]:
    """Stack vectors into a matrix and scale each row to length 1."""
    matrix = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(np.isclose(norms, 0.0), 1.0, norms)


class EmbeddingMatcher:
    """Propose the NPI of the reference row whose embedding is closest."""

    def __init__(
        self,
        reference: list[Row],
        client: LLMClient,
        name: str = "embedding",
    ) -> None:
        """
        Embed the reference rows (one request per 256).

        Args:
            reference: Normalised rows; those without an NPI are ignored.
            client: The model service providing ``embed``.
            name: Reported as ``method``.
        """
        self.name = name
        self._client = client
        rows = [r for r in reference if r["npi"]]
        self._rows = rows
        self._npis = [r["npi"] for r in rows]
        self._matrix = (
            _unit(client.embed([row_text(r) for r in rows]))
            if rows
            else np.zeros((0, 0))
        )

    def top_candidates(self, records: pd.DataFrame, k: int = CANDIDATES) -> Candidates:
        """
        The ``k`` most similar distinct NPIs per record, with their reference rows.

        The score is the cosine similarity of the best row of each NPI. It is not
        comparable with the rule scores, so do not merge these lists by score with
        ``top_across``; compare them by rank, or take the union (see ``recall``).

        Args:
            records: Records to look up; ``record_id`` values must be unique.
            k: How many distinct NPIs to keep per record.
        """
        if records["record_id"].duplicated().any():
            raise ValueError("record_id values must be unique")
        rows = prepare(records)
        if not rows or not self._npis:
            return {r["record_id"]: [] for r in rows}
        similarity = (
            _unit(self._client.embed([row_text(r) for r in rows])) @ self._matrix.T
        )
        out: Candidates = {}
        for row, sims in zip(rows, similarity, strict=True):
            found: list[tuple[str, float, Row]] = []
            seen: set[str] = set()
            for index in np.argsort(-sims, kind="stable"):
                npi = self._npis[int(index)]
                if npi in seen:
                    continue
                seen.add(npi)
                found.append((npi, float(sims[index]), self._rows[int(index)]))
                if len(found) == k:
                    break
            out[row["record_id"]] = found
        return out

    def predict(self, records: pd.DataFrame) -> pd.DataFrame:
        """
        Propose an NPI per record: the score is the best cosine similarity, and the
        margin its gap to the best row of a different NPI.
        """
        if records["record_id"].duplicated().any():
            raise ValueError("record_id values must be unique")
        rows = prepare(records)
        out: list[tuple[str, str, float, float, str]] = []
        if not rows or not self._npis:
            return pd.DataFrame(
                [(r["record_id"], "", 0.0, 0.0, self.name) for r in rows],
                columns=PREDICTION_COLUMNS,
            )
        queries = _unit(self._client.embed([row_text(r) for r in rows]))
        similarity = queries @ self._matrix.T
        for row, sims in zip(rows, similarity, strict=True):
            order = np.argsort(-sims, kind="stable")
            best_npi = self._npis[int(order[0])]
            best = float(sims[order[0]])
            runner_up = 0.0
            for index in order[1:]:
                if self._npis[int(index)] != best_npi:
                    runner_up = float(sims[index])
                    break
            out.append((row["record_id"], best_npi, best, best - runner_up, self.name))
        return pd.DataFrame(out, columns=PREDICTION_COLUMNS)
