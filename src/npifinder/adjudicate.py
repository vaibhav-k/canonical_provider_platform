"""
Ask a language model to settle the borderline cases.

The rule matchers (and the learned ones) accept a prediction only when its score and
margin clear a bar, and leave the record blank otherwise. ``LLMAdjudicator`` looks at
the blank ones that still have a plausible candidate and asks an Azure OpenAI chat
deployment which candidate, if any, is the same provider.

The model is fenced in on purpose:

* It only sees records the base matcher would not accept; accepted predictions are
  never changed.
* It may only pick one of at most ``k`` candidates the matchers already found, or
  answer "none". It cannot invent an NPI (the answer is a JSON enum).
* Its confidence maps to a score, so ``--threshold`` still decides what is accepted.
  With the defaults "high" is 0.95, "medium" is 0.80 (below the default threshold) and
  "low" is 0.50.
* When the request budget runs out, the remaining records keep the base prediction.

The record and candidate fields (names, street, ZIP, phone, specialty) are sent to the
Azure OpenAI resource. Check that this is allowed for the data you run it on.

Everything about how the model is used is configurable in ``.env`` (see
``AdjudicatorSettings`` and ``.env.example``): the instructions it is given, how many
candidates it sees, which records are sent, and what each confidence level scores.
``npifinder --show-prompt`` prints what a run would send. The layout of the user
message (the record, then the numbered candidates) and the answer schema are fixed in
this module, because the code that reads the answer depends on them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from .defaults import MIN_MARGIN, THRESHOLD
from .llm import BudgetExceededError, LLMClient, LLMError
from .matchers import (
    PREDICTION_COLUMNS,
    Matcher,
    ReferenceMatcher,
    prediction_lookup,
    top_across,
)
from .normalize import Row, prepare
from .settings import AdjudicatorSettings


def _describe(row: Row) -> str:
    """One line of the fields that matter, with ``-`` for anything missing."""
    name = " ".join(
        part
        for part in (row["first_raw"], row["middle"], row["last"], row["suffix"])
        if part
    )
    fields = [
        ("name", name),
        ("street", row["street"]),
        ("zip", row["zip"]),
        ("state", row["state"]),
        ("phone", row["phone"]),
        ("specialty", row["specialty"]),
    ]
    return "; ".join(f"{label}: {value or '-'}" for label, value in fields)


def user_message(record: Row, candidates: list[Row]) -> str:
    """
    The user message for one record: the record, then its numbered candidates.

    Candidates are numbered from 1 in the order given, best first. The model answers
    with one of those numbers, or ``none``.
    """
    listing = "\n".join(f"{i}. {_describe(row)}" for i, row in enumerate(candidates, 1))
    return f"Record: {_describe(record)}\n\nCandidates:\n{listing}"


def describe_prompt(settings: AdjudicatorSettings) -> str:
    """
    A readable account of what one adjudication request contains.

    This is what ``npifinder --show-prompt`` prints: the system prompt that will be
    used (the default, or the contents of ``NPIFINDER_LLM_PROMPT_FILE``), an example of
    the user message with invented providers, the answer schema, and the settings that
    shape the request.
    """
    base = {"first_raw": "bob", "middle": "", "suffix": "", "state": "TX"}
    record: Row = {
        **base,
        "last": "patel",
        "street": "12 oak st",
        "zip": "75001",
        "phone": "2145550101",
        "specialty": "cardiology",
    }
    other: Row = {**record, "first_raw": "robert", "suffix": "jr", "phone": ""}
    return "\n".join(
        [
            "--- system prompt ---",
            settings.prompt,
            "",
            "--- user message (example with invented providers) ---",
            user_message(record, [record, other][: settings.candidates]),
            "",
            "--- answer schema (enforced by the API) ---",
            "choice: a candidate number, or none",
            f"confidence: {' | '.join(settings.scores)}",
            "reason: short text, kept for debugging",
            "",
            "--- how the answer is used ---",
            f"candidates shown: up to {settings.candidates}",
            f"sent only if the best score is at least {settings.min_score}",
            "confidence to score: "
            + ", ".join(f"{k} {v}" for k, v in settings.scores.items()),
        ]
    )


def _schema(ids: list[str], confidences: list[str]) -> dict[str, Any]:
    """
    JSON schema of the answer.

    ``choice`` is one of the candidate numbers shown or ``"none"``, so the model cannot
    name anything else. ``confidence`` is one of ``confidences``, and ``reason`` is a
    short free-text justification that is kept only for debugging.
    """
    return {
        "type": "object",
        "properties": {
            "choice": {"type": "string", "enum": [*ids, "none"]},
            "confidence": {"type": "string", "enum": confidences},
            "reason": {"type": "string"},
        },
        "required": ["choice", "confidence", "reason"],
        "additionalProperties": False,
    }


@dataclass(frozen=True)
class Request:
    """
    One request to the chat model, exactly as it is sent.

    Attributes:
        system: The instructions.
        user: The record and its numbered candidates.
        schema: The JSON schema the answer must fit.
        record_text: The record's line as it appears in ``user``.
        candidate_texts: Each candidate's line, in the order numbered from 1.
    """

    system: str
    user: str
    schema: dict[str, Any]
    record_text: str
    candidate_texts: tuple[str, ...]


def build_request(
    settings: AdjudicatorSettings, record: Row, options: list[tuple[str, Row]]
) -> Request:
    """Build the request for ``record`` and its candidates without sending it."""
    rows = [row for _, row in options]
    ids = [str(i + 1) for i in range(len(rows))]
    return Request(
        system=settings.prompt,
        user=user_message(record, rows),
        schema=_schema(ids, list(settings.scores)),
        record_text=_describe(record),
        candidate_texts=tuple(_describe(row) for row in rows),
    )


@dataclass(frozen=True)
class Verdict:
    """
    What the model said about one record, and how the code reads it.

    Attributes:
        npi: The NPI of the candidate picked, or ``""`` for "none" or no usable answer.
        score: The score the confidence maps to, or ``0.0`` without a pick.
        choice: The candidate number the model gave, or ``"none"``; ``""`` if the
            reply was unusable.
        confidence: ``"high"``, ``"medium"`` or ``"low"``; ``""`` if unusable.
        reason: The model's short justification; ``""`` if unusable.
        error: Why the reply could not be used, or ``""``.
    """

    npi: str = ""
    score: float = 0.0
    choice: str = ""
    confidence: str = ""
    reason: str = ""
    error: str = ""


def judge(
    client: LLMClient,
    settings: AdjudicatorSettings,
    record: Row,
    options: list[tuple[str, Row]],
) -> Verdict:
    """
    Ask the model about one record and read the answer the way the adjudicator does.

    This is the single place a reply becomes a decision, so a page or script that wants
    to show the model's reasons uses exactly the rules ``LLMAdjudicator`` uses. A failed
    or malformed reply gives an empty verdict with ``error`` set; a spent request
    budget still raises ``BudgetExceededError`` for the caller to handle.
    """
    ids = [str(i + 1) for i in range(len(options))]
    scores = settings.scores
    request = build_request(settings, record, options)
    try:
        answer = client.choose(request.system, request.user, request.schema)
    except LLMError as exc:
        return Verdict(error=str(exc))
    choice, confidence = answer.get("choice"), answer.get("confidence")
    if choice not in (*ids, "none") or confidence not in scores:
        return Verdict(error="the reply did not fit the answer schema")
    reason = str(answer.get("reason", ""))
    if choice == "none":
        return Verdict(
            choice="none", confidence=str(confidence), reason=reason, error=""
        )
    return Verdict(
        npi=options[ids.index(str(choice))][0],
        score=scores[str(confidence)],
        choice=str(choice),
        confidence=str(confidence),
        reason=reason,
    )


class LLMAdjudicator:
    """
    Wrap a matcher and send its borderline predictions to a chat model.

    A prediction is borderline when it names an NPI, its score is at least
    ``settings.min_score`` (below that the best candidate is too weak to be worth a
    request), and it would be rejected at ``threshold`` and ``min_margin``. Everything
    else passes through unchanged.

    Attributes:
        asked: Requests made to the model so far.
        stopped_early: True if the request budget ran out; the records not yet asked
            kept their base predictions.
    """

    def __init__(
        self,
        base: Matcher,
        registry: ReferenceMatcher,
        pool: ReferenceMatcher,
        client: LLMClient,
        *,
        threshold: float = THRESHOLD,
        min_margin: float = MIN_MARGIN,
        settings: AdjudicatorSettings | None = None,
        name: str = "ensemble-llm",
    ) -> None:
        """
        Args:
            base: The matcher whose borderline predictions are adjudicated.
            registry: Supplies registry candidates (via ``top_candidates``).
            pool: Supplies pool candidates.
            client: The model service (usually a ``BudgetedClient`` around
                ``AzureClient``).
            threshold: The score the caller will later accept at; defines "borderline".
            min_margin: The margin the caller will later require.
            settings: Prompt, candidate count, minimum score and confidence scores;
                defaults to ``AdjudicatorSettings()``, which ``.env`` can override.
            name: Reported as ``method``.
        """
        self._base = base
        self._registry = registry
        self._pool = pool
        self._client = client
        self.threshold = threshold
        self.min_margin = min_margin
        self.settings = settings or AdjudicatorSettings()
        self.name = name
        self.asked = 0
        self.stopped_early = False

    def _candidates(self, records: pd.DataFrame) -> dict[str, list[tuple[str, Row]]]:
        """Best distinct NPIs per record across registry and pool, best first."""
        found = top_across(
            [self._registry, self._pool], records, self.settings.candidates
        )
        return {
            rid: [(npi, row) for npi, _, row in ranked] for rid, ranked in found.items()
        }

    def _ask(self, record: Row, options: list[tuple[str, Row]]) -> tuple[str, float]:
        """Return ``(npi, score)`` for the model's pick, or ``("", 0.0)`` for none."""
        verdict = judge(self._client, self.settings, record, options)
        return verdict.npi, verdict.score

    def predict(self, records: pd.DataFrame) -> pd.DataFrame:
        """
        Return the base predictions, with borderline ones settled by the model.

        A record the model picks a candidate for gets that NPI, a score from its
        confidence and margin 1. A record it answers "none" for is left without an
        NPI. If the request budget runs out, ``stopped_early`` is set and every record
        not yet asked keeps its base prediction.
        """
        base = self._base.predict(records)
        known = prediction_lookup(base)
        rows = {row["record_id"]: row for row in prepare(records)}
        todo = [
            rid
            for rid, (npi, score, margin) in known.items()
            if npi
            and score >= self.settings.min_score
            and (score < self.threshold or margin < self.min_margin)
        ]
        options = self._candidates(records) if todo else {}
        decided: dict[str, tuple[str, float, float]] = {}
        for rid in todo:
            if not options.get(rid):
                continue
            try:
                npi, score = self._ask(rows[rid], options[rid])
            except BudgetExceededError:
                self.stopped_early = True
                break
            self.asked += 1
            decided[rid] = (npi, score, 1.0 if npi else 0.0)
        out = [(rid, *decided.get(rid, known[rid]), self.name) for rid in known]
        return pd.DataFrame(out, columns=PREDICTION_COLUMNS)
