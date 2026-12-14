"""
Azure OpenAI and adjudicator settings, read from environment variables or a ``.env``.

Every variable is documented, with its default, in ``.env.example``. Real environment
variables win over the ``.env`` file, so a CI job or a shell export can override a
developer's local file. Nothing here talks to Azure; it only reads and checks text,
and reports every problem it finds in one ``SettingsError``.

Two groups of settings are read:

* Connection settings (``AZURE_OPENAI_*``): which resource and deployments to call,
  how to authenticate, and how requests behave (token limit, batch size, timeout and
  retries).
* Adjudicator settings (``NPIFINDER_LLM_*``): how the chat model is used on borderline
  records (the instructions it is given, how many candidates it sees, which records
  are sent, and how its confidence maps to a score).

The decision thresholds (``--threshold`` and ``--min-margin``) are command-line options
because every approach shares them; they are not read from the environment.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from .defaults import (
    CANDIDATES,
    EMBED_BATCH,
    MAX_COMPLETION_TOKENS,
    MAX_LLM_CALLS,
)
from .prompts import DEFAULT_SYSTEM_PROMPT

# Values the ``reasoning_effort`` setting may take. Blank means "do not send it",
# which is what a model that is not a reasoning model needs.
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high")
# What ``.env.example`` ships with; a copy that was never edited still contains it.
_PLACEHOLDER = "YOUR-RESOURCE-NAME"
# The embeddings API accepts at most this many inputs in one request.
_MAX_EMBED_BATCH = 2048


class SettingsError(ValueError):
    """The Azure OpenAI settings are missing or not usable."""


@dataclass(frozen=True)
class AdjudicatorSettings:
    """
    How the chat model is used to settle borderline records (``ensemble-llm``).

    Attributes:
        prompt: The system message sent with every request. Defaults to the text in
            ``npifinder.prompts``; ``NPIFINDER_LLM_PROMPT_FILE`` replaces it with the
            contents of a text file. The answer format is enforced by a JSON schema, so
            the prompt only needs to say how to judge.
        candidates: How many candidate providers the model is shown per record.
            Showing more gives it more to choose from and costs more tokens.
        min_score: A prediction is sent to the model only if its best candidate scores
            at least this much. Below it the candidate is too weak to be worth a
            request, and the record stays blank.
        score_high: The score given to an answer the model reports with high
            confidence. The default, 0.95, passes the default 0.85 threshold.
        score_medium: The score for medium confidence. The default, 0.80, is below
            the default threshold, so medium answers are rejected unless you lower
            ``--threshold``.
        score_low: The score for low confidence (default 0.50).
    """

    prompt: str = DEFAULT_SYSTEM_PROMPT
    candidates: int = CANDIDATES
    min_score: float = 0.5
    score_high: float = 0.95
    score_medium: float = 0.80
    score_low: float = 0.50

    @property
    def scores(self) -> dict[str, float]:
        """Map each confidence label the model may report to the score it earns."""
        return {
            "high": self.score_high,
            "medium": self.score_medium,
            "low": self.score_low,
        }


@dataclass(frozen=True)
class AzureSettings:
    """
    Everything needed to call the two Azure OpenAI deployments.

    Attributes:
        endpoint: Resource endpoint, ``https://NAME.openai.azure.com`` (no trailing
            slash).
        chat_deployment: Name of the chat deployment used by the adjudicator. It is
            the deployment name, not the model name.
        embedding_deployment: Name of the embeddings deployment.
        api_key: Key for key authentication, or ``None`` to sign in with Microsoft
            Entra ID (``az login``), which is preferred.
        reasoning_effort: Sent with chat requests when set; ``None`` leaves it out.
        max_calls: The most model requests one run may make before it stops.
        max_completion_tokens: Upper bound on one chat reply, reasoning included. A
            reasoning model that runs out of it returns nothing, which the adjudicator
            treats as "no answer".
        embed_batch: Texts per embeddings request (at most 2048).
        timeout_seconds: Per-request timeout; ``None`` keeps the SDK default.
        max_retries: Automatic retries of a failed request (rate limits, timeouts);
            ``None`` keeps the SDK default.
        adjudicator: How the chat model is used on borderline records.
    """

    endpoint: str
    chat_deployment: str
    embedding_deployment: str
    api_key: str | None = None
    reasoning_effort: str | None = None
    max_calls: int = MAX_LLM_CALLS
    max_completion_tokens: int = MAX_COMPLETION_TOKENS
    embed_batch: int = EMBED_BATCH
    timeout_seconds: float | None = None
    max_retries: int | None = None
    adjudicator: AdjudicatorSettings = field(default_factory=AdjudicatorSettings)


def parse_dotenv(text: str) -> dict[str, str]:
    """
    Read ``KEY=VALUE`` lines.

    Blank lines and ``#`` comments are skipped, a leading ``export`` is ignored, and
    one pair of matching quotes around a value is removed. There is no variable
    expansion and no inline-comment handling, which keeps the file easy to reason
    about; put comments on their own lines.
    """
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key:
            values[key] = value
    return values


def _text(values: Mapping[str, str], name: str) -> str:
    """The stripped value of ``name``, or an empty string."""
    return values.get(name, "").strip()


def _number(
    values: Mapping[str, str],
    name: str,
    default: float,
    low: float,
    high: float,
    problems: list[str],
    *,
    whole: bool = False,
) -> float:
    """
    Read a number between ``low`` and ``high``, or ``default`` if the value is blank.

    A value that is not a number, not whole when ``whole`` is set, or out of range adds
    a sentence to ``problems`` and returns ``default`` so the caller can keep going.
    """
    raw = _text(values, name)
    if not raw:
        return default
    try:
        number = float(raw)
    except ValueError:
        problems.append(f"{name} must be a number")
        return default
    if whole and not number.is_integer():
        problems.append(f"{name} must be a whole number")
        return default
    if not low <= number <= high:
        problems.append(f"{name} must be between {low:g} and {high:g}")
        return default
    return number


def _connection_problems(values: Mapping[str, str], need: tuple[str, ...]) -> list[str]:
    """Problems with the endpoint, deployment names and reasoning effort."""
    problems: list[str] = []
    endpoint = _text(values, "AZURE_OPENAI_ENDPOINT").rstrip("/")
    if need and not endpoint:
        problems.append("AZURE_OPENAI_ENDPOINT is not set")
    elif need and _PLACEHOLDER in endpoint:
        problems.append(
            "AZURE_OPENAI_ENDPOINT still holds the .env.example placeholder"
        )
    elif need and not endpoint.startswith("https://"):
        problems.append("AZURE_OPENAI_ENDPOINT must start with https://")
    if "chat" in need and not _text(values, "AZURE_OPENAI_CHAT_DEPLOYMENT"):
        problems.append("AZURE_OPENAI_CHAT_DEPLOYMENT is not set")
    if "embedding" in need and not _text(values, "AZURE_OPENAI_EMBEDDING_DEPLOYMENT"):
        problems.append("AZURE_OPENAI_EMBEDDING_DEPLOYMENT is not set")
    effort = _text(values, "AZURE_OPENAI_REASONING_EFFORT").lower()
    if effort and effort not in REASONING_EFFORTS:
        problems.append(
            f"AZURE_OPENAI_REASONING_EFFORT must be one of {REASONING_EFFORTS} or blank"
        )
    return problems


def _read_prompt(values: Mapping[str, str], problems: list[str]) -> str:
    """The prompt from ``NPIFINDER_LLM_PROMPT_FILE``, or the built-in default."""
    name = _text(values, "NPIFINDER_LLM_PROMPT_FILE")
    if not name:
        return DEFAULT_SYSTEM_PROMPT
    path = Path(name).expanduser()
    if not path.is_file():
        problems.append(f"NPIFINDER_LLM_PROMPT_FILE {name!r} is not a file")
        return DEFAULT_SYSTEM_PROMPT
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        problems.append(f"NPIFINDER_LLM_PROMPT_FILE {name!r} is empty")
        return DEFAULT_SYSTEM_PROMPT
    return text


def _adjudicator(values: Mapping[str, str], problems: list[str]) -> AdjudicatorSettings:
    """Read the ``NPIFINDER_LLM_*`` settings, adding any problems to ``problems``."""
    defaults = AdjudicatorSettings()
    settings = AdjudicatorSettings(
        prompt=_read_prompt(values, problems),
        candidates=int(
            _number(
                values,
                "NPIFINDER_LLM_CANDIDATES",
                defaults.candidates,
                1,
                10,
                problems,
                whole=True,
            )
        ),
        min_score=_number(
            values, "NPIFINDER_LLM_MIN_SCORE", defaults.min_score, 0, 1, problems
        ),
        score_high=_number(
            values, "NPIFINDER_LLM_SCORE_HIGH", defaults.score_high, 0, 1, problems
        ),
        score_medium=_number(
            values, "NPIFINDER_LLM_SCORE_MEDIUM", defaults.score_medium, 0, 1, problems
        ),
        score_low=_number(
            values, "NPIFINDER_LLM_SCORE_LOW", defaults.score_low, 0, 1, problems
        ),
    )
    if not settings.score_high >= settings.score_medium >= settings.score_low:
        problems.append(
            "NPIFINDER_LLM_SCORE_HIGH, NPIFINDER_LLM_SCORE_MEDIUM and "
            "NPIFINDER_LLM_SCORE_LOW must not increase from high to low"
        )
    return settings


def load_settings(
    env: Mapping[str, str] | None = None,
    dotenv: Path | None = Path(".env"),
    need: tuple[str, ...] = ("chat", "embedding"),
) -> AzureSettings:
    """
    Build ``AzureSettings`` from the environment and an optional ``.env`` file.

    Args:
        env: Variables to read; defaults to ``os.environ``.
        dotenv: A ``.env`` file read first and overridden by ``env``; ``None`` skips
            it, and a file that does not exist is ignored.
        need: Which deployments must be named: ``"chat"``, ``"embedding"`` or both.
            A run that only embeds does not need a chat deployment, and the reverse.
            An empty tuple means no Azure call will be made (for example
            ``--show-prompt``), so not even the endpoint is required.

    Raises:
        SettingsError: Listing every problem at once (a missing or placeholder
            endpoint, a missing deployment name, an unreadable prompt file, a value out
            of range).
    """
    merged: dict[str, str] = {}
    if dotenv is not None and dotenv.is_file():
        merged.update(parse_dotenv(dotenv.read_text(encoding="utf-8")))
    merged.update(os.environ if env is None else env)

    problems = _connection_problems(merged, need)
    adjudicator = _adjudicator(merged, problems)
    max_calls = _number(
        merged, "NPIFINDER_MAX_LLM_CALLS", MAX_LLM_CALLS, 1, 10**9, problems, whole=True
    )
    tokens = _number(
        merged,
        "AZURE_OPENAI_MAX_COMPLETION_TOKENS",
        MAX_COMPLETION_TOKENS,
        256,
        128_000,
        problems,
        whole=True,
    )
    batch = _number(
        merged,
        "AZURE_OPENAI_EMBEDDING_BATCH_SIZE",
        EMBED_BATCH,
        1,
        _MAX_EMBED_BATCH,
        problems,
        whole=True,
    )
    timeout = _number(merged, "AZURE_OPENAI_TIMEOUT_SECONDS", 0, 1, 3600, problems)
    retries = _number(
        merged, "AZURE_OPENAI_MAX_RETRIES", -1, 0, 20, problems, whole=True
    )
    if problems:
        raise SettingsError("; ".join(problems))
    return AzureSettings(
        endpoint=_text(merged, "AZURE_OPENAI_ENDPOINT").rstrip("/"),
        chat_deployment=_text(merged, "AZURE_OPENAI_CHAT_DEPLOYMENT"),
        embedding_deployment=_text(merged, "AZURE_OPENAI_EMBEDDING_DEPLOYMENT"),
        api_key=_text(merged, "AZURE_OPENAI_API_KEY") or None,
        reasoning_effort=_text(merged, "AZURE_OPENAI_REASONING_EFFORT").lower() or None,
        max_calls=int(max_calls),
        max_completion_tokens=int(tokens),
        embed_batch=int(batch),
        timeout_seconds=timeout or None,
        max_retries=None if retries < 0 else int(retries),
        adjudicator=adjudicator,
    )
