"""
The two Azure OpenAI calls this package makes, behind a small interface.

``LLMClient`` is the whole surface the rest of the code depends on: one call that
returns a JSON object that fits a schema, and one that embeds texts. ``AzureClient``
implements it against Azure OpenAI; tests and notebooks can pass any object with the
same two methods. ``BudgetedClient`` wraps a client and stops a run after a fixed
number of requests.

The openai and azure-identity packages are imported only when an ``AzureClient`` is
built, so the rest of the package works without them (``pip install ".[azure]"``).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, Protocol

from .defaults import EMBED_BATCH
from .settings import AzureSettings

# The audience Microsoft Entra ID tokens are requested for.
_SCOPE = "https://cognitiveservices.azure.com/.default"


class LLMError(RuntimeError):
    """The model answered, but not with usable JSON. Callers may treat it as abstain."""


class BudgetExceededError(RuntimeError):
    """The run has used all of the requests it was allowed to make."""


class LLMClient(Protocol):
    """What the matchers need from a model service."""

    def choose(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Return the model's JSON answer, which must fit ``schema``."""
        ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one embedding vector per text, in order."""
        ...


class BudgetedClient:
    """
    Count requests and refuse to go past ``max_calls``.

    This is the cost guard behind ``NPIFINDER_MAX_LLM_CALLS``. An embedding call counts
    once per batch request, not once per text.
    """

    def __init__(
        self, client: LLMClient, max_calls: int, embed_batch: int = EMBED_BATCH
    ) -> None:
        """
        Wrap ``client``; ``calls`` starts at zero.

        Args:
            client: The service to forward requests to.
            max_calls: The most requests allowed.
            embed_batch: Texts per embeddings request, which must match the batch size
                the wrapped client uses (``AZURE_OPENAI_EMBEDDING_BATCH_SIZE``), so that
                an embedding call is counted as the number of requests it will make.
        """
        self._client = client
        self.max_calls = max_calls
        self._embed_batch = embed_batch
        self.calls = 0

    def _spend(self, n: int = 1) -> None:
        """Use ``n`` requests, or raise ``BudgetExceededError`` before making them."""
        if self.calls + n > self.max_calls:
            raise BudgetExceededError(
                f"stopped after {self.calls} model requests (limit {self.max_calls}; "
                "set NPIFINDER_MAX_LLM_CALLS to change it)"
            )
        self.calls += n

    def choose(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Make one counted chat request."""
        self._spend()
        return self._client.choose(system, user, schema)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Make the counted embedding requests for ``texts``."""
        self._spend(max(1, -(-len(texts) // self._embed_batch)))
        return self._client.embed(texts)


def _build_openai(
    settings: AzureSettings,
) -> Any:  # noqa: ANN401 - SDK type is optional
    """
    Create the OpenAI client pointed at the Azure v1 endpoint.

    With an API key it authenticates with the key. Without one it signs in through
    ``DefaultAzureCredential`` (``az login``, a managed identity, and so on), which
    needs the "Cognitive Services OpenAI User" role on the resource.
    """
    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Azure OpenAI support needs the openai package: pip install '.[azure]'"
        ) from exc
    base_url = f"{settings.endpoint}/openai/v1/"
    options: dict[str, Any] = {}
    if settings.timeout_seconds is not None:
        options["timeout"] = settings.timeout_seconds
    if settings.max_retries is not None:
        options["max_retries"] = settings.max_retries
    if settings.api_key:
        return OpenAI(base_url=base_url, api_key=settings.api_key, **options)
    try:
        from azure.identity import DefaultAzureCredential, get_bearer_token_provider
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Entra ID sign-in needs azure-identity: pip install '.[azure]'"
        ) from exc
    provider = get_bearer_token_provider(DefaultAzureCredential(), _SCOPE)
    return OpenAI(base_url=base_url, api_key=provider, **options)


class AzureClient:
    """
    ``LLMClient`` backed by an Azure OpenAI chat deployment and embeddings deployment.

    Chat requests ask for structured output (a strict JSON schema). No ``temperature``
    is sent, because reasoning models reject it; ``reasoning_effort`` is sent only when
    the setting is not blank. Network and authentication errors from the SDK are not
    caught, so a wrong deployment name or a missing role fails loudly instead of
    quietly turning into abstentions.
    """

    def __init__(
        self,
        settings: AzureSettings,
        client: Any | None = None,  # noqa: ANN401 - any SDK-shaped object (tests)
    ) -> None:
        """Use ``client`` if given (for tests), else build one from ``settings``."""
        self._settings = settings
        self._client: Any = client if client is not None else _build_openai(settings)

    def choose(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        """
        Ask the chat deployment for a JSON object that fits ``schema``.

        Raises:
            LLMError: If the reply is empty, refused, cut off, or not a JSON object.
        """
        extra: dict[str, Any] = {}
        if self._settings.reasoning_effort:
            extra["reasoning_effort"] = self._settings.reasoning_effort
        response = self._client.chat.completions.create(
            model=self._settings.chat_deployment,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "decision", "strict": True, "schema": schema},
            },
            max_completion_tokens=self._settings.max_completion_tokens,
            extra_body=extra,
        )
        content = response.choices[0].message.content
        if not content:
            raise LLMError("the model returned no content")
        try:
            parsed: Any = json.loads(content)
        except json.JSONDecodeError as exc:
            raise LLMError("the model's reply was not valid JSON") from exc
        if not isinstance(parsed, dict):
            raise LLMError("the model's reply was not a JSON object")
        return {str(k): v for k, v in parsed.items()}  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed ``texts`` with the embeddings deployment, ``embed_batch`` at a time."""
        vectors: list[list[float]] = []
        size = self._settings.embed_batch
        for start in range(0, len(texts), size):
            batch = list(texts[start : start + size])
            response = self._client.embeddings.create(
                model=self._settings.embedding_deployment, input=batch
            )
            ordered = sorted(response.data, key=lambda item: item.index)
            vectors.extend([float(x) for x in item.embedding] for item in ordered)
        return vectors


def check_deployments(client: LLMClient) -> list[str]:
    """
    Make one embeddings call and one chat call, and describe what came back.

    This is what ``npifinder --check-azure`` runs. A failure raises the SDK's own error
    (for example a 401 for a missing role or a 404 for a wrong deployment name).
    """
    lines: list[str] = []
    vector = client.embed(["npifinder connectivity check"])[0]
    lines.append(f"embeddings deployment: OK ({len(vector)} dimensions)")
    schema: dict[str, Any] = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }
    answer = client.choose("Reply with JSON.", "Set ok to true.", schema)
    lines.append(f"chat deployment: OK (reply {answer})")
    return lines
