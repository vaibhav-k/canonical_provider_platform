# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
"""
Tests for the Azure OpenAI wiring: settings, client, adjudicator and embeddings.

No test calls Azure. A stub client stands in for the model service, and a fake SDK
object stands in for the OpenAI client, so the requests the code would send can be
checked exactly.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
from factories import (
    AZURE_ENV,
    JR_NPI,
    LOPEZ_NPI,
    REPO_ROOT,
    VALID_NPI,
    StubClient,
    record,
    registry,
    training_pool,
)

from npifinder import cli
from npifinder.adjudicate import (
    LLMAdjudicator,
    build_request,
    describe_prompt,
    judge,
)
from npifinder.defaults import MIN_MARGIN, THRESHOLD
from npifinder.embedding import EmbeddingMatcher
from npifinder.llm import (
    AzureClient,
    BudgetedClient,
    BudgetExceededError,
    LLMError,
    _build_openai,  # pyright: ignore[reportPrivateUsage]
    check_deployments,
)
from npifinder.matchers import registry_reference
from npifinder.normalize import Row, prepare
from npifinder.pipeline import build_matcher
from npifinder.prompts import DEFAULT_SYSTEM_PROMPT
from npifinder.settings import (
    AdjudicatorSettings,
    AzureSettings,
    SettingsError,
    load_settings,
    parse_dotenv,
)

SETTINGS = AzureSettings(
    endpoint="https://res.openai.azure.com",
    chat_deployment="chat-dep",
    embedding_deployment="embed-dep",
    reasoning_effort="low",
)


def test_dotenv_parsing() -> None:
    """Comments, blanks, export and quotes are handled; values are not expanded."""
    parsed = parse_dotenv("# c\n\nA=1\nexport B=\"two words\"\nC='x'\nD=a=b\n")
    assert parsed == {"A": "1", "B": "two words", "C": "x", "D": "a=b"}


def test_settings_load_and_normalise() -> None:
    """A good environment loads; the trailing slash goes and blanks become None."""
    s = load_settings(AZURE_ENV, dotenv=None)
    assert s.endpoint == "https://res.openai.azure.com"
    assert (s.api_key, s.reasoning_effort, s.max_calls) == (None, None, 2000)


def test_settings_report_every_problem_at_once() -> None:
    """Missing names and a bad effort are all listed in one error."""
    env = {"AZURE_OPENAI_REASONING_EFFORT": "extreme", "NPIFINDER_MAX_LLM_CALLS": "0"}
    with pytest.raises(SettingsError) as info:
        load_settings(env, dotenv=None)
    message = str(info.value)
    for fragment in ("ENDPOINT", "CHAT_DEPLOYMENT", "EMBEDDING_DEPLOYMENT", "EFFORT"):
        assert fragment in message
    assert "MAX_LLM_CALLS" in message


def test_settings_reject_the_example_placeholder() -> None:
    """An endpoint copied from .env.example without editing is refused."""
    env = {**AZURE_ENV, "AZURE_OPENAI_ENDPOINT": "https://YOUR-RESOURCE-NAME.x.com"}
    with pytest.raises(SettingsError, match="placeholder"):
        load_settings(env, dotenv=None)


def test_settings_need_only_what_the_run_uses(tmp_path: Path) -> None:
    """An embedding-only run does not need a chat deployment; env beats the file."""
    env = {k: v for k, v in AZURE_ENV.items() if "CHAT" not in k}
    assert load_settings(env, dotenv=None, need=("embedding",)).chat_deployment == ""
    with pytest.raises(SettingsError, match="CHAT"):
        load_settings(env, dotenv=None)
    file = tmp_path / ".env"
    file.write_text(
        "AZURE_OPENAI_CHAT_DEPLOYMENT=from-file\nAZURE_OPENAI_ENDPOINT="
        "https://f.openai.azure.com\n",
        encoding="utf-8",
    )
    merged = load_settings(AZURE_ENV, dotenv=file)
    assert merged.chat_deployment == "chat-dep"  # the environment wins
    only_file = load_settings({}, dotenv=file, need=("chat",))
    assert only_file.chat_deployment == "from-file"


def test_budget_stops_before_the_request_is_made() -> None:
    """The call over the limit raises and is not forwarded."""
    inner = StubClient()
    client = BudgetedClient(inner, max_calls=1)
    client.choose("s", "u", {})
    with pytest.raises(BudgetExceededError, match="limit 1"):
        client.choose("s", "u", {})
    assert len(inner.prompts) == 1
    assert client.calls == 1


def test_budget_counts_embedding_batches() -> None:
    """300 texts are two requests of up to 256."""
    client = BudgetedClient(StubClient(), max_calls=10)
    client.embed(["a"] * 300)
    assert client.calls == 2


class FakeSDK:
    """Mimics the parts of the OpenAI client that AzureClient uses."""

    def __init__(self, content: str | None = '{"ok": true}') -> None:
        """Reply to chat requests with ``content``."""
        self.requests: list[dict[str, Any]] = []
        self.embed_inputs: list[list[str]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.embeddings = SimpleNamespace(create=self._embed)
        self._content = content

    def _create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        message = SimpleNamespace(content=self._content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    def _embed(self, *, model: str, input: list[str]) -> Any:
        del model
        self.embed_inputs.append(input)
        data = [
            SimpleNamespace(index=i, embedding=[float(len(t))])
            for i, t in reversed(list(enumerate(input)))  # out of order on purpose
        ]
        return SimpleNamespace(data=data)


def test_azure_client_sends_the_deployment_and_a_strict_schema() -> None:
    """The deployment name is the model; no temperature; effort goes in the body."""
    sdk = FakeSDK()
    schema: dict[str, Any] = {"type": "object"}
    answer = AzureClient(SETTINGS, client=sdk).choose("sys", "usr", schema)
    sent = sdk.requests[0]
    assert answer == {"ok": True}
    assert sent["model"] == "chat-dep"
    assert "temperature" not in sent
    assert sent["extra_body"] == {"reasoning_effort": "low"}
    assert sent["response_format"]["json_schema"]["strict"] is True
    assert sent["response_format"]["json_schema"]["schema"] == schema


def test_azure_client_omits_effort_when_blank() -> None:
    """A model without reasoning effort gets no such field."""
    sdk = FakeSDK()
    blank = AzureSettings("https://r.openai.azure.com", "c", "e")
    AzureClient(blank, client=sdk).choose("s", "u", {})
    assert sdk.requests[0]["extra_body"] == {}


@pytest.mark.parametrize("content", [None, "", "not json", "[1, 2]"])
def test_azure_client_turns_unusable_replies_into_llm_error(
    content: str | None,
) -> None:
    """Empty, malformed and non-object replies raise ``LLMError``."""
    with pytest.raises(LLMError):
        AzureClient(SETTINGS, client=FakeSDK(content)).choose("s", "u", {})


def test_azure_client_embeds_in_order() -> None:
    """Vectors come back in input order even if the service returns them shuffled."""
    sdk = FakeSDK()
    vectors = AzureClient(SETTINGS, client=sdk).embed(["a", "bb", "ccc"])
    assert vectors == [[1.0], [2.0], [3.0]]


def test_check_deployments_reports_both() -> None:
    """The check makes one embedding and one chat request and says so."""
    lines = check_deployments(StubClient(choice="true"))
    assert lines[0].startswith("embeddings deployment: OK (64 dimensions)")
    assert lines[1].startswith("chat deployment: OK")


def _adjudicator(client: StubClient) -> LLMAdjudicator:
    """The ensemble-llm matcher over the small fixtures."""
    matcher = build_matcher("ensemble-llm", training_pool(), registry(), client=client)
    assert isinstance(matcher, LLMAdjudicator)
    return matcher


def test_adjudicator_settles_a_borderline_record() -> None:
    """With no suffix, Sr and Jr tie; the model's pick becomes the prediction."""
    client = StubClient(choice="1", confidence="high")
    matcher = _adjudicator(client)
    row = matcher.predict(record(suffix="")).iloc[0]
    assert row["method"] == "ensemble-llm"
    assert row["score"] == 0.95
    assert row["margin"] == 1.0
    assert row["predicted_npi"] in {VALID_NPI, JR_NPI}
    assert "1." in client.prompts[0]
    assert "2." in client.prompts[0]
    assert client.schemas[0]["properties"]["choice"]["enum"][-1] == "none"
    assert matcher.asked == 1


def test_adjudicator_leaves_accepted_predictions_alone() -> None:
    """A clear match is never sent to the model."""
    client = StubClient()
    matcher = _adjudicator(client)
    maria = record(
        first_name="Maria",
        last_name="Lopez",
        suffix="",
        specialty="Pediatrics",
        address="9 Elm Avenue",
        zip="78701",
        phone="512-555-0102",
    )
    row = matcher.predict(maria).iloc[0]
    assert row["predicted_npi"] == LOPEZ_NPI
    assert client.prompts == []
    assert matcher.asked == 0


def test_adjudicator_none_abstains_and_bad_replies_abstain() -> None:
    """ "none", an id outside the list, and an unusable reply all give no NPI."""
    for client in (StubClient(choice="none"), StubClient(choice="9")):
        row = _adjudicator(client).predict(record(suffix="")).iloc[0]
        assert row["predicted_npi"] == ""
    broken = StubClient()
    broken.fail = True
    assert (
        _adjudicator(broken).predict(record(suffix="")).iloc[0]["predicted_npi"] == ""
    )


def test_adjudicator_medium_confidence_is_below_the_default_threshold() -> None:
    """A medium answer scores 0.80, so the default 0.85 threshold still rejects it."""
    row = (
        _adjudicator(StubClient(confidence="medium")).predict(record(suffix="")).iloc[0]
    )
    assert row["score"] == 0.80 < THRESHOLD


def test_adjudicator_keeps_base_predictions_when_the_budget_runs_out() -> None:
    """After the budget is spent the record keeps what the base matcher proposed."""
    matcher = build_matcher(
        "ensemble-llm",
        training_pool(),
        registry(),
        client=BudgetedClient(StubClient(), max_calls=0),
    )
    assert isinstance(matcher, LLMAdjudicator)
    row = matcher.predict(record(suffix="")).iloc[0]
    assert matcher.stopped_early
    assert row["method"] == "ensemble-llm"
    assert row["margin"] < MIN_MARGIN  # still the base tie


def test_azure_approaches_need_a_client() -> None:
    """Without settings there is nothing to call."""
    for name in ("ensemble-llm", "embedding"):
        with pytest.raises(ValueError, match="needs a model client"):
            build_matcher(name, training_pool(), registry())


def test_embedding_matcher_finds_the_nearest_provider() -> None:
    """A typo in the surname still lands on the right NPI."""
    reference = [r for r in prepare(registry_frame()) if r["npi"]]
    matcher = EmbeddingMatcher(reference, StubClient())
    row = matcher.predict(
        record(
            last_name="Lopes",
            first_name="Maria",
            suffix="",
            address="9 Elm Ave",
            zip="78701",
            state="TX",
            specialty="Pediatrics",
            phone="512-555-0102",
        )
    ).iloc[0]
    assert row["predicted_npi"] == LOPEZ_NPI
    assert row["margin"] > 0


def registry_frame() -> pd.DataFrame:
    """The fixture registry with the street column named like a source record."""
    frame = registry()
    return frame.rename(columns={"practice_address": "address"})


def test_cli_stops_with_one_readable_line_when_settings_are_missing(
    tmp_path: Path,
) -> None:
    """A missing endpoint is a short message, not a traceback."""
    with pytest.raises(SystemExit, match="Azure OpenAI settings"):
        cli.main(["--check-azure", "--env-file", str(tmp_path / "none.env")])


def test_repo_prompt_file_matches_the_built_in_default() -> None:
    """The editable copy shipped in ``prompts/`` must not drift from the code."""
    shipped = (REPO_ROOT / "prompts" / "adjudicator_system.txt").read_text("utf-8")
    assert shipped.strip() == DEFAULT_SYSTEM_PROMPT.strip()


def test_defaults_need_nothing_in_env() -> None:
    """With only the required names set, every knob has its documented default."""
    settings = load_settings(AZURE_ENV, dotenv=None)
    assert settings.max_completion_tokens == 4000
    assert settings.embed_batch == 256
    assert settings.timeout_seconds is None
    assert settings.max_retries is None
    assert settings.adjudicator == AdjudicatorSettings()
    assert settings.adjudicator.prompt == DEFAULT_SYSTEM_PROMPT


def test_every_knob_is_read_from_the_environment(tmp_path: Path) -> None:
    """Each variable in ``.env.example`` reaches its setting."""
    prompt = tmp_path / "p.txt"
    prompt.write_text("  Be strict.\n", encoding="utf-8")
    env = {
        **AZURE_ENV,
        "AZURE_OPENAI_MAX_COMPLETION_TOKENS": "1000",
        "AZURE_OPENAI_EMBEDDING_BATCH_SIZE": "64",
        "AZURE_OPENAI_TIMEOUT_SECONDS": "30",
        "AZURE_OPENAI_MAX_RETRIES": "0",
        "NPIFINDER_LLM_PROMPT_FILE": str(prompt),
        "NPIFINDER_LLM_CANDIDATES": "5",
        "NPIFINDER_LLM_MIN_SCORE": "0.6",
        "NPIFINDER_LLM_SCORE_HIGH": "0.99",
        "NPIFINDER_LLM_SCORE_MEDIUM": "0.9",
        "NPIFINDER_LLM_SCORE_LOW": "0.1",
        "NPIFINDER_MAX_LLM_CALLS": "7",
    }
    s = load_settings(env, dotenv=None)
    assert (s.max_completion_tokens, s.embed_batch) == (1000, 64)
    assert (s.timeout_seconds, s.max_retries, s.max_calls) == (30.0, 0, 7)
    a = s.adjudicator
    assert a.prompt == "Be strict."
    assert (a.candidates, a.min_score) == (5, 0.6)
    assert a.scores == {"high": 0.99, "medium": 0.9, "low": 0.1}


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("NPIFINDER_LLM_CANDIDATES", "0", "between 1 and 10"),
        ("NPIFINDER_LLM_CANDIDATES", "2.5", "whole number"),
        ("NPIFINDER_LLM_MIN_SCORE", "abc", "must be a number"),
        ("NPIFINDER_LLM_SCORE_HIGH", "1.5", "between 0 and 1"),
        ("NPIFINDER_LLM_SCORE_LOW", "0.99", "must not increase"),
        ("AZURE_OPENAI_EMBEDDING_BATCH_SIZE", "5000", "between 1 and 2048"),
        ("AZURE_OPENAI_MAX_RETRIES", "-3", "between 0 and 20"),
        ("NPIFINDER_LLM_PROMPT_FILE", "/no/such/file.txt", "not a file"),
    ],
)
def test_bad_values_are_named(name: str, value: str, message: str) -> None:
    """A bad value is reported by variable name."""
    with pytest.raises(SettingsError, match=message) as info:
        load_settings({**AZURE_ENV, name: value}, dotenv=None)
    assert name in str(info.value)


def test_an_empty_prompt_file_is_rejected(tmp_path: Path) -> None:
    """A blank file would send the model no instructions."""
    blank = tmp_path / "blank.txt"
    blank.write_text("\n", encoding="utf-8")
    with pytest.raises(SettingsError, match="is empty"):
        load_settings({**AZURE_ENV, "NPIFINDER_LLM_PROMPT_FILE": str(blank)}, None)


def test_no_endpoint_needed_when_nothing_is_called() -> None:
    """``need=()`` is what ``--show-prompt`` uses."""
    assert load_settings({}, dotenv=None, need=()).adjudicator.candidates == 3


def test_custom_prompt_candidates_and_scores_reach_the_model() -> None:
    """The adjudicator uses the configured prompt, candidate count and scores."""
    custom = AdjudicatorSettings(
        prompt="Custom rules.", candidates=2, score_high=0.9, score_medium=0.9
    )
    client = StubClient(choice="1", confidence="high")
    matcher = build_matcher(
        "ensemble-llm", training_pool(), registry(), client=client, adjudicator=custom
    )
    row = matcher.predict(record(suffix="")).iloc[0]
    assert client.systems == ["Custom rules."]
    assert "3." not in client.prompts[0]
    assert row["score"] == 0.9


def test_show_prompt_works_without_azure_settings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--show-prompt`` prints the prompt and exits without an endpoint."""
    cli.main(["--show-prompt", "--env-file", str(tmp_path / "none.env")])
    out = capsys.readouterr().out
    assert DEFAULT_SYSTEM_PROMPT in out
    assert "Candidates:" in out
    assert "confidence: high | medium | low" in out
    assert describe_prompt(AdjudicatorSettings()) == out.rstrip("\n")


def test_connection_options_reach_the_sdk_client() -> None:
    """Timeout and retries are passed to the OpenAI client when set."""
    settings = AzureSettings(
        "https://r.openai.azure.com",
        "c",
        "e",
        api_key="k",
        timeout_seconds=12.0,
        max_retries=1,
    )
    sdk = _build_openai(settings)
    assert sdk.timeout == 12.0
    assert sdk.max_retries == 1


def test_token_limit_and_batch_size_are_used() -> None:
    """The configured limits are what is sent."""
    settings = AzureSettings(
        "https://r.openai.azure.com", "c", "e", max_completion_tokens=500, embed_batch=2
    )
    sdk = FakeSDK()
    client = AzureClient(settings, client=sdk)
    client.choose("s", "u", {})
    client.embed(["a", "bb", "ccc"])
    assert sdk.requests[0]["max_completion_tokens"] == 500
    assert [len(b) for b in sdk.embed_inputs] == [2, 1]


# --- one judgement, with the model's reasons --------------------------------------


def _options() -> list[tuple[str, Row]]:
    """The two Patels of ``registry()`` as numbered options, Sr first."""
    rows = prepare(registry_reference(registry()))
    return [(row["npi"], row) for row in rows[:2]]


def _target() -> Row:
    return prepare(record())[0]


def test_judge_returns_the_pick_with_the_models_confidence_and_reason() -> None:
    options = _options()
    verdict = judge(
        StubClient("2", "medium"), AdjudicatorSettings(), _target(), options
    )
    assert verdict.npi == options[1][0]
    assert verdict.score == AdjudicatorSettings().score_medium
    assert (verdict.choice, verdict.confidence, verdict.reason) == ("2", "medium", "x")
    assert verdict.error == ""


def test_judge_none_names_nobody_and_scores_zero_but_keeps_the_reasons() -> None:
    verdict = judge(
        StubClient("none", "high"), AdjudicatorSettings(), _target(), _options()
    )
    assert (verdict.npi, verdict.score) == ("", 0.0)
    assert (verdict.choice, verdict.confidence) == ("none", "high")
    assert verdict.error == ""


@pytest.mark.parametrize(("choice", "confidence"), [("9", "high"), ("1", "certain")])
def test_judge_rejects_an_answer_that_does_not_fit_the_schema(
    choice: str, confidence: str
) -> None:
    verdict = judge(
        StubClient(choice, confidence), AdjudicatorSettings(), _target(), _options()
    )
    assert (verdict.npi, verdict.score) == ("", 0.0)
    assert "did not fit" in verdict.error


def test_judge_reports_an_unusable_reply_instead_of_raising() -> None:
    stub = StubClient()
    stub.fail = True
    verdict = judge(stub, AdjudicatorSettings(), _target(), _options())
    assert (verdict.npi, verdict.score, verdict.error) == ("", 0.0, "bad reply")


def test_judge_lets_a_spent_budget_stop_the_caller() -> None:
    with pytest.raises(BudgetExceededError):
        judge(
            BudgetedClient(StubClient(), 0),
            AdjudicatorSettings(),
            _target(),
            _options(),
        )


def test_build_request_is_exactly_what_judge_sends() -> None:
    options = _options()
    settings = AdjudicatorSettings()
    stub = StubClient()
    judge(stub, settings, _target(), options)
    request = build_request(settings, _target(), options)
    assert [request.system] == stub.systems
    assert [request.user] == stub.prompts
    assert [request.schema] == stub.schemas


def test_build_request_lists_the_fields_of_the_record_and_each_candidate() -> None:
    request = build_request(AdjudicatorSettings(), _target(), _options())
    assert request.record_text.startswith("name: bob patel sr")
    assert len(request.candidate_texts) == 2
    assert request.user.startswith(f"Record: {request.record_text}")
    assert f"1. {request.candidate_texts[0]}" in request.user
    assert request.schema["properties"]["choice"]["enum"] == ["1", "2", "none"]
