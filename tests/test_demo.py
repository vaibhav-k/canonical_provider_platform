"""
Tests for the local demo: what it reports, what it sends and what it never does.

No test calls Azure. ``StubClient`` answers the chat requests and embeds by hashing, so
the requests the demo would make can be checked exactly.
"""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import threading
import time
from collections.abc import Sequence
from http.client import HTTPConnection
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from factories import (
    AZURE_ENV,
    JR_NPI,
    LOPEZ_NPI,
    VALID_NPI,
    StubClient,
    record_fields,
    registry,
    training_pool,
    write_data_dir,
)

from npifinder.demo import DemoState, build_state, main, make_server
from npifinder.llm import BudgetedClient
from npifinder.settings import AdjudicatorSettings, AzureSettings


def _tests(*rows: dict[str, str]) -> pd.DataFrame:
    return pd.DataFrame(list(rows))


def _key(*pairs: tuple[str, str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "record_id": [p[0] for p in pairs],
            "true_npi": [p[1] for p in pairs],
            "case_type": ["standard"] * len(pairs),
        }
    )


def _state(
    client: StubClient | None = None,
    tests: pd.DataFrame | None = None,
    max_calls: int = 100,
) -> DemoState:
    frame = (
        tests
        if tests is not None
        else _tests(
            record_fields(record_id="t1", first_name="Bob"),
            record_fields(record_id="t2", last_name="Zzzzz", first_name="Nobody"),
        )
    )
    return DemoState(
        registry=registry(),
        pool=training_pool(),
        tests=frame,
        answer_key=_key(("t1", VALID_NPI), ("t2", VALID_NPI)),
        settings=AdjudicatorSettings(),
        client=None if client is None else BudgetedClient(client, max_calls),
    )


def test_status_without_a_connection_says_so_and_names_what_is_missing() -> None:
    state = _state()
    state.problem = "AZURE_OPENAI_ENDPOINT is not set"
    status = state.status()
    assert status["connected"] is False
    assert status["problem"] == "AZURE_OPENAI_ENDPOINT is not set"
    assert status["settings"]["candidates"] == 3
    assert status["settings"]["scores"] == {"high": 0.95, "medium": 0.8, "low": 0.5}


def test_status_with_a_connection_reports_the_budget_but_no_secret() -> None:
    state = _state(StubClient(), max_calls=7)
    state.azure = AzureSettings(
        endpoint="https://res.openai.azure.com",
        chat_deployment="chat-dep",
        embedding_deployment="embed-dep",
        api_key="s3cret-value",
    )
    status = state.status()
    assert status["connected"] is True
    assert status["budget"] == {"used": 0, "max": 7}
    assert status["azure"]["chat_deployment"] == "chat-dep"
    assert status["azure"]["auth"] == "API key"
    assert "s3cret-value" not in json.dumps(status)


def test_records_lists_every_test_record_with_its_rule_outcome() -> None:
    rows = _state().records()
    assert [r["id"] for r in rows] == ["t1", "t2"]
    assert rows[0]["status"] in {"accepted", "borderline", "held"}
    assert {"id", "text", "npi", "score", "margin", "status", "case_type"} <= set(
        rows[0]
    )


def test_review_shows_the_exact_request_without_asking_the_model() -> None:
    stub = StubClient()
    state = _state(stub)
    out = state.review(record_id="t1")
    assert out["asked"] is False
    assert out["verdict"] is None
    assert stub.prompts == []
    assert out["request"]["user"].startswith("Record: ")
    assert out["request"]["system"] == AdjudicatorSettings().prompt


def test_review_does_not_ask_when_the_rules_already_accepted_the_record() -> None:
    stub = StubClient()
    row = record_fields(
        record_id="m1",
        first_name="Maria",
        last_name="Lopez",
        suffix="",
        specialty="Pediatrics",
        address="9 Elm Ave",
        city="Austin",
        zip="78701",
        phone="512-555-0188",
    )
    state = _state(stub, tests=_tests(row))
    out = state.review(record_id="m1", ask=True)
    assert out["base"]["status"] == "accepted"
    assert out["asked"] is False
    assert out["skipped"]
    assert out["final"]["npi"] == out["base"]["npi"] == LOPEZ_NPI
    assert stub.prompts == []


def test_review_asks_a_borderline_record_and_reads_the_answer_like_the_app() -> None:
    stub = StubClient("1", "high")
    # Lower the bar so Bob's own record is borderline: it is rejected only on margin.
    state = _borderline_state(stub)
    out = state.review(record_id="b1", ask=True)
    assert out["borderline"] is True
    assert out["asked"] is True
    assert out["verdict"]["confidence"] == "high"
    assert out["final"]["npi"] == out["candidates"][0]["npi"]
    assert out["final"]["score"] == 0.95
    assert out["final"]["accepted"] is True
    assert len(stub.prompts) == 1
    assert stub.prompts[0] == out["request"]["user"]


def _borderline_state(stub: StubClient) -> DemoState:
    """A record that fits Robert Patel Sr and Jr equally well: rejected on margin."""
    row = record_fields(record_id="b1", first_name="Robert", suffix="")
    return DemoState(
        registry=registry(),
        pool=training_pool(),
        tests=_tests(row),
        answer_key=_key(("b1", VALID_NPI)),
        settings=AdjudicatorSettings(),
        client=BudgetedClient(stub, 10),
    )


def test_the_model_answering_none_leaves_the_record_unanswered() -> None:
    state = _borderline_state(StubClient("none", "high"))
    out = state.review(record_id="b1", ask=True)
    assert out["borderline"] is True
    assert out["final"]["npi"] == ""
    assert out["final"]["accepted"] is False


def test_asking_without_a_connection_is_refused_not_faked() -> None:
    state = _borderline_state(StubClient())
    state.client = None
    out = state.review(record_id="b1", ask=True)
    assert out["asked"] is False
    assert out["verdict"] is None
    assert "not connected" in out["skipped"].lower()


def test_a_spent_budget_is_reported_and_nothing_more_is_sent() -> None:
    stub = StubClient()
    state = _borderline_state(stub)
    state.client = BudgetedClient(stub, 0)
    out = state.review(record_id="b1", ask=True)
    assert out["asked"] is False
    assert "budget" in out["skipped"]
    assert stub.prompts == []


def test_review_checks_the_answer_key_only_for_dataset_records() -> None:
    state = _borderline_state(StubClient())
    assert state.review(record_id="b1")["answer"]["true_npi"] == VALID_NPI
    own = state.review(fields=record_fields(record_id="x"))
    assert own["answer"] is None
    assert own["record"]["id"] == "custom"


def test_review_of_an_unknown_record_is_an_error() -> None:
    with pytest.raises(KeyError):
        _state().review(record_id="nope")


def test_meaning_search_lists_the_closest_providers_by_similarity() -> None:
    stub = StubClient()
    state = _state(stub)
    out = state.meaning(record_id="t1")
    assert out["query_text"].startswith("bob patel")
    sims = [c["similarity"] for c in out["candidates"]]
    assert sims == sorted(sims, reverse=True)
    assert {c["npi"] for c in out["candidates"]} <= {VALID_NPI, JR_NPI, LOPEZ_NPI}
    assert out["reference_rows"] > 0


def test_meaning_search_builds_the_reference_once() -> None:
    stub = StubClient()
    state = _state(stub)
    state.meaning(record_id="t1")
    used = state.status()["budget"]["used"]
    state.meaning(record_id="t2")
    assert state.status()["budget"]["used"] == used + 1  # one query, no rebuild


def test_meaning_search_without_a_connection_says_so() -> None:
    out = _state().meaning(record_id="t1")
    assert out["candidates"] == []
    assert "not connected" in out["skipped"].lower()


# --- the web server -----------------------------------------------------------------


def _serve(state: DemoState, site: Path) -> tuple[Any, int]:
    server = make_server(state, site, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, int(server.server_address[1])


def _call(
    port: int,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, str]:
    conn = HTTPConnection("127.0.0.1", port, timeout=5)
    sent = {"Content-Type": "application/json", **(headers or {})}
    conn.request(method, path, json.dumps(body) if body is not None else None, sent)
    response = conn.getresponse()
    text = response.read().decode()
    conn.close()
    return response.status, text


@pytest.fixture
def running(tmp_path: Path) -> Any:
    (tmp_path / "index.html").write_text("<h1>demo</h1>", encoding="utf-8")
    stub = StubClient()
    server, port = _serve(_borderline_state(stub), tmp_path)
    yield port, stub
    server.shutdown()
    server.server_close()


def test_the_server_serves_the_page_and_the_status(running: Any) -> None:
    port, _ = running
    assert _call(port, "GET", "/") == (200, "<h1>demo</h1>")
    status, text = _call(port, "GET", "/api/status")
    assert status == 200
    assert json.loads(text)["connected"] is True


def test_the_server_lists_records_and_reviews_one(running: Any) -> None:
    port, stub = running
    status, text = _call(port, "GET", "/api/records")
    assert status == 200
    assert json.loads(text)[0]["id"] == "b1"
    status, text = _call(port, "GET", "/api/review?record=b1")
    assert status == 200
    assert json.loads(text)["asked"] is False
    assert stub.prompts == []


def test_asking_the_model_needs_a_post_with_the_demo_header(running: Any) -> None:
    port, stub = running
    body = {"record": "b1", "ask": True}
    assert _call(port, "POST", "/api/review", body)[0] == 403
    assert stub.prompts == []
    status, text = _call(port, "POST", "/api/review", body, {"X-NPI-Demo": "1"})
    assert status == 200
    assert json.loads(text)["asked"] is True
    assert len(stub.prompts) == 1


def test_a_refused_post_is_answered_only_after_its_body_is_read(running: Any) -> None:
    port, _ = running
    body = b'{"record": "b1"}'
    head = (
        f"POST /api/review HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
        f"Content-Length: {len(body)}\r\n\r\n"
    )
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(head.encode())
        sock.settimeout(0.5)
        # Closing with the body unread resets the connection on Windows.
        with pytest.raises(TimeoutError):
            sock.recv(1)
        sock.settimeout(5)
        sock.sendall(body)
        assert sock.recv(64).startswith(b"HTTP/1.0 403")


def test_a_request_for_a_foreign_host_is_refused(running: Any) -> None:
    port, _ = running
    status, _ = _call(port, "GET", "/api/status", headers={"Host": "evil.example"})
    assert status == 403


def test_the_server_does_not_serve_files_outside_the_site_folder(running: Any) -> None:
    port, _ = running
    assert _call(port, "GET", "/../../etc/passwd")[0] in {403, 404}
    assert _call(port, "GET", "/%2e%2e/%2e%2e/etc/passwd")[0] in {403, 404}


def test_a_bad_request_is_a_clean_error(running: Any) -> None:
    port, _ = running
    assert _call(port, "GET", "/api/review?record=nope")[0] == 404
    assert _call(port, "GET", "/api/nothing")[0] == 404
    status, _ = _call(port, "POST", "/api/review", None, {"X-NPI-Demo": "1"})
    assert status == 400


# --- starting the demo --------------------------------------------------------------


def test_build_state_without_azure_settings_runs_offline_and_says_why(
    tmp_path: Path,
) -> None:
    write_data_dir(tmp_path)
    state = build_state(tmp_path, tmp_path / "missing.env", env={})
    assert state.client is None
    assert "AZURE_OPENAI_ENDPOINT" in state.problem
    assert [r["id"] for r in state.records()] == ["t0"]


def test_build_state_with_settings_connects_with_the_budget(tmp_path: Path) -> None:
    write_data_dir(tmp_path)
    env = {**AZURE_ENV, "NPIFINDER_MAX_LLM_CALLS": "5", "AZURE_OPENAI_API_KEY": "k"}
    state = build_state(tmp_path, tmp_path / "missing.env", env=env)
    assert state.client is not None
    assert state.status()["budget"] == {"used": 0, "max": 5}
    assert state.problem == ""


def test_snapshot_holds_every_record_and_one_copy_of_the_instructions() -> None:
    state = _borderline_state(StubClient())
    snap = state.snapshot()
    assert snap["status"]["connected"] is False
    assert snap["system"] == AdjudicatorSettings().prompt
    assert [r["id"] for r in snap["records"]] == ["b1"]
    review = snap["reviews"]["b1"]
    assert "system" not in review["request"]
    assert review["verdict"] is None
    assert review["answer"]["true_npi"] == VALID_NPI


def test_snapshot_reports_the_four_rule_approaches_on_the_test_records() -> None:
    snap = _borderline_state(StubClient()).snapshot()
    rules = snap["rules"]
    assert [r["approach"] for r in rules] == [
        "registry",
        "pool",
        "ensemble",
        "ensemble-plus",
    ]
    for row in rules:
        assert row["records"] == 1
        assert 0.0 <= row["wrong_rate"] <= row["coverage"] <= 1.0
        assert 0.0 <= row["correct_rate"] <= row["coverage"]


def test_main_writes_the_snapshot_and_exits(tmp_path: Path) -> None:
    write_data_dir(tmp_path)
    target = tmp_path / "snapshot.js"
    main(
        [
            "--data-dir",
            str(tmp_path),
            "--env-file",
            str(tmp_path / "none.env"),
            "--export-snapshot",
            str(target),
        ],
        env={},
    )
    text = target.read_text(encoding="utf-8")
    assert text.startswith("window.AZURE_DEMO_SNAPSHOT = ")
    assert json.loads(text.removeprefix("window.AZURE_DEMO_SNAPSHOT = ").rstrip(";\n"))


def test_ipv6_and_port_forms_of_localhost_are_accepted(running: Any) -> None:
    port, _ = running
    for host in (f"localhost:{port}", "[::1]:8765", "127.0.0.1"):
        assert _call(port, "GET", "/api/status", headers={"Host": host})[0] == 200


def test_a_missing_page_is_a_404(running: Any) -> None:
    port, _ = running
    assert _call(port, "GET", "/nothing.html")[0] == 404


def test_other_file_types_are_served_with_their_type(tmp_path: Path) -> None:
    (tmp_path / "a.js").write_text("var a = 1;", encoding="utf-8")
    server, port = _serve(_borderline_state(StubClient()), tmp_path)
    try:
        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/a.js")
        response = conn.getresponse()
        assert "javascript" in (response.getheader("Content-Type") or "")
        response.read()
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_an_unknown_post_endpoint_and_record_are_404s(running: Any) -> None:
    port, _ = running
    demo = {"X-NPI-Demo": "1"}
    assert _call(port, "POST", "/api/other", {"a": 1}, demo)[0] == 404
    assert _call(port, "POST", "/api/review", {"record": "nope"}, demo)[0] == 404


def test_a_failure_while_asking_is_reported_to_the_page_not_raised(
    running: Any,
) -> None:
    port, stub = running
    stub.fail = True  # the model's reply is unusable; judge() reports it in the verdict
    status, text = _call(
        port, "POST", "/api/review", {"record": "b1", "ask": True}, {"X-NPI-Demo": "1"}
    )
    assert status == 200
    assert json.loads(text)["verdict"]["error"] == "bad reply"


def test_a_crash_inside_the_demo_is_a_502_with_the_reason(tmp_path: Path) -> None:
    state = _borderline_state(StubClient())

    def boom(*_: Any, **__: Any) -> Any:
        raise RuntimeError("azure said no")

    state.review = boom  # type: ignore[method-assign]
    server, port = _serve(state, tmp_path)
    try:
        status, text = _call(
            port, "POST", "/api/review", {"record": "b1"}, {"X-NPI-Demo": "1"}
        )
        assert status == 502
        assert "azure said no" in text
    finally:
        server.shutdown()
        server.server_close()


def test_the_meaning_endpoint_and_custom_records_work_over_http(running: Any) -> None:
    port, _ = running
    demo = {"X-NPI-Demo": "1"}
    status, text = _call(port, "POST", "/api/meaning", {"record": "b1"}, demo)
    assert status == 200
    assert json.loads(text)["candidates"]
    fields = {"first_name": "Maria", "last_name": "Lopez", "state": "TX"}
    status, text = _call(port, "POST", "/api/review", {"fields": fields}, demo)
    assert json.loads(text)["record"]["id"] == "custom"


def test_each_record_the_page_lists_has_a_review_in_the_snapshot() -> None:
    state = _borderline_state(StubClient())
    snap = state.snapshot()
    assert set(snap["reviews"]) == {r["id"] for r in snap["records"]}


# -- the rule walkthrough data ---------------------------------------------------


def npis(table: dict[str, Any]) -> set[str]:
    """The NPIs of the rows in one table of rule data."""
    column = table["cols"].index("npi")
    return {row[column] for row in table["rows"]}


def test_rule_data_holds_only_the_rows_that_share_a_clue_with_the_record() -> None:
    data = _state().rule_data(record_id="t1")
    registry_npis = {
        row[data["registry"]["cols"].index("npi")] for row in data["registry"]["rows"]
    }
    assert {VALID_NPI, JR_NPI} <= registry_npis
    assert LOPEZ_NPI not in registry_npis
    assert data["registry"]["totalRows"] == 3
    assert data["pool"]["totalRows"] == 3
    assert data["record"]["record_id"] == "t1"
    assert data["record"]["true_npi"] == VALID_NPI


def test_rule_data_for_a_record_nothing_matches_is_empty_but_counts_all_rows() -> None:
    stranger = {"first_name": "Nobody", "last_name": "Zzzzz", "state": "OH"}
    data = _state().rule_data(fields=stranger)
    assert data["registry"]["rows"] == []
    assert data["pool"]["rows"] == []
    assert data["registry"]["totalRows"] == 3


def test_rule_data_accepts_typed_fields() -> None:
    fields = {"first_name": "Maria", "last_name": "Lopez", "state": "TX"}
    data = _state().rule_data(fields=fields)
    assert data["record"]["last_name"] == "Lopez"
    assert data["record"]["record_id"] == "custom"
    npis = {
        row[data["registry"]["cols"].index("npi")] for row in data["registry"]["rows"]
    }
    assert LOPEZ_NPI in npis


def test_rule_data_for_an_unknown_record_is_an_error() -> None:
    with pytest.raises(KeyError):
        _state().rule_data(record_id="nope")


def test_the_server_sends_rule_data_for_a_record_and_for_typed_fields(
    running: Any,
) -> None:
    port, _ = running
    status, text = _call(port, "GET", "/api/rules?record=b1")
    assert status == 200
    assert json.loads(text)["record"]["record_id"] == "b1"
    status, text = _call(port, "GET", "/api/rules?record=zzz")
    assert status == 404
    status, text = _call(
        port,
        "POST",
        "/api/rules",
        {"fields": {"last_name": "Patel", "state": "TX"}},
        {"X-NPI-Demo": "1"},
    )
    assert status == 200
    assert json.loads(text)["record"]["record_id"] == "custom"


# -- the page's rules engine must agree with the Python matchers -----------------

SITE = Path(__file__).resolve().parent.parent / "docs" / "npi_finder_end_to_end"

PARITY_SCRIPT = """
const fs = require('fs');
global.window = global;
eval(fs.readFileSync(process.argv[1] + '/data.js', 'utf8'));
require(process.argv[1] + '/engine.js');
const E = global.NPIEngine;
E.setTables(global.NPI_DATA);
const obj = (cols, row) => Object.fromEntries(cols.map((c, i) => [c, row[i]]));
const items = JSON.parse(fs.readFileSync(0, 'utf8'));
const out = items.map((d) => {
  const reg = d.registry.rows.map((r) => obj(d.registry.cols, r));
  const pool = d.pool.rows.map((r) => obj(d.pool.cols, r));
  const totals = {registry: d.registry.totalRows, pool: d.pool.totalRows};
  const m = E.buildMatcher(reg, pool, totals);
  const res = m.predict(Object.assign({}, d.record, {npi: ''}));
  const e = res.ensemble;
  return {id: d.record.record_id, npi: e.npi, score: e.score, margin: e.margin,
          totalRows: [res.registry.totalRows, res.pool.totalRows]};
});
process.stdout.write(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_page_engine_on_rule_data_gives_the_python_answer() -> None:
    from factories import make_registry

    from npifinder.synth import synthesize

    data = synthesize(make_registry(300), seed=2, hidden=30, no_npi=20, pairs=10)
    tests = pd.DataFrame(
        data.hidden_npi_test.to_dict("records")  # pyright: ignore[reportUnknownMemberType]
        + data.no_npi_test.to_dict("records")  # pyright: ignore[reportUnknownMemberType]
    )
    state = DemoState(
        registry=data.npi_registry,
        pool=data.source_records,
        tests=tests,
        answer_key=data.answer_key,
        settings=AdjudicatorSettings(),
        client=None,
    )
    ids = tests["record_id"].tolist()
    payload = [state.rule_data(record_id=i) for i in ids]
    node = shutil.which("node") or "node"
    done = subprocess.run(  # noqa: S603  (fixed script and our own site folder)
        [node, "-e", PARITY_SCRIPT, str(SITE)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    )
    served = {row["id"]: row for row in state.records()}
    for item in json.loads(done.stdout):
        npi, score, margin = (served[item["id"]][k] for k in ("npi", "score", "margin"))
        assert item["npi"] == npi, item["id"]
        assert item["score"] == pytest.approx(score, abs=1e-4), item["id"]
        assert item["margin"] == pytest.approx(margin, abs=1e-4), item["id"]
        assert item["totalRows"][0] > 0


class _SlowEmbedClient(StubClient):
    """A model service whose embedding requests take long enough to overlap."""

    def __init__(self) -> None:
        super().__init__()
        self.embed_calls = 0

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.embed_calls += 1
        time.sleep(0.2)
        return super().embed(texts)


def test_two_page_requests_at_once_embed_the_reference_rows_only_once() -> None:
    client = _SlowEmbedClient()
    state = _state(client)
    threads = [
        threading.Thread(target=state.meaning, kwargs={"record_id": "t1"})
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    # One request for the reference rows, then one for each of the two records.
    assert client.embed_calls == 3


# -- numbers the page used to hard-code -------------------------------------------


def test_the_rule_approaches_are_worked_out_once_and_cached() -> None:
    state = _state()
    first = state.approaches()
    assert first[0]["approach"] == "registry"
    assert first[0]["records"] == 2
    assert state.approaches() is first


def test_the_server_sends_the_approach_table(running: Any) -> None:
    port, _ = running
    status, text = _call(port, "GET", "/api/approaches")
    assert status == 200
    rows = json.loads(text)
    assert {"approach", "records", "coverage", "correct_rate", "wrong_rate"} <= set(
        rows[0]
    )


def test_status_estimates_the_first_meaning_search_cost() -> None:
    state = _state()
    rows = len(state.registry) + len(state.pool)
    assert state.status()["settings"]["embed_requests"] == -(-rows // 256)


PAIR_SCRIPT = """
const fs = require('fs');
global.window = global;
eval(fs.readFileSync(process.argv[1] + '/data.js', 'utf8'));
require(process.argv[1] + '/engine.js');
const E = global.NPIEngine;
E.setTables(global.NPI_DATA);
const pairs = JSON.parse(fs.readFileSync(0, 'utf8'));
process.stdout.write(JSON.stringify(pairs.map(([a, b]) => {
  const out = E.scorePair(E.prepare(a), E.prepare(b));
  return {score: out.final, swapped: out.swapped};
})));
"""

MESSY_PAIRS = [
    (
        {"first_name": "Robert", "last_name": "Patel"},
        {"first_name": "Patel", "last_name": "Robert"},
    ),
    (
        {"first_name": "", "last_name": "Patel, Robert"},
        {"first_name": "Robert", "last_name": "Patel"},
    ),
    (
        {
            "first_name": "Robert",
            "last_name": "Patel",
            "specialty": "Internal Medicine",
        },
        {
            "first_name": "Robert",
            "last_name": "Patel",
            "specialty": "Internal Medicine, Cardiovascular Disease",
        },
    ),
    (
        {"first_name": "José", "last_name": "García"},
        {"first_name": "Jose", "last_name": "Garcia"},
    ),
    (
        {"first_name": "Robert", "last_name": "Patel"},
        {"first_name": "Maria", "last_name": "Lopez"},
    ),
]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_page_engine_scores_messy_pairs_like_python() -> None:
    from npifinder.normalize import prepare
    from npifinder.scoring import pair_score_plus

    base = {"address": "12 Oak St", "city": "Dallas", "state": "TX", "zip": "75001"}
    pairs = [({**base, **a}, {**base, **b}) for a, b in MESSY_PAIRS]
    done = subprocess.run(  # noqa: S603  (fixed script and our own site folder)
        [shutil.which("node") or "node", "-e", PAIR_SCRIPT, str(SITE)],
        input=json.dumps(pairs),
        capture_output=True,
        text=True,
        check=True,
    )
    scores = json.loads(done.stdout)
    for (a, b), got in zip(pairs, scores, strict=True):
        ra, rb = (prepare(pd.DataFrame([x]))[0] for x in (a, b))
        assert got["score"] == pytest.approx(pair_score_plus(ra, rb), abs=1e-9), (a, b)
    assert [s["swapped"] for s in scores] == [True, False, False, False, False]
