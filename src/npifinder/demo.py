"""
A local demo of the whole flow, for people who do not read code.

``npifinder-demo`` starts a small web server on this computer and serves the page in
``docs/npi_finder_end_to_end``. The page runs the rules first (they need no model),
then shows, for each record the rules could not settle, who the model would be asked
about, the exact message and instructions it receives, and (only if you press the
button) its real answer. ``docs/npi_finder_azure_demo`` is the same AI half on its own;
pass it as ``--site`` to serve that page instead.

Why a local server: a web page cannot hold an API key safely, and a hosted page is
not allowed to call Azure. So the page talks to this process, which reuses the
application's own ``LLMAdjudicator`` code and signs in with the settings in ``.env``
(or ``az login``).
Nothing is simulated: without a working connection the page still shows the real
requests but no answers, and says so.

Safety rules the server keeps:

* It listens on 127.0.0.1 only and refuses a ``Host`` that is not localhost, which stops
  other sites from reaching it through your browser.
* Anything that costs a request (asking the model, the meaning search) must be a POST
  with the ``X-NPI-Demo`` header, which another website cannot send without your
  browser's permission.
* Every request counts against ``NPIFINDER_MAX_LLM_CALLS``.
* Keys and tokens are never sent to the page.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import socket
import threading
import webbrowser
from collections.abc import Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import pandas as pd

from .adjudicate import Request, build_request, judge
from .defaults import EMBED_BATCH, MIN_MARGIN, THRESHOLD
from .embedding import EmbeddingMatcher, row_text
from .evaluate import decide
from .llm import AzureClient, BudgetedClient, BudgetExceededError
from .matchers import (
    EnsemblePlus,
    ReferenceMatcher,
    Row,
    ensemble_plus,
    prediction_lookup,
    registry_reference,
    top_across,
)
from .normalize import prepare
from .npi import is_valid_npi
from .pipeline import build_matcher, load_data_dir, read_csv
from .settings import (
    AdjudicatorSettings,
    AzureSettings,
    SettingsError,
    load_settings,
)

# The columns a source record has; a record typed into the page fills these.
RECORD_FIELDS = (
    "first_name",
    "middle_name",
    "last_name",
    "suffix",
    "specialty",
    "address",
    "suite",
    "city",
    "state",
    "zip",
    "phone",
)
# Hosts the server answers to. Anything else may be another website's request.
_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "[::1]", "::1"})
_MAX_BODY = 100_000
_MEANING_K = 5
# The approaches that need no model, in the order the page presents them.
RULE_APPROACHES = ("registry", "pool", "ensemble", "ensemble-plus")
_JSON = "application/json"


class DemoState:
    """
    Everything the page can ask about: the data, the rule matchers and the model.

    Attributes:
        client: The budgeted model client, or ``None`` when not connected.
        azure: The connection settings, shown to the page without the key.
        problem: Why there is no connection, when there is none.
    """

    def __init__(
        self,
        registry: pd.DataFrame,
        pool: pd.DataFrame,
        tests: pd.DataFrame,
        answer_key: pd.DataFrame,
        settings: AdjudicatorSettings,
        client: BudgetedClient | None,
        *,
        threshold: float = THRESHOLD,
        min_margin: float = MIN_MARGIN,
    ) -> None:
        """Build the matchers once and settle which test records need the model."""
        self.registry = registry
        self.pool = pool
        # Test records keyed by id, with no NPI, in file order.
        columns: dict[str, list[Any]] = {
            str(c): tests[c].tolist() for c in tests.columns
        }
        self._rows: dict[str, dict[str, str]] = {
            str(columns["record_id"][i]): {
                **{name: str(values[i]) for name, values in columns.items()},
                "npi": "",
            }
            for i in range(len(tests))
        }
        self.settings = settings
        self.client = client
        self.threshold = threshold
        self.min_margin = min_margin
        self.azure: AzureSettings | None = None
        self.problem = ""
        self._parts: EnsemblePlus = ensemble_plus(registry, pool)
        self._answers = {
            str(r): (str(n), str(c))
            for r, n, c in zip(
                answer_key["record_id"].tolist(),
                answer_key["true_npi"].tolist(),
                (
                    answer_key["case_type"].tolist()
                    if "case_type" in answer_key.columns
                    else [""] * len(answer_key)
                ),
                strict=True,
            )
        }
        self._base = prediction_lookup(
            self._parts.ensemble.predict(pd.DataFrame(list(self._rows.values())))
        )
        self._meaning: EmbeddingMatcher | None = None
        self._meaning_lock = threading.Lock()
        self._reference_rows = 0
        self._approaches: list[dict[str, Any]] | None = None
        self._approaches_lock = threading.Lock()

    # -- what the rules decided ---------------------------------------------------

    def _status_of(self, npi: str, score: float, margin: float) -> str:
        """``accepted``, ``borderline`` (the model would be asked) or ``held``."""
        if npi and score >= self.threshold and margin >= self.min_margin:
            return "accepted"
        if npi and score >= self.settings.min_score:
            return "borderline"
        return "held"

    @staticmethod
    def _label(row: Mapping[str, str]) -> str:
        """A short line naming a record, for lists."""
        name = " ".join(
            p
            for p in (row.get("first_name"), row.get("last_name"), row.get("suffix"))
            if p
        )
        place = " ".join(p for p in (row.get("city"), row.get("state")) if p)
        return ", ".join(p for p in (name, row.get("specialty", ""), place) if p)

    def status(self) -> dict[str, Any]:
        """The connection, the budget and the settings in force. Never a secret."""
        out: dict[str, Any] = {
            "connected": self.client is not None,
            "problem": self.problem,
            "threshold": self.threshold,
            "min_margin": self.min_margin,
            "settings": {
                "candidates": self.settings.candidates,
                "min_score": self.settings.min_score,
                "scores": self.settings.scores,
                "embed_requests": self._embed_requests(),
            },
            "budget": None,
            "azure": None,
        }
        if self.client is not None:
            out["budget"] = {"used": self.client.calls, "max": self.client.max_calls}
        if self.azure is not None:
            out["azure"] = {
                "chat_deployment": self.azure.chat_deployment,
                "embedding_deployment": self.azure.embedding_deployment,
                "auth": "API key" if self.azure.api_key else "Microsoft Entra ID",
                "reasoning_effort": self.azure.reasoning_effort or "",
            }
        return out

    def _embed_requests(self) -> int:
        """
        Most requests the first meaning search can use: every row, one batch at a time.

        An upper bound, since pool rows without a valid NPI are not embedded.
        """
        batch = self.azure.embed_batch if self.azure is not None else EMBED_BATCH
        return -(-(len(self.registry) + len(self.pool)) // batch)

    def approaches(self) -> list[dict[str, Any]]:
        """
        ``rules_table``, worked out on the first call and kept.

        It builds four matchers over the whole data set, which takes a while on a real
        registry, so the page asks for it separately and the lock keeps two page loads
        from building it twice.
        """
        with self._approaches_lock:
            if self._approaches is None:
                self._approaches = self.rules_table()
            return self._approaches

    def records(self) -> list[dict[str, Any]]:
        """Every test record with what the rules decided about it."""
        out: list[dict[str, Any]] = []
        for rid, row in self._rows.items():
            npi, score, margin = self._base[rid]
            truth, case = self._answers.get(rid, ("", ""))
            out.append(
                {
                    "id": rid,
                    "text": self._label(row),
                    "npi": npi,
                    "score": round(score, 4),
                    "margin": round(margin, 4),
                    "status": self._status_of(npi, score, margin),
                    "case_type": case,
                    "base_correct": bool(npi) and npi == truth,
                }
            )
        return out

    # -- the rules, one record at a time -------------------------------------------

    @staticmethod
    def _clue_table(
        matcher: ReferenceMatcher, record: Mapping[str, str]
    ) -> dict[str, Any]:
        """The rows of one reference that share a clue with the record."""
        rows = matcher.clue_rows(dict(record))
        values: list[list[Any]] = rows.to_numpy(dtype=object).tolist()
        return {
            "totalRows": matcher.row_count,
            "cols": [str(c) for c in rows.columns],
            "rows": [[str(v) for v in row] for row in values],
        }

    def rule_data(
        self, record_id: str | None = None, fields: Mapping[str, str] | None = None
    ) -> dict[str, Any]:
        """
        What the page needs to walk one record through the rules, and no more.

        The page runs the rules itself. Sending it the whole registry and pool would
        be tens of megabytes, so this sends only the rows that share a clue with the
        record, plus how many rows each side holds. The result is the same, because a
        row that shares no clue is never scored.

        Args:
            record_id: A test record to look up; or
            fields: Typed record fields.

        Raises:
            KeyError: ``record_id`` is not a test record.
        """
        frame, rid = self._frame(record_id, fields)
        record = prepare(frame)[0]
        first = frame.to_dict("records")[0]  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        raw = {str(k): str(v) for k, v in first.items()}  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
        if record_id is not None:
            truth, case = self._answers.get(rid, ("", ""))
            raw = {**self._rows[rid], "true_npi": truth, "case_type": case}
        return {
            "record": raw,
            "registry": self._clue_table(self._parts.registry, record),
            "pool": self._clue_table(self._parts.pool, record),
        }

    # -- one record ---------------------------------------------------------------

    def _frame(
        self, record_id: str | None, fields: Mapping[str, str] | None
    ) -> tuple[pd.DataFrame, str]:
        """The one-row table to review, and its id; raises ``KeyError`` if unknown."""
        if record_id is not None:
            return pd.DataFrame([self._rows[record_id]]), record_id
        values = {
            name: str((fields or {}).get(name, "")).strip() for name in RECORD_FIELDS
        }
        return pd.DataFrame([{"record_id": "custom", "npi": "", **values}]), "custom"

    def review(
        self,
        record_id: str | None = None,
        fields: Mapping[str, str] | None = None,
        *,
        ask: bool = False,
    ) -> dict[str, Any]:
        """
        Explain one record: the rule outcome, the candidates, the request, the answer.

        The model is asked only if ``ask`` is set, the rules left the record
        borderline, and a connection with budget exists; otherwise ``skipped`` says
        why not and ``verdict`` stays ``None``. Nothing is invented in its place.
        """
        frame, rid = self._frame(record_id, fields)
        npi, score, margin = prediction_lookup(self._parts.ensemble.predict(frame))[rid]
        status = self._status_of(npi, score, margin)
        row = prepare(frame)[0]
        found = top_across(self._parts.sources, frame, self.settings.candidates)[rid]
        options: list[tuple[str, Row]] = [(n, r) for n, _, r in found]
        request = build_request(self.settings, row, options) if options else None
        out: dict[str, Any] = {
            "record": {"id": rid, "text": request.record_text if request else ""},
            "base": {
                "npi": npi,
                "score": round(score, 4),
                "margin": round(margin, 4),
                "status": status,
            },
            "borderline": status == "borderline",
            "why": self._why(status, npi, score, margin),
            "candidates": [
                {
                    "number": i + 1,
                    "npi": n,
                    "score": round(s, 4),
                    "text": request.candidate_texts[i] if request else "",
                }
                for i, (n, s, _) in enumerate(found)
            ],
            "request": _request_dict(request),
            "asked": False,
            "skipped": "",
            "verdict": None,
            "final": {
                "npi": npi if status == "accepted" else "",
                "score": round(score, 4),
                "margin": round(margin, 4),
                "accepted": status == "accepted",
            },
            "answer": None,
            "budget": self.status()["budget"],
        }
        if ask:
            self._ask(out, request, row, options)
        if record_id is not None:
            truth, case = self._answers.get(rid, ("", ""))
            out["answer"] = {
                "true_npi": truth,
                "case_type": case,
                "base_correct": bool(npi) and npi == truth,
                "final_correct": bool(out["final"]["npi"])
                and out["final"]["npi"] == truth,
            }
        return out

    def _why(self, status: str, npi: str, score: float, margin: float) -> str:
        """One plain sentence on why the rules did or did not settle the record."""
        if status == "accepted":
            return (
                f"The rules were sure enough: match strength {score:.2f} is at least "
                f"{self.threshold:.2f} and the lead {margin:.2f} is at least "
                f"{self.min_margin:.2f}. The model is never asked about these."
            )
        if status == "borderline":
            parts: list[str] = []
            if score < self.threshold:
                parts.append(
                    f"match strength {score:.2f} is below the bar of "
                    f"{self.threshold:.2f}"
                )
            if margin < self.min_margin:
                parts.append(
                    f"the lead over the next candidate, {margin:.2f}, is below "
                    f"{self.min_margin:.2f}"
                )
            return (
                "There is a plausible provider but the rules will not commit: "
                + " and ".join(parts)
                + ". These are the records the model is asked about."
            )
        return (
            f"No candidate scores even {self.settings.min_score:.2f}"
            if not npi or score < self.settings.min_score
            else "Held."
        ) + ", so the record is left blank without spending a request."

    def _ask(
        self,
        out: dict[str, Any],
        request: Request | None,
        row: Row,
        options: list[tuple[str, Row]],
    ) -> None:
        """Send one request if allowed, and fill in ``verdict`` and ``final``."""
        if not out["borderline"] or request is None:
            out["skipped"] = (
                "The application only asks the model about borderline records, "
                "so this one is not sent."
            )
            return
        if self.client is None:
            out["skipped"] = self._not_connected()
            return
        try:
            verdict = judge(self.client, self.settings, row, options)
        except BudgetExceededError as exc:
            out["skipped"] = f"The request budget is used up: {exc}"
            out["budget"] = self.status()["budget"]
            return
        out["asked"] = True
        out["budget"] = self.status()["budget"]
        out["verdict"] = {
            "choice": verdict.choice,
            "confidence": verdict.confidence,
            "reason": verdict.reason,
            "error": verdict.error,
        }
        margin = 1.0 if verdict.npi else 0.0
        out["final"] = {
            "npi": verdict.npi,
            "score": verdict.score,
            "margin": margin,
            "accepted": bool(verdict.npi)
            and verdict.score >= self.threshold
            and margin >= self.min_margin,
        }

    def _not_connected(self) -> str:
        """The sentence shown when a model request cannot be made."""
        return "Not connected to Azure OpenAI" + (
            f": {self.problem}" if self.problem else "."
        )

    def rules_table(self) -> list[dict[str, Any]]:
        """
        How each approach that needs no model does on the test records.

        Same decision rule as the command line: a prediction counts only if its score
        and lead clear the bars, and every rate is a share of all test records.
        """
        tests = pd.DataFrame(list(self._rows.values()))
        ids: list[Any] = tests["record_id"].tolist()
        rows: list[dict[str, Any]] = []
        for name in RULE_APPROACHES:
            matcher = build_matcher(name, self.pool, self.registry)
            decided = decide(matcher.predict(tests), self.threshold, self.min_margin)
            given: list[Any] = decided["decided_npi"].tolist()
            answered = [(str(i), str(n)) for i, n in zip(ids, given, strict=True) if n]
            right = sum(
                1 for i, n in answered if self._answers.get(i, ("", ""))[0] == n
            )
            total = len(ids)
            rows.append(
                {
                    "approach": name,
                    "records": total,
                    "coverage": len(answered) / total,
                    "correct_rate": right / total,
                    "wrong_rate": (len(answered) - right) / total,
                }
            )
        return rows

    def snapshot(self) -> dict[str, Any]:
        """
        Every record and its request, for a page that has no server behind it.

        Holds no model answers: those exist only when a real connection made them. The
        instructions are stored once, since every request starts with the same text.
        """
        reviews: dict[str, Any] = {}
        for record in self.records():
            review = self.review(record_id=record["id"])
            request = review["request"]
            if request is not None:
                request = {k: v for k, v in request.items() if k != "system"}
            reviews[record["id"]] = {**review, "request": request, "budget": None}
        status = self.status()
        status.update(connected=False, azure=None, budget=None, problem="")
        return {
            "status": status,
            "system": self.settings.prompt,
            "records": self.records(),
            "reviews": reviews,
            "rules": self.rules_table(),
        }

    # -- meaning search -----------------------------------------------------------

    def _matcher(self, client: BudgetedClient) -> EmbeddingMatcher:
        """
        Embed the reference rows once (one request per batch) and keep them.

        The server answers each page request on its own thread, so the lock stops two
        simultaneous first requests from both paying for the same embeddings.
        """
        with self._meaning_lock:
            if self._meaning is None:
                reference = [
                    r for r in prepare(registry_reference(self.registry)) if r["npi"]
                ]
                reference += [r for r in prepare(self.pool) if is_valid_npi(r["npi"])]
                self._reference_rows = len(reference)
                self._meaning = EmbeddingMatcher(reference, client)
            return self._meaning

    def meaning(
        self, record_id: str | None = None, fields: Mapping[str, str] | None = None
    ) -> dict[str, Any]:
        """
        Find the providers whose text is closest in meaning to the record.

        The first call embeds every reference row, which takes a request per batch of
        256 rows and is then kept for the rest of the session.
        """
        frame, rid = self._frame(record_id, fields)
        row = prepare(frame)[0]
        out: dict[str, Any] = {
            "query_text": row_text(row),
            "candidates": [],
            "reference_rows": self._reference_rows,
            "skipped": "",
            "budget": self.status()["budget"],
        }
        if self.client is None:
            out["skipped"] = self._not_connected()
            return out
        try:
            found = self._matcher(self.client).top_candidates(frame, _MEANING_K)[rid]
        except BudgetExceededError as exc:
            out["skipped"] = f"The request budget is used up: {exc}"
            return out
        out["reference_rows"] = self._reference_rows
        out["budget"] = self.status()["budget"]
        out["candidates"] = [
            {
                "npi": npi,
                "similarity": round(similarity, 4),
                "text": row_text(match),
            }
            for npi, similarity, match in found
        ]
        if record_id is not None:
            out["answer"] = {"true_npi": self._answers.get(rid, ("", ""))[0]}
        return out


def _fields(value: Any) -> dict[str, str] | None:  # noqa: ANN401
    """The record fields in a request body, as text, or ``None`` if there are none."""
    if not isinstance(value, dict):
        return None
    return {str(k): str(v) for k, v in value.items()}  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]


def _request_dict(request: Request | None) -> dict[str, Any] | None:
    """The request as plain data for the page."""
    if request is None:
        return None
    return {
        "system": request.system,
        "user": request.user,
        "schema": request.schema,
        "record_text": request.record_text,
        "candidate_texts": list(request.candidate_texts),
    }


# -- the web server -----------------------------------------------------------------


def _local_host(header: str) -> bool:
    """True if a ``Host`` header names this computer (with or without a port)."""
    host = (
        header.split("]")[0] + "]" if header.startswith("[") else header.split(":")[0]
    )
    return host in _LOCAL_HOSTS


def _post(state: DemoState, path: str, body: dict[str, Any]) -> dict[str, Any] | None:
    """Run a POST endpoint, or return ``None`` if there is no such endpoint."""
    record, fields = body.get("record"), _fields(body.get("fields"))
    if path == "/api/review":
        return state.review(record, fields, ask=body.get("ask") is True)
    if path == "/api/meaning":
        return state.meaning(record, fields)
    if path == "/api/rules":
        return state.rule_data(record, fields)
    return None


class _Handler(BaseHTTPRequestHandler):
    """Answer the page's requests; see the module docstring for the rules."""

    state: DemoState
    root: Path

    def log_message(self, format: str, *args: Any) -> None:  # noqa: ANN401
        """Stay quiet; the terminal belongs to the person running the demo."""

    def _send(self, code: int, body: bytes, kind: str = _JSON) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, data: Any) -> None:  # noqa: ANN401
        self._send(code, json.dumps(data).encode())

    def _allowed(self) -> bool:
        """True if the request names this computer; otherwise answer 403."""
        if _local_host(self.headers.get("Host") or ""):
            return True
        self._json(403, {"error": "this server only answers to localhost"})
        return False

    def do_GET(self) -> None:
        """Serve the page and the read-only API."""
        if not self._allowed():
            return
        url = urlparse(self.path)
        if url.path == "/api/status":
            self._json(200, self.state.status())
        elif url.path == "/api/records":
            self._json(200, self.state.records())
        elif url.path == "/api/approaches":
            self._json(200, self.state.approaches())
        elif url.path in {"/api/review", "/api/rules"}:
            record = parse_qs(url.query).get("record", [""])[0]
            try:
                if url.path == "/api/rules":
                    self._json(200, self.state.rule_data(record))
                else:
                    self._json(200, self.state.review(record))
            except KeyError:
                self._json(404, {"error": "no such record"})
        elif url.path.startswith("/api/"):
            self._json(404, {"error": "no such endpoint"})
        else:
            self._static(url.path)

    def _static(self, path: str) -> None:
        """Serve a file from the site folder, and nothing outside it."""
        target = (self.root / (unquote(path).lstrip("/") or "index.html")).resolve()
        if not target.is_relative_to(self.root) or not target.is_file():
            self._json(404, {"error": "not found"})
            return
        kind = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        self._send(200, target.read_bytes(), kind)

    def do_POST(self) -> None:
        """The endpoints that can spend model requests."""
        # Read first: closing on an unread body resets the connection on Windows,
        # so the caller would never see why it was refused.
        body = self._body()
        if not self._allowed():
            return
        if self.headers.get("X-NPI-Demo") != "1":
            self._json(403, {"error": "missing X-NPI-Demo header"})
            return
        if body is None:
            self._json(400, {"error": "expected a JSON object"})
            return
        try:
            result = _post(self.state, urlparse(self.path).path, body)
        except KeyError:
            self._json(404, {"error": "no such record"})
        except Exception as exc:  # tell the page what went wrong and keep serving
            self._json(502, {"error": f"{type(exc).__name__}: {exc}"})
        else:
            if result is None:
                self._json(404, {"error": "no such endpoint"})
            else:
                self._json(200, result)

    def _body(self) -> dict[str, Any] | None:
        """The JSON object in the request body, or ``None`` if there is none."""
        try:
            length = int(self.headers.get("Content-Length") or 0)
            parsed: Any = (
                json.loads(self.rfile.read(length)) if 0 < length <= _MAX_BODY else None
            )
        except ValueError:
            return None
        if not isinstance(parsed, dict):
            return None
        return {str(k): v for k, v in parsed.items()}  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]


class _Server(ThreadingHTTPServer):
    """A server that does not hold the port after it stops."""

    allow_reuse_address = True
    address_family = socket.AF_INET


def make_server(
    state: DemoState, site: Path, port: int = 8765, host: str = "127.0.0.1"
) -> ThreadingHTTPServer:
    """Build (but do not start) the server for ``state``, serving ``site``."""

    class Bound(_Handler):
        """The handler wired to this demo's data and page folder."""

    Bound.state = state
    Bound.root = site.resolve()
    return _Server((host, port), Bound)


# -- starting the demo --------------------------------------------------------------


def build_state(
    data_dir: Path, env_file: Path, env: Mapping[str, str] | None = None
) -> DemoState:
    """
    Load the dataset and connect to Azure OpenAI if the settings allow.

    A missing or incomplete ``.env`` is not an error: the demo still opens, shows the
    real requests, and says what is missing in place of the answers.
    """
    data = load_data_dir(data_dir)
    tests = read_csv(data_dir / "no_npi_test.csv")
    settings = AdjudicatorSettings()
    client: BudgetedClient | None = None
    azure: AzureSettings | None = None
    problem = ""
    try:
        azure = load_settings(env, dotenv=env_file, need=("chat", "embedding"))
        settings = azure.adjudicator
        client = BudgetedClient(AzureClient(azure), azure.max_calls, azure.embed_batch)
    except SettingsError as exc:
        problem = str(exc)
    except ImportError as exc:
        problem = f"{exc} (install the Azure extras: pip install -e .[azure])"
    state = DemoState(
        data["npi_registry"],
        data["source_records"],
        tests,
        data["answer_key"],
        settings,
        client,
    )
    state.azure = azure if client is not None else None
    state.problem = problem
    return state


def _run(server: ThreadingHTTPServer) -> None:  # pragma: no cover - blocks forever
    """Serve until the person presses Ctrl+C."""
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()


def main(
    argv: Sequence[str] | None = None, env: Mapping[str, str] | None = None
) -> None:
    """Start the demo, or with ``--export-snapshot`` write the offline data and exit."""
    parser = argparse.ArgumentParser(
        prog="npifinder-demo", description="Local demo of the Azure OpenAI approaches."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument(
        "--site",
        type=Path,
        default=Path("docs/npi_finder_end_to_end"),
        help="folder holding the demo page",
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument(
        "--export-snapshot",
        type=Path,
        help="write the offline data for the page to this .js file and exit",
    )
    args = parser.parse_args(argv)
    state = build_state(
        args.data_dir, args.env_file, os.environ if env is None else env
    )
    if args.export_snapshot:
        args.export_snapshot.write_text(
            "window.AZURE_DEMO_SNAPSHOT = " + json.dumps(state.snapshot()) + ";\n",
            encoding="utf-8",
        )
        return
    server = make_server(state, args.site, args.port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"NPI finder Azure OpenAI demo: {url}  (Ctrl+C to stop)")
    print(
        "connected to Azure OpenAI"
        if state.client
        else f"not connected ({state.problem}); showing requests only"
    )
    if not args.no_browser:  # pragma: no cover - opens a window
        webbrowser.open(url)
    _run(server)  # pragma: no cover
