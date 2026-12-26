# Fabric Web App Implementation Plan

> **Status, December 27, 2026: carried out.** The web app is deployed. The text below is
> the plan as written; its checkboxes were never ticked. Current state and setup:
> [fabric/README.md](../../../fabric/README.md).

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A web app hosted in Fabric where a user can search providers, decide review items and upload new source records, running the existing end-to-end pipeline on data held in Fabric.

**Architecture:** A Fabric App (React, built with the Rayfin CLI) reads and writes one Fabric SQL database, `appserving`. A notebook reads the app's uploads and decisions from that database, runs `npifinder` over run folders in the lakehouse, saves Silver tables and publishes the results back. A small server function in the app starts the notebook.

**Tech Stack:** Python 3.10+, pandas, Fabric Lakehouse, Spark notebook, SQL database in Fabric, Fabric Apps (preview), TypeScript, React, Vite, Vitest.

**Spec:** Request of 23 Dec 2026: "move the end-to-end prototype to Fabric. It includes data search, review, and data upload. It should have the data hosted in Fabric and a simple web interface to use." Builds on `2026-12-22-fabric-perspecta-demo.md`.

## Read first

- **Trial expiry.** The Fabric capacity is a trial. I estimate it ends around 1 January 2027, but I have not confirmed the date. Task 0 checks it. Fabric Apps needs trial or paid capacity for server functions.
- **Admin setting.** Fabric Apps is in preview and a Fabric administrator may need to turn it on for the tenant. Task 0 checks it before anything is built.
- **Preview software.** Microsoft says preview features are not meant for production. This is a demo interface, not Perspecta's production design.

## Interface choice

| Option | Hosted in Fabric | Upload screen | Risk | Verdict |
| --- | --- | --- | --- | --- |
| Fabric App (React, `rayfin up`) | Yes | Yes | Preview; admin setting | **Recommended** |
| Power BI report with write-back (translytical task flows and User Data Functions) | Yes | Poor | Needs Power BI Desktop; upload would be a manual file drop into the lakehouse | Fallback if Task 0 fails |
| Python web app run on a laptop | Data only | Yes | Not hosted; does not meet the request | Not proposed |

Tasks 1 to 6 are the same for both of the first two options. Only Tasks 7 to 9 change.

## How it works

```
Browser ──> Fabric App ──> appserving (SQL database) <──┐
              │ upload rows, decisions, job             │ publish
              └─ start_job() ──> notebook 05_app_job ───┘
                                   │ reads uploads and decisions
                                   └─> lakehouse: Files/app/runs/<job>, Silver tables
```

A decision or upload shows in search after the job finishes, not at once. Starting a Spark session takes a while; Task 0 records how long.

## Global Constraints

- Synthetic records and public NPPES only. No Perspecta data.
- No secrets in the repo. Do not read `.env`. The app holds no keys.
- No lint or type warnings. `python scripts/check.py` passes (coverage at least 95%), `complexipy src` passes, `python -m mypy .` passes on Windows. In `fabric/app`, `npm run build` and `npm test` pass with no warnings.
- TDD: failing test first.
- Python `>=3.10`. No new runtime dependency in `npifinder`.
- App data lives under `Files/app/`. The existing `Files/demo/` folders and notebooks 01 to 04 are not changed.
- App dataset: at most about 10,000 records (`slice --providers 1000 --records 10`). Upload limit: 1,000 rows.
- Matching runs without a model unless the user turns it on in the notebook copy in Fabric. The key is never committed.
- Commits are yours to run. Each task ends with a one-line message, no co-author. Work on a branch (`fabric-web-app`), not `main`.

## Review Focus

1. A CSV saved by Excel: byte-order mark, NPI in scientific notation, ZIP with its leading zero lost. Bad rows are rejected with a reason; good rows go in (Task 5).
2. One bad stored decision (unknown record, NPI not in NPPES). `npifinder` raises on it, which would fail every later job. The job marks it and carries on (Task 5).
3. A job that fails part way. Search keeps showing the previous results and the next job starts from the last good run (Task 6).
4. Two people: two decisions on one item, or two jobs at once. The second is refused with a clear message (Tasks 4 and 8).
5. An upload with a future or badly written `source_date`. It would age every other fact, so it is rejected (Task 5).

## File structure

```
src/npifinder/canonical/match.py, survivorship.py, ids.py   fixes (Tasks 1-3)
src/npifinder/canonical/serving.py    run -> app tables, one pass per table; publish through a DB-API cursor
src/npifinder/canonical/appjob.py     check uploads and decisions; run one job
tests/canonical/test_serving.py, test_appjob.py
fabric/sql/serving.sql                app database schema and grants
fabric/notebooks/05_app_job.ipynb     imports and calls only
fabric/app/                           Fabric App (scaffolded by Rayfin)
docs/app_spike.md, docs/demo_runbook.md
```

---

### Task 0: Gates and spike (no product code)

**Files:** Create `docs/app_spike.md`; `fabric/app/` scaffold.

Do these in order. Stop at the first failure and use the fallback column.

| # | Check | Passes when | If it fails |
| --- | --- | --- | --- |
| 1 | Trial end date (Fabric account menu) | Date recorded, and enough days remain | Get paid capacity. Meanwhile do the laptop-only work: Tasks 1 to 3 and 5, and Task 4 except Step 5 |
| 2 | Workspace `perspecta-demo-dev` > New item | "App" item can be created | Ask the Fabric admin to enable Fabric Apps (preview). If refused, use the Power BI fallback |
| 3 | `node --version` on the laptop | 20 or later | Install Node LTS |
| 4 | Create SQL database `appserving`; from a notebook cell, connect with an Entra token and insert and read one row | Row returned; driver and token call recorded | Try `pyodbc`, then `mssql-python` in `npifinder-env` |
| 5 | `npm create @microsoft/rayfin@latest`, add a `fabric-sqldatabase` connector to `appserving` with `--auth delegated`, deploy with `npx rayfin up` | Deployed page reads the row after Fabric sign-in | Use application authentication and note that the reviewer name is supplied by the app |
| 6 | Insert from the app into a table with `DEFAULT SUSER_SNAME()` | Column holds the signed-in user | Same as above |
| 7 | App function with `AudienceType.Fabric` calls `POST /v1/workspaces/{ws}/items/{notebook}/jobs/RunNotebook/instances` | Notebook run appears in the monitor; time to finish recorded | Schedule the notebook every few minutes; the app shows "queued" until then |
| 8 | Connector filter for "name contains" on 10,000 rows | Returns matching rows | Exact-match and prefix filters only |

- [ ] **Step 1:** Run checks 1 to 3 and record results in `docs/app_spike.md`.
- [ ] **Step 2:** Run checks 4 to 8 and record the exact commands, driver, filter syntax and timings. Tasks 6 to 9 use these.
- [ ] **Step 3:** Commit: `record fabric app spike results`

---

### Task 1: A deactivated NPI never goes straight in

**Files:** Modify `src/npifinder/canonical/match.py`; test `tests/canonical/test_match.py`.

A reviewer choosing a deactivated NPI is refused by the app's checks (Task 5). The notebook 04 path is unchanged.

**Interfaces:** `match_records` keeps its signature. A match on a deactivated NPI now returns `outcome="needs_review"`, `reason="the matched NPI is deactivated"`, the NPI in `candidates`, and empty `npi`.

- [ ] **Step 1:** Write failing tests `test_rule_match_to_deactivated_npi_goes_to_review` and `test_model_match_to_deactivated_npi_goes_to_review` (scripted client). Build the registry row with `status="deactivated"` and assert the three values above.
- [ ] **Step 2:** `pytest tests/canonical/test_match.py -k deactivated -v`. Expected: both FAIL with outcome `match`.
- [ ] **Step 3:** In `_Matcher`, hold the set of deactivated NPIs and turn any matched row that names one into the review row. One place covers both the rule and model paths.
- [ ] **Step 4:** Run `python scripts/check.py`. Expected: PASS. If a measured accuracy figure moves, note the old and new figures in the runbook; do not lower a threshold to hide it.
- [ ] **Step 5:** Commit: `send matches on deactivated NPIs to review`

---

### Task 2: A suite typed into the address line does not make a second location

**Files:** Modify `src/npifinder/canonical/ids.py`, `survivorship.py`; test `tests/canonical/test_survivorship.py`, `test_ids.py`.

**Interfaces:** Produces `street_without_unit(address: str) -> str` in `ids.py`: a trailing `ste`, `suite`, `unit`, `apt` or `#` and its number removed from the raw text, then `norm_street` (which would otherwise drop the `#`). The "number" must hold a digit or be a single letter. Used by `location_id` and `_places`.

- [ ] **Step 1:** Write failing tests: `location_id("12 Oak St Ste 200", ...) == location_id("12 Oak St", ...)`; `street_without_unit("100 Suite Dr") == "100 suite dr"` (a street named Suite stays); one provider with both spellings yields one `location` row.
- [ ] **Step 2:** `pytest tests/canonical -k "unit or suite" -v`. Expected: FAIL.
- [ ] **Step 3:** Implement the function and use it in both places.
- [ ] **Step 4:** `python scripts/check.py`. Expected: PASS.
- [ ] **Step 5:** Commit: `ignore suite text when identifying a location`

Location IDs change for affected addresses, so the app starts from a fresh run.

---

### Task 3: Names in Gold come from NPPES when there is an NPI

**Files:** Modify `src/npifinder/canonical/survivorship.py`, `pipeline.py`, `incremental.py`; test `tests/canonical/test_survivorship.py`.

**Interfaces:** `survive(..., registry_names: Mapping[str, Row] | None = None)`, keyed by NPI, with `first_name` and `last_name`. `build` in `pipeline.py` gains a `registry` argument and fills it. The lineage row for these fields has `source_system="nppes"`.

Rules:

- For a provider with an NPI, a non-empty NPPES name replaces the source and verified-feed names.
- A name a reviewer verified still wins over NPPES, and a retired NPPES name is not used.
- The NPPES claim takes the latest source date among that field's own claims, not `as_of`. Dating it `as_of` would make an incremental run differ from a full run.
- `run_incremental` also rebuilds a provider whose NPPES name differs from the one in the last lineage.

- [ ] **Step 1:** Write failing tests: a source spells the last name wrong and its record matches an NPI, so `provider.last_name` equals the NPPES spelling and lineage says `nppes`; a provider without an NPI keeps the source name; a reviewer-verified name beats NPPES; an incremental run with a changed NPPES name equals a full run.
- [ ] **Step 2:** `pytest tests/canonical/test_survivorship.py -k nppes -v`. Expected: FAIL.
- [ ] **Step 3:** Implement the rules above.
- [ ] **Step 4:** `python scripts/check.py`. Expected: PASS, including the incremental-equals-full test.
- [ ] **Step 5:** Commit: `take provider names from NPPES when an NPI is known`

---

### Task 4: App database and publishing

**Files:** Create `fabric/sql/serving.sql`, `src/npifinder/canonical/serving.py`; test `tests/canonical/test_serving.py`.

**Interfaces:**
- `serving_tables(run: Run) -> dict[str, pd.DataFrame]` with keys:
  - `provider_site`: `SEARCH_COLUMNS` plus `location_id`, every active site (no 50-row limit). `search_providers` and this table share one helper in `lake.py`.
  - `fact`: `provider_id`, `fact_no`, `site` (the practice address a site fact belongs to, else empty), then `DETAIL_COLUMNS`.
  - `review_item`: `item_id` (record id), `name`, `address`, `city`, `state`, `phone`, `specialty`, `source_system`, `reason`, `candidates` (JSON list of `{npi, name, address, deactivated}`).
- `publish(cursor: Cursor, tables: Mapping[str, pd.DataFrame]) -> None`, where `Cursor` is a Protocol with `execute` and `executemany` and `?` parameters. It deletes and inserts; the caller owns the transaction.

Tables in `serving.sql`, schema `app`: the three above, plus

| Table | Key and rules |
| --- | --- |
| `decision` | `item_id` primary key; `kind`, `decision`, `chosen_id`, `note`; `reviewer` default `SUSER_SNAME()`; `decided_at` default `SYSUTCDATETIME()`; `error` written by the job |
| `upload` | `upload_id` primary key; `file_name`, `row_count`, `created_by`, `created_at`; `job_id` written by the job that processed it |
| `upload_row` | `(upload_id, row_no)` primary key; `payload` `NVARCHAR(4000)` JSON of one record; `error` written by the job |
| `job` | `job_id` primary key; `kind` (`seed`, `refresh`), `status` (`queued`, `running`, `done`, `failed`), `message`, `created_at`, `finished_at`; unique filtered index allows only one `queued` or `running` row |

`job_id` and `upload_id` are GUIDs made by the client. The last good run is the `done` job with the latest `finished_at`.

Grants for app users: `SELECT` on all; `INSERT` only on `decision`, `upload`, `upload_row`, `job`. No `UPDATE` or `DELETE`.

- [ ] **Step 1:** Write failing tests using `sqlite3` as the cursor: publishing a small run gives one `provider_site` row per active site; publishing twice does not duplicate rows; `review_item` holds exactly the `needs_review` records, each candidate with its NPPES name; a failing insert followed by rollback leaves the earlier rows.
- [ ] **Step 2:** `pytest tests/canonical/test_serving.py -v`. Expected: FAIL, module not found.
- [ ] **Step 3:** Implement `serving.py` and `serving.sql`. Table and column names are fixed constants; values are always parameters.
- [ ] **Step 4:** `python scripts/check.py`. Expected: PASS.
- [ ] **Step 5:** Run `serving.sql` in the `appserving` query editor. Expected: seven tables; a second open job insert fails.
- [ ] **Step 6:** Commit: `add app database schema and publishing`

---

### Task 5: Check uploads and decisions

**Files:** Create `src/npifinder/canonical/appjob.py`; test `tests/canonical/test_appjob.py`.

**Interfaces:**
- `check_upload(rows: list[Row], *, today: date) -> tuple[pd.DataFrame, list[tuple[int, str]]]`: accepted rows with `RECORD_COLUMNS`, and `(row_no, reason)` for the rest.
- `check_decisions(rows: list[Row], run: Run) -> tuple[pd.DataFrame, list[tuple[str, str]]]`: usable rows with `DECISION_COLUMNS`, and `(item_id, reason)`.

Upload rules: `record_id`, `source_system`, `last_name`, `address`, `city`, `state`, `source_date` required; `source_date` is `YYYY-MM-DD` and not after `today`; `npi` is blank or 10 digits; `zip` is blank, 5 or 9 digits; `state` is 2 letters; a repeated `record_id` in one file rejects the later row.

Stored decisions reach `run_folder` with exactly `DECISION_COLUMNS` in that order and `decided_at` as `YYYY-MM-DDTHH:MM:SS+00:00`, the same every run.

Decision rules: `validate_decision` passes; a `match` record exists in the run; the chosen NPI is not deactivated.

- [ ] **Step 1:** Write failing tests, one per rule, including a header starting with a byte-order mark, `npi="1.23457E+09"`, `zip="2134"`, a `source_date` one day after `today`, a decision for an unknown record and a deactivated chosen NPI. Assert the rejected item and that the others are accepted.
- [ ] **Step 2:** `pytest tests/canonical/test_appjob.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement both functions.
- [ ] **Step 4:** `python scripts/check.py`. Expected: PASS.
- [ ] **Step 5:** Commit: `validate app uploads and decisions`

---

### Task 6: Run one job, and the notebook

**Files:** Modify `appjob.py`, `test_appjob.py`; create `fabric/notebooks/05_app_job.ipynb`.

**Interfaces:**
- `run_next_job(connection: Connection, root: Path, *, client: LLMClient | None = None, settings: AdjudicatorSettings | None = None, today: date | None = None) -> Run | None`. `Connection` is a DB-API Protocol (`cursor`, `commit`, `rollback`). `root` is `Files/app`. Returns `None` when no job is queued.
- Consumes `run_folder`, `serving_tables`, `publish`, `check_upload`, `check_decisions`.

Order:

1. Claim the job (`queued` to `running` in one `UPDATE`).
2. Find the last good run: `runs/<job_id>` of the newest `done` job. A `seed` job does a full run and needs none. A `refresh` job with none fails with "run a seed job first", because `run_folder` ignores a delta without a previous run.
3. Read every decision, and every upload that no job has processed and that holds `row_count` rows (a half-sent upload is left out). When two uploads hold the same `record_id`, the newer wins.
4. Write `decisions.csv` and `delta.csv` into `runs/<job_id>/` and call `run_folder(root/"data", root/"runs"/job_id, previous=..., delta=..., decisions=...)`.
5. In one transaction: publish, set `upload.job_id`, write the `error` columns, mark the job `done`. That commit is what makes this run the last good one.

On any error: roll back, mark the job `failed` with the message, re-raise.

- [ ] **Step 1:** Write failing tests with `sqlite3` and a small slice in `tmp_path`: seed publishes rows; an upload of one new record appears in `provider_site`; a match decision removes the item from `review_item`; a run that raises leaves the tables unchanged, the upload unprocessed and the job `failed`; a `refresh` with no earlier run fails; a half-sent upload is left out; a rejected row and a bad decision get `error` set while the job still finishes.
- [ ] **Step 2:** `pytest tests/canonical/test_appjob.py -k job -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `run_next_job`.
- [ ] **Step 4:** `python scripts/check.py` and `complexipy src`. Expected: PASS.
- [ ] **Step 5:** Build the wheel (`python -m build`), bump the version, and publish it to `npifinder-env`.
- [ ] **Step 6:** Create the notebook: connect (as recorded in Task 0), call `run_next_job`, then `lake.save_tables(spark, lake.silver_tables(run), "app_silver", append={"history", "run_log"})` if a run came back. Set notebook concurrency to one.
- [ ] **Step 7:** Upload the app slice to `Files/app/data`, insert a `seed` job, run the notebook. Expected: job `done`, `SELECT COUNT(*) FROM app.provider_site` above zero.
- [ ] **Step 8:** Commit: `add app job runner and notebook`

---

### Task 7: App with search and provider detail

**Files:** `fabric/app/` (Rayfin scaffold, connector entities for `app.*`, `packages/frontend/src/Search.tsx`, `Provider.tsx`).

**Interfaces:** Connector name `serving`; entities `ProviderSite`, `Fact`, `ReviewItem`, `Decision`, `Upload`, `UploadRow`, `Job`, matching Task 4. `@role` allows `read` everywhere and `create` only on the last four. `Decision` create excludes `reviewer`, `decided_at`, `error`.

- [ ] **Step 1:** Write a failing Vitest test `buildFilter({name: "", state: "TX"})` returns only the state filter, and blank input returns no filter.
- [ ] **Step 2:** `npm test`. Expected: FAIL.
- [ ] **Step 3:** Implement `buildFilter(form: SearchForm): Filter | undefined` using the syntax recorded in Task 0, the search page (name, specialty, city, state, ZIP; 50 rows) and the detail page (each fact with source, date, confidence, band). Show "Synthetic data" in the header.
- [ ] **Step 4:** `npm test`, `npm run build`, `npx rayfin up`. Expected: searching `TX` on the deployed app returns rows; a row opens its facts.
- [ ] **Step 5:** Commit: `add provider search app`

---

### Task 8: Review screen and job start

**Files:** `packages/frontend/src/Review.tsx`, `JobStatus.tsx`, `packages/functions/src/function_app.ts`.

**Interfaces:** App function `start_job(): string` starts the notebook using workspace and notebook IDs from app settings and returns "started". It takes no input from the browser. `queueJob()` creates a `refresh` job and calls `start_job`; if a job is already `queued`, it only calls `start_job`; if one is `running`, it says the change waits for the next run. Every job picks up all pending uploads and decisions, so nothing is lost.

- [ ] **Step 1:** Write failing Vitest tests: `decisionFor(item, choice)` returns `match` with the NPI or `new_provider` with an empty `chosen_id`; a duplicate-key error maps to "Someone already decided this item".
- [ ] **Step 2:** `npm test`. Expected: FAIL.
- [ ] **Step 3:** Build the queue page: the record beside its candidates, a choice per candidate (deactivated ones disabled), "new provider", a note, and an **Apply decisions** button that calls `queueJob()`. `JobStatus` polls every 10 seconds and shows `queued`, `running`, `done` or `failed` with the message.
- [ ] **Step 4:** Deploy. Expected: decide one item, apply, wait for `done`; the item leaves the queue and search shows the NPI. Deciding the same item from a second browser before applying shows the duplicate message.
- [ ] **Step 5:** Commit: `add review screen`

---

### Task 9: Upload screen

**Files:** `packages/frontend/src/Upload.tsx`, `csv.ts`, `csv.test.ts`.

**Interfaces:** `parseRecords(text: string): {rows: Record<string,string>[]; error?: string}`. The header must hold exactly the `RECORD_COLUMNS` names; at most 1,000 rows; strips a byte-order mark; handles quoted commas.

- [ ] **Step 1:** Write failing tests for a good file, a missing column, 1,001 rows, a byte-order mark and a quoted comma.
- [ ] **Step 2:** `npm test`. Expected: FAIL.
- [ ] **Step 3:** Build the page: choose file, preview 20 rows, template download, upload (one `upload`, one `upload_row` per row, with progress), then `queueJob()`. After `done`, list rows with `error`. If a create fails, stop and queue no job.
- [ ] **Step 4:** Deploy and upload a file of five records: three new, one replacing a record, one with a future date. Expected: four accepted, one listed with its reason, the new ones searchable or in review.
- [ ] **Step 5:** Commit: `add upload screen`

---

### Task 10: Rehearsal and runbook

**Files:** Modify `docs/demo_runbook.md`, `fabric/README.md`.

- [ ] **Step 1:** Rehearse on the deployed app: search, open a provider, upload, review, apply, search again. Record the time of each step.
- [ ] **Step 2:** Share the app with a second user (Run and interact permission and database access) and repeat search and review.
- [ ] **Step 3:** Write into the runbook: the steps, how to close a stuck job (`UPDATE app.job SET status='failed' WHERE status IN ('queued','running')`, run by the owner), how to unblock an upload that makes every job fail (the owner sets its `job_id` to `skipped`), how to reset (empty `app.*`, delete `Files/app/runs`, insert a `seed` job), and the limits below.
- [ ] **Step 4:** Commit: `document the fabric app demo`

## Limits to say out loud

- Accuracy shown is on synthetic data and predicts nothing about Perspecta's data.
- Without the model, doubtful records go to the reviewer instead of the AI step. Turn the model on in the Fabric notebook to show it.
- One job at a time; results appear after the job finishes.
- A match decision stays with its record ID, even if a later upload changes that record, and the app cannot reverse it.
- Sized for thousands of records, not millions.
- No row-level or column-level security, QA or production workspace, or deployment pipeline.
- Fact verification (verify or retire a value) stays in notebook 04; the app handles match decisions only.

## Cut-down order if time runs short

Tasks 0, 4, 5, 6 and 7 give a hosted search app over Fabric data. Then 8, then 9. Tasks 1 to 3 should still go in before anyone outside the team sees results.
