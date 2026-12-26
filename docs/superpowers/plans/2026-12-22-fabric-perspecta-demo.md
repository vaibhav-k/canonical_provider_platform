# Fabric Perspecta Demo Implementation Plan

> **Status, December 27, 2026: partly carried out.** Built: the `npifinder.canonical`
> package, the lakehouse, notebooks, the SQL database and a web app for search, review
> and upload. Not built: pipelines, the Gold warehouse and dbt models, the Power BI
> report, and the qa and prod workspaces. The text below is the plan as written; its
> checkboxes were never ticked. Current state:
> [demo_runbook.md](../../demo_runbook.md).

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A working Fabric demo of the SOW's source-to-search path, with search, review and update, on synthetic records over public NPPES providers.

**Architecture:** All matching and survivorship logic lives in a new tested package, `npifinder.canonical`, that runs on a laptop with no Azure. Fabric wraps it: Lakehouse (Bronze, Silver) and notebooks, a Warehouse Gold layer built by dbt, a Fabric SQL database for serving and review, User Data Functions and a Power BI report for search and write-back.

**Tech Stack:** Python 3.10+, pandas, rapidfuzz, scikit-learn, Azure OpenAI; Fabric Lakehouse, Notebooks, Pipelines, Warehouse, dbt job, SQL database, User Data Functions, Power BI (DirectQuery).

**Spec:** SOW No. 1, Optimus Information Inc. and Perspecta LLC, Nov 24, 2026 (not in the repo; keep it that way).

## The demo story

Each build phase exists to make one of these steps possible.

1. Run the pipeline on the three-state slice. Show run log, reconciliation and accuracy against the baseline.
2. Search the directory. Open a provider: locations, phone, hours, specialty, accepting new patients, each with source, date, confidence and band.
3. Reviewer decides a needs-review match and verifies an unconfirmed fact.
4. Load a two-week refresh and run incremental mode.
5. Search again: the decision and the new data show, and provider and location IDs are unchanged.
6. Change the adjudicator prompt, rerun the harness, redeploy.

| Step | Passes when | Time |
| --- | --- | --- |
| 1 | Run log shows; every record reconciles; accuracy is not below baseline | Recorded at first rehearsal |
| 2 | The chosen provider shows each value with source, date, confidence and band | Recorded at first rehearsal |
| 3 | Both decisions are saved with reviewer and note; a second decision is refused | Recorded at first rehearsal |
| 4 | The incremental run finishes and its run log row appears | Recorded at first rehearsal |
| 5 | Both decisions and the new data show; IDs from step 2 are unchanged | Recorded at first rehearsal |
| 6 | Harness figures print for old and new prompt; the new version is deployed | Recorded at first rehearsal |

## What the demo matches, and what it cannot

| SOW item | In the demo | Gap |
| --- | --- | --- |
| 600+ SQL sources | 600 simulated source systems; 3 loaded from a SQL database by pipeline, the rest from files | No real extraction constraints |
| About 250M records | About 510k in the slice (20,000 registry providers, 17,000 with about 30 records each) | Full-volume runtime and cost are not proven. Optional 11M timing run |
| Three adjacent states | TX (large), OK, AR (small), with the provider pull rule | Perspecta picks the real states |
| Medallion, canonical model, lineage, bands | Yes | Table counts far below the ~30 Silver / ~20 Gold planning baseline |
| ~50 dbt pipelines | One dbt project for Gold | Silver is Python notebooks, not dbt; no Perspecta macros |
| NPI validation | Against the NPPES file | Ownership conflicts inside the SOW (see Open questions) |
| Statistical matcher, disambiguation agent | Existing matchers plus Azure OpenAI adjudicator | Default matcher is rule-based; learned matchers are reported beside it |
| Review queue, basic screen, feedback | Fabric SQL database, User Data Functions, Power BI | Screen may not look like the one agreed in M1 |
| Provider Directory search, 1s P95 | Power BI search page; P95 timed on the SQL query | Perspecta's application is out of scope and not imitated |
| Dev, QA, Production | Three workspaces and a deployment pipeline | Git provider is GitHub unless an Azure DevOps org is supplied |
| Infrastructure as code | Fabric item definitions in Git | No Bicep or Terraform |
| OLS, CLS, RLS | One example of each | Real personas are unknown |
| Monitoring, rollback | Run log, drift alert, one rehearsed rollback | No production alert routing |
| Accuracy numbers | Measured on synthetic data | Say so on every screen that shows them. They predict nothing about Perspecta's data |

## Global Constraints

- Synthetic records and public NPPES only. No Perspecta data.
- No secrets in the repo. Keys live in Azure Key Vault. Do not read `.env`.
- No lint or type warnings. `python scripts/check.py` passes (coverage at least 95%), `complexipy src` passes, and `python -m mypy .` passes on Windows.
- TDD: failing test first.
- Python `>=3.10`. No new runtime dependency in `npifinder`.
- Match threshold `0.85`, margin `0.03`, matcher `ensemble-vote` (the pool is about 30 records per provider).
- Azure OpenAI calls are capped with `NPIFINDER_MAX_LLM_CALLS`.
- Commits are yours to run. Each task ends at a commit point with a one-line message, no co-author.
- Data folders start with `data` so `.gitignore` covers them.
- Ruff also lints notebooks: keep notebook cells to imports and calls.

## Review Focus

1. A provider with a second location in another state. With a valid NPI it stays one provider (Task 4). Without one, the matchers cannot join it, because they never match across two named states; a same-name, same-phone case must go to review, not silently become a new provider (Task 5).
2. A record carrying another provider's valid NPI: it must not drag that provider's address or phone into Active (Tasks 3 and 4).
3. A rerun or incremental run that merges two provider IDs: the older ID survives and the change is written to history, never silently (Tasks 3 and 6).
4. Azure OpenAI unavailable or over the call cap: records go to review, the run finishes, the run log says how many (Task 5).
5. Two reviewers deciding the same item: the second gets a clear refusal, not a silent overwrite (Task 11).

## File structure

```
src/npifinder/canonical/   slice.py npicheck.py ids.py survivorship.py match.py
                           contracts.py incremental.py evaluate.py pipeline.py cli.py decisions.py
tests/canonical/           one test file per module
fabric/notebooks/          01_bronze  02_match  03_canonical  04_publish
fabric/dbt/                Gold models and tests
fabric/sql/                serving.sql  review.sql  security.sql
fabric/udf/function_app.py
fabric/report/             Power BI project (PBIP)
docs/demo_runbook.md
```

## Data contracts

All frames hold text columns unless stated, as the rest of the package does.

| Frame | Columns |
| --- | --- |
| records | `SOURCE_COLUMNS` + `hours, accepting_new_patients` |
| verified | records columns (`source_system` starts `verified_`) |
| feeds | `source_system, feed_group` (systems sharing an upstream feed share a group) |
| matches | `record_id, provider_id, npi_status, outcome, score, confidence, reason, method` |
| provider | `provider_id, npi, first_name, middle_name, last_name, suffix, credential, first_seen` |
| location | `location_id, address, city, state, zip` |
| provider_at_location | `provider_id, location_id, suite, phone, hours, accepting_new_patients, band` |
| specialty | `provider_id, specialty, band` |
| lineage | `entity_id, field, value, source_system, source_date, confidence, band` |
| history | `run_id, entity_id, change, old_value, new_value, reviewer, decided_at` (last two empty for pipeline changes; `change` is `new, changed, merged, historical, verified` or `unmapped`) |
| network_link | `provider_id, network` (synthetic: one network per source-system group) |
| bridge_record_provider, bridge_record_location | `record_id` + the ID |

`outcome` is one of `valid_npi, match, no_match, needs_review, clustered`. The two bridge tables are our reading of SOW 7.2, which does not name them.

Reviewer decisions. Any other pair raises `ValueError`.

| kind | decision | chosen_id | Effect |
| --- | --- | --- | --- |
| match | `match` | required, one of the candidates | Record joins that provider |
| match | `new_provider` (shown as "Not in NPPES") | empty | New provider ID |
| fact | `verify` | empty | Fact becomes verified data |
| fact | `retire` | empty | Fact becomes `historical` |

"Leave pending" saves nothing: the item stays in the queue. A note is saved only with a decision.

---

## Phase A: logic on the laptop (no Fabric needed)

### Task 1: Slice and demo data

**Files:** Create `canonical/slice.py`, `tests/canonical/test_slice.py`.

**Interfaces:**
- Consumes: `nppes.read_nppes(path, states=..., taxonomy_map=...)`, `synth.synthesize_stream` (writes to a directory; use a temporary one) with `synth.NoiseLevels(record_counts=(30,), record_weights=(1.0,))`.
- Produces: `build_slice(registry: pd.DataFrame, *, states: Sequence[str], neighbour_zips: Collection[str], providers: int = 20_000, records_per_provider: int = 30, seed: int = 0) -> Slice`, with `Slice.records, .verified, .holdout, .answer_key, .feeds, .taxonomy` (source specialty spelling to standard name); `write_slice(data: Slice, directory: Path) -> None`; `refresh(data: Slice, *, changed: float = 0.05, seed: int = 1) -> pd.DataFrame` (a two-week delta).

- [ ] **Step 1: Failing tests**
  - `test_provider_pull_rule_keeps_out_of_state_locations`: a provider with one TX and one LA record keeps both.
  - `test_no_npi_records_outside_states_need_a_neighbour_zip`
  - `test_missing_or_invalid_npi_share_is_about_31_percent`: between 0.29 and 0.33.
  - `test_verified_share_is_9_to_10_percent_and_holdout_is_not_in_it`
  - `test_some_providers_have_a_second_location`, `test_specialty_is_spelled_differently_across_systems`, `test_records_have_hours_and_accepting_flag`
  - `test_same_seed_same_slice`
- [ ] **Step 2:** `pytest tests/canonical/test_slice.py` fails on import.
- [ ] **Step 3:** Implement on top of the streaming synthesiser; add second locations, hours, accepting flag, verified records and holdout here, not in `synth.py`.
- [ ] **Step 4:** Tests pass; `python scripts/check.py` passes.
- [ ] **Commit point:** `add three-state demo slice generator`

### Task 2: NPI validation

**Files:** Create `canonical/npicheck.py`, `tests/canonical/test_npicheck.py`.

**Interfaces:** Consumes `npi.is_valid_npi`, `normalize.norm_name`, `normalize.canonical_first`. Produces `npi_status(records: pd.DataFrame, registry: pd.DataFrame) -> pd.Series` of `valid | invalid | missing`, indexed like `records`.

- [ ] **Step 1: Failing tests:** blank NPI is `missing`; bad check digit, not in registry, deactivated, and name disagreement are each `invalid`; a nickname or swapped first and last name of the same person is `valid`.
- [ ] **Step 2:** Run; fails.
- [ ] **Step 3:** Implement. Name agrees when the normalised last name matches and the first initial matches, in either order.
- [ ] **Step 4:** Passes. **Commit point:** `add NPI validation status`

### Task 3: Clustering and stable IDs

**Files:** Create `canonical/ids.py`, `tests/canonical/test_ids.py`.

**Interfaces:** Consumes `matchers.BlockIndex`, `scoring.pair_score_plus`, `normalize.prepare`. Produces `cluster_unmatched(records: pd.DataFrame, *, threshold: float = 0.85) -> dict[str, str]` (record_id to cluster key); `provider_id(npi: str) -> str`; `assign_ids(groups: dict[str, str], previous: dict[str, str], first_seen: dict[str, str]) -> tuple[dict[str, str], list[tuple[str, str]]]` (`first_seen`: provider_id to the date it was first issued) returning record_id to provider_id, and merged `(old, new)` pairs; `location_id(address: str, city: str, state: str, zip_code: str) -> str` (suite excluded).

- [ ] **Step 1: Failing tests:** two no-NPI records of one person cluster; namesakes with different suffix do not; rerun gives identical IDs; input order does not change IDs; adding records keeps existing IDs; a merge keeps the ID with the earlier `first_seen` (same date: the smaller ID) and reports the pair; `location_id` ignores suite and address case.
- [ ] **Step 2:** Run; fails.
- [ ] **Step 3:** Implement with union-find over blocked candidate pairs. A new ID hashes the NPI, or the smallest record_id of the cluster; an existing record keeps its previous ID.
- [ ] **Step 4:** Passes. **Commit point:** `add clustering and stable provider and location IDs`

### Task 4: Survivorship, bands and lineage

**Files:** Create `canonical/survivorship.py`, `tests/canonical/test_survivorship.py`.

**Interfaces:** Consumes Task 3 `location_id`. Produces `survive(records, matches, verified, feeds, previous_lineage: pd.DataFrame | None, as_of: date, bands: Bands = Bands()) -> Canonical` with `.provider, .location, .provider_at_location, .specialty, .lineage, .history, .network_link, .bridge_record_provider, .bridge_record_location`; `Bands(active: float = 0.7, unconfirmed: float = 0.4)`; `map_specialty(value: str, taxonomy: Mapping[str, str]) -> str` (source spelling to standard name; an unmapped value is kept and listed in `history`). `survive` also takes `taxonomy: Mapping[str, str]`.

Rules. Value choice orders by verified, then latest `source_date`, then number of independent feed groups, then the value itself in ascending order, so input order never decides. Confidence is the chosen value's share of the feed groups reporting that field, multiplied by `support / (support + absent)` (absent: a group with a newer record for this provider that does not list the location), and by `0.5` when the latest date is over 365 days before `as_of`; a verified value scores at least `0.95`. The constants are demo placeholders, tuned on the holdout in Task 7.

- [ ] **Step 1: Failing tests**, one per rule, plus: copies from one feed group count once; phone and hours stay with the location they came with; a second-state location stays on the same provider; one stray record with another provider's NPI does not make its address Active; a value seen last run and not now is kept as `historical`; a historical value re-sent with an old date does not become `active`; every lineage row has source, date and confidence; three spellings of one specialty become one; an unmapped specialty is kept and listed; shuffled input gives identical output, including on an exact tie.
- [ ] **Step 2:** Run; fails.
- [ ] **Step 3:** Implement the signature above.
- [ ] **Step 4:** Passes. **Commit point:** `add field survivorship, bands and lineage`

### Task 5: Matching stage and disambiguation

**Files:** Create `canonical/match.py`, `tests/canonical/test_match.py`.

**Interfaces:** Consumes Tasks 2 and 3, `matchers.ensemble_plus(registry, pool, votes=True)`, `matchers.top_across`, `adjudicate.judge(client, settings, record, options)`, `llm.BudgetedClient`. Produces `match_records(records, registry, *, client: LLMClient | None = None, settings: AdjudicatorSettings | None = None, previous: pd.DataFrame | None = None, threshold: float = 0.85, min_margin: float = 0.03, partition_by_state: bool = False) -> tuple[pd.DataFrame, list[tuple[str, str]]]` (matches, merged IDs).

Partitioning covers pairwise scoring only, each partition against the full pool. Clustering, the cross-state check and ID assignment run once on the combined result.

Outcomes: valid NPI gives `valid_npi`. Otherwise a confident matcher answer gives `match`. Borderline records go to the adjudicator: a pick scoring at or above the threshold gives `match`; "none" with high confidence gives `no_match`, then clustering; anything else gives `needs_review`. Records with no candidate are clustered (`clustered`), except that one with the same name and phone as a provider in another state is `needs_review`. Only `valid` records form the pool.

- [ ] **Step 1: Failing tests** with a fake `LLMClient`: one per outcome; `test_cross_state_same_name_and_phone_goes_to_review`; no client sends borderline records to `needs_review`; a client error or exhausted budget gives `needs_review` with a reason and the run completes; every input record has exactly one row; `test_partitioned_run_gives_the_same_matches_and_ids`.
- [ ] **Step 2:** Run; fails.
- [ ] **Step 3:** Implement. `needs_review` records get no `provider_id` until decided.
- [ ] **Step 4:** Passes. **Commit point:** `add matching stage with three-way disambiguation`

### Task 6: Pipeline, incremental mode, decisions, command line

**Files:** Create `canonical/contracts.py` (columns, required fields and allowed values for every frame), `canonical/pipeline.py`, `canonical/incremental.py`, `canonical/decisions.py`, `canonical/cli.py`, tests for each; modify `pyproject.toml` (script `npifinder-canonical`, version `0.6.0`).

**Interfaces:** Produces `run_full(inputs: Slice, *, registry, client, as_of) -> Run` (`Run.matches, .canonical, .exceptions, .summary, .as_of, .bands`); `run_incremental(previous: Run, delta: pd.DataFrame, *, inputs, registry, client, decisions: pd.DataFrame, as_of) -> Run`; `validate_decision(kind: str, decision: str, chosen_id: str, candidates: Sequence[str]) -> None`; `apply_decisions(run: Run, decisions: pd.DataFrame) -> Run`. Decision columns: `item_id, kind (match|fact), decision (match|new_provider|verify|retire), chosen_id, note, reviewer, decided_at`; the allowed pairs are in Data contracts.

`run_incremental` reuses `previous.bands` and earlier adjudicator answers for unchanged records. Besides providers in the delta or decisions, it re-scores any provider with a value that crossed the 365-day line between `previous.as_of` and `as_of`.

- [ ] **Step 1: Failing tests:** `match` assigns the record to the chosen provider; `new_provider` creates an ID; `verify` makes the fact verified data; `retire` makes it `historical`; invalid combinations raise `ValueError`; incremental touches only affected providers; `test_value_ageing_past_365_days_is_rescored_without_new_data`; a decision writes its reviewer and time to `history`; `test_frames_match_contracts` for full and incremental runs; incremental output equals a full run over the union given the same previous IDs, bands, `as_of` and a fake `LLMClient` (live model answers can vary, so equality is not claimed for them); reruns change no ID; decisions survive the next full run.
- [ ] **Step 2:** Run; fails.
- [ ] **Step 3:** Implement; `cli.py` offers `slice`, `run --data DIR --out DIR [--previous DIR] [--decisions CSV] [--llm] [--as-of DATE]`.
- [ ] **Step 4:** Passes. **Commit point:** `add canonical pipeline with incremental mode and feedback`

### Task 7: Evaluation and reconciliation

**Files:** Create `canonical/evaluate.py`, `tests/canonical/test_evaluate.py`.

**Interfaces:** Produces `baseline(records, verified) -> Canonical` (NPI plus location key, newest record wins); `field_accuracy(canonical, holdout) -> dict[str, float]` for location, phone, specialty, hours, accepting; `merge_errors(matches, answer_key) -> tuple[float, float]` (wrong-merge, missed-match on hidden-NPI records); `reconcile(records, run) -> pd.DataFrame` (`record_id, reason`); `report(run, inputs) -> dict[str, object]` adding review share, LLM calls per million records, run seconds, ID changes and `data_note` ("Measured on synthetic data").

- [ ] **Step 1: Failing tests** with hand-built frames for each figure; `test_every_record_is_in_a_bridge_or_in_exceptions`; `test_report_carries_the_synthetic_data_note`.
- [ ] **Step 2:** Run; fails.
- [ ] **Step 3:** Implement; write `evaluation.json`. Report `ensemble-vote` beside the learned approach `ml-distant` on the same hidden-NPI records (`ml-labelled` needs labelled pairs, which the streamed data leaves empty). Add `tune_bands(run, holdout) -> Bands`, tested on a hand-built case, so the cutoffs are chosen from the holdout as in the SOW.
- [ ] **Step 4:** Passes. Run slice, run and report on the real slice on the laptop. Gate: wrong merge at most 0.5%, missed match at most 5% (the SOW's proposed values), accuracy not below baseline. If a gate fails, stop and tell the user; do not tune the data to pass.
- [ ] **Commit point:** `add baseline, accuracy and reconciliation report`

---

## Phase B: Fabric

Fabric steps are verified by their output in the workspace, not by pytest. Anything testable stays in `src`.

### Task 8: Workspace, Bronze and matching notebooks

**Files:** Create `fabric/notebooks/01_bronze`, `02_match`, `03_canonical`; replace the two old notebooks in `docs/` (they install the 0.5.7 wheel).

- [ ] Create workspace `perspecta-demo-dev`, lakehouse `demo` with schemas `bronze` and `silver`, a Fabric environment holding the 0.6.0 wheel, and a SQL database `sources_sim` with three source tables.
- [ ] Check before building further: the capacity can run notebooks, warehouse, SQL database and User Data Functions, and a notebook can reach the Azure OpenAI endpoint with a key read by `notebookutils.credentials.getSecret`.
- [ ] Pipeline `ingest`: a control table lists sources; ForEach copies the three SQL sources to Bronze; a notebook loads the file sources, verified feed and registry.
- [ ] `02_match` and `03_canonical` call `run_full` or `run_incremental` and write Silver Delta tables.
- [ ] Before the first full run, time 1,000 to 5,000 records on Fabric with Azure OpenAI on: seconds per stage, model calls and throttled calls.
- [ ] Record matching records per second. My audit run gave 64 records per second against a 500k pool on a 2-core sandbox, so the first full run (about 155,000 records without a valid NPI) is roughly 40 minutes before any Azure OpenAI calls. If it is too slow, set `partition_by_state`; never partition the whole pipeline, which would split cross-state providers and their IDs.
- [ ] Verify: Bronze row count equals the slice record count; Silver matches and exceptions reconcile to it; counts equal the laptop run for the same seed with the adjudicator off.
- [ ] **Commit point:** `add Fabric bronze and silver notebooks`

### Task 9: Gold with dbt

**Files:** Create `fabric/dbt/` (models `dim_provider`, `dim_location`, `fact_provider_location`, `provider_specialty`, `lineage`, `history`, `network_link`, two bridges, `directory_search`).

- [ ] Warehouse `gold`; dbt models read Silver through the lakehouse SQL analytics endpoint.
- [ ] Tests: unique and not-null IDs; relationships; allowed values from `contracts.py` for `band`, `npi_status`, `outcome` and `change`; no canonical field without lineage.
- [ ] Run as a Fabric dbt job. Verify `dbt build` is green and row counts equal Silver. Script a SQL endpoint metadata refresh as a fixed step before dbt, so counts cannot lag.
- [ ] **Commit point:** `add Gold dbt models`

### Task 10: Serving database and search

**Files:** Create `fabric/sql/serving.sql`, `fabric/notebooks/04_publish`, `scripts/time_search.py`.

- [ ] SQL database `serving`: tables mirroring Gold, indexes on name, specialty, city, ZIP, NPI; procedure `dbo.search_providers(@name, @specialty, @city, @state, @zip, @accepting)` returning active facts only; `dbo.provider_detail(@provider_id)`.
- [ ] `04_publish` also writes a sample golden-record export (active facts, CSV), for the SOW's export and data-cleansing consumers.
- [ ] `04_publish` loads staging tables, then swaps them in one transaction, keeping the previous version and `dbo.rollback_publish`.
- [ ] Verify: `python scripts/time_search.py` runs 200 mixed queries and prints P95; pass is 1s or less. Report this as database time, not page time.
- [ ] **Commit point:** `add serving database and search`

### Task 11: Review and update

**Files:** Create `fabric/sql/review.sql`, `fabric/udf/function_app.py`, `fabric/report/`; modify `pyproject.toml` (mypy override for `fabric.*` imports). The UDF item gets the 0.6.0 wheel as a private library.

**Interfaces:** Consumes `validate_decision`. UDF functions `decide_match(itemId: str, decision: str, chosenId: str, note: str) -> str` and `decide_fact(itemId: str, decision: str, note: str) -> str`; reviewer comes from the invocation context, never from a parameter.

- [ ] Tables `review.match_queue` (record, candidates, score, confidence, reason), `review.fact_queue` (unconfirmed facts), `review.decisions` (one row per item, unique key, with note).
- [ ] UDF writes through a stored procedure with parameters only; the procedure inserts first and catches the duplicate-key error (no read-then-check), so a second decision returns "Already decided by <reviewer>".
- [ ] Report pages: Directory search, Provider detail, Match review, Fact verification, Run health. DirectQuery, with data function buttons and a note box. Match review filters by reason.
- [ ] Label every page that shows accuracy figures "Measured on synthetic data".
- [ ] The UDF writes decisions only; `history` and bands change when the pipeline runs, so there is one writer of canonical data.
- [ ] `02_match` reads `review.decisions` from the database's OneLake copy and passes it to `run_incremental`.
- [ ] Verify: decide one of each kind in the report, run the incremental pipeline, see both in search; a second decision is refused.
- [ ] **Commit point:** `add review screen and write-back`

### Task 12: Orchestration, monitoring, security

**Files:** Pipeline `refresh`; `fabric/sql/security.sql`.

- [ ] `refresh`: ingest delta, decisions, match, canonical, SQL endpoint metadata refresh, dbt, publish; scheduled every two weeks, run by hand in the demo. Failure sends an email or Teams message.
- [ ] `run_log` table: run id, mode, rows, review share, LLM calls, seconds, alerts (compare with the previous run; flag a rate that moves more than 5 points), plus a flag for any search slower than 1s in the timing run. Run cost comes from the Fabric Capacity Metrics app and the Azure OpenAI usage page, entered in the run health page's notes.
- [ ] Security, using three test personas (backend operator, reviewer, directory user): directory user cannot see `review` or `lineage` (OLS), cannot see `npi` (CLS), and sees one test state only (RLS). Test these directly against the database; in the report they apply per person only if the model connects with single sign-on.
- [ ] Verify: a forced failure alerts; each persona query returns or is refused as listed; rollback restores the previous publish once.
- [ ] **Commit point:** `add refresh pipeline, run log and security roles`

### Task 13: Environments, source control, runbook

**Files:** `docs/demo_runbook.md`.

- [ ] Connect dev to a Git branch; create `qa` and `prod` workspaces and a deployment pipeline. Move one test table first (SOW M1), then everything.
- [ ] Re-point data function buttons after deployment (they do not rebind across workspaces).
- [ ] Runbook: setup, the six demo steps, reset to a clean state, the prompt change, one rule change (band cutoff), rollback, pause the capacity.
- [ ] Rehearse from reset twice. Both runs complete with the same IDs. Record each demo step's time in the story table.
- [ ] Keep the outputs of a verified rehearsal run, with a second published database version, to show if Azure OpenAI or the capacity throttles. Say when showing it.
- [ ] **Commit point:** `add demo runbook and environments`

## What you need to provide before Phase B

Phase A needs only the first item.

1. The full NPPES monthly download and the NUCC taxonomy CSV, in a `data_nppes` folder. Both are public.
2. A Fabric capacity in a tenant where you can create workspaces (paid F2 or higher preferred; a trial may work, which Task 8 checks).
3. An Azure OpenAI chat deployment and a Key Vault.
4. Power BI Desktop, ODBC Driver 18, Azure CLI.
5. Signing in to the Fabric portal yourself. I can then do the portal steps in the built-in browser, or you follow the runbook.
6. Optional: an Azure DevOps organisation, to match the SOW's preferred CI/CD target.

## Open questions

- **NPI validation ownership.** The M2 table gives it to Perspecta; section 7.2 lists it in Optimus's matching workstream. The demo builds it either way. Settle it in the M1 design.
- Which statistical matcher M1 will select.
- Which serving pattern M1 will select. The demo assumes a Fabric SQL database.
