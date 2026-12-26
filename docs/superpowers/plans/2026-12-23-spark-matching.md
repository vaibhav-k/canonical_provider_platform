# Spark Matching Implementation Plan

> **Status, December 27, 2026: not carried out.** There is no Spark matching in the
> code, and `docs/scale_results.md` was not written. Run time was reduced instead by
> narrowing the registry search (see "Speed" in the project README). Run time at about
> 250 million records is still not measured.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run matching and survivorship in parallel on Fabric Spark, give the same
tables as the pandas run, and measure 1 million and 10 million synthetic records.

**Architecture:** Scoring is pairwise, so the existing matcher code runs unchanged inside
Spark tasks. The reference (NPPES rows plus records with a valid NPI) is written to the
lakehouse split by state; each task takes a slice of one state's records and loads that
state's reference once per worker. No record-to-candidate join is materialised.

**Tech Stack:** Fabric Spark (`mapInPandas`, `applyInPandas`), Delta, `npifinder`.

**Spec:** the laptop behaviour of `npifinder.canonical.pipeline.run_full` with
`client=None`. There is no other written spec.

## Measured starting point (real 3-state NPPES extract, 23 December 2026)

| Figure | Value |
| --- | --- |
| Registry rows | 708,526 |
| Registry candidates per record (500 records sampled) | mean 3,112, p99 9,808 |
| Scoring speed, one core of the cloud test machine | about 78,000 pairs a second |
| Records needing matching in the last Fabric run | 10,394 of 29,811 (35%) |
| Distinct valid-NPI rows among all of them | 10,571 of 23,597 (45%) |

Estimated scoring work, assuming the same block shape and perfect parallel speed-up:

| Records | Core-hours | On 80 vCores | On 128 vCores |
| --- | --- | --- | --- |
| 1 million | 6 | 5 minutes | 3 minutes |
| 10 million | 220 | 3 hours | 2 hours |
| 250 million | 10,600 | 5.5 days | 3.5 days |

The pool figures assume identical rows are stored once (Task 6).

**Memory is the main risk.** A 200,000-row reference took about 0.5 GB in one Python
process. At 10 million records the Texas reference is about 2.5 million rows, roughly
6 GB in every worker, so a task may need several cores' worth of memory
(`spark.task.cpus` above 1). That lengthens the times above.

These also leave out shuffle, start-up and survivorship, so real runs will take longer. Work
grows faster than the record count, because records with a valid NPI are also candidates.
250 million is an estimate only; it needs narrower candidate keys for those records,
which changes results and is not part of this plan.

## Global Constraints

- Synthetic records and public NPPES only. No Perspecta data.
- No secrets in the repo. Do not read `.env`.
- No new runtime dependency in `npifinder`. `pyspark` is imported only in `spark_match.py`
  and is not installed by the package.
- `python scripts/check.py` (coverage 95% or more), `complexipy src` and
  `python -m mypy .` pass on Windows with no warnings. Python 3.10 or later.
- Test first. Notebook cells hold imports and calls only.
- Azure OpenAI is off in every scale run (`client=None`).

## Review Focus

1. A record or reference row with a blank state: must match as the pandas run does.
2. One state far larger than the rest (Texas is 63% of rows): no task may hold all of
   its records.
3. A state whose reference does not fit in worker memory: fail with a message naming the
   state and row count, not a lost executor.
4. A re-run after a failed run: tables are overwritten, never doubled.
5. A record with no last name, phone or address: ends in one outcome, never dropped.

---

### Task 1: Check the Fabric limits before building

**Files:** Create: `docs/spark_matching_notes.md`

- [ ] **Step 1:** In the workspace, record the capacity type, its end date, the Spark
  pool's node size and largest node count, and whether custom pools can be set.
  Expected: an end date far enough away for Task 7. If not, stop and raise it.
- [ ] **Step 2:** Run `sc.parallelize(range(64), 64).map(lambda _: os.cpu_count()).collect()`
  in a notebook and record executors, cores and executor memory.
- [ ] **Step 3:** Commit the notes.

### Task 2: Split `match_records` into pieces a task can call

**Files:** Modify: `src/npifinder/canonical/match.py`; Test: `tests/canonical/test_match.py`

**Interfaces:**
- Produces: `score_partition(records: pd.DataFrame, registry: pd.DataFrame, pool: pd.DataFrame) -> pd.DataFrame`
  taking records without a valid NPI and returning one row per record: `record_id` and
  the columns of `MATCH_COLUMNS` except `provider_id` and `npi_status`.
  `across_states=False` leaves the other-state check to the caller.
  Full signature: `score_partition(records, registry, pool, *, across_states: bool = True)`.
- `match_records` calls it, with unchanged behaviour.

- [ ] **Step 1:** Failing test: `score_partition` on records split into two halves,
  concatenated, equals the same call on all of them, sorted by `record_id`.
- [ ] **Step 2:** Run it. Expected: FAIL, `score_partition` is not defined.
- [ ] **Step 3:** Move the `if not rest.empty` block of `match_records` into it.
- [ ] **Step 4:** Run all canonical tests. Expected: PASS, no existing test changed.
- [ ] **Step 5:** Commit.

### Task 3: Decide how work is split

**Files:** Create: `src/npifinder/canonical/partition.py`; Test: `tests/canonical/test_partition.py`

**Interfaces:**
- `reference_for(state: str, registry: pd.DataFrame, pool: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]`:
  rows of that state plus rows with a blank state, in their original order. A blank
  `state` argument returns everything.
- `buckets(counts: Mapping[str, int], per_task: int = 2000) -> dict[str, int]`: state to
  number of tasks, at least 1.

- [ ] **Step 1:** Failing tests: matching each state's records against `reference_for`
  equals matching against everything, using a registry with a shared phone across two
  states and one blank-state row on each side; `buckets({"TX": 4001, "AR": 1}) == {"TX": 3, "AR": 1}`.
- [ ] **Step 2:** Run. Expected: FAIL, module not found.
- [ ] **Step 3:** Implement. States are compared after `strip().upper()`, as `prepare` does.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit.

### Task 4: Spark matching

**Files:** Create: `src/npifinder/canonical/spark_match.py`, `tests/canonical/test_spark_match.py`;
Modify: `pyproject.toml` (add `pyspark` to the `dev` extra; omit `spark_match.py` from
coverage)

**Interfaces:**
- `match_spark(spark, records, registry, taxonomy: dict[str, str], work: str) -> DataFrame`
  with `MATCH_COLUMNS`. `records` and `registry` are Spark DataFrames of strings; `work`
  is a folder both driver and executors can read.
- Uses `npi_status`, `standardise`, `score_partition`, `cluster_unmatched`, `provider_id`.

Rows carry their input position and each task sorts by it, because Spark does not keep
order and tied candidates would otherwise differ. Steps inside: NPI status by joining records to their registry row; write registry and
valid records split by state under `work`; `mapInPandas` over the rest, caching one
state's reference per Python worker; other-state check as a join on first name, last
name and phone; records left `clustered` or `no_match` are collected to the driver for
`cluster_unmatched`, refusing more than 500,000; `provider_id(npi or cluster key)`.

- [ ] **Step 1:** Failing test: on a 2,000-record slice, `match_spark` equals
  `match_records` (all columns, sorted by `record_id`, scores as text).
  Skip the module when `pyspark` or Java is missing.
  Further tests in the same module: a record with no last name, phone or address gets
  one outcome; calling twice with the same `work` gives the same row count; a state
  whose reference exceeds `max_reference_rows` (keyword, default 3,000,000) raises
  `ValueError` naming the state and the count before any task starts.
- [ ] **Step 2:** Run where Spark is available. Expected: FAIL, not defined.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS. Then `python scripts/check.py`. Expected: all
  gates passed.
- [ ] **Step 5:** Commit.

### Task 5: Spark survivorship

**Files:** Modify: `spark_match.py`, `tests/canonical/test_spark_match.py`

**Interfaces:**
- `survive_spark(spark, records, matches, verified, feeds, taxonomy, as_of: date) -> dict[str, DataFrame]`
  with the table names of `survivorship.COLUMNS`. Calls `survive` per `provider_id` with
  `applyInPandas`, cogrouped with that provider's verified rows; then keeps one `location` row per `location_id`, the smallest tuple,
  as `_tables` does.

- [ ] **Step 1:** Failing test: every table equals the pandas `survive` result, including
  two providers that share one address spelled two ways.
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Expected: PASS.
- [ ] **Step 5:** Commit.

### Task 6: Parity in Fabric, then fewer reference rows

**Files:** Create: `fabric/notebooks/05_spark_match.ipynb`; Modify: `matchers.py`,
`spark_match.py`; Test: `tests/test_votes.py`

- [ ] **Step 1:** Build the wheel as 0.7.0, publish it to the environment, and run the
  notebook on the 29,811 records with `client=None`, beside `run_full`.
  Expected: zero differing rows in every table. Stop on any difference.
- [ ] **Step 2:** Failing test: a pool with repeated identical rows and a `rows` count
  column gives the same prediction and margin as the repeated rows, including a case
  decided by the 3-to-1 vote rule.
- [ ] **Step 3:** Let `ReferenceMatcher` weight votes by `rows`; group identical pool
  rows before writing them. Expected: tests PASS and Step 1 still shows zero differences.
- [ ] **Step 4:** Commit.

### Task 7: Larger data and timings

**Files:** Create: `src/npifinder/canonical/bulk.py`, `tests/canonical/test_bulk.py`,
`docs/scale_results.md`

**Interfaces:**
- `build_batch(registry: pd.DataFrame, batch: int, batches: int, *, providers: int, states: Sequence[str] = ("TX", "OK", "AR"), seed: int = 0) -> Slice`:
  uses only NPIs whose hash falls in `batch`, and prefixes every `record_id` with it.
  Run one batch per Spark task and append each table. Take `feeds` from one batch.

- [ ] **Step 1:** Failing test: two batches share no true NPI and no `record_id`.
- [ ] **Step 2:** Run (FAIL), implement, run (PASS), commit.
- [ ] **Step 3:** Run 1 million records (33,400 providers). Record time per stage,
  vCores, worker memory, outcome counts, wrong merges and missed matches.
  Expected: every record has one outcome; wrong merges 0.5% or less.
- [ ] **Step 4:** Compare the time with the estimate above. Run 10 million (333,400
  providers) only if the measured rate puts it under 4 hours and inside the capacity's
  end date; on a memory failure, use a larger node size before changing code.
- [ ] **Step 5:** Write `docs/scale_results.md` with measured figures and a new
  250-million estimate. Commit.

## Limits of this plan

The Spark test is skipped on a machine without Spark, such as the Windows laptop, and
`spark_match.py` is left out of the coverage figure. The parity run in Task 6 is what
proves it.

## Not covered

Azure OpenAI at scale (the last run's rate means about 800,000 calls at 250 million),
incremental runs, reviewer decisions, narrower candidate keys, and Gold or serving layers.
