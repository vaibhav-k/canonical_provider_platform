# npi-finder

Compare approaches for recovering a provider's missing or invalid NPI, and measure each one the way an acceptance test would: by how many records get an NPI, and how many of those are wrong.

The code is small on purpose. Each approach is a *matcher* that proposes the best NPI for a record with a score. A separate step decides whether to accept it or abstain, so you can change the threshold without rerunning matching.

The repository also builds a provider directory from source records with the same matchers, and runs it in Microsoft Fabric: see [Provider directory and Fabric demo](#provider-directory-and-fabric-demo).

## Approaches

| Name | What it does |
| --- | --- |
| `registry` | Scores each record against a registry such as NPPES (one row per NPI) and takes the best match. |
| `pool` | Copies an NPI from other source records that already carry a valid one (checked by NPI check digit). |
| `ensemble` | Runs both and adds a small bonus when they propose the same NPI. A tie seen by the matcher behind the winner limits the margin. |
| `ensemble-plus` | The ensemble with a better rule scorer: a different suffix or middle initial rules a candidate out, and a provider who moved or changed name is still matched when the other fields agree (score capped at 0.9). |
| `ensemble-vote` | `ensemble-plus`, but the pool counts the records behind each NPI. A rival NPI backed by one stray record, while the winner is backed by at least three times as many near-best records, is ranked lower, so one record carrying another provider's NPI no longer forces an abstention. It matters when providers have many records. See [docs/density_study.md](docs/density_study.md). |
| `ensemble-guarded` | The ensemble-plus predictions, but `score` is a learned estimate of the chance each one is right (not calibrated on real data), so a higher threshold means a more cautious system. Its margin is always 1, so `--min-margin` has no effect on it. Trained without hand labels from pool records that already carry a valid NPI, degraded at several levels (see `abstain.py`). Experimental: see [docs/results.md](docs/results.md#learned-accept-or-abstain-ensemble-guarded). |
| `ensemble-llm` | **Azure OpenAI, opt-in.** The ensemble-plus predictions, except that a record the thresholds would reject (but whose best candidate scores at least 0.5) is shown to a chat model with its top candidates (three by default). The model may pick one or answer "none"; its confidence becomes the score (by default high 0.95, medium 0.80, low 0.50). Accepted predictions are never changed. See [Azure OpenAI](#azure-openai), including how to change the prompt. |
| `embedding` | **Azure OpenAI, opt-in.** The NPI of the registry or pool row whose embedding is closest to the record's. Needs no blocking key, so it can find a provider the blocking misses. Its score is a cosine similarity, not calibrated like the others: choose the threshold with `--sweep` or `--tune`. |
| `ml-labelled` | The same registry-plus-pool ensemble, but pairs are scored by a classifier trained on `labelled_pairs.csv` (hand-labelled match / non-match pairs). |
| `ml-distant` | Same, but trained without hand labels: records that already carry a valid NPI are matches for their registry row, and look-alikes with other NPIs are non-matches. |

Choose the classifier for the `ml-*` approaches with `--model logreg` (default) or `--model gbm`. The two Azure approaches are not in the default run, so `npifinder` needs no cloud resources; name them with `--approaches`.

Scoring (`scoring.py`) is a weighted mean of last name, first name (nickname and initial aware), street, phone, suffix, specialty and ZIP, with weights 3, 2, 2, 2, 1.5, 1 and 0.5. Fields missing on either side are skipped. `ensemble-plus` also compares middle initials. A record is only compared with rows that share a cheap blocking key (same state and first three letters of the surname, same state and both initials, same phone, or same ZIP and house number), and rows in a different state are dropped. The match step of the canonical pipeline searches the registry more narrowly, because comparing on initials across a large registry is slow: same phone, same ZIP and house number, same first five surname letters and first initial, or the same two names in either order. A record lacking a first or last name is searched as widely as above. In the canonical pipeline the rules also do not accept a match on score alone when the first names differ (nicknames, initials and typos aside; a typo is two swapped letters, or one wrong, missing or extra letter inside a name that no NPPES provider has), when the house number differs on the same road with much the same phone, or when a record has no first name and neither phone nor street matches; the model or a person decides.

Scores run from 0 to 1 (the ensemble's agreement bonus is capped at 1). A prediction is accepted only if its **score** is at least `--threshold` and its **margin** over the best candidate with a different NPI is at least `--min-margin`. Otherwise the record is left without an NPI.

## Code layout

| Module | Role |
| --- | --- |
| `defaults.py` | Default threshold, margin, sweep grid and Azure limits shared by several modules |
| `npi.py` | NPI check-digit validation |
| `normalize.py` | Cleans names, addresses and phones into comparable form: accents are folded to ASCII, suffix words become `jr`, `sr`, `ii`…, directionals become `n`, `sw`…, a house number like `12a` reads as `12`, and a phone loses any extension and a leading country code `1`, and counts as missing unless ten digits remain |
| `scoring.py` | Rule-based pair scoring (`pair_score`, `pair_score_plus`, `rule_scorer`) |
| `matchers.py` | Blocking index, `ReferenceMatcher`, registry and pool matchers, `EnsembleMatcher`, and `ensemble_plus` (the one place the improved rule-based recipe is built) |
| `abstain.py` | `GuardedMatcher`: estimates whether each prediction is right, trained on degraded copies of the verified records |
| `settings.py` | Reads every Azure OpenAI and adjudicator setting from the environment or `.env` and checks them |
| `prompts.py` | The built-in instructions for the chat model (editable copy in `prompts/adjudicator_system.txt`) |
| `llm.py` | The model interface (`LLMClient`), the Azure client, and the request budget |
| `adjudicate.py` | `LLMAdjudicator`: sends borderline predictions to the chat deployment. `build_request` builds one request without sending it, and `judge` sends it and reads the answer; the adjudicator and the demo both use them |
| `embedding.py` | `EmbeddingMatcher`: nearest neighbour by embedding similarity, also usable as a candidate source |
| `learned.py` | Classifier-based scorer (`LearnedScorer`) and the two ways of building training pairs |
| `evaluate.py` | `decide` (threshold and margin), `metrics`, `threshold_sweep`, `confidence_intervals`, and the tuning split (`split_records`, `choose_operating_point`) |
| `recall.py` | Retrieval recall: how often the true NPI is among the top candidates, against the reachable ceiling |
| `stress.py` | Degrades the registry, pool and test records (seeded) to test against messier data |
| `pipeline.py` | `build_matcher` (approach name to matcher) and data loading |
| `schema.py` | Column layouts of the CSV files (registry, source records, answer key, pairs), shared by the reader, the generator and the tests |
| `nppes.py` | `read_nppes`: reads the public NPPES download (CSV or zip) into the `npi_registry.csv` layout, by state, sample or limit |
| `synth.py` | `synthesize`: writes source records, the two test sets and the answer keys for any registry, seeded; `write_dataset` saves the seven CSVs |
| `extract.py` | `standardize` and `build_extract_dataset`: read a real provider extract under its own column names and split it into a pool and a hidden-NPI test (see [Real source records](#real-source-records-extract)) |
| `datacli.py` | The `npifinder-data` command (`build`, its `nppes` and `synth` steps, and `extract`; see [Real registry data](#real-registry-data-nppes)) |
| `reference/` | `nucc_taxonomy_26_1.csv`, the taxonomy-code-to-specialty list for `--taxonomy-map` |
| `scripts/` | `check.py` (every gate), `compare_fractions.py` (the same run at several registry sample sizes), `density_study.py` (noise and records-per-provider sweep, and the repeated-error stress; see [docs/density_study.md](docs/density_study.md)), `compare_rules.py` (a second made-up data set in `data/changes`, where values change on known dates, to compare "newest first" with "most sources first"), `compare_splink.py` (a test only: our matching rules against [Splink](https://github.com/moj-analytical-services/splink) on the held-out records; install with `pip install -e ".[compare]"`) |
| `audit.py` | The audit trail of a run: one row per record (outcome, reason, run, registry fingerprint), a run summary, and `compare_runs` to flag drift against the previous run |
| `review.py` | The review queue a person fills in, `apply_reviews` to check and apply it, the spot-check estimate of the wrong rate, and the labels file |
| `reviewcli.py` | The `npifinder-review` command (`queue`, `apply`; see [Review and audit](#review-and-audit)) |
| `demo.py` | The `npifinder-demo` command: a local server and page for the Azure OpenAI approaches (see [Local demo](#local-demo)) |
| `cli.py` | The `npifinder` command |
| `canonical/` | Source records to a provider directory: `match.py`, `ids.py`, `survivorship.py`, `pipeline.py`, `incremental.py`, `decisions.py`, `npicheck.py`, `evaluate.py`, `slice.py`, `changes.py`, `dac.py`, `store.py`, `contracts.py`, the Fabric side (`lake.py`, `appjob.py`, `serving.py`) and the `npifinder-canonical` command (`cli.py`) |
| `fabric/` | The Fabric notebooks, the app database script (`sql/serving.sql`) and the web app (`app/`); see [fabric/README.md](fabric/README.md) |
| `prompts/` | Editable copies of the chat model's system prompt |

## Setup

Python 3.10 or newer. The runtime dependencies are pandas, rapidfuzz and scikit-learn (pinned in `pyproject.toml`; `requirements.txt` mirrors them).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS or Linux: source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest
```

The Azure OpenAI approaches and the local demo need two more packages, `openai` and `azure-identity`. `.[dev]` includes them; for a run-only install use `pip install -e ".[azure]"`.

Checks (the `dev` extra installs all of these, including `pandas-stubs`, which pyright and mypy need to understand pandas; keep its version in step with your pandas). One command runs every gate in the order that fails fastest, and CI runs the same command:

```powershell
python scripts/check.py          # lint, format, tests, mypy, pyright, coverage
python scripts/check.py --fast   # lint, format and tests only
```

## Tests

The tests need no data folder, no network and no credentials: they run on tiny hand-made tables, and Azure is replaced by a stub. They are hermetic, so any `AZURE_OPENAI_*` or `NPIFINDER_*` variable in your shell is ignored while they run. Warnings count as failures.

| File | What it covers |
| --- | --- |
| `test_npifinder.py` | Normalisation, scoring, matchers, ensemble, decisions, metrics, the learned scorers |
| `test_properties.py` | Property tests (`hypothesis`): NPI check digit against an independent implementation, idempotent normalisation, score bounds and symmetry, the decision bar, Wilson intervals |
| `test_evaluate.py` | Sweep, operating-point choice, the tuning split |
| `test_pipeline.py` | Building every approach by name, loading data, labelled pairs |
| `test_cli.py` | Every command-line flag, end to end, including `--check-azure`, `--recall` and the Azure approaches against a stub |
| `test_azure.py` | Settings, the budget, the SDK wrapper, the adjudicator (including `build_request` and `judge`), the embedding matcher |
| `test_demo.py` | The demo's records and reviews, what it sends, the offline snapshot, startup, and the server's host, header and path checks, all against a stub. Also the rules walkthrough's data (`/api/rules`), a check that the page's own engine gives the Python answer for every record (runs only if `node` is installed), and that two simultaneous first requests embed the reference rows once |
| `test_audit.py`, `test_review.py`, `test_reviewcli.py` | The audit rows, run summary and drift alerts; the review queue, checking and applying reviews, the spot-check estimate and labels; and the `npifinder-review` command end to end |
| `test_nppes.py`, `test_synth.py`, `test_datacli.py` | The NPPES reader (filters, sampling, zip, missing columns, out-of-range sizes), the dataset generator (seeded, every provider case, the held-out sets) and the `npifinder-data` command |
| `test_messy_cases.py` | The cases beyond plain noise: swapped, combined and accented names, a broader specialty label, a blank city, and answers that point at a deactivated NPI |
| `test_nppes_fixture.py` | The whole path on `tests/fixtures/nppes_registry_sample.csv`, a 473-provider slice of the real NPPES registry (four Texas zip codes, so it keeps real shared addresses and specialty names, plus five pairs of same-name providers): records are seeded, and the command line runs on them |
| `test_reference.py` | The bundled NUCC taxonomy list: 883 unique codes, `code,specialty` columns |
| `test_normalize.py` | Accent folding, missing values, suffix words, directionals, house numbers, phone extensions and non-ten-digit phones |
| `test_abstain.py`, `test_recall.py`, `test_stress.py` | The guarded matcher, retrieval recall, degradation |
| `test_defaults.py` | One source of truth for shared defaults; `requirements.txt` matches `pyproject.toml` |
| `test_blocking.py` | The narrower candidate rules for a large registry keep the cases that matter |
| `test_votes.py` | Counting the records behind each NPI (`ensemble-vote`) |
| `test_scale.py`, `test_extract.py` | The streamed generator for large volumes; reading a real extract under its own column names |
| `canonical/` | The provider directory: matching, IDs, survivorship, decisions and refreshes, saving tables, the app's job and its database tables, and the `npifinder-canonical` command |

`factories.py` holds the shared tables and `StubClient`; `conftest.py` sets the `hypothesis` profile and clears the environment.

```powershell
python -m pytest --cov                        # coverage report; fails below 95% (statements and branches)
$env:HYPOTHESIS_PROFILE = "thorough"; python -m pytest tests/test_properties.py   # 2000 examples per property (bash: HYPOTHESIS_PROFILE=thorough python -m pytest ...)
```

The tests check behaviour on small cases. Accuracy on realistic data is measured by the `npifinder` command, not by the tests (see [Results](#results-on-the-synthetic-data-threshold-085-margin-003)).

Pylance picks up the same strict settings from `pyproject.toml`. Select the `.venv` interpreter so it can see the pandas stubs; without them it reports pandas calls as unknown. `evaluate.py` and the tests relax three "unknown type" checks (see the comment at the top of each file) because some pandas-stubs releases leave `DataFrame.copy`, `merge` and `groupby` untyped.

## Data

The default data is built from the real NPPES registry (see [Real registry data](#real-registry-data-nppes)): one command, `npifinder-data build <NPPES zip> data/`, writes everything the commands read into `data/`, which is git-ignored. The source records in it are still simulated.

The original synthetic dataset (its own small registry of invented providers, shipped as a zip) works too. Put these CSVs in `data/`: `source_records.csv`, `npi_registry.csv`, `hidden_npi_test.csv`, `no_npi_test.csv` and `answer_key.csv`. `ml-labelled` also needs `labelled_pairs.csv`. Other files in the zip, such as `pool_truth.csv`, are not read. Use `--data-dir` to read from somewhere else.

## Real registry data (NPPES)

The registry can be the real one. Download the monthly "NPPES Data Dissemination" zip from CMS (the file is several GB), then:

```powershell
npifinder-data build NPPES_Data_Dissemination_<month>_<year>.zip data/
npifinder --data-dir data/
```

`build` keeps a 5% sample (`--fraction`, `--seed 1`), names specialties with the bundled NUCC list and writes the whole dataset. Add `--states TX OH GA` to limit it. It is the two steps below run together, which you can still run one at a time to keep the registry file:

```powershell
npifinder-data nppes NPPES_Data_Dissemination_<month>_<year>.zip registry.csv --states TX OH GA
npifinder-data synth registry.csv data/ --seed 1
```

`nppes` keeps individual providers (not organizations) with a valid NPI, a name and a US practice address, streams the file in chunks, and writes the `npi_registry.csv` layout. `--fraction`, `--limit` and `--seed` take a repeatable sample. NPPES carries taxonomy codes, not specialty names, so `specialty` holds the code unless you pass `--taxonomy-map` (a CSV with `code` and `specialty`). `reference/nucc_taxonomy_26_1.csv` is that file for all 883 codes of the NUCC Health Care Provider Taxonomy version 26.1 (July 2026), with names written as `Classification, Specialization` (for example `Internal Medicine, Cardiovascular Disease`); NUCC publishes a new version in January and July, and a code missing from the file stays as the code. The column names come from the CMS data dictionary, and the reader names any it cannot find.

`synth` writes the source records for any registry (dated from 2021 to 2026 and never after `NoiseLevels.as_of`, which defaults to 21 December 2026 so that a seed still gives the same data): 60 source systems in three quality tiers, movers, surname changes, wrong and mistyped NPIs, and the messier habits of real systems (first and last name swapped, "Last, First" in one field, accents, hyphenated surnames cut short, a broad specialty label such as "Internal Medicine" where the registry says "Internal Medicine, Cardiovascular Disease", a blank city), the two held-out test sets, the answer keys and labelled pairs. The noise levels (`NoiseLevels` in `synth.py`, by quality tier) are our guesses; the registry side is real, the records are not. The records are built from the registry's own details, so the registry approaches still find them easily; only real source records would test that.

A small sample keeps few providers with the same name or address, which flatters the matchers. To see how much, run the same steps at several sample sizes with `python scripts/compare_fractions.py <zip> --fractions 0.05 0.25` (it writes `data_compare/`, which is git-ignored).

Results on a real registry (3 states, `--fraction 0.05 --seed 1` with the taxonomy list above, so 48,655 providers; `synth --seed 1`, 400 hidden-NPI and 300 no-NPI records, run on 16 December 2026, threshold 0.85, margin 0.03):

| Approach | Hidden NPI coverage / precision | No NPI coverage / precision |
| --- | --- | --- |
| registry | 98.0% / 100% | 95.3% / 100% |
| pool | 96.5% / 99.7% | 83.0% / 99.2% |
| ensemble | 97.0% / 99.7% | 96.3% / 100% |
| ensemble-plus | 98.3% / 99.7% | 98.0% / 100% |
| ensemble-guarded | 99.0% / 100% | 97.7% / 100% |
| ml-labelled | 98.5% / 99.7% | 95.0% / 100% |
| ml-distant | 97.0% / 99.7% | 94.3% / 100% |

Read this with the caveat above: the source records are simulated.

## Real source records (extract)

`synth` invents the source records. To score the matchers on real ones, `extract` reads a CSV of real records under their own column names and writes the same data folder. Nothing leaves the machine: run it where the data lives.

```powershell
npifinder-data extract perspecta_sample.csv registry.csv data_real/ --mapping columns.json --hidden 400
npifinder --data-dir data_real/
```

`columns.json` maps the extract's column to ours, for example `{"ProviderNPI": "npi", "Addr1": "address", "Zip5": "zip"}`. The targets are the columns of `source_records.csv`; a column not named keeps its name, so an extract that already uses our names needs no mapping. `npi`, `first_name` and `last_name` must be supplied; other missing columns are blank, `record_id` is numbered if absent, and the NPI keeps its digits only (`1234567893.0` becomes `1234567893`).

Real records carry one answer that needs no labelling: the NPI they already have. Records whose NPI is well formed and found in the registry are the candidates. `--hidden` of them (at most half, so a pool is left; `--seed` repeats the choice) have the NPI blanked and go to `hidden_npi_test.csv`, with the true NPI in `answer_key.csv`. Everything else stays in the pool. Records with a missing, mistyped or unregistered NPI have no known answer, so `no_npi_test.csv` has no rows and `npifinder` reports "no records" for that test; score those cases with the review queue or hand labels.

The whole extract is read into memory. For volumes beyond a few million records use a sample, or run the matcher where the data is processed in parallel.

## Very large volumes (scale)

`synth` and `extract` hold everything in memory. `scale` writes the same seven files a chunk of providers at a time, so memory follows `--chunk-records`, not the volume:

```powershell
npifinder-data scale registry.csv data_big/ --records-per-provider 30 --systems 600 --chunk-records 200000
```

The volume is the registry's providers times `--coverage` times the mean records per provider, spread over `--systems` source systems (600 stands in for Perspecta's 600+ databases). About 250 million records over the roughly 8 million individual providers in NPPES is 30 each. The two test sets come from the first chunk; there are no labelled pairs, so `ml-labelled` cannot run on it. Generation runs at about 19,000 records a second on one core, so 250 million takes several hours. The matchers still load the pool into memory, so use this to size a partitioned run, not to run `npifinder` on the whole volume.

## Run

```powershell
npifinder                                   # all approaches, both test files
npifinder --approaches ensemble --slice case_type --sweep   # also: --slice quality_tier
npifinder --approaches ml-distant ml-labelled --model gbm
npifinder --stress realistic --intervals       # messier data, with 95% intervals (levels: none, mild, realistic, harsh)
npifinder --stress realistic --tune            # pick threshold and margin on half the records, report on the rest
npifinder --recall --stress realistic          # how often the true NPI is among the top candidates (offline)
npifinder --approaches ensemble-plus ensemble-guarded --stress realistic --threshold 0.95   # rules against the learned accept-or-abstain
npifinder --threshold 0.9 --output-dir outputs   # also writes one predictions CSV per approach and test
```

Metrics: `coverage` (records given an NPI), `precision` (correct among those), `correct_rate` (correct among all records), `wrong_rate` (wrong NPIs among all records, the costly error).

## Results on the synthetic data (threshold 0.85, margin 0.03)

These are for the original synthetic dataset (the zip with its small registry), not for a registry built from NPPES; that run is under [Real registry data](#real-registry-data-nppes).

Re-run on 16 December 2026 with Python 3.13, pandas 3.1.2, scikit-learn 1.10 and rapidfuzz 3.14: the figures in this table reproduce, and the tables in `docs/results.md` were re-run the same day (see the note at the top of that file).

For how to read these numbers, where each approach fails and why they are optimistic, see [docs/results.md](docs/results.md).

| Approach | Test | Coverage | Precision | Wrong rate |
| --- | --- | --- | --- | --- |
| registry | hidden NPI | 95.3% | 100% | 0.0% |
| registry | no NPI | 93.0% | 100% | 0.0% |
| pool | hidden NPI | 93.2% | 100% | 0.0% |
| pool | no NPI | 77.7% | 96.6% | 2.7% |
| ensemble | hidden NPI | 96.0% | 100% | 0.0% |
| ensemble | no NPI | 92.0% | 100% | 0.0% |
| ensemble-plus | hidden NPI | 97.3% | 100% | 0.0% |
| ensemble-plus | no NPI | 93.7% | 100% | 0.0% |
| ensemble-guarded | hidden NPI | 99.3% | 98.7% | 1.3% |
| ensemble-guarded | no NPI | 96.0% | 99.3% | 0.7% |
| ml-distant (logreg) | hidden NPI | 95.8% | 100% | 0.0% |
| ml-distant (logreg) | no NPI | 90.3% | 100% | 0.0% |
| ml-labelled (logreg) | hidden NPI | 95.5% | 98.7% | 1.3% |
| ml-labelled (logreg) | no NPI | 88.0% | 99.2% | 0.7% |

The learned matchers do not beat the rule-based ensembles on this data; see [docs/results.md](docs/results.md#learned-matchers) for both models and why. `ensemble-guarded` answers the most records on clean data but makes the only wrong merges among the rule-based approaches there (see its section in the same file); its value shows on messy data, under `--stress`.

`--stress` degrades the registry (providers removed, or given a stale address), the pool (a provider's other records lose their NPI) and the test records (typos, missing phone and street). It prints the share of test records whose true NPI is still reachable, which is the ceiling for correct rate. See [docs/results.md](docs/results.md#stress-test-messier-data) for what it shows: the ranking holds, but wrong merges rise well above the 0.5% target.

Read these with care. In the synthetic data the registry rows are clean copies of the true provider details, which makes the registry approach look better than it would against real NPPES. The weak spots show when you slice with `--slice case_type`: relatives at the same address and providers who moved score worst.

## Azure OpenAI

Two approaches call Azure OpenAI deployments. They are opt-in, and the rest of the package never touches the network.

1. Create a chat deployment and an embeddings deployment in your Azure OpenAI or Foundry resource. `.env.example` suggests starting with a mini-tier chat model (it must support structured outputs) and `text-embedding-3-small`. Check the current model list and regions for your subscription.
2. Copy `.env.example` to `.env` and fill in the endpoint and the two **deployment names** (the names you gave the deployments, not the model names).
3. Sign in with `az login` and leave `AZURE_OPENAI_API_KEY` blank. The identity needs the `Cognitive Services OpenAI User` role on the resource; `Contributor` alone does not grant model access. Set a key only if Entra ID is not available.
4. Check the wiring. This makes one embedding request and one chat request and exits:

   ```powershell
   npifinder --check-azure
   ```

5. Run the approaches on the test files. The run prints how many model requests it used, and stops asking once it reaches `NPIFINDER_MAX_LLM_CALLS` (the records not yet asked keep their base predictions):

   ```powershell
   npifinder --approaches ensemble-plus ensemble-llm --stress realistic --intervals
   npifinder --approaches embedding --sweep
   npifinder --recall embedding --stress realistic   # candidate recall of embedding retrieval (embeddings deployment only)
   ```

### The prompt and the other settings

`ensemble-llm` sends the chat model a system prompt, then one user message per record. See exactly what a run will send, using your `.env`, with:

```powershell
npifinder --show-prompt
```

It needs no Azure settings. The system prompt is the text in `src/npifinder/prompts.py`. To use your own wording, copy `prompts/adjudicator_system.txt` (or `prompts/adjudicator_strict.txt`, a stricter wording that defaults to `none` unless the evidence is clear), edit it and set `NPIFINDER_LLM_PROMPT_FILE` to your copy. The whole file is sent to Azure as the system prompt, so keep anything private out of it. The user message lists the record and its numbered candidates, and the answer is forced into a JSON schema (a candidate number or `none`, a confidence, a short reason). Those two are part of the code, so a custom prompt should describe how to judge, not how to format the answer.

Everything else is in `.env`, with a comment for each variable in `.env.example`:

| Variable | Default | Effect |
| --- | --- | --- |
| `AZURE_OPENAI_ENDPOINT`, `_CHAT_DEPLOYMENT`, `_EMBEDDING_DEPLOYMENT` | none | The resource and the two deployment names (required for the approach that uses them) |
| `AZURE_OPENAI_API_KEY` | blank | Blank means Entra ID sign-in |
| `AZURE_OPENAI_REASONING_EFFORT` | `low` | Sent with chat requests; blank sends nothing |
| `AZURE_OPENAI_MAX_COMPLETION_TOKENS` | 4000 | Cap on one chat reply, reasoning included |
| `AZURE_OPENAI_EMBEDDING_BATCH_SIZE` | 256 | Texts per embeddings request (at most 2048) |
| `AZURE_OPENAI_TIMEOUT_SECONDS`, `_MAX_RETRIES` | SDK defaults | Per-request timeout and automatic retries |
| `NPIFINDER_MAX_LLM_CALLS` | 2000 | Request budget for one run |
| `NPIFINDER_LLM_PROMPT_FILE` | built-in prompt | Path to your system prompt |
| `NPIFINDER_LLM_CANDIDATES` | 3 | Candidates shown per record (1 to 10) |
| `NPIFINDER_LLM_MIN_SCORE` | 0.5 | Records whose best score is lower are not sent |
| `NPIFINDER_LLM_SCORE_HIGH`, `_MEDIUM`, `_LOW` | 0.95, 0.80, 0.50 | Score earned by each confidence level; `--threshold` then decides acceptance |

Bad values stop the run with one message naming every problem. `--threshold` and `--min-margin` stay command-line options because every approach shares them. Changing the prompt, the candidate count or the scores changes the results, so rerun the comparison and keep the numbers you quote tied to the settings that produced them.

What is sent: for each adjudicated record, its normalised name, street, ZIP, state, phone and specialty, and the same fields of the candidates (three by default). For `embedding`, the same fields of every registry row and pool row with a valid NPI, once. Confirm that sending these to your Azure OpenAI resource is allowed for the data you run it on.

**Results so far.** Both deployments passed `--check-azure`, and the comparison is in [docs/results.md](docs/results.md#azure-openai-approaches). On the realistic stress level, over three seeds, `ensemble-llm` with the shipped prompt answered about 1 to 1.5 points more records correctly than `ensemble-plus` at threshold 0.85 and 2 to 3 points more at 0.95, with the same wrong rate except one record in one run. The gain is small, a few records per run, and consistent in direction rather than statistically separate in any one run. On clean data `embedding` alone is below the rule ensembles. Most reasoning models reject `temperature`, so none is sent and repeat runs on the same input can differ slightly; the answer is constrained to a candidate or "none", and the budget caps the cost.

### Local demo

`npifinder-demo` starts a small web server on your computer and opens one page that shows the whole flow for people who do not read code. Step 1 runs the four rule-based approaches in the browser (a results table, a funnel of the no-NPI test records, and a record-by-record walk from raw text to decision). With the server running, the walk uses the data in `--data-dir`: the server sends the page only the registry and pool rows that share a clue with the chosen record, plus the total row counts, and the page's own engine scores them. Step 2 takes the records the rules held back and shows the shortlist, the exact message and instructions the model gets, its answer, and how the answer becomes a decision (`ensemble-llm`, and `embedding` as a second approach). A scoreboard at the end compares rules alone with rules plus AI.

```powershell
npifinder-demo                       # serves docs/npi_finder_end_to_end at http://127.0.0.1:8765
npifinder-demo --port 9000 --no-browser
npifinder-demo --export-snapshot docs/npi_finder_end_to_end/snapshot.js   # rewrite the offline snapshot (records and AI requests) and exit
```

Options: `--data-dir` (default `data`; reads `source_records.csv`, `npi_registry.csv`, `answer_key.csv` and `no_npi_test.csv`), `--env-file` (default `.env`), `--site` (the page folder), `--port` (default 8765), `--no-browser`, `--export-snapshot`.

- It reads the same settings as `npifinder`, with chat and embeddings deployments both required. If they are missing or wrong it still starts, shows the real requests and says what is missing; nothing is faked in place of a model reply.
- A model request is made only when you press a button. Each one counts against `NPIFINDER_MAX_LLM_CALLS`. The first "search by meaning" embeds every registry row and valid-NPI pool row, one request per `AZURE_OPENAI_EMBEDDING_BATCH_SIZE` texts (100,000 rows at the default 256 is about 400 requests), and keeps them for the session. The model is only asked about records the rules would hold back, as in `ensemble-llm`.
- It listens on 127.0.0.1 only, refuses any `Host` that is not localhost, and answers the endpoints that can spend requests (`POST /api/review`, `POST /api/meaning`) only when the `X-NPI-Demo: 1` header is present. The read-only endpoints are `GET /api/status`, `GET /api/records`, `GET /api/review?record=ID`, `GET /api/rules?record=ID` and `GET /api/approaches` (the rule-approach table for the loaded data, worked out once and cached). `POST /api/rules` does the same for a record you type in, and costs no model requests. Keys are never sent to the page.
- Without the server, `index.html` still works as a preview: step 1 runs in the browser (its own copy of the matching code in `engine.js`, checked against the Python results; the page's script is `app.js`) and step 2 shows the real requests from `snapshot.js` with no replies. The preview's rule walkthrough uses the small sample baked into `data.js` (nothing in this repository regenerates it), so it can show only the records that sample holds and says so for any other id. The older single-purpose pages remain: `docs/npi_finder_explorer` (rules only, static) and `docs/npi_finder_azure_demo` (AI only).

## Review and audit

Records the app will not answer need a person, and every answer should be explainable later. `npifinder-review` does both with plain files:

```powershell
npifinder-review queue --data-dir data --records data/no_npi_test.csv --runs runs --spot-check 25
npifinder-review apply runs/<run_id> runs/<run_id>/review_queue.csv --data-dir data
```

- `queue` matches the records with `ensemble-plus` and writes a folder `runs/<run_id>/` holding `manifest.json` (settings, package version and a fingerprint of the registry), `audit.csv` (one row per record: predicted NPI, score, margin, outcome and the reason it went to review: `low_score`, `low_margin`, `no_candidate` or `deactivated_npi`), `summary.json` and `review_queue.csv`. It prints an `ALERT` if the accepted share, the no-candidate share or the deactivated share moved by more than 5 points since the previous run in `runs/`.
- Open `review_queue.csv` in a spreadsheet. Each row shows the record and up to three candidates with name and address. Fill in `chosen_npi` (an NPI from the registry, or `NONE` if the provider is not there), `reviewer` and optionally `note`. Leave `chosen_npi` blank to leave the record pending.
- `--spot-check N` adds N randomly chosen answers the app accepted, marked `spot_check`. Confirm them by writing the proposed NPI, or correct them. `apply` then prints the wrong rate of accepted answers among those checked, with a 95% interval. It is the only figure here that is measured on real records, and it takes about 770 checks with none wrong for the interval to end below 0.5% (zero wrong in 600 still allows 0.6%).
- `apply` checks every entry (valid NPI, in the registry, reviewer named) and lists all problems at once. It writes `final.csv` (the final NPI for each record, who decided it and how: `accepted`, `confirmed`, `overridden`, `matched`, `no_match` or `pending`) and adds the reviewed records to `labels.csv` (use `--labels` to keep one file across runs). Labels from the review queue are not a random sample, so use only the spot checks for the wrong-rate estimate; the labels are for checking and training later.

## Provider directory and Fabric demo

`npifinder-canonical` goes past finding an NPI. It gives every source record a provider or a place in a review queue, groups records that have no NPI, chooses one value for each field with its source, date and confidence, and keeps provider and location IDs the same from one run to the next.

```powershell
npifinder-data nppes <NPPES zip> data\nppes.csv --states TX OK AR LA --taxonomy-map reference\nucc_taxonomy_26_1.csv
npifinder-canonical slice --registry data\nppes.csv --out data\slice --providers 1000   # synthetic source records
npifinder-canonical run --data data\slice --out runs\run1                               # add --llm to ask Azure OpenAI
npifinder-canonical report --run runs\run1 --data data\slice                             # accuracy and gates
```

`run` with `--previous`, `--delta` and `--decisions` updates an earlier run. `dac` scores the matching on CMS's clinician file with its NPI hidden.

In Fabric, notebooks 01 to 04 load, match, build and search the directory ([docs/demo_runbook.md](docs/demo_runbook.md)). Notebook 05 and the web app in `fabric/app` add search, review and upload in a browser ([fabric/README.md](fabric/README.md)). Only synthetic records and public NPPES have been used.

Speed, measured in Fabric with Azure OpenAI on, after the narrower registry search: 29,811 records matched in about 3 minutes (about 21 minutes before), and 9,929 records in 98 seconds (about 7 minutes before).

## Add your own approach

Write a class with a `name` and a `predict(records)` method that returns the columns in `matchers.PREDICTION_COLUMNS` (`record_id`, `predicted_npi`, `score`, `margin`, `method`), register it in `pipeline.build_matcher`, and add its name to `APPROACHES`. To plug a trained scorer into the existing candidate search instead, pass a `scorer` (a function from a record and its candidates to one score each) to `ReferenceMatcher`; `learned.LearnedScorer` is an example. Candidates not yet tried include a Fellegi-Sunter model (for example Splink) and a better "not in the reference" check. The LLM adjudicator and embedding retrieval exist (see [Azure OpenAI](#azure-openai)); they have a first single-run measurement only.

## Limits

- The registry can be real NPPES (see [Real registry data](#real-registry-data-nppes)), but the source records are always synthetic: nothing here has been run against Perspecta's own records. `--stress` makes the data messier in controlled ways, but its levels are guesses, not measurements of real data.
- On a sample of a few hundred records, "0 wrong" does not show the 0.5% target is met: the 95% interval for zero errors in 400 records reaches about 1%. Use `--intervals`.
- The matchers always pick a best candidate. When the true provider is in neither the registry nor the pool, the best candidate is a look-alike, and the system can only avoid a wrong merge by abstaining. `ensemble-guarded` is a first attempt at detecting this. At a 0.95 threshold it makes about 40% fewer wrong merges than ensemble-plus at the harsh stress level (0.80% against 1.38%), but no fewer at the realistic level (0.94% against 0.90%), and both are above the 0.5% target there. At 0.85 it gains little at the realistic level. On clean data it makes wrong merges where the rules make none, and it is trained on degradations that are guesses.
- `ensemble-llm` is measured on three seeds at two thresholds and `embedding` on one clean-data run (see [Azure OpenAI](#azure-openai)). The adjudicator can only help where the true provider is among the candidates, and it cannot fix a wrong merge caused by the true provider being absent from both references.
- Weights and blocking keys are hand-set, not learned.
- Only the primary practice location of each provider is matched. NPPES lists secondary locations in a separate file (`pl_pfile_*.csv`) that the reader does not use, so a record at a provider's second office may not find them. Two different people with the same name at one address are told apart only by the margin: the app answers neither and leaves both for review.
- `npifinder` matches record against reference. It does not group providers or keep IDs stable between runs; `npifinder-canonical` does both (see [Provider directory and Fabric demo](#provider-directory-and-fabric-demo)).
- The synthetic test is easier than real life in two ways: the registry holds every true provider with clean details, and each hidden-NPI record's provider has at least one other record with a valid NPI in the pool. Real NPPES data and real pools will score lower.
- A deactivated NPI is still matched, but the answer is flagged: the results table gains a `deactivated` column that counts answers pointing at an NPI whose registry `status` is `deactivated`, and `flag_deactivated` adds an `npi_deactivated` column to the decisions (also written by `--output-dir`). Those answers should go to review. The monthly NPPES file holds almost no deactivated providers (the 5% sample used here has none), so this stays at 0 unless the registry has them.
- The NPPES reader takes the first taxonomy code of each provider, which is usually but not always the primary one.
- The code is under the MIT licence (see `LICENSE`). Check that it is the one your organisation requires before publishing.
