# npi-finder

Compare approaches for recovering a provider's missing or invalid NPI, and measure each one the way an acceptance test would: by how many records get an NPI, and how many of those are wrong.

The code is small on purpose. Each approach is a *matcher* that proposes the best NPI for a record with a score. A separate step decides whether to accept it or abstain, so you can change the threshold without rerunning matching.

## Approaches

| Name | What it does |
| --- | --- |
| `registry` | Scores each record against a registry such as NPPES (one row per NPI) and takes the best match. |
| `pool` | Copies an NPI from other source records that already carry a valid one (checked by NPI check digit). |
| `ensemble` | Runs both and adds a small bonus when they propose the same NPI. A tie seen by the matcher behind the winner limits the margin. |
| `ensemble-plus` | The ensemble with a better rule scorer: a different suffix or middle initial rules a candidate out, and a provider who moved or changed name is still matched when the other fields agree (score capped at 0.9). |
| `ensemble-guarded` | The ensemble-plus predictions, but `score` is a learned estimate of the chance each one is right (not calibrated on real data), so a higher threshold means a more cautious system. Its margin is always 1, so `--min-margin` has no effect on it. Trained without hand labels from pool records that already carry a valid NPI, degraded at several levels (see `abstain.py`). Experimental: see [docs/results.md](docs/results.md#learned-accept-or-abstain-ensemble-guarded). |
| `ml-labelled` | The same registry-plus-pool ensemble, but pairs are scored by a classifier trained on `labelled_pairs.csv` (hand-labelled match / non-match pairs). |
| `ml-distant` | Same, but trained without hand labels: records that already carry a valid NPI are matches for their registry row, and look-alikes with other NPIs are non-matches. |

Choose the classifier for the `ml-*` approaches with `--model logreg` (default) or `--model gbm`.

Scoring (`scoring.py`) is a weighted mean of last name, first name (nickname and initial aware), street, phone, suffix, specialty and ZIP, with weights 3, 2, 2, 2, 1.5, 1 and 0.5. Fields missing on either side are skipped. `ensemble-plus` also compares middle initials. A record is only compared with rows that share a cheap blocking key (same state and first three letters of the surname, same state and both initials, same phone, or same ZIP and house number), and rows in a different state are dropped.

Scores run from 0 to 1 (the ensemble's agreement bonus is capped at 1). A prediction is accepted only if its **score** is at least `--threshold` and its **margin** over the best candidate with a different NPI is at least `--min-margin`. Otherwise the record is left without an NPI.

## Code layout

| Module | Role |
| --- | --- |
| `npi.py` | NPI check-digit validation |
| `normalize.py` | Cleans names, addresses and phones into comparable form |
| `scoring.py` | Rule-based pair scoring (`pair_score`, `pair_score_plus`, `rule_scorer`) |
| `matchers.py` | Blocking index, `ReferenceMatcher`, registry and pool matchers, `EnsembleMatcher` |
| `abstain.py` | `GuardedMatcher`: estimates whether each prediction is right, trained on degraded copies of the verified records |
| `learned.py` | Classifier-based scorer (`LearnedScorer`) and the two ways of building training pairs |
| `evaluate.py` | `decide` (threshold and margin), `metrics`, `threshold_sweep`, `confidence_intervals`, and the tuning split (`split_records`, `choose_operating_point`) |
| `stress.py` | Degrades the registry, pool and test records (seeded) to test against messier data |
| `pipeline.py` | `build_matcher` (approach name to matcher) and data loading |
| `cli.py` | The `npifinder` command |

## Setup

Python 3.10 or newer. The runtime dependencies are pandas, rapidfuzz and scikit-learn (pinned in `pyproject.toml`; `requirements.txt` mirrors them).

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest
```

Checks (the `dev` extra installs all of these, including `pandas-stubs`, which pyright and mypy need to understand pandas; keep its version in step with your pandas):

```bash
python -m ruff check . && python -m ruff format --check .
python -m pyright     # strict mode, configured in pyproject.toml
python -m mypy .
python -m pytest
```

Pylance picks up the same strict settings from `pyproject.toml`. Select the `.venv` interpreter so it can see the pandas stubs; without them it reports pandas calls as unknown. `evaluate.py` and the tests relax three "unknown type" checks (see the comment at the top of each file) because some pandas-stubs releases leave `DataFrame.copy`, `merge` and `groupby` untyped.

## Data

Put these CSVs in `data/` (they are git-ignored; the synthetic dataset zip contains them): `source_records.csv`, `npi_registry.csv`, `hidden_npi_test.csv`, `no_npi_test.csv` and `answer_key.csv`. `ml-labelled` also needs `labelled_pairs.csv`. Other files in the zip, such as `pool_truth.csv`, are not read. Use `--data-dir` to read from somewhere else.

## Run

```bash
npifinder                                   # all approaches, both test files
npifinder --approaches ensemble --slice case_type --sweep   # also: --slice quality_tier
npifinder --approaches ml-distant ml-labelled --model gbm
npifinder --stress realistic --intervals       # messier data, with 95% intervals (levels: none, mild, realistic, harsh)
npifinder --stress realistic --tune            # pick threshold and margin on half the records, report on the rest
npifinder --approaches ensemble-plus ensemble-guarded --stress realistic --threshold 0.95   # rules against the learned accept-or-abstain
npifinder --threshold 0.9 --output-dir outputs   # also writes one predictions CSV per approach and test
```

Metrics: `coverage` (records given an NPI), `precision` (correct among those), `correct_rate` (correct among all records), `wrong_rate` (wrong NPIs among all records, the costly error).

## Results on the synthetic data (threshold 0.85, margin 0.03)

Re-run on 14 December 2026 with Python 3.13, pandas 3.1.2, scikit-learn 1.10 and rapidfuzz 3.14: every figure below and in `docs/results.md` reproduces.

For how to read these numbers, where each approach fails and why they are optimistic, see [docs/results.md](docs/results.md).

| Approach | Test | Coverage | Precision | Wrong rate |
| --- | --- | --- | --- | --- |
| registry | hidden NPI | 95.3% | 100% | 0.0% |
| registry | no NPI | 93.0% | 100% | 0.0% |
| pool | hidden NPI | 93.2% | 100% | 0.0% |
| pool | no NPI | 77.3% | 96.6% | 2.7% |
| ensemble | hidden NPI | 96.0% | 100% | 0.0% |
| ensemble | no NPI | 91.7% | 100% | 0.0% |
| ensemble-plus | hidden NPI | 97.3% | 100% | 0.0% |
| ensemble-plus | no NPI | 93.3% | 100% | 0.0% |
| ensemble-guarded | hidden NPI | 99.3% | 98.7% | 1.3% |
| ensemble-guarded | no NPI | 95.3% | 99.7% | 0.3% |
| ml-distant (logreg) | hidden NPI | 95.8% | 100% | 0.0% |
| ml-distant (logreg) | no NPI | 90.3% | 100% | 0.0% |
| ml-labelled (logreg) | hidden NPI | 95.5% | 98.7% | 1.3% |
| ml-labelled (logreg) | no NPI | 88.0% | 99.2% | 0.7% |

The learned matchers do not beat the rule-based ensembles on this data; see [docs/results.md](docs/results.md#learned-matchers) for both models and why. `ensemble-guarded` answers the most records on clean data but makes the only wrong merges among the rule-based approaches there (see its section in the same file); its value shows on messy data, under `--stress`.

`--stress` degrades the registry (providers removed, or given a stale address), the pool (a provider's other records lose their NPI) and the test records (typos, missing phone and street). It prints the share of test records whose true NPI is still reachable, which is the ceiling for correct rate. See [docs/results.md](docs/results.md#stress-test-messier-data) for what it shows: the ranking holds, but wrong merges rise well above the 0.5% target.

Read these with care. In the synthetic data the registry rows are clean copies of the true provider details, which makes the registry approach look better than it would against real NPPES. The weak spots show when you slice with `--slice case_type`: relatives at the same address and providers who moved score worst.

## Add your own approach

Write a class with a `name` and a `predict(records)` method that returns the columns in `matchers.PREDICTION_COLUMNS` (`record_id`, `predicted_npi`, `score`, `margin`, `method`), register it in `pipeline.build_matcher`, and add its name to `APPROACHES`. To plug a trained scorer into the existing candidate search instead, pass a `scorer` (a function from a record and its candidates to one score each) to `ReferenceMatcher`; `learned.LearnedScorer` is an example. Candidates not yet tried include a Fellegi-Sunter model (for example Splink), an LLM adjudicator for the borderline cases the margin rule rejects, embedding-based candidate retrieval, and a better "not in the reference" check. `.env.example` lists the Azure OpenAI settings the adjudicator and an embedding retrieval step would need (a small chat model such as gpt-5.4-mini, and text-embedding-3-small); nothing in the code reads it yet.

## Limits

- Synthetic data only. Nothing here has been run against real NPPES or Perspecta data. `--stress` makes the data messier in controlled ways, but its levels are guesses, not measurements of real data.
- On a sample of a few hundred records, "0 wrong" does not show the 0.5% target is met: the 95% interval for zero errors in 400 records reaches about 1%. Use `--intervals`.
- The matchers always pick a best candidate. When the true provider is in neither the registry nor the pool, the best candidate is a look-alike, and the system can only avoid a wrong merge by abstaining. `ensemble-guarded` is a first attempt at detecting this. At a 0.95 threshold it makes about a third fewer wrong merges than ensemble-plus at the realistic stress level (0.61% against 0.90%) and about half as many at the harsh level, and both are still above the 0.5% target. At 0.85 it gains nothing at the realistic level. On clean data it makes wrong merges where the rules make none, and it is trained on degradations that are guesses.
- Weights and blocking keys are hand-set, not learned.
- Matching is record against reference. It does not cluster providers or keep IDs stable between runs.
- The synthetic test is easier than real life in two ways: the registry holds every true provider with clean details, and each hidden-NPI record's provider has at least one other record with a valid NPI in the pool. Real NPPES data and real pools will score lower.
- Deactivated NPIs are not treated differently. A record can be matched to an NPI that is no longer active.
- The code is under the MIT licence (see `LICENSE`). Check that it is the one your organisation requires before publishing.
