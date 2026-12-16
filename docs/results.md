# Understanding the results

This page explains what `npifinder` reports, what the numbers on the synthetic data mean, and how far to trust them. All figures come from the default run (`npifinder`, threshold 0.85, margin 0.03) on the original synthetic dataset (a small registry of invented providers, from the dataset zip). A registry built from real NPPES with `npifinder-data` gives different figures, which the README lists under "Real registry data". They show how the approaches compare. They are not a forecast for real Perspecta data. The main results, threshold sweep, learned-matcher and stress tables were regenerated on 16 December 2026 (Python 3.13, pandas 3.1.2, scikit-learn 1.10, rapidfuzz 3.14) and the figures here match that run. The tie-order, case-type and recall tables were re-run the same day and match. All tables that can run offline were run again after one provider's surname was changed in the demo data (Margaret K Reddy, NPI 2314295496, is now Margaret K Reynolds in the registry, the pool and the no-NPI test file). That moved some no-NPI figures by one record (0.3 points); the figures below are from the new run. The Azure tables need live deployments and were measured before the change, so they have not been re-run: on the same data their ensemble-plus no-NPI column would be up to 0.3 points higher.

## What is being tested

Each test record is a provider record whose NPI is not usable. The tool tries to recover the correct NPI from the other fields (name, address, phone, specialty). There are two test files:

| Test | How it was made | What it stands for |
| --- | --- | --- |
| `hidden_npi` | Records that had a valid NPI, with the NPI blanked | The SOW's hidden-NPI test |
| `no_npi` | Records that genuinely have a missing or invalid NPI | The real situation (about 31% of records) |

The correct answers sit in `answer_key.csv` and are never used by the matchers. The sample has 400 hidden-NPI and 300 no-NPI records.

## The approaches

- **registry:** compares each record with a registry (a stand-in for NPPES) and takes the best match.
- **pool:** copies the NPI from other source records that look like the same provider and already carry a valid NPI.
- **ensemble:** runs both. An NPI that both propose gets a small bonus, and the score is capped at 1. If any matcher behind the winning NPI had a near-tie at the top, the ensemble's margin is capped by it, so agreement from a second matcher cannot hide a tie.
- **ensemble-plus:** the same ensemble with a smarter rule scorer (see [Rule improvements](#rule-improvements)).
- **ensemble-guarded:** the ensemble-plus predictions with a learned estimate of "is this one right?" in place of the score (see [Learned accept-or-abstain](#learned-accept-or-abstain-ensemble-guarded)).
- **ensemble-llm** and **embedding:** opt-in approaches that call Azure OpenAI (see [Azure OpenAI approaches](#azure-openai-approaches)). `ensemble-llm` has been measured on three seeds at two thresholds; `embedding` has one run on clean data.
- **ml-labelled** and **ml-distant:** the same registry-plus-pool ensemble, but each pair of records is scored by a trained classifier instead of the hand-set weights (see [Learned matchers](#learned-matchers)).

## How a decision is made

Each approach proposes its best NPI with two numbers:

- **score** (0 to 1): how closely the record matches the candidate.
- **margin**: the gap between the best candidate and the best candidate with a *different* NPI.

The tool keeps the NPI only if the score is at least `--threshold` (0.85) and the margin is at least `--min-margin` (0.03). Otherwise it leaves the record without an NPI. Abstaining is deliberate: a wrong NPI is worse than a missing one.

## The metrics

| Metric | Meaning |
| --- | --- |
| `records` | Test records in the group |
| `coverage` | Share of records that were given an NPI |
| `precision` | Of the records given an NPI, the share that is correct |
| `correct_rate` | Correct NPIs as a share of all records |
| `wrong_rate` | Wrong NPIs as a share of all records. The SOW's wrong-merge target is at most 0.5%, so this is the number to watch. |

`wrong_rate` and `precision` are two views of the same errors. Coverage is how much you gave up to stay safe.

## Headline results

| Approach | Test | Coverage | Precision | Correct rate | Wrong rate |
| --- | --- | --- | --- | --- | --- |
| registry | hidden_npi | 95.3% | 100% | 95.3% | 0.0% |
| registry | no_npi | 93.0% | 100% | 93.0% | 0.0% |
| pool | hidden_npi | 93.2% | 100% | 93.2% | 0.0% |
| pool | no_npi | 77.7% | 96.6% | 75.0% | 2.7% |
| ensemble | hidden_npi | 96.0% | 100% | 96.0% | 0.0% |
| ensemble | no_npi | 92.0% | 100% | 92.0% | 0.0% |
| ensemble-plus | hidden_npi | 97.3% | 100% | 97.3% | 0.0% |
| ensemble-plus | no_npi | 93.7% | 100% | 93.7% | 0.0% |
| ensemble-guarded | hidden_npi | 99.3% | 98.7% | 98.0% | 1.3% |
| ensemble-guarded | no_npi | 96.0% | 99.3% | 95.3% | 0.7% |

The learned matchers are in [their own section](#learned-matchers). `ensemble-guarded` has the highest coverage here, and the only wrong merges among the rule-based approaches on clean data (see [its section](#learned-accept-or-abstain-ensemble-guarded)).

What to take from it:

1. **ensemble-plus is the best of the rule-based approaches, and made no wrong merges on either test.** It answers more records than the plain ensemble (97.3% vs 96.0% on hidden-NPI, 93.7% vs 92.0% on no-NPI).
2. **The registry alone is almost as good in this data.** It gets 93.0% on no-NPI with no errors. That is because the synthetic registry is clean and complete, and the source records are copies of its details with noise added. A registry built from real NPPES does not change that (the registry alone scores 98.0% and 95.3% there, see the README), because the records are still generated from it. Only real source records would show whether the pool and the ensemble matter more.
3. **Pool alone is risky on records with no NPI.** It leaves almost a quarter of them blank and gets 2.7% of all records wrong. It copies from other records, and messy records have fewer clean partners.
4. **The no-NPI test is somewhat harder.** Every approach scores lower on it than on hidden-NPI. The gap is small here, so do not expect it to stay small on real data.

## A fix that changed these numbers

An earlier version of this page showed the ensemble at 97.5% correct with 0.3% wrong. That figure was partly luck. When a matcher saw two different NPIs with exactly the same score, it picked one by the order it happened to read the data, and the ensemble then treated that pick as a clear win if the other matcher agreed. Four test records (one hidden-NPI, three no-NPI) flipped between wrong, right and "sure" depending on that order.

The ensemble now (1) breaks ties by NPI, so the same input always gives the same output, and (2) caps its margin by the margins of the matchers backing the winner, so a tie seen by one matcher is not erased by agreement. Shuffling the reference data no longer changes any ensemble prediction.

Step (2) has a choice in it. With `margin_rule="max"`, one confident backing matcher is enough. With `margin_rule="min"` (the default), any backing matcher that saw a close rival blocks the answer. The second is safer because a matcher that has never seen the rival (for example the pool has only one of two relatives) is not evidence that the rival is absent. The cost is coverage:

| Ensemble | margin_rule | hidden_npi correct / wrong | no_npi correct / wrong |
| --- | --- | --- | --- |
| ensemble | max | 96.0% / 0.0% | 93.7% / 0.7% |
| ensemble | min | 96.0% / 0.0% | 92.0% / 0.0% |
| ensemble-plus | max | 97.3% / 0.0% | 95.3% / 0.7% |
| ensemble-plus | min | 97.3% / 0.0% | 93.7% / 0.0% |

"max" gains 1.6 points of coverage on no-NPI and costs 2 wrong merges out of 300, which is over the SOW's 0.5% target. The documented results use "min". This is the choice to revisit when you know the real cost of a missed match against a wrong merge.

The command line does not expose this setting. To reproduce the table, build the ensemble in Python:

```python
from pathlib import Path
from npifinder.matchers import EnsembleMatcher, pool_matcher, registry_matcher
from npifinder.pipeline import load_data_dir
from npifinder.scoring import rule_scorer

data = load_data_dir(Path("data"))
scorer = rule_scorer(plus=True)  # omit for the plain ensemble
matcher = EnsembleMatcher(
    [
        registry_matcher(data["npi_registry"], scorer),
        pool_matcher(data["source_records"], scorer),
    ],
    margin_rule="max",
)
```

## Where each approach struggles

Splitting the plain ensemble and ensemble-plus by the kind of record (`--slice case_type`), correct rate, hidden_npi then no_npi:

| Case type | ensemble | ensemble-plus |
| --- | --- | --- |
| standard | 99.1% / 99.4% | 99.1% / 99.4% |
| same name, different person | 100% / 100% | 100% / 100% |
| group practice (shared address and phone) | 97.0% / 92.7% | 99.0% / 93.9% |
| name change | 94.1% / 77.8% | 100% / 77.8% |
| moved provider | 82.4% / 50.0% | 94.1% / 71.4% |
| relatives at the same address | 56.2% / 65.2% | 56.2% / 69.6% |

- **Providers who moved** were the weakest group and improved most. Their records carry old and new addresses, and the address is a strong signal.
- **Name changes** improved on hidden-NPI. On no-NPI the group is only 9 records, and the two that remain blank have too little other evidence.
- **Relatives at the same address** (for example Sr and Jr) are still mostly left blank (no wrong answers now). This is right: when a record has no suffix, no middle initial and a missing specialty, nothing in it separates the father from the son.

The groups are small (9 to 23 records for the hard cases), so one record moves a percentage a lot. Treat these as pointers to where to look, not as measurements.

## The threshold

`npifinder --sweep` reruns the decision at several thresholds. For ensemble-plus, moving the threshold from 0.75 to 0.95 changes the no-NPI correct rate from 94.0% to 91.3%, and the wrong rate stays at 0.0%. The margin rule does most of the work of keeping errors down. For pool alone on the no-NPI test, a higher threshold helps clearly: the wrong rate falls from 3.3% at 0.75 to 1.0% at 0.95, at the cost of coverage (79.3% to 71.0%).

When you run this on real data, choose the threshold from this trade-off, using a labelled sample that was not used to build the matcher.

## Rule improvements

Three changes target the weakest groups. Each is a separate switch in `scoring.pair_score_plus`, and `ensemble-plus` turns them on.

1. **Moved providers.** A provider who moves keeps their name, specialty and suffix. If the street and phone both disagree but the name fields agree strongly, the location is set aside and the score comes from the name fields, capped at 0.9. The cap means the score passes the usual 0.85 threshold only when everything else agrees almost perfectly.
2. **Name changes.** A provider who changes name keeps their address and phone. If the surname disagrees but the first name and the place agree, the surname is set aside, with the same cap.
3. **Relatives.** Different suffixes (Sr vs Jr) or different middle initials give a score of 0 instead of a slightly lowered average. A different specialty also switches off the first two rules, because it is evidence of a different person.

The rules only apply when exactly one group disagrees. If the name and the place both disagree, there is no explanation and the normal score stands.

Effect on the ensemble (default margin rule): +1.3 points correct on hidden-NPI and +1.6 on no-NPI, with no wrong merges. Moved providers on no-NPI went from 50% to 71% correct. The vetoes changed nothing on this data, because the old scorer already left these pairs below the margin. They are a guard for cases where a suffix or middle initial is the only thing that differs.

**These rules were written after looking at how the synthetic data is built.** The generator makes name changes keep the address and moves keep the name, which is also how real providers behave, but the real mix of cases and noise will differ. Treat the gain as evidence that the idea works, not as a number to expect. The rules should be checked against a real labelled sample, and the 0.9 cap tuned there.

## Learned matchers

The rule-based matchers score a pair of records with a weighted average of field similarities (name, street, phone, and so on) whose weights were set by hand. The learned matchers keep the same similarity features, plus a "this field is missing" flag for each, and let a classifier decide how to combine them. The classifier's probability replaces the weighted average. Candidate search, the margin rule and the threshold are unchanged, so the comparison isolates the scoring step.

There are two ways to get training labels:

- **ml-labelled** trains on the 500 hand-labelled hard-case pairs (`labelled_pairs.csv`, 284 matches and 216 non-matches). This mirrors what the SOW says Optimus would receive.
- **ml-distant** needs no hand labels. A source record that already has a valid NPI is a known match for the registry row with that NPI, and its most similar registry rows with other NPIs are non-matches. A small share of source NPIs belong to the wrong provider, so these labels are slightly noisy. This is the approach that could use the roughly 9-10% of verified records at scale.

Two classifiers are available with `--model`: `logreg` (logistic regression, simple and stable) and `gbm` (gradient-boosted trees, more flexible).

Results at the default threshold and margin:

| Approach | Model | hidden_npi correct / wrong | no_npi correct / wrong |
| --- | --- | --- | --- |
| ensemble (rules) | - | 96.0% / 0.0% | 92.0% / 0.0% |
| ensemble-plus (rules) | - | 97.3% / 0.0% | 93.7% / 0.0% |
| ml-labelled | logreg | 94.3% / 1.3% | 87.3% / 0.7% |
| ml-labelled | gbm | 90.0% / 1.0% | 81.3% / 1.7% |
| ml-distant | logreg | 95.8% / 0.0% | 90.7% / 0.0% |
| ml-distant | gbm | 96.3% / 1.0% | 92.0% / 0.7% |

What to take from it:

1. **No learned matcher beats the rule-based ones.** The best, ml-distant with logistic regression, is level with the plain ensemble on hidden-NPI and about 1.3 points lower on no-NPI. It is 1.5 to 3 points below ensemble-plus. The tree model trained on the 500 labelled pairs makes wrong merges (1.0% on hidden-NPI, 1.7% on no-NPI), which is above the 0.5% target. Trained on records that already have an NPI, logistic regression makes none, but the tree model makes 1.0% and 0.7%.
2. **500 labelled pairs are not enough here.** ml-labelled is the weakest in every row. It sees few examples of each hard case, and the 500 pairs are a sample of hard cases rather than of the whole population.
3. **Learning from records that already have an NPI works better than learning from 500 pairs.** ml-distant had thousands of training pairs for free. The risk is that those records are the easy 9-10% of the data, so the model may not learn the hard cases well.
4. **Trees are less safe than logistic regression at this data size.** More flexible models give more confident scores on borderline pairs, which is the wrong direction when a wrong merge costs more than a missed match.
5. **The learned scorers do not use the new rules.** They have no veto and no "one thing changed" logic, so they also lose where ensemble-plus gains. Giving them the same features (middle initial, an explained-change flag) is a natural next step.

These are single runs on about 700 test records, and one record is 0.25 to 0.33 points. Differences of 1 to 2 points are within what a different random sample could change. The trees are trained on data in a different order on each shuffle, so a handful of predictions can change between runs.

## Stress test: messier data

Everything above uses a clean registry and a pool where every provider has a partner record with a valid NPI. `--stress` removes that comfort in controlled, seeded ways (see `stress.py`). The answer key is unchanged, so a record whose true NPI has been removed from both references can only be answered wrongly, and the right behaviour there is to abstain.

| Level | Providers removed from registry | Stale registry rows | Providers whose pool records lose their NPI | Name typos | Phone and street blanked | True NPI still reachable |
| --- | --- | --- | --- | --- | --- | --- |
| none | 0% | 0% | 0% | 0% | 0% | 100% |
| mild | 5% | 5% | 10% | 5% | 10% | 99.4% |
| realistic | 15% | 15% | 30% | 10% | 25% | 94.4% |
| harsh | 30% | 30% | 50% | 20% | 40% | 83.2% |

The levels are guesses at what real NPPES and a messy pool might look like. They are not measured from real data. "Reachable" is an upper bound on correct rate, because a record whose true NPI is in neither reference cannot be answered correctly. Figures below are means over three seeds (0, 1, 2) at the default threshold and margin; the worst-seed wrong rate is in brackets for the two rule ensembles.

Correct rate, hidden_npi / no_npi:

| Approach | none | mild | realistic | harsh |
| --- | --- | --- | --- | --- |
| registry | 95.3% / 93.0% | 85.6% / 84.1% | 72.4% / 70.2% | 54.3% / 54.0% |
| pool | 93.2% / 75.0% | 84.7% / 67.8% | 65.9% / 52.9% | 48.2% / 36.4% |
| ensemble | 96.0% / 92.0% | 94.4% / 90.2% | 88.8% / 81.2% | 74.3% / 68.6% |
| ensemble-plus | 97.3% / 93.7% | 96.4% / 92.5% | 92.4% / 85.2% | 80.7% / 72.3% |
| ml-labelled | 94.3% / 87.3% | 83.8% / 76.4% | 63.9% / 54.3% | 41.3% / 36.4% |
| ml-distant | 95.8% / 90.7% | 85.8% / 79.1% | 65.0% / 56.7% | 42.5% / 37.9% |

Wrong rate, hidden_npi / no_npi:

| Approach | none | mild | realistic | harsh |
| --- | --- | --- | --- | --- |
| registry | 0.0% / 0.0% | 0.3% / 0.1% | 0.5% / 1.2% | 1.1% / 1.9% |
| pool | 0.0% / 2.7% | 0.7% / 3.4% | 2.7% / 4.8% | 3.6% / 5.7% |
| ensemble | 0.0% / 0.0% | 0.1% / 0.4% | 0.7% / 1.6% (1.0% / 2.0%) | 2.3% / 2.9% (3.0% / 3.3%) |
| ensemble-plus | 0.0% / 0.0% | 0.1% / 0.6% | 0.7% / 2.6% (1.0% / 2.7%) | 2.8% / 3.6% (3.3% / 4.3%) |
| ml-labelled | 1.3% / 0.7% | 1.0% / 0.8% | 0.7% / 0.6% | 0.7% / 1.3% |
| ml-distant | 0.0% / 0.0% | 0.0% / 0.1% | 0.2% / 0.3% | 0.6% / 0.9% |

What to take from it:

1. **The ranking holds.** ensemble-plus has the highest correct rate at every level, then the plain ensemble, then registry, then pool. The pool loses the most among the rule-based approaches, because its references vanish when a provider's other records lose their NPI.
2. **The wrong-merge target is not met once the data is messy.** At the realistic level the ensembles make 0.7% wrong merges on hidden-NPI and 1.6% to 2.6% on no-NPI, against a target of 0.5%. The clean-data result of "0 wrong" came from clean data, not from a safe method.
3. **Most wrong merges are cases where the true provider is not in the references.** For ensemble-plus at the realistic level, 6 to 11 of the 9 to 12 wrong merges per seed (about 700 records) have a true NPI that neither the registry nor the pool contains. The matcher picks the closest look-alike, and the score and margin are high enough to accept it. The score and margin only say how much the best candidate beats the others. They do not say whether any candidate is the right one.
4. **The learned matchers are safer but answer far fewer records.** ml-distant keeps wrong merges at 0.2% to 0.3% at the realistic level, but only answers about 56% to 65% of records correctly, probably because its probabilities fall when a street or phone is missing, which its training pairs rarely show (not tested). The rule ensembles answer more but make more wrong merges. Neither is acceptable by itself.
5. **Changing the threshold does not fix it.** Using `--tune` (threshold and margin chosen on half the records, results reported on the other half), ensemble-plus at the realistic level (seed 0) still makes 1.5% (hidden-NPI) and 1.4% (no-NPI) wrong merges on the locked half. A 0.5% budget is under one error in a 150-record tuning half, so it cannot be tuned reliably there, and a higher threshold does not help when the look-alike matches well.

## Learned accept-or-abstain (ensemble-guarded)

The stress test showed that most wrong merges are look-alikes accepted because the true provider is not in the references. `ensemble-guarded` tries to catch them. It keeps the ensemble-plus predictions but replaces the score with a classifier's estimate of the chance the prediction is right. The classifier sees what the rules throw away: the total weight of the fields that could be compared, how many of them agree, how many registry rows share the surname and state, whether the registry and the pool propose the same NPI, and whether the record has any phone or street.

It needs no answer key. Up to 3000 pool records that already carry a valid NPI are treated as test records: their NPI is hidden, they leave the pool, and the data is degraded at each of the four stress levels. The hidden NPI says whether the matcher was right. In this evaluation the NPIs of the test providers are kept out of training. Building it takes a few seconds.

Mean of seeds 0, 1, and 2 over both test files (700 records, weighted by record count), correct rate / wrong rate. Every figure comes from `npifinder --approaches ensemble-plus ensemble-guarded --stress LEVEL --seed N --threshold T` with the default margin of 0.03 (the guarded matcher's margin is always 1, so the margin rule changes nothing for it):

| Level | ensemble-plus, threshold 0.85 | ensemble-plus, threshold 0.95 | guarded, threshold 0.85 | guarded, threshold 0.95 |
| --- | --- | --- | --- | --- |
| none | 95.8% / 0.00% | 94.7% / 0.00% | 96.8% / 1.04% | 92.0% / 0.87% |
| mild | 94.8% / 0.29% | 92.3% / 0.14% | 95.1% / 0.95% | 91.8% / 0.36% |
| realistic | 89.3% / 1.48% | 82.7% / 0.90% | 89.3% / 1.40% | 84.3% / 0.67% |
| harsh | 77.1% / 3.11% | 66.1% / 1.38% | 76.3% / 1.83% | 66.4% / 0.79% |

What to take from it:

1. **It helps mostly under heavy degradation.** At the harsh level and a 0.95 threshold guarded makes about 40% fewer wrong merges than ensemble-plus (0.79% against 1.38%) at the same correct rate. At the realistic level it gains less: 0.67% against 0.90% wrong at 0.95 (with a 1.6 point higher correct rate) and 1.40% against 1.48% at 0.85. At 0.85 and the harsh level the fewer wrong merges (1.83% against 3.11%) come with 0.8 points less correct rate.
2. **It does not reach the 0.5% target** at the realistic or harsh levels, and **it is worse on clean data**: 0.9% to 1.0% wrong merges where the rules make none, and up to 2.7 points lower correct rate at 0.95 (clean data). It learns a balance between the conditions it was trained on. When the real data is cleaner than the training mix, it will be over-cautious in some places and still make wrong merges in others; when it is messier, it will not be cautious enough.
3. **The gain from not needing an answer key has a price.** An earlier experiment (not part of the command line) trained the classifier on half of the test records themselves and reached 0.4% wrong at 87.0% correct at the realistic level and a 0.95 threshold. The version here, which learns only from the pool, reaches 0.67% at 84.3%. Expect real-data results to fall short of the in-distribution numbers in the same way.
4. **What this does and does not show.** The training conditions are the stress levels, which are guesses. A classifier trained only on clean data was far worse, with wrong merges of 5% at the realistic level in one split, so the guesses matter. Real verified records, degraded in ways measured from real NPPES data, are the proper next step.

## Azure OpenAI approaches

`ensemble-llm` and `embedding` call Azure OpenAI deployments (setup in the README). Both deployments passed `npifinder --check-azure` (1536-dimension embeddings, structured chat reply). Below are the measured runs, on the author's deployments; the chat model is whatever `AZURE_OPENAI_CHAT_DEPLOYMENT` pointed at, and the figures should be repeated on your own before anyone relies on them. They used the shipped prompt and the default settings (3 candidates, minimum score 0.5, confidence scores 0.95 / 0.80 / 0.50); any change to those in `.env` changes the results.

**ensemble-llm against ensemble-plus**, `--stress realistic`, seeds 0, 1 and 2, margin 0.03, with the shipped prompt (correct rate / wrong rate, 400 hidden-NPI and 300 no-NPI records per seed):

| Threshold, test | Seed | ensemble-plus | ensemble-llm |
| --- | --- | --- | --- |
| 0.85, hidden_npi | 0 | 91.2% / 1.0% | 92.5% / 1.0% |
| 0.85, hidden_npi | 1 | 92.2% / 0.5% | 93.2% / 0.5% |
| 0.85, hidden_npi | 2 | 93.8% / 0.5% | 95.3% / 0.5% |
| 0.85, no_npi | 0 | 84.3% / 2.7% | 85.3% / 2.7% |
| 0.85, no_npi | 1 | 83.3% / 2.7% | 84.7% / 2.7% |
| 0.85, no_npi | 2 | 87.0% / 2.3% | 88.7% / 2.3% |
| 0.95, hidden_npi | 0 | 86.0% / 0.7% | 87.3% / 0.7% |
| 0.95, hidden_npi | 1 | 87.3% / 0.5% | 89.5% / 0.5% |
| 0.95, hidden_npi | 2 | 86.8% / 0.5% | 89.7% / 0.5% |
| 0.95, no_npi | 0 | 77.7% / 1.0% | 80.0% / 1.0% |
| 0.95, no_npi | 1 | 74.0% / 1.7% | 78.0% / 1.7% |
| 0.95, no_npi | 2 | 79.7% / 1.3% | 83.3% / 1.7% |

Each run used 52 to 118 model requests, one per borderline record (more at 0.95, where more records are borderline). The gain is positive in all 12 comparisons: about 1 to 1.5 points at 0.85 and 2 to 3 points at 0.95 (means below). The wrong rate is unchanged in 11 of the 12 comparisons and one record higher in the other (seed 2, 0.95, no-NPI). Each run's intervals overlap, but they are unpaired; the consistent direction across seeds and thresholds is the stronger evidence, and the gain is still a few records per run.

Mean over the three seeds, correct rate / wrong rate, for the prompts tried:

| Threshold, test | ensemble-plus | earlier draft prompt | shipped prompt |
| --- | --- | --- | --- |
| 0.85, hidden_npi | 92.4% / 0.67% | 94.1% / 0.67% | 93.7% / 0.67% |
| 0.85, no_npi | 84.9% / 2.57% | 86.3% / 2.77% | 86.2% / 2.57% |
| 0.95, hidden_npi | 86.7% / 0.57% | 90.1% / 0.67% | 88.8% / 0.57% |
| 0.95, no_npi | 77.1% / 1.33% | 81.4% / 1.67% | 80.4% / 1.47% |

The earlier draft prompt had the same strict rules (default to none, look-alike and disambiguator rules) but no confidence rubric and no "listed first" warning; it added about one wrong merge per run on no-NPI. The shipped prompt (`prompts/adjudicator_system.txt`) adds a rubric for high, medium and low confidence, tells the model the true provider may not be listed, and treats a missing value as unknown. It matches `ensemble-plus` on wrong merges and keeps most of the gain, at a cost of up to about 1 point of correct rate against the draft. The difference between the two prompts is 0 to 7 records per run and the model is not deterministic, so read it as "at least as safe, slightly less recall", not as a measured ranking. The very first run (seed 0, 0.85, an even shorter prompt) gave 93.0% / 1.0% and 85.3% / 3.0%.

**embedding alone**, clean data, threshold sweep, hidden_npi / no_npi correct / wrong:

| Threshold | hidden_npi | no_npi |
| --- | --- | --- |
| 0.75 | 93.5% / 0.5% | 85.7% / 2.7% |
| 0.85 | 91.5% / 0.0% | 82.0% / 1.7% |
| 0.90 | 84.0% / 0.0% | 69.7% / 0.7% |
| 0.95 | 76.7% / 0.0% | 57.7% / 0.0% |

On clean data it is below the rule ensembles (ensemble-plus: 97.3% and 93.7% with no wrong merges at 0.85), and its wrong merges fall only as coverage collapses. The embedding is useful for retrieval, finding candidates the blocking keys miss, not as a replacement scorer. It has not been run under `--stress`, which is where retrieval should matter.

**What to do with this:** the gain from `ensemble-llm` is small and consistent, and the shipped prompt does not add wrong merges. [Retrieval recall](#retrieval-recall) shows the candidates are not the limit on this data, so the next questions are why records with the true NPI in the top 3 are still rejected, and what the model's `medium` answers are worth at thresholds between 0.55 and 0.80.

## Retrieval recall

Every approach chooses from a short list of candidates, so the list sets a ceiling. `npifinder --recall` (offline) reports, for each test file, how often the true NPI is in the top 1, 3, 5 and 10 candidates of the registry and pool matchers together, against the share of records whose true NPI exists anywhere in the registry or pool (the ceiling that `--stress` also prints). Mean over seeds 0 to 2 (seed 0 only for `none`), as a percentage of all records in the file:

| Stress | Test | top 1 | top 3 | top 10 | ceiling |
| --- | --- | --- | --- | --- | --- |
| none | hidden_npi | 98.0 | 100.0 | 100.0 | 100.0 |
| none | no_npi | 97.0 | 100.0 | 100.0 | 100.0 |
| mild | hidden_npi | 97.6 | 99.5 | 99.5 | 99.8 |
| mild | no_npi | 95.5 | 98.5 | 98.5 | 98.9 |
| realistic | hidden_npi | 93.8 | 95.6 | 95.6 | 95.8 |
| realistic | no_npi | 88.8 | 92.2 | 92.2 | 92.6 |
| harsh | hidden_npi | 82.8 | 84.9 | 84.9 | 85.2 |
| harsh | no_npi | 76.2 | 79.4 | 79.5 | 80.7 |

What this says about where the loss is:

- **Retrieval is not the bottleneck on this data.** The top 3 reaches the ceiling to within 0.4 points everywhere except harsh no-NPI (1.1 points, about 3 records). A second retrieval source could recover at most those few records.
- **The gap is between the top 1 and the top 3.** On realistic stress the true NPI is in the top 3 for 95.6% of hidden-NPI and 92.2% of no-NPI records, but first for only 93.8% and 88.8%. The 2 to 4 points between them are the records where ranking or judgement decides, which is what `ensemble-llm` works on.
- **Most of the remaining headroom on no-NPI is acceptance, not retrieval.** At threshold 0.85 `ensemble-llm` answers 86.2% of no-NPI records correctly, against 92.2% with the true NPI in the top 3 and 92.6% reachable. The next measurement is why those records are rejected or wrong (see `--slice case_type`).
- **These figures are for the synthetic noise.** The stress levels typo and drop fields in simple ways. Real data may defeat blocking more often, which is when embedding retrieval would earn its cost. `npifinder --recall embedding --stress realistic` measures that on your deployment (embeddings deployment only, about 36 requests): it adds the embedding source and the two sources merged by alternating ranks, for the same number of candidates as one source. It has not been run on a live deployment yet.

## Confidence intervals

`--intervals` adds 95% Wilson intervals for coverage, correct rate and wrong rate. On the clean data, ensemble-plus has a correct rate of 97.3% (95.1% to 98.5%) on hidden-NPI and 93.7% (90.3% to 95.9%) on no-NPI. The plain ensemble's intervals (93.6% to 97.5%, and 88.4% to 94.6%) overlap them. The two are compared on the same records, which makes the gap more reliable than the overlap suggests, but the gap is still 1 to 2 points on about 300 to 400 records.

Zero wrong merges in 400 records gives a 95% interval of 0% to 1.0% for the wrong rate; in 300 records it is 0% to 1.3%. Both reach above the SOW's 0.5% target. A clean "0.0%" on a test this size cannot show the target is met. It would take roughly 750 records with no errors for the interval to end at 0.5%.

## Why the numbers are optimistic

- The synthetic registry has every provider, with clean, correct details, and the records are built from those details. Real source records come from other systems and disagree with the registry in ways nobody has measured here. The stress test above shows what stale and missing entries do: correct rate falls and wrong merges rise. Using a real NPPES registry makes the registry side real but not the records.
- Each hidden-NPI record's provider has at least one other record with a valid NPI in the pool, which makes pool look better than it would on real records.
- The noise is random and simple. Real data has systematic problems that are harder.
- The test is about 700 records. It is a check of the method, not of scale. A single run at that size cannot show a 0.5% wrong rate is met (see the intervals above).
- Labels and answers come from the generator, so they are exact. Real labels will be noisier.

## What to do next

1. Run the same comparison on a real sample once Perspecta provides one. Until then, use `--stress realistic` as the working estimate and report the intervals.
2. Improve the "the true provider is not in the references" check. `ensemble-guarded` is a first version; it needs training data whose degradation is measured from real NPPES and Perspecta data, not guessed.
3. Run `embedding` under `--stress` and add its rows to the tables here, using the same seeds and `--intervals`. Run `npifinder --recall embedding --stress realistic` on a live deployment to see whether embedding retrieval finds candidates that blocking misses (offline blocking recall is in [Retrieval recall](#retrieval-recall)). Try a probabilistic record-linkage package (for example Splink) as another approach.
4. Train the learned matchers on the real verified records, and score them on a holdout that is not used for training or for choosing the threshold.
5. Report results by case type and source quality, not only overall, since that is where the weak spots show.

## Reproduce

```powershell
npifinder                                    # headline table
npifinder --slice quality_tier               # by source quality
npifinder --slice case_type                  # by kind of record
npifinder --approaches ensemble --sweep      # threshold trade-off
npifinder --approaches ensemble ensemble-plus --slice case_type # rule improvements by kind of record
npifinder --approaches ml-labelled ml-distant                  # learned matchers (logistic regression)
npifinder --approaches ml-distant --model gbm --slice case_type  # trees, by kind of record
npifinder --approaches ensemble-plus --sweep                     # threshold trade-off for the best rules
npifinder --stress realistic --seed 0 --intervals              # messier data, with intervals
npifinder --stress realistic --tune                            # threshold chosen on one half, reported on the other
npifinder --approaches ensemble-plus ensemble-guarded --stress realistic --threshold 0.95   # the guarded comparison (one seed)
```

On a registry built from NPPES (see the README):

```powershell
npifinder-data nppes <NPPES zip> data\registry.csv --states TX OH GA --fraction 0.05 --seed 1 --taxonomy-map reference\nucc_taxonomy_26_1.csv
npifinder-data synth data\registry.csv data --seed 1
npifinder --data-dir data
python scripts\compare_fractions.py <NPPES zip> --fractions 0.05 0.25   # the same run at two sample sizes
```
