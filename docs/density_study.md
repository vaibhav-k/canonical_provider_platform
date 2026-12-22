# Records per provider, noise, and evidence counting

This page records one study on synthetic data. It shows how the matchers behave as providers get more source records and as the data gets messier, and what `ensemble-vote` changes. It says nothing about Perspecta's real data: every noise level here is a guess (see `NoiseLevels` in `synth.py`).

## Why it was run

Perspecta has about 250 million records over roughly 8 million individual providers, some 30 records each. The demo data had 2 to 3. At 30 records per provider, `ensemble-plus` answered about 81% of hidden-NPI records instead of 98%, with no wrong merges. The cause: about 1.2% of records that carry an NPI carry another provider's NPI. With 30 records, many providers have one such record. It matches the query exactly, so two NPIs tie at the top and the margin rule abstains.

## The change

`ensemble-vote` is `ensemble-plus` where the pool counts the evidence behind each NPI. A row is evidence for its NPI when it scores within 0.05 of the best row for that record. If the leading NPI has at least three times as many such rows as a rival, the rival is ranked 0.1 lower. The leader's own score is unchanged. Equal or similar support stays a tie. The registry side is unchanged. `ensemble-plus` is still the default recipe for the other approaches.

## Setup

Each run samples 20,000 providers from the 426,588-provider registry, builds a synthetic dataset (coverage 0.85, seed 11), and scores the hidden-NPI test (1,500 records) and the no-NPI test (300 records) at threshold 0.85 and margin 0.03. One setting changes at a time from the base case of 30 records per provider. Reproduce with `scripts/density_study.py`.

## Results (share of records answered; wrong merges in brackets)

| Setting | Pool records | ensemble-plus, hidden | ensemble-vote, hidden | ensemble-plus, no NPI | ensemble-vote, no NPI |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 per provider | 44,080 | 97.9% (0.13%) | 97.9% (0.13%) | 97.0% | 97.0% |
| 10 per provider | 167,465 | 92.9% (0%) | 98.5% (0%) | 92.7% | 99.7% |
| **30 per provider (base)** | 507,825 | **81.2% (0%)** | **99.7% (0%)** | 80.0% | 99.3% |
| 30, no wrong-owner records | 507,825 | 99.8% (0%) | 99.8% (0%) | 99.3% | 99.3% |
| 30, 3% wrong-owner | 507,825 | 61.2% (0.27%) | 99.7% (0.27%) | 55.7% | 99.3% |
| 30, 6% wrong-owner | 507,825 | 39.9% (0.20%) | 99.2% (0.20%) | 35.0% | 99.3% |
| 30, half the NPIs present | 508,065 | 88.7% (0%) | 98.8% (0%) | 84.7% | 98.3% |
| 30, messier tiers | 507,900 | 86.0% (0%) | 99.8% (0%) | 82.0% | 99.0% |

No wrong merges on the no-NPI test in any run with `ensemble-vote`. The wrong merges that do appear (2, 4 and 3 of 1,500) are at the same rate in both approaches, so counting did not add any.

## What this shows

- Density is the main driver. The accuracy loss at 30 records per provider comes from stray wrong NPIs, and counting evidence removes almost all of it here.
- The wrong-owner share is the number that matters most. With none, both approaches answer 99.8%. At 6%, `ensemble-plus` answers 40%. Measure this share on real data first.

## The risk: errors that repeat

The generator scatters wrong NPIs at random. Real errors may repeat, for example one NPI copied across most of a provider's records by a shared feed. To test that, 3% of providers had 80% of their records changed to one other provider's NPI (32 of the 1,500 hidden-NPI records belong to such providers).

| Matcher | Hidden-NPI answered | Wrong merges |
| --- | ---: | ---: |
| pool only, no counting | 80.0% | 0.33% |
| pool only, counting | 99.5% | **1.80%** |
| `ensemble-plus` | 79.5% | 0% |
| `ensemble-vote` | 97.6% | 0% |

Counting in the pool alone makes wrong merges when errors repeat, because the wrong NPI then has the most votes. In the full ensemble the registry still names the right provider, the two sides disagree, and the record is left for review (the 32 affected records go unanswered). So the safety here comes from the registry. It is not tested when the right provider is missing from the registry, or when the repeated NPI belongs to an organisation rather than an individual.

## Limits

- Synthetic data, with guessed noise. The real wrong-owner share, and whether wrong NPIs repeat, are unknown.
- One seed per setting. At 1,500 records, 0 wrong merges means a 95% upper bound of about 0.2%; 4 wrong means about 0.1% to 0.7%. These runs cannot show that the 0.5% target is met.
- A 20,000-provider registry sample has fewer look-alikes than the full registry, which flatters both approaches.
- `ensemble-vote` is in the default approaches, so the default run now includes it.
