# Review Sentiment Reliability

[![CI](https://github.com/Sean-Titian/review-sentiment-reliability/actions/workflows/ci.yml/badge.svg)](https://github.com/Sean-Titian/review-sentiment-reliability/actions/workflows/ci.yml)
[![Python 3.11--3.13](https://img.shields.io/badge/python-3.11--3.13-3776AB.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)

**Should a support team use review text to decide what to read first?**
Not on this evidence. For a queue covering 10% of the labeled test set, the
lift interval for one fixed model includes the random baseline. If the team
can already see the star rating, it can flag low ratings directly.

This is a **synthetic-only** study of how to evaluate a ranking decision.
It reports no Amazon results, real customer outcomes, or staffing recommendations.

[Technical report](TECHNICAL.md) · [Model results](reports/synthetic-benchmark.json) · [Duplicate study](reports/fuzzy-duplicate-benchmark.json)

## Decision contract

At submission time, a TF-IDF logistic regression model ranks each review using
only its summary and body. A 1–2 star rating stands in for “needs attention”;
4–5 stars are negative examples. The split is fixed before excluding 3-star
reviews within each partition. Low ratings are **not** verified support issues.

```mermaid
flowchart LR
    A[Unscored review] --> B[Text score]
    B --> C[Fixed queue size]
    C --> D[Evaluate against low ratings]
    E[Held-out ratings] --> D
```

## What changes when repeated text stays together?

The benchmark starts with 2,400 synthetic reviews with deliberately repeated
content, missing text, and drift. Compare average precision (AP) with each
test set's low-rating share. Lower Brier scores mean better probability estimates.

| Split | Low-rating share | AP | Brier | Recall at 10% | Lift at 10% |
|---|---:|---:|---:|---:|---:|
| Random rows (naive) | 0.269 | 0.449 | 0.179 | 0.198 | 1.97× |
| Text fingerprints (strict) | 0.241 | 0.451 | 0.162 | 0.208 | 2.07× |

Across three matched seeds, the AP change ranged from −0.067 to +0.063.
The small mean difference does not establish an advantage. Fingerprints group
equal combined inputs by normalized text or token set, not semantic similarity.
[User, product, and time splits](TECHNICAL.md#synthetic-benchmark-snapshot)
probe different risks. [Label delays](TECHNICAL.md#rolling-origin-and-label-delay-sensitivity)
are simulated, not observed.

## Is the queue better than random?

Here the model and **one** fingerprint split stay fixed, unlike the three-seed
averages above. Lift compares the queue's low-rating share with that of the
whole labeled test set. Random selection has an expected lift of 1×.

| Queue share | Precision | Recall | Lift | Adjusted 95% lift band |
|---|---:|---:|---:|---:|
| 5% | 0.286 | 0.058 | 1.15× | 0.23–2.34× |
| 10% | 0.357 | 0.146 | 1.44× | 0.75–2.32× |
| 20% | 0.458 | 0.369 | 1.84× | 1.29–2.37× |

Only the 20% band excludes 1×. That does not identify an optimal queue.
The [nominal 95% familywise bands](TECHNICAL.md#queue-capacity-sensitivity)
use 20,000 fingerprint-cluster resamples and a Bonferroni adjustment for the
three lift estimates only. They exclude retraining and future drift.

## Why reject fuzzy matching?

A character-trigram matcher linked unrelated reviews into large clusters.
At the illustrative 0.45 threshold, only 0.394% of pairs in the same cluster
were true duplicates on the separate synthetic challenge. No development
threshold met the 95% precision requirement. The benchmark cases were inspected
during development, so this is a [failure analysis](TECHNICAL.md#fuzzy-duplicate-diagnostic-the-detector-failed-adoption),
not independent validation. The classifier keeps the equality-based split.

**Next test:** With permission to use the data, have reviewers independently
label unresolved issues that require action and record when those labels become
available. Compare text ranking with a star-rating rule at the same workload.

## Run locally

In an activated Python 3.11–3.13 virtual environment:

```bash
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps -e .
python -m review_reliability demo
python -m pytest
```

[Rebuild both reports](TECHNICAL.md#reproduce) · [Report definitions](reports/README.md) · [Data policy](DATA_POLICY.md) · [Data access](DATA_ACCESS.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
