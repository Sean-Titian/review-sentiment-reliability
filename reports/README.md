# Reports

The repository tracks two independent authored-synthetic, aggregate-only
artifacts:

```bash
python -m review_reliability benchmark
python -m review_reliability fuzzy-benchmark
```

The CLI validates each report before writing it and canonicalizes serialized
floating-point values to 10 decimal places.

## `synthetic-benchmark.json`

This unchanged Contract 5.2 artifact contains contract
metadata, counts, proportions, average precision and calibration metrics,
descriptive multi-seed ranges, fail-closed overlap gates, two permutation-null
designs, four rolling-origin windows replayed under pre-specified 0/14/30-day
label-delay scenarios, per-delay temporal label placebos, pre-specified
5%/10%/20% queue-capacity curves, one joint conditional token-set-equality fingerprint
cluster-bootstrap interval set, stress diagnostics, and a target-free
feature-level exact/token-set recurrence audit over the three strict manifests.
The audit reports aggregate counts and shares for summary, body, and combined
input; empty normalized values are separated from recurrence denominators. It
contains no row, review text, identifier, fingerprint, cluster key, resample
index, local path, source-trained model, or restricted source data.

## `fuzzy-duplicate-benchmark.json`

This separate artifact-contract 1.0 report evaluates an exhaustive
character-trigram Jaccard reference on authored planted lineages, contrast
cases, and background singletons. The artifact release gate passes, meaning the
report is deterministic, aggregate-only, order-invariant, negative-control
checked, and public-safe. The synthetic adoption gate does not pass: no
development threshold is admissible, exact-family recovery is zero at the fixed
illustrative point, and transitive component impurity is severe. The candidate
does not replace, validate, or modify the classifier's equality-based split.

The fixed `0.45` point is not selected, preregistered, admissible, optimal, or a
production threshold. The eight benchmark seeds were inspected during method
development and are not an untouched holdout. Matched-random and label-shuffle
envelopes are heuristic diagnostics rather than p-values. Seed-resampling bands
are descriptive sensitivities, not confidence intervals or coverage guarantees.
The all-pairs implementation is quadratic and is not a MinHash/LSH, semantic,
human-adjudicated, or real-world duplicate benchmark.

The fuzzy report contains aggregate counts, shares, thresholds, ranges, fixture
hashes, null summaries, and gate states. It contains no source row, review text,
row/pair/edge/component member, user or product identifier, embedding, trained
model, local path, restricted source data, or source performance metric.

The numbers demonstrate that the reliability harness runs on an authored
synthetic fixture; they are not estimates of real review performance. Multi-seed
and rolling-origin ranges are descriptive, not confidence intervals. Contract 5.2
retains the frozen strict-split marginal 95% percentile intervals as conditional
on one fitted model, manifest, and synthetic test fixture. The three capacities
use the same 20,000 resamples. One separately labeled nominal 95%
Bonferroni-adjusted bootstrap family band covers `lift_at_budget` across 5%, 10%,
and 20% only; precision, recall,
cross-metric selection, and pairwise capacity comparisons are outside that claim.
Matched-seed ranges remain descriptive. None of the intervals cover retraining,
crossed user/product dependence, source selection, temporal drift, or real-data
generalization.

Package 0.8.0 retains the 0.7.0 model benchmark and its fail-closed
feature-recurrence audit. Across all three
strict manifests, combined-input recurrence is zero for both normalized-exact
and token-set equality. The non-zero summary/body results are low-cardinality
feature exposure, not a target-leakage claim, and the equality-only audit is not
fuzzy or semantic near-duplicate detection. It emits no per-seed rows, text,
identifiers, fingerprints, or cluster keys.

The package retains the 0.5.1 correction to duplicate propagation that had
converted 18 inherited missing bodies into the literal string `"None"`. The
canonical fixture now keeps all 81 missing bodies as native nulls, and the tracked
report was regenerated in full. Its values supersede the 0.5.0 synthetic report;
changes are not presented as model improvement. The model, existing metrics, and
decision contract are unchanged. Evaluation contract 5.1 added the recurrence
evidence and gate; contract 5.2 retains them while adding the lift-family band.

The 14- and 30-day label delays are authored sensitivity scenarios with the same
four test horizons as the zero-day reference. The report records five-way raw-row
conservation (`train`/`validation`/`embargo`/`test`/`future`), paired metric deltas,
12 window-level 20-draw placebo gates, with each delay's same 80 draws also checked
in one pooled gate. No label-
availability timestamp was observed, so these scenarios are not measured service
levels, optimal embargoes, or evidence of an operational target.

Contract 5.2 retains scikit-learn's non-interpolated metric
`average_precision_attention`; it does not label it generic PR-AUC. A top-budget
cutoff tie receives fractional expected allocation so input order cannot choose
among equal scores. The 5%, 10%, and 20% workloads are pre-specified scenarios,
not staffing recommendations. Their null lifts must pass pre-specified fail-closed
heuristic sanity bounds, which are not p-values or multiplicity-adjusted inference.
Budget ranking metrics are omitted from stress and conditional uncertainty summaries
when every score ties because no model ranking exists.
Demo output is written under `reports/generated/`
and is ignored by Git.
