# Issue #37 external benchmark result

**Decision — FAIL.** The extractor-only Random Forest flagged 4,758 of 5,000 legitimate URLs. Its 95.1600% false-positive rate exceeded the preregistered 0.10% ceiling. All three models scored every locked URL at threshold 0.75.

## Model comparison

| Model | False positives | Legitimate FPR | FPR upper 95% bound | Phishing caught | Phishing recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen E0 | 4,867 / 5,000 | 97.3400% | 97.7037% | 992 / 1,000 | 99.20% |
| Frozen E4 | 4,830 / 5,000 | 96.6000% | 97.0113% | 987 / 1,000 | 98.70% |
| Extractor-only Random Forest | 4,758 / 5,000 | 95.1600% | 95.6496% | 987 / 1,000 | 98.70% |

| Recall comparison | Candidate minus baseline | Paired lower 95% bound | −1.00 pp margin met |
| --- | ---: | ---: | --- |
| Against frozen E0 | −0.50 pp | −1.5083 pp | No |
| Against frozen E4 | 0.00 pp | −0.9119 pp | Yes |

The candidate reduced false positives by 109 versus E0 and 72 versus E4.
Deep paths remained a major source of false alerts. The candidate flagged
2,703 of 2,735 legitimate deep paths, 1,343 of 1,378 single paths, 705 of
878 homepages, and 7 of 9 query-bearing URLs. The nine-query subgroup is too
small for a precise estimate of performance on query URLs.

## Benchmark evidence

The sample was newly assembled for this project from independently labeled
archives. PhreshPhish supplied legitimate observations from September through
December 2025. JPCERT/CC supplied confirmed phishing records from June through
September 2026. The two label sources cover different periods and collection
populations. These results describe the locked archive sample.

The full pinned Public Suffix List was used to recompute registered domains.
The audit covered 27 historical inventories and found zero intersections
with 209,715 resolved registered domains. It also excluded descendants of
19 public suffixes seen as bare hosts in historical data. Twenty-one malformed
records in the previous raw PhishTank feed had unresolved domains. A separate
libpsl check agreed with all 6,000 selected domains. There was one URL per domain
and zero feature-extraction failures.

The model, benchmark, extractor, and runtime were frozen in commit
[fadde7a](https://github.com/nikhi20-900/phishing-url-detection/commit/fadde7a0179be74a101355b42fead5c642fcfb54)
before scoring. Hashes were checked before and after the run. The runtime was
scikit-learn 1.8.0. E0 and E4 were serialized under 1.9.0 and emitted the
recorded version warnings. The new candidate loaded without a version warning.

## Reproduce

The [lock](m6_fresh_external_lock.json) identifies the input source releases,
file hashes, class and subgroup counts, and frozen model hashes. The
[machine-readable report](m6_fresh_external_results.json) retains the full
confusion matrices and confidence bounds. Keep the benchmark and original URL
strings outside the checkout.

From the repository root in the locked runtime, score the existing frozen
benchmark and the trained artifact from issue #35:

```sh
python -m experiments.phase7.external.evaluation.evaluate_fresh_external score \
  ../issue37-locked ../issue35-candidate/rf_extractor_phase7.joblib ../issue37-results.json
```

The source URL records are processed offline. No evaluation URL was visited.
