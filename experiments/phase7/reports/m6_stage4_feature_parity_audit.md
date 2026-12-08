# Phase 7 M6 Stage 4 paired feature-parity audit

## Scope

This audit replays frozen E4 on the same 34,092 URLs from the internal test split (20,212 legitimate and 13,880 phishing). One pass uses the 18 PhiUSIIL feature values stored in the split. The other recalculates those features from the same URL strings with `src/features.py`. Both passes use phishing class 0 and the Stage 3 decision threshold of 0.75. The research checkout started at `f70b9c8281309cc2645322821a3d603d9dcb9a02`.

## Results

| Feature inputs | False positives | False-positive rate | True positives | Phishing recall |
| --- | ---: | ---: | ---: | ---: |
| Precomputed PhiUSIIL | 16 | 0.0792% | 13,763 | 99.1571% |
| Recomputed from raw URLs | 11,012 | 54.4825% | 13,766 | 99.1787% |

Both confusion matrices match the historical Stage 3 report. Recomputing features flagged 10,997 additional legitimate URLs and cleared one previously flagged legitimate URL, a net increase of 10,996 false positives. Seventeen of the 18 feature columns differ on at least one row at an absolute tolerance of 1e-10.

| Column | All differing rows | Legitimate differing rows |
| --- | ---: | ---: |
| `NoOfLettersInURL` | 25,919 | 20,199 |
| `LetterRatioInURL` | 27,570 | 20,199 |
| `URLLength` | 27,484 | 20,199 |
| `SpacialCharRatioInURL` | 27,136 | 19,803 |

Swapping these four columns together into the precomputed input recovers all 11,012 legitimate false positives on the same rows as the fully recomputed input. Swapping them in the other direction yields 15 false positives and differs from the precomputed endpoint on one legitimate row. The four-column swaps still change 38 phishing decisions relative to the fully recomputed endpoint and 34 relative to the fully precomputed endpoint. Swapping all 17 differing columns reproduces every threshold decision in both directions and all scores within 1e-12. See the per-column CSV and the `top_4` group in the JSON for the full results.

These substitutions are observational diagnostics on hybrid feature vectors. Individual column effects interact. The internal replay identifies the feature compatibility gap for this dataset and model. A future candidate needs consistent extractor features across training and serving, followed by frozen-threshold evaluation on a separate, domain-disjoint benchmark with representative legitimate traffic. The audit keeps both model files and the original Stage 3 evidence under hash verification.

## Reproduce

Run from the repository root with a fresh output directory outside the checkout.

```sh
python experiments/phase7/evaluation/stage4_paired_feature_audit.py . ../m6-stage4-output
```

The replay used Python 3.12.16, scikit-learn 1.8.0, NumPy 2.3.5, pandas 2.2.3, and joblib 1.5.3. E4 was serialized with scikit-learn 1.9.0. Both historical confusion matrices were reproduced despite the version mismatch. The JSON includes the runtime versions, artifact version warning, and checked input hashes.

- [Per-column differences and substitution results](e4-feature-parity-columns.csv)
- [Machine-readable results and input hashes](e4-feature-parity-results.json)
