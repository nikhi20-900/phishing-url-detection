# Extractor-only Random Forest validation

The research candidate was fitted once on 170,615 rebuilt training rows
(76,092 phishing and 94,523 legitimate). It uses all of E4's recorded
estimator parameters, including 100 trees and random seed 42. The model was
serialized to `rf_extractor_phase7.joblib` and reloaded successfully against the
canonical inference feature order.

## Validation at threshold 0.75

All three models scored the same 30,782 rebuilt validation rows. There were
20,234 legitimate URLs and 10,548 phishing URLs. The threshold comes from
the Stage 4 paired audit and was fixed for this comparison.

| Model | False positives | False-positive rate | Phishing caught | Phishing recall |
| --- | ---: | ---: | ---: | ---: |
| Frozen E0 | 29 | 0.1433% | 10,467 | 99.2321% |
| Frozen E4 | 11,098 | 54.8483% | 10,442 | 98.9951% |
| Extractor-only candidate | 21 | 0.1038% | 10,416 | 98.7486% |

The candidate flagged eight fewer legitimate URLs and missed 51 additional
phishing URLs relative to E0. The historical baselines have different training
lineage. These comparisons describe the internal validation split. A
promotion decision requires separate validation with a fixed decision rule and
documented acceptance criteria.

## Reproduce

Run from the repository root. Use fresh output directories outside the checkout.

```sh
python -m experiments.phase7.training.build_parity_dataset ../phase7-parity-splits
python -m experiments.phase7.training.train_extractor_random_forest ../phase7-parity-splits ../phase7-extractor-rf
```

The recorded run used Python 3.12.16 and scikit-learn 1.8.0. Frozen E0 and
E4 were serialized with scikit-learn 1.9.0. The comparison uses their
cross-version loads in 1.8.0, and the new artifact was verified in its
own runtime. See the [training manifest](m6_extractor_random_forest_manifest.json)
for dependency versions, class counts, hashes, and full confusion matrices.
