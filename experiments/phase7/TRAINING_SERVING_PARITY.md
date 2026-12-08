# Build the Phase 7 extractor-only dataset

From the repository root in the project environment, run:

```sh
python -m experiments.phase7.training.build_parity_dataset ../phase7-parity-splits
python -m unittest experiments.phase7.tests.test_training_serving_parity -v
```

Choose a new output directory outside the checkout. The builder reads the
existing `train.csv`, `val.csv`, and `internal_test.csv` from
`experiments/phase7/datasets/splits`. It preserves the accepted rows' URLs,
labels, source tags, order, and split assignments. It computes the model columns
with `src/features.py` in `FEATURE_NAMES` order. For an exact float round trip
when loading the outputs with pandas, use `pd.read_csv(path, float_precision="round_trip")`.

The output contains three rebuilt CSVs and a `manifest.json` with input and output
hashes, code hashes, class counts, rejection counts, and registered-domain
overlap counts. Invalid labels and parser-rejected URLs are counted separately.
The build fails before publishing if either the original M2 domain resolver or
the repository's curated suffix snapshot finds overlap between splits. The
curated snapshot records its version in the manifest.

## Verification on the existing splits

| Split | Rows | Phishing | Legitimate | Rejected |
| --- | ---: | ---: | ---: | ---: |
| Train | 170,615 | 76,092 | 94,523 | 0 |
| Validation | 30,782 | 10,548 | 20,234 | 0 |
| Internal test | 34,092 | 13,880 | 20,212 | 0 |

Both domain checks found zero overlaps for all three split pairs. The
[run manifest](reports/m6_stage4_parity_dataset_manifest.json) records the
hashes for this build. The parity test compares the exact CSV feature values and
order with the model inputs from `src.predict.analyze_url`. It uses a test model
and replaces the SHAP explanation call.
