# Stage 3 feature-cache validation

Caching is optional. To exercise the real Parquet cache in an existing
project environment, run these commands from the repository root:

```sh
python -m pip install -r experiments/phase7/requirements-parquet.txt
python -c "import pyarrow.parquet"
python -m unittest discover -s experiments/phase7/tests -p test_stage3_feature_cache.py -v
```

The dedicated workflow runs these tests on Python 3.11 and 3.12 for
cache-related changes targeting the Phase 7 M6 branch. It explicitly
checks the PyArrow import before tests so an unavailable engine cannot
silently turn the real test into a skip.

The cache is reused only if the ordered URL digest, dataset ID, extractor
digest, schema, and cached bytes match the manifest. An older or unusable
cache is rebuilt. If the optional engine is absent, the evaluator still
computes features without using or saving a Parquet cache.
