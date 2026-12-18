# Issue #39 external false-positive audit

The candidate's inference path reproduced all 100 sampled decisions. The
internal legitimate data provided 51 distinct-domain matches by URL stratum
and scheme. Publisher metadata matched all 100 external sample records.
Archived page review of this original sample yielded no independently
corroborated or conflicting labels. The [archive follow-up and development
pilot](m6_benign_evidence_pilot.md) records separate evidence from an accessible
shard.

## Sample and scoring

The sample contains 25 rows in each of four fixed groups: external legitimate
homepages flagged or cleared, and external legitimate deep paths flagged or
cleared. The issue #37 threshold stayed at 0.75. Hash-ranked rows were paired
with distinct internal validation domains of the same stratum and scheme where
available. The benchmark, source metadata, rebuilt validation split, and all
three model hashes matched the recorded values before and after the audit.

For all 100 external rows the serving feature frame matched the batch feature
matrix exactly, and the one-row and batch phishing scores were identical. The
same feature comparison held for the matched validation rows against their
stored features. An independent check called `src.predict.analyze_url` with the
frozen candidate and bypassed the SHAP explanation to verify classification.

| Legitimate URL stratum | Training rows | Internal validation rows |
| --- | ---: | ---: |
| Homepage | 94,446 | 20,205 |
| Single path | 0 | 3 |
| Deep path | 18 | 4 |
| Query bearing | 59 | 22 |
| Total | 94,523 | 20,234 |

| External group | Sample rows | Matched controls | External median score in matched rows | Internal median score |
| --- | ---: | ---: | ---: | ---: |
| Homepage flagged | 25 | 24 | 1.0000 | 0.0024 |
| Homepage cleared | 25 | 25 | 0.4400 | 0.0024 |
| Deep path flagged | 25 | 1 | 1.0000 | 0.5400 |
| Deep path cleared | 25 | 1 | 0.6200 | 0.9900 |

In the matched flagged-homepage group, median URL length was 26 versus 27
characters for internal homepages, and median special-character ratio was
0.1015 versus 0.0385. The machine-readable results include all 18 matched
feature medians. This diagnostic deliberately selects by observed model outcome.
The two available deep-path controls support a coverage finding and provide
very limited evidence about feature differences in that group.

## Label evidence

All 100 archive IDs, source labels, observation dates, and URL digests matched
the pinned PhreshPhish export. The archive lookup took a blinded hash order
with model outcomes omitted. The first 12 archive-viewer lookups returned
HTTP 422 because the source exceeded the viewer's scan limit. A separate
Wayback lookup for the first 24 blinded IDs yielded 14 HTTP 503 responses,
nine cases without an archived response, and one capture outside the
180-day review window. No page content could be reviewed. Metadata agreement
establishes traceability to the publisher label and leaves page-level
corroboration unresolved.

The strongest observed development-data gap is the scarcity of legitimate
interior pages, including queries. Label evidence remains open, so any new
benign training and validation corpus should be qualified separately with
accessible page evidence and domain exclusion against existing splits and
the locked issue #37 benchmark. Keep the three models frozen during evidence
collection.

## Remediation review and versioned replay (2026-12-18)

The original [audit JSON](m6_external_false_positive_audit.json) is immutable
historical evidence (SHA-256
`c883449cdfa00a9a99a1c6316ea60eabe9e59f6a322802ec542e54c4ddb8e394`).
It combined generated outputs with manually recorded page review, training
counts, and an inference-path check. Version 2 generates training strata
and normal inference scoring directly, with the separate historical
page-evidence status ledger described below. No models, thresholds, or #37
inputs/results were changed.

The hardened audit verifies the exact #37 lock/result and input manifests,
model hashes, extractor and original evaluator hashes, locked runtime,
threshold, feature schema, and complete finite probabilities in [0, 1].
It reproduces the original 4,758/5,000 benign flags and all stratum counts
**before** choosing an outcome-conditioned sample, then verifies the
original blinded-sample SHA-256. It calls the production
`src.predict.analyze_url` with the actual candidate artifact and explicit
0.75 threshold; only SHAP explanation computation is bypassed, not the
prediction loader or scoring path. Score comparisons use an absolute
tolerance of 1e-12 and require exact decisions, including at the threshold.
The predictor and audit implementation digests are recorded as new replay
provenance (not claimed to be pre-registered by #37). Inputs and runtime
are checked again before publishing into a new directory.

The v2 replay reproduced 100/100 sampled decisions, 51 distinct matched
controls, and the original sample digest. Its real normal-path maximum
score difference is recorded in the versioned machine-readable report.
Neither the outcome-conditioned sample nor limited deep-path controls
establish causal explanations or representative traffic performance.

The original page lookup outcomes were recorded only as aggregate counts.
All 100 primary cases therefore remain **insufficient**. The separate
status ledger uses blinded audit IDs, null capture ID/digest/reviewer
record, and an explicit reason; it is an accounting of unavailable
evidence, not a reconstructed set of individual lookup attempts or new
blinded reviewer judgments. Original per-record review evidence was not
retained. Source IDs and URL hashes remain in the privately generated
blinded sample. The supplementary 33 records are not substituted for the
primary sample. The 21-domain development pilot remains exploratory and
unqualified; its per-record review/split/overlap manifest was not available
for independent verification. Qualification belongs to the separate #42
workstream.

## Reproduce the sample and scoring audit (v2)

Run from the repository root with the unchanged inputs from #33, #35, and
#37 and use a new output directory. Use Python **3.12.16** and the exact
locked dependencies below in a separate virtual environment; the normal
project CI uses scikit-learn 1.9.0 and is not the locked replay runtime.

```sh
python -m pip install -r experiments/phase7/requirements-issue39-replay.txt
```


```sh
python -m experiments.phase7.external.evaluation.audit_external_false_positives \
  ../issue37-locked/fresh_external_benchmark.csv \
  ../issue37-sources/phreshphish_test_url_metadata.csv.gz \
  ../issue33-dataset/val.csv ../issue35-candidate/rf_extractor_phase7.joblib \
  ../issue39-audit-v2 --training ../issue33-dataset/train.csv
```

The new directory contains `audit.json` (generated scoring and training
statistics), `blinded-archive-sample.json` (private archive lookup input)
and `primary-page-evidence-status.json` (separate historical evidence
availability ledger). See the [v2 scoring replay](m6_external_false_positive_audit_replay_v2.json)
and [v2 page-evidence status ledger](m6_external_false_positive_audit_page_evidence_status_v2.json).
The original audit JSON remains unchanged. Within the predeclared tolerance,
floating-point arithmetic may differ at the last digits; the blinded sample
digest, counts and threshold decisions must be exact.

Portable regression tests (no private inputs or retraining):

```sh
PYTHONPATH=. pytest -q experiments/phase7/tests/test_issue39_external_false_positive_audit.py
```
