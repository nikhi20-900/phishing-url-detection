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

## Reproduce the sample and scoring audit

Run from the repository root with the unchanged inputs from #33, #35, and
#37 and use a new output directory.

```sh
python -m experiments.phase7.external.evaluation.audit_external_false_positives \
  ../issue37-locked/fresh_external_benchmark.csv \
  ../issue37-sources/phreshphish_test_url_metadata.csv.gz \
  ../issue33-dataset/val.csv ../issue35-candidate/rf_extractor_phase7.joblib \
  ../issue39-audit
```

See the [aggregate results](m6_external_false_positive_audit.json).
