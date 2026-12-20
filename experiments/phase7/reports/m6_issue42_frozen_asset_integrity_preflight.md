# Issue #42 — Read-only frozen-asset integrity preflight

**Status:** continued safeguard implementation after PR #54 merged into the research branch at `06ecb318466f5c69bd4c559621f99f60d50c5131`. General post-merge CI #113 and dedicated pinned CI #10 passed. Frozen v1.0 remains unchanged; #42 open, #41 blocked. This is a local **byte-integrity** preflight, not activation, corpus qualification, an authorized acquisition schedule, or proof of domain independence. No network fetch, new collection, model loading/scoring/fitting, threshold selection, promotion or historical evidence modification.

## What was implemented

`verify_issue42_frozen_assets.py` produces a deterministic, read-only inventory of exact SHA-256 checks against the actual frozen v1 contract and #37 historical lock. The lock and normative contract are pinned before reading historical metadata; the independently recorded #33 parity manifest digest (commit `3594d507a9884bda7abc08514094ec71ef8cbd27`) is cross-referenced in the #35 historical training manifest (commit `4e55fef0898c9279a24b3065da15f1f7fdf3669f`). The latter manifest bytes are additionally pinned to the historical repository digest. These are supplemental verification anchors, not amended policy. Validate #37 model, benchmark, source/PSL, class-count and residual-lineage references against v1; bind the three #33 derived split hashes to their #37-locked base inputs and #35 train/validation manifest.

The fixed plan has **49 logical artifacts**:

| Scope | Required artifacts | Count |
| --- | --- | ---: |
| Repository | v1 JSON/Markdown; #37 lock/results/evaluation code; #39 original audit; E0/E4; production feature extractor; #33 and #35 manifests | 11 |
| Repository | All 27 entries from the authenticated #37 historical inventory lock | 27 |
| Restricted | Exact #37 benchmark and all six source snapshots, including the full pinned PSL | 7 |
| Restricted | #33 rederived train, validation and internal-test CSVs | 3 |
| Restricted | #35 frozen extractor-only candidate | 1 |

Repository files and optionally supplied authorized local restricted files are streamed as opaque bytes with SHA-256, bounded memory and a 512 MiB per-file read ceiling. Only the historical *metadata manifests* are parsed (2 MiB anchor ceiling). No pickle/joblib deserialization, extraction of URL rows, network access, live page visits or archive rendering. No arbitrary caller-supplied expected hash or real-mode override. The descriptor-based POSIX traversal rejects symlinked path components, nonregular files and unsafe roots; the restricted root must be outside and disjoint from the checkout. Record file metadata around each read and compare two complete scans, including root/file identities, sizes, timestamps and digests. Report `MATCH`, `MISMATCH`, `MISSING`, `NOT_SUPPLIED`, `UNSAFE_PATH`, `UNREADABLE`, `RESOURCE_LIMIT` or `CHANGED`. An invalid or absent trusted metadata anchor stops the whole plan rather than accepting untrusted expected hashes. Root paths, raw contents, file identities and timestamps never appear in the canonical report. A mismatch is not corrected or copied.

The contract hash, plan digest, logical artifact paths, expected and stable observed hashes, aggregate status counts, limitations and blocked gate statuses appear in the local report. This is not an attestation of which code executed, actual rights/permissions, review identities, domain independence, raw corpus lineage, holdout reservation or release approval. Byte equality does not authenticate real evidence, and two consecutive scans are not a race-free guarantee against an active same-privilege writer.

## Observed local preflight on merged PR #54

The read-only CLI was run on the checkout without supplying a restricted root. **38/49 matched**, including all 27 historical inventory files, the three frozen model/extractor files available in the repository (E0/E4/`src/features.py`) and both v1 checksums. **11 NOT_SUPPLIED** (exact #37 benchmark + six snapshots, the three #33 derived splits, #35 candidate). Zero observed mismatches; restricted bytes are unverified, not inferred from summaries. Exit 3, `BLOCKED_ACTIVATION`, zero real admissions; all G0–G5 remain blocked. This checks historical bytes in the existing checkout, not new data availability, not the actual #37/PSL resolver reconstruction, not release qualification. No raw records or asset files have been copied to a PR.

## Reproduce

From the checkout with no private inputs, expected exit 3:

```sh
python -m experiments.phase7.external.qualification.verify_issue42_frozen_assets
sha256sum -c experiments/phase7/reports/m6_issue42_dataset_qualification_contract_v1.sha256
```

If an accountable maintainer already has authorized, immutable local restricted bytes, the optional input layout is (do **not** acquire or copy them in order to make a pass; keep them out of the checkout):

```text
restricted-root/
  issue37/fresh_external_benchmark.csv
  issue37-sources/public_suffix_list.dat
  issue37-sources/phreshphish_test_url_metadata.csv.gz
  issue37-sources/202606.csv
  issue37-sources/202607.csv
  issue37-sources/202608.csv
  issue37-sources/202609.csv
  issue33/train.csv
  issue33/val.csv
  issue33/internal_test.csv
  issue35/rf_extractor_phase7.joblib
```

`python -m experiments.phase7.external.qualification.verify_issue42_frozen_assets --restricted-root /authorized/local/restricted-root`

The path is illustrative, not a claim the directory exists. Exit 0 means *all required byte hashes matched*, **never** that G0–G5 passed; exit 3 means incomplete/mismatched/unsafe/changed assets, exit 2 invalid trusted metadata or inaccessible preflight. Retain any restricted report privately; do not publish unapproved output or raw evidence.

## Remaining work

- Independent review and general/pinned CI on this increment.
- Actual source rights/availability, approved activation manifest, reviewer capacity and independently authenticated roles, storage/retention and sealed new holdout reservation. No acquisition before approval.
- Real independent domain inventory rebuild with the full pinned PSL and historical resolver snapshot, #33/#37 provenance and residual acceptance (21 unresolved historical records and 19 excluded bare suffix namespaces). Byte hashes alone cannot meet G3.
- Independently authenticated runtime/dependency and implementation lock, offline full release builder/independent verifier with two actual repeat builds, manifest and partition checks, evidence review and final independent G0–G5 decision. #41 remains blocked.

Regression tests are synthetic opaque file bytes except one read-only hash replay of the existing frozen repository files. Test only an in-memory small synthetic plan for all-match behavior; no production bypass/plan override exists.

Local pinned suite: **375 passed** (334 prior + 41 new). Both frozen v1 SHA-256 checks and the Git whitespace check passed. Remote CI and technical review are required before merging this increment.
