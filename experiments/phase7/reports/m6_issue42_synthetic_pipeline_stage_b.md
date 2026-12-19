# Issue #42 — Synthetic-only evidence ingestion and domain verification (Stage B subset)

**Status:** implementation fixture evidence only. The immutable [v1.0 contract](m6_issue42_dataset_qualification_contract_v1.md) remains frozen and activation remains **BLOCKED_ACTIVATION**. No qualified corpus, real source approval, archived page acquisition, actual human label review, sealed real holdout reservation, new fitted model, threshold selection or external inference has occurred. Issue #42 stays open and #41 stays blocked.

## Architecture and boundaries

```mermaid
flowchart TD
  A[Deterministic synthetic .test fixture plus SHA-256 manifest] --> B[Exact frozen v1 policy and input hashes]
  B --> C[Whole-fixture synthetic scope and source record locks]
  C --> D[Dual resolver domain identities and archived redirect chain]
  D --> E[Recompute synthetic historical and holdout exclusions]
  E --> F[Freeze pre-review components and canonical deduplication]
  F --> G[Round-robin source/stratum bounded intake]
  G --> H[Validate exact locked capture and corroboration bytes]
  H --> Q[Emit evidence-valid blinded review request]
  Q --> I[Validate synthetic blinded review and adjudication events]
  I --> J[Synthetic eligibility and deterministic role only]
  J --> K[Atomic checksummed audit and blinded queue]
  K --> L[Separate direct domain verifier and byte-identical evidence replay]
  L --> M[BLOCKED_ACTIVATION - no real admissions]
  C --> N[Quarantine rejected records]
  D --> N
  E --> N
  H --> N
  I --> N
```

The fixture generator produces only reserved .test URLs, explicitly marked inert base64 payloads, a small synthetic PSL including private, wildcard and exception rules, a synthetic source registry with hashed record-level metadata, archived response/redirect metadata, independent corroboration payloads, and **simulated** review events. It includes 27 fictional historical inventories plus fictional #33 split/#37 exclusions and a separate nonempty fictional benign/phishing reservation. None of those fixture records are historical records or real labels. Actual complete pinned PSL, original historical datasets, and model artifacts are not loaded for this synthetic workflow. The legacy resolver calls the unmodified project function. No HTTP, active rendering, WARC fetching, model loading, training or prediction is implemented. A normal input or a non-.test host is blocked, including dangling, excluded, duplicate and unreviewed records; every supplied nonempty payload must be canonically base64-encoded and explicitly marked synthetic. An empty payload represents missing evidence and is ineligible. Malformed scope/encoding blocks the bundle. Markers and reserved hosts are fixture guardrails, not proof of authentic provenance or that arbitrary content is genuinely synthetic. The exact frozen Markdown and JSON are verified at runtime independently of fixture metadata.

The ingestion checks exact URL digests, source IDs and source-record snapshot match (kind, URL digest, observation timestamp, SHA-256 of canonical full chain or corroboration record, including exact IDs, hop URLs, timestamps, status, location, MIME and payload bytes/hash), status, same UTC observation/capture day, 90-day observation bounds, same-domain complete redirect chain and distinct independent corroboration source family. Capture/corroboration raw payload bytes are hashed rather than parsed/rendered. A preclassified synthetic category, privacy flag and simulated reviewer decisions are fixture inputs, not proof of real category, privacy, page substance, independent corroboration or human judgment. Source identity/lineage checks demonstrate the rules on fixture bytes only. The strict schema rejects extra review fields that could carry scores or assigned roles. Two distinct simulated initial reviewers must agree or a third distinct adjudicator must resolve disagreement; credible unresolved conflict is rejected. Each initial and adjudicating review must be at or after the latest source observation, capture and corroboration time; adjudication must follow both initial reviews. No reviewer is invented for real data.

The domain verifier independently resolves original and redirect URLs under both synthetic PSL and project historical resolver, uses comparison-only canonical digests (raw path/query semantics retained), audits all required synthetic inventory buckets and bare suffix namespaces, and excludes URL/domain overlaps. An unresolved synthetic historical record blocks the audit. Real residual-lineage sign-off (21 historical unresolved records), full PSL byte lock, historical exclusions including the real #37 lock, and custodian membership attestation are future activation tasks. Connected components are frozen from the pre-review eligible metadata pool, including rows later excluded by evidence checks. Canonical duplicate lineage retains a stable primary attribution. Source-family intake uses rank order and fixed stratum caps. Invalid evidence consumes its original intake slot without backfill and does not emit a blinded review request; only evidence-valid intake emits fixture IDs/capture references (no role, rank or scores). Reports distinguish intake from queue counts, attribute known source families independently of rejection, and preserve the first fatal reason and every reason actually observed in reached metadata/evidence stages. Later dependent stages are not run after an upstream fatal rejection. SHA-256 deterministic role buckets apply after review; no role reassignment. **Multiple synthetic eligible URLs can share a component; this is pre-selection eligibility, not train/validation partition construction.** No train.csv or val.csv is generated; the exact quotas, source/category constrained feasibility solver, verified corpus builder and independent full-release verifier remain separate planned work.

The separate synthetic verifier checks output file digests, independently recomputes overlap by direct pairwise comparison, connected components by graph traversal (not union-find), duplicate/rank/round-robin intake, evidence-valid queue membership and split isolation, then replays the shared evidence primitives and compares the audit/queue bytes. It is not a fully independent real-label or real-release verification implementation. Outputs contain synthetic IDs, digest identifiers, dispositions and aggregate counts, not raw URL strings or original payload bytes. Input and frozen policy hashes are checked before and after. Immediately before publication, staged outputs and manifest must match their in-memory canonical bytes. A private staging directory and atomic exclusive rename prevent replacing empty/nonempty destinations or symlinks, including concurrent creations. Linux uses renameat2(RENAME_NOREPLACE), macOS uses renamex_np(RENAME_EXCL), Windows uses non-replacing rename; unsupported filesystems/platforms fail closed. Linux is exercised in CI; macOS/Windows paths are not runtime-tested here. This is not protection against a hostile process with the same filesystem privileges. The current synthetic parser requires exact UTC timestamps with seconds, rejects ambiguous URLs, and treats missing malformed fields at schema level as a blocked input or row exclusion; it doesn't implement actual evidence storage governance, source licenses, archival retrieval adapters, or a reviewer interface.

## PR #48 review remediation

The fixture and audit schemas are now `issue42-synthetic-v2` and `issue42-synthetic-audit-v2` respectively; **this is a fixture-format change only, not a revision of the frozen qualification contract v1.0.** Regenerate new synthetic fixtures; reject legacy unbound fixtures rather than silently upgrading them. Prior outputs remain historical. All seven reproduced review scenarios have regression coverage, including cross-candidate content substitution with fixed source snapshots, whole-fixture scope, time ordering, staging mutation (including rehashed manifests), destination races, source attribution and invalid queue entries. Review time tests explicitly reissue fictional source locks to isolate chronology from provenance tests.

## Reproduce without real data

From repository root, with the ordinary project requirements (no new dependencies), choose new directories outside of the checkout:

```sh
python -m experiments.phase7.external.qualification.create_synthetic_fixture --output ../issue42-demo-fixture
python -m experiments.phase7.external.qualification.audit_issue42_synthetic --fixture ../issue42-demo-fixture --output ../issue42-demo-audit-A
python -m experiments.phase7.external.qualification.audit_issue42_synthetic --fixture ../issue42-demo-fixture --output ../issue42-demo-audit-B
python -m experiments.phase7.external.qualification.verify_issue42_synthetic --fixture ../issue42-demo-fixture --audit ../issue42-demo-audit-A
python -m experiments.phase7.external.qualification.verify_issue42_synthetic --fixture ../issue42-demo-fixture --audit ../issue42-demo-audit-B
diff -r ../issue42-demo-audit-A ../issue42-demo-audit-B
PYTHONPATH=. pytest -q experiments/phase7/tests/test_issue42_synthetic_pipeline.py
sha256sum -c experiments/phase7/reports/m6_issue42_dataset_qualification_contract_v1.sha256
```

Expected demonstration: 14 fictional candidates, 8 synthetic evidence/domain eligible across 7 conservative components, 9 capped intake / 9 evidence-valid review requests, 6 excluded (exact reason counts: historical overlap 1, holdout overlap 1, cross-domain redirect 1, canonical duplicate 1, missing archive record 1, insufficient review 1). The two tenant fixtures share the legacy component despite distinct private-PSL domains. Independent verifier checks all 14, including both reserved exclusions, and rejects a rehashed forged role or overlap report. Expected real admissions = 0; qualification status always BLOCKED_ACTIVATION. These counts are test fixtures, not benchmark, traffic or model accuracy estimates.

## Remaining gates

- Independent review of this synthetic-only implementation and regression/CI results.
- Implement the remaining contract interfaces: source permission/snapshot/activation manifest and approved immutable source adapters, actual independent review/corroboration ledger workflow, locked full PSL with separate complete historical lineage audit, custodian-supplied sealed holdout membership, deterministic feasibility solver and full release builder/verifier. No actual collection before the independent activation gate.
- Real corpus qualification requires all G0–G5 in the frozen contract. Any shortfall is an unqualified result. Do not alter v1, #37, #39 or frozen models, and do not start #41 model work.
