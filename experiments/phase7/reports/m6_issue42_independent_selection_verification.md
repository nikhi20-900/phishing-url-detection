# Issue #42 — Independent synthetic selection-claim verification

**Scope:** incremental offline safeguard only. PR #53 is merged into the research branch at `f59e732a3a6a8fdf5ab373d46c14b0373bce6527`; both post-merge workflows passed (general CI #110, pinned solver CI #5). The frozen v1.0 contract and earlier evidence remain unchanged. Issue #42 remains open, #41 blocked, and real-data activation unauthorized. No collection, real admissions, model training, model scoring, threshold selection, promotion or real corpus release.

## Independent check

`verify_issue42_selection.py` is separate from the scalable producer. It never imports or invokes the producer or its solver backend. It reads the locked synthetic fixture and two distinct, disjoint report directories; requires exact output names, canonical JSON, manifest SHA-256 and byte-identical output pairs; replays synthetic eligibility and independently verifies the domain graph/overlap checks. It independently reconstructs rank tuples, hashed role assignments, necessary coverage bounds and exact integer quota rules from the frozen contract. It checks source-data digests, producer implementation digest, claimed pinned runtime protocol, and actual frozen blocked activation status. Both the input/output bytes and verifier/producer implementation digests are rechecked before a verdict is returned.

The verifier accepts a **global synthetic claim** only when it can independently establish the relevant proposition:

- **Canonical feasible selection:** both roles have exactly the required selected counts, correct strata, caps/floors, unknown-category cap, no reused components, no role overlap, and IDs in exact rank order. Every earlier skipped candidate must be impossible under the fixed prefix, using independently implemented hard-prefix rules, conservative remaining-component/stratum upper bounds, or bounded exhaustive enumeration.
- **Necessary-condition shortfall:** the role's independently calculated coverage exposes a mathematical deficit. A deficit in either role rules out the global selection. The individual role verdicts remain visible.
- **Backend-reported infeasibility:** exhaustive enumeration must independently establish at least one infeasible required role before global infeasibility is verified; a found feasible witness contradicts the claimed backend verdict.
- **Indeterminate:** if proof bounds are exceeded, a producer result is inconclusive, or a one-sided witness is withheld, it is never treated as a verified feasible selection. No partial IDs may be published. A global shortfall may still be independently proven by the other role.

The proof budget is deterministic: at most 64 suffix scans and at most 100,000 enumerated combinations per role, further capped by 1,000,000 witness-row checks (quota size times enumerated combinations). These are algorithmic limits, not OS-enforced resource isolation or a wall-clock guarantee. The existing 25,000-pool cap is independently checked. A false or malformed claim is rejected; a sound but unproven claim may be indeterminate. The role trace digest is checked for syntax (and exact empty trace for mathematical shortfalls), not as a proof transcript; metadata equality does not authenticate which runtime actually executed.

## Replay

Use the existing isolated pinned environment. The following commands create only fictional local test fixture and diagnostic output files outside the repository, never contact a source, and do not write dataset partitions.

```sh
python -m venv /tmp/issue42-verifier-env
. /tmp/issue42-verifier-env/bin/activate
python -m pip install -r experiments/phase7/requirements-issue42-solver.txt
PYTHONPATH=. ISSUE42_REQUIRE_PINNED=1 python -m pytest -q experiments/phase7/tests/test_issue42*.py
python -m experiments.phase7.external.qualification.create_synthetic_fixture --output ../issue42-verify-fixture
python -m experiments.phase7.external.qualification.select_issue42_scalable --fixture ../issue42-verify-fixture --output ../issue42-verify-a
python -m experiments.phase7.external.qualification.select_issue42_scalable --fixture ../issue42-verify-fixture --output ../issue42-verify-b
python -m experiments.phase7.external.qualification.verify_issue42_selection --fixture ../issue42-verify-fixture --selection ../issue42-verify-a --repeat ../issue42-verify-b
sha256sum -c experiments/phase7/reports/m6_issue42_dataset_qualification_contract_v1.sha256
```

The CLI emits canonical JSON to stdout only. Exit 0 means the **synthetic global proposition** is independently proven, not that release is authorized; exit 2 means invalid or contradictory input; exit 3 means unproven/indeterminate (with the relevant synthetic report). All successful diagnostic reports retain `BLOCKED_ACTIVATION`, zero real admissions and all G0–G5 blocked.

The existing tiny fictional fixture independently demonstrates the expected coverage shortfall (training deficit 3,995 components, validation deficit 998). For solver-only in-memory stress cases the verifier handles a balanced 25,000-candidate constructed witness, plus the prior constrained 5,000-candidate validation alias trap and its known fixture witness. These checks do not convert the producer's actual earlier indeterminate stress run into a successful selection, nor do they establish end-to-end real release feasibility. Small exact-combination comparisons, producer isolation, report/manifest tampering (including rehashed forgeries), quota/rank contradictions, cross-role overlap, bounds, and postflight input/output mutation are regression cases.

Local pinned qualification suite: **296 passed** (240 existing + 56 new); both SHA-256 checks of the frozen contract passed. Remote CI and the new technical review are pending.

## Remaining activation and release requirements

1. Independently review this incremental verifier and complete dedicated pinned and general CI before merging.
2. Actual activation packet: authenticated source snapshots and permissions, real reviewer identity/capacity, retention and secure storage policy, verified full PSL and historical inventories/lineage, sealed holdout membership and custodian, approved acquisition schedule, real independent approval. Do not enable acquisition before that gate is separately approved.
3. Independently authenticated full runtime and implementation byte locks, actual source/label verification, duplicate/overlap/holdout audits, full corpus release build with real evidence/partition manifests, independent execution and verifier attestations, and documented actual G0–G5 review.
4. Keep #41 blocked until actual qualification has been approved under the frozen contract. No model or historical evidence changes.

**Limitations:** Shared synthetic parsing, evidence replay, and domain verification primitives remain in the trust boundary. Two byte-identical directories show agreement, not that separately executed builds occurred; matching source/runtime metadata is not an execution attestation. This check provides neither filesystem isolation against an active same-privilege writer nor a complete formal infeasibility proof for arbitrary 25,000-row instances. It is not an independent real corpus release verifier and cannot authorize activation.
