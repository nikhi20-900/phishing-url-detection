# Issue #42 — Sparse synthetic feasibility and blocked activation preflight

**Status:** synthetic implementation only, not release qualification. Maintainer-approved PR #52 merged at `aaf2c951e8014f4343b0781043b4400deef995d0` following CI #106 and author-account technical review (153 focused tests, 2,000 additional exhaustive comparisons). The [frozen v1.0 contract](m6_issue42_dataset_qualification_contract_v1.md) is unchanged, Issue #42 open, and Issue #41 blocked. **No real data activation, collection, model fitting, scoring, threshold selection, promotion or change to frozen history.**

## Solver

The sparse integer model uses binary candidate decisions and auxiliary binary source-family/category qualification indicators, exact per-role strata counts, one selected row per conservative component, source/category floor counts and per-family/category caps, and a separate unknown-category cap. The implementation independently checks every accepted integral witness using integer counts, fixed bounds, and component uniqueness. It explicitly fixes each canonical rank bit to 1 whenever a checked witness supports inclusion; otherwise it tests forced inclusion, choosing 0 only if the pinned backend reports infeasibility or the already-fixed prefix makes inclusion impossible. It uses no approximate weighted rank objective, role reassignment, relaxed quotas, partial selections, or heuristic acceptance. A checked greedy solution is used only as a feasible witness; it does not override earlier-rank feasibility fixing.

The sparse implementation uses the isolated pinned NumPy 2.3.5 / SciPy 1.17.0 / HiGHS 1.8.0 environment, single worker, seed 0, zero configured objective gaps, strict integral witness validation. The bounded reference solver is retained unchanged. The MILP solver supports a global pool limit of 25,000 fictional candidates, at most 512 backend probes per role, 5,000 nodes per probe and up to 15 seconds per probe / 60 seconds elapsed per role for backend probing. Resource interruption, invalid returned witness or nonterminal solver status produces an indeterminate result and no partial selected IDs. A backend-reported infeasible status is distinguished from a mathematical necessary-condition shortfall; it is not a separately checked formal infeasibility certificate. Numerical backend limitations, wheel hashes, full environment/implementation locks, independently reviewed real verifier, and worst-case resource limits remain activation prerequisites. Complete arbitrary 25,000-row adversarial instances are not guaranteed to solve within limits.

## Scale verification

- 25,000 in-memory fictional candidates across two roles (20,000 train, 5,000 validation), with four alternatives per component, and the **actual frozen** 4,000/1,000 target counts.
- Exact 4,000 + 1,000 selection, identical selected IDs and diagnostic report under reversed input ordering, independently checked witness counts.
- The balanced scale fixture takes the checked greedy-witness fast path, **not** 25,000 MILP probes. A separate sparse-backend test solved the full 20,000-row train problem with all constraints, independently rechecked its witness; small alias/stratum traps exercise forced MILP decisions. Thirty seeded small cases agree with the exact reference. This is solver-only scale coverage, not performance of a complete 25,000-real-record ingestion/release pipeline.
- On the existing 14-candidate synthetic archive fixture, the real frozen quotas necessarily fail: 5 training and 2 validation distinct components, deficits 3,995 / 998. Two repeats are byte-identical and yield zero real admissions. This is an expected synthetic shortfall, not actual source insufficiency.
- All selection outputs are canonical checksummed diagnostics, no raw URLs, label corpus or real partitions. The CLI replays the existing synthetic evidence/domain checks and locks input/contract/solver and output bytes; no external eligibility/rank/role claims accepted. No full independent release verifier is claimed.

## Activation preflight (fail-closed)

The blocked-only preflight reads actual frozen policy bytes (both hashes) and reports nine unresolved activation prerequisite families, always `BLOCKED_ACTIVATION`. An optional **simulated-only** mock manifest has exact schema, mode/contract lock, canonical per-record digest, exact prerequisite coverage, explicit synthetic identifiers, and only UNVERIFIED or SIMULATED_LOCKED states. It checks minimum simulated initial-review capacity and distinct initial/adjudicating review IDs; separate simulated technical/maintainer IDs; simulated holdout aggregate domain counts, custodian and digest; simulated historical inventory count; other mock prerequisites use opaque simulated lock references. Swapping, rehashing invalid metadata, stale digests, missing records, and attempts to claim PASS/real mode are rejected. Even all nine simulated locks cannot authorize real activity. Mock evidence digests bind the mock record itself, **not** bytes or validity of any real source permissions, evidence inventories, secure storage, approval, schedule or holdout. No real manifest reader or activation switch is implemented. A separately reviewed real manifest and actual artifact/rights/identity/lineage/holdout authentication are still required. The scalable fixture report includes the frozen blocked readiness summary.

## Reproduce (offline with synthetic inputs only)

Use an isolated environment; do not change the historical model dependencies.

```sh
python -m venv /tmp/issue42-solver-env
. /tmp/issue42-solver-env/bin/activate
python -m pip install -r experiments/phase7/requirements-issue42-solver.txt
PYTHONPATH=. ISSUE42_REQUIRE_PINNED=1 python -m pytest -q experiments/phase7/tests/test_issue42*.py
python -m experiments.phase7.external.qualification.activation_preflight
python -m experiments.phase7.external.qualification.create_synthetic_fixture --output ../issue42-scale-fixture
python -m experiments.phase7.external.qualification.select_issue42_scalable --fixture ../issue42-scale-fixture --output ../issue42-scale-a
python -m experiments.phase7.external.qualification.select_issue42_scalable --fixture ../issue42-scale-fixture --output ../issue42-scale-b
diff -r ../issue42-scale-a ../issue42-scale-b
sha256sum -c experiments/phase7/reports/m6_issue42_dataset_qualification_contract_v1.sha256
```

210 focused tests passed locally (153 prior + 41 scalable + 16 preflight) under the pinned solver versions. Main project CI may skip solver-specific tests when using other versions; the dedicated workflow requires the pinned environment on Python 3.11 and 3.12 and fails (never skips) for a mismatch. Full new PR CI remains pending. The platform-specific exclusive publication behavior is inherited from PR #48.

## Remaining real qualification gates

- Technical review of this implementation, mandatory pinned CI and post-merge checks.
- Actual activation packet, real source licenses and availability, verified bytes of full PSL and all historical inventories with documented residual lineage, sealed holdout custodian and membership, independent human review/approval with genuine identities, and secure storage/retention.
- Actual solver/runtime byte locks, independent canonical selection replay and full corpus release build/verifier, all G0–G5 passing on actual evidence. Real data collection remains blocked pending verified activation. No model work before the separate #41 prerequisites are met.
