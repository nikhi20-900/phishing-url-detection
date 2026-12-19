# Issue #42 — Stage B: bounded synthetic selection reference

**Status:** synthetic-only implementation; **BLOCKED_ACTIVATION**. Issue #42 remains open and #41 remains blocked. This adds a reference oracle for the selection rule in [frozen contract v1.0](m6_issue42_dataset_qualification_contract_v1.md), building on merged PR #48 at `82cffd106618e9ee0f07c40bc97cd41f009ac9fb`. It does not amend the contract, qualify a corpus, reserve a real holdout, approve sources, or authorize real-data acquisition. Post-merge CI #105 for PR #48 passed.

## Scope and selection rules

The command accepts only the hash-locked fictional fixtures from PR #48. It replays evidence ingestion and independently recomputes domain, canonical deduplication, intake and component/role checks using the existing synthetic verifier primitives. It reconstructs the candidate rank from the frozen seed, raw URL digest, exact source snapshot digest and record ID. Category is the preclassified simulated fixture category, not a verified real site category. It neither consumes a hand-authored eligibility report nor trusts an externally supplied role or rank. It does not read actual archived pages, historical inventories or model artifacts.

The CLI uses the unmodified frozen totals (no quota, rank, role or resource-limit override):

| Role | Homepage | Single path | Deep path | Query bearing | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 800 | 1,000 | 1,400 | 800 | 4,000 |
| Validation | 200 | 250 | 350 | 200 | 1,000 |

The reference applies one binary decision per eligible candidate within its fixed role, at most one per conservative component, exact per-stratum totals, at least three source families at or above the 10% floor, each family capped at 50%, at least four known categories at or above the 10% floor, each category capped at 40% and unknown at most 10%. Fractional floors are rounded upward and caps downward using exact rational arithmetic. Unknown cannot satisfy the known-category floor. Overlapping component upper bounds within each bucket are **necessary conditions**, not additive counts or proofs of joint feasibility.

An exact, single-worker, inclusion-first depth-first search visits candidates in frozen canonical rank order. If the first inclusion branch has any feasible solution, that solution is preferred to every solution excluding the candidate; this applies recursively and implements lexicographic inclusion preference. If exclusion is explored, the inclusion branch has been disproven, not merely skipped. Necessary-condition bounds may prove infeasibility before search. If all feasible branches are exhausted, infeasibility is proved; if a deterministic resource limit interrupts the search, the outcome is UNKNOWN, not infeasible. No role reassignment, quota substitution, partial or interrupted selection is published.

The solver version is `issue42-binary-reference-v1`, with its implementation SHA-256 recorded, a fixed maximum of 60 candidate rows per role and 100,000 visited search nodes per role. It is intentionally a **small exact reference solver**, not a scalable production solver: the actual 4,000/1,000 targets exceed its search capacity. Full targets are used exclusively for the fixture's necessary-condition audit; successful small-quota, diversity, alias and tie-breaking cases are tested in memory against a separate exhaustive combinations oracle. There are no public CLI overrides for these miniature test-only quotas. A candidate/resource cap or time/resource limit in a future production solver must never be treated as proof of infeasibility. The production-scale pinned solver, its independently verified selection certificate/replay and feasibility/resource validation at 25,000 review-budget scale remain to be implemented before actual qualification.

## Reproduction (offline)

From the repository root, using existing requirements and new temporary directories outside the checkout:

```sh
python -m experiments.phase7.external.qualification.create_synthetic_fixture --output ../issue42-selection-fixture
python -m experiments.phase7.external.qualification.select_issue42_synthetic --fixture ../issue42-selection-fixture --output ../issue42-selection-A
python -m experiments.phase7.external.qualification.select_issue42_synthetic --fixture ../issue42-selection-fixture --output ../issue42-selection-B
diff -r ../issue42-selection-A ../issue42-selection-B
PYTHONPATH=. pytest -q experiments/phase7/tests/test_issue42_synthetic_selection.py experiments/phase7/tests/test_issue42_synthetic_pipeline.py
sha256sum -c experiments/phase7/reports/m6_issue42_dataset_qualification_contract_v1.sha256
```

Expected reference report with the existing 14-row fictional fixture: 8 evidence/domain-eligible candidates in 7 conservative components. Train has 6 eligible candidates in 5 components versus 4,000 required; validation has 2 in 2 versus 1,000 required. Necessary total-component shortfalls are 3,995 and 998, respectively. Source/category and stratum upper-bound shortfalls are also reported. The status is `SYNTHETIC_SHORTFALL_PROVEN` for this deliberately small fictional pool, not an empirical finding about actual archives. The report retains `BLOCKED_ACTIVATION`, zero real admissions and no partitions. A second fresh calculation produces byte-identical output. Never interpret these synthetic shortfalls as a failed real-data experiment.

The new directory contains only `selection.json` (canonical deterministic conditions/status, hashes, counts and solver diagnostics) and `output-manifest.json` (output digest). No raw fixture URLs, payloads, train.csv or val.csv. Input and frozen contract are rechecked after calculation; solver bytes and staged canonical output are checked before atomic no-clobber publication. Replay and graph checks reuse existing synthetic evidence/parser primitives; the tests use an independent small-space exhaustive combinatorial reference for the search logic, not an independent real-release verifier. The only positive statuses from in-memory tests are reference feasibility, never qualification.

## Verification

153/153 focused regression tests passed locally (114 existing plus 39 new); the independent combinations oracle is compared on 20 reproducible candidate permutations/families/categories, alongside exact frozen integer quotas, small feasible and infeasible cases, source/category diversity, component conflicts, rank preference, resource exhaustion, exclusion of partial results, unknown category and integrity/no-clobber tests. Two runs with the existing fixture were byte-identical. Both frozen v1 checksums passed. The local run is limited to the focused suite; the existing full regression and CI are required separately on the new PR. The Linux no-clobber implementation is exercised; this addition does not expand runtime testing of other platforms.

## Remaining Issue #42 work

- Independently review this bounded selection reference and CI.
- Implement the production-scale, pinned integer feasibility solver and separately reviewed release verification; prove exact deterministic selection and resource-limited failure handling at declared scale.
- Implement real activation manifest and permissions/lineage verification, verified full pinned PSL and historical inventories, sealed independent holdout membership, actual blinded evidence review workflow, and secure release builder/verifier. Real collection remains blocked until the actual prerequisites and independent approval are verified.
- Only G0–G5 PASS on an actual independently reviewed release can qualify a corpus. Do not start #41, fit models, select thresholds or modify frozen evidence.
