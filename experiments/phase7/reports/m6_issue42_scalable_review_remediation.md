# Issue #42 — PR #53 technical review remediation (synthetic only)

The initial review was anchored to `fa66b140487c1447953adae24d54489030873c5a`: [PR #53](https://github.com/nikhi20-900/phishing-url-detection/pull/53). General CI #108 and both pinned-solver workflows passed, but three synthetic-scope defects were reproduced. This addendum preserves the initial report, [frozen v1 policy](m6_issue42_dataset_qualification_contract_v1.md), historical outputs and model artifacts unchanged.

## Fixes

| Review finding | Remediation |
| --- | --- |
| Cross-record holdout custodian overlap | Collect the simulated development initial reviewer/adjudicator IDs and simulated holdout custodian ID; reject any overlap when both records are locked, including partial packets. Unverified records remain null, not fabricated. |
| Mixed-exercise mock locks | Require all SIMULATED_LOCKED records to share one synthetic exercise ID, even when only a subset is locked. The report records the coherent exercise ID (null if none locked). Rehashing an unrelated record no longer bypasses the cross-record check. Individual mock locks still cannot authenticate real sources or actual identities. |
| Late backend verdict | Capture the earlier of the role deadline and per-call deadline before the native probe; recheck the monotonic clock after return. At or beyond either deadline, discard the answer, including a feasible witness or an infeasibility verdict, and report UNKNOWN with no selected IDs. The backend's time limit is cooperative; this is a late-result guard, not a hard native-process watchdog. Configured limits are unchanged. |

The regression suite includes six rehashed custodian/development-reviewer overlap cases (both initial reviewers and adjudicator, complete/partial packets), two mixed-exercise cases, four coherent partial/empty packets, and sixteen deterministic deadline combinations (initial/forced probe, role/per-call limit, feasible/infeasible and exact-boundary/overrun). Successful complete and partial mock checks still leave all nine actual prerequisites unverified and `BLOCKED_ACTIVATION`.

## Constrained scale regression

Preserve the review's synthetic validation pool of 5,000 candidates at the actual frozen validation target of 1,000 domains. The original 1,000 exact quota-satisfying rows remain present; a single earlier-ranked homepage alias shares a required deep-path component. The greedy witness fails even though an independently checked valid selection exists. The original review returned UNKNOWN at 512 backend probes (approximately 59 seconds locally), without any selected IDs.

Two regression paths execute the same fixture:

- A one-probe **test-only** budget must report UNKNOWN, no selection, never infeasibility. Production solver limits are not changed.
- The full configured 512-probe / 60-second role budget runs in mandatory pinned-solver CI (Python 3.11 and 3.12) and when `ISSUE42_REQUIRE_PINNED=1` is set locally. It accepts only the exact 1,000-ID canonical solution or an explicit UNKNOWN with zero selected IDs. Timing and exact call count are not assertions; neither a false infeasibility result nor a partial selection is accepted.

This is an in-memory synthetic regression, not evidence of representative data, a qualified corpus, or a guarantee of difficult large-instance performance. The earlier 25,000-candidate balanced fast-path and the separate 20,000-row backend witness test remain intact. A better exact solver strategy may be required for constrained real-scale pools; do not loosen preregistered quotas, rank preference, or resource governance in response to actual data.

## Verification

Run:

```sh
PYTHONPATH=. ISSUE42_REQUIRE_PINNED=1 python -m pytest -q experiments/phase7/tests/test_issue42*.py
sha256sum -c experiments/phase7/reports/m6_issue42_dataset_qualification_contract_v1.sha256
```

Local pinned run: **240/240 passed** (210 prior plus 30 new, including the full-budget stress case), and both frozen v1 checksums passed. The dedicated workflow already sets the required pinned flag; normal CI does not have to run the full-budget stress case when using a different runtime. All tests use only synthetic fixtures and in-memory mock identities. Full CI and anchored technical re-review are required before merging.

## Governance

Issue #42 remains open. Issue #41 remains blocked. The real activation manifest, permissions/availability, full pinned PSL and historical lineage, sealed real holdout, independent identity/review and release verification are not established. No real collection, model work, scoring, threshold selection, promotion or qualification. Neither a mock packet nor a synthetic feasible selection authorizes any real action.
