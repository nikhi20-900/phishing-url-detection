# Phase 7 M6 — Stage 4 Technical Execution Contract v0.1

**Status:** Proposed for independent review; not authorized for model promotion or a confirmatory run.
**Scope:** Issue #29 remediation and prospective frozen-model validation.
**Precedence:** This contract does not redefine or score the historical Stage 3 or PR #32–#38 experiments. Their manifests and results remain historical evidence.

## 1. Governance and existing evidence

- E0 is the frozen production control, E4 is a frozen experimental candidate. Hash both models, `src/features.py`, inputs, label evidence, feature schema, split code and configuration before and after evaluation. Abort on any mismatch. Nothing here authorizes training, promotion, threshold selection or changes to production.
- PRs #30 and #31 address postflight integrity and cache provenance. The separate Issue #29 fold audit reproduces the historical aggregate counts and verifies zero overlap under the historical curated PSL resolver.
- [PR #32 paired internal audit](m6_stage4_feature_parity_audit.md) documents the 54.48% vs 0.079% E4 FPR discrepancy; these are not independent external estimates. The rebuilt training set, research candidate and external experiment in #34–#38 are separate, completed research; the [external comparison](m6_fresh_external_results.md) failed its preregistered gate. Issue #39 and draft PR #40 identify incomplete benign page corroboration. Do not relabel those archives as qualified representative traffic.

## 2. Prospective sampling frame (proposed quantitative defaults)

The intended population is HTTP(S) URL requests inspected by an enterprise/web safety gateway. Quantitative defaults below are design proposals, not empirical deployment distributions. Before acquisition, an independent reviewer must approve the intended geography and consented sampling frame, source licenses, calendar window and structure quotas. If no lawful representative traffic sample exists, call the cohort a **domain-disjoint coverage benchmark**, not representative traffic.

| Parameter | Proposed requirement |
| --- | --- |
| Geography | Global public web; report observed source geography/unknown separately; no inference from TLD alone |
| Acquisition | 90 consecutive days; write explicit UTC start/end dates and source snapshots to the approved preregistration before collection |
| Legitimate | At least 5,000 verified URLs, at least 5,000 distinct domain groups |
| Phishing | Separate cohort of at least 1,000 verified URLs and 1,000 distinct domain groups |
| Diversity | At least three independent acquisition sources per cohort; no source >50% of either cohort; report geography, sector and acquisition date coverage |
| Benign strata | Homepage root 20%, single-level path 20%, multi-level path 30%, root with query 10%, path and query 15%, special syntax 5% (mutually exclusive, use the frozen structural classifier) |
| Phishing strata | Preserve naturally observed structure proportions after domain deduplication; report all six strata, including sparse cells; no outcome-driven filtering |
| Errors/exclusions | Keep rejection reason, counts, source and stratum; no replacement based on model prediction; missing targets prevent claims of achieved coverage |

Quotas above ensure structural coverage, not representativeness. Only a consented deployment sample with documented inclusion probabilities and preregistered weights can support population-weighted estimates. A stratified/curated sample must present per-stratum results and unweighted overall estimates as cohort-specific. Do not collect sensitive URL query data without authorization; redact public artifacts, retain restricted evidence and cryptographic identifiers.

## 3. Independent labels and overlap

Maintain benign and phishing acquisition and review ledgers separately. For legitimate labels, retain timestamped original URL/source identifier, independent provenance and admissible contemporaneous evidence of legitimate page purpose/ownership and verification decision; source membership, a known domain or HTTP status alone is insufficient. For phishing labels, require time-stamped corroborated incident or trusted tracker evidence of phishing at the original URL, source/version, review and adjudication. Do not visit live potentially malicious URLs; use consented, authorized archival evidence in a safe offline process. Apply blinded review/adjudication and retain conflicts as exclusions. If either cohort is unavailable, restrict claims to the validated class; in particular benign-only validation cannot estimate independent phishing recall.

Before model scoring, compare both cohorts against E0's complete training inventory, E4's training inventory, validation/internal test splits, historical external and M5.1 qualified benchmarks, previous frozen external experiment, and each other. Resolve registered domains independently using a **complete pinned PSL (including private suffix policy)** and the historical project resolver; reject overlap under either policy. Record PSL version/digest and unresolved records; missing inventories prevent an unqualified independence claim. Domain grouping covers subdomains; canonical URL duplicates and redirects are separately audited. Freeze URL canonicalization (lowercase scheme/host, IDNA host, default port removal, remove fragment, preserve path/query semantics and order; do not decode or rewrite reserved delimiters). Group redirect source and documented destination and exclude overlap on either; unresolved redirect/evidence conflicts must be held out. Never feed canonicalized strings to the production extractor in place of the observed raw serving input. Record URL and domain overlap counts by inventory and cohort, and reject detectable overlap before lock.

## 4. Feature parity acceptance (preregister before audit)

Use identical raw URL rows through the actual normal serving path and independently through the dataset feature build; assert ordered feature names and class mapping (0 phishing, 1 legitimate). Compare the legacy PhiUSIIL precomputed columns separately as a diagnostic, not as a deployable input.

| Check | Proposed frozen rule |
| --- | --- |
| Integer/count/binary features | Exact equality on each row; report mismatch count |
| Four ratios | Report exact match %, absolute and relative error; accept only abs(a-b) ≤ 1e-12 + 1e-10 × abs(b), with serving value b as reference |
| Missing, infinity, NaN, extraction failure, dtype/order mismatch | Zero allowable; report counts and abort scoring for any unexpected failure |
| Per-row parity | 100% rows meet all 18 feature rules for the production/rebuild comparison |
| Legacy precomputed comparison | Report the same diagnostics but do not interpret failure as a serving-path pass |

Report per-feature exact-match percentages, maximum/quantile absolute and relative errors (relative error undefined when reference is zero; report separately), and all-feature pass rate. The fixed tolerance is a prospective rule, not the tolerance used in the historical #32 replay. Do not revise after inspecting prospective results. Any change requires a new version and independent untouched cohort.

## 5. Locked evaluation

Use frozen E0/E4 only; load the pinned serialization-compatible runtime. Score each admitted URL once through the production feature function. Track 2 legacy inputs are diagnostic only, never substitute for serving evaluation. Freeze the thresholds **0.50 and 0.75**, with 0.75 the historical operational diagnostic point; no model or threshold optimization using this cohort. Report confusion matrices, legitimate FPR and phishing recall with numerator/denominator, exact 95% Clopper–Pearson CIs for the one-domain-per-row sampling design, paired difference and 95% paired domain-bootstrap CIs (10,000 resamples, seed 42), exact paired McNemar tests on each class (Holm correction across thresholds/classes). Report threshold-specific metrics by source, geography and stratum, marking sparse cells and undefined metrics; no independent precision claim from artificial class balance. For PPV/FAM, use disclosed hypothetical prevalence 0.0001, 0.001 and 0.01 and propagate uncertainty. Publish missing/invalid scores and fail the run rather than silently dropping admitted rows. No statistical claim of operational readiness arises from these diagnostic thresholds alone.

Before any predictions, hash and freeze the complete cohorts, verification/overlap manifests, thresholds, exclusion rules, statistical code, tolerances and computational environment. Operational deployment gates require explicit stakeholder-approved limits on FPR, recall/non-inferiority and uncertainty before scoring; this draft does not invent authorization limits. Any failed qualification, parity or integrity gate stops confirmatory evaluation.

## 6. Dependencies and exit conditions

| Milestone | Work | Exit |
| --- | --- | --- |
| M7.1 | Issue #29 remediation | Independent fold evidence, cache tests, integrity checks, corrected wording and frozen outputs |
| M7.2 | Feature parity | Reproduce #32; prospective normal serving vs rebuild rules verified |
| M7.3 | Benchmark design and collection | Reviewed, preregistered, verified and independently disjoint cohorts; #39/#42 qualification gaps resolved |
| M7.4 | Frozen E0/E4 evaluation | Fully reproducible, locked serving-path metrics and uncertainty; publish failures as failures |
| M7.5 | Independent review | Review evidence, qualifications, limitations; no automatic promotion |

This version is a proposal: dates, permissible sources, representativeness evidence and stakeholder operational limits must be approved and frozen in a new version before prospective acquisition or scoring as applicable. If qualified evidence cannot be obtained, record the limitation and stop rather than weakening gates.
