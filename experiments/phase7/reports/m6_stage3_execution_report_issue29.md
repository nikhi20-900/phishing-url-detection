# Phase 7 Milestone 6 — Stage 3 Diagnostic Execution Report (Issue #29, editorial revision v1)

**Original execution date (UTC):** 2026-11-26

**Revision status:** Editorial correction only. The [original report](m6_stage3_execution_report.md) remains byte-for-byte frozen (SHA-256 `c3cd3b296cfa2a9ea25979bc142ed9d58fb752f8ed8d8fde333f3c5a39dbaaa1`); all numerical results below are historical, not new model evaluation. This revision supersedes the original's interpretive wording. See the [independent fold partition audit](m6_stage3_fold_diagnostics_issue29.json) for new model-free evidence and the [Stage 4 execution contract](m6_stage4_technical_execution_contract.md) for proposed governance.
**Milestone:** Phase 7 — M6 Operational Readiness & Diagnostics (Stage 3: Multi-Holdout Inference & Stratified Evaluation)
**Execution Script:** `experiments/phase7/evaluation/evaluate_multi_benchmark_generalisation.py`
**Governance Status:** Read-Only Diagnostic Execution (Models `E0`, `E4`, all datasets, thresholds, and `src/features.py` strictly frozen)

---

## 1. Executive Summary

Stage 3 executes sections **M6.4 through M6.7** of the Phase 7 Milestone 6 Operational Readiness Specification under strict read-only cryptographic locks. Neither the frozen Production Control (`E0`) nor Candidate (`E4`) was retrained, fine-tuned, recalibrated, or promoted.

Key empirical findings across all four diagnostic pillars:

1. **Structural & Institutional False-Positive Pervasiveness (M6.4):** Across the M5.1 qualified external benchmark ($N=1,300$), severe legitimate false-positive rates persist uniformly across every URL structural stratum at operational threshold $T=0.75$ (ranging from `84.24%` on `homepage_root` to `100.00%` on `path_and_query` and `special_syntax_variants` for `E0`). Across all five institutional legitimate sectors (`academic_research`, `ecommerce_retail`, `technical_documentation`, `government_public_stats`, `banking_finance`), false-positive rates range from `83.20%` to `99.20%` (`E0`) and `86.40%` to `97.60%` (`E4`), showing widespread failure across the sampled M5.1 URL patterns and sectors; this is not a population-representative estimate.
2. **Observational Attribution Analysis (M6.5):**
   - **Not 1D Out-of-Bounds:** `99.92%` (`1,299 / 1,300`) of M5.1 URLs fall inside the univariate $[\min, \max]$ training bounding box of every single one of the 18 features (`0.0769%` union out-of-range rate). This rules out individual-feature extrema as a sufficient explanation for most errors; joint distribution shift remains a hypothesis, not a proven cause.
   - **Lexical Signal Exists:** An observational 5-fold domain-grouped ($0$ domain overlap) $L_1$-regularized logistic regression diagnostic probe achieves **OOF ROC-AUC = `0.9407`** and **OOF FPR = `3.54%`** at $T=0.75$. This empirically shows that the 18 lexical features carry strong discriminative signal on the M5.1 distribution, which neither frozen tree ensemble captured.
   - **Augmentation Scale and Tree Geometry:** Candidate `E4` received only `77` augmented benign rows (`phase7_m1_2_2_benign`) out of `170,615` training instances (`0.0451%`), alongside similar mean depth in the 100-tree ensembles (`mean depth 24.26` vs `24.18` in `E0`). Neither observation identifies the effect of augmentation on model behaviour.
3. **Training-Serving Skew & Cross-Benchmark Collapse (M6.6):** Separating `internal_test` ($N=34,092$) by input semantics exposes severe training-serving feature mismatch on `E4`: under deployed feature extraction (`Track 1`), `E4` legitimate FPR jumps to **`54.48%`** at $T=0.75$ (McNemar $\chi^2 = 10,971.36, p = 0.0$), whereas on precomputed PhiUSIIL CSV columns (`Track 2`) `E4` maintains **`0.079%`** FPR. On external benchmarks via deployed extraction, both models collapse: on `m5_1_qualified_external` at $T=0.75$, `E0` yields **`94.15%` FPR** (`97.08%` recall) and `E4` yields **`92.62%` FPR** (`99.23%` recall; McNemar $\chi^2 = 9.80, p = 0.00175$).
4. **Catastrophic Bayesian Operational Unviability (M6.7):** Under an illustrative web gateway prevalence prior ($\pi = 0.0001$, 1 phishing URL per 10,000), `E0` generates a **False Alarm Multiplier (FAM) of `9,697.9`** (`PPV = 0.0103%`) and `E4` generates **`9,332.4`** (`PPV = 0.0107%`) on M5.1 at $T=0.75$. Neither frozen model is operationally deployable without architectural remediation.

---

## 2. Cryptographic Integrity & Governance Audit

The historical report records the following SHA-256 locks. The original evaluator checked the feature extractor before execution but omitted it from postflight; PR #30 subsequently added that check. The new fold audit does not rerun either model:

| Asset Category | Repository Path | Verified SHA-256 Digest |
| :--- | :--- | :--- |
| **Frozen Control `E0`** | `models/random_forest_model.joblib` | `95f09ddc7bda88bad29cf8329a5ee83f74079da24d4e916427e95524d02f39bb` |
| **Frozen Candidate `E4`** | `models/phase7_candidates/rf_augmented_e4.joblib` | `0f872c0fa3d7f6bedfb5ed922355bb121f9c80d9bd2f991ad1cbb46be08c6f1b` |
| **Training Partition** | `experiments/phase7/datasets/splits/train.csv` | `9297458d03841fbe9c32bae7c4ad323e1b3f0b221c0c755f912350808d0c6892` |
| **Internal Test Split** | `experiments/phase7/datasets/splits/internal_test.csv` | `ce004e9d8e65ea8c09175d904d4a5fee0442acc4b127af6a98f58ae0aed0e2cf` |
| **Historical External** | `data/external/external_validation_benchmark.csv` | `88525183abd402e385c6329c49b8d551db86b22bcf03d8429de37d477c8312c3` |
| **M5.1 Qualified External** | `experiments/phase7/external/datasets/m5_1_qualified_benchmark.csv` | `f6cdbf797b683d6c82d7b5c72c6ddf35aba7cbb448edafc2d68e67e26695fc88` |
| **Feature Extractor** | `src/features.py` | `f581fd8e38640623e0831767baf242424b5b18262ea7532a533d916d2faabe68` |

Note on label mapping: Both ensembles follow `classes_ = [0, 1]`, where **Class `0` = Phishing** and **Class `1` = Legitimate**. Phishing score is $P(\text{Phishing}) = \text{predict\_proba}[:, 0]$, triggering a Phishing alert when $P(\text{Phishing}) \ge T$.

---

## 3. Section M6.4 — Stratified & Institutional Sector Error Analysis

**Artifact:** `experiments/phase7/reports/m6_stage3_stratified_sector_analysis.json`
**Target Benchmark:** `m5_1_qualified_benchmark.csv` ($N = 1,300$: $650$ Legitimate, $650$ Phishing; $0$ URL parsing anomalies).

### 3.1 Structural URL Strata (Threshold $T = 0.75$)

Every URL belongs to exactly one mutually exclusive stratum determined via `classify_structural_stratum(url)`. Confidence intervals are exact 95% Clopper-Pearson intervals.

| Structural Stratum | $N_{\text{total}}$ ($n_p / n_l$) | `E0` Recall [95% CI] | `E0` FPR [95% CI] | `E4` Recall [95% CI] | `E4` FPR [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `special_syntax_variants` *(Small $n_l < 30$)* | 12 (10 / 2) | `100.00%` [69.15%, 100.00%] | `100.00%` [15.81%, 100.00%] | `100.00%` [69.15%, 100.00%] | `100.00%` [15.81%, 100.00%] |
| `root_with_query` | 73 (8 / 65) | `100.00%` [63.06%, 100.00%] | `98.46%` [91.72%, 99.96%] | `100.00%` [63.06%, 100.00%] | `95.38%` [87.10%, 99.04%] |
| `path_and_query` | 153 (23 / 130) | `100.00%` [85.18%, 100.00%] | `100.00%` [97.20%, 100.00%] | `95.65%` [78.05%, 99.89%] | `89.23%` [82.59%, 93.99%] |
| `homepage_root` | 533 (368 / 165) | `95.11%` [92.38%, 97.08%] | `84.24%` [77.77%, 89.44%] | `99.18%` [97.64%, 99.83%] | `84.85%` [78.45%, 89.95%] |
| `single_level_path_no_query` | 228 (113 / 115) | `99.12%` [95.17%, 99.98%] | `93.04%` [86.75%, 96.95%] | `99.12%` [95.17%, 99.98%] | `95.65%` [90.15%, 98.57%] |
| `multi_level_path_no_query` | 301 (128 / 173) | `100.00%` [97.16%, 100.00%] | `98.27%` [95.02%, 99.64%] | `100.00%` [97.16%, 100.00%] | `99.42%` [96.82%, 99.99%] |

*(At $T=0.50$, legitimate FPR reaches `100.00%` on `root_with_query`, `path_and_query`, `multi_level_path_no_query`, and `special_syntax_variants` for `E0`, and `86.67%` / `96.52%` on `homepage_root` and `single_level_path_no_query` respectively.)*

### 3.2 Institutional Legitimate Sectors ($T = 0.75$)

All five institutional sectors consist exclusively of verified legitimate URLs ($n_p = 0$); phishing recall is mathematically undefined and explicitly recorded as **`Undefined (n_p = 0)`**.

| Institutional Sector | Legitimate $n_l$ | Phishing Recall | `E0` FP / TN | `E0` FPR [95% CI] | `E4` FP / TN | `E4` FPR [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `academic_research` | 163 | `Undefined (n_p = 0)` | 159 / 4 | `97.55%` [93.84%, 99.33%] | 155 / 8 | `95.09%` [90.56%, 97.86%] |
| `ecommerce_retail` | 131 | `Undefined (n_p = 0)` | 127 / 4 | `96.95%` [92.37%, 99.16%] | 120 / 11 | `91.60%` [85.47%, 95.73%] |
| `technical_documentation` | 125 | `Undefined (n_p = 0)` | 124 / 1 | `99.20%` [95.62%, 99.98%] | 122 / 3 | `97.60%` [93.15%, 99.50%] |
| `government_public_stats` | 125 | `Undefined (n_p = 0)` | 104 / 21 | `83.20%` [75.47%, 89.29%] | 108 / 17 | `86.40%` [79.12%, 91.87%] |
| `banking_finance` | 106 | `Undefined (n_p = 0)` | 98 / 8 | `92.45%` [85.67%, 96.69%] | 97 / 9 | `91.51%` [84.49%, 96.04%] |

---

## 4. Section M6.5 — Observational Attribution Analysis

**Artifact:** `experiments/phase7/reports/m6_stage3_attribution_disentanglement.json`

### Factor A: 1D Univariate Bounding-Box Support
- Across all 18 deployed features comparing `train.csv` ($N=170,615$) to `m5_1_qualified_benchmark.csv` ($N=1,300$), **1,299 out of 1,300 URLs (`99.923%`)** fall entirely within the univariate training bounds $[\min_f, \max_f]$ across all 18 features.
- Only `1` record (`0.0769%`) falls below a 1D training minimum (`TLDLength = 0` on an IP-host URL vs training minimum `2.0`). Zero records breach 2 or more feature bounds simultaneously.
- **Methodological Conclusion:** Univariate range satisfaction is a necessary but *not sufficient* condition for in-distribution coverage; the extent of joint 18-dimensional coverage was not established by the univariate audit.

### Factor B: Domain-Grouped Lexical Diagnostic Probe
- **Validation Protocol:** 5-fold `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by the frozen curated (not full) PSL `registered_domain` (`src.psl_snapshot.extract_psl_registered_domain`) with standardized features (`StandardScaler` + $L_1$-regularized `LogisticRegression`). Every validation fold contains exactly `130` legitimate and `130` phishing URLs across `161–162` distinct domain groups with **`0` domain leakage**.
- **Out-of-Fold Diagnostic Metrics:**
  - **OOF ROC-AUC:** `0.9407` (`0.94065`)
  - **OOF PR-AUC:** `0.9483` (`0.94827`)
  - **At $T = 0.50$:** Phishing Recall = `85.08%`, Legitimate FPR = `12.92%`, Macro-F1 = `0.8608`
  - **At $T = 0.75$:** Phishing Recall = `72.77%`, Legitimate FPR = `3.54%`, Macro-F1 = `0.8440`
- **Epistemic Boundary:** This probe is strictly an empirical out-of-fold baseline measuring linear separability under domain-disjoint grouping. It is an observational diagnostic fit and is NOT an E0/E4 candidate, retraining, or proof of a theoretical ceiling.

### Factor C: Class-Conditional Feature Overlap & Correlation
Inter-class Wasserstein-$W_1$ distances and target correlations (`1 = Legitimate, 0 = Phishing`) on M5.1 highlight structural differences between legitimate and phishing URLs within M5.1:
- **`DomainLength`:** Inter-class $W_1 = 9.511$, Pearson $r = -0.5228$ ($p = 4.30 \times 10^{-92}$), Spearman $\rho = -0.5154$.
- **`URLLength`:** Inter-class $W_1 = 6.706$, Pearson $r = -0.0763$ ($p = 0.00592$), Spearman $\rho = -0.0796$.
- **`DegitRatioInURL`:** Inter-class $W_1 = 0.0790$, Pearson $r = -0.4206$ ($p = 7.16 \times 10^{-57}$), Spearman $\rho = -0.4443$.
- **`TLDLength`:** Inter-class $W_1 = 0.7108$, Pearson $r = -0.4007$ ($p = 2.55 \times 10^{-51}$), Spearman $\rho = -0.4752$.
- **`IsHTTPS`:** Inter-class $W_1 = 0.2092$, Pearson $r = 0.3418$ ($p = 6.15 \times 10^{-37}$).
- **`SpacialCharRatioInURL`:** Inter-class $W_1 = 0.01915$, Pearson $r = 0.2983$ ($p = 3.90 \times 10^{-28}$), Spearman $\rho = 0.3091$.
- **`NoOfOtherSpecialCharsInURL`:** Inter-class $W_1 = 0.4831$, Pearson $r = -0.0270$ ($p = 0.3306$).

### Factor D: Augmentation Scale & Ensemble Tree Geometry

The descriptive comparison does not establish that augmentation dilution caused E4 performance or tree geometry. Node and leaf counts also differ.
- **Augmentation Scale:** Candidate `E4` was trained on `170,615` samples consisting of `170,538` PhiUSIIL rows plus `77` augmented benign rows (`phase7_m1_2_2_benign` allocated to `train.csv`, out of `119` total M1.2.2 instances where `42` were assigned to val/test splits). Augmented benign samples comprised only **`0.0451%`** of training data.
- **100-Tree Structural Comparison:**
  - **Tree Depth:** `E0` mean `24.18` (SD `2.47`, range `19–34`) vs `E4` mean `24.26` (SD `2.32`, range `20–32`).
  - **Total Node Count:** `E0` `129,678` (mean `1,296.78`/tree) vs `E4` `147,430` (mean `1,474.30`/tree).
  - **Total Leaf Count:** `E0` `64,889` (mean `648.89`/tree) vs `E4` `73,765` (mean `737.65`/tree).

---

## 5. Section M6.6 — Multi-Benchmark Cross-Generalisation & Dual-Input Semantics

**Artifact:** `experiments/phase7/reports/m6_stage3_multi_benchmark_generalisation.json`

### 5.1 Registered-Domain Overlap Audit (`extract_psl_registered_domain`)
- **`train.csv`:** `133,739` registered domains.
- **`internal_test.csv`:** `26,277` registered domains (**`0` overlap** with `train`).
- **`m5_1_qualified_benchmark.csv`:** `809` registered domains (**`0` overlap** with `train`, `internal_test`, and `historical_external`).
- **`external_validation_benchmark.csv`:** `528` registered domains (**`63` overlapping domains** with `train.csv` because this Phase 4 historical crawl predated Phase 7's domain-disjoint split discipline).

### 5.2 Comparative Holdout Results ($T = 0.75$)

| Holdout Partition & Input Track | $N$ ($n_p / n_l$) | Model | Phishing Recall [95% CI] | Legitimate FPR [95% CI] | Macro-F1 | ROC-AUC | Paired McNemar (`E0` vs `E4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`internal_test` — Track 1**<br>*(Deployed `extract_url_features`)* | 34,092<br>(13,880 / 20,212) | **`E0`** | `99.45%` [99.32%, 99.57%] | **`0.074%`** [0.042%, 0.122%] | `0.9972` | `0.9984` | $\chi^2 = 10,971.36$<br>($p = 0.0$, $n_{01}=11,066, n_{10}=31$) |
| **`internal_test` — Track 1**<br>*(Deployed `extract_url_features`)* | 34,092<br>(13,880 / 20,212) | **`E4`** | `99.18%` [99.01%, 99.32%] | **`54.48%`** [53.79%, 55.17%] | `0.6677` | `0.8410` | *(Exposes upstream training-serving mismatch)* |
| **`internal_test` — Track 2**<br>*(Precomputed PhiUSIIL CSV)* | 34,092<br>(13,880 / 20,212) | **`E0`** | `99.25%` [99.09%, 99.39%] | `0.079%` [0.045%, 0.129%] | `0.9964` | `0.9971` | $\chi^2 = 2.22$<br>($p = 0.1366$, $n_{01}=39, n_{10}=26$) |
| **`internal_test` — Track 2**<br>*(Precomputed PhiUSIIL CSV)* | 34,092<br>(13,880 / 20,212) | **`E4`** | `99.16%` [98.99%, 99.30%] | **`0.079%`** [0.045%, 0.129%] | `0.9960` | `0.9981` | *(Consistent with in-distribution training columns)* |
| **`historical_external`**<br>*(Deployed `extract_url_features`)* | 1,047<br>(547 / 500) | **`E0`** | `98.90%` [97.63%, 99.60%] | `90.80%` [87.92%, 93.19%] | `0.4342` | `0.6827` | $\chi^2 = 85.98$<br>($p = 1.81 \times 10^{-20}$, $n_{01}=9, n_{10}=112$) |
| **`historical_external`**<br>*(Deployed `extract_url_features`)* | 1,047<br>(547 / 500) | **`E4`** | `99.27%` [98.14%, 99.80%] | `70.60%` [66.39%, 74.56%] | `0.6021` | `0.8224` | *(Statistically significant delta on historical set)* |
| **`m5_1_qualified_external`**<br>*(Deployed `extract_url_features`)* | 1,300<br>(650 / 650) | **`E0`** | `97.08%` [95.47%, 98.23%] | **`94.15%`** [92.06%, 95.83%] | `0.3871` | `0.6126` | $\chi^2 = 9.80$<br>($p = 0.00175$, $n_{01}=15, n_{10}=39$) |
| **`m5_1_qualified_external`**<br>*(Deployed `extract_url_features`)* | 1,300<br>(650 / 650) | **`E4`** | `99.23%` [98.21%, 99.75%] | **`92.62%`** [90.33%, 94.51%] | `0.4083` | `0.7818` | *(Both models fail operational viability)* |

**Track 1 vs Track 2 Crucial Finding:** Preserving Track 1 and Track 2 separately reveals that `E4` was trained on precomputed PhiUSIIL training feature definitions alongside `extract_url_features`-computed augmentation rows. When evaluated on live URLs via `extract_url_features` (`Track 1`), `E4` suffers `54.48%` FPR even on the in-distribution PhiUSIIL test split ($T=0.75$), whereas `Track 2` confirms its high accuracy (`99.61%`) on precomputed CSV columns.

---

## 6. Section M6.7 — Bayesian Prevalence-Sensitive Operational Reliability

Because real-world URL inspection encounters base-rate imbalance vastly lower than 50/50 benchmarks, operational precision (Positive Predictive Value, `PPV`) and the **False Alarm Multiplier** ($\text{FAM} = \frac{(1 - \pi) \cdot \text{FPR}}{\pi \cdot \text{Recall}}$) quantify how many legitimate requests are wrongly blocked for every genuine phishing threat caught.

### Operational Reliability at Threshold $T = 0.75$

| Benchmark Evaluation | Model | Prior $\pi = 0.0001$ (Gateway 1:10k)<br>PPV / **FAM** | Prior $\pi = 0.001$ (Enterprise 1:1k)<br>PPV / **FAM** | Prior $\pi = 0.01$ (Incident 1:100)<br>PPV / **FAM** |
| :--- | :---: | :---: | :---: | :---: |
| **`internal_test` Track 1** | **`E0`** | `11.82%` / **`7.46`** | `57.29%` / **`0.75`** | `93.12%` / **`0.07`** |
| **`internal_test` Track 1** | **`E4`** | `0.018%` / **`5,492.8`** | `0.182%` / **`548.8`** | `1.81%` / **`54.38`** |
| **`internal_test` Track 2** | **`E4`** | `11.13%` / **`7.98`** | `55.63%` / **`0.80`** | `92.68%` / **`0.08`** |
| **`historical_external`** | **`E0`** | `0.011%` / **`9,179.8`** | `0.109%` / **`917.2`** | `1.09%` / **`90.89`** |
| **`historical_external`** | **`E4`** | `0.014%` / **`7,111.3`** | `0.141%` / **`710.5`** | `1.40%` / **`70.41`** |
| **`m5_1_qualified_external`** | **`E0`** | `0.0103%` / **`9,697.9`** | `0.103%` / **`968.9`** | `1.03%` / **`96.02`** |
| **`m5_1_qualified_external`** | **`E4`** | `0.0107%` / **`9,332.4`** | `0.107%` / **`932.4`** | `1.07%` / **`92.40`** |

Under the assumed enterprise or gateway prevalence scenarios ($\pi \le 0.001$), both `E0` and `E4` generate **~932 to 9,698 false alarms per genuine phishing URL detected** on the zero-leakage M5.1 open-web benchmark.

---

## 7. Stage 3 Verdict & Operational Recommendations

1. **Promotion Freeze Upheld:** Candidate `E4` MUST NOT be promoted. Its training-serving feature mismatch on `Track 1` (`54.48%` internal FPR) and catastrophic `92.62%` external FPR preclude deployment.
2. **Production Control `E0` Unviable on Open-Web Traffic:** `E0` achieves `99.73%` accuracy on the historical PhiUSIIL `internal_test` split; this does not establish why the model performs well there. On the M5.1 qualified benchmark (`m5_1_qualified_external`), it misclassifies `94.15%` of legitimate sites (`FAM = 9,697.9` at $\pi = 0.0001$).
3. **Path Forward (Beyond Read-Only Stage 3):** Future remediation phases must enforce unified extractor-only feature provenance (`src/features.py` across 100% of training and evaluation data), balanced domain-disjoint open-web negative corpus scale, and non-PhiUSIIL feature engineering rather than threshold tuning or minority-row augmentation.

## 8. Reproduce Issue #29 supplementary evidence

From the repository root with the runtime versions recorded in the JSON:

```bash
python -m experiments.phase7.evaluation.audit_stage3_probe_folds --output ../m6-stage3-fold-replay.json
```

The audit reconstructs groups from raw URLs using the historical PSL subset, checks all five train/validation partitions and verifies all 1,300 rows and 809 groups appear in validation exactly once. Each training fold has 520 legitimate and 520 phishing rows; each validation fold has 130 of each class. Historical aggregate counts match; original individual fold assignments were not saved, so historical membership identity cannot be asserted. The command never loads or fits E0/E4 or makes network requests.

If separately authorized to replay the entire historical evaluation, specify a **new** output directory, e.g. `python -m experiments.phase7.evaluation.evaluate_multi_benchmark_generalisation --output-dir ../m6-stage3-replay`. Results are written only after postflight checks, never to the historical filenames. The original Stage 3 execution was not rerun for this remediation.
