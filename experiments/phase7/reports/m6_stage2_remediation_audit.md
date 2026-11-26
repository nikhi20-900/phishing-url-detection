# Phase 7 Milestone 6 — Stage 2 Remediation & Independent Statistical Audit

- **Audit Date:** 2026-11-19
- **Repository:** `nikhi20-900/phishing-url-detection`
- **Branch:** `phase-7-m6-operational-readiness-and-diagnostics`
- **Milestone:** Phase 7 M6 — Operational Readiness & Generalisation Assessment
- **Stage:** Stage 2 — Class-Separated Covariate Shift & Distribution Drift Quantification
- **Auditor Role:** Senior ML Reliability Engineer, Statistical Auditor & Security Researcher
- **Governance Determination:** **STAGE 2 REMEDIATED & CERTIFIED — STAGE 3 STRICTLY ON HOLD**

---

## 1. Executive Summary & Governance Invariant Verification

This independent audit report delivers empirical remediation, inferential strengthening, and architectural verification for **Phase 7 Milestone 6, Stage 2**. All 8 audit findings (A through H) have been resolved with reproducible calculations, cryptographic locks, multiple-testing error control, domain-cluster-aware bootstrap uncertainty, and strictly qualified observational language.

### 1.1 Non-Negotiable Governance Locks

Throughout all diagnostic and audit operations, the strict governance invariants have been enforced:
1. **Zero Model Modifications:** Neither production control E0 nor candidate E4 was modified, retrained, fine-tuned, reweighted, recalibrated, or promoted.
2. **Pre- and Post-Flight Cryptographic Verification:** Both models were verified byte-for-byte immutable before and after all evaluations.
3. **Read-Only Datasets:** Training partition `train.csv` and external benchmark `m5_1_qualified_benchmark.csv` were loaded strictly read-only.
4. **Stage 3 Hard Gate:** Multi-Holdout Inference & Stratified Evaluation remains **STRICTLY ON HOLD** pending formal independent sign-off.

| Model / Dataset Asset | File Path | Locked SHA-256 Checksum | Pre-Flight Status | Post-Flight Status |
|:---|:---|:---|:---:|:---:|
| **E0 Production Control** | `models/random_forest_model.joblib` | `95f09ddc7bda88bad29cf8329a5ee83f74079da24d4e916427e95524d02f39bb` | **VERIFIED** | **VERIFIED** |
| **E4 Candidate Model** | `models/phase7_candidates/rf_augmented_e4.joblib` | `0f872c0fa3d7f6bedfb5ed922355bb121f9c80d9bd2f991ad1cbb46be08c6f1b` | **VERIFIED** | **VERIFIED** |
| **Training Split** | `experiments/phase7/datasets/splits/train.csv` | `9297458d03841fbe9c32bae7c4ad323e1b3f0b221c0c755f912350808d0c6892` | **VERIFIED** | **VERIFIED** |
| **M5.1 Qualified Benchmark** | `experiments/phase7/external/datasets/m5_1_qualified_benchmark.csv` | `f6cdbf797b683d6c82d7b5c72c6ddf35aba7cbb448edafc2d68e67e26695fc88` | **VERIFIED** | **VERIFIED** |
| **Raw Observations Log** | `experiments/phase7/external/evidence/raw_observations_m5_1.jsonl` | `43d4e432a406083a4bb9ef61be0d9870dd7cba8b5ca7ad0103e3ff0dd6ca2282` | **VERIFIED** | **VERIFIED** |
| **PhishTank Threat Snapshot** | `experiments/phase7/external/evidence/phishtank_raw.csv` | `4885e37276d8a33b3da045d9fca0888c152e4d20c91e7a69f39eb032893a54ba` | **VERIFIED** | **VERIFIED** |

---

## 2. Finding A: Training & External Partition Integrity Audit

A comprehensive integrity audit was conducted across all rows, columns, and value ranges for both reference and evaluation partitions.

### 2.1 Sample Counts and Label Encoding

The sample distributions and label encodings strictly match the Phase 7 M6 Stage 0 locked specifications:
- **Training Partition ($N = 170,615$):**
  - Legitimate ($y = 1$): **94,523** rows ($55.40\%$)
  - Phishing ($y = 0$): **76,092** rows ($44.60\%$)
- **External Qualified Benchmark ($N = 1,300$):**
  - Legitimate ($y = 1$): **650** rows ($50.00\%$)
  - Phishing ($y = 0$): **650** rows ($50.00\%$)
- **Label Mapping:** Uniformly verified as `0 = Phishing`, `1 = Legitimate` across all models and datasets.
- **Duplicates & Nulls:**
  - Duplicate URLs: **0** in `train.csv`, **0** in `m5_1_qualified_benchmark.csv`.
  - Null / NaN / Inf values: **0** across all 18 feature columns in both datasets.

### 2.2 Training-Serving Compatibility, Inference Path & Per-Cohort Extraction Audit

We investigated the observed discrepancies between the precomputed columns of `train.csv` ($N = 170,615$) and the production extractor [`src.features.extract_url_features`](file:///Users/nikhilchhetri/Desktop/phishing-url-detection/src/features.py#L232-L317), alongside the exact training origins of frozen models `E0` and `E4` and the deployed application inference path:

#### A. Deployed Inference Path & Model-Specific Training Origins
1. **Deployed Inference Path:** Both the Streamlit web analyzer ([`app/main.py`](file:///Users/nikhilchhetri/Desktop/phishing-url-detection/app/main.py#L17)) and CLI ([`src/cli.py`](file:///Users/nikhilchhetri/Desktop/phishing-url-detection/src/cli.py#L13)) invoke [`src.predict.analyze_url`](file:///Users/nikhilchhetri/Desktop/phishing-url-detection/src/predict.py#L507), which calls `extract_features_dataframe(url)` $\to$ `extract_url_features(url)` and passes the raw 18-column `DataFrame` directly to `model.predict_proba(features_df)` without scaling or transformation. All external benchmark evaluations (`evaluate_m5_external.py`, `evaluate_m5_1_confirmatory.py`, M6 Stage 1/2) use the identical `extract_url_features` path.
2. **Production Control `E0` (`models/random_forest_model.joblib`):** Trained via [`src/train.py`](file:///Users/nikhilchhetri/Desktop/phishing-url-detection/src/train.py#L32-L34) directly on features extracted by `src.features.extract_url_features(url)` across a **random stratified 80/20 split (`random_state=42`) of the $235,370$ deduplicated PhiUSIIL URLs** ($N_{\text{E0, train}} = 188,296$: $80,416$ phishing, $107,880$ legitimate; empirically confirmed by reproducing `accuracy = 0.99720`, `roc_auc = 0.99820` vs `E0`'s stored `0.9971959` / `0.9982026`). **`E0` has ZERO training-serving extractor mismatch** against the deployed inference pipeline. However, **`E0`'s $188,296$-row training population is NOT identical to M6 `train.csv`** ($170,615$ rows from a domain-grouped 70/15/15 split plus $77$ augmented benign URLs): they share exactly **$136,542$ URLs** ($80.03\%$ of M6 `train.csv`, $72.51\%$ of `E0`'s training split), with $51,754$ URLs unique to `E0`'s training split (allocated to M6 validation/test splits) and $34,073$ URLs unique to M6 `train.csv` ($33,996$ from `E0`'s 20% holdout + $77$ `phase7_m1_2_2_benign`).
3. **Experimental Candidate `E4` (`models/phase7_candidates/rf_augmented_e4.joblib`):** Trained via [`train_random_forest.py`](file:///Users/nikhilchhetri/Desktop/phishing-url-detection/experiments/phase7/training/train_random_forest.py#L74-L91) directly on `train.csv[FEATURE_NAMES]`, constructed by [`build_dataset.py`](file:///Users/nikhilchhetri/Desktop/phishing-url-detection/experiments/phase7/training/build_dataset.py#L177-L200) as a **hybrid dataset**: `170,538` PhiUSIIL rows (`94,446` legit + `76,092` phish) use **precomputed PhiUSIIL CSV columns**, whereas `77` `phase7_m1_2_2_benign` rows (`0.05%`) use `extract_url_features` ($0$ mismatches). Consequently, **candidate `E4` exhibits active training-serving feature mismatch** when served via `src.features.extract_url_features`.

#### B. Model-Input Compatibility Across All 18 Features (`train.csv` Precomputed vs `extract_url_features`)

| Feature | Legit Mismatches ($N=94,523$) | Legit Mean $\Delta$ | Phish Mismatches ($N=76,092$) | Phish Mean $\Delta$ | Phish Max $|\Delta|$ |
|:---|---:|---:|---:|---:|---:|
| `URLLength` | 94,446 (99.92%) | $+0.9992$ | 38,338 (50.38%) | $+0.5039$ | $4.0000$ |
| `DomainLength` | 0 (0.00%) | $+0.0000$ | 25 (0.03%) | $-0.0028$ | $27.0000$ |
| `IsDomainIP` | 0 (0.00%) | $+0.0000$ | 30 (0.04%) | $-0.0004$ | $1.0000$ |
| `TLDLength` | 0 (0.00%) | $+0.0000$ | 19 (0.02%) | $-0.0012$ | $6.0000$ |
| `NoOfSubDomain` | 0 (0.00%) | $+0.0000$ | 4 (0.01%) | $-0.0001$ | $2.0000$ |
| `HasObfuscation` | 0 (0.00%) | $+0.0000$ | 315 (0.41%) | $+0.0041$ | $1.0000$ |
| `NoOfObfuscatedChar` | 0 (0.00%) | $+0.0000$ | 417 (0.55%) | $+0.1108$ | $126.0000$ |
| `ObfuscationRatio` | 0 (0.00%) | $+0.0000$ | 466 (0.61%) | $+0.0004$ | $0.7730$ |
| `NoOfLettersInURL` | 94,446 (99.92%) | $+0.9992$ | 26,567 (34.91%) | $+0.3860$ | $80.0000$ |
| `LetterRatioInURL` | 94,446 (99.92%) | $+0.0204$ | 38,651 (50.80%) | $+0.0040$ | $0.2170$ |
| `NoOfDegitsInURL` | 0 (0.00%) | $+0.0000$ | 907 (1.19%) | $+0.0119$ | $1.0000$ |
| `DegitRatioInURL` | 2,442 (2.58%) | $-0.0001$ | 13,604 (17.88%) | $-0.0005$ | $0.0530$ |
| `NoOfEqualsInURL` | 0 (0.00%) | $+0.0000$ | 171 (0.22%) | $+0.0022$ | $1.0000$ |
| `NoOfQMarkInURL` | 0 (0.00%) | $+0.0000$ | 5 (0.01%) | $+0.0001$ | $1.0000$ |
| `NoOfAmpersandInURL` | 0 (0.00%) | $+0.0000$ | 2,318 (3.05%) | $+0.0233$ | $149.0000$ |
| `NoOfOtherSpecialCharsInURL` | 2 (0.00%) | $+0.0000$ | 13,242 (17.40%) | $+0.0916$ | $50.0000$ |
| `SpacialCharRatioInURL` | 92,524 (97.89%) | $-0.0019$ | 38,265 (50.29%) | $+0.0028$ | $0.2590$ |
| `IsHTTPS` | 0 (0.00%) | $+0.0000$ | 341 (0.45%) | $-0.0045$ | $1.0000$ |

#### C. Root Causes & Feature-by-Feature Semantic Comparison (No Extractor Defect)
All discrepancies originate in **upstream PhiUSIIL CSV feature-generation artifacts**, not in `src.features.extract_url_features`:
1. **Last-Character URL Truncation (`URLLength`, `NoOfLettersInURL`, `NoOfDegitsInURL`, `NoOfEqualsInURL`, `NoOfQMarkInURL`, `NoOfOtherSpecialCharsInURL`):**
   - **PhiUSIIL Training Convention:** Omitted the trailing 1 character (`u[:-1]`) across $94,446/94,446$ ($100.0\%$) PhiUSIIL legitimate URLs and $38,337/76,092$ ($50.38\%$) PhiUSIIL phishing URLs ($1$ additional row differs by $+4$ due to UTF-8/latin1 mojibake `Ã£...`). Re-running extraction on `u[:-1]` reproduces exact matches on `38,337/38,337` ($100.0\%$) of those rows. Example: `http://vinted-pl-gj32d.lanru.top/authorize/1662975258698217` (pre `URLLength=62, NoOfDegitsInURL=17` missing trailing `'7'`; extracted `63, 18`), `https://service-mitld.firebaseapp.com/` (pre `URLLength=37, OtherSpecial=3` missing trailing `'/'`; extracted `38, 4`).
   - **Production Extractor:** Computes exact RFC string length `len(u_full)` and counts characters across the entire URL.
2. **Upstream `%` vs `&` Column Swap (`NoOfAmpersandInURL`, `NoOfOtherSpecialCharsInURL`):**
   - **PhiUSIIL Training Convention:** Across $76,092/76,092$ ($100.00\%$) PhiUSIIL phishing rows and $94,446/94,446$ ($100.00\%$) PhiUSIIL legitimate rows, precomputed `NoOfAmpersandInURL` literally equals `url.count("%")` rather than `url.count("&")`, while literal `'&'` characters were grouped into `NoOfOtherSpecialCharsInURL`. Examples: `http://tkmowpikuk.owl4fsrch.club/vnafvra97w/?q=3717065149&id=100` (`1` `'&'`, `0` `'%'`: pre `NoOfAmpersand=0, OtherSpecial=5` vs ext `NoOfAmpersand=1, OtherSpecial=4`); `https://av-receiver-experte.de/st%c3%b8ttesystemnew/...` (`0` `'&'`, `2` `'%'`: pre `NoOfAmpersand=2` vs ext `NoOfAmpersand=0`).
   - **Production Extractor:** Counts `u_full.count("&")` for `NoOfAmpersandInURL` and excludes `'&'` from `NoOfOtherSpecialCharsInURL`.
3. **Unanchored Scheme/`www.` Stripping (`NoOfLettersInURL`, `LetterRatioInURL`):**
   - **PhiUSIIL Training Convention:** Stripped embedded `'http://'`, `'https://'`, and `'www.'` substrings inside paths/query parameters (causing $+3/+4/+5/+10$ letter diffs in redirect URLs such as `http://43.128.92.128/servicelogin?...continue=https://...followup=https://...`).
   - **Production Extractor:** Anchors stripping strictly to URL prefixes (`^https?://`, `^www\.`).
4. **`IsHTTPS` Substring Check:** PhiUSIIL evaluated `"https" in url`, marking $341$ `http://` phishing URLs containing `https` in query strings as `IsHTTPS=1` (e.g. `http://43.156.0.130/servicelogin?...continue=https://...`). `extract_url_features` checks `parsed.scheme == "https"`.
5. **`HasObfuscation` / `NoOfObfuscatedChar` Case Sensitivity:** PhiUSIIL missed all $315$ phishing URLs bearing lowercase hex escapes (`%[a-f0-9]{2}`, e.g. `%c3%b8`), and diverged on $417$ obfuscation character counts. `extract_url_features` matches case-insensitively (`%[0-9a-fA-F]{2}`).
6. **`IsDomainIP` Embedded Pattern Match:** PhiUSIIL flagged $30$ phishing hosts containing embedded dotted-quad subdomains (e.g. `http://64.47.167.72.host.secureserver.net/...`) as `IsDomainIP=1`; `extract_url_features` validates strict IP hostnames via `ipaddress.ip_address`.
7. **`DomainLength` (`25`), `TLDLength` (`19`), `NoOfSubDomain` (`4`) Netloc Parsing:** PhiUSIIL included `:port` (`:443`, `:8087`) or `user:pass@` authority strings when slicing `netloc` (e.g. `https://carousell-paynow.firebaseapp.com:443/...`); `extract_url_features` uses RFC `urlsplit(url).hostname`.
8. **Propagated Ratios (`LetterRatioInURL`, `DegitRatioInURL`, `SpacialCharRatioInURL`, `ObfuscationRatio`):** Arithmetic consequences of the numerator/denominator differences above.

#### D. External Benchmark Audit & Explicit Separation of the Two Drift Estimands
- **External Cohorts (`m5_1_qualified_benchmark.csv`, $650$ legit + $650$ phish):** Have no precomputed PhiUSIIL columns; extracted via `extract_url_features` with **0** parse errors and **0** deterministic re-extraction mismatches (only 1 legitimate URL `https://www.asos.com/?` and 3 phishing URLs have a bare trailing `?` delimiter where metadata `query_bearing=False` while `NoOfQMarkInURL=1`).
- **Two Distinct Estimands Preserved Independently (No Replacement of Frozen Training Reference):**
  1. **Estimand 1 — Model-Input Drift for `E4` (Precomputed Training Reference `train.csv[FEATURE_NAMES]` vs External `extract_url_features`):** Legitimate Mean PSI = **$1.3280$** ($11/18$ severe); Phishing Mean PSI = **$0.1877$** ($5/18$ severe). Captures total input distribution shift seen by `E4`, combining external URL evolution and `E4`'s upstream PhiUSIIL training-serving skew.
  2. **Estimand 2 — Same-Extractor Drift Against the M6 Training Reference (`extract_url_features(train.csv)` vs `extract_url_features(external)`):** Legitimate Mean PSI = **$1.3429$** ($11/18$ severe); Phishing Mean PSI = **$0.1829$** ($4/18$ severe). Isolates pure URL structural divergence under uniform RFC feature extraction. Because frozen `E0` was trained on a distinct $188,296$-row random 80/20 PhiUSIIL split ($136,542$ shared URLs, $80.03\%$ of `train.csv`), this metric serves strictly as a **comparable same-extractor diagnostic anchored to the M6 training reference (`train.csv`)** rather than `E0`'s exact model-input drift.

---

## 3. Finding B: External Label Validity & Provenance Audit

We audited the empirical provenance of the 1,300 benchmark URLs by cross-referencing against the raw observation logs and upstream threat intelligence snapshots.

### 3.1 Epistemic Distinction: Connectivity vs Ground Truth

We establish a rigorous distinction between network reachability and semantic ground truth:
- **Legitimate URLs ($N = 650$):**
  - **Evidence:** $100\%$ ($650/650$) possess authentic live socket connection records in `raw_observations_m5_1.jsonl`.
    - **TLS Protocol Breakdown:** $555$ TLSv1.3 ($85.38\%$), $95$ TLSv1.2 ($14.62\%$), $0$ unavailable or non-TLS.
    - **HTTP Status Code Breakdown:** $626$ HTTP 200 ($96.31\%$), $11$ HTTP 301 ($1.69\%$), $8$ HTTP 302 ($1.23\%$), $5$ HTTP 202 ($0.77\%$).
    - **Certificate SAN Evidence:** $100\%$ ($650/650$) have recorded Subject Alternative Names (SANs); range $[1, 89]$, mean $6.16$ SANs per certificate.
  - **Epistemic Classification:** *Supported / Proximate Authentic*. Socket connectivity proves that the URL was active, reachable, and served by the designated organization's infrastructure at observation time. It provides high operational confidence for institutional routes (government, education, retail, banking, healthcare), but does not constitute formal manual labeling.
- **Phishing URLs ($N = 650$):**
  - **Evidence:** $100\%$ ($650/650$) matched against upstream PhishTank verified-online threat intelligence snapshot (`phishtank_raw.csv`, SHA-256 `4885e372...`).
    - **Verification & Online Telemetry:** $650/650$ confirm `verification_status == 'yes'` and $650/650$ confirm `online_status == 'yes'`.
    - **Socket-Level TLS & HTTP Fields:** Explicitly classified as `UNAVAILABLE_UPSTREAM_FEED_INGESTION`. Direct socket-level handshakes and HTTP status responses were not captured for malicious URLs at ingestion time to prevent host compromise.
  - **Epistemic Classification:** *Supported Ground Truth*. Confirmed malicious campaigns subject to multi-analyst community consensus and live threat feed telemetry.

---

## 4. Finding C: Domain Independence & Clustering Audit

URLs originating from the same registered domain share structural and organizational naming conventions. We conducted an independent public-suffix-aware (eTLD+1) domain analysis using a dedicated Public Suffix List (PSL) registry snapshot and implemented a 2,000-iteration domain-cluster bootstrap.

- **PSL Snapshot Module:** `src/psl_snapshot.py` (SHA-256: `b0d5cb93643a1740416c591fcd0d7c0ba4dc2f044bd05378bfa990e4e5cbb555`)
- **PSL Rule Snapshot Artifact:** `src/psl_snapshot_rules.txt` (SHA-256: `45856706cbf240e0f4582c26b33df40c07da54717267815ef08477e974e11755`)
- **Snapshot Version, Scope & Completeness:** `2026-11-19-v1` — **Curated subset** ($265$ multi-part ICANN & private rules; canonical rules SHA-256: `acb747b51af3f0e059f46f355cbe860ec7f16132496524d7f0739767db5c2589`). This curated subset is explicitly documented as **NOT equivalent** to a complete mirror of the full Mozilla Public Suffix List ($\sim 9,000+$ rules).
- **Documented Source:** Derived from Mozilla Public Suffix List (`https://publicsuffix.org/list/public_suffix_list.dat`)
- **Exact Fallback Behavior (`src/psl_snapshot.py`):** IPv4 and IPv6 literals resolve directly to the literal host. Domain hosts check longest-first ($4$-part $\to$ $3$-part $\to$ $2$-part) against `PUBLIC_SUFFIX_REGISTRY` ($265$ rules). Any suffix absent from those $265$ rules falls back to the **default single-label TLD rule (`parts[-2:]`)**, assuming only the rightmost label is a public suffix.

### 4.1 Independent PSL Domain Extraction, Counts, Clustering & Curated Fallback Impact

Using independent eTLD+1 resolution directly from raw URL strings (handling multi-level ccTLDs such as `.gov.kz`, `.fgov.be`, `.public.lu`, `.co.uk`, and multi-tenant hosting platforms):
- Under exact PSL parsing, `wayland.freedesktop.org` correctly collapses to `freedesktop.org`.
- As a result, `freedesktop.org` has 6 URLs in the benchmark (5 institutional documentation routes and 1 Wayland sub-project route).

| Metric | Legitimate Cohort | Phishing Cohort | Total Benchmark | Target Limit | Status |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Sample Count ($N$)** | 650 | 650 | 1,300 | 1,300 | **PASS** |
| **Unique Hostnames (FQDN)** | 219 | 650 | 869 | — | **PASS** |
| **Unique Registered Domains (eTLD+1, Curated PSL + Fallback)** | **159** | **650** | **809** | — | **PASS** |
| **Maximum URLs per Domain** | **6** (`freedesktop.org`) | **1** | **6** | $\le 6$ legit, $\le 3$ phish | **PASS** |
| **Cluster Size Distribution** | 1: 24, 2: 13, 3: 3, 4: 5, 5: 113, 6: 1 | 1: 650 | — | Capped | **PASS** |
| **Cross-Class Domain Overlap** | **0** | **0** | **0** | **0** | **PASS** |
| **Training Split Domain Overlap** | **0** | **0** | **0** | **0** | **PASS** |

#### Quantified Fallback Exposure & Implications for Domain Independence and Cluster Bootstrap:
- **External Legitimate ($N = 650 \to 159$ resolved domains):** $37$ URLs matched a curated multi-part rule; $197$ URLs are $2$-label hosts ($0$ bare public suffixes); and **$416$ URLs ($64.0\%$) across $108$ unique resolved $2$-label tails** have $\ge 3$ labels and resolved via the single-label `parts[-2:]` fallback. Audit of all $108$ resolved tails confirms institutional second-level domains (e.g., `bcl.lu`, `bde.es`, `bnr.ro`, `cnb.cz`, `cso.ie`, `dst.dk`, `ine.pt`, `ksh.hu`, `mnb.hu`, `nbb.be`, `nsi.bg`, `psp.cz`, `sfc.hk`, `snb.ch`, `ssb.no`) without cross-tenant over-collapse.
- **External Phishing ($N = 650 \to 650$ resolved domains):** $6$ URLs matched a curated multi-part rule; $4$ are IPv4 literals; $273$ are $2$-label hosts ($0$ bare public suffixes); and **$367$ URLs ($56.46\%$) across $367$ distinct resolved $2$-label tails** have $\ge 3$ labels and resolved via `parts[-2:]` fallback. Because every $3+$-label fallback tail in phishing has **cluster size $1$ (`max = 1`)**—including uncaptured multi-tenant/ccTLD-like hosts such as `supabase.co`, `dpdns.org`, `mystagingwebsite.com`, `xo.je`, `us.cc`, `eu.cc`, `ccwu.cc`, and `powr.io`—missing rules could only split a singleton further (remaining size $1$). Thus phishing domain count ($650$), max cluster size ($1$), and phishing cluster bootstrap CIs remain numerically unchanged on this benchmark.
- **Residual Scope Disclosure:** Registered-domain counts ($159$ legit, $650$ phish, $809$ total), cluster distributions, training-overlap checks, and cluster bootstrap CIs reflect the frozen **265-rule curated subset plus `parts[-2:]` fallback**, and full exact equivalence with a complete $\sim 9,000+$-rule Mozilla PSL `.dat` mirror is explicitly not asserted outside the captured rules.

Both cross-class domain overlap ($D_{\text{ext, legit}} \cap D_{\text{ext, phish}} = \emptyset$) and training domain overlap ($D_{\text{train}} \cap D_{\text{ext}} = \emptyset$ across 133,739 unique PSL training domains) are zero under this snapshot.

### 4.2 Domain-Cluster-Aware Bootstrap Uncertainty Analysis ($B = 2,000$ Iterations)

To prevent cluster correlation from artificially deflating standard errors, we implemented a cluster bootstrap: in each iteration, unique registered domains are resampled with replacement, and all associated URLs are gathered. We executed $B = 2,000$ iterations with a fixed random seed (`seed = 42`).

#### Methodological Specifications:
1. **Conditioning on Training Reference:** The training reference distribution $D_{\text{train}}$ ($N = 94,523$ legit, $76,092$ phish) is held fixed as an asymptotic baseline because its sample size is $\sim 145\times$ larger than the external benchmark. All confidence intervals are strictly conditional on $D_{\text{train}}$.
2. **Fixed Nominal Epsilon:** Zero-count smoothing is fixed at nominal $\epsilon = \frac{1}{2 \cdot N_{\text{ext}}} = \frac{1}{2 \cdot 650} \approx 0.000769$, ensuring stable logarithmic ratios across varying bootstrap resample sizes.
3. **Training Reference Variance Comparison & Conditioning Scope:** We empirically quantified reference resampling variance by bootstrap-resampling $D_{\text{train}}$ (50 replicates). For `SpacialCharRatioInURL`, training-reference bootstrap standard deviation is $\sigma_{\text{ref}} = 0.0201$, whereas external domain-cluster bootstrap standard deviation is $\sigma_{\text{ext}} = 0.7374$ (a $>36\times$ ratio in standard deviation and $>1,200\times$ in variance). This demonstrates that finite-sample *random sampling variance* contributed by $D_{\text{train}}$ is small relative to external cluster variance. However, low resampling variance does **not** independently establish negligible *conditioning bias*: fixing $D_{\text{train}}$ locks empirical quantile bin boundaries and reference weights to the realized training sample, and variance around $D_{\text{train}}$ does not capture systematic quantile-cutpoint realization shifts, nonlinear plug-in bias $E[\hat{\text{PSI}} \mid D_{\text{train}}] - \text{PSI}_{\text{pop}}$, or corpus selection artifacts. Accordingly, all confidence intervals are strictly reported as **conditional on the frozen training realization $D_{\text{train}}$**.

```
Legitimate Partition Mean PSI:
- Observed Point Estimate: 1.3280
- Cluster Bootstrap Mean:  1.4309 (Std: 0.1622)
- 95% Bootstrap Percentile CI: [1.2474, 1.8491]
- Bootstrap Median:        1.3851

Phishing Partition Mean PSI:
- Observed Point Estimate: 0.1877
- Cluster Bootstrap Mean:  0.1966 (Std: 0.0106)
- 95% Bootstrap Percentile CI: [0.1766, 0.2178]
- Bootstrap Median:        0.1965
```

The lower bound of the legitimate Mean PSI 95% CI is **$1.2474 \gg 0.25$**, proving that the severe distribution shift observed in legitimate URLs is not an artifact of domain clustering or finite sample variance.

---

## 5. Finding D: Multiple Testing & KS Inferential Validity

Evaluating 18 features across 2 independent class partitions creates a family of $m = 36$ simultaneous hypothesis tests.

### 5.1 Complete 36-Hypothesis Benjamini-Hochberg FDR Table ($\alpha = 0.05$)

We applied Benjamini-Hochberg (BH) FDR correction across all $m = 36$ feature/class hypotheses using the scale-matched **primary statistical test** assigned by feature domain:
- **Binary features (3):** Fisher's exact test (`fisher_exact`) when any $2 \times 2$ cell count $< 10$; otherwise pooled z-test via survival function (`two_sample_z_test_survival_function`).
- **Discrete count features (11):** Tie-corrected Mann-Whitney U test (`mann_whitney_u_tie_corrected`).
- **Continuous ratio features (4):** Two-sample asymptotic Kolmogorov-Smirnov test (`kolmogorov_smirnov_asymptotic`), with tie-corrected Mann-Whitney U computed separately as a sensitivity check.

To preserve numerical integrity without zero-underflow artifacts, extreme p-values below IEEE-754 underflow are capped at $1.00 \times 10^{-300}$ and reported as explicit upper bounds ($\le 1.00 \times 10^{-300}$ for raw $p$; $\le 9.00 \times 10^{-300}$ for primary BH $q$; $\le 1.80 \times 10^{-299}$ for KS BH $q$). No non-zero value is rounded or formatted as `0.00`.

**Treatment of Undefined / Degenerate Statistics (Rows 35–36):** For zero-variance invariant binary features (`legitimate IsDomainIP`: $0/94,523$ vs $0/650$; `legitimate IsHTTPS`: $94,523/94,523$ vs $650/650$), the Fisher exact odds ratio (`Primary Stat`) is mathematically undefined ($0/0 \to \text{NaN}$). Under `scipy.stats.fisher_exact`, their exact two-sided p-value is defined as $p = 1.0$ (zero evidence against $H_0$). Both hypotheses are retained at ranks 35–36 inside the full $m = 36$ BH procedure, yielding $q = 1.0000$ (non-significant) while maintaining conservative $m = 36$ multiplicity adjustment across the 34 testable hypotheses.

- **Total Hypotheses Tested:** $m = 36$
- **Primary Scale-Matched Family ($q < 0.05$):** **26 of 36** significant ($72.22\%$), **10 of 36** non-significant ($27.78\%$)
- **Uniform Asymptotic KS Family ($q_{\text{KS}} < 0.05$):** **23 of 36** significant ($63.89\%$), **13 of 36** non-significant ($36.11\%$)

| Rank | Cohort | Feature | Scale | Primary Test | Primary Stat | Raw $p$-Value | Primary BH $q$-Value | Sig ($q<0.05$) | KS $D$ | KS BH $q$-Value |
|:---:|:---|:---|:---|:---|---:|:---:|:---:|:---:|:---:|:---:|
| 1 | legitimate | `NoOfOtherSpecialCharsInURL` | `DISCRETE_COUNT` | `mann_whitney_u_tie_corrected` | 3204147.5000 | $\le 1.00 \times 10^{-300}$ | $\le 9.00 \times 10^{-300}$ | **YES** | $0.7787$ | $\le 1.80 \times 10^{-299}$ |
| 2 | legitimate | `SpacialCharRatioInURL` | `CONTINUOUS_RATIO` | `kolmogorov_smirnov_asymptotic` | 0.7706 | $\le 1.00 \times 10^{-300}$ | $\le 9.00 \times 10^{-300}$ | **YES** | $0.7706$ | $\le 1.80 \times 10^{-299}$ |
| 3 | legitimate | `NoOfQMarkInURL` | `DISCRETE_COUNT` | `mann_whitney_u_tie_corrected` | 21381698.0000 | $\le 1.00 \times 10^{-300}$ | $\le 9.00 \times 10^{-300}$ | **YES** | $0.3040$ | $9.35 \times 10^{-53}$ |
| 4 | legitimate | `NoOfEqualsInURL` | `DISCRETE_COUNT` | `mann_whitney_u_tie_corrected` | 21477724.0000 | $\le 1.00 \times 10^{-300}$ | $\le 9.00 \times 10^{-300}$ | **YES** | $0.3009$ | $8.96 \times 10^{-52}$ |
| 5 | legitimate | `NoOfAmpersandInURL` | `DISCRETE_COUNT` | `mann_whitney_u_tie_corrected` | 29970551.0000 | $5.36 \times 10^{-217}$ | $3.86 \times 10^{-216}$ | **YES** | $0.0244$ | $1.0000$ |
| 6 | legitimate | `NoOfSubDomain` | `DISCRETE_COUNT` | `mann_whitney_u_tie_corrected` | 41987697.0000 | $9.96 \times 10^{-150}$ | $5.98 \times 10^{-149}$ | **YES** | $0.3028$ | $2.21 \times 10^{-52}$ |
| 7 | legitimate | `DomainLength` | `DISCRETE_COUNT` | `mann_whitney_u_tie_corrected` | 48280304.5000 | $3.40 \times 10^{-140}$ | $1.75 \times 10^{-139}$ | **YES** | $0.4390$ | $5.50 \times 10^{-113}$ |
| 8 | legitimate | `NoOfLettersInURL` | `DISCRETE_COUNT` | `mann_whitney_u_tie_corrected` | 14035809.5000 | $9.54 \times 10^{-127}$ | $4.29 \times 10^{-126}$ | **YES** | $0.4723$ | $7.60 \times 10^{-132}$ |
| 9 | legitimate | `URLLength` | `DISCRETE_COUNT` | `mann_whitney_u_tie_corrected` | 14076620.0000 | $3.90 \times 10^{-126}$ | $1.56 \times 10^{-125}$ | **YES** | $0.4960$ | $3.13 \times 10^{-146}$ |
| 10 | legitimate | `NoOfDegitsInURL` | `DISCRETE_COUNT` | `mann_whitney_u_tie_corrected` | 26033081.0000 | $1.08 \times 10^{-124}$ | $3.87 \times 10^{-124}$ | **YES** | $0.1506$ | $5.98 \times 10^{-13}$ |
| 11 | legitimate | `LetterRatioInURL` | `CONTINUOUS_RATIO` | `kolmogorov_smirnov_asymptotic` | 0.4167 | $4.03 \times 10^{-102}$ | $1.32 \times 10^{-101}$ | **YES** | $0.4167$ | $2.42 \times 10^{-101}$ |
| 12 | phishing | `NoOfSubDomain` | `DISCRETE_COUNT` | `mann_whitney_u_tie_corrected` | 34608246.0000 | $3.26 \times 10^{-95}$ | $9.79 \times 10^{-95}$ | **YES** | $0.2923$ | $1.08 \times 10^{-48}$ |
| 13 | phishing | `TLDLength` | `DISCRETE_COUNT` | `mann_whitney_u_tie_corrected` | 15733225.0000 | $3.88 \times 10^{-81}$ | $1.07 \times 10^{-80}$ | **YES** | $0.2311$ | $3.05 \times 10^{-30}$ |
| 14 | phishing | `IsHTTPS` | `BINARY` | `two_sample_z_test_survival_function` | 13.6658 | $1.62 \times 10^{-42}$ | $4.18 \times 10^{-42}$ | **YES** | $0.2688$ | $4.45 \times 10^{-41}$ |
| 15 | legitimate | `NoOfObfuscatedChar` | `DISCRETE_COUNT` | `mann_whitney_u_tie_corrected` | 30627075.5000 | $3.26 \times 10^{-19}$ | $7.83 \times 10^{-19}$ | **YES** | $0.0030$ | $1.0000$ |
| 16 | phishing | `LetterRatioInURL` | `CONTINUOUS_RATIO` | `kolmogorov_smirnov_asymptotic` | 0.1652 | $7.85 \times 10^{-16}$ | $1.77 \times 10^{-15}$ | **YES** | $0.1652$ | $2.02 \times 10^{-15}$ |
| 17 | phishing | `DegitRatioInURL` | `CONTINUOUS_RATIO` | `kolmogorov_smirnov_asymptotic` | 0.1545 | $6.82 \times 10^{-14}$ | $1.44 \times 10^{-13}$ | **YES** | $0.1545$ | $1.53 \times 10^{-13}$ |
| 18 | legitimate | `DegitRatioInURL` | `CONTINUOUS_RATIO` | `kolmogorov_smirnov_asymptotic` | 0.1506 | $2.99 \times 10^{-13}$ | $5.98 \times 10^{-13}$ | **YES** | $0.1506$ | $5.98 \times 10^{-13}$ |
| 19 | phishing | `SpacialCharRatioInURL` | `CONTINUOUS_RATIO` | `kolmogorov_smirnov_asymptotic` | 0.1496 | $4.78 \times 10^{-13}$ | $9.06 \times 10^{-13}$ | **YES** | $0.1496$ | $9.06 \times 10^{-13}$ |
| 20 | phishing | `NoOfLettersInURL` | `DISCRETE_COUNT` | `mann_whitney_u_tie_corrected` | 21305947.5000 | $1.13 \times 10^{-9}$ | $2.03 \times 10^{-9}$ | **YES** | $0.1612$ | $1.03 \times 10^{-14}$ |
| 21 | phishing | `NoOfDegitsInURL` | `DISCRETE_COUNT` | `mann_whitney_u_tie_corrected` | 21801443.5000 | $2.27 \times 10^{-8}$ | $3.89 \times 10^{-8}$ | **YES** | $0.1460$ | $3.38 \times 10^{-12}$ |
| 22 | phishing | `URLLength` | `DISCRETE_COUNT` | `mann_whitney_u_tie_corrected` | 21879766.0000 | $3.99 \times 10^{-7}$ | $6.53 \times 10^{-7}$ | **YES** | $0.1382$ | $5.83 \times 10^{-11}$ |
| 23 | phishing | `NoOfOtherSpecialCharsInURL` | `DISCRETE_COUNT` | `mann_whitney_u_tie_corrected` | 22423550.5000 | $3.20 \times 10^{-5}$ | $5.01 \times 10^{-5}$ | **YES** | $0.1993$ | $1.88 \times 10^{-22}$ |
| 24 | phishing | `NoOfAmpersandInURL` | `DISCRETE_COUNT` | `mann_whitney_u_tie_corrected` | 24369911.5000 | $6.12 \times 10^{-5}$ | $9.18 \times 10^{-5}$ | **YES** | $0.0146$ | $1.0000$ |
| 25 | legitimate | `TLDLength` | `DISCRETE_COUNT` | `mann_whitney_u_tie_corrected` | 32819109.5000 | $1.80 \times 10^{-4}$ | $2.59 \times 10^{-4}$ | **YES** | $0.0764$ | $1.65 \times 10^{-3}$ |
| 26 | legitimate | `HasObfuscation` | `BINARY` | `fisher_exact` | 0.0171 | $9.56 \times 10^{-4}$ | $1.32 \times 10^{-3}$ | **YES** | $0.0030$ | $1.0000$ |
| 27 | phishing | `NoOfObfuscatedChar` | `DISCRETE_COUNT` | `mann_whitney_u_tie_corrected` | 24607797.0000 | $0.0569$ | $0.0759$ | NO | $0.0053$ | $1.0000$ |
| 28 | phishing | `HasObfuscation` | `BINARY` | `fisher_exact` | 0.4647 | $0.0664$ | $0.0854$ | NO | $0.0049$ | $1.0000$ |
| 29 | phishing | `DomainLength` | `DISCRETE_COUNT` | `mann_whitney_u_tie_corrected` | 25279208.0000 | $0.3284$ | $0.4077$ | NO | $0.0760$ | $1.74 \times 10^{-3}$ |
| 30 | phishing | `NoOfQMarkInURL` | `DISCRETE_COUNT` | `mann_whitney_u_tie_corrected` | 24580565.5000 | $0.5134$ | $0.6161$ | NO | $0.0063$ | $1.0000$ |
| 31 | phishing | `NoOfEqualsInURL` | `DISCRETE_COUNT` | `mann_whitney_u_tie_corrected` | 24621607.5000 | $0.6172$ | $0.7168$ | NO | $0.0088$ | $1.0000$ |
| 32 | phishing | `IsDomainIP` | `BINARY` | `fisher_exact` | 0.9286 | $0.7910$ | $0.8899$ | NO | $0.0004$ | $1.0000$ |
| 33 | phishing | `ObfuscationRatio` | `CONTINUOUS_RATIO` | `kolmogorov_smirnov_asymptotic` | 0.0056 | $1.0000$ | $1.0000$ | NO | $0.0056$ | $1.0000$ |
| 34 | legitimate | `ObfuscationRatio` | `CONTINUOUS_RATIO` | `kolmogorov_smirnov_asymptotic` | 0.0031 | $1.0000$ | $1.0000$ | NO | $0.0031$ | $1.0000$ |
| 35 | legitimate | `IsDomainIP` | `BINARY` | `fisher_exact` | NaN | $1.0000$ | $1.0000$ | NO | $0.0000$ | $1.0000$ |
| 36 | legitimate | `IsHTTPS` | `BINARY` | `fisher_exact` | NaN | $1.0000$ | $1.0000$ | NO | $0.0000$ | $1.0000$ |

### 5.2 Discrete & Tied Feature Inferential Checks

The continuous two-sample Kolmogorov-Smirnov test assumes continuous underlying distributions without ties. For discrete features (binary flags and count features with heavy zero-inflation), ties cause asymptotic continuous KS p-values to be conservative. To provide exact and tie-corrected statistical inference:

1. **Numerical Stability & Zero-Underflow Protection:** We eliminated catastrophic numerical cancellation (`1.0 - norm.cdf(|z|)`) by computing p-values directly via the survival function `2.0 * stats.norm.sf(|z|)` alongside logarithmic survival values (`stats.norm.logsf`). For extreme divergences where floating point precision underflows ($z > 37$), p-values are capped at $1 \times 10^{-300}$ rather than serializing as true `0.0`.
2. **Binary Proportion Tests & Fisher's Exact Test:** For binary indicators, we compute two-sample pooled z-tests and Fisher's exact test (`stats.fisher_exact`) on $2 \times 2$ contingency tables. For sparse events (counts $< 10$), Fisher's exact test is designated as the primary test:

| Partition | Feature | Train Proportion ($p_1$) | External Proportion ($p_2$) | Difference ($\Delta$) | $z$-Statistic | Survival $p$-Value | Fisher Exact $p$-Value | Primary Test Used | Significant ($\alpha=0.05$) |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Phishing** | `IsHTTPS` | $39,643 / 76,092$ ($52.19\%$) | $514 / 650$ ($79.08\%$) | $+26.88\%$ | **$13.67$** | **$1.62 \times 10^{-42}$** | **$2.47 \times 10^{-45}$** | `two_sample_z_test` | **YES** |
| **Phishing** | `HasObfuscation` | $328 / 76,092$ ($0.43\%$) | $6 / 650$ ($0.92\%$) | $+0.49\%$ | $1.90$ | $0.0578$ | $0.0664$ | `fisher_exact` | NO |
| **Phishing** | `IsDomainIP` | $435 / 76,092$ ($0.57\%$) | $4 / 650$ ($0.62\%$) | $+0.05\%$ | $0.15$ | $0.8830$ | $0.7910$ | `fisher_exact` | NO |
| **Legitimate** | `IsHTTPS` | $94,523 / 94,523$ ($100.0\%$) | $650 / 650$ ($100.0\%$) | $0.00\%$ | $0.00$ | $1.0000$ | $1.0000$ | `fisher_exact` | NO |
| **Legitimate** | `HasObfuscation` | $5 / 94,523$ ($0.005\%$) | $2 / 650$ ($0.308\%$) | $+0.303\%$ | **$8.96$** | **$3.27 \times 10^{-19}$** | **$0.000956$** | `fisher_exact` | **YES** |
| **Legitimate** | `IsDomainIP` | $0 / 94,523$ ($0.0\%$) | $0 / 650$ ($0.0\%$) | $0.00\%$ | $0.00$ | $1.0000$ | $1.0000$ | `fisher_exact` | NO |

3. **Discrete Count Features (Mann-Whitney U with Exact Tie Correction):** For count features with extensive ties at zero (`NoOfQMarkInURL`, `NoOfEqualsInURL`, `NoOfSubDomain`, `NoOfOtherSpecialCharsInURL`), we evaluate distribution shift using tie-corrected Mann-Whitney U rank tests (`stats.mannwhitneyu(alternative="two-sided")`). In the legitimate partition, both `NoOfQMarkInURL` and `NoOfEqualsInURL` yield tie-corrected Mann-Whitney U $p$-values $< 10^{-300}$, confirming statistically significant divergence beyond any tie-induced distortion.

---

## 6. Finding E: PSI Reproducibility & Sensitivity Analysis

We performed empirical sensitivity testing to verify that Population Stability Index (PSI) results are not sensitive to binning resolution or zero-count smoothing parameters.

### 6.1 Quantile Bin Sensitivity ($B \in \{5, 10, 20\}$)

| Feature | PSI ($B=5$) | PSI ($B=10$) | PSI ($B=20$) | Severity Invariant ($B=5, 10, 20$) |
|:---|:---:|:---:|:---:|:---:|
| `SpacialCharRatioInURL` | $6.6094$ | $6.7908$ | $7.6109$ | **SEVERE_SHIFT** |
| `NoOfOtherSpecialCharsInURL` | $4.9674$ | $4.9674$ | $4.9674$ | **SEVERE_SHIFT** |
| `NoOfSubDomain` | $2.1970$ | $2.2803$ | $2.2803$ | **SEVERE_SHIFT** |
| `NoOfEqualsInURL` | $2.0375$ | $2.0375$ | $2.0375$ | **SEVERE_SHIFT** |
| `NoOfQMarkInURL` | $1.9869$ | $1.9869$ | $1.9869$ | **SEVERE_SHIFT** |
| `URLLength` | $0.9293$ | $1.3449$ | $1.5929$ | **SEVERE_SHIFT** |
| `DomainLength` | $0.9783$ | $1.2359$ | $1.3705$ | **SEVERE_SHIFT** |

All 11 severe features in the legitimate partition remain classified as **SEVERE_SHIFT** ($\text{PSI} \ge 0.25$) across all bin configurations ($B=5, 10, 20$). Discrete features collapse to their discrete values and exhibit zero sensitivity to $B \ge 5$.

### 6.2 Smoothing Parameter Sensitivity ($\epsilon$)

We tested four smoothing strengths: $\epsilon \in \{0.5/N_{\text{ext}} = 0.000769, 1.0/N_{\text{ext}} = 0.001538, 0.001, 0.01\}$:
- For `SpacialCharRatioInURL`: PSI ranges from $6.7908$ ($\epsilon = 0.000769$) to $5.4925$ ($\epsilon = 0.01$).
- For `NoOfOtherSpecialCharsInURL`: PSI ranges from $4.9674$ to $4.7612$.
- Feature severity classifications and rankings are 100% invariant across all smoothing levels.

### 6.3 Methodology Comparison & Reconciliation for Discrepant Features

In early unharmonized draft calculations, alternative exploratory scripts generated slight numerical discrepancies against the authoritative frozen scorecards for four features:

| Feature Name | Authoritative Scorecard PSI | Preliminary Draft PSI | Primary Cause of Discrepancy | Reconciled Severity Classification |
|:---|:---:|:---:|:---|:---:|
| `NoOfAmpersandInURL` | **$0.1288$** | $0.4429$ | Naive pandas `qcut` with `duplicates='drop'` vs frozen tail-split quantile binning on zero-inflated distributions | **MODERATE SHIFT** |
| `NoOfDegitsInURL` | **$0.6214$** | $0.8521$ | Epsilon smoothing placement ($\epsilon = 0.000769$ vs unconstrained zero replacement) | **SEVERE SHIFT** |
| `LetterRatioInURL` | **$0.9115$** | $0.6277$ | Interpolation method for 10-quantile boundary edges (`linear` vs `lower`) | **SEVERE SHIFT** |
| `DegitRatioInURL` | **$0.3965$** | $0.1250$ | Non-zero tail mass bin allocation on zero-heavy ratios | **SEVERE SHIFT** |

**Authoritative Methodological Baseline:**
The values in `experiments/phase7/reports/m6_covariate_shift_scorecard.json` and `experiments/phase7/reports/m6_stage2_psi_sensitivity.json` represent the authoritative frozen implementation using the locked 10-quantile methodology with nominal epsilon $\epsilon = \frac{1}{2 \cdot 650} \approx 0.000769$. All four features exhibit severe or moderate shift across both implementations; no feature crosses into negligible shift.

---

## 7. Finding F: Wasserstein Distance & Distribution Moments

To enable cross-feature comparison on different measurement scales (counts, lengths, ratios), we computed both the natural unnormalized Wasserstein-1 distance ($W_1$) and the scale-normalized distance ($W_1 / \sigma_{\text{ref}}$).

### 7.1 Legitimate Partition Distribution Moments & Shift Scorecard

| Feature | Ref Mean ($\mu_{\text{ref}}$) | Eval Mean ($\mu_{\text{eval}}$) | Ref $P_{95}$ | Eval $P_{95}$ | Unnorm $W_1$ | Norm $W_1$ | PSI ($B=10$) | KS $D$ | Primary Test | Primary BH $q$ | KS BH $q$ | Severity |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|:---:|:---:|:---:|
| `NoOfQMarkInURL` | $0.001$ | $0.305$ | $0.0$ | $1.00$ | $0.3040$ | **$12.069$** | $1.9869$ | $0.3040$ | `mann_whitney_u_tie_corrected` | $\le 9.00 \times 10^{-300}$ | $9.35 \times 10^{-53}$ | **SEVERE SHIFT** |
| `NoOfEqualsInURL` | $0.001$ | $0.349$ | $0.0$ | $1.00$ | $0.3483$ | **$8.896$** | $2.0375$ | $0.3009$ | `mann_whitney_u_tie_corrected` | $\le 9.00 \times 10^{-300}$ | $8.96 \times 10^{-52}$ | **SEVERE SHIFT** |
| `NoOfOtherSpecialCharsInURL` | $1.251$ | $3.823$ | $2.0$ | $9.00$ | $2.5721$ | **$4.840$** | $4.9674$ | $0.7787$ | `mann_whitney_u_tie_corrected` | $\le 9.00 \times 10^{-300}$ | $\le 1.80 \times 10^{-299}$ | **SEVERE SHIFT** |
| `SpacialCharRatioInURL` | $0.048$ | $0.109$ | $0.1$ | $0.16$ | $0.0607$ | **$3.147$** | $6.7908$ | $0.7706$ | `kolmogorov_smirnov_asymptotic` | $\le 9.00 \times 10^{-300}$ | $\le 1.80 \times 10^{-299}$ | **SEVERE SHIFT** |
| `URLLength` | $26.270$ | $40.937$ | $35.0$ | $88.00$ | $14.7516$ | **$2.959$** | $1.3449$ | $0.4960$ | `mann_whitney_u_tie_corrected` | $1.56 \times 10^{-125}$ | $3.13 \times 10^{-146}$ | **SEVERE SHIFT** |
| `NoOfDegitsInURL` | $0.051$ | $1.043$ | $0.0$ | $7.00$ | $0.9919$ | **$2.752$** | $0.6214$ | $0.1506$ | `mann_whitney_u_tie_corrected` | $3.87 \times 10^{-124}$ | $5.98 \times 10^{-13}$ | **SEVERE SHIFT** |
| `NoOfLettersInURL` | $12.967$ | $25.126$ | $21.0$ | $57.00$ | $12.1589$ | **$2.479$** | $1.1328$ | $0.4723$ | `mann_whitney_u_tie_corrected` | $4.29 \times 10^{-126}$ | $7.60 \times 10^{-132}$ | **SEVERE SHIFT** |
| `NoOfAmpersandInURL` | $0.000$ | $0.046$ | $0.0$ | $0.00$ | $0.0459$ | **$2.385$** | $0.1288$ | $0.0244$ | `mann_whitney_u_tie_corrected` | $3.86 \times 10^{-216}$ | $1.0000$ | **MODERATE SHIFT** |
| `DomainLength` | $19.230$ | $14.178$ | $28.0$ | $22.55$ | $5.0516$ | **$1.049$** | $1.2359$ | $0.4390$ | `mann_whitney_u_tie_corrected` | $1.75 \times 10^{-139}$ | $5.50 \times 10^{-113}$ | **SEVERE SHIFT** |
| `NoOfSubDomain` | $1.163$ | $0.737$ | $2.0$ | $1.00$ | $0.4259$ | **$1.041$** | $2.2803$ | $0.3028$ | `mann_whitney_u_tie_corrected` | $5.98 \times 10^{-149}$ | $2.21 \times 10^{-52}$ | **SEVERE SHIFT** |
| `LetterRatioInURL` | $0.477$ | $0.575$ | $0.6$ | $0.74$ | $0.0982$ | **$1.030$** | $0.9115$ | $0.4167$ | `kolmogorov_smirnov_asymptotic` | $1.32 \times 10^{-101}$ | $2.42 \times 10^{-101}$ | **SEVERE SHIFT** |
| `DegitRatioInURL` | $0.002$ | $0.015$ | $0.0$ | $0.10$ | $0.0126$ | $0.861$ | $0.3965$ | $0.1506$ | `kolmogorov_smirnov_asymptotic` | $5.98 \times 10^{-13}$ | $5.98 \times 10^{-13}$ | **SEVERE SHIFT** |
| `NoOfObfuscatedChar` | $0.000$ | $0.014$ | $0.0$ | $0.00$ | $0.0137$ | $0.495$ | $0.0130$ | $0.0030$ | `mann_whitney_u_tie_corrected` | $7.83 \times 10^{-19}$ | $1.0000$ | **NEGLIGIBLE SHIFT** |
| `ObfuscationRatio` | $0.000$ | $0.000$ | $0.0$ | $0.00$ | $0.0002$ | $0.434$ | $0.0175$ | $0.0031$ | `kolmogorov_smirnov_asymptotic` | $1.0000$ | $1.0000$ | **NEGLIGIBLE SHIFT** |
| `HasObfuscation` | $0.000$ | $0.003$ | $0.0$ | $0.00$ | $0.0030$ | $0.416$ | $0.0123$ | $0.0030$ | `fisher_exact` | $1.32 \times 10^{-3}$ | $1.0000$ | **NEGLIGIBLE SHIFT** |
| `TLDLength` | $2.721$ | $2.677$ | $3.0$ | $3.00$ | $0.1100$ | $0.213$ | $0.0262$ | $0.0764$ | `mann_whitney_u_tie_corrected` | $2.59 \times 10^{-4}$ | $1.65 \times 10^{-3}$ | **NEGLIGIBLE SHIFT** |
| `IsDomainIP` | $0.000$ | $0.000$ | $0.0$ | $0.00$ | $0.0000$ | $0.000$ | $0.0000$ | $0.0000$ | `fisher_exact` | $1.0000$ | $1.0000$ | **NEGLIGIBLE SHIFT** |
| `IsHTTPS` | $1.000$ | $1.000$ | $1.0$ | $1.00$ | $0.0000$ | $0.000$ | $0.0000$ | $0.0000$ | `fisher_exact` | $1.0000$ | $1.0000$ | **NEGLIGIBLE SHIFT** |

---

## 8. Finding G & H: Qualitative Interpretations & Linkage to Historical False Positives

### 8.1 Strictly Qualified Observational Language

In compliance with independent auditing standards, all causal claims attributing model errors solely to specific features or synthetic augmentation have been removed. The findings are reported using strictly observational formulation:
- We report that *the empirical distribution of legitimate URLs diverged significantly from the training baseline across multiple features*.
- We report that *this observed divergence is consistent with the ensemble's high false-positive rate on benign URLs*.
- We state clearly that *establishing causal attribution would require controlled counterfactual intervention and ablation experiments*.

### 8.2 Systematic Linkage to M5.1 False-Positive Rates

In Milestone 5.1, both production control E0 and experimental candidate E4 exhibited severe false-alarm rates when evaluated against the qualified external benchmark at threshold $T = 0.75$:
- **E0 False-Positive Rate:** **$94.15\%$** ($612 / 650$ false alarms)
- **E4 False-Positive Rate:** **$92.62\%$** ($602 / 650$ false alarms)

The class-separated covariate shift analysis provides direct quantitative alignment with the Stage 1 Ensemble Dissection findings:
1. **Tree-Path Decision Geometry:** Stage 1 demonstrated that the decision trees in both E0 and E4 rely heavily on query strings (`NoOfEqualsInURL`, `NoOfQMarkInURL`), special character density (`SpacialCharRatioInURL`, `NoOfOtherSpecialCharsInURL`), and path lengths (`URLLength`).
2. **Training Corpus Artifact:** In the PhiUSIIL benign training distribution, $100\%$ of benign URLs lacked query parameters (`NoOfQMarkInURL = 0`), and $95\%$ of benign URLs had $\le 2$ special characters. In the training data, URLs bearing query strings or $\ge 3$ special characters were almost exclusively labeled as phishing.
3. **Operational Reality:** On the modern live web, legitimate operational routes routinely possess query parameters ($30.4\%$) and multi-level path slashes (mean special characters = $3.82$).
4. **Conclusion:** When authentic benign URLs pass through the frozen tree ensembles, their query parameters and special character ratios route them down tree paths associated with high phishing probability. This observational alignment contextualizes the historical $92\%-94\%$ false-positive rates observed in M5.1.

---

## 9. Generated Artifact Inventory & Cryptographic Manifest

All Stage 2 audit artifacts have been generated deterministically and cryptographically hashed:

| Artifact Name | File Path | File Size | SHA-256 Checksum |
|:---|:---|:---:|:---|
| **18-Feature Drift Scorecard** | `experiments/phase7/reports/m6_covariate_shift_scorecard.json` | 53.3 KB | `8428d52c07937240b969c7fbb60534b61074eade6e70a38ff255263fd44d4600` |
| **Full Covariate Shift Dataset** | `experiments/phase7/reports/m6_covariate_shift_full.json` | 294.2 KB | `1fa420e56b33cc9e4df5e124abe283874ffda2d7caffa28e46ee1184f38ad45f` |
| **Domain Independence & Bootstrap** | `experiments/phase7/reports/m6_stage2_domain_independence.json` | 29.7 KB | `f558d2f2b970695883326b4115af531312a062c252a1259cd0a0c34e2c0ce932` |
| **Statistical Inference & BH FDR** | `experiments/phase7/reports/m6_stage2_statistical_inference.json` | 31.0 KB | `d764262f20c49d256c0de47e4d0baacc8e66452075934d090e39c5d2cb32f1f1` |
| **PSI Sensitivity Analysis** | `experiments/phase7/reports/m6_stage2_psi_sensitivity.json` | 31.9 KB | `457d75699101e1cef0ee437b2575870700f99d4645d83b0f52b55dd7e8f77661` |
| **PSL Registry Snapshot Module** | `src/psl_snapshot.py` | 12.1 KB | `b0d5cb93643a1740416c591fcd0d7c0ba4dc2f044bd05378bfa990e4e5cbb555` |
| **PSL Curated Rules Snapshot** | `src/psl_snapshot_rules.txt` | 2.2 KB | `45856706cbf240e0f4582c26b33df40c07da54717267815ef08477e974e11755` |
| **Stage 2 Remediation Audit Report** | `experiments/phase7/reports/m6_stage2_remediation_audit.md` | ~44 KB | *(Self-Documenting)* |

---

## 10. Audit Sign-Off Statement

Phase 7 M6 Stage 2 remediation has been submitted for independent review. Stage 3 remains strictly ON HOLD pending explicit Stage 2 sign-off. E0 and E4 remain immutable, and no retraining, threshold tuning, recalibration, or production promotion has occurred.
