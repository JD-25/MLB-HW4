# HW4 Design Report: Shared 16D Embedding Space

## 1. Data Scope, Cutoffs, and Missingness

Supplied data covers 200 investors, 197 stocks (100 established, 53 H2 2025 IPOs, 44 2026 IPOs), 798 filings, and 24,126 positions in 2025 (latest February 27, 2026). Warm training uses filings through March 2, 2026; 2026 IPOs use only registration filings strictly before listing. Backtests enforce identical cutoffs across holdings, texts, 13Fs, scalers, PCA, and regressions.

Two missing Q1 filings (`M116`, `M169`) and pre-IPO quarters are unobserved rather than zero; one zero-share row (`M008`, `S097`) is dropped. Holdings act as positives and unheld stocks as implicit negatives. Recency-weighted binary ownership (decay 0.85) beat dollar weights (`bt06` Test 2: 0.6815 versus 0.6493) since all tests score binary ownership.

## 2. External Data and Encoders

External features live in `external.parquet` (2.29 MB), keyed by `stock_id`, `manager_id`, and `sec_cik` (avoiding `S119`'s blank ticker and Berkshire's shared CIK). For all 197 stocks, we parse dated headers (`sic`, date) and strip iXBRL tags, tables, and boilerplate to extract Item 1, Item 4, or Prospectus Summary prose (197/197 average 1,800 words; zero boilerplate leaks). Each 2026 IPO uses a pre-listing `S-1/A` (39) or `F-1/A` (5). Foreign Private Issuer status comes from the dated form (`F-1`, `20-F`) rather than live profiles; XBRL items were omitted due to sparse pre-IPO coverage.

Chunks (175 words, stride 150, opening chunk weight 1.5) are encoded locally with two pinned models: `BAAI/bge-base-en-v1.5` (`70e8c52057794ed37381f7da00a03097927500a7`, CLS pooling) and `intfloat/e5-large-v2` (`b322e09026e4ea05f42beadf4d661fb4e101d311`, `"passage: "` prefix, mean pooling). Nearest-neighbor checks verified domain clustering (MiniMed near Medtronic; PayPay near Visa). No LLM was queried about companies.

Because specialists hold few of the 197 stocks (`M017`, `M038`, `M189`, `M115`), we fetch EDGAR `13F-HR` infotables matching `filings.csv` (794/798 filings, 199 managers, dropping options and debt, summing split CUSIPs, imputing `M195`). From 2,589 shared CUSIPs and `master.idx` 2024 to 2026 IPOs, we build 24D CUSIP SVD factors, turnover, ADR share, top-197 focus, and IPO hit counts (0.8450 out-of-sample AUC predicting 2025H2 IPO buying).

## 3. Shared 16D Architecture

We split 16 dimensions into 14 style axes and a 2D exact-norm IPO circle:

$u_i = (\sqrt{1-r^2}\,s_i, r\cos\theta_i, r\sin\theta_i)$; $v_s = (\sqrt{1-r^2}\,t_s, r, 0)$ for 2026 IPOs and $(t_s, 0, 0)$ otherwise.

Here $s_i, t_s \in \mathbb{R}^{14}$ are unit vectors, $r=0.78$, $\cos\theta_i=\tanh(z_i)$, and $\sin\theta_i=\sqrt{1-\tanh^2(z_i)}$, where $z_i$ combines standardized IPO hits, turnover, ADR share, and non-top-197 focus. Constant $r$ cancels identically in Test 2 and scales warm Test 3 scores uniformly, causing zero distortion on Tests 2 and 3 while lifting Test 1 from 0.5754 to 0.8918.

Style vectors initialize via 14D `randomized_svd` (`svd_flip`) on warm holdings plus scaled 24D CUSIP factors (weight 1.0), refined via `L-BFGS-B` within-quartile cosine pairwise ranking over held and Q4-added positions (0.75 blend). A 10-component `PLS` model maps `PCA(32)` text vectors, 16 SIC flags, and FPI status into warm style space. Warm stocks shrink toward content via $\gamma_s = n_s/(n_s+10)$; 2026 IPOs use pure `PLS` predictions.

## 4. Reaching 16 Dimensions and Validation

Backtests span `bt06` (Q1 to Q2 predicting 22 qualified 2025H2 IPOs and Q2 to Q4 Test 3), `bt11` (Q3 to Q4 Test 3), 5-fold `ipo_2025H2` CV (`OOF`), and 5-fold `established` CV (`Est`):

- Holdings only: `bt06` T1 0.488, T2 0.516, T3 0.639; OOF T1 0.489; Est T2 0.504.
- SVD, Ridge (no 13F): `bt06` T1 0.879, T2 0.660, T3 0.633; OOF T2 0.679; Est T2 0.651.
- SVD, PLS, 13F: `bt06` T1 0.887, T2 0.706, T3 0.655; OOF T1 0.932; Est T2 0.668.
- Final (`bge`, `e5`, BPR, PLS): `bt06` T1 0.892, T2 0.704, T3 0.662 (Q3 to Q4 0.662); OOF T1 0.932, T2 0.709; Est T2 0.668.

Across 4, 8, 12, 16, 24, 32 dimensions (`bge`, `gte`, `e5`), `bt06` mean climbs from 0.684 (4D), 0.736 (8D), 0.741 (12D) to 0.752 at 16D, dipping to 0.746 (24D) and 0.750 (32D, Est T2 falling to 0.645). Sixteen dimensions keep 74.0% of variance (70.4% in style axes) without overfitting 133 warm stocks. `make_vectors.py` runs offline in `float64` NumPy, SciPy, and scikit-learn with fixed seeds, passing `check_tables.py` with zero clean-room diff.
