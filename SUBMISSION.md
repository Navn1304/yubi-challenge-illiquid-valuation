**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Naveenkrishna H
**Institution & Roll Identifier:** VIT Chennai | 23BAI1159
**GitHub Repository Link:** https://github.com/Navn1304/yubi-challenge-illiquid-valuation
**Target Commit Hash:** See frozen commit SHA submitted in form (main HEAD)

## 1. Problem Definition
Illiquid fixed-income instruments (corporate bonds, structured credit) trade infrequently, leaving stale last-traded prices that diverge from current macro and credit conditions. A production valuation engine must infer fair value without overfitting to stale prints while outputting mathematically calibrated confidence intervals that widen honestly as epistemic uncertainty (staleness, thin liquidity, unseen issuers) grows.

## 2. Solution Approach with Usecase
1. **Ingest & Normalize**: Parse bond term sheets (`ACT/365`, `ACT/360`, `30/360`, coupon frequency, seniority, issue size) and current Nelson-Siegel benchmark curve + macro regime.
2. **Hierarchical Spread Inference**: Infer log credit spread $\log(s)$ using Empirical Bayes shrinkage (`Issuer -> Sector×Rating -> Rating`) plus staleness-weighted Ridge regression.
3. **Calibrated Price & Uncertainty Bounds**: Predict heteroscedastic spread scale $\hat{\sigma}(x)$, apply Locally-Weighted Split Conformal Calibration for `[50%, 80%, 95%, 99%]` intervals, and map bounds through the exact DCF pricer.
4. **Decision Trade-off**: Modeling in **log-spread space** rather than directly in price space enforces $s > 0$ and captures duration-driven convexity asymmetries, trading minor linear-model bias for exact arbitrage-free bounds and sub-millisecond inference.

## 3. User Interface Design
The engine exposes a deterministic CLI (`make run`) outputting structured JSON valuation metrics and a Python API (`ConformalCalibrator.predict(obs)`) returning `ValuationResult` objects with clean/dirty price, accrued interest, YTM, spread (bps), modified duration, epistemic $\hat{\sigma}$, and nested `ConfidenceInterval` bounds.

## 4. System Architecture & Technical Approach
- **Physics-Informed Log-Spread Formulation**: Rather than black-box price regression, we model $y_i = \log(s_i) = \mu_{\text{prior}}(g_i) + x_i^\top \beta + \varepsilon_i$, where $\mu_{\text{prior}}$ uses Empirical Bayes shrinkage weighted by $w_i = \exp(-\text{age}_i / 90)$.
- **Heteroscedastic Scale & Conformalization**: A secondary Ridge model predicts $\hat{\sigma}(x_i)$ from `log(1 + days_since_last_trade)`, `bid_ask_bps`, `trade_count_30d`, issue size, rating, and duration. Calibration computes $r_j = |\log s_j - \hat{\mu}(x_j)| / \hat{\sigma}(x_j)$ and finite-sample quantile $q_{1-\alpha}$. Because DCF price $P(y_0 + s)$ is strictly decreasing in $s$, mapping $[s_L, s_H]$ through $P(\cdot)$ preserves exact $1-\alpha$ coverage in price space.
- **Primitives**: Closed-form NumPy normal equations (`np.linalg.solve`) and SciPy `brentq` YTM inversion avoid heavy deep-learning runtime overhead.

## 5. Invariants, Concurrency & Edge Conditions
- **System Invariants**: (1) Strict price-yield monotonicity ($\partial P/\partial y < 0$) and positive convexity; (2) Strictly positive credit spreads ($s > 0$) and physical price bounds ($0 < P_L \le \hat{P} \le P_U \le P_{\text{risk-free}}$); (3) Nested interval monotonicity ($\text{Width}_{99} \ge \text{Width}_{95} \ge \text{Width}_{80} \ge \text{Width}_{50}$); (4) Monotonic epistemic widening as `days_since_last_trade` or `bid_ask_bps` increases.
- **Adversarial & Edge Suite**: Tested against unseen issuers/sectors (graceful hierarchical fallback), zero-coupon bonds, 5-day near-maturity stubs, and deterministic seed reproducibility (`11/11` tests passing in `1.30s`).

## 6. Empirical Benchmarks & Performance Metrics
Evaluated on `N_train=1500, N_cal=600, N_test=800` (Python 3.11.2, NumPy 2.1.3, SciPy 1.15.2, single-threaded CPU):
- **Latency & Throughput**: Fit `0.093s`, Calibrate `0.042s`, Inference **3,729.9 bonds/sec** (`p50 = 0.26 ms`, `p95 = 0.30 ms`, `p99 = 0.35 ms`).
- **Out-of-Sample Accuracy & Calibration**: Price MAE `1.3785`, Spread MAE `37.01 bps`, CRPS `0.1153`, ECE **`0.0088`**. Empirical coverage: **50% → 49.5%**, **80% → 78.6%**, **95% → 96.3%**, **99% → 99.4%**.
- **Stress Regime + Unseen Issuers (`N=400`)**: Price MAE `2.0432`, 95% interval width automatically widens (`7.28 → 7.90`), maintaining **98.0%** coverage at 99% target.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs**: Closed-form Ridge + Empirical Bayes prioritizes interpretability, $O(d^3)$ training speed, and zero-overfit stability on sparse issuers over non-linear GBDT interactions.
- **10× Scale Bottlenecks & Remediation**: At 10× volume (30k+ bonds/batch), Python loop-based `generate_cash_flow_schedule` and per-bond `brentq` YTM inversion become CPU-bound. Remediation: vectorize cash-flow discounting across padded `(N, T_max)` tensors in NumPy/Cython, batch Newton-Raphson YTM solves, and parallelize stateless `predict()` across worker processes.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used**: Gemini engineering assistant for boilerplate scaffolding, test generation, and math-core review.
- **Flawed AI Logic Diagnosed & Fixed**: Initial AI-suggested interval construction added symmetric $\pm q \hat{\sigma}_{\text{price}}$ directly in clean-price space. Diagnosis: for low-spread or long-duration bonds, symmetric price intervals violated the risk-free upper bound ($P_U > P_{\text{risk-free}}$, implying negative credit spreads) and ignored bond convexity asymmetry. **Fix**: Reformulated conformalization in heteroscedastic log-spread space ($\log s$) and mapped $[\hat{s}_L, \hat{s}_H]$ through the exact non-linear DCF pricer, guaranteeing $s > 0$, convexity-accurate asymmetry, and physical price bounds.
