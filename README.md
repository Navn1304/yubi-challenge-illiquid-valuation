# Yubi Engineering Campus Challenge — Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

Physics-informed, conformally calibrated fixed-income valuation engine that prices non-actively traded corporate bonds with point estimates and finite-sample calibrated confidence intervals.

## Architecture & Execution Flow

1. **Deterministic Fixed-Income Core (`src/illiquid_val/math_core.py`)**: Exact cash-flow schedule generation, day-count conventions (`ACT/365`, `ACT/360`, `30/360`), Nelson-Siegel benchmark curve, vectorized DCF pricing, modified duration/convexity, and Brent root-finding YTM solver.
2. **Hierarchical Spread & Uncertainty Model (`src/illiquid_val/model.py`)**:
   - **Stage 1 (Mean)**: Empirical Bayes hierarchical shrinkage priors (`Issuer -> Sector x Rating -> Rating -> Global`) combined with staleness-weighted Ridge regression in log-spread space.
   - **Stage 2 (Scale)**: Heteroscedastic log-residual scale model $\hat{\sigma}(x)$ driven by trade staleness, bid-ask width, 30-day trade count, issue size, rating, and duration, with an enforced monotonicity floor w.r.t. staleness.
3. **Locally-Weighted Split Conformal Calibration (`src/illiquid_val/calibration.py`)**: Computes normalized nonconformity scores $r_j = |\log s_j - \hat{\mu}(x_j)| / \hat{\sigma}(x_j)$ and maps conformalized spread bounds $[\hat{s}_{\text{low}}, \hat{s}_{\text{high}}]$ through the exact monotone DCF pricer to preserve arbitrage-free bounds and bond convexity.

## Repository Structure

```text
yubi-challenge-illiquid-valuation/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── src/illiquid_val/
│   ├── __init__.py
│   ├── types.py
│   ├── math_core.py
│   ├── model.py
│   ├── calibration.py
│   ├── simulator.py
│   └── pipeline.py
└── tests/
    ├── test_math_invariants.py
    ├── test_calibration_invariants.py
    └── test_adversarial_edge_cases.py
```

## One-Command Execution

Run end-to-end training, conformal calibration, out-of-sample evaluation, and stress-regime benchmarking (< 2 seconds):

```bash
make run
```

Or via Docker:

```bash
make docker-run
```

Run the automated invariant and unit test suite:

```bash
make test
```
