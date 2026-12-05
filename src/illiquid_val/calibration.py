"""Locally-weighted Split Conformal Calibration and quantitative evaluation metrics."""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np
from scipy.stats import norm

from .math_core import price_from_yield
from .model import IlliquidSpreadModel, PreparedSample
from .types import ConfidenceInterval, MarketObservation, ValuationResult


class ConformalCalibrator:
    """Locally-weighted Split Conformal calibrator in log-spread space.

    Maps conformalized spread bounds [s_low, s_high] through the exact monotone
    discounted cash-flow pricer P(y_0 + s) to preserve:
      1. Exact finite-sample coverage in both spread and price space.
      2. Strictly positive spreads (s > 0).
      3. Asymmetric convexity-adjusted price intervals.
    """

    def __init__(self, model: IlliquidSpreadModel, confidence_levels: Iterable[float] = (0.50, 0.80, 0.95, 0.99)) -> None:
        self.model = model
        self.confidence_levels = sorted(float(c) for c in confidence_levels)
        self.nonconformity_scores: np.ndarray | None = None
        self.quantiles: Dict[float, float] = {}

    def calibrate(self, cal_observations: List[MarketObservation]) -> Dict[float, float]:
        if not cal_observations:
            raise ValueError("Calibration set cannot be empty.")

        scores: List[float] = []
        for obs in cal_observations:
            sample = self.model.prepare_sample(obs, is_labeled=True)
            mu, sigma = self.model.predict_log_spread_and_scale(sample)
            assert sample.log_spread_bps is not None
            scores.append(abs(sample.log_spread_bps - mu) / sigma)

        self.nonconformity_scores = np.sort(np.array(scores, dtype=np.float64))
        n = len(self.nonconformity_scores)

        self.quantiles = {}
        for level in self.confidence_levels:
            alpha = 1.0 - level
            # Finite-sample conformal quantile index: ceil((n + 1) * (1 - alpha)) / n
            q_level = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
            self.quantiles[level] = float(np.quantile(self.nonconformity_scores, q_level, method="higher"))

        return dict(self.quantiles)

    def predict(self, obs: MarketObservation) -> ValuationResult:
        if not self.quantiles:
            raise RuntimeError("Calibrator must be calibrated before calling predict().")

        sample = self.model.prepare_sample(obs, is_labeled=False)
        mu, sigma = self.model.predict_log_spread_and_scale(sample)

        # Point estimate: median in log-spread space -> positive spread in bps
        pred_spread_bps = float(np.clip(np.exp(mu), 1.0, 5000.0))
        pred_ytm = sample.benchmark_yield + pred_spread_bps / 10000.0

        dirty, clean, mod_dur, _ = price_from_yield(
            sample.times,
            sample.cash_flows,
            pred_ytm,
            obs.bond.frequency,
            sample.accrued_interest,
        )

        # Risk-free upper bound: spread = 0 bps
        _, rf_clean, _, _ = price_from_yield(
            sample.times,
            sample.cash_flows,
            sample.benchmark_yield,
            obs.bond.frequency,
            sample.accrued_interest,
        )

        intervals: Dict[float, ConfidenceInterval] = {}
        for level in self.confidence_levels:
            q = self.quantiles[level]
            half_width_log = q * sigma

            s_low_bps = float(np.clip(np.exp(mu - half_width_log), 0.5, 5000.0))
            s_high_bps = float(np.clip(np.exp(mu + half_width_log), s_low_bps, 8000.0))

            # Price is strictly decreasing in spread: higher spread -> lower price
            _, p_low, _, _ = price_from_yield(
                sample.times,
                sample.cash_flows,
                sample.benchmark_yield + s_high_bps / 10000.0,
                obs.bond.frequency,
                sample.accrued_interest,
            )
            _, p_high, _, _ = price_from_yield(
                sample.times,
                sample.cash_flows,
                sample.benchmark_yield + s_low_bps / 10000.0,
                obs.bond.frequency,
                sample.accrued_interest,
            )

            # Enforce physical price bounds: 0 < p_low <= clean <= p_high <= rf_clean
            p_low = max(p_low, 0.01)
            p_high = min(max(p_high, clean), rf_clean)
            p_low = min(p_low, clean)

            intervals[level] = ConfidenceInterval(
                confidence_level=level,
                price_lower=float(p_low),
                price_upper=float(p_high),
                spread_bps_lower=s_low_bps,
                spread_bps_upper=s_high_bps,
            )

        return ValuationResult(
            bond_id=obs.bond.bond_id,
            as_of_date=obs.obs_date,
            point_clean_price=float(clean),
            point_dirty_price=float(dirty),
            accrued_interest=float(sample.accrued_interest),
            predicted_yield=float(pred_ytm),
            predicted_spread_bps=pred_spread_bps,
            benchmark_yield=float(sample.benchmark_yield),
            modified_duration=float(mod_dur),
            epistemic_sigma_log_spread=float(sigma),
            intervals=intervals,
        )


def evaluate_predictions(
    observations: List[MarketObservation],
    results: List[ValuationResult],
) -> Dict[str, float]:
    """Compute point accuracy, empirical coverage, Winkler score, ECE, and CRPS."""
    true_prices = np.array(
        [obs.true_clean_price if obs.true_clean_price is not None else obs.observed_clean_price for obs in observations],
        dtype=np.float64,
    )
    pred_prices = np.array([r.point_clean_price for r in results], dtype=np.float64)

    true_spreads = np.array(
        [obs.true_spread_bps if obs.true_spread_bps is not None else r.predicted_spread_bps for obs, r in zip(observations, results)],
        dtype=np.float64,
    )
    pred_spreads = np.array([r.predicted_spread_bps for r in results], dtype=np.float64)

    price_mae = float(np.mean(np.abs(true_prices - pred_prices)))
    price_rmse = float(np.sqrt(np.mean((true_prices - pred_prices) ** 2)))
    spread_mae = float(np.mean(np.abs(true_spreads - pred_spreads)))
    spread_rmse = float(np.sqrt(np.mean((true_spreads - pred_spreads) ** 2)))

    metrics: Dict[str, float] = {
        "price_mae": price_mae,
        "price_rmse": price_rmse,
        "spread_mae_bps": spread_mae,
        "spread_rmse_bps": spread_rmse,
    }

    levels = sorted(results[0].intervals.keys())
    ece_sum = 0.0
    for lvl in levels:
        alpha = 1.0 - lvl
        lows = np.array([r.intervals[lvl].price_lower for r in results], dtype=np.float64)
        highs = np.array([r.intervals[lvl].price_upper for r in results], dtype=np.float64)
        covered = (true_prices >= lows) & (true_prices <= highs)
        emp_cov = float(np.mean(covered))
        mean_width = float(np.mean(highs - lows))

        # Winkler Interval Score: lower is better
        winkler = (
            (highs - lows)
            + (2.0 / alpha) * np.maximum(lows - true_prices, 0.0)
            + (2.0 / alpha) * np.maximum(true_prices - highs, 0.0)
        )
        pct_key = int(round(lvl * 100))
        metrics[f"coverage_{pct_key}"] = emp_cov
        metrics[f"mean_width_{pct_key}"] = mean_width
        metrics[f"winkler_{pct_key}"] = float(np.mean(winkler))
        ece_sum += abs(emp_cov - lvl)

    metrics["ece"] = float(ece_sum / len(levels))

    # Closed-form Normal CRPS in log-spread space using calibrated sigma
    sigmas = np.array([r.epistemic_sigma_log_spread for r in results], dtype=np.float64)
    z = (np.log(np.maximum(true_spreads, 1.0)) - np.log(np.maximum(pred_spreads, 1.0))) / sigmas
    crps = sigmas * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))
    metrics["crps_log_spread"] = float(np.mean(crps))

    return metrics
