"""System invariant tests for conformal calibration and uncertainty monotonicity."""

from dataclasses import replace
import unittest

import numpy as np

from illiquid_val.calibration import ConformalCalibrator, evaluate_predictions
from illiquid_val.math_core import generate_cash_flow_schedule, nelson_siegel_yield, price_from_yield, year_fraction
from illiquid_val.model import IlliquidSpreadModel
from illiquid_val.simulator import generate_issuer_universe, simulate_market_observations


class TestCalibrationInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rng = np.random.default_rng(123)
        issuers = generate_issuer_universe(rng, n_issuers=50, prefix="CALTEST")
        cls.train_obs = simulate_market_observations(800, seed=201, issuer_universe=issuers)
        cls.cal_obs = simulate_market_observations(400, seed=202, issuer_universe=issuers)
        cls.test_obs = simulate_market_observations(500, seed=203, issuer_universe=issuers)

        cls.model = IlliquidSpreadModel()
        cls.model.fit(cls.train_obs)
        cls.calibrator = ConformalCalibrator(cls.model, confidence_levels=(0.50, 0.80, 0.95, 0.99))
        cls.calibrator.calibrate(cls.cal_obs)
        cls.results = [cls.calibrator.predict(obs) for obs in cls.test_obs]

    def test_nested_interval_monotonicity_and_price_bounds(self) -> None:
        levels = (0.50, 0.80, 0.95, 0.99)
        for obs, res in zip(self.test_obs, self.results):
            self.assertGreater(res.predicted_spread_bps, 0.0)
            self.assertGreater(res.point_clean_price, 0.0)

            times, cfs, accrued = generate_cash_flow_schedule(obs.bond, obs.obs_date)
            tenor = max(year_fraction(obs.obs_date, obs.bond.maturity_date, obs.bond.day_count), 0.05)
            rf_y = nelson_siegel_yield(obs.macro, tenor)
            _, rf_clean, _, _ = price_from_yield(times, cfs, rf_y, obs.bond.frequency, accrued)

            prev_width = -1.0
            prev_low = float("inf")
            prev_high = float("-inf")
            for lvl in levels:
                ci = res.intervals[lvl]
                self.assertGreater(ci.spread_bps_lower, 0.0)
                self.assertGreater(ci.price_lower, 0.0)
                self.assertLessEqual(ci.price_lower, res.point_clean_price + 1e-9)
                self.assertGreaterEqual(ci.price_upper, res.point_clean_price - 1e-9)
                self.assertLessEqual(ci.price_upper, rf_clean + 1e-6)
                self.assertGreater(ci.price_width, prev_width)
                self.assertLessEqual(ci.price_lower, prev_low + 1e-9)
                self.assertGreaterEqual(ci.price_upper, prev_high - 1e-9)
                prev_width = ci.price_width
                prev_low = ci.price_lower
                prev_high = ci.price_upper

    def test_illiquidity_uncertainty_widening_invariant(self) -> None:
        base_obs = self.test_obs[0]
        fresh_obs = replace(base_obs, days_since_last_trade=1, trade_count_30d=25, bid_ask_bps=5.0)
        stale_obs = replace(base_obs, days_since_last_trade=60, trade_count_30d=1, bid_ask_bps=35.0)
        frozen_obs = replace(base_obs, days_since_last_trade=180, trade_count_30d=0, bid_ask_bps=120.0)

        r_fresh = self.calibrator.predict(fresh_obs)
        r_stale = self.calibrator.predict(stale_obs)
        r_frozen = self.calibrator.predict(frozen_obs)

        self.assertLess(r_fresh.epistemic_sigma_log_spread, r_stale.epistemic_sigma_log_spread)
        self.assertLess(r_stale.epistemic_sigma_log_spread, r_frozen.epistemic_sigma_log_spread)
        self.assertLess(r_fresh.intervals[0.95].spread_width_bps, r_frozen.intervals[0.95].spread_width_bps)

    def test_out_of_sample_empirical_coverage_guarantee(self) -> None:
        metrics = evaluate_predictions(self.test_obs, self.results)
        self.assertGreaterEqual(metrics["coverage_95"], 0.91)
        self.assertGreaterEqual(metrics["coverage_99"], 0.97)
        self.assertLess(metrics["ece"], 0.05)


if __name__ == "__main__":
    unittest.main()
