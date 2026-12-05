"""Adversarial edge-case tests: unseen issuers/sectors, near-maturity, distressed, reproducibility."""

from datetime import date
import math
import unittest

from illiquid_val.calibration import ConformalCalibrator
from illiquid_val.model import IlliquidSpreadModel
from illiquid_val.pipeline import run_pipeline
from illiquid_val.simulator import simulate_market_observations
from illiquid_val.types import BondTermSheet, DayCountConvention, MacroState, MarketObservation, RatingTier


class TestAdversarialEdgeCases(unittest.TestCase):
    def setUp(self) -> None:
        train_obs = simulate_market_observations(400, seed=701)
        cal_obs = simulate_market_observations(200, seed=702)
        self.model = IlliquidSpreadModel()
        self.model.fit(train_obs)
        self.calibrator = ConformalCalibrator(self.model)
        self.calibrator.calibrate(cal_obs)
        self.macro = MacroState(
            as_of_date=date(2026, 12, 1),
            risk_free_level=0.072,
            risk_free_slope=-0.005,
            risk_free_curve=0.006,
            credit_regime_bps=55.0,
            volatility_index=32.0,
        )

    def test_unseen_issuer_and_unseen_sector_no_nan(self) -> None:
        bond = BondTermSheet(
            bond_id="UNSEEN_1",
            issuer_id="COMPLETELY_NEW_ISSUER_XYZ",
            sector="AEROSPACE_NEW",
            rating=RatingTier.BBB,
            issue_date=date(2024, 5, 1),
            maturity_date=date(2029, 5, 1),
            coupon_rate=0.098,
            frequency=2,
            day_count=DayCountConvention.ACT_365,
        )
        obs = MarketObservation(
            bond=bond,
            obs_date=date(2026, 12, 1),
            observed_clean_price=96.5,
            days_since_last_trade=145,
            trade_count_30d=0,
            bid_ask_bps=95.0,
            macro=self.macro,
        )
        res = self.calibrator.predict(obs)
        self.assertFalse(math.isnan(res.point_clean_price))
        self.assertFalse(math.isinf(res.point_clean_price))
        self.assertGreater(res.point_clean_price, 0.0)
        self.assertGreater(res.intervals[0.95].price_width, 0.0)

    def test_near_maturity_bond_5_days(self) -> None:
        bond = BondTermSheet(
            bond_id="NEAR_MAT",
            issuer_id="ISS_NM",
            sector="BFSI",
            rating=RatingTier.AA,
            issue_date=date(2023, 12, 6),
            maturity_date=date(2026, 12, 6),
            coupon_rate=0.082,
            frequency=2,
            day_count=DayCountConvention.ACT_365,
        )
        obs = MarketObservation(
            bond=bond,
            obs_date=date(2026, 12, 1),
            observed_clean_price=99.95,
            days_since_last_trade=30,
            trade_count_30d=2,
            bid_ask_bps=15.0,
            macro=self.macro,
        )
        res = self.calibrator.predict(obs)
        self.assertGreater(res.point_clean_price, 95.0)
        self.assertLess(res.point_clean_price, 105.0)

    def test_deterministic_pipeline_reproducibility(self) -> None:
        s1 = run_pipeline(n_train=300, n_cal=150, n_test=150, seed=99)
        s2 = run_pipeline(n_train=300, n_cal=150, n_test=150, seed=99)
        self.assertEqual(s1["conformal_quantiles"], s2["conformal_quantiles"])
        self.assertEqual(s1["out_of_sample_metrics"], s2["out_of_sample_metrics"])


if __name__ == "__main__":
    unittest.main()
