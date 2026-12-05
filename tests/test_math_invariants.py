"""Unit and invariant tests for deterministic fixed-income math core."""

from datetime import date
import unittest

from illiquid_val.math_core import (
    generate_cash_flow_schedule,
    nelson_siegel_yield,
    price_from_yield,
    solve_yield_from_clean_price,
    year_fraction,
)
from illiquid_val.types import BondTermSheet, DayCountConvention, MacroState, RatingTier


class TestMathInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.settlement = date(2026, 12, 1)
        self.macro = MacroState(
            as_of_date=self.settlement,
            risk_free_level=0.068,
            risk_free_slope=-0.008,
            risk_free_curve=0.005,
            credit_regime_bps=10.0,
            volatility_index=16.0,
        )

    def test_price_yield_strict_monotonicity_and_convexity(self) -> None:
        for dcc in DayCountConvention:
            for freq in (1, 2, 4):
                bond = BondTermSheet(
                    bond_id=f"TEST_{dcc.value}_{freq}",
                    issuer_id="ISS_TEST",
                    sector="BFSI",
                    rating=RatingTier.AA,
                    issue_date=date(2023, 6, 15),
                    maturity_date=date(2031, 6, 15),
                    coupon_rate=0.085,
                    frequency=freq,
                    day_count=dcc,
                )
                times, cfs, accrued = generate_cash_flow_schedule(bond, self.settlement)
                yields = [0.04, 0.06, 0.085, 0.12, 0.18]
                prices = []
                for y in yields:
                    _, clean, mod_dur, conv = price_from_yield(times, cfs, y, freq, accrued)
                    prices.append(clean)
                    self.assertGreater(mod_dur, 0.0)
                    self.assertGreater(conv, 0.0)

                # Strictly decreasing price as yield increases
                for i in range(len(prices) - 1):
                    self.assertGreater(prices[i], prices[i + 1])

    def test_ytm_round_trip_parity(self) -> None:
        bond = BondTermSheet(
            bond_id="ROUNDTRIP",
            issuer_id="ISS_RT",
            sector="PSU",
            rating=RatingTier.AAA,
            issue_date=date(2022, 3, 10),
            maturity_date=date(2030, 3, 10),
            coupon_rate=0.0775,
            frequency=2,
            day_count=DayCountConvention.THIRTY_360,
        )
        times, cfs, accrued = generate_cash_flow_schedule(bond, self.settlement)
        for target_y in (0.055, 0.0775, 0.105, 0.142):
            _, clean, _, _ = price_from_yield(times, cfs, target_y, bond.frequency, accrued)
            solved_y = solve_yield_from_clean_price(times, cfs, clean, bond.frequency, accrued)
            self.assertAlmostEqual(solved_y, target_y, places=7)

    def test_zero_coupon_and_accrued_bounds(self) -> None:
        zcb = BondTermSheet(
            bond_id="ZCB",
            issuer_id="ISS_ZCB",
            sector="INFRA",
            rating=RatingTier.A,
            issue_date=date(2024, 1, 1),
            maturity_date=date(2029, 1, 1),
            coupon_rate=0.0,
            frequency=1,
            day_count=DayCountConvention.ACT_365,
        )
        times, cfs, accrued = generate_cash_flow_schedule(zcb, self.settlement)
        self.assertEqual(accrued, 0.0)
        dirty, clean, _, _ = price_from_yield(times, cfs, 0.08, 1, accrued)
        self.assertAlmostEqual(dirty, clean, places=10)
        self.assertLess(clean, 100.0)
        self.assertGreater(clean, 0.0)

    def test_nelson_siegel_positive_yield(self) -> None:
        for t in (0.05, 0.5, 1.0, 5.0, 10.0, 30.0):
            y = nelson_siegel_yield(self.macro, t)
            self.assertGreater(y, 0.0)
            self.assertLess(y, 0.5)

    def test_day_count_ordering(self) -> None:
        d1, d2 = date(2026, 1, 1), date(2026, 7, 1)
        f360 = year_fraction(d1, d2, DayCountConvention.ACT_360)
        f365 = year_fraction(d1, d2, DayCountConvention.ACT_365)
        self.assertGreater(f360, f365)


if __name__ == "__main__":
    unittest.main()
