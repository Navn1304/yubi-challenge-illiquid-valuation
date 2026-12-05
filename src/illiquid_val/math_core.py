"""Deterministic fixed-income math core: day-count conventions, cash-flow schedules,
accrued interest, DCF pricing, duration/convexity, and root-finding YTM solver.
"""

from __future__ import annotations

from datetime import date
from typing import Tuple
import calendar

import numpy as np
from scipy.optimize import brentq

from .types import BondTermSheet, DayCountConvention, MacroState


def _add_months(d: date, months: int) -> date:
    """Add `months` calendar months to `d`, clamping day to month end."""
    month_idx = d.month - 1 + months
    year = d.year + month_idx // 12
    month = month_idx % 12 + 1
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(d.day, last_day))


def year_fraction(start: date, end: date, convention: DayCountConvention) -> float:
    """Compute exact year fraction between two dates under the given day-count convention."""
    if end < start:
        raise ValueError(f"end date {end} < start date {start}")
    if end == start:
        return 0.0

    if convention == DayCountConvention.ACT_365:
        return (end - start).days / 365.0
    if convention == DayCountConvention.ACT_360:
        return (end - start).days / 360.0
    if convention == DayCountConvention.THIRTY_360:
        d1 = min(start.day, 30)
        d2 = 30 if (start.day >= 30 and end.day == 31) else end.day
        days_360 = 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)
        return days_360 / 360.0

    raise ValueError(f"Unsupported day-count convention: {convention}")


def generate_cash_flow_schedule(
    bond: BondTermSheet,
    settlement_date: date,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Generate remaining cash flows, time-to-payment (in years), and accrued interest.

    Returns:
        times: 1D float64 array of year fractions from settlement_date to each future cash flow.
        cash_flows: 1D float64 array of corresponding cash flows (per `bond.face_value`).
        accrued_interest: Accrued interest since previous coupon date.
    """
    if settlement_date >= bond.maturity_date:
        return np.array([0.0], dtype=np.float64), np.array([bond.face_value], dtype=np.float64), 0.0

    step_months = 12 // bond.frequency
    # Build schedule backward from maturity_date to preserve exact maturity alignment
    dates_rev = [bond.maturity_date]
    k = 1
    while True:
        prev_d = _add_months(bond.maturity_date, -k * step_months)
        if prev_d <= bond.issue_date:
            dates_rev.append(bond.issue_date)
            break
        dates_rev.append(prev_d)
        k += 1

    schedule = list(reversed(dates_rev))

    # Find previous coupon date and future coupon dates relative to settlement_date
    prev_coupon = bond.issue_date
    future_dates = []
    for i in range(1, len(schedule)):
        if schedule[i] <= settlement_date:
            prev_coupon = schedule[i]
        else:
            future_dates.append(schedule[i])

    if not future_dates:
        return np.array([0.0], dtype=np.float64), np.array([bond.face_value], dtype=np.float64), 0.0

    coupon_amt = bond.face_value * (bond.coupon_rate / bond.frequency)
    next_coupon = future_dates[0]
    accrual_period = max(year_fraction(prev_coupon, next_coupon, bond.day_count), 1e-9)
    accrued_elapsed = year_fraction(prev_coupon, max(settlement_date, bond.issue_date), bond.day_count)
    accrued_interest = coupon_amt * (accrued_elapsed / accrual_period)

    times = np.array(
        [year_fraction(settlement_date, d, bond.day_count) for d in future_dates],
        dtype=np.float64,
    )
    cash_flows = np.full(len(future_dates), coupon_amt, dtype=np.float64)
    cash_flows[-1] += bond.face_value

    return times, cash_flows, float(accrued_interest)


def price_from_yield(
    times: np.ndarray,
    cash_flows: np.ndarray,
    ytm: float,
    frequency: int,
    accrued_interest: float,
) -> Tuple[float, float, float, float]:
    """Compute dirty price, clean price, modified duration, and convexity from YTM.

    Uses periodic compounding consistent with `frequency`: DF(t) = (1 + y/m)^(-m*t).
    """
    m = float(frequency)
    rate_per_period = max(ytm / m, -0.999)
    base = 1.0 + rate_per_period

    exponents = m * times
    dfs = np.power(base, -exponents)
    pv = cash_flows * dfs

    dirty_price = float(np.sum(pv))
    clean_price = dirty_price - accrued_interest

    # Macaulay & Modified duration
    if dirty_price > 1e-12:
        mac_dur = float(np.sum(times * pv) / dirty_price)
        mod_dur = mac_dur / base
        convexity = float(np.sum(pv * times * (times + 1.0 / m)) / (dirty_price * (base ** 2)))
    else:
        mod_dur = 0.0
        convexity = 0.0

    return dirty_price, clean_price, mod_dur, convexity


def solve_yield_from_clean_price(
    times: np.ndarray,
    cash_flows: np.ndarray,
    target_clean_price: float,
    frequency: int,
    accrued_interest: float,
) -> float:
    """Solve for annualized Yield-to-Maturity given a clean market price using Brent's method."""
    target_dirty = target_clean_price + accrued_interest
    if target_dirty <= 0.0:
        raise ValueError(f"Target dirty price must be positive, got {target_dirty}")

    def objective(y: float) -> float:
        dirty, _, _, _ = price_from_yield(times, cash_flows, y, frequency, accrued_interest)
        return dirty - target_dirty

    low_y, high_y = -0.05, 1.50
    f_low = objective(low_y)
    f_high = objective(high_y)

    if f_low * f_high > 0:
        # Expand upper bound for deeply distressed bonds
        high_y = 5.0
        f_high = objective(high_y)
        if f_low * f_high > 0:
            return float(np.clip(0.08, 0.0, 1.0))

    return float(brentq(objective, low_y, high_y, xtol=1e-10, maxiter=100))


def nelson_siegel_yield(macro: MacroState, maturity_years: float) -> float:
    """Evaluate benchmark sovereign/OIS zero-coupon yield at `maturity_years`."""
    t = max(float(maturity_years), 1e-4)
    tau = 2.0  # Standard decay factor
    x = t / tau
    factor1 = (1.0 - np.exp(-x)) / x
    factor2 = factor1 - np.exp(-x)
    y = macro.risk_free_level + macro.risk_free_slope * factor1 + macro.risk_free_curve * factor2
    return float(max(y, 0.005))
