"""Realistic fixed-income market simulator for training, calibration, and stress testing."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Dict, List, Tuple

import numpy as np

from .math_core import generate_cash_flow_schedule, nelson_siegel_yield, price_from_yield, year_fraction
from .types import (
    BondTermSheet,
    DayCountConvention,
    MacroState,
    MarketObservation,
    RatingTier,
)


SECTORS = ("BFSI", "INFRA", "POWER", "MANUFACTURING", "REAL_ESTATE", "TELECOM", "PSU")
SECTOR_SPREAD_MULT = {
    "PSU": 0.72,
    "BFSI": 0.95,
    "POWER": 1.02,
    "TELECOM": 1.05,
    "MANUFACTURING": 1.12,
    "INFRA": 1.18,
    "REAL_ESTATE": 1.42,
}
RATING_BASE_BPS = {
    RatingTier.AAA: 45.0,
    RatingTier.AA: 85.0,
    RatingTier.A: 145.0,
    RatingTier.BBB: 240.0,
    RatingTier.BB: 430.0,
    RatingTier.B: 720.0,
}


def generate_macro_state(rng: np.random.Generator, as_of: date, stress_regime: bool = False) -> MacroState:
    if stress_regime:
        return MacroState(
            as_of_date=as_of,
            risk_free_level=float(0.074 + rng.normal(0.0, 0.003)),
            risk_free_slope=float(-0.006 + rng.normal(0.0, 0.002)),
            risk_free_curve=float(0.008 + rng.normal(0.0, 0.002)),
            credit_regime_bps=float(rng.uniform(40.0, 95.0)),
            volatility_index=float(rng.uniform(26.0, 42.0)),
        )
    return MacroState(
        as_of_date=as_of,
        risk_free_level=float(0.068 + rng.normal(0.0, 0.002)),
        risk_free_slope=float(-0.008 + rng.normal(0.0, 0.002)),
        risk_free_curve=float(0.005 + rng.normal(0.0, 0.0015)),
        credit_regime_bps=float(rng.uniform(-10.0, 25.0)),
        volatility_index=float(rng.uniform(12.0, 22.0)),
    )


def generate_issuer_universe(
    rng: np.random.Generator,
    n_issuers: int = 80,
    prefix: str = "ISS",
) -> List[Tuple[str, str, RatingTier, float]]:
    ratings = list(RatingTier)
    rating_probs = np.array([0.22, 0.25, 0.23, 0.16, 0.09, 0.05])
    universe = []
    for idx in range(n_issuers):
        sector = SECTORS[int(rng.integers(0, len(SECTORS)))]
        rating = ratings[int(rng.choice(len(ratings), p=rating_probs))]
        # Latent idiosyncratic issuer spread multiplier (log-normal)
        issuer_log_effect = float(rng.normal(0.0, 0.14))
        universe.append((f"{prefix}_{idx:03d}", sector, rating, issuer_log_effect))
    return universe


def simulate_market_observations(
    n_samples: int,
    seed: int = 42,
    stress_regime: bool = False,
    unseen_issuers: bool = False,
    issuer_universe: List[Tuple[str, str, RatingTier, float]] | None = None,
) -> List[MarketObservation]:
    rng = np.random.default_rng(seed)
    base_date = date(2026, 12, 1)

    if issuer_universe is None:
        prefix = "UNSEEN_ISS" if unseen_issuers else "ISS"
        issuer_universe = generate_issuer_universe(rng, n_issuers=60, prefix=prefix)

    conventions = (DayCountConvention.ACT_365, DayCountConvention.ACT_360, DayCountConvention.THIRTY_360)
    observations: List[MarketObservation] = []

    for i in range(n_samples):
        iss_id, sector, rating, iss_effect = issuer_universe[int(rng.integers(0, len(issuer_universe)))]
        issue_offset_days = int(rng.integers(180, 1800))
        tenor_years = float(rng.uniform(0.75, 10.0))
        issue_date = base_date - timedelta(days=issue_offset_days)
        maturity_date = base_date + timedelta(days=int(round(tenor_years * 365)))

        freq = int(rng.choice([1, 2, 4], p=[0.30, 0.55, 0.15]))
        dcc = conventions[int(rng.integers(0, len(conventions)))]
        seniority = int(rng.choice([1, 2, 3], p=[0.45, 0.40, 0.15]))
        outstanding_cr = float(np.exp(rng.normal(np.log(220.0), 0.75)))
        outstanding_cr = float(np.clip(outstanding_cr, 25.0, 5000.0))
        is_callable = bool(rng.random() < 0.12)

        base_coupon = 0.068 + RATING_BASE_BPS[rating] / 10000.0 + rng.normal(0.0, 0.004)
        coupon_rate = float(np.clip(base_coupon, 0.04, 0.18))

        bond = BondTermSheet(
            bond_id=f"BOND_{seed}_{i:05d}",
            issuer_id=iss_id,
            sector=sector,
            rating=rating,
            issue_date=issue_date,
            maturity_date=maturity_date,
            coupon_rate=coupon_rate,
            frequency=freq,
            face_value=100.0,
            day_count=dcc,
            seniority_rank=seniority,
            outstanding_cr=outstanding_cr,
            is_callable=is_callable,
        )

        obs_date = base_date - timedelta(days=int(rng.integers(0, 14)))
        macro = generate_macro_state(rng, obs_date, stress_regime=stress_regime)

        # Illiquidity attributes
        days_since_trade = int(rng.exponential(scale=35.0 if not stress_regime else 55.0))
        days_since_trade = int(np.clip(days_since_trade, 0, 240))
        trade_count_30d = int(rng.poisson(lam=max(0.4, 8.0 * np.exp(-days_since_trade / 40.0))))
        bid_ask_bps = float(np.clip(8.0 + 0.45 * days_since_trade + 4.5 * rating.ordinal + rng.exponential(6.0), 3.0, 250.0))

        # True latent credit spread (log-linear physics + heteroscedastic illiquidity noise)
        rem_tenor = max(year_fraction(obs_date, maturity_date, dcc), 0.1)
        bench_y = nelson_siegel_yield(macro, rem_tenor)

        base_bps = RATING_BASE_BPS[rating] * SECTOR_SPREAD_MULT[sector]
        seniority_mult = 1.0 + 0.16 * (seniority - 1)
        tenor_mult = 1.0 + 0.04 * np.log1p(rem_tenor)
        regime_add = macro.credit_regime_bps * (0.4 + 0.25 * rating.ordinal)
        liq_premium = 0.25 * bid_ask_bps + 8.0 / np.sqrt(outstanding_cr / 100.0)

        latent_mu_bps = max(base_bps * seniority_mult * tenor_mult * np.exp(iss_effect) + regime_add + liq_premium, 12.0)

        # Heteroscedastic noise scale increases with staleness, bid-ask, and credit risk
        true_sigma_log = (
            0.06
            + 0.018 * np.log1p(days_since_trade)
            + 0.012 * np.log1p(bid_ask_bps)
            + 0.012 * rating.ordinal
            + (0.04 if stress_regime else 0.0)
        )
        true_spread_bps = float(np.clip(latent_mu_bps * np.exp(rng.normal(0.0, true_sigma_log)), 8.0, 3500.0))
        true_ytm = bench_y + true_spread_bps / 10000.0

        times, cfs, accrued = generate_cash_flow_schedule(bond, obs_date)
        _, true_clean_price, _, _ = price_from_yield(times, cfs, true_ytm, bond.frequency, accrued)

        # Observed stale/noisy trade price has slight microstructure noise
        obs_noise_bps = rng.normal(0.0, 0.25 * bid_ask_bps)
        obs_ytm = max(bench_y + max(true_spread_bps + obs_noise_bps, 5.0) / 10000.0, 0.01)
        _, obs_clean_price, _, _ = price_from_yield(times, cfs, obs_ytm, bond.frequency, accrued)

        observations.append(
            MarketObservation(
                bond=bond,
                obs_date=obs_date,
                observed_clean_price=float(max(obs_clean_price, 5.0)),
                days_since_last_trade=days_since_trade,
                trade_count_30d=trade_count_30d,
                bid_ask_bps=bid_ask_bps,
                macro=macro,
                true_spread_bps=true_spread_bps,
                true_clean_price=float(max(true_clean_price, 5.0)),
            )
        )

    return observations
