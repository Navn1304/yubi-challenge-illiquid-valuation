"""Physics-informed hierarchical credit spread & heteroscedastic uncertainty model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .math_core import (
    generate_cash_flow_schedule,
    nelson_siegel_yield,
    price_from_yield,
    solve_yield_from_clean_price,
    year_fraction,
)
from .types import MarketObservation, RatingTier


@dataclass
class PreparedSample:
    obs: MarketObservation
    times: np.ndarray
    cash_flows: np.ndarray
    accrued_interest: float
    benchmark_yield: float
    modified_duration: float
    tenor_years: float
    log_spread_bps: float | None
    features: np.ndarray
    sigma_features: np.ndarray
    sample_weight: float


class IlliquidSpreadModel:
    """Two-stage hierarchical Ridge + heteroscedastic scale model in log-spread space.

    Stage 1: Empirical Bayes hierarchical shrinkage prior by (sector, rating) and issuer,
             plus L2-regularized linear model on term-sheet, liquidity, and macro features.
    Stage 2: Heteroscedastic log-residual scale model sigma(x) driven by staleness,
             liquidity, tenor, and credit tier, with guaranteed monotonicity in staleness.
    """

    SECTORS = ("BFSI", "INFRA", "POWER", "MANUFACTURING", "REAL_ESTATE", "TELECOM", "PSU")

    def __init__(self, ridge_alpha: float = 5.0, sigma_ridge_alpha: float = 10.0, staleness_halflife_days: float = 90.0) -> None:
        self.ridge_alpha = ridge_alpha
        self.sigma_ridge_alpha = sigma_ridge_alpha
        self.staleness_halflife_days = staleness_halflife_days

        self.global_mean_log_spread: float = np.log(150.0)
        self.rating_priors: Dict[RatingTier, float] = {}
        self.sector_rating_priors: Dict[Tuple[str, RatingTier], float] = {}
        self.issuer_priors: Dict[str, float] = {}

        self.feature_mean: np.ndarray | None = None
        self.feature_std: np.ndarray | None = None
        self.beta_mu: np.ndarray | None = None

        self.sigma_mean: np.ndarray | None = None
        self.sigma_std: np.ndarray | None = None
        self.beta_sigma: np.ndarray | None = None
        self.staleness_slope_floor: float = 0.0025  # Guarantees monotone uncertainty w.r.t. staleness

    def prepare_sample(self, obs: MarketObservation, is_labeled: bool = True) -> PreparedSample:
        bond = obs.bond
        times, cash_flows, accrued = generate_cash_flow_schedule(bond, obs.obs_date)
        tenor = max(year_fraction(obs.obs_date, bond.maturity_date, bond.day_count), 0.05)
        bench_y = nelson_siegel_yield(obs.macro, tenor)

        # Estimate baseline duration at benchmark + rating-implied rough yield
        rough_spread = 0.005 * (bond.rating.ordinal + 1)
        _, _, mod_dur, _ = price_from_yield(times, cash_flows, bench_y + rough_spread, bond.frequency, accrued)

        log_spread = None
        if is_labeled:
            if obs.true_spread_bps is not None:
                spread_bps = max(obs.true_spread_bps, 1.0)
            else:
                ytm = solve_yield_from_clean_price(times, cash_flows, obs.observed_clean_price, bond.frequency, accrued)
                spread_bps = max((ytm - bench_y) * 10000.0, 1.0)
                _, _, mod_dur, _ = price_from_yield(times, cash_flows, ytm, bond.frequency, accrued)
            log_spread = float(np.log(spread_bps))

        # Mean features (excluding hierarchical prior, which is added after prior lookup)
        rating_ord = float(bond.rating.ordinal)
        log_tenor = float(np.log1p(tenor))
        log_size = float(np.log1p(bond.outstanding_cr))
        log_stale = float(np.log1p(obs.days_since_last_trade))
        log_trades = float(np.log1p(obs.trade_count_30d))
        log_bid_ask = float(np.log1p(obs.bid_ask_bps))
        credit_regime = float(obs.macro.credit_regime_bps / 100.0)
        vol_norm = float(obs.macro.volatility_index / 20.0)
        seniority = float(bond.seniority_rank - 1)
        callable_flag = 1.0 if bond.is_callable else 0.0

        sector_one_hot = [1.0 if bond.sector == s else 0.0 for s in self.SECTORS]

        features = np.array(
            [
                rating_ord,
                rating_ord ** 2,
                log_tenor,
                mod_dur,
                bond.coupon_rate * 10.0,
                seniority,
                callable_flag,
                log_size,
                log_stale,
                log_trades,
                log_bid_ask,
                credit_regime,
                vol_norm,
                rating_ord * credit_regime,
                *sector_one_hot,
            ],
            dtype=np.float64,
        )

        # Heteroscedastic uncertainty features (illiquidity, staleness, credit risk, duration)
        sigma_features = np.array(
            [
                log_stale,
                log_bid_ask,
                1.0 / (1.0 + obs.trade_count_30d),
                1.0 / log_size,
                rating_ord,
                log_tenor,
                vol_norm,
            ],
            dtype=np.float64,
        )

        weight = float(np.exp(-obs.days_since_last_trade / self.staleness_halflife_days))
        return PreparedSample(
            obs=obs,
            times=times,
            cash_flows=cash_flows,
            accrued_interest=accrued,
            benchmark_yield=bench_y,
            modified_duration=mod_dur,
            tenor_years=tenor,
            log_spread_bps=log_spread,
            features=features,
            sigma_features=sigma_features,
            sample_weight=weight,
        )

    def _fit_hierarchical_priors(self, samples: List[PreparedSample]) -> None:
        ys = np.array([s.log_spread_bps for s in samples], dtype=np.float64)
        ws = np.array([s.sample_weight for s in samples], dtype=np.float64)
        self.global_mean_log_spread = float(np.average(ys, weights=ws))

        # Rating priors with Empirical Bayes shrinkage toward global mean
        for tier in RatingTier:
            idx = [i for i, s in enumerate(samples) if s.obs.bond.rating == tier]
            if idx:
                w_sum = float(np.sum(ws[idx]))
                prior_w = 5.0
                self.rating_priors[tier] = float(
                    (np.sum(ws[idx] * ys[idx]) + prior_w * self.global_mean_log_spread) / (w_sum + prior_w)
                )
            else:
                self.rating_priors[tier] = self.global_mean_log_spread + 0.35 * (tier.ordinal - 2)

        # Sector x Rating priors shrunk toward Rating prior
        sr_groups: Dict[Tuple[str, RatingTier], List[int]] = {}
        for i, s in enumerate(samples):
            key = (s.obs.bond.sector, s.obs.bond.rating)
            sr_groups.setdefault(key, []).append(i)

        for key, idx in sr_groups.items():
            w_sum = float(np.sum(ws[idx]))
            prior_w = 8.0
            base = self.rating_priors[key[1]]
            self.sector_rating_priors[key] = float((np.sum(ws[idx] * ys[idx]) + prior_w * base) / (w_sum + prior_w))

        # Issuer priors shrunk toward (Sector, Rating) prior
        iss_groups: Dict[str, List[int]] = {}
        for i, s in enumerate(samples):
            iss_groups.setdefault(s.obs.bond.issuer_id, []).append(i)

        for iss, idx in iss_groups.items():
            w_sum = float(np.sum(ws[idx]))
            prior_w = 6.0
            sample0 = samples[idx[0]].obs.bond
            base = self.sector_rating_priors.get(
                (sample0.sector, sample0.rating),
                self.rating_priors[sample0.rating],
            )
            self.issuer_priors[iss] = float((np.sum(ws[idx] * ys[idx]) + prior_w * base) / (w_sum + prior_w))

    def _lookup_prior(self, obs: MarketObservation) -> float:
        b = obs.bond
        if b.issuer_id in self.issuer_priors:
            return self.issuer_priors[b.issuer_id]
        if (b.sector, b.rating) in self.sector_rating_priors:
            return self.sector_rating_priors[(b.sector, b.rating)]
        return self.rating_priors.get(b.rating, self.global_mean_log_spread)

    def fit(self, observations: List[MarketObservation]) -> List[PreparedSample]:
        samples = [self.prepare_sample(obs, is_labeled=True) for obs in observations]
        self._fit_hierarchical_priors(samples)

        priors = np.array([self._lookup_prior(s.obs) for s in samples], dtype=np.float64)
        y_resid = np.array([s.log_spread_bps - priors[i] for i, s in enumerate(samples)], dtype=np.float64)
        X_raw = np.vstack([s.features for s in samples])
        ws = np.array([s.sample_weight for s in samples], dtype=np.float64)

        self.feature_mean = np.mean(X_raw, axis=0)
        self.feature_std = np.maximum(np.std(X_raw, axis=0), 1e-6)
        X = (X_raw - self.feature_mean) / self.feature_std
        X_design = np.column_stack([np.ones(len(samples)), X])

        # Weighted Ridge closed-form: (X^T W X + lambda I) beta = X^T W y
        sqrt_w = np.sqrt(ws)[:, None]
        Xw = X_design * sqrt_w
        yw = y_resid * np.sqrt(ws)
        reg = np.eye(X_design.shape[1]) * self.ridge_alpha
        reg[0, 0] = 1e-6  # Do not shrink intercept
        self.beta_mu = np.linalg.solve(Xw.T @ Xw + reg, Xw.T @ yw)

        # Stage 2: Fit heteroscedastic log-scale model on training residuals
        mu_hat = priors + X_design @ self.beta_mu
        abs_err = np.abs(np.array([s.log_spread_bps for s in samples]) - mu_hat)
        log_abs_err = np.log(np.maximum(abs_err, 1e-3))

        Z_raw = np.vstack([s.sigma_features for s in samples])
        self.sigma_mean = np.mean(Z_raw, axis=0)
        self.sigma_std = np.maximum(np.std(Z_raw, axis=0), 1e-6)
        Z = (Z_raw - self.sigma_mean) / self.sigma_std
        Z_design = np.column_stack([np.ones(len(samples)), Z])

        reg_z = np.eye(Z_design.shape[1]) * self.sigma_ridge_alpha
        reg_z[0, 0] = 1e-6
        self.beta_sigma = np.linalg.solve(Z_design.T @ Z_design + reg_z, Z_design.T @ log_abs_err)

        # Enforce non-negative sensitivity to staleness (col 1) and bid-ask (col 2)
        self.beta_sigma[1] = max(float(self.beta_sigma[1]), 0.05)
        self.beta_sigma[2] = max(float(self.beta_sigma[2]), 0.03)

        return samples

    def predict_log_spread_and_scale(self, sample: PreparedSample) -> Tuple[float, float]:
        if self.beta_mu is None or self.beta_sigma is None:
            raise RuntimeError("Model must be fitted before calling predict_log_spread_and_scale.")

        prior = self._lookup_prior(sample.obs)
        x_norm = (sample.features - self.feature_mean) / self.feature_std
        x_design = np.concatenate([[1.0], x_norm])
        mu = float(prior + x_design @ self.beta_mu)

        z_norm = (sample.sigma_features - self.sigma_mean) / self.sigma_std
        z_design = np.concatenate([[1.0], z_norm])
        raw_sigma = float(np.exp(np.clip(z_design @ self.beta_sigma, -4.0, 2.0)))

        # Additive staleness floor guarantees strict epistemic widening as trade ages
        staleness_floor = self.staleness_slope_floor * np.log1p(sample.obs.days_since_last_trade)
        sigma = max(raw_sigma + staleness_floor, 0.02)
        return mu, sigma
