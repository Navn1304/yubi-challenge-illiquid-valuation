"""Core domain data structures and strict validation schemas."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Dict


class DayCountConvention(str, Enum):
    ACT_365 = "ACT/365"
    ACT_360 = "ACT/360"
    THIRTY_360 = "30/360"


class RatingTier(str, Enum):
    AAA = "AAA"
    AA = "AA"
    A = "A"
    BBB = "BBB"
    BB = "BB"
    B = "B"

    @property
    def ordinal(self) -> int:
        order = {"AAA": 0, "AA": 1, "A": 2, "BBB": 3, "BB": 4, "B": 5}
        return order[self.value]


@dataclass(frozen=True)
class BondTermSheet:
    bond_id: str
    issuer_id: str
    sector: str
    rating: RatingTier
    issue_date: date
    maturity_date: date
    coupon_rate: float  # annual decimal, e.g., 0.085 for 8.5%
    frequency: int = 2  # payments per year (1=annual, 2=semi-annual, 4=quarterly)
    face_value: float = 100.0
    day_count: DayCountConvention = DayCountConvention.ACT_365
    seniority_rank: int = 1  # 1=Senior Secured, 2=Senior Unsecured, 3=Subordinated
    outstanding_cr: float = 250.0  # Issue size in INR Crores (liquidity proxy)
    is_callable: bool = False
    call_price: float = 100.0

    def __post_init__(self) -> None:
        if self.maturity_date <= self.issue_date:
            raise ValueError(f"maturity_date {self.maturity_date} must be after issue_date {self.issue_date}")
        if self.coupon_rate < 0.0 or self.coupon_rate > 0.50:
            raise ValueError(f"Invalid coupon_rate: {self.coupon_rate}")
        if self.frequency not in (1, 2, 4, 12):
            raise ValueError(f"Unsupported coupon frequency: {self.frequency}")
        if self.face_value <= 0.0:
            raise ValueError(f"face_value must be positive, got {self.face_value}")
        if self.outstanding_cr <= 0.0:
            raise ValueError(f"outstanding_cr must be positive, got {self.outstanding_cr}")


@dataclass(frozen=True)
class MacroState:
    as_of_date: date
    risk_free_level: float   # Nelson-Siegel beta0 (long-term rate)
    risk_free_slope: float   # Nelson-Siegel beta1
    risk_free_curve: float   # Nelson-Siegel beta2
    credit_regime_bps: float # Market-wide credit spread factor (bps)
    volatility_index: float  # Market volatility proxy (e.g., 12.0 - 45.0)


@dataclass(frozen=True)
class MarketObservation:
    bond: BondTermSheet
    obs_date: date
    observed_clean_price: float
    days_since_last_trade: int
    trade_count_30d: int
    bid_ask_bps: float
    macro: MacroState
    # Ground-truth fields (populated in simulation/evaluation only)
    true_spread_bps: float | None = None
    true_clean_price: float | None = None

    def __post_init__(self) -> None:
        if self.observed_clean_price <= 0.0:
            raise ValueError(f"observed_clean_price must be positive, got {self.observed_clean_price}")
        if self.days_since_last_trade < 0:
            raise ValueError(f"days_since_last_trade cannot be negative: {self.days_since_last_trade}")
        if self.trade_count_30d < 0:
            raise ValueError(f"trade_count_30d cannot be negative: {self.trade_count_30d}")
        if self.bid_ask_bps < 0.0:
            raise ValueError(f"bid_ask_bps cannot be negative: {self.bid_ask_bps}")


@dataclass(frozen=True)
class ConfidenceInterval:
    confidence_level: float
    price_lower: float
    price_upper: float
    spread_bps_lower: float
    spread_bps_upper: float

    @property
    def price_width(self) -> float:
        return self.price_upper - self.price_lower

    @property
    def spread_width_bps(self) -> float:
        return self.spread_bps_upper - self.spread_bps_lower


@dataclass(frozen=True)
class ValuationResult:
    bond_id: str
    as_of_date: date
    point_clean_price: float
    point_dirty_price: float
    accrued_interest: float
    predicted_yield: float
    predicted_spread_bps: float
    benchmark_yield: float
    modified_duration: float
    epistemic_sigma_log_spread: float
    intervals: Dict[float, ConfidenceInterval] = field(default_factory=dict)
