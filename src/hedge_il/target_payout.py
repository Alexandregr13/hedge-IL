"""
Target payout definition for IL protection products.

Defines the payout profile that options should replicate at maturity.
The target is the IL loss (no fees offset), optionally:
- Scaled by a coverage ratio (50% or 100%)
- Truncated to a corridor (price range where protection is active)

This is what the protection product pays out to the LP at maturity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from hedge_il.il_engine import ILEngine, DepositorType


@dataclass
class TargetPayout:
    """
    Target payout for IL protection at maturity.

    target(P_T) = coverage_ratio * IL(P_T)  if P_lower <= P_T <= P_upper
                = 0                          otherwise (outside corridor)

    The corridor allows focusing protection on a likely price range,
    reducing premium by not covering extreme scenarios.
    """

    il_engine: ILEngine
    maturity_days: int
    coverage_ratio: float = 1.0  # 1.0 = 100%, 0.5 = 50%
    p_lower: float | None = None  # Lower corridor bound (None = 0)
    p_upper: float | None = None  # Upper corridor bound (None = inf)

    def __post_init__(self) -> None:
        if self.maturity_days <= 0:
            raise ValueError("Maturity must be positive")
        if not 0 < self.coverage_ratio <= 1.0:
            raise ValueError("Coverage ratio must be in (0, 1]")
        if self.p_lower is not None and self.p_upper is not None:
            if self.p_lower >= self.p_upper:
                raise ValueError("p_lower must be less than p_upper")

    @property
    def p0(self) -> float:
        """Entry price."""
        return self.il_engine.p0

    @property
    def deposit_amount(self) -> float:
        """Deposit amount."""
        return self.il_engine.deposit_amount

    @property
    def depositor_type(self) -> DepositorType:
        """Depositor type."""
        return self.il_engine.depositor_type

    @property
    def currency(self) -> str:
        """Currency of the target payout."""
        return "USD" if self.depositor_type == DepositorType.USD else "BTC"

    @property
    def maturity_years(self) -> float:
        """Maturity in years."""
        return self.maturity_days / 365.0

    def raw_il(self, p_t: ArrayLike) -> np.ndarray:
        """
        Raw IL at maturity prices (in depositor's currency).

        No scaling, no corridor truncation.
        """
        return self.il_engine.il_loss(p_t)

    def in_corridor(self, p_t: ArrayLike) -> np.ndarray:
        """Check if prices are within corridor."""
        p = np.asarray(p_t)
        mask = np.ones_like(p, dtype=bool)
        if self.p_lower is not None:
            mask &= p >= self.p_lower
        if self.p_upper is not None:
            mask &= p <= self.p_upper
        return mask

    def target(self, p_t: ArrayLike) -> np.ndarray:
        """
        Target payout to replicate (in depositor's currency).

        target(P_T) = coverage_ratio * max(IL(P_T), 0) within corridor, else 0

        Note: We only protect against positive IL (losses vs HODL).
        For BTC depositors, IL can be negative when price goes down
        (LP gains vs HODL), but we don't pay for gains.
        """
        p = np.asarray(p_t)
        il = self.raw_il(p)

        # Protection only pays for positive IL (losses)
        il = np.maximum(il, 0.0)

        # Apply coverage ratio
        payout = self.coverage_ratio * il

        # Apply corridor mask
        if self.p_lower is not None or self.p_upper is not None:
            payout = np.where(self.in_corridor(p), payout, 0.0)

        return payout

    def corridor_bounds(self) -> tuple[float, float]:
        """Get corridor bounds (with defaults)."""
        lower = self.p_lower if self.p_lower is not None else 0.0
        upper = self.p_upper if self.p_upper is not None else float("inf")
        return lower, upper

    def corridor_width_pct(self) -> float | None:
        """Corridor width as percentage of P0 (if both bounds set)."""
        if self.p_lower is None or self.p_upper is None:
            return None
        return (self.p_upper - self.p_lower) / self.p0 * 100

    def max_payout(self) -> float:
        """Maximum possible payout (at corridor extremes)."""
        lower, upper = self.corridor_bounds()
        # IL is maximized at extremes
        p_check = []
        if lower > 0:
            p_check.append(lower)
        if upper < float("inf"):
            p_check.append(upper)
        if not p_check:
            # No corridor, check at 2x and 0.5x
            p_check = [self.p0 * 0.5, self.p0 * 2.0]

        return float(np.max(self.target(np.array(p_check))))

    def summary(self) -> dict:
        """Summary of target configuration."""
        lower, upper = self.corridor_bounds()
        return {
            "depositor_type": self.depositor_type.value,
            "deposit_amount": self.deposit_amount,
            "currency": self.currency,
            "entry_price": self.p0,
            "maturity_days": self.maturity_days,
            "coverage_ratio": self.coverage_ratio,
            "corridor_lower": lower,
            "corridor_upper": upper,
            "corridor_width_pct": self.corridor_width_pct(),
            "max_payout": self.max_payout(),
        }


def create_target(
    p0: float,
    deposit: float,
    maturity_days: int,
    currency: Literal["usd", "btc"] = "usd",
    coverage_ratio: float = 1.0,
    corridor_pct: float | None = None,
    corridor_bounds: tuple[float, float] | None = None,
) -> TargetPayout:
    """
    Create a target payout for IL protection.

    Args:
        p0: Entry price (USD per BTC)
        deposit: Deposit amount (in specified currency)
        maturity_days: Days to maturity
        currency: "usd" or "btc" (depositor's currency)
        coverage_ratio: 1.0 for 100% coverage, 0.5 for 50%
        corridor_pct: If set, corridor is [p0*(1-pct), p0*(1+pct)]
                     e.g., 0.3 means +/- 30% corridor
        corridor_bounds: Explicit (lower, upper) bounds, overrides corridor_pct

    Returns:
        TargetPayout configured for the protection product
    """
    from hedge_il.il_engine import create_il_engine

    il_engine = create_il_engine(p0, deposit, currency)

    # Determine corridor bounds
    p_lower = p_upper = None
    if corridor_bounds is not None:
        p_lower, p_upper = corridor_bounds
    elif corridor_pct is not None:
        if corridor_pct <= 0 or corridor_pct >= 1:
            raise ValueError("corridor_pct must be in (0, 1)")
        p_lower = p0 * (1 - corridor_pct)
        p_upper = p0 * (1 + corridor_pct)

    return TargetPayout(
        il_engine=il_engine,
        maturity_days=maturity_days,
        coverage_ratio=coverage_ratio,
        p_lower=p_lower,
        p_upper=p_upper,
    )


def create_target_symmetric(
    p0: float,
    deposit: float,
    maturity_days: int,
    currency: Literal["usd", "btc"] = "usd",
    coverage_ratio: float = 1.0,
    down_pct: float = 0.3,
    up_pct: float = 0.3,
) -> TargetPayout:
    """
    Create target with asymmetric corridor.

    Args:
        down_pct: How far down from P0 (0.3 = -30%)
        up_pct: How far up from P0 (0.3 = +30%)
    """
    from hedge_il.il_engine import create_il_engine

    il_engine = create_il_engine(p0, deposit, currency)

    p_lower = p0 * (1 - down_pct)
    p_upper = p0 * (1 + up_pct)

    return TargetPayout(
        il_engine=il_engine,
        maturity_days=maturity_days,
        coverage_ratio=coverage_ratio,
        p_lower=p_lower,
        p_upper=p_upper,
    )


def create_target_quantile(
    p0: float,
    deposit: float,
    maturity_days: int,
    currency: Literal["usd", "btc"] = "usd",
    coverage_ratio: float = 1.0,
    sigma: float = 0.80,
    confidence: float = 0.90,
) -> TargetPayout:
    """
    Create target with corridor based on expected price distribution.

    Uses lognormal assumption to set corridor at given confidence level.

    Args:
        sigma: Annualized volatility
        confidence: Confidence level (0.90 = 90% of prices expected in corridor)
    """
    from scipy.stats import norm
    from hedge_il.il_engine import create_il_engine

    il_engine = create_il_engine(p0, deposit, currency)

    # For lognormal, find quantiles
    t = maturity_days / 365.0
    vol_t = sigma * np.sqrt(t)

    # Two-tailed: 90% CI means 5% in each tail
    alpha = (1 - confidence) / 2
    z = norm.ppf(1 - alpha)

    # Price bounds (assuming zero drift for simplicity)
    p_lower = p0 * np.exp(-z * vol_t)
    p_upper = p0 * np.exp(z * vol_t)

    return TargetPayout(
        il_engine=il_engine,
        maturity_days=maturity_days,
        coverage_ratio=coverage_ratio,
        p_lower=p_lower,
        p_upper=p_upper,
    )
