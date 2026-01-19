"""
Impermanent Loss (IL) calculation engine for constant-product AMM (Uniswap V2 style).

Supports two types of LP depositors:
- USD depositor: deposits USD, wants IL protection in USD terms
- BTC depositor: deposits BTC, wants IL protection in BTC terms

The pool is always 50/50 in value terms. When a depositor enters:
- USD depositor: half is swapped to BTC at entry
- BTC depositor: half is swapped to USD at entry

Key formulas for a 50/50 pool:
    LP_value(P) = V0 * sqrt(P / P0)  [in USD]
    HODL_value(P) = V0/2 * (1 + P/P0)  [in USD, for 50% BTC + 50% USD HODL]
    IL_loss(P) = HODL_value - LP_value  [always >= 0]

For BTC depositor perspective:
    - Initial deposit: D_btc BTC (worth V0 = D_btc * P0 USD)
    - HODL would be: D_btc BTC (unchanged)
    - LP position at P_T: worth V0 * sqrt(P_T/P0) USD = D_btc * P0 * sqrt(P_T/P0) / P_T BTC
    - IL in BTC = D_btc - LP_in_BTC
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike


class DepositorType(Enum):
    """Type of LP depositor."""
    USD = "usd"  # Deposited USD, wants protection in USD
    BTC = "btc"  # Deposited BTC, wants protection in BTC


@dataclass
class ILEngine:
    """
    Engine for computing Impermanent Loss metrics.

    The engine calculates IL from the perspective of the depositor:
    - USD depositor: IL measured in USD
    - BTC depositor: IL measured in BTC
    """

    p0: float  # Entry price (USD per BTC)
    deposit_amount: float  # Amount deposited (in depositor's currency)
    depositor_type: DepositorType = DepositorType.USD

    def __post_init__(self) -> None:
        if self.p0 <= 0:
            raise ValueError("Entry price p0 must be positive")
        if self.deposit_amount <= 0:
            raise ValueError("Deposit amount must be positive")

    @property
    def v0_usd(self) -> float:
        """Initial position value in USD."""
        if self.depositor_type == DepositorType.USD:
            return self.deposit_amount
        else:  # BTC depositor
            return self.deposit_amount * self.p0

    @property
    def deposit_btc(self) -> float:
        """Deposit amount in BTC."""
        if self.depositor_type == DepositorType.BTC:
            return self.deposit_amount
        else:
            return self.deposit_amount / self.p0

    def price_ratio(self, p: ArrayLike) -> np.ndarray:
        """Compute price ratio r = P / P0."""
        return np.asarray(p) / self.p0

    # =========================================================================
    # USD-denominated calculations
    # =========================================================================

    def lp_value_usd(self, p: ArrayLike) -> np.ndarray:
        """
        Value of LP position at price P, in USD.

        LP_value = V0 * sqrt(P / P0)
        """
        r = self.price_ratio(p)
        return self.v0_usd * np.sqrt(r)

    def hodl_value_usd(self, p: ArrayLike) -> np.ndarray:
        """
        Value of HODL position at price P, in USD.

        For USD depositor who converted half to BTC at entry:
            HODL_value = V0/2 * (1 + P/P0)

        For BTC depositor who would have kept all BTC:
            HODL_value = D_btc * P = V0 * (P/P0)
        """
        r = self.price_ratio(p)
        if self.depositor_type == DepositorType.USD:
            # USD depositor: held 50% USD + 50% BTC
            return (self.v0_usd / 2) * (1 + r)
        else:
            # BTC depositor: would have held 100% BTC
            return self.v0_usd * r

    def il_loss_usd(self, p: ArrayLike) -> np.ndarray:
        """
        Impermanent Loss in USD terms.

        IL = HODL_value - LP_value
        """
        return self.hodl_value_usd(p) - self.lp_value_usd(p)

    # =========================================================================
    # BTC-denominated calculations
    # =========================================================================

    def lp_value_btc(self, p: ArrayLike) -> np.ndarray:
        """
        Value of LP position at price P, in BTC.

        LP_value_BTC = LP_value_USD / P = V0 * sqrt(P/P0) / P
                     = V0 / (P0 * sqrt(P/P0)) = V0 / sqrt(P * P0)
        """
        p_arr = np.asarray(p)
        return self.v0_usd / np.sqrt(p_arr * self.p0)

    def hodl_value_btc(self, p: ArrayLike) -> np.ndarray:
        """
        Value of HODL position at price P, in BTC.

        For USD depositor: HODL_USD / P = V0/2 * (1 + P/P0) / P
        For BTC depositor: D_btc (unchanged, they kept BTC)
        """
        p_arr = np.asarray(p)
        r = self.price_ratio(p_arr)
        if self.depositor_type == DepositorType.USD:
            return (self.v0_usd / 2) * (1 + r) / p_arr
        else:
            # BTC depositor would have kept all BTC
            return np.full_like(p_arr, self.deposit_btc, dtype=float)

    def il_loss_btc(self, p: ArrayLike) -> np.ndarray:
        """
        Impermanent Loss in BTC terms.

        IL_BTC = HODL_BTC - LP_BTC
        """
        return self.hodl_value_btc(p) - self.lp_value_btc(p)

    # =========================================================================
    # Native currency (based on depositor type)
    # =========================================================================

    def il_loss(self, p: ArrayLike) -> np.ndarray:
        """
        IL loss in the depositor's native currency.

        USD depositor -> USD
        BTC depositor -> BTC
        """
        if self.depositor_type == DepositorType.USD:
            return self.il_loss_usd(p)
        else:
            return self.il_loss_btc(p)

    def il_loss_percent(self, p: ArrayLike) -> np.ndarray:
        """
        IL as percentage of HODL value.

        This is independent of depositor type for 50/50 entry.
        IL_pct = 1 - 2*sqrt(r) / (1 + r) for standard 50/50 entry

        For BTC depositor (100% BTC HODL):
        IL_pct = 1 - sqrt(r) / r = 1 - 1/sqrt(r)
        """
        r = self.price_ratio(p)
        if self.depositor_type == DepositorType.USD:
            # Standard 50/50 IL formula
            return 1 - 2 * np.sqrt(r) / (1 + r)
        else:
            # BTC depositor: HODL = 100% BTC
            # IL% = 1 - LP_BTC / HODL_BTC = 1 - sqrt(1/r)
            return 1 - np.sqrt(1 / r)

    # =========================================================================
    # Utility methods
    # =========================================================================

    def breakeven_prices(self) -> tuple[float | None, float | None]:
        """
        Find prices where IL equals a given threshold (default 0).

        For IL hedging, there's no breakeven (IL is always >= 0).
        Returns the prices where IL reaches certain thresholds instead.
        """
        # IL = 0 only at P = P0
        return None, None  # No breakeven, IL always positive away from P0

    def max_il_in_range(self, p_low: float, p_high: float) -> float:
        """
        Maximum IL within a price range.

        IL is maximized at the extremes of the range.
        """
        il_low = float(self.il_loss(p_low))
        il_high = float(self.il_loss(p_high))
        return max(il_low, il_high)

    def summary(self, prices: ArrayLike) -> dict:
        """Generate summary statistics for given prices."""
        prices = np.asarray(prices)
        il = self.il_loss(prices)
        il_pct = self.il_loss_percent(prices)

        return {
            "depositor_type": self.depositor_type.value,
            "deposit_amount": self.deposit_amount,
            "entry_price": self.p0,
            "v0_usd": self.v0_usd,
            "currency": "USD" if self.depositor_type == DepositorType.USD else "BTC",
            "il_mean": float(np.mean(il)),
            "il_max": float(np.max(il)),
            "il_pct_mean": float(np.mean(il_pct)) * 100,
            "il_pct_max": float(np.max(il_pct)) * 100,
        }


# =============================================================================
# Convenience functions
# =============================================================================

def create_il_engine(
    p0: float,
    deposit: float,
    currency: Literal["usd", "btc"] = "usd",
) -> ILEngine:
    """
    Create an IL engine.

    Args:
        p0: Entry price (USD per BTC)
        deposit: Deposit amount in the specified currency
        currency: "usd" or "btc"
    """
    depositor_type = DepositorType.USD if currency.lower() == "usd" else DepositorType.BTC
    return ILEngine(p0=p0, deposit_amount=deposit, depositor_type=depositor_type)


def il_loss_usd_depositor(p: ArrayLike, p0: float, deposit_usd: float) -> np.ndarray:
    """IL loss for USD depositor, in USD."""
    return ILEngine(p0, deposit_usd, DepositorType.USD).il_loss_usd(p)


def il_loss_btc_depositor(p: ArrayLike, p0: float, deposit_btc: float) -> np.ndarray:
    """IL loss for BTC depositor, in BTC."""
    return ILEngine(p0, deposit_btc, DepositorType.BTC).il_loss_btc(p)


# Legacy compatibility
def lp_value(p: ArrayLike, p0: float, v0: float) -> np.ndarray:
    """LP value at price P (USD)."""
    return ILEngine(p0, v0, DepositorType.USD).lp_value_usd(p)


def hodl_value(p: ArrayLike, p0: float, v0: float) -> np.ndarray:
    """HODL value at price P (USD, 50/50 HODL)."""
    return ILEngine(p0, v0, DepositorType.USD).hodl_value_usd(p)


def il_loss(p: ArrayLike, p0: float, v0: float) -> np.ndarray:
    """IL loss in USD (legacy)."""
    return ILEngine(p0, v0, DepositorType.USD).il_loss_usd(p)
