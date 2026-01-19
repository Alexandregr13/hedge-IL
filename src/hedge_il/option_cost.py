"""
Option pricing and quote generation for IL protection products.

Calculates:
- Theoretical option prices (Black-Scholes)
- Market prices from Deribit orderbooks
- Final quotes with slippage buffer

Output: Premium as % of deposit for 3m/6m/12m products.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
from scipy.stats import norm

from hedge_il.target_payout import TargetPayout, create_target
from hedge_il.replication_fit import (
    HedgeStructure,
    FitResult,
    OptionLeg,
    fit_strangle,
    fit_spreads,
    fit_best_structure,
)


# =============================================================================
# Black-Scholes Pricing
# =============================================================================

def black_scholes(
    s: float,
    k: float,
    t: float,
    r: float,
    sigma: float,
    option_type: str,
) -> float:
    """
    Black-Scholes option price.

    Args:
        s: Spot price
        k: Strike price
        t: Time to expiry (years)
        r: Risk-free rate
        sigma: Volatility (annualized)
        option_type: "put" or "call"

    Returns:
        Option price in USD
    """
    if t <= 0:
        if option_type == "call":
            return max(s - k, 0)
        return max(k - s, 0)

    d1 = (np.log(s / k) + (r + 0.5 * sigma**2) * t) / (sigma * np.sqrt(t))
    d2 = d1 - sigma * np.sqrt(t)

    if option_type == "call":
        return float(s * norm.cdf(d1) - k * np.exp(-r * t) * norm.cdf(d2))
    else:
        return float(k * np.exp(-r * t) * norm.cdf(-d2) - s * norm.cdf(-d1))


def price_leg(
    leg: OptionLeg,
    spot: float,
    t_years: float,
    sigma: float,
    r: float = 0.0,
) -> float:
    """
    Price a single option leg.

    Returns cost in USD (positive for long, negative for short).
    """
    price_per_unit = black_scholes(spot, leg.strike, t_years, r, sigma, leg.option_type)
    # notional is in BTC, price is per 1 BTC
    # For USD-settled BTC options, option price is often quoted in BTC
    # Here we assume USD-settled: price_per_unit is in USD per 1 BTC notional
    return abs(leg.notional) * price_per_unit * np.sign(leg.notional)


def price_structure(
    structure: HedgeStructure,
    spot: float,
    t_years: float,
    sigma: float,
    r: float = 0.0,
) -> float:
    """
    Total cost to enter a hedge structure.

    For long positions: we pay ask
    For short positions: we receive bid

    Simplified: use mid price for theoretical calculation.
    """
    total = 0.0
    for leg in structure.legs():
        total += price_leg(leg, spot, t_years, sigma, r)
    return total


# =============================================================================
# Premium Calculation
# =============================================================================

@dataclass
class Premium:
    """Premium quote for an IL protection product."""
    deposit_amount: float
    currency: str  # "USD" or "BTC"
    maturity_days: int
    coverage_ratio: float
    corridor_pct: float | None

    # Structure details
    structure_type: str
    structure_summary: dict

    # Costs
    premium_usd: float
    premium_btc: float
    premium_pct: float  # As % of deposit (in depositor's currency)

    # Market assumptions
    spot_price: float
    implied_vol: float
    slippage_buffer: float

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "deposit": self.deposit_amount,
            "currency": self.currency,
            "maturity_days": self.maturity_days,
            "maturity_months": self.maturity_days / 30,
            "coverage_ratio": self.coverage_ratio,
            "corridor_pct": self.corridor_pct,
            "structure": self.structure_type,
            "premium_usd": self.premium_usd,
            "premium_btc": self.premium_btc,
            "premium_pct": self.premium_pct,
            "spot": self.spot_price,
            "iv": self.implied_vol,
            "slippage": self.slippage_buffer,
        }


def calculate_premium(
    target: TargetPayout,
    fit_result: FitResult,
    spot: float,
    sigma: float,
    slippage: float = 0.02,
) -> Premium:
    """
    Calculate premium for a fitted structure.

    Args:
        target: Target payout configuration
        fit_result: Fitted hedge structure
        spot: Current BTC price
        sigma: Implied volatility (annualized)
        slippage: Slippage buffer (e.g., 0.02 = 2%)

    Returns:
        Premium quote
    """
    t_years = target.maturity_days / 365.0
    structure = fit_result.structure

    # Price the structure
    raw_cost = price_structure(structure, spot, t_years, sigma)
    total_cost = raw_cost * (1 + slippage)  # Add slippage buffer

    # Convert to BTC
    cost_btc = total_cost / spot

    # Calculate as % of deposit
    if target.depositor_type.value == "usd":
        premium_pct = total_cost / target.deposit_amount * 100
    else:
        premium_pct = cost_btc / target.deposit_amount * 100

    # Corridor %
    corridor_pct = None
    if target.p_lower is not None and target.p_upper is not None:
        down_pct = (target.p0 - target.p_lower) / target.p0
        up_pct = (target.p_upper - target.p0) / target.p0
        corridor_pct = (down_pct + up_pct) / 2

    return Premium(
        deposit_amount=target.deposit_amount,
        currency=target.currency,
        maturity_days=target.maturity_days,
        coverage_ratio=target.coverage_ratio,
        corridor_pct=corridor_pct,
        structure_type=structure.summary().get("type", "unknown"),
        structure_summary=structure.summary(),
        premium_usd=total_cost,
        premium_btc=cost_btc,
        premium_pct=premium_pct,
        spot_price=spot,
        implied_vol=sigma,
        slippage_buffer=slippage,
    )


# =============================================================================
# Quote Function (Main API)
# =============================================================================

@dataclass
class QuoteTable:
    """Table of quotes for different maturities."""
    quotes: list[Premium]

    def to_list(self) -> list[dict]:
        """Convert to list of dicts."""
        return [q.to_dict() for q in self.quotes]

    def summary(self) -> str:
        """Pretty print summary."""
        lines = [
            f"{'Maturity':>10} {'Coverage':>10} {'Corridor':>10} {'Premium%':>10} {'Structure':>12}"
        ]
        lines.append("-" * 55)
        for q in self.quotes:
            corr = f"±{q.corridor_pct*100:.0f}%" if q.corridor_pct else "Full"
            lines.append(
                f"{q.maturity_days:>7}d "
                f"{q.coverage_ratio*100:>9.0f}% "
                f"{corr:>10} "
                f"{q.premium_pct:>9.2f}% "
                f"{q.structure_type:>12}"
            )
        return "\n".join(lines)


def quote(
    p0: float,
    deposit: float,
    currency: Literal["usd", "btc"] = "usd",
    maturities: Sequence[int] = (90, 180, 365),
    coverage_ratio: float = 1.0,
    corridor_pct: float | None = 0.3,
    sigma: float = 0.80,
    slippage: float = 0.02,
    structure: Literal["strangle", "spreads", "best"] = "strangle",
) -> QuoteTable:
    """
    Generate premium quotes for IL protection.

    This is the main entry point for pricing.

    Args:
        p0: Entry price (USD per BTC)
        deposit: Deposit amount (in specified currency)
        currency: "usd" or "btc"
        maturities: List of maturities in days (default: 90, 180, 365)
        coverage_ratio: 1.0 for 100%, 0.5 for 50%
        corridor_pct: Corridor as % of P0 (e.g., 0.3 = ±30%)
        sigma: Implied volatility (annualized)
        slippage: Slippage buffer
        structure: "strangle", "spreads", or "best"

    Returns:
        QuoteTable with premiums for each maturity

    Example:
        >>> quotes = quote(p0=50000, deposit=10000, maturities=[90, 180, 365])
        >>> print(quotes.summary())
    """
    quotes = []

    for mat in maturities:
        # Create target
        target = create_target(
            p0=p0,
            deposit=deposit,
            maturity_days=mat,
            currency=currency,
            coverage_ratio=coverage_ratio,
            corridor_pct=corridor_pct,
        )

        # Fit structure
        if structure == "strangle":
            fit = fit_strangle(target)
        elif structure == "spreads":
            fit = fit_spreads(target)
        else:
            fit = fit_best_structure(target)

        # Calculate premium
        premium = calculate_premium(target, fit, p0, sigma, slippage)
        quotes.append(premium)

    return QuoteTable(quotes=quotes)


def quote_matrix(
    p0: float,
    deposit: float,
    currency: Literal["usd", "btc"] = "usd",
    maturities: Sequence[int] = (90, 180, 365),
    coverage_ratios: Sequence[float] = (1.0, 0.5),
    corridor_pcts: Sequence[float | None] = (0.3, 0.5),
    sigma: float = 0.80,
    structure: Literal["strangle", "spreads", "best"] = "strangle",
) -> list[dict]:
    """
    Generate a matrix of quotes for different configurations.

    Returns list of dicts suitable for DataFrame creation.
    """
    results = []

    for mat in maturities:
        for cov in coverage_ratios:
            for corr in corridor_pcts:
                target = create_target(
                    p0=p0,
                    deposit=deposit,
                    maturity_days=mat,
                    currency=currency,
                    coverage_ratio=cov,
                    corridor_pct=corr,
                )

                if structure == "strangle":
                    fit = fit_strangle(target)
                elif structure == "spreads":
                    fit = fit_spreads(target)
                else:
                    fit = fit_best_structure(target)

                premium = calculate_premium(target, fit, p0, sigma)

                results.append({
                    "maturity_days": mat,
                    "maturity_months": mat / 30,
                    "coverage": cov,
                    "corridor_pct": corr,
                    "structure": structure,
                    "premium_pct": premium.premium_pct,
                    "premium_usd": premium.premium_usd,
                    "premium_btc": premium.premium_btc,
                    "fit_mse": fit.mse,
                    "fit_coverage": fit.coverage_ratio,
                })

    return results


# =============================================================================
# Deribit Market Pricing (for real quotes)
# =============================================================================

def quote_from_market(
    p0: float,
    deposit: float,
    expiry: str,
    currency: Literal["usd", "btc"] = "usd",
    coverage_ratio: float = 1.0,
    corridor_pct: float | None = 0.3,
    testnet: bool = False,
) -> Premium | None:
    """
    Get quote using real Deribit market prices.

    Args:
        expiry: Deribit expiry string (e.g., "28MAR25")
        testnet: Use testnet (for testing)

    Returns:
        Premium or None if instruments not found
    """
    from hedge_il.deribit_client import DeribitClient

    with DeribitClient(testnet=testnet) as client:
        # Get spot and instruments
        spot = client.get_index_price("BTC")
        instruments = client.get_instruments_by_expiry("BTC")

        if expiry not in instruments:
            return None

        # Calculate days to expiry
        inst = instruments[expiry][0]
        maturity_days = int(inst.days_to_expiry)

        if maturity_days <= 0:
            return None

        # Create target and fit
        target = create_target(
            p0=p0,
            deposit=deposit,
            maturity_days=maturity_days,
            currency=currency,
            coverage_ratio=coverage_ratio,
            corridor_pct=corridor_pct,
        )
        fit = fit_strangle(target)

        # Get market IV (use ATM option as proxy)
        strikes = [i.strike for i in instruments[expiry] if i.option_type == "call"]
        atm_strike = min(strikes, key=lambda k: abs(k - spot))
        atm_name = f"BTC-{expiry}-{int(atm_strike)}-C"

        try:
            ticker = client.get_ticker(atm_name)
            market_iv = ticker.mark_iv / 100  # Convert from 0-100 to decimal
        except Exception:
            market_iv = 0.80  # Fallback

        # Price with market IV
        return calculate_premium(target, fit, spot, market_iv)
