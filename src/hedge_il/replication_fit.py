"""
Option structure fitting for IL protection replication.

Supports multiple hedge structures:
1. Strangle (OTM put + OTM call)
2. Put spread + Call spread (vertical spreads)
3. Multi-strike ladder (more strikes for better fit)

The goal is to find the structure that best replicates the IL target curve
within the corridor, with acceptable cost.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize, differential_evolution

from hedge_il.target_payout import TargetPayout


class StructureType(Enum):
    """Available hedge structure types."""
    STRANGLE = "strangle"
    SPREADS = "spreads"
    LADDER = "ladder"


# =============================================================================
# Option Structures
# =============================================================================

@dataclass
class OptionLeg:
    """Single option leg."""
    strike: float
    notional: float  # In BTC (positive = long, negative = short)
    option_type: str  # "put" or "call"

    def payoff(self, p_t: ArrayLike) -> np.ndarray:
        """Payoff at maturity."""
        p = np.asarray(p_t)
        if self.option_type == "put":
            intrinsic = np.maximum(self.strike - p, 0)
        else:  # call
            intrinsic = np.maximum(p - self.strike, 0)
        return self.notional * intrinsic


@dataclass
class HedgeStructure(ABC):
    """Base class for hedge structures."""

    @abstractmethod
    def payoff(self, p_t: ArrayLike) -> np.ndarray:
        """Total payoff at maturity (in USD)."""
        pass

    @abstractmethod
    def legs(self) -> list[OptionLeg]:
        """Return all option legs."""
        pass

    @abstractmethod
    def summary(self) -> dict:
        """Summary of structure parameters."""
        pass

    def payoff_btc(self, p_t: ArrayLike) -> np.ndarray:
        """Payoff in BTC terms."""
        p = np.asarray(p_t)
        return self.payoff(p) / p


@dataclass
class Strangle(HedgeStructure):
    """
    Strangle: Long OTM put + Long OTM call.

    Payoff = n_put * max(K_put - P, 0) + n_call * max(P - K_call, 0)
    """
    k_put: float
    k_call: float
    n_put: float  # Notional in BTC
    n_call: float

    def __post_init__(self) -> None:
        if self.k_put >= self.k_call:
            raise ValueError("Put strike must be below call strike")
        if self.n_put < 0 or self.n_call < 0:
            raise ValueError("Notionals must be non-negative")

    def payoff(self, p_t: ArrayLike) -> np.ndarray:
        p = np.asarray(p_t)
        put_payoff = self.n_put * np.maximum(self.k_put - p, 0)
        call_payoff = self.n_call * np.maximum(p - self.k_call, 0)
        return put_payoff + call_payoff

    def legs(self) -> list[OptionLeg]:
        return [
            OptionLeg(self.k_put, self.n_put, "put"),
            OptionLeg(self.k_call, self.n_call, "call"),
        ]

    def summary(self) -> dict:
        return {
            "type": "strangle",
            "put_strike": self.k_put,
            "call_strike": self.k_call,
            "put_notional": self.n_put,
            "call_notional": self.n_call,
            "total_notional": self.n_put + self.n_call,
        }


@dataclass
class VerticalSpreads(HedgeStructure):
    """
    Put spread + Call spread.

    Put spread: Long put at K1, Short put at K2 (K2 < K1)
    Call spread: Long call at K3, Short call at K4 (K3 < K4)

    This caps the payoff, reducing premium vs naked strangle.
    """
    # Put spread: long K_put_long, short K_put_short (K_put_short < K_put_long)
    k_put_long: float
    k_put_short: float
    n_put: float

    # Call spread: long K_call_long, short K_call_short (K_call_long < K_call_short)
    k_call_long: float
    k_call_short: float
    n_call: float

    def __post_init__(self) -> None:
        if self.k_put_short >= self.k_put_long:
            raise ValueError("Put spread: short strike must be below long strike")
        if self.k_call_long >= self.k_call_short:
            raise ValueError("Call spread: long strike must be below short strike")
        if self.k_put_long >= self.k_call_long:
            raise ValueError("Put spread must be below call spread")

    def payoff(self, p_t: ArrayLike) -> np.ndarray:
        p = np.asarray(p_t)

        # Put spread payoff (capped at K_put_long - K_put_short)
        put_long = np.maximum(self.k_put_long - p, 0)
        put_short = np.maximum(self.k_put_short - p, 0)
        put_spread = self.n_put * (put_long - put_short)

        # Call spread payoff (capped at K_call_short - K_call_long)
        call_long = np.maximum(p - self.k_call_long, 0)
        call_short = np.maximum(p - self.k_call_short, 0)
        call_spread = self.n_call * (call_long - call_short)

        return put_spread + call_spread

    def legs(self) -> list[OptionLeg]:
        return [
            OptionLeg(self.k_put_long, self.n_put, "put"),
            OptionLeg(self.k_put_short, -self.n_put, "put"),
            OptionLeg(self.k_call_long, self.n_call, "call"),
            OptionLeg(self.k_call_short, -self.n_call, "call"),
        ]

    def summary(self) -> dict:
        return {
            "type": "spreads",
            "put_spread": f"{self.k_put_long}/{self.k_put_short}",
            "call_spread": f"{self.k_call_long}/{self.k_call_short}",
            "put_notional": self.n_put,
            "call_notional": self.n_call,
            "put_max_payoff": (self.k_put_long - self.k_put_short) * self.n_put,
            "call_max_payoff": (self.k_call_short - self.k_call_long) * self.n_call,
        }


@dataclass
class StrikeLadder(HedgeStructure):
    """
    Multi-strike ladder for better curve fitting.

    Uses multiple strikes on each side for smoother replication.
    """
    legs_list: list[OptionLeg] = field(default_factory=list)

    def add_leg(self, strike: float, notional: float, option_type: str) -> None:
        """Add an option leg."""
        self.legs_list.append(OptionLeg(strike, notional, option_type))

    def payoff(self, p_t: ArrayLike) -> np.ndarray:
        p = np.asarray(p_t)
        total = np.zeros_like(p, dtype=float)
        for leg in self.legs_list:
            total += leg.payoff(p)
        return total

    def legs(self) -> list[OptionLeg]:
        return self.legs_list.copy()

    def summary(self) -> dict:
        puts = [l for l in self.legs_list if l.option_type == "put"]
        calls = [l for l in self.legs_list if l.option_type == "call"]
        return {
            "type": "ladder",
            "n_puts": len(puts),
            "n_calls": len(calls),
            "put_strikes": [l.strike for l in puts],
            "call_strikes": [l.strike for l in calls],
            "total_legs": len(self.legs_list),
        }


# =============================================================================
# Fitting Results
# =============================================================================

@dataclass
class FitResult:
    """Result of structure fitting."""
    structure: HedgeStructure
    mse: float
    mae: float
    max_error: float
    coverage_ratio: float  # How well target is covered in corridor
    prices: np.ndarray
    target_payoffs: np.ndarray
    structure_payoffs: np.ndarray

    def residuals(self) -> np.ndarray:
        """Residuals: structure - target."""
        return self.structure_payoffs - self.target_payoffs

    def summary(self) -> dict:
        return {
            **self.structure.summary(),
            "fit_mse": self.mse,
            "fit_mae": self.mae,
            "fit_max_error": self.max_error,
            "coverage_ratio": self.coverage_ratio,
        }


# =============================================================================
# Fitting Engine
# =============================================================================

class StructureFitter:
    """
    Fits option structures to target IL payoff.

    Minimizes weighted MSE within the corridor.

    Important: For BTC depositors, target payoffs are in BTC, so we need to
    use structure.payoff_btc() to match units.
    """

    def __init__(
        self,
        target: TargetPayout,
        n_points: int = 500,
    ) -> None:
        self.target = target
        self.n_points = n_points
        self.is_btc_depositor = target.depositor_type.value == "btc"

        # Price grid
        p0 = target.p0
        lower, upper = target.corridor_bounds()
        p_min = min(lower, p0 * 0.2) if lower > 0 else p0 * 0.2
        p_max = max(upper, p0 * 3.0) if upper < float("inf") else p0 * 3.0
        self.prices = np.geomspace(p_min, p_max, n_points)

        # Target payoffs (in depositor's currency: USD or BTC)
        self.target_payoffs = target.target(self.prices)

        # Weights: higher in corridor
        self.weights = np.where(target.in_corridor(self.prices), 1.0, 0.01)
        self.weights /= self.weights.sum()

    def _structure_payoff(self, structure: HedgeStructure) -> np.ndarray:
        """Get structure payoff in correct units (USD or BTC)."""
        if self.is_btc_depositor:
            return structure.payoff_btc(self.prices)
        return structure.payoff(self.prices)

    def _compute_metrics(self, structure: HedgeStructure) -> FitResult:
        """Compute fit metrics for a structure."""
        payoffs = self._structure_payoff(structure)
        residuals = payoffs - self.target_payoffs

        mse = float(np.mean(residuals**2))
        mae = float(np.mean(np.abs(residuals)))
        max_error = float(np.max(np.abs(residuals)))

        # Coverage in corridor
        in_corr = self.target.in_corridor(self.prices)
        if in_corr.any():
            target_in = self.target_payoffs[in_corr]
            struct_in = payoffs[in_corr]
            # Use small threshold instead of 1 for BTC-denominated amounts
            threshold = 0.0001 if self.is_btc_depositor else 1.0
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(target_in > threshold, struct_in / target_in, 1.0)
            coverage = float(np.mean(np.clip(ratio, 0, 2)))
        else:
            coverage = 1.0

        return FitResult(
            structure=structure,
            mse=mse,
            mae=mae,
            max_error=max_error,
            coverage_ratio=coverage,
            prices=self.prices,
            target_payoffs=self.target_payoffs,
            structure_payoffs=payoffs,
        )

    def fit_strangle(self) -> FitResult:
        """
        Fit a strangle to the target.

        Key insight: IL is a convex curve, strangle is piecewise linear.
        To match IL inside the corridor, strikes must be placed INSIDE the
        corridor (close to P0) so the strangle payoff overlaps with where
        IL exists. Otherwise strangle pays only outside corridor where IL=0.
        """
        p0 = self.target.p0
        lower, upper = self.target.corridor_bounds()
        v0 = self.target.il_engine.v0_usd

        def objective(params: np.ndarray) -> float:
            k_put, k_call, n_put, n_call = params
            if k_put >= k_call or n_put < 0 or n_call < 0:
                return 1e12
            try:
                strangle = Strangle(k_put, k_call, n_put, n_call)
                # Use correct units (BTC for BTC depositors)
                payoffs = self._structure_payoff(strangle)
                residuals = payoffs - self.target_payoffs
                return float(np.sum(self.weights * residuals**2))
            except ValueError:
                return 1e12

        # Initial guess: strikes INSIDE corridor, close to P0
        # Place strikes at ~10-15% from P0 so strangle pays where IL exists
        # IL curve is steepest near P0, so we want strikes relatively close
        k_put_init = p0 * 0.90   # 10% below P0
        k_call_init = p0 * 1.10  # 10% above P0

        # Estimate notionals from IL slope
        # At the corridor edge, IL ≈ coverage * raw_il
        # For 30% move: IL% ≈ 2.02%, so IL ≈ 0.0202 * V0
        # Strangle payoff at edge = n * (K - P_edge) or n * (P_edge - K)
        max_target = float(np.max(self.target_payoffs))

        # Better initial estimate: slope of IL curve at strike
        # d(IL)/dP at P = K is what we need to match
        # For now, use max_target / typical_move as proxy
        typical_move = p0 * 0.15  # 15% move
        n_init = max_target / typical_move if max_target > 0 else v0 / p0 * 0.1

        x0 = [k_put_init, k_call_init, n_init, n_init]

        # Bounds: allow strikes to move within corridor
        # Keep some distance from P0 to avoid degenerate solutions
        k_put_lower = max(lower * 0.8, p0 * 0.5) if lower > 0 else p0 * 0.5
        k_put_upper = p0 * 0.98
        k_call_lower = p0 * 1.02
        k_call_upper = min(upper * 1.2, p0 * 2.0) if upper < float("inf") else p0 * 2.0

        bounds = [
            (k_put_lower, k_put_upper),
            (k_call_lower, k_call_upper),
            (1e-8, v0 / p0 * 2),  # Small positive lower bound to avoid 0
            (1e-8, v0 / p0 * 2),
        ]

        # Use differential evolution for better global search
        result = differential_evolution(
            objective,
            bounds,
            seed=42,
            maxiter=200,
            tol=1e-6,
            workers=1,
        )
        k_put, k_call, n_put, n_call = result.x

        strangle = Strangle(k_put, k_call, n_put, n_call)
        return self._compute_metrics(strangle)

    def fit_spreads(self) -> FitResult:
        """
        Fit vertical spreads to the target.

        Put spread: Long put at K_long (higher), Short put at K_short (lower)
        Call spread: Long call at K_long (lower), Short call at K_short (higher)

        Spreads cap the payoff, which better matches the capped IL within corridor.
        """
        p0 = self.target.p0
        lower, upper = self.target.corridor_bounds()
        v0 = self.target.il_engine.v0_usd

        def objective(params: np.ndarray) -> float:
            k_ps, k_pl, k_cl, k_cs, n_put, n_call = params
            # Validate ordering
            if not (k_ps < k_pl < k_cl < k_cs):
                return 1e12
            if n_put < 0 or n_call < 0:
                return 1e12
            try:
                spreads = VerticalSpreads(k_pl, k_ps, n_put, k_cl, k_cs, n_call)
                # Use correct units (BTC for BTC depositors)
                payoffs = self._structure_payoff(spreads)
                residuals = payoffs - self.target_payoffs
                return float(np.sum(self.weights * residuals**2))
            except ValueError:
                return 1e12

        # Initial guess: place long strikes close to P0, short strikes at corridor edge
        # Put spread: long at 0.90*P0, short at corridor lower (or 0.70*P0)
        # Call spread: long at 1.10*P0, short at corridor upper (or 1.30*P0)
        k_put_long = p0 * 0.90
        k_put_short = lower if lower > 0 else p0 * 0.70
        k_call_long = p0 * 1.10
        k_call_short = upper if upper < float("inf") else p0 * 1.30

        max_target = float(np.max(self.target_payoffs))
        # Spread width determines max payout per notional
        put_spread_width = k_put_long - k_put_short
        call_spread_width = k_call_short - k_call_long
        avg_width = (put_spread_width + call_spread_width) / 2
        n_init = max_target / avg_width if max_target > 0 and avg_width > 0 else v0 / p0 * 0.1

        x0 = [k_put_short, k_put_long, k_call_long, k_call_short, n_init, n_init]

        # Bounds
        bounds = [
            (p0 * 0.3, p0 * 0.85),    # k_put_short
            (p0 * 0.5, p0 * 0.98),    # k_put_long
            (p0 * 1.02, p0 * 1.5),    # k_call_long
            (p0 * 1.15, p0 * 2.0),    # k_call_short
            (1e-8, v0 / p0 * 2),      # n_put
            (1e-8, v0 / p0 * 2),      # n_call
        ]

        # Use differential evolution for better global search
        result = differential_evolution(
            objective,
            bounds,
            seed=42,
            maxiter=200,
            tol=1e-6,
            workers=1,
        )
        k_ps, k_pl, k_cl, k_cs, n_put, n_call = result.x

        spreads = VerticalSpreads(k_pl, k_ps, n_put, k_cl, k_cs, n_call)
        return self._compute_metrics(spreads)

    def fit_best(self) -> FitResult:
        """Fit multiple structures and return the best one."""
        results = [
            self.fit_strangle(),
            self.fit_spreads(),
        ]
        return min(results, key=lambda r: r.mse)


# =============================================================================
# Convenience Functions
# =============================================================================

def fit_strangle(target: TargetPayout) -> FitResult:
    """Fit a strangle to target."""
    return StructureFitter(target).fit_strangle()


def fit_spreads(target: TargetPayout) -> FitResult:
    """Fit vertical spreads to target."""
    return StructureFitter(target).fit_spreads()


def fit_best_structure(target: TargetPayout) -> FitResult:
    """Find the best structure for target."""
    return StructureFitter(target).fit_best()


def analyze_fit(result: FitResult) -> dict:
    """Analyze fit quality."""
    residuals = result.residuals()
    return {
        "structure_type": result.structure.summary().get("type", "unknown"),
        "mse": result.mse,
        "mae": result.mae,
        "max_error": result.max_error,
        "coverage_ratio": result.coverage_ratio,
        "mean_residual": float(np.mean(residuals)),
        "std_residual": float(np.std(residuals)),
        "quality": "good" if result.mse < 1000 else "moderate" if result.mse < 10000 else "poor",
    }


# Legacy compatibility
StrangleParams = Strangle
ReplicationResult = FitResult
