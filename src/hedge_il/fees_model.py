"""
Fee models for LP positions.

Models estimate trading fees earned by LP positions over time.
These fees offset Impermanent Loss, so the net loss to hedge is: IL - Fees.

MVP: Simple linear APY model: fees = V0 * apy * (T/365)
Future: Volume/volatility-based models calibrated to historical data.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike


class FeesModel(Protocol):
    """Protocol for fee models."""

    def fees(self, t_days: ArrayLike, v0: float) -> np.ndarray:
        """
        Calculate accumulated fees.

        Args:
            t_days: Time in days (can be array)
            v0: Initial position value in USD

        Returns:
            Accumulated fees in USD
        """
        ...


@dataclass
class LinearFeesModel:
    """
    Simple linear fee model based on fixed APY.

    fees(T) = V0 * apy * (T / 365)

    Assumptions:
    - Constant APY over the period
    - Fees compound linearly (good approximation for short periods)
    """

    apy: float  # Annual percentage yield (e.g., 0.20 for 20%)

    def __post_init__(self) -> None:
        if self.apy < 0:
            raise ValueError("APY must be non-negative")

    def fees(self, t_days: ArrayLike, v0: float) -> np.ndarray:
        """Calculate fees earned over t_days."""
        t = np.asarray(t_days)
        return v0 * self.apy * (t / 365.0)

    def daily_rate(self) -> float:
        """Daily fee rate."""
        return self.apy / 365.0


@dataclass
class PiecewiseFeesModel:
    """
    Piecewise linear fee model with different APY per period.

    Useful when APY varies significantly (e.g., higher in volatile periods).

    Example:
        breakpoints = [0, 30, 90, 365]  # days
        apys = [0.50, 0.30, 0.20]  # APY for each segment
    """

    breakpoints: list[float]  # Days (must start with 0)
    apys: list[float]  # APY for each segment (len = len(breakpoints) - 1)

    def __post_init__(self) -> None:
        if len(self.breakpoints) < 2:
            raise ValueError("Need at least 2 breakpoints")
        if self.breakpoints[0] != 0:
            raise ValueError("First breakpoint must be 0")
        if len(self.apys) != len(self.breakpoints) - 1:
            raise ValueError("apys length must be breakpoints length - 1")
        if not all(b1 < b2 for b1, b2 in zip(self.breakpoints, self.breakpoints[1:])):
            raise ValueError("Breakpoints must be strictly increasing")
        if any(a < 0 for a in self.apys):
            raise ValueError("All APYs must be non-negative")

    def fees(self, t_days: ArrayLike, v0: float) -> np.ndarray:
        """Calculate fees with piecewise APY."""
        t = np.asarray(t_days)
        result = np.zeros_like(t, dtype=float)

        for i, (t_start, t_end, apy) in enumerate(
            zip(self.breakpoints[:-1], self.breakpoints[1:], self.apys)
        ):
            # Time spent in this segment
            time_in_segment = np.clip(t - t_start, 0, t_end - t_start)
            result += v0 * apy * (time_in_segment / 365.0)

        # For times beyond last breakpoint, use last APY
        if len(self.breakpoints) > 1:
            last_bp = self.breakpoints[-1]
            last_apy = self.apys[-1]
            beyond = np.maximum(t - last_bp, 0)
            result += v0 * last_apy * (beyond / 365.0)

        return result


@dataclass
class VolatilityAdjustedFeesModel:
    """
    Fee model adjusted for volatility.

    Higher volatility typically means higher trading volume and thus higher fees.
    fees(T, sigma) = V0 * base_apy * (sigma / base_sigma) * (T / 365)

    This is a simplified model; real fee estimation would require
    volume data and more sophisticated modeling.
    """

    base_apy: float  # APY at base volatility
    base_sigma: float  # Base annualized volatility (e.g., 0.80 for 80%)
    min_multiplier: float = 0.5
    max_multiplier: float = 3.0

    def fees(
        self, t_days: ArrayLike, v0: float, sigma: float | None = None
    ) -> np.ndarray:
        """Calculate volatility-adjusted fees."""
        if sigma is None:
            sigma = self.base_sigma

        multiplier = np.clip(
            sigma / self.base_sigma, self.min_multiplier, self.max_multiplier
        )
        effective_apy = self.base_apy * multiplier

        t = np.asarray(t_days)
        return v0 * effective_apy * (t / 365.0)


def simple_fees(t_days: ArrayLike, v0: float, apy: float) -> np.ndarray:
    """Functional interface for simple linear fees."""
    return LinearFeesModel(apy).fees(t_days, v0)
