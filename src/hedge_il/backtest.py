"""
Backtesting framework for IL protection products.

Tests hedge effectiveness using:
- Monte Carlo simulated paths (GBM)
- Historical price data

Key metrics:
- Coverage ratio: % of IL covered by hedge
- Residual distribution: hedged P&L
- Premium efficiency
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike

from hedge_il.target_payout import TargetPayout, create_target
from hedge_il.replication_fit import FitResult, fit_strangle, fit_best_structure
from hedge_il.option_cost import calculate_premium


@dataclass
class PathResult:
    """Result for a single price path."""
    p0: float
    p_t: float
    il_loss: float  # Raw IL (depositor's currency)
    target_payout: float  # What protection should pay
    hedge_payout: float  # What hedge actually pays
    residual: float  # hedge - target
    in_corridor: bool

    @property
    def coverage_pct(self) -> float:
        """% of target covered."""
        if self.target_payout == 0:
            return 100.0 if self.hedge_payout >= 0 else 0.0
        return min(self.hedge_payout / self.target_payout * 100, 200)

    @property
    def net_loss(self) -> float:
        """Net IL after hedge payout."""
        return self.il_loss - self.hedge_payout


@dataclass
class BacktestResult:
    """Aggregate backtest results."""
    path_results: list[PathResult]
    fit: FitResult
    premium_usd: float
    premium_pct: float
    p0: float
    deposit: float
    currency: str
    maturity_days: int
    corridor_pct: float | None
    coverage_ratio: float

    @property
    def n_paths(self) -> int:
        return len(self.path_results)

    @property
    def residuals(self) -> np.ndarray:
        return np.array([r.residual for r in self.path_results])

    @property
    def net_losses(self) -> np.ndarray:
        return np.array([r.net_loss for r in self.path_results])

    @property
    def coverage_pcts(self) -> np.ndarray:
        return np.array([r.coverage_pct for r in self.path_results])

    def summary(self) -> dict:
        """Summary statistics."""
        residuals = self.residuals
        net_losses = self.net_losses
        in_corridor = np.array([r.in_corridor for r in self.path_results])

        corridor_residuals = residuals[in_corridor] if in_corridor.any() else residuals

        return {
            "n_paths": self.n_paths,
            "maturity_days": self.maturity_days,
            "currency": self.currency,
            "corridor_pct": self.corridor_pct,
            "coverage_ratio": self.coverage_ratio,
            "premium_pct": self.premium_pct,

            # Coverage
            "mean_coverage_pct": float(np.mean(self.coverage_pcts)),
            "pct_in_corridor": float(in_corridor.mean() * 100),

            # Residuals (in corridor)
            "mean_residual": float(np.mean(corridor_residuals)),
            "std_residual": float(np.std(corridor_residuals)),
            "q05_residual": float(np.percentile(corridor_residuals, 5)),
            "q95_residual": float(np.percentile(corridor_residuals, 95)),

            # Net loss
            "mean_net_loss": float(np.mean(net_losses)),
            "q95_net_loss": float(np.percentile(net_losses, 95)),
            "max_net_loss": float(np.max(net_losses)),

            # Fit quality
            "fit_mse": self.fit.mse,
            "fit_coverage": self.fit.coverage_ratio,
        }


def generate_gbm_prices(
    p0: float,
    t_years: float,
    mu: float,
    sigma: float,
    n_paths: int,
    seed: int | None = None,
) -> np.ndarray:
    """Generate terminal prices using GBM."""
    if seed is not None:
        np.random.seed(seed)

    z = np.random.standard_normal(n_paths)
    log_return = (mu - 0.5 * sigma**2) * t_years + sigma * np.sqrt(t_years) * z
    return p0 * np.exp(log_return)


class Backtester:
    """
    Backtester for IL protection products.

    Example:
        bt = Backtester(p0=50000, deposit=10000, maturity_days=90)
        result = bt.run(n_paths=10000)
        print(result.summary())
    """

    def __init__(
        self,
        p0: float,
        deposit: float,
        maturity_days: int,
        currency: str = "usd",
        coverage_ratio: float = 1.0,
        corridor_pct: float | None = 0.3,
    ) -> None:
        self.p0 = p0
        self.deposit = deposit
        self.maturity_days = maturity_days
        self.currency = currency
        self.coverage_ratio = coverage_ratio
        self.corridor_pct = corridor_pct

        self.target = create_target(
            p0=p0,
            deposit=deposit,
            maturity_days=maturity_days,
            currency=currency,
            coverage_ratio=coverage_ratio,
            corridor_pct=corridor_pct,
        )

        self._fit: FitResult | None = None

    def fit(self, method: str = "strangle") -> FitResult:
        """Fit hedge structure."""
        if method == "strangle":
            self._fit = fit_strangle(self.target)
        else:
            self._fit = fit_best_structure(self.target)
        return self._fit

    def run(
        self,
        n_paths: int = 10000,
        sigma: float = 0.80,
        mu: float = 0.0,
        seed: int | None = 42,
    ) -> BacktestResult:
        """Run Monte Carlo backtest."""
        if self._fit is None:
            self.fit()

        t_years = self.maturity_days / 365.0

        # Generate prices
        prices = generate_gbm_prices(self.p0, t_years, mu, sigma, n_paths, seed)

        # Evaluate each path
        results = []
        for p_t in prices:
            il = float(self.target.raw_il(p_t))
            target_pay = float(self.target.target(p_t))
            hedge_pay = float(self._fit.structure.payoff(p_t))
            in_corr = bool(self.target.in_corridor(p_t))

            results.append(PathResult(
                p0=self.p0,
                p_t=p_t,
                il_loss=il,
                target_payout=target_pay,
                hedge_payout=hedge_pay,
                residual=hedge_pay - target_pay,
                in_corridor=in_corr,
            ))

        # Calculate premium
        premium = calculate_premium(self.target, self._fit, self.p0, sigma)

        return BacktestResult(
            path_results=results,
            fit=self._fit,
            premium_usd=premium.premium_usd,
            premium_pct=premium.premium_pct,
            p0=self.p0,
            deposit=self.deposit,
            currency=self.currency,
            maturity_days=self.maturity_days,
            corridor_pct=self.corridor_pct,
            coverage_ratio=self.coverage_ratio,
        )


def quick_backtest(
    p0: float,
    deposit: float,
    maturity_days: int,
    currency: str = "usd",
    coverage_ratio: float = 1.0,
    corridor_pct: float | None = 0.3,
    n_paths: int = 10000,
    sigma: float = 0.80,
) -> dict:
    """Quick backtest returning summary dict."""
    bt = Backtester(
        p0=p0,
        deposit=deposit,
        maturity_days=maturity_days,
        currency=currency,
        coverage_ratio=coverage_ratio,
        corridor_pct=corridor_pct,
    )
    result = bt.run(n_paths=n_paths, sigma=sigma)
    return result.summary()
