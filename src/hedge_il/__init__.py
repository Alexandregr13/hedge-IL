"""
Hedge-IL: Impermanent Loss protection product pricing.

Main API:
    quote() - Generate premium quotes for IL protection
    create_target() - Configure protection parameters
    fit_strangle() - Fit strangle hedge to target
"""

from hedge_il.il_engine import (
    ILEngine,
    DepositorType,
    create_il_engine,
    il_loss_usd_depositor,
    il_loss_btc_depositor,
)
from hedge_il.target_payout import (
    TargetPayout,
    create_target,
    create_target_quantile,
)
from hedge_il.replication_fit import (
    Strangle,
    VerticalSpreads,
    FitResult,
    fit_strangle,
    fit_spreads,
    fit_best_structure,
)
from hedge_il.option_cost import (
    quote,
    quote_matrix,
    Premium,
    QuoteTable,
)
from hedge_il.backtest import (
    Backtester,
    BacktestResult,
    quick_backtest,
)
from hedge_il.report import (
    ReportConfig,
    generate_report,
    quick_report,
)
from hedge_il.deribit_trader import (
    DeribitTrader,
    execute_il_hedge,
    OrderResult,
    Position,
    AccountSummary,
)

__all__ = [
    # IL Engine
    "ILEngine",
    "DepositorType",
    "create_il_engine",
    "il_loss_usd_depositor",
    "il_loss_btc_depositor",
    # Target
    "TargetPayout",
    "create_target",
    "create_target_quantile",
    # Structures
    "Strangle",
    "VerticalSpreads",
    "FitResult",
    "fit_strangle",
    "fit_spreads",
    "fit_best_structure",
    # Pricing
    "quote",
    "quote_matrix",
    "Premium",
    "QuoteTable",
    # Backtest
    "Backtester",
    "BacktestResult",
    "quick_backtest",
    # Report
    "ReportConfig",
    "generate_report",
    "quick_report",
    # Trading
    "DeribitTrader",
    "execute_il_hedge",
    "OrderResult",
    "Position",
    "AccountSummary",
]

__version__ = "0.2.0"
