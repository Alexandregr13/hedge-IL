#!/usr/bin/env python3
"""
Demo: IL Protection Product Pricing

Shows the complete workflow:
1. Configure protection parameters
2. Generate premium quotes for 3m/6m/12m
3. Show hedge structure details
4. Generate client report
"""

import sys
sys.path.insert(0, "src")

from hedge_il import (
    create_target,
    quote,
    quote_matrix,
    fit_strangle,
    fit_spreads,
    Backtester,
    quick_report,
)


def demo_basic_quotes():
    """Show basic quote generation."""
    print("=" * 70)
    print("1. BASIC PREMIUM QUOTES")
    print("=" * 70)

    # USD depositor, $10,000 deposit, BTC at $50,000
    quotes = quote(
        p0=50000,
        deposit=10000,
        currency="usd",
        maturities=[90, 180, 365],
        coverage_ratio=1.0,  # 100% coverage
        corridor_pct=0.3,    # ±30% corridor
        sigma=0.80,          # 80% implied vol
    )

    print("\nUSD Depositor - $10,000 deposit at BTC=$50,000")
    print("100% coverage, ±30% corridor, 80% IV\n")
    print(quotes.summary())


def demo_quote_matrix():
    """Show full quote matrix."""
    print("\n" + "=" * 70)
    print("2. QUOTE MATRIX (All Configurations)")
    print("=" * 70)

    matrix = quote_matrix(
        p0=50000,
        deposit=10000,
        maturities=[90, 180, 365],
        coverage_ratios=[1.0, 0.5],
        corridor_pcts=[0.3, 0.5],
        sigma=0.80,
    )

    print(f"\n{'Maturity':>8} {'Coverage':>10} {'Corridor':>10} {'Premium%':>12} {'Fit MSE':>10}")
    print("-" * 55)
    for q in matrix:
        corr = f"±{q['corridor_pct']*100:.0f}%" if q['corridor_pct'] else "Full"
        print(
            f"{q['maturity_days']:>5}d "
            f"{q['coverage']*100:>9.0f}% "
            f"{corr:>10} "
            f"{q['premium_pct']:>11.2f}% "
            f"{q['fit_mse']:>9.0f}"
        )


def demo_btc_depositor():
    """Show quotes for BTC depositor."""
    print("\n" + "=" * 70)
    print("3. BTC DEPOSITOR QUOTES")
    print("=" * 70)

    # BTC depositor, 0.2 BTC deposit
    quotes = quote(
        p0=50000,
        deposit=0.2,
        currency="btc",
        maturities=[90, 180, 365],
        coverage_ratio=1.0,
        corridor_pct=0.3,
        sigma=0.80,
    )

    print("\nBTC Depositor - 0.2 BTC deposit (=$10,000 at entry)")
    print("100% coverage, ±30% corridor\n")
    print(quotes.summary())

    # Show in BTC terms
    print("\nPremium in BTC:")
    for q in quotes.quotes:
        print(f"  {q.maturity_days}d: {q.premium_btc:.6f} BTC ({q.premium_pct:.2f}%)")


def demo_hedge_structure():
    """Show detailed hedge structure."""
    print("\n" + "=" * 70)
    print("4. HEDGE STRUCTURE DETAILS")
    print("=" * 70)

    # Create target and fit structures
    target = create_target(
        p0=50000,
        deposit=10000,
        maturity_days=90,
        currency="usd",
        coverage_ratio=1.0,
        corridor_pct=0.3,
    )

    print("\nTarget configuration:")
    for k, v in target.summary().items():
        print(f"  {k}: {v}")

    # Fit strangle
    print("\n--- Strangle Fit ---")
    strangle_fit = fit_strangle(target)
    for k, v in strangle_fit.summary().items():
        if isinstance(v, float):
            print(f"  {k}: {v:,.2f}")
        else:
            print(f"  {k}: {v}")

    # Fit spreads
    print("\n--- Vertical Spreads Fit ---")
    spreads_fit = fit_spreads(target)
    for k, v in spreads_fit.summary().items():
        if isinstance(v, float):
            print(f"  {k}: {v:,.2f}")
        else:
            print(f"  {k}: {v}")

    # Compare
    print("\nStructure comparison:")
    print(f"  Strangle MSE: {strangle_fit.mse:,.2f}")
    print(f"  Spreads MSE: {spreads_fit.mse:,.2f}")
    winner = "Strangle" if strangle_fit.mse < spreads_fit.mse else "Spreads"
    print(f"  Better fit: {winner}")


def demo_backtest():
    """Show backtest results."""
    print("\n" + "=" * 70)
    print("5. BACKTEST RESULTS")
    print("=" * 70)

    bt = Backtester(
        p0=50000,
        deposit=10000,
        maturity_days=90,
        currency="usd",
        coverage_ratio=1.0,
        corridor_pct=0.3,
    )

    result = bt.run(n_paths=10000, sigma=0.80)
    summary = result.summary()

    print(f"\nMonte Carlo: {summary['n_paths']:,} paths, 80% vol")
    print(f"\nCoverage:")
    print(f"  Premium: {summary['premium_pct']:.2f}% of deposit")
    print(f"  Mean coverage: {summary['mean_coverage_pct']:.1f}%")
    print(f"  Paths in corridor: {summary['pct_in_corridor']:.1f}%")

    print(f"\nResiduals (hedge - target) in corridor:")
    print(f"  Mean: ${summary['mean_residual']:,.2f}")
    print(f"  5th percentile: ${summary['q05_residual']:,.2f}")
    print(f"  95th percentile: ${summary['q95_residual']:,.2f}")

    print(f"\nNet loss after hedge:")
    print(f"  Mean: ${summary['mean_net_loss']:,.2f}")
    print(f"  95th percentile: ${summary['q95_net_loss']:,.2f}")


def demo_report():
    """Generate sample report."""
    print("\n" + "=" * 70)
    print("6. CLIENT REPORT (excerpt)")
    print("=" * 70)

    report = quick_report(p0=50000, deposit=10000, currency="usd", sigma=0.80)

    # Print first 80 lines
    lines = report.split("\n")[:80]
    print("\n" + "\n".join(lines))
    print("\n... [report continues] ...")


def main():
    print("\n" + "=" * 70)
    print("  HEDGE-IL: Impermanent Loss Protection Product Demo")
    print("=" * 70)

    demo_basic_quotes()
    demo_quote_matrix()
    demo_btc_depositor()
    demo_hedge_structure()
    demo_backtest()
    demo_report()

    print("\n" + "=" * 70)
    print("  Demo complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
