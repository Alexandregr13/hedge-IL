#!/usr/bin/env python3
"""
Demonstration and analysis script for IL hedging.

This script:
1. Shows basic IL calculations
2. Demonstrates strangle fitting
3. Runs backtests
4. Analyzes hedge quality
5. Provides critical analysis of the methodology
"""

import numpy as np
import matplotlib.pyplot as plt

from hedge_il import (
    ILEngine,
    create_target,
    fit_strangle,
    Backtester,
    quick_backtest,
    estimate_hedge_cost,
)
from hedge_il.replication_fit import analyze_replication_quality
from hedge_il.backtest import compare_corridors, compare_maturities


def demo_il_basics():
    """Demonstrate basic IL calculations."""
    print("=" * 60)
    print("1. IMPERMANENT LOSS BASICS")
    print("=" * 60)

    p0 = 50000  # Entry price
    v0 = 10000  # Position value USD

    engine = ILEngine(p0=p0, v0=v0)

    # Show IL at various price levels
    print(f"\nInitial position: ${v0:,.0f} at BTC = ${p0:,.0f}")
    print("\nPrice scenarios:")
    print("-" * 50)
    print(f"{'Price':>12} {'LP Value':>12} {'HODL Value':>12} {'IL%':>8} {'IL $':>10}")
    print("-" * 50)

    for mult in [0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0]:
        p = p0 * mult
        lp = engine.lp_value(p)
        hodl = engine.hodl_value(p)
        il_pct = engine.il_loss_percent(p) * 100
        il_usd = engine.il_loss_usd(p)
        print(f"${p:>10,.0f} ${lp:>10,.0f} ${hodl:>10,.0f} {il_pct:>7.2f}% ${il_usd:>8,.0f}")

    print("\nKey insight: IL is symmetric for p vs 1/p (50% drop ≈ 100% gain)")
    print(f"  - At 2x price: IL = {engine.il_loss_percent(p0 * 2) * 100:.2f}%")
    print(f"  - At 0.5x price: IL = {engine.il_loss_percent(p0 * 0.5) * 100:.2f}%")


def demo_target_and_fit():
    """Demonstrate target definition and strangle fitting."""
    print("\n" + "=" * 60)
    print("2. TARGET PAYOUT AND STRANGLE FIT")
    print("=" * 60)

    p0 = 50000
    v0 = 10000
    maturity_days = 90
    apy = 0.05  # 5% APY (conservative) - fees won't cover all IL
    corridor_pct = 0.5  # +/- 50%

    target = create_target(
        p0=p0,
        v0=v0,
        maturity_days=maturity_days,
        apy=apy,
        corridor_pct=corridor_pct,
    )

    print(f"\nTarget configuration:")
    print(f"  - Entry price: ${p0:,}")
    print(f"  - Position: ${v0:,}")
    print(f"  - Maturity: {maturity_days} days")
    print(f"  - Fee APY: {apy * 100:.0f}%")
    print(f"  - Corridor: [{p0 * (1 - corridor_pct):,.0f}, {p0 * (1 + corridor_pct):,.0f}]")
    print(f"  - Expected fees: ${target.fees_at_maturity():,.2f}")

    # Fit strangle
    result = fit_strangle(target)
    params = result.params

    print(f"\nOptimal strangle:")
    print(f"  - Put strike: ${params.k_put:,.0f}")
    print(f"  - Call strike: ${params.k_call:,.0f}")
    print(f"  - Put notional: {params.n_put:.6f} BTC")
    print(f"  - Call notional: {params.n_call:.6f} BTC")

    print(f"\nFit quality:")
    print(f"  - MSE: {result.mse:.2f}")
    print(f"  - MAE: ${result.mae:.2f}")
    print(f"  - Max error: ${result.max_error:.2f}")
    print(f"  - Coverage ratio: {result.coverage_ratio:.2%}")

    # Detailed analysis
    analysis = analyze_replication_quality(result)
    print(f"\nReplication analysis:")
    print(f"  - Quality: {analysis['fit_quality']}")
    print(f"  - Bias: {analysis['bias']}")
    if analysis['recommendations']:
        print("  - Recommendations:")
        for rec in analysis['recommendations']:
            print(f"    * {rec}")

    return target, result


def demo_backtest():
    """Run and display backtest results."""
    print("\n" + "=" * 60)
    print("3. MONTE CARLO BACKTEST")
    print("=" * 60)

    p0 = 50000
    v0 = 10000
    maturity_days = 90
    sigma = 0.80  # 80% annualized volatility

    bt = Backtester(
        p0=p0,
        v0=v0,
        maturity_days=maturity_days,
        apy=0.05,  # Use lower APY so hedge is meaningful
        corridor_pct=0.5,
    )

    result = bt.run_monte_carlo(n_paths=10000, sigma=sigma)
    summary = result.summary()

    print(f"\nBacktest: {summary['n_paths']:,} paths, σ={sigma * 100:.0f}%")
    print(f"\nHedge cost:")
    print(f"  - Premium: ${summary['hedge_premium_usd']:,.2f} ({summary['hedge_premium_pct_v0']:.2f}% of V0)")

    print(f"\nCoverage metrics:")
    print(f"  - Mean coverage: {summary['mean_coverage_pct']:.1f}%")
    print(f"  - Paths in corridor: {summary['pct_in_corridor']:.1f}%")

    print(f"\nResidual analysis (within corridor):")
    print(f"  - Mean: ${summary['mean_residual']:,.2f}")
    print(f"  - Std: ${summary['std_residual']:,.2f}")
    print(f"  - 5th percentile: ${summary['q05_residual']:,.2f}")
    print(f"  - 95th percentile: ${summary['q95_residual']:,.2f}")

    print(f"\nNet loss after hedge:")
    print(f"  - Mean: ${summary['mean_net_loss']:,.2f}")
    print(f"  - 95th percentile: ${summary['q95_net_loss']:,.2f}")
    print(f"  - Max: ${summary['max_net_loss']:,.2f}")

    return result


def demo_corridor_comparison():
    """Compare different corridor widths."""
    print("\n" + "=" * 60)
    print("4. CORRIDOR COMPARISON")
    print("=" * 60)

    from hedge_il.backtest import Backtester

    corridors = [0.3, 0.4, 0.5, 0.6, 0.7]
    results = []
    for corr in corridors:
        bt = Backtester(p0=50000, v0=10000, maturity_days=90, apy=0.05, corridor_pct=corr)
        res = bt.run_monte_carlo(n_paths=5000, sigma=0.80)
        results.append(res.summary())

    print(f"\n{'Corridor':>10} {'Premium%':>10} {'Coverage':>10} {'95% Resid':>12} {'In Corr%':>10}")
    print("-" * 55)
    for res in results:
        print(
            f"{res['corridor_pct']:>9.0f}% "
            f"{res['hedge_premium_pct_v0']:>9.2f}% "
            f"{res['mean_coverage_pct']:>9.1f}% "
            f"${res['q95_residual']:>10,.0f} "
            f"{res['pct_in_corridor']:>9.1f}%"
        )

    print("\nInsight: Wider corridors cost more but cover more scenarios.")


def critical_analysis():
    """Critical analysis of the strangle hedge methodology."""
    print("\n" + "=" * 60)
    print("5. CRITICAL ANALYSIS OF THE METHODOLOGY")
    print("=" * 60)

    print("""
STRENGTHS OF THE STRANGLE APPROACH:
───────────────────────────────────
1. Simplicity: Only 4 parameters to optimize (2 strikes, 2 notionals)
2. Liquid instruments: Strangles are standard, liquid products on Deribit
3. Intuitive: Protects against both upside and downside price moves
4. No delta management: Set-and-forget until maturity

WEAKNESSES AND CHALLENGES:
──────────────────────────
1. SHAPE MISMATCH:
   - IL curve is smooth and convex: IL ∝ (1 - 2√r/(1+r))
   - Strangle payoff is piecewise linear (kinked at strikes)
   - A strangle can't perfectly replicate the curved IL profile
   → Result: Over-hedge in tails, under-hedge near strikes

2. STRIKE SELECTION:
   - Available strikes on Deribit are discrete (e.g., every $5000)
   - Optimal theoretical strikes may not exist in the market
   - Need to round to available strikes → fitting error

3. PREMIUM COST:
   - Options are expensive in high-vol crypto markets
   - Typical premium: 5-15% of position for 90-day hedge
   - May exceed expected IL in some scenarios

4. VOLATILITY DEPENDENCE:
   - IL depends only on final price ratio
   - Option cost depends heavily on implied volatility
   - High IV = expensive hedge, but IL may not materialize

5. CORRIDOR RISK:
   - To reduce cost, we truncate to a corridor
   - If price exits corridor, hedge provides no protection
   - Extreme moves (>50%) are possible in crypto

ALTERNATIVES TO CONSIDER:
─────────────────────────
1. BUTTERFLY SPREADS:
   - Better for replicating curved payoffs
   - More complex: 3 strikes instead of 2
   - Lower premium but also lower coverage in tails

2. POWER PERPETUALS (e.g., Squeeth):
   - Payoff ∝ price², naturally convex
   - Better theoretical match to IL
   - Limited liquidity, funding costs

3. VARIANCE SWAPS:
   - Pay realized variance, receive fixed
   - Closer to IL economics (variance = IL driver)
   - Not liquid in crypto

4. DYNAMIC DELTA HEDGING:
   - Trade futures continuously to replicate gamma
   - Requires active management
   - Transaction costs can be high

5. MULTI-STRIKE REPLICATION:
   - Use multiple strikes (e.g., 4-6 options)
   - Better fit to curved payoff
   - Higher complexity, more legs to execute

RECOMMENDATION:
───────────────
The strangle approach is a reasonable first-order hedge:
- It captures ~80-90% of IL risk within the corridor
- It's executable with liquid instruments
- It provides catastrophic tail protection

However, for positions >$100K, consider:
- Multi-strike structures for better fit
- Regular rebalancing if price approaches corridor bounds
- Combining with yield strategies to offset premium cost
""")


def plot_analysis(target, result):
    """Generate analysis plots."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 1. IL curve
    ax = axes[0, 0]
    engine = target.il_engine
    prices = np.linspace(target.p0 * 0.2, target.p0 * 3, 200)
    il_pct = engine.il_loss_percent(prices) * 100
    ax.plot(prices / target.p0, il_pct, 'b-', linewidth=2)
    ax.axvline(1.0, color='gray', linestyle='--', alpha=0.5)
    ax.axhline(0, color='gray', linestyle='-', alpha=0.3)
    ax.set_xlabel('Price ratio (P/P₀)')
    ax.set_ylabel('Impermanent Loss (%)')
    ax.set_title('IL vs Price Ratio')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 3)

    # 2. Target vs Strangle payoff
    ax = axes[0, 1]
    ax.plot(result.prices, result.target_payoffs, 'b-', linewidth=2, label='Target (IL - fees)')
    ax.plot(result.prices, result.strangle_payoffs, 'r--', linewidth=2, label='Strangle')
    lower, upper = target.corridor_bounds()
    ax.axvline(lower, color='green', linestyle=':', alpha=0.7, label='Corridor')
    ax.axvline(upper, color='green', linestyle=':', alpha=0.7)
    ax.axvline(target.p0, color='gray', linestyle='--', alpha=0.5, label='P₀')
    ax.set_xlabel('Price at maturity ($)')
    ax.set_ylabel('Payoff ($)')
    ax.set_title('Target vs Strangle Payoff')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. Replication error
    ax = axes[1, 0]
    residuals = result.strangle_payoffs - result.target_payoffs
    ax.plot(result.prices, residuals, 'purple', linewidth=1.5)
    ax.axhline(0, color='gray', linestyle='-', alpha=0.5)
    ax.axvline(lower, color='green', linestyle=':', alpha=0.7)
    ax.axvline(upper, color='green', linestyle=':', alpha=0.7)
    ax.fill_between(result.prices, residuals, 0, alpha=0.3,
                    where=residuals > 0, color='green', label='Over-hedged')
    ax.fill_between(result.prices, residuals, 0, alpha=0.3,
                    where=residuals < 0, color='red', label='Under-hedged')
    ax.set_xlabel('Price at maturity ($)')
    ax.set_ylabel('Residual ($)')
    ax.set_title('Replication Error (Strangle - Target)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 4. Key insight: IL shape vs strangle shape
    ax = axes[1, 1]
    # Normalize to show shape comparison
    target_norm = result.target_payoffs / max(result.target_payoffs.max(), 1)
    strangle_norm = result.strangle_payoffs / max(result.strangle_payoffs.max(), 1)
    ax.plot(result.prices / target.p0, target_norm, 'b-', linewidth=2, label='Target (curved)')
    ax.plot(result.prices / target.p0, strangle_norm, 'r--', linewidth=2, label='Strangle (kinked)')
    ax.set_xlabel('Price ratio (P/P₀)')
    ax.set_ylabel('Normalized payoff')
    ax.set_title('Shape Comparison: Curved IL vs Kinked Strangle')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0.3, 2.5)

    plt.tight_layout()
    plt.savefig('hedge_analysis.png', dpi=150, bbox_inches='tight')
    print("\n[Plots saved to hedge_analysis.png]")


def main():
    """Run full demonstration."""
    print("\n" + "=" * 60)
    print("  HEDGE-IL: Impermanent Loss Hedging Analysis")
    print("=" * 60)

    # Run demos
    demo_il_basics()
    target, result = demo_target_and_fit()
    demo_backtest()
    demo_corridor_comparison()
    critical_analysis()

    # Generate plots
    try:
        plot_analysis(target, result)
    except Exception as e:
        print(f"\n[Could not generate plots: {e}]")

    print("\n" + "=" * 60)
    print("  Demo complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
