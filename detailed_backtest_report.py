#!/usr/bin/env python3
"""
Detailed Performance & Profitability Analysis for Nifty 500 Momentum
"""
import os
import numpy as np
import pandas as pd
from nifty500_momentum_backtest import Params, run_backtest, metrics

CACHE_FILE = "cache/prices.pkl"

def main():
    if not os.path.exists(CACHE_FILE):
        print("Price cache not found.")
        return

    print("[*] Loading historical price data from cache...")
    o, c, v, bench = pd.read_pickle(CACHE_FILE)
    print(f"[*] Data: {c.shape[1]} stocks from {c.index[0].date()} to {c.index[-1].date()}")

    # 1. Base Strategy (Exit 40 Buffer vs Strict Exit 20)
    p_buffer = Params(capital=100_000, n_hold=20, exit_rank=40, rebalance_days=21, apply_tax=True)
    p_strict = Params(capital=100_000, n_hold=20, exit_rank=20, rebalance_days=21, apply_tax=True)

    print("\n[*] Running Backtest for Buffer Strategy (Exit > 40)...")
    res_buf = run_backtest(o, c, v, bench, p_buffer)
    
    print("[*] Running Backtest for Strict Strategy (Exit > 20)...")
    res_str = run_backtest(o, c, v, bench, p_strict)

    # 2. Lookback Variations
    p_3m = Params(capital=100_000, n_hold=20, exit_rank=40, rebalance_days=21, lookbacks=(63,), apply_tax=True)
    p_6m = Params(capital=100_000, n_hold=20, exit_rank=40, rebalance_days=21, lookbacks=(126,), apply_tax=True)
    p_9m = Params(capital=100_000, n_hold=20, exit_rank=40, rebalance_days=21, lookbacks=(189,), apply_tax=True)

    print("[*] Running Backtests for 3M, 6M, 9M variants...")
    res_3m = run_backtest(o, c, v, bench, p_3m)
    res_6m = run_backtest(o, c, v, bench, p_6m)
    res_9m = run_backtest(o, c, v, bench, p_9m)

    # 3. Overall Performance Summary Table
    curves = {
        "Strategy (Exit>40 Buffer, 3M+6M+9M)": res_buf["equity"],
        "Strategy (Exit>20 Strict, 3M+6M+9M)": res_str["equity"],
        "3M Lookback Only (Exit>40)": res_3m["equity"],
        "6M Lookback Only (Exit>40)": res_6m["equity"],
        "9M Lookback Only (Exit>40)": res_9m["equity"],
    }
    
    start_dt = res_buf["equity"].index[0]
    b = bench.loc[start_dt:].dropna()
    b = b / b.iloc[0] * 100_000
    curves["Nifty 500 Buy & Hold"] = b

    rows = []
    for k, eq in curves.items():
        m = metrics(eq, k)
        if "Buffer" in k:
            m.update({"Trades": len(res_buf["trades"]), "Costs (₹)": round(res_buf["total_costs"]), "Tax (₹)": round(res_buf["total_tax"])})
        elif "Strict" in k:
            m.update({"Trades": len(res_str["trades"]), "Costs (₹)": round(res_str["total_costs"]), "Tax (₹)": round(res_str["total_tax"])})
        rows.append(m)
    
    df_metrics = pd.DataFrame(rows).fillna("-")
    print("\n" + "="*80)
    print("OVERALL PERFORMANCE SUMMARY (2019 - 2026)")
    print("="*80)
    print(df_metrics.to_string(index=False))

    # 4. Year-by-Year Breakdown
    def yearly_returns(eq_series):
        y_ret = eq_series.resample("YE").last().pct_change()
        # First year return from start
        first_yr = eq_series.resample("YE").last().iloc[0] / eq_series.iloc[0] - 1.0
        y_ret.iloc[0] = first_yr
        y_ret.index = y_ret.index.year
        return y_ret * 100

    y_buf = yearly_returns(res_buf["equity"])
    y_str = yearly_returns(res_str["equity"])
    y_bench = yearly_returns(b)

    df_yearly = pd.DataFrame({
        "Momentum (Exit>40) %": y_buf.round(1),
        "Momentum (Exit>20) %": y_str.round(1),
        "Nifty 500 Index %": y_bench.round(1)
    })
    df_yearly["Outperformance %"] = (df_yearly["Momentum (Exit>40) %"] - df_yearly["Nifty 500 Index %"]).round(1)

    print("\n" + "="*80)
    print("YEAR-BY-YEAR CALENDAR RETURNS (%)")
    print("="*80)
    print(df_yearly.to_string())

    # 5. Trade Quality Analysis (Win Rate, Profit Factor)
    tr = res_buf["trades"]
    sells = tr[tr["side"] == "SELL"]
    wins = sells[sells["realised_gain"] > 0]
    losses = sells[sells["realised_gain"] <= 0]

    win_rate = len(wins) / len(sells) * 100 if len(sells) > 0 else 0
    total_gain = wins["realised_gain"].sum()
    total_loss = abs(losses["realised_gain"].sum())
    profit_factor = total_gain / total_loss if total_loss > 0 else np.nan
    avg_win = wins["realised_gain"].mean() if len(wins) > 0 else 0
    avg_loss = abs(losses["realised_gain"].mean()) if len(losses) > 0 else 0
    win_loss_ratio = avg_win / avg_loss if avg_loss > 0 else np.nan

    print("\n" + "="*80)
    print("TRADE QUALITY & BEHAVIOR METRICS (Exit > 40 Strategy)")
    print("="*80)
    print(f"Total Completed Trades: {len(sells)}")
    print(f"Win Rate: {win_rate:.1f}% ({len(wins)} winning trades, {len(losses)} losing trades)")
    print(f"Average Winner Profit: ₹{avg_win:,.2f}")
    print(f"Average Loser Loss: -₹{avg_loss:,.2f}")
    print(f"Win/Loss Payoff Ratio: {win_loss_ratio:.2f}x (Winners are {win_loss_ratio:.2f}x larger than losers)")
    print(f"Profit Factor: {profit_factor:.2f}")

    # Top 5 Winner Trades and Top 5 Loser Trades
    print("\nTop 5 Most Profitable Trades:")
    print(wins.sort_values(by="realised_gain", ascending=False)[["date", "symbol", "realised_gain"]].head(5).to_string(index=False))

    # Save summary
    df_metrics.to_csv("results/detailed_summary.csv", index=False)
    df_yearly.to_csv("results/yearly_returns.csv")

if __name__ == "__main__":
    main()
