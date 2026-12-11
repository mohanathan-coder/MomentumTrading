#!/usr/bin/env python3
"""
Full Backtest: 2020 to 2026 (Monthly on the 21st, Next Trading Day Holiday Rule)
Strategy: 5 Stocks, Exit Buffer 15, Capital Rs 50,000 (Pre-Tax, Slippage + DP Fee)
Universe: Nifty 500
"""

import os
import pandas as pd
import momentum_screener as ms

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_FILE = os.path.join(BASE_DIR, "cache", "prices.pkl")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

_, c, v, b = pd.read_pickle(CACHE_FILE)

rebal_dates = ms.generate_monthly_dates(c.index, 2020, 2026, day=21, holiday_rule="forward")
capital = 50000

df_m, df_yearly, df_trades = ms.run_calendar_backtest(
    close_df=c,
    volume_df=v,
    bench_series=b,
    rebal_dates=rebal_dates,
    capital=capital,
    n_hold=5,
    exit_rank=15,
    lookbacks=(63, 126, 189),
)

total_years = (df_m["Date"].iloc[-1] - df_m["Date"].iloc[0]).days / 365.25
final_val = df_m["Portfolio Value"].iloc[-1]
final_bench = df_m["Nifty 500 Value"].iloc[-1]
cagr = ((final_val / capital) ** (1 / total_years) - 1) * 100
bench_cagr = ((final_bench / capital) ** (1 / total_years) - 1) * 100
eq_series = df_m["Portfolio Value"]
max_dd = ((eq_series / eq_series.cummax()) - 1.0).min() * 100
total_sells = int(df_m["Sells"].sum())

print("=" * 85)
print("YEAR-BY-YEAR BACKTEST SUMMARY: 5 STOCKS (EXIT BUFFER 15, REBALANCE ON 21st)")
print(f"Starting Capital: Rs 50,000 | Period: {df_m['DateStr'].iloc[0]} to {df_m['DateStr'].iloc[-1]}")
print("=" * 85)
print(df_yearly.to_string(index=False))

print("\n" + "=" * 85)
print("LIFETIME PERFORMANCE METRICS (2020 - 2026, PRE-TAX)")
print("=" * 85)
print("Starting Capital:         Rs 50,000")
print(f"Final Strategy Value:     Rs {final_val:,.0f}  (+{((final_val / capital) - 1) * 100:.1f}%)")
print(f"Strategy CAGR:            {cagr:.1f}% per year")
print(f"Nifty 500 Final Value:    Rs {final_bench:,.0f}  (+{((final_bench / capital) - 1) * 100:.1f}%)")
print(f"Nifty 500 CAGR:           {bench_cagr:.1f}% per year")
print(f"Strategy Max Drawdown:    {max_dd:.1f}%")
print(f"Total Completed Trades:   {len(df_trades)} ({total_sells} Sells)")

os.makedirs(RESULTS_DIR, exist_ok=True)
df_m[["DateStr", "Portfolio Value", "Monthly Return %", "Nifty 500 Value", "Bench Return %", "Sells", "Buys", "Cash"]].to_csv(
    os.path.join(RESULTS_DIR, "monthly_5stocks_2020_2026.csv"), index=False
)
df_yearly.to_csv(os.path.join(RESULTS_DIR, "yearly_5stocks_2020_2026.csv"), index=False)
print("\n[✓] Saved complete monthly breakdown to results/monthly_5stocks_2020_2026.csv")
