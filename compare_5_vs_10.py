#!/usr/bin/env python3
"""
Head-to-Head Comparison: 5 Stocks vs 10 Stocks
Starting Capital: Rs 50,000
Period: April 2026 - October 2026 (21st of Each Month, Next Trading Day Holiday Rule)
"""

import os
import pandas as pd
import momentum_screener as ms

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_FILE = os.path.join(BASE_DIR, "cache", "prices.pkl")

_, c, v, b = pd.read_pickle(CACHE_FILE)

target_dates = [
    "2026-04-21", "2026-05-21", "2026-06-21",
    "2026-07-21", "2026-08-21", "2026-09-21", "2026-10-21"
]
rebal_dates = [ms.resolve_trading_date(c.index, d, rule="forward") for d in target_dates]

capital = 50000
df_5, _, _ = ms.run_calendar_backtest(c, v, b, rebal_dates, capital=capital, n_hold=5, exit_rank=15)
df_10, _, _ = ms.run_calendar_backtest(c, v, b, rebal_dates, capital=capital, n_hold=10, exit_rank=40)

comp_df = pd.DataFrame({
    "Date": df_5["DateStr"],
    "5 Stocks Value (₹)": df_5["Portfolio Value"],
    "5 Stocks MoM %": df_5["Monthly Return %"],
    "10 Stocks Value (₹)": df_10["Portfolio Value"],
    "10 Stocks MoM %": df_10["Monthly Return %"],
    "Nifty 500 (₹)": df_5["Nifty 500 Value"].astype(int),
    "Nifty 500 MoM %": df_5["Bench Return %"],
})

print("=" * 95)
print("HEAD-TO-HEAD BACKTEST: 5 STOCKS vs 10 STOCKS (APRIL 2026 - OCTOBER 2026, 21st REBALANCE)")
print("Starting Capital: Rs 50,000 for Both (Pre-Tax)")
print("=" * 95)
print(comp_df.to_string(index=False))

fin_5 = int(df_5["Portfolio Value"].iloc[-1])
fin_10 = int(df_10["Portfolio Value"].iloc[-1])
fin_b = int(df_5["Nifty 500 Value"].iloc[-1])

print("\n" + "=" * 95)
print("FINAL PERFORMANCE SUMMARY (6-MONTH PERIOD)")
print("=" * 95)
print(f"5 Stocks Final Value:   Rs {fin_5:,}  (+{(fin_5 / capital - 1) * 100:.1f}%, Net Profit: Rs {fin_5 - capital:+,})")
print(f"10 Stocks Final Value:  Rs {fin_10:,}  (+{(fin_10 / capital - 1) * 100:.1f}%, Net Profit: Rs {fin_10 - capital:+,})")
print(f"Nifty 500 Index:        Rs {fin_b:,}  ({(fin_b / capital - 1) * 100:+.1f}%, Net Change: Rs {fin_b - capital:+,})")
print(f"Total Sells in 6 Mos:   5 Stocks = {int(df_5['Sells'].sum())} sells | 10 Stocks = {int(df_10['Sells'].sum())} sells")
