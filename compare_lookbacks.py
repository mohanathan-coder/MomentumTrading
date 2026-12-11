#!/usr/bin/env python3
"""
Comprehensive Lookback Comparison Backtest:
- Capital: Rs 50,000 | Stocks: 5 | Exit Buffer: 15 | Rebalance: 21st of each month
- Evaluates BOTH full 2020-2026 performance AND independent fresh Rs 50,000 Apr-Oct 2026 run.
"""

import os
import pandas as pd
import momentum_screener as ms

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_FILE = os.path.join(BASE_DIR, "cache", "prices.pkl")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

_, c, v, b = pd.read_pickle(CACHE_FILE)

rebal_dates = ms.generate_monthly_dates(c.index, 2020, 2026, day=21, holiday_rule="forward")
recent_dates = [
    ms.resolve_trading_date(c.index, d, rule="forward")
    for d in ["2026-04-21", "2026-05-21", "2026-06-21", "2026-07-21", "2026-08-21", "2026-09-21", "2026-10-21"]
]

configs = [
    {"name": "3M Only", "lookbacks": (63,)},
    {"name": "6M Only", "lookbacks": (126,)},
    {"name": "9M Only", "lookbacks": (189,)},
    {"name": "3M + 6M Combo", "lookbacks": (63, 126)},
    {"name": "3M + 6M + 9M Combo", "lookbacks": (63, 126, 189)},
]

capital = 50000
n_hold = 5
exit_rank = 15

results_summary = []
yearly_returns_dict = {}
bench_m_ref = None
bench_recent_ref = None

for cfg in configs:
    cfg_name = cfg["name"]
    lbs = cfg["lookbacks"]
    print(f"[*] Running backtest for {cfg_name} (lookbacks: {lbs}) ...")

    df_m, df_y, df_t = ms.run_calendar_backtest(
        c, v, b, rebal_dates, capital=capital, n_hold=n_hold, exit_rank=exit_rank, lookbacks=lbs
    )
    df_recent, _, _ = ms.run_calendar_backtest(
        c, v, b, recent_dates, capital=capital, n_hold=n_hold, exit_rank=exit_rank, lookbacks=lbs
    )
    if bench_m_ref is None:
        bench_m_ref = df_m
        bench_recent_ref = df_recent

    yearly_returns_dict[cfg_name] = dict(zip(df_y["Year"], df_y["Strategy Return %"]))

    total_years = (df_m["Date"].iloc[-1] - df_m["Date"].iloc[0]).days / 365.25
    final_val = df_m["Portfolio Value"].iloc[-1]
    tot_ret = ((final_val / capital) - 1.0) * 100
    cagr = ((final_val / capital) ** (1 / total_years) - 1.0) * 100

    eq = df_m["Portfolio Value"]
    max_dd = ((eq / eq.cummax()) - 1.0).min() * 100

    total_sells = int(df_m["Sells"].sum())
    sells_df = df_t[df_t["action"] == "SELL"] if not df_t.empty else pd.DataFrame()
    win_rate = ((sells_df["pnl"] > 0).sum() / len(sells_df) * 100) if not sells_df.empty else 0.0

    recent_val = int(df_recent["Portfolio Value"].iloc[-1])
    recent_ret = round(((recent_val / capital) - 1.0) * 100, 1)

    results_summary.append({
        "Configuration": cfg_name,
        "Lookbacks": str(lbs),
        "Final Value (₹)": round(final_val),
        "Total Return %": round(tot_ret, 1),
        "CAGR %": round(cagr, 1),
        "Max Drawdown %": round(max_dd, 1),
        "Total Sells": total_sells,
        "Avg Sells/Mo": round(total_sells / len(df_m), 1),
        "Win Rate %": round(win_rate, 1),
        "Apr-Oct 2026 %": recent_ret,
        "Apr-Oct 2026 (₹)": recent_val,
    })

# Benchmark Nifty 500 metrics
total_years = (bench_m_ref["Date"].iloc[-1] - bench_m_ref["Date"].iloc[0]).days / 365.25
bench_final_val = int(bench_m_ref["Nifty 500 Value"].iloc[-1])
bench_tot_ret = ((bench_final_val / capital) - 1.0) * 100
bench_cagr = ((bench_final_val / capital) ** (1 / total_years) - 1.0) * 100
b_eq = bench_m_ref["Nifty 500 Value"]
bench_max_dd = round(((b_eq / b_eq.cummax()) - 1.0).min() * 100, 1)

bench_recent_val = int(bench_recent_ref["Nifty 500 Value"].iloc[-1])
bench_recent_6m = round(((bench_recent_val / capital) - 1.0) * 100, 1)

results_summary.append({
    "Configuration": "Benchmark (Nifty 500)",
    "Lookbacks": "Index Buy & Hold",
    "Final Value (₹)": bench_final_val,
    "Total Return %": round(bench_tot_ret, 1),
    "CAGR %": round(bench_cagr, 1),
    "Max Drawdown %": bench_max_dd,
    "Total Sells": 0,
    "Avg Sells/Mo": 0.0,
    "Win Rate %": 0.0,
    "Apr-Oct 2026 %": bench_recent_6m,
    "Apr-Oct 2026 (₹)": bench_recent_val,
})

df_res = pd.DataFrame(results_summary)

print("\n" + "=" * 115)
print("LOOKBACK CONFIGURATION COMPARISON: CAPITAL ₹50,000 | 5 STOCKS | EXIT BUFFER 15 | REBALANCE ON 21st")
print("=" * 115)
print(df_res.to_string(index=False))

years = sorted(list(yearly_returns_dict[configs[0]["name"]].keys()))
yearly_rows = []
for yr in years:
    row = {"Year": yr}
    for cfg in configs:
        row[cfg["name"]] = f"{yearly_returns_dict[cfg['name']].get(yr, 0.0):+.1f}%"
    yearly_rows.append(row)

df_yr_comp = pd.DataFrame(yearly_rows)
print("\n" + "=" * 115)
print("YEAR-BY-YEAR RETURNS BY LOOKBACK CONFIGURATION (2020 - 2026, CHAINED)")
print("=" * 115)
print(df_yr_comp.to_string(index=False))

os.makedirs(RESULTS_DIR, exist_ok=True)
df_res.to_csv(os.path.join(RESULTS_DIR, "lookback_comparison_summary.csv"), index=False)
df_yr_comp.to_csv(os.path.join(RESULTS_DIR, "lookback_yearly_comparison.csv"), index=False)
print("\n[✓] Results saved to results/lookback_comparison_summary.csv and results/lookback_yearly_comparison.csv")
