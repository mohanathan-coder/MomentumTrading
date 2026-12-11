# Nifty 500 Momentum Trading & Reconciliation System

A quantitative, multi-timeframe cross-sectional momentum strategy, portfolio reconciler, and backtesting toolkit for Indian equities (NSE Nifty 500).

---

## 1. Strategy Presets & Rules

| Preset | Capital | Portfolio Size | Exit Buffer | Lookback Windows |
| :--- | :---: | :---: | :---: | :--- |
| **Preset 1: Aggressive Growth** | ₹50,000 *(or ₹30,000)* | 5 stocks *(or 3 on ₹30k)* | Rank 15 | 3M, 6M, 9M (63, 126, 189 days) |
| **Preset 2: Balanced Stability** | ₹1,00,000 | 10 stocks | Rank 40 | 3M, 6M, 9M (63, 126, 189 days) |

* **Score Formula:** Cross-sectional average Z-score of $(\text{Return}_L / \sigma_{1Y})$ across checked lookback windows, with bottom-10% 6-month median turnover stocks filtered out.
* **Rebalance Schedule:** Monthly on the **21st** (signal after 3:45 PM close; execute next trading morning at open).
* **Exit Buffer & Reinvestment:** Existing holdings ranked $\le$ Exit Buffer are marked **HOLD**; holdings above the threshold (or filtered out) are marked **SELL**, and freed proceeds + idle cash are reinvested into top-ranked whole-share replacements.

---

## 2. Web Application (`app.py`)

Run the Streamlit dashboard locally:
```bash
streamlit run app.py
```

### Tabs
1. **Top Stocks Screener** — Ranked momentum picks sized into integer shares within per-slot budget.
2. **Buffer Watchlist** — Ranks 1 through Exit Buffer plus quick single-symbol search across Nifty 500.
3. **Portfolio Reconciliation** — Upload Excel (`.xlsx`) / CSV (`.csv`) holdings or paste symbols to compute exact `HOLD`, `SELL`, and `BUY` orders, P&L, and cash deployment.
4. **Strategy Rules & Presets** — Reference rules, verified summary statistics, and survivorship-bias disclosures.

---

## 3. CLI Screener (`momentum_screener.py`)

### First-Time Portfolio Setup (Preset 1 Example)
```bash
python momentum_screener.py --capital 50000 --n-hold 5 --exit-rank 15 --init --commit
```

### Monthly Rebalance (Reads `current_portfolio.csv`, Preserves Cost Basis)
```bash
python momentum_screener.py --capital 50000 --n-hold 5 --exit-rank 15 --commit
```

Optional flags: `--lookbacks 63,126,189` (or `3M,6M`), `--idle-cash 2500`, `--refresh`.

---

## 4. Backtests & Verification

* `nifty500_momentum_backtest.py` — Daily-precision engine (21-trading-day cadence, next-day open execution, STT, slippage, DP fee, FY STCG/LTCG taxes).
* `full_backtest_5stocks.py` — 2020–2026 calendar-21st monthly backtest for Preset 1.
* `compare_5_vs_10.py` — Apr–Oct 2026 5-stock vs 10-stock head-to-head comparison.
* `compare_lookbacks.py` — 3M vs 6M vs 9M vs combo comparison (2020–2026 & Apr–Oct 2026).

Run automated tests:
```bash
python -m unittest discover -s tests -v
```

> **Disclosures:** Historical backtests use current `ind_nifty500list.csv` constituents (survivorship bias applies — results are an upper bound). Not investment or tax advice.
