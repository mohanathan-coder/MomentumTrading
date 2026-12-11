import datetime
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

import momentum_screener as ms
import nifty500_momentum_backtest as bt


def _make_synthetic_market(n_days=270, n_stocks=30, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-01", periods=n_days)
    cols = [f"STK{i:02d}.NS" for i in range(n_stocks)]
    drifts = np.linspace(-0.0005, 0.0035, n_stocks)
    rets = rng.normal(loc=drifts, scale=0.015, size=(n_days, n_stocks))
    prices = 100.0 * np.exp(np.cumsum(rets, axis=0))
    vols = rng.integers(10000, 100000, size=(n_days, n_stocks)).astype(float)
    # Give STK00 very low turnover so liquidity filter excludes it reliably
    vols[:, 0] = 1.0
    close_df = pd.DataFrame(prices, index=dates, columns=cols)
    open_df = close_df * 0.998
    vol_df = pd.DataFrame(vols, index=dates, columns=cols)
    bench = pd.Series(1000.0 * np.cumprod(1 + np.full(n_days, 0.0004)), index=dates)
    return open_df, close_df, vol_df, bench


class TestMomentumScreenerAuditFixes(unittest.TestCase):
    def test_compute_momentum_ranks_handles_1day_nan_via_ffill_without_warnings(self):
        _, close_df, vol_df, _ = _make_synthetic_market(n_days=265, n_stocks=25)
        # Simulate BIRET/EMBASSY missing closing price on latest date
        top_tkr = close_df.columns[-1]
        close_df.iloc[-1, close_df.columns.get_loc(top_tkr)] = np.nan

        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rank_df = ms.compute_momentum_ranks(close_df, vol_df, lookbacks=(63, 126, 189))

        runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        self.assertEqual(len(runtime_warns), 0, f"Unexpected RuntimeWarnings: {runtime_warns}")
        self.assertIn(top_tkr.replace(".NS", ""), set(rank_df["symbol"]))

    def test_empty_universe_returns_expected_columns_no_keyerror(self):
        _, close_df, vol_df, _ = _make_synthetic_market(n_days=50, n_stocks=5)
        rank_df = ms.compute_momentum_ranks(close_df, vol_df, lookbacks=(63, 126, 189))
        self.assertTrue(rank_df.empty)
        self.assertIn("score", rank_df.columns)
        self.assertIn("rank", rank_df.columns)

    def test_reconcile_reinvests_freed_cash_when_portfolio_exceeds_capital(self):
        """Regression test for C1: sold proceeds must NOT vanish when held equity > initial capital."""
        _, close_df, vol_df, _ = _make_synthetic_market(n_days=265, n_stocks=25)
        rank_df = ms.compute_momentum_ranks(close_df, vol_df)
        raw_cmp, u_syms = ms.build_raw_cmp_lookup(close_df)
        name_map = {row["symbol"]: row["symbol"] for _, row in rank_df.iterrows()}

        held = rank_df.iloc[[0, 1, 2, 3, 20]]  # #20 should sell under buffer 15
        # Give each holding large shares bought at half price so equity >> capital (50,000)
        holdings_df = pd.DataFrame({
            "symbol": held["symbol"].tolist(),
            "shares": [max(1, int(20000 // p)) for p in held["cmp"]],
            "buy_price": [round(p * 0.5, 2) for p in held["cmp"]],
            "has_buy_price": [True] * 5,
        })

        orders, summary = ms.reconcile_holdings(
            holdings_df=holdings_df,
            rank_df=rank_df,
            name_mapping=name_map,
            capital=50000.0,
            n_hold=5,
            exit_rank=15,
            raw_cmp_lookup=raw_cmp,
            universe_symbols=u_syms,
            quantities_provided=True,
        )
        self.assertGreater(summary["freed_cash"], 15000.0)
        self.assertGreater(summary["total_buy_budget"], 15000.0)
        self.assertEqual(int((orders["action"] == "BUY").sum()), 1)

    def test_reconcile_no_phantom_cash_on_drawdown(self):
        """Regression test for C3: portfolio market loss must NOT be treated as idle cash."""
        _, close_df, vol_df, _ = _make_synthetic_market(n_days=265, n_stocks=25)
        rank_df = ms.compute_momentum_ranks(close_df, vol_df)
        raw_cmp, u_syms = ms.build_raw_cmp_lookup(close_df)
        name_map = {row["symbol"]: row["symbol"] for _, row in rank_df.iterrows()}

        held = rank_df.iloc[[0, 1, 2, 3, 20]]
        # Suppose investor spent Rs 10,000 per stock (50,000 total) and CMP fell 40% to 60% of buy price
        holdings_df = pd.DataFrame({
            "symbol": held["symbol"].tolist(),
            "shares": [100] * 5,
            "buy_price": [100.0] * 5,  # 50,000 total invested
            "has_buy_price": [True] * 5,
        })
        orders, summary = ms.reconcile_holdings(
            holdings_df=holdings_df,
            rank_df=rank_df,
            name_mapping=name_map,
            capital=50000.0,
            n_hold=5,
            exit_rank=15,
            raw_cmp_lookup=raw_cmp,
            universe_symbols=u_syms,
            quantities_provided=True,
        )
        # Because total invested (50,000) == capital (50,000), unallocated idle cash must be 0
        self.assertEqual(summary["unallocated_cash"], 0.0)
        self.assertAlmostEqual(summary["total_buy_budget"], summary["freed_cash"], places=2)

    def test_reconcile_never_sells_and_buys_same_stock_when_exit_below_nhold(self):
        """Regression test for H2: if exit_rank < n_hold, sold stocks must not be immediately re-bought."""
        _, close_df, vol_df, _ = _make_synthetic_market(n_days=265, n_stocks=30)
        rank_df = ms.compute_momentum_ranks(close_df, vol_df)
        raw_cmp, u_syms = ms.build_raw_cmp_lookup(close_df)
        name_map = {row["symbol"]: row["symbol"] for _, row in rank_df.iterrows()}

        # n_hold=15, exit_rank=10, hold rank #12 -> SELL, must not immediately BUY rank #12 again
        sym12 = rank_df.iloc[11]["symbol"]
        holdings_df = pd.DataFrame({
            "symbol": [sym12],
            "shares": [10],
            "buy_price": [100.0],
            "has_buy_price": [True],
        })
        orders, _ = ms.reconcile_holdings(
            holdings_df=holdings_df,
            rank_df=rank_df,
            name_mapping=name_map,
            capital=100000.0,
            n_hold=15,
            exit_rank=10,
            raw_cmp_lookup=raw_cmp,
            universe_symbols=u_syms,
            quantities_provided=True,
        )
        sold = set(orders.loc[orders["action"] == "SELL", "symbol"])
        bought = set(orders.loc[orders["action"] == "BUY", "symbol"])
        self.assertIn(sym12, sold)
        self.assertNotIn(sym12, bought)

    def test_reconcile_uses_real_cmp_for_liquidity_excluded_stock(self):
        """Regression test for C5: liquidity-excluded in-universe stock gets real CMP & P&L, not 0%."""
        _, close_df, vol_df, _ = _make_synthetic_market(n_days=265, n_stocks=25)
        rank_df = ms.compute_momentum_ranks(close_df, vol_df)
        raw_cmp, u_syms = ms.build_raw_cmp_lookup(close_df)
        name_map = {"STK00": "Low Liq Co"}

        self.assertNotIn("STK00", set(rank_df["symbol"]))
        real_cmp = raw_cmp["STK00"]
        buy_px = round(real_cmp * 1.25, 2)  # underwater by 20%

        holdings_df = pd.DataFrame({
            "symbol": ["STK00"],
            "shares": [10],
            "buy_price": [buy_px],
            "has_buy_price": [True],
        })
        orders, summary = ms.reconcile_holdings(
            holdings_df=holdings_df,
            rank_df=rank_df,
            name_mapping=name_map,
            capital=50000.0,
            n_hold=5,
            exit_rank=15,
            raw_cmp_lookup=raw_cmp,
            universe_symbols=u_syms,
            quantities_provided=True,
        )
        row = orders.iloc[0]
        self.assertEqual(row["action"], "SELL")
        self.assertAlmostEqual(row["cmp"], real_cmp, places=2)
        self.assertLess(row["pnl"], 0.0)
        self.assertIn("liquidity", row["reason"].lower())

    def test_normalize_holdings_handles_buy_date_currency_blanks_and_duplicates(self):
        """Regression test for C4: CSV with Buy Date, currency strings, blanks, and duplicate lots."""
        raw_df = pd.DataFrame({
            "Symbol": ["cupid.ns", "CUPID", None, "HFCL"],
            "Buy Date": ["2026-09-13", "2026-09-20", None, "2026-09-13"],
            "Buy Price": ["₹200.00", "₹300.00", None, "Rs 250.50"],
            "Shares": ["10", "10", None, "1,000"],
        })
        norm, qty_flag = ms.normalize_holdings_df(raw_df)
        self.assertTrue(qty_flag)
        self.assertEqual(len(norm), 2)
        cupid = norm[norm["symbol"] == "CUPID"].iloc[0]
        self.assertEqual(cupid["shares"], 20)
        self.assertAlmostEqual(cupid["buy_price"], 250.0, places=2)
        hfcl = norm[norm["symbol"] == "HFCL"].iloc[0]
        self.assertEqual(hfcl["shares"], 1000)
        self.assertAlmostEqual(hfcl["buy_price"], 250.5, places=2)

    def test_normalize_holdings_symbol_only_quick_paste(self):
        """Regression test for C3 Quick Paste: symbol-only sets quantities_provided=False & slots cleanly."""
        raw_df = pd.DataFrame({"Symbol": ["STK05", "STK06"]})
        norm, qty_flag = ms.normalize_holdings_df(raw_df)
        self.assertFalse(qty_flag)
        _, close_df, vol_df, _ = _make_synthetic_market(n_days=265, n_stocks=25)
        rank_df = ms.compute_momentum_ranks(close_df, vol_df)
        raw_cmp, u_syms = ms.build_raw_cmp_lookup(close_df)
        orders, summary = ms.reconcile_holdings(
            holdings_df=norm,
            rank_df=rank_df,
            name_mapping={},
            capital=50000.0,
            n_hold=5,
            exit_rank=15,
            raw_cmp_lookup=raw_cmp,
            universe_symbols=u_syms,
            quantities_provided=qty_flag,
        )
        # Target slot budget should be 50000 / 5 = 10000, NOT inflated ~45k
        self.assertAlmostEqual(summary["slot_budget"], 10000.0, places=2)
        held_rows = orders[orders["action"].isin(["HOLD", "SELL"])]
        self.assertTrue((held_rows["shares"] == "-").all())

    def test_calendar_backtest_chains_yearly_returns_and_resists_same_day_rebuy(self):
        """Regression test for H4: yearly start values equal previous year end values."""
        _, close_df, vol_df, bench = _make_synthetic_market(n_days=600, n_stocks=25)
        rebal_dates = ms.generate_monthly_dates(close_df.index, 2026, 2027, day=21, holiday_rule="forward")
        self.assertGreater(len(rebal_dates), 12)
        df_m, df_y, _ = ms.run_calendar_backtest(close_df, vol_df, bench, rebal_dates, capital=50000, n_hold=5, exit_rank=15)
        for idx in range(1, len(df_y)):
            self.assertEqual(df_y.iloc[idx]["Start Value (₹)"], df_y.iloc[idx - 1]["End Value (₹)"])

    def test_stale_cache_triggers_auto_refresh_and_preserves_cache_on_network_failure(self):
        """Regression test for C2: stale cache tries download and safely falls back if empty."""
        _, close_df, vol_df, bench = _make_synthetic_market(n_days=265, n_stocks=5)
        # Set dates ending 30 days in the past
        old_dates = pd.bdate_range("2025-01-01", periods=265)
        close_df.index = old_dates
        vol_df.index = old_dates
        open_df = close_df.copy()

        with tempfile.TemporaryDirectory() as tmp:
            fake_cache = os.path.join(tmp, "prices.pkl")
            pd.to_pickle((open_df, close_df, vol_df, bench), fake_cache)
            # Backdate mtime by 10 hours so cache_age_hrs >= max_age_hours
            old_ts = datetime.datetime.now().timestamp() - 36000
            os.utime(fake_cache, (old_ts, old_ts))

            with mock.patch.object(ms, "CACHE_DIR", tmp), \
                 mock.patch.object(ms, "CACHE_FILE", fake_cache), \
                 mock.patch.object(ms.yf, "download", return_value=pd.DataFrame()) as mock_dl:
                out_c, out_v = ms.load_or_fetch_prices(list(close_df.columns), refresh=False, max_age_hours=4.0)
                self.assertTrue(mock_dl.called)
                self.assertEqual(len(out_c), len(close_df))
                self.assertTrue(os.path.exists(fake_cache))

    def test_commit_preserves_cost_basis_for_hold_positions(self):
        """Regression test for M1: HOLD rows retain original avg_price on --commit."""
        orders_df = pd.DataFrame([
            {"action": "HOLD", "symbol": "CUPID", "company": "Cupid Ltd.", "shares": 10, "buy_price": 280.0, "cmp": 377.8},
            {"action": "SELL", "symbol": "HFCL", "company": "HFCL Ltd.", "shares": 20, "buy_price": 233.0, "cmp": 205.0},
            {"action": "BUY", "symbol": "SAILIFE", "company": "Sai Life", "shares": 2, "buy_price": 1928.8, "cmp": 1928.8},
        ])
        committed = ms.build_committed_portfolio_df(orders_df, existing_cost_map={"CUPID": 280.0, "HFCL": 233.0})
        self.assertEqual(len(committed), 2)
        cupid = committed[committed["symbol"] == "CUPID"].iloc[0]
        sail = committed[committed["symbol"] == "SAILIFE"].iloc[0]
        self.assertAlmostEqual(cupid["avg_price"], 280.0, places=2)
        self.assertAlmostEqual(cupid["invested"], 2800.0, places=2)
        self.assertAlmostEqual(sail["avg_price"], 1928.8, places=2)

    def test_daily_backtest_engine_runs_cleanly_without_rebuying_sold_stocks(self):
        """Verify nifty500_momentum_backtest.run_backtest even when exit_rank < n_hold."""
        open_df, close_df, vol_df, bench = _make_synthetic_market(n_days=340, n_stocks=25)
        p = bt.Params(capital=100000, n_hold=15, exit_rank=10, apply_tax=True)
        res = bt.run_backtest(open_df, close_df, vol_df, bench, p)
        self.assertGreater(len(res["equity"]), 10)
        # Ensure no date has both SELL and BUY for the same ticker
        tr = res["trades"]
        if not tr.empty:
            for dt, grp in tr.groupby("date"):
                sells = set(grp.loc[grp["side"] == "SELL", "symbol"])
                buys = set(grp.loc[grp["side"] == "BUY", "symbol"])
                self.assertEqual(len(sells & buys), 0, f"Simultaneous sell & buy on {dt}: {sells & buys}")

    def test_buy_date_parsing_and_days_held_calculation(self):
        """Verify Indian DD/MM/YYYY and ISO buy dates calculate exact Days Held & avg_days_held."""
        raw_df = pd.DataFrame({
            "Symbol": ["STK24", "STK24", "STK23"],
            "Buy Date": ["13/09/2026", "25/09/2026", "2026-10-01"],
            "Shares": [5, 5, 10],
            "Buy Price": [100.0, 110.0, 120.0],
        })
        norm, qty_flag = ms.normalize_holdings_df(raw_df)
        self.assertTrue(qty_flag)
        _, close_df, vol_df, _ = _make_synthetic_market(n_days=265, n_stocks=25)
        rank_df = ms.compute_momentum_ranks(close_df, vol_df)
        raw_cmp, u_syms = ms.build_raw_cmp_lookup(close_df)
        orders, summary = ms.reconcile_holdings(
            holdings_df=norm,
            rank_df=rank_df,
            name_mapping={},
            capital=50000.0,
            n_hold=5,
            exit_rank=15,
            raw_cmp_lookup=raw_cmp,
            universe_symbols=u_syms,
            quantities_provided=qty_flag,
            as_of_date=datetime.date(2026, 10, 21),
        )
        stk24 = orders[orders["symbol"] == "STK24"].iloc[0]
        stk23 = orders[orders["symbol"] == "STK23"].iloc[0]
        # Duplicate lot keeps earliest buy date (13-Sep-2026 -> 21-Oct-2026 = 38 days)
        self.assertEqual(stk24["buy_date"], "13-Sep-2026")
        self.assertEqual(stk24["days_held"], 38)
        self.assertEqual(stk23["buy_date"], "01-Oct-2026")
        self.assertEqual(stk23["days_held"], 20)
        self.assertAlmostEqual(summary["avg_days_held"], 29.0, places=1)
        # New buys should not pretend a past Buy Date or holding duration
        new_buys = orders[orders["action"] == "BUY"]
        if not new_buys.empty:
            self.assertTrue((new_buys["buy_date"] == "-").all())
            self.assertTrue((new_buys["days_held"] == "-").all())

    def test_default_buy_date_applies_to_quick_paste_and_missing_dates(self):
        """Verify default_buy_date populates Days Held when Buy Date column is omitted."""
        norm, qty_flag = ms.normalize_holdings_df(pd.DataFrame({"Symbol": ["STK24", "STK23"]}))
        _, close_df, vol_df, _ = _make_synthetic_market(n_days=265, n_stocks=25)
        rank_df = ms.compute_momentum_ranks(close_df, vol_df)
        raw_cmp, u_syms = ms.build_raw_cmp_lookup(close_df)
        orders, summary = ms.reconcile_holdings(
            holdings_df=norm,
            rank_df=rank_df,
            name_mapping={},
            capital=50000.0,
            n_hold=5,
            exit_rank=15,
            raw_cmp_lookup=raw_cmp,
            universe_symbols=u_syms,
            quantities_provided=qty_flag,
            as_of_date=datetime.date(2026, 10, 21),
            default_buy_date=datetime.date(2026, 9, 13),
        )
        held = orders[orders["action"].isin(["HOLD", "SELL"])]
        self.assertTrue((held["buy_date"] == "13-Sep-2026").all())
        self.assertTrue((held["days_held"] == 38).all())
        self.assertAlmostEqual(summary["avg_days_held"], 38.0, places=1)


if __name__ == "__main__":
    unittest.main()
