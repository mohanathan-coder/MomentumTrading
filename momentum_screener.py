#!/usr/bin/env python3
"""
Nifty 500 Momentum Monthly Screener
====================================
Generates monthly rebalance signals, reconciliation decisions, and order
execution sheets for a custom-capital momentum portfolio.

Features:
- Universe: Nifty 500 (from ind_nifty500list.csv)
- Momentum Formula: Composite risk-adjusted momentum across selected lookbacks
  (default 3M, 6M, 9M returns normalized by 1-year annualized volatility)
- Smart Caching: Uses `cache/prices.pkl` with automatic staleness detection on
  new trading days and safe fallback if offline
- Rebalance Rules:
    - Retain existing holdings if rank <= exit_rank (buffer rule)
    - Sell holdings whose rank > exit_rank (or missing from eligible universe)
    - Reinvest freed sale proceeds + idle cash into top-ranked new entrants
    - Whole-share quantity and equal slot budget allocation
- Tracks existing portfolio via `current_portfolio.csv` while preserving cost basis
- Generates `rebalance_orders_<date>.csv` with HOLD / SELL / BUY instructions.

Usage:
  python momentum_screener.py --capital 50000 --n-hold 5 --exit-rank 15 --init --commit
  python momentum_screener.py --capital 50000 --n-hold 5 --exit-rank 15 --commit
"""

import argparse
import datetime
import os
import re
import time
import warnings
import numpy as np
import pandas as pd
import yfinance as yf

# Resolve all paths relative to the script location (so it works from any directory)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_UNIVERSE = os.path.join(BASE_DIR, "ind_nifty500list.csv")
PORTFOLIO_FILE = os.path.join(BASE_DIR, "current_portfolio.csv")
CACHE_DIR = os.path.join(BASE_DIR, "cache")
CACHE_FILE = os.path.join(CACHE_DIR, "prices.pkl")

IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30))


def expected_latest_market_date(now=None):
    """Return the most recent date whose NSE 15:30 IST close should be available."""
    if now is None:
        now = datetime.datetime.now(IST)
    elif now.tzinfo is None:
        now = now.replace(tzinfo=IST)
    else:
        now = now.astimezone(IST)

    d = now.date()
    # Before 16:00 IST on a weekday, expect the previous calendar day's close first.
    if d.weekday() < 5 and now.hour < 16:
        d = d - datetime.timedelta(days=1)
    while d.weekday() >= 5:
        d = d - datetime.timedelta(days=1)
    return d


def load_universe(csv_path):
    """Load Nifty 500 tickers (.NS) and clean symbol -> company name mapping."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Universe file {csv_path} not found.")
    df = pd.read_csv(csv_path)
    col = [c for c in df.columns if c.strip().lower() == "symbol"][0]
    name_col = [c for c in df.columns if "company" in c.strip().lower() or "name" in c.strip().lower()]
    name_col = name_col[0] if name_col else col

    clean_syms = df[col].dropna().astype(str).str.strip().str.upper()
    clean_names = df.loc[clean_syms.index, name_col].fillna(clean_syms).astype(str).str.strip()

    mapping = dict(zip(clean_syms + ".NS", clean_names))
    mapping.update(dict(zip(clean_syms, clean_names)))
    tickers = [f"{s}.NS" for s in clean_syms.unique() if s]
    return tickers, mapping


def _touch_file(path):
    """Update mtime safely without altering file contents."""
    try:
        os.utime(path, None)
    except OSError:
        pass


def load_or_fetch_prices(tickers, refresh=False, max_age_hours=4.0):
    """
    Load price history from local cache if present and current, otherwise
    download from yfinance. Safely falls back to existing cache on network errors.
    """
    existing_data = None
    if os.path.exists(CACHE_FILE):
        try:
            existing_data = pd.read_pickle(CACHE_FILE)
        except Exception:
            existing_data = None

    if existing_data is not None and not refresh:
        o, c, v, b = existing_data
        if c is not None and not c.empty:
            last_cached_dt = pd.to_datetime(c.index[-1]).date()
            exp_dt = expected_latest_market_date()
            cache_age_hrs = (time.time() - os.path.getmtime(CACHE_FILE)) / 3600.0
            if last_cached_dt >= exp_dt or cache_age_hrs < max_age_hours:
                return c.sort_index().ffill(limit=5), v.sort_index()
            print(
                f"[*] Cached data ends {last_cached_dt} (expected >= {exp_dt}); "
                "auto-refreshing market data ..."
            )

    print(f"[*] Downloading market data for {len(tickers)} stocks via yfinance ...")
    os.makedirs(CACHE_DIR, exist_ok=True)
    batch_size = 50
    opens, closes, vols = [], [], []

    start_date = (datetime.datetime.today() - datetime.timedelta(days=1200)).strftime("%Y-%m-%d")
    for i in range(0, len(tickers), batch_size):
        chunk = tickers[i : i + batch_size]
        print(f"    Downloading {i + 1} to {min(i + batch_size, len(tickers))}...")
        try:
            d = yf.download(
                chunk,
                start=start_date,
                auto_adjust=True,
                progress=False,
                threads=True,
                group_by="column",
            )
            if d is None or d.empty:
                continue
            if not isinstance(d.columns, pd.MultiIndex):
                d.columns = pd.MultiIndex.from_product([d.columns, chunk[:1]])
            if "Open" in d:
                opens.append(d["Open"])
            if "Close" in d:
                closes.append(d["Close"])
            if "Volume" in d:
                vols.append(d["Volume"])
        except Exception as e:
            print(f"    Warning: batch failed: {e}")

    if not closes:
        if existing_data is not None:
            print("[!] Network refresh returned no data; using existing cached prices.")
            _touch_file(CACHE_FILE)
            _, old_c, old_v, _ = existing_data
            return old_c.sort_index().ffill(limit=5), old_v.sort_index()
        raise RuntimeError("Failed to download market data and no local cache is available.")

    o = pd.concat(opens, axis=1).sort_index() if opens else pd.DataFrame()
    c = pd.concat(closes, axis=1).sort_index()
    v = pd.concat(vols, axis=1).sort_index() if vols else pd.DataFrame(index=c.index, columns=c.columns)

    # Deduplicate columns if any batch overlapped
    c = c.loc[:, ~c.columns.duplicated()].ffill(limit=5)
    v = v.loc[:, ~v.columns.duplicated()].reindex(index=c.index, columns=c.columns)
    if not o.empty:
        o = o.loc[:, ~o.columns.duplicated()].reindex(index=c.index, columns=c.columns).ffill(limit=5)
    else:
        o = c.copy()

    # Keep only symbols that have at least one valid closing print
    valid_cols = c.columns[c.notna().any()]
    o, c, v = o[valid_cols], c[valid_cols], v[valid_cols]

    # Do not overwrite a richer existing cache if yfinance suffered major outages
    if existing_data is not None:
        _, old_c, _, _ = existing_data
        if len(c.columns) < 0.5 * len(old_c.columns):
            print("[!] Partial download detected (<50% universe); preserving existing cache.")
            _touch_file(CACHE_FILE)
            _, old_c, old_v, _ = existing_data
            return old_c.sort_index().ffill(limit=5), old_v.sort_index()

    try:
        bench_raw = yf.download("^CRSLDX", start=start_date, auto_adjust=True, progress=False)
        bench = bench_raw["Close"] if bench_raw is not None and "Close" in bench_raw else pd.Series(dtype=float)
        if isinstance(bench, pd.DataFrame):
            bench = bench.iloc[:, 0]
        bench = bench.reindex(c.index).ffill(limit=5)
    except Exception:
        bench = pd.Series(index=c.index, dtype=float)

    tmp_file = CACHE_FILE + ".tmp"
    pd.to_pickle((o, c, v, bench), tmp_file)
    os.replace(tmp_file, CACHE_FILE)
    return c, v


def resolve_trading_date(index, target_date, rule="backward"):
    """
    Resolve a calendar date to a trading index date.
    - 'backward': latest trading close <= target_date (point-in-time As-Of date)
    - 'forward': earliest trading close >= target_date (next open/close holiday rule)
    """
    t_dt = pd.to_datetime(target_date)
    if index.empty:
        return None
    if rule == "forward":
        sub = index[index >= t_dt]
        return sub[0] if len(sub) > 0 else index[-1]
    sub = index[index <= t_dt]
    return sub[-1] if len(sub) > 0 else None


def compute_momentum_ranks(close_df, volume_df, lookbacks=(63, 126, 189), vol_window=252):
    """
    Compute cross-sectional momentum scores:
    Score = average z-score of (Return_L / Volatility_1Y) for L in lookbacks.
    """
    rank_cols = [
        "ticker", "symbol", "cmp", "cmp_date",
        "ret_3m_%", "ret_6m_%", "ret_9m_%", "vol_ann_%", "score", "rank"
    ]
    if close_df is None or close_df.empty or len(close_df) < 2:
        return pd.DataFrame(columns=rank_cols)

    close_clean = close_df.sort_index().ffill(limit=5)
    cols = list(close_clean.columns)
    vol_clean = volume_df.reindex(index=close_clean.index, columns=cols)

    close_np = close_clean.values.astype(float)
    close_np = np.where(close_np > 0, close_np, np.nan)
    vol_np = vol_clean.values.astype(float)
    e = len(close_np) - 1

    # 1-year annualized volatility
    v_start = max(0, e - vol_window)
    window = close_np[v_start : e + 1]

    with np.errstate(invalid="ignore", divide="ignore"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            logret = np.diff(np.log(window), axis=0)
            vol = np.nanstd(logret, axis=0, ddof=1) * np.sqrt(252)

            valid = np.isfinite(close_np[e]) & (np.isfinite(window).sum(axis=0) >= 0.8 * len(window))
            valid &= np.isfinite(vol) & (vol > 0.05)

            for lb in lookbacks:
                if e >= lb:
                    valid &= np.isfinite(close_np[e - lb])
                else:
                    valid[:] = False

            # Liquidity check (exclude bottom 10% by 6M median traded turnover)
            liq_window = min(126, len(close_np) - 1)
            val_np = close_np * vol_np
            med_turnover = np.nanmedian(val_np[e - liq_window : e + 1], axis=0)
            valid &= np.isfinite(med_turnover)
            if valid.sum() > 20:
                cutoff = np.percentile(med_turnover[valid], 10)
                valid &= med_turnover >= cutoff

            if valid.sum() == 0:
                return pd.DataFrame(columns=rank_cols)

            # Standard return windows for display
            return_dict = {}
            for lb in (63, 126, 189):
                if e >= lb:
                    return_dict[lb] = close_np[e] / close_np[e - lb] - 1.0

            # Build composite z-score strictly from the selected lookbacks
            zs = []
            for lb in lookbacks:
                if lb in return_dict:
                    ret = return_dict[lb]
                    ratio = ret / np.where(valid, vol, np.nan)
                    m = np.nanmean(ratio[valid])
                    s = np.nanstd(ratio[valid], ddof=1)
                    if np.isfinite(s) and s > 0:
                        zs.append((ratio - m) / s)

            if zs:
                composite_score = np.nanmean(np.vstack(zs), axis=0)
            else:
                composite_score = np.full(len(cols), np.nan)
            composite_score[~valid] = np.nan

    latest_prices = close_np[e]
    latest_date_str = pd.to_datetime(close_clean.index[e]).strftime("%d-%b-%Y")
    results = []
    for idx, col in enumerate(cols):
        if not valid[idx] or not np.isfinite(composite_score[idx]):
            continue
        results.append({
            "ticker": col,
            "symbol": col.replace(".NS", ""),
            "cmp": round(float(latest_prices[idx]), 2),
            "cmp_date": latest_date_str,
            "ret_3m_%": round(float(return_dict[63][idx] * 100), 1) if 63 in return_dict else 0.0,
            "ret_6m_%": round(float(return_dict[126][idx] * 100), 1) if 126 in return_dict else 0.0,
            "ret_9m_%": round(float(return_dict[189][idx] * 100), 1) if 189 in return_dict else 0.0,
            "vol_ann_%": round(float(vol[idx] * 100), 1),
            "score": float(composite_score[idx]),
        })

    if not results:
        return pd.DataFrame(columns=rank_cols)

    rank_df = pd.DataFrame(results)
    rank_df = rank_df.sort_values(by="score", ascending=False).reset_index(drop=True)
    rank_df["rank"] = rank_df.index + 1
    return rank_df


def clean_numeric_series(series):
    """Parse formatted currency/number cells (e.g. 'Rs 1,234.50', '₹280') to floats."""
    cleaned = (
        series.astype(str)
        .str.replace(r"[₹$,\s]", "", regex=True)
        .str.replace(r"(?i)^rs\.?", "", regex=True)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def parse_buy_date_value(val):
    """Parse a single buy-date cell cleanly, supporting DD/MM/YYYY, YYYY-MM-DD, and Excel dates."""
    if pd.isna(val):
        return pd.NaT
    if isinstance(val, (pd.Timestamp, datetime.date, datetime.datetime)):
        return pd.to_datetime(val)
    text = str(val).strip()
    if not text or text.lower() in ("nan", "none", "null", "-", "na"):
        return pd.NaT
    # Explicit ISO YYYY-MM-DD / YYYY/MM/DD keeps month before day; otherwise default dayfirst=True (DD/MM/YYYY)
    dayfirst = not bool(re.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}", text))
    return pd.to_datetime(text, dayfirst=dayfirst, errors="coerce")


def detect_holdings_columns(columns):
    """
    Identify symbol, shares, buy-price, and buy-date columns safely without matching date
    or total-value columns as buy price.
    """
    cols = list(columns)
    non_price_words = ("date", "time", "day", "qty", "share", "rank", "pnl", "p&l", "value", "amount", "total")

    sym_col = next(
        (c for c in cols if any(k in c.lower() for k in ("sym", "stock", "ticker", "scrip"))
         and "date" not in c.lower()),
        None,
    )
    sh_col = next(
        (c for c in cols if any(k in c.lower() for k in ("share", "qty", "quantity"))
         and "date" not in c.lower()),
        None,
    )

    # Prefer explicit buy/avg price column names first, avoiding date columns
    price_candidates = [c for c in cols if not any(w in c.lower() for w in non_price_words)]
    px_col = None
    for kw in ("buy price", "buy_price", "avg price", "avg_price", "cost price", "buy avg", "avg", "price", "rate", "cost", "buy"):
        match = next((c for c in price_candidates if kw in c.lower()), None)
        if match is not None:
            px_col = match
            break

    # Detect Buy Date column while ignoring CMP/rebalance dates
    dt_exclude = ("cmp", "close", "rebal", "as of", "as_of")
    dt_candidates = [c for c in cols if not any(ex in c.lower() for ex in dt_exclude)]
    dt_col = None
    for kw in ("buy date", "buy_date", "purchase date", "entry date", "trade date", "order date", "acquired", "date"):
        match = next((c for c in dt_candidates if kw in c.lower()), None)
        if match is not None:
            dt_col = match
            break

    return sym_col, sh_col, px_col, dt_col


def normalize_holdings_df(df):
    """
    Validate, clean, and consolidate uploaded/pasted portfolio rows by symbol.
    Returns (normalized_df, quantities_provided).
    """
    sym_col, sh_col, px_col, dt_col = detect_holdings_columns(df.columns)
    if sym_col is None:
        raise ValueError("Uploaded file must contain a 'Symbol' or 'Stock' column.")

    work = df.copy()
    raw_sym = work[sym_col]
    valid_mask = raw_sym.notna()
    work = work[valid_mask].copy()
    work["symbol"] = (
        work[sym_col]
        .astype(str)
        .str.strip()
        .str.upper()
        .str.replace(r"\.(NS|BO)$", "", regex=True)
    )
    work = work[(work["symbol"] != "") & (~work["symbol"].isin(["NAN", "NONE", "NULL"]))]

    if work.empty:
        return pd.DataFrame(columns=["symbol", "shares", "buy_price", "has_buy_price", "buy_date"]), False

    if sh_col is not None:
        parsed_sh = clean_numeric_series(work[sh_col]).fillna(0.0)
        work["shares"] = np.where(parsed_sh > 0, parsed_sh.round().astype(int), 0)
        quantities_provided = bool((work["shares"] > 0).any())
        if not quantities_provided:
            work["shares"] = 1
    else:
        work["shares"] = 1
        quantities_provided = False

    if px_col is not None:
        parsed_px = clean_numeric_series(work[px_col])
        work["buy_price"] = np.where(parsed_px.notna() & (parsed_px > 0), parsed_px, np.nan)
    else:
        work["buy_price"] = np.nan

    if dt_col is not None:
        work["buy_date"] = work[dt_col].apply(parse_buy_date_value)
    else:
        work["buy_date"] = pd.NaT

    # Consolidate duplicate lots of the same symbol (sum shares, weighted avg cost, earliest buy date)
    consolidated = []
    for sym, grp in work.groupby("symbol", sort=False):
        sh_vals = grp["shares"].astype(float)
        total_sh = int(sh_vals.sum())
        has_bp = grp["buy_price"].notna() & (sh_vals > 0)
        if has_bp.all() and total_sh > 0:
            w_bp = float((grp["buy_price"] * sh_vals).sum() / total_sh)
            bp_out = round(w_bp, 2)
            has_bp_flag = True
        elif has_bp.any():
            bp_out = round(float(grp.loc[has_bp, "buy_price"].mean()), 2)
            has_bp_flag = True
        else:
            bp_out = np.nan
            has_bp_flag = False
        valid_dts = grp["buy_date"].dropna()
        earliest_dt = valid_dts.min() if not valid_dts.empty else pd.NaT
        consolidated.append({
            "symbol": sym,
            "shares": max(1, total_sh) if quantities_provided else 1,
            "buy_price": bp_out,
            "has_buy_price": has_bp_flag,
            "buy_date": earliest_dt,
        })

    return pd.DataFrame(consolidated), quantities_provided


def build_raw_cmp_lookup(close_df):
    """Return latest valid close price mapping for ALL symbols in close_df (including liquidity-filtered)."""
    if close_df is None or close_df.empty:
        return {}, set()
    latest = close_df.sort_index().ffill(limit=5).iloc[-1]
    lookup = {}
    universe = set()
    for col, val in latest.items():
        sym = str(col).replace(".NS", "").upper()
        universe.add(sym)
        if pd.notna(val) and float(val) > 0:
            lookup[sym] = round(float(val), 2)
    return lookup, universe


def reconcile_holdings(
    holdings_df,
    rank_df,
    name_mapping,
    capital=50000.0,
    n_hold=5,
    exit_rank=15,
    raw_cmp_lookup=None,
    universe_symbols=None,
    quantities_provided=True,
    idle_cash=None,
    as_of_date=None,
    default_buy_date=None,
):
    """
    Reconcile existing holdings against target momentum ranks:
    - HOLD if rank <= exit_rank
    - SELL otherwise (using actual market price even if liquidity-excluded)
    - Calculate Buy Date & Days Held relative to as_of_date
    - BUY top replacement stocks using freed cash + remaining idle cash
      (never immediately re-buying a stock sold in the same rebalance).
    Returns (orders_df, summary_dict).
    """
    raw_cmp_lookup = raw_cmp_lookup or {}
    universe_symbols = universe_symbols or set()

    rank_lookup = dict(zip(rank_df["symbol"], rank_df["rank"]))
    cmp_lookup = dict(zip(rank_df["symbol"], rank_df["cmp"]))
    date_lookup = dict(zip(rank_df["symbol"], rank_df["cmp_date"])) if "cmp_date" in rank_df.columns else {}
    latest_date_str = (
        str(rank_df["cmp_date"].iloc[0])
        if ("cmp_date" in rank_df.columns and not rank_df.empty)
        else datetime.datetime.today().strftime("%d-%b-%Y")
    )
    eval_ts = pd.to_datetime(as_of_date if as_of_date is not None else latest_date_str, errors="coerce")
    if pd.isna(eval_ts):
        eval_ts = pd.Timestamp.today()
    eval_ts = eval_ts.normalize()
    default_buy_ts = parse_buy_date_value(default_buy_date) if default_buy_date is not None else pd.NaT

    decisions = []
    retained_symbols = set()
    sold_symbols = set()
    kept_curr_val = 0.0
    freed_cash = 0.0
    total_invested_with_cost = 0.0
    held_days_list = []
    all_have_buy_price = bool(not holdings_df.empty and holdings_df["has_buy_price"].all())

    for _, row in holdings_df.iterrows():
        sym = str(row["symbol"]).strip().upper()
        sh = int(row["shares"]) if quantities_provided else 1
        has_bp = bool(row.get("has_buy_price", pd.notna(row.get("buy_price"))))
        raw_bp = row.get("buy_price", np.nan)
        row_buy_ts = row.get("buy_date", pd.NaT)
        if pd.isna(row_buy_ts):
            row_buy_ts = default_buy_ts
        else:
            row_buy_ts = pd.to_datetime(row_buy_ts, errors="coerce")

        if pd.notna(row_buy_ts):
            row_buy_ts = row_buy_ts.normalize()
            buy_date_str = row_buy_ts.strftime("%d-%b-%Y")
            days_held = int((eval_ts - row_buy_ts).days)
            held_days_list.append(days_held)
        else:
            buy_date_str = "-"
            days_held = "-"

        ranked_cmp = cmp_lookup.get(sym)
        fallback_cmp = raw_cmp_lookup.get(sym)
        curr_cmp = ranked_cmp if ranked_cmp is not None else fallback_cmp
        curr_rank = rank_lookup.get(sym)
        curr_date = date_lookup.get(sym, latest_date_str)

        if has_bp and pd.notna(raw_bp) and float(raw_bp) > 0:
            bp = float(raw_bp)
        else:
            bp = curr_cmp if curr_cmp is not None else 0.0

        if curr_cmp is not None:
            eval_cmp = float(curr_cmp)
            curr_val = round(sh * eval_cmp, 2)
            inv_val = round(sh * bp, 2)
            pnl = round(curr_val - inv_val, 2) if has_bp else 0.0
            pnl_pct = round((pnl / inv_val) * 100, 2) if (has_bp and inv_val > 0) else 0.0
        else:
            eval_cmp = bp
            curr_val = round(sh * bp, 2) if bp > 0 else 0.0
            inv_val = curr_val
            pnl = 0.0
            pnl_pct = 0.0

        if curr_rank is not None and curr_rank <= exit_rank:
            action = "HOLD"
            status = f"✅ Keep (Rank #{curr_rank} <= Buffer #{exit_rank})"
            retained_symbols.add(sym)
            if quantities_provided:
                kept_curr_val += curr_val
                if has_bp:
                    total_invested_with_cost += inv_val
        else:
            action = "SELL"
            sold_symbols.add(sym)
            if curr_rank is not None:
                status = f"🔴 Exit (Rank #{curr_rank} fell below #{exit_rank})"
            elif sym in universe_symbols or fallback_cmp is not None:
                status = "🔴 Exit (Excluded by liquidity/history filter)"
            else:
                status = "🔴 Exit (Not found in Nifty 500 universe)"

            if quantities_provided:
                freed_cash += curr_val
                if has_bp:
                    total_invested_with_cost += inv_val

        decisions.append({
            "action": action,
            "symbol": sym,
            "company": name_mapping.get(sym, sym),
            "rank": int(curr_rank) if curr_rank is not None else "Out",
            "buy_date": buy_date_str,
            "days_held": days_held,
            "buy_price": round(bp, 2),
            "cmp": round(eval_cmp, 2),
            "cmp_date": curr_date,
            "shares": sh if quantities_provided else "-",
            "invested": inv_val if quantities_provided else 0.0,
            "est_value": curr_val if quantities_provided else 0.0,
            "pnl": pnl if quantities_provided else 0.0,
            "pnl_%": pnl_pct if quantities_provided else 0.0,
            "reason": status,
        })

    num_retained = len(retained_symbols)
    slots_to_fill = max(0, int(n_hold) - num_retained)

    if quantities_provided or holdings_df.empty:
        if idle_cash is not None:
            unallocated_cash = max(0.0, float(idle_cash))
        elif holdings_df.empty:
            unallocated_cash = float(capital)
        elif all_have_buy_price:
            unallocated_cash = max(0.0, float(capital) - total_invested_with_cost)
        else:
            # Cost basis unknown: only deploy surplus above current portfolio market value
            unallocated_cash = max(0.0, float(capital) - (kept_curr_val + freed_cash))
        total_buy_budget = freed_cash + unallocated_cash
        slot_budget = (total_buy_budget / slots_to_fill) if slots_to_fill > 0 else 0.0
    else:
        # Quick symbol-only paste: size replacement candidates using standard target slot budget
        unallocated_cash = 0.0
        slot_budget = float(capital) / float(n_hold) if n_hold > 0 else 0.0
        total_buy_budget = slot_budget * slots_to_fill

    new_buys = []
    actual_buy_spend = 0.0
    for _, row in rank_df.iterrows():
        if len(new_buys) >= slots_to_fill:
            break
        sym = row["symbol"]
        cmp_val = float(row["cmp"])
        if sym in retained_symbols or sym in sold_symbols:
            continue
        if cmp_val <= 0 or cmp_val > slot_budget:
            continue
        shares_to_buy = int(slot_budget // cmp_val)
        if shares_to_buy < 1:
            continue

        est_invest = round(shares_to_buy * cmp_val, 2)
        actual_buy_spend += est_invest
        new_buys.append({
            "action": "BUY",
            "symbol": sym,
            "company": name_mapping.get(sym, sym),
            "rank": int(row["rank"]),
            "buy_date": "-",
            "days_held": "-",
            "buy_price": cmp_val,
            "cmp": cmp_val,
            "cmp_date": row.get("cmp_date", latest_date_str),
            "shares": shares_to_buy,
            "invested": est_invest,
            "est_value": est_invest,
            "pnl": 0.0,
            "pnl_%": 0.0,
            "reason": f"🔵 New Entrant (Rank #{int(row['rank'])}, Score: {row['score']:.2f})",
        })

    orders_df = pd.DataFrame(decisions + new_buys)
    if quantities_provided or holdings_df.empty:
        remaining_cash = max(0.0, round(total_buy_budget - actual_buy_spend, 2))
        equity_value = round(kept_curr_val + actual_buy_spend, 2)
        portfolio_value = round(equity_value + remaining_cash, 2)
    else:
        remaining_cash = 0.0
        equity_value = round(actual_buy_spend, 2)
        portfolio_value = equity_value

    summary = {
        "latest_date_str": latest_date_str,
        "retained_count": num_retained,
        "open_slots": slots_to_fill,
        "kept_value": round(kept_curr_val, 2),
        "freed_cash": round(freed_cash, 2),
        "unallocated_cash": round(unallocated_cash, 2),
        "total_buy_budget": round(total_buy_budget, 2),
        "slot_budget": round(slot_budget, 2),
        "actual_buy_spend": round(actual_buy_spend, 2),
        "remaining_cash": remaining_cash,
        "equity_value": equity_value,
        "portfolio_value": portfolio_value,
        "total_invested_with_cost": round(total_invested_with_cost, 2),
        "quantities_provided": quantities_provided,
        "avg_days_held": round(float(np.mean(held_days_list)), 1) if held_days_list else None,
    }
    return orders_df, summary


def load_current_portfolio():
    if not os.path.exists(PORTFOLIO_FILE):
        return pd.DataFrame(columns=["symbol", "ticker", "shares", "avg_price", "invested"])
    return pd.read_csv(PORTFOLIO_FILE)


def save_current_portfolio(df):
    df.to_csv(PORTFOLIO_FILE, index=False)
    print(f"[✓] Saved updated portfolio to {PORTFOLIO_FILE}")


def generate_rebalance_orders(
    rank_df,
    name_mapping,
    capital=50000,
    n_hold=10,
    exit_rank=40,
    close_df=None,
    idle_cash=None,
):
    """Evaluate holdings in current_portfolio.csv against new ranks and size replacements."""
    current_df = load_current_portfolio()
    if current_df.empty:
        holdings_norm = pd.DataFrame(columns=["symbol", "shares", "buy_price", "has_buy_price", "buy_date"])
        qty_flag = True
    else:
        holdings_norm, qty_flag = normalize_holdings_df(current_df)

    raw_cmp_lookup, universe_syms = build_raw_cmp_lookup(close_df)
    orders_df, summary = reconcile_holdings(
        holdings_df=holdings_norm,
        rank_df=rank_df,
        name_mapping=name_mapping,
        capital=capital,
        n_hold=n_hold,
        exit_rank=exit_rank,
        raw_cmp_lookup=raw_cmp_lookup,
        universe_symbols=universe_syms,
        quantities_provided=qty_flag,
        idle_cash=idle_cash,
    )

    print("\n" + "=" * 90)
    print(
        f"REBALANCE SUMMARY: Target Holdings = {n_hold} | Retained = {summary['retained_count']} "
        f"| Open Slots = {summary['open_slots']}"
    )
    print(
        f"Kept Equity = Rs {summary['kept_value']:,.0f} | Freed Cash = Rs {summary['freed_cash']:,.0f} "
        f"| Capital for New Buys = Rs {summary['total_buy_budget']:,.0f}"
    )
    if summary["open_slots"] > 0:
        print(f"Budget per new slot = ~Rs {summary['slot_budget']:,.0f}")
    print("=" * 90)
    return orders_df, rank_df


def generate_monthly_dates(index, start_year, end_year, day=21, holiday_rule="forward"):
    """Generate sorted deduplicated trading dates matching the target calendar day each month."""
    dates = []
    for y in range(start_year, end_year + 1):
        for m in range(1, 13):
            target = pd.to_datetime(f"{y}-{m:02d}-{day:02d}")
            if target > index[-1]:
                break
            dt = resolve_trading_date(index, target, rule=holiday_rule)
            if dt is not None:
                dates.append(dt)
    return sorted(list(set(dates)))


def run_calendar_backtest(
    close_df,
    volume_df,
    bench_series,
    rebal_dates,
    capital=50000.0,
    n_hold=5,
    exit_rank=15,
    lookbacks=(63, 126, 189),
    slippage=0.003,
    dp_charge=16.0,
):
    """
    Shared calendar-day monthly backtest simulator with whole-share sizing,
    slippage + DP fee, full profit reinvestment, and chained Dec-to-Dec yearly returns.
    """
    close_clean = close_df.sort_index().ffill(limit=5)
    vol_clean = volume_df.reindex(index=close_clean.index, columns=close_clean.columns)
    cash = float(capital)
    holdings = {}
    trades = []
    monthly_records = []

    for dt in rebal_dates:
        act_str = dt.strftime("%d-%b-%Y")
        sub_c = close_clean.loc[:dt]
        sub_v = vol_clean.loc[:dt]

        r_df = compute_momentum_ranks(sub_c, sub_v, lookbacks=lookbacks)
        rank_map = dict(zip(r_df["symbol"], r_df["rank"]))
        cmp_map = dict(zip(r_df["symbol"], r_df["cmp"]))
        ticker_map = dict(zip(r_df["symbol"], r_df["ticker"]))

        sells_count = 0
        sold_syms = set()
        for sym in list(holdings.keys()):
            rk = rank_map.get(sym, 9999)
            if rk > exit_rank:
                tkr = holdings[sym]["ticker"]
                fallback_px = float(sub_c.loc[dt, tkr]) if (tkr in sub_c.columns and pd.notna(sub_c.loc[dt, tkr])) else holdings[sym]["cost"]
                curr_px = float(cmp_map.get(sym, fallback_px))
                gross = holdings[sym]["shares"] * curr_px
                net = gross * (1.0 - slippage) - dp_charge
                pnl = net - (holdings[sym]["shares"] * holdings[sym]["cost"])
                cash += net
                sells_count += 1
                sold_syms.add(sym)
                trades.append({
                    "date": act_str,
                    "action": "SELL",
                    "symbol": sym,
                    "rank": rk,
                    "price": curr_px,
                    "shares": holdings[sym]["shares"],
                    "pnl": pnl,
                })
                del holdings[sym]

        slots = n_hold - len(holdings)
        slot_budget = cash / slots if slots > 0 else 0.0
        buys_count = 0
        for _, row in r_df.iterrows():
            if buys_count >= slots:
                break
            sym = row["symbol"]
            if sym in holdings or sym in sold_syms:
                continue
            px = float(row["cmp"])
            if px <= 0 or px > slot_budget:
                continue
            sh = int(slot_budget // (px * (1.0 + slippage)))
            if sh < 1:
                continue
            cost = sh * px * (1.0 + slippage)
            cash -= cost
            holdings[sym] = {"shares": sh, "cost": px, "ticker": ticker_map.get(sym, sym + ".NS")}
            buys_count += 1
            trades.append({
                "date": act_str,
                "action": "BUY",
                "symbol": sym,
                "rank": int(row["rank"]),
                "price": px,
                "shares": sh,
                "pnl": 0.0,
            })

        port_val = cash + sum(
            h["shares"] * float(close_clean.loc[dt, h["ticker"]])
            for h in holdings.values()
            if h["ticker"] in close_clean.columns and pd.notna(close_clean.loc[dt, h["ticker"]])
        )
        b_val = float(bench_series.loc[dt]) if bench_series is not None and dt in bench_series.index else 0.0

        monthly_records.append({
            "Date": dt,
            "DateStr": act_str,
            "Year": dt.year,
            "Month": dt.strftime("%b"),
            "YearMonth": dt.strftime("%Y-%m"),
            "Portfolio Value": round(port_val),
            "Cash": round(cash),
            "Active": len(holdings),
            "Sells": sells_count,
            "Buys": buys_count,
            "Bench Close": b_val,
        })

    df_m = pd.DataFrame(monthly_records)
    if not df_m.empty:
        df_m["Monthly Return %"] = (df_m["Portfolio Value"].pct_change() * 100).round(1).fillna(0.0)
        first_bench = df_m["Bench Close"].iloc[0]
        if first_bench > 0:
            df_m["Nifty 500 Value"] = ((df_m["Bench Close"] / first_bench) * capital).round()
            df_m["Bench Return %"] = (df_m["Nifty 500 Value"].pct_change() * 100).round(1).fillna(0.0)
        else:
            df_m["Nifty 500 Value"] = capital
            df_m["Bench Return %"] = 0.0

    # Chained calendar-year returns: Dec prior year -> Dec current year (Year 1 starts from initial capital)
    yearly_rows = []
    if not df_m.empty:
        prev_val = float(capital)
        prev_b = float(df_m["Nifty 500 Value"].iloc[0])
        for yr, grp in df_m.groupby("Year", sort=True):
            end_v = float(grp["Portfolio Value"].iloc[-1])
            yr_ret = ((end_v / prev_val) - 1.0) * 100 if prev_val > 0 else 0.0
            b_end = float(grp["Nifty 500 Value"].iloc[-1])
            b_ret = ((b_end / prev_b) - 1.0) * 100 if prev_b > 0 else 0.0
            yearly_rows.append({
                "Year": int(yr),
                "Start Value (₹)": round(prev_val),
                "End Value (₹)": round(end_v),
                "Strategy Return %": round(yr_ret, 1),
                "Nifty 500 Return %": round(b_ret, 1),
                "Outperformance %": round(yr_ret - b_ret, 1),
                "Total Trades": int(grp["Sells"].sum() + grp["Buys"].sum()),
            })
            prev_val = end_v
            prev_b = b_end

    return df_m, pd.DataFrame(yearly_rows), pd.DataFrame(trades)


def build_committed_portfolio_df(orders_df, existing_cost_map=None, existing_date_map=None):
    """Build updated portfolio holdings while preserving original buy price and buy date for HOLD stocks."""
    existing_cost_map = existing_cost_map or {}
    existing_date_map = existing_date_map or {}
    new_portfolio = []
    for _, r in orders_df.iterrows():
        if r["action"] in ("HOLD", "BUY"):
            sym = str(r["symbol"]).upper()
            sh = int(r["shares"])
            if r["action"] == "HOLD":
                orig_bp = existing_cost_map.get(sym, r.get("buy_price", r["cmp"]))
                avg_px = float(orig_bp) if pd.notna(orig_bp) and float(orig_bp) > 0 else float(r["cmp"])
                orig_dt = existing_date_map.get(sym, r.get("buy_date", "-"))
                buy_dt = orig_dt if pd.notna(orig_dt) and str(orig_dt).strip() not in ("", "nan", "-") else r.get("cmp_date", "-")
            else:
                avg_px = float(r["cmp"])
                buy_dt = r.get("cmp_date", datetime.datetime.today().strftime("%d-%b-%Y"))
            new_portfolio.append({
                "symbol": sym,
                "company": r["company"],
                "ticker": f"{sym}.NS",
                "buy_date": buy_dt,
                "shares": sh,
                "avg_price": round(avg_px, 2),
                "invested": round(sh * avg_px, 2),
            })
    return pd.DataFrame(new_portfolio)


def parse_lookbacks_arg(spec):
    """Parse CLI lookback string like '63,126,189' or '3M,6M,9M' into trading-day tuple."""
    alias = {"3M": 63, "6M": 126, "9M": 189, "12M": 252}
    out = []
    for part in re.split(r"[,\s+]+", str(spec).strip().upper()):
        if not part:
            continue
        out.append(alias[part] if part in alias else int(part))
    return tuple(out) if out else (63, 126, 189)


def main():
    parser = argparse.ArgumentParser(description="Nifty 500 Monthly Momentum Screener")
    parser.add_argument("--universe", default=DEFAULT_UNIVERSE, help="Path to Nifty 500 CSV")
    parser.add_argument("--capital", type=float, default=50000, help="Total portfolio capital (Rs)")
    parser.add_argument("--n-hold", type=int, default=5, help="Number of stocks to hold (default 5)")
    parser.add_argument("--exit-rank", type=int, default=15, help="Exit buffer rank threshold (default 15)")
    parser.add_argument("--lookbacks", default="63,126,189", help="Comma-separated lookbacks (e.g. 63,126,189 or 3M,6M,9M)")
    parser.add_argument("--idle-cash", type=float, default=None, help="Optional extra broker idle cash (Rs)")
    parser.add_argument("--init", action="store_true", help="Reset current_portfolio.csv and start fresh")
    parser.add_argument("--commit", action="store_true", help="Save the resulting portfolio to current_portfolio.csv")
    parser.add_argument("--refresh", action="store_true", help="Force fresh download from Yahoo Finance")
    args = parser.parse_args()

    lbs = parse_lookbacks_arg(args.lookbacks)
    print("[*] Starting Nifty 500 Momentum Monthly Screener")
    tickers, name_mapping = load_universe(args.universe)
    print(f"[*] Universe loaded: {len(tickers)} symbols from {args.universe}")

    close_df, volume_df = load_or_fetch_prices(tickers, refresh=args.refresh)
    print(f"[*] Price data loaded: {close_df.shape[0]} trading days, latest date: {close_df.index[-1].date()}")

    rank_df = compute_momentum_ranks(close_df, volume_df, lookbacks=lbs)
    print(f"[*] Computed momentum scores for {len(rank_df)} eligible stocks (lookbacks={lbs}).")

    today_str = datetime.datetime.today().strftime("%Y-%m-%d")
    rank_file = os.path.join(BASE_DIR, f"nifty500_momentum_rank_{today_str}.csv")
    rank_df.to_csv(rank_file, index=False)
    print(f"[✓] Saved full momentum ranking to {rank_file}")

    existing_cost_map = {}
    existing_date_map = {}
    if args.init and os.path.exists(PORTFOLIO_FILE):
        print(f"[*] Resetting existing {PORTFOLIO_FILE} for initial portfolio creation...")
        os.remove(PORTFOLIO_FILE)
    elif os.path.exists(PORTFOLIO_FILE):
        prev_df = load_current_portfolio()
        if not prev_df.empty and {"symbol", "avg_price"}.issubset(prev_df.columns):
            syms_u = prev_df["symbol"].astype(str).str.strip().str.upper()
            existing_cost_map = dict(zip(syms_u, prev_df["avg_price"]))
            if "buy_date" in prev_df.columns:
                existing_date_map = dict(zip(syms_u, prev_df["buy_date"]))

    orders_df, _ = generate_rebalance_orders(
        rank_df,
        name_mapping,
        capital=args.capital,
        n_hold=args.n_hold,
        exit_rank=args.exit_rank,
        close_df=close_df,
        idle_cash=args.idle_cash,
    )

    order_file = os.path.join(BASE_DIR, f"rebalance_orders_{today_str}.csv")
    orders_df.to_csv(order_file, index=False)
    print(f"\n[✓] Generated Rebalance Orders Sheet: {order_file}\n")

    display_cols = ["action", "symbol", "company", "rank", "buy_date", "days_held", "cmp", "cmp_date", "shares", "est_value", "reason"]
    print(orders_df[display_cols].to_string(index=False))

    if args.commit:
        save_current_portfolio(build_committed_portfolio_df(orders_df, existing_cost_map, existing_date_map))


if __name__ == "__main__":
    main()
