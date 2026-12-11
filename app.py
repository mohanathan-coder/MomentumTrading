#!/usr/bin/env python3
"""
Nifty 500 Momentum Stock Screener & Portfolio Reconciler
========================================================
Interactive momentum trading web app.
Features:
- Automated reconciliation of your bought stocks from Excel / CSV.
- Classifies each holding into HOLD, SELL, or NEW BUY with whole-share sizing.
- Multi-timeframe momentum scoring (3M, 6M, 9M).
- As-of date selector for any past or present market close.
"""

import os
import datetime
import pandas as pd
import numpy as np
import streamlit as st

import momentum_screener as ms

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(
    page_title="Nifty 500 Momentum & Reconciler",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("📈 Nifty 500 Momentum Trading & Reconciler")
st.caption("Quantitative Multi-Timeframe Momentum • Portfolio Reconciliation & Rebalance Engine")

# --------------------------------------------------------------------------- #
# Sidebar Inputs with 1-Click Presets
# --------------------------------------------------------------------------- #
st.sidebar.header("🎯 Strategy Presets")
preset = st.sidebar.selectbox(
    "Choose Preset or Custom:",
    [
        "Preset 1: ₹50k Capital (5 Stocks, Buffer 15)",
        "Preset 2: ₹100k Capital (10 Stocks, Buffer 40)",
        "Custom Configuration"
    ]
)

if preset.startswith("Preset 1"):
    default_cap = 50000
    default_n = 5
    default_buf = 15
elif preset.startswith("Preset 2"):
    default_cap = 100000
    default_n = 10
    default_buf = 40
else:
    default_cap = 50000
    default_n = 10
    default_buf = 40

st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Screener Settings")
capital = st.sidebar.number_input("Total Capital (₹)", min_value=10000, max_value=50000000, value=default_cap, step=10000)
n_hold = st.sidebar.slider("Number of Stocks to Hold", min_value=3, max_value=30, value=default_n)
exit_rank = st.sidebar.slider(
    "Exit Buffer Rank Threshold",
    min_value=10,
    max_value=100,
    value=default_buf,
    help="Hold current stocks if rank is within this threshold to avoid excessive churn."
)

if exit_rank < n_hold:
    st.sidebar.warning(
        f"⚠️ Exit Buffer ({exit_rank}) is below Target Stocks ({n_hold}). "
        "Any stock exited for exceeding buffer will not be immediately re-bought on the same rebalance."
    )

# Lookback Selection Section
st.sidebar.markdown("---")
st.sidebar.subheader("⏳ Momentum Lookbacks (3M, 6M, 9M)")
st.sidebar.caption("Check which timeframes to use in ranking:")
col_lb1, col_lb2, col_lb3 = st.sidebar.columns(3)
with col_lb1:
    use_3m = st.checkbox("3M", value=True, help="3-Month return (63 trading days)")
with col_lb2:
    use_6m = st.checkbox("6M", value=True, help="6-Month return (126 trading days)")
with col_lb3:
    use_9m = st.checkbox("9M", value=True, help="9-Month return (189 trading days)")

selected_lbs = []
lb_labels = []
if use_3m:
    selected_lbs.append(63)
    lb_labels.append("3M")
if use_6m:
    selected_lbs.append(126)
    lb_labels.append("6M")
if use_9m:
    selected_lbs.append(189)
    lb_labels.append("9M")

if not selected_lbs:
    st.sidebar.error("⚠️ Please check at least one lookback window (3M, 6M, or 9M)!")
    st.stop()

lookback_tag = " + ".join(lb_labels)

# Date Input Section in Sidebar
st.sidebar.markdown("---")
st.sidebar.subheader("📅 Closing Price Date (As of Date)")
use_custom_date = st.sidebar.checkbox(
    "Input Specific Closing Date",
    value=False,
    help="Check this to evaluate as of any historical date (e.g. 21/10/2026)"
)

refresh_data = st.sidebar.button("🔄 Force Refresh Market Data from NSE")


# Fast Cached Data Loader (auto-refreshes stale disk cache inside ms.load_or_fetch_prices)
@st.cache_data(ttl=3600, show_spinner=False)
def load_raw_data(force_refresh=False):
    tickers, name_mapping = ms.load_universe(ms.DEFAULT_UNIVERSE)
    close_df, volume_df = ms.load_or_fetch_prices(tickers, refresh=force_refresh)
    return close_df, volume_df, name_mapping


if refresh_data:
    st.cache_data.clear()

with st.spinner("Loading market data & calculating momentum ranks..."):
    close_df, volume_df, name_mapping = load_raw_data(force_refresh=refresh_data)

if refresh_data:
    latest_dt_loaded = pd.to_datetime(close_df.index[-1]).date().strftime("%d-%b-%Y")
    st.sidebar.success(f"Market data synced (latest close: {latest_dt_loaded})")

min_idx = min(252, max(0, len(close_df) - 1))
min_valid_dt = pd.to_datetime(close_df.index[min_idx]).date()
max_valid_dt = pd.to_datetime(close_df.index[-1]).date()

if use_custom_date:
    selected_date = st.sidebar.date_input(
        "Select Closing Date",
        value=max_valid_dt,
        min_value=min_valid_dt,
        max_value=max_valid_dt,
        format="DD/MM/YYYY",
        help=f"Available dates with full lookback: {min_valid_dt.strftime('%d/%m/%Y')} to {max_valid_dt.strftime('%d/%m/%Y')}"
    )
    st.sidebar.caption(f"🗓️ *Available range: {min_valid_dt.strftime('%d/%m/%Y')} to {max_valid_dt.strftime('%d/%m/%Y')}*")
else:
    selected_date = None

# Slice data to target date if requested (point-in-time <= target date)
if selected_date:
    resolved_dt = ms.resolve_trading_date(close_df.index, selected_date, rule="backward")
    if resolved_dt is None:
        st.error("⚠️ No trading data found on or before the selected date.")
        st.stop()
    sliced_close = close_df.loc[:resolved_dt]
    sliced_volume = volume_df.loc[:resolved_dt]
    min_required = max(max(selected_lbs) + 1, 200)
    if len(sliced_close) < min_required:
        st.error(
            f"⚠️ Need at least {min_required} trading days of market data before {selected_date.strftime('%d/%m/%Y')}. "
            f"Please choose a date between {min_valid_dt.strftime('%d/%m/%Y')} and {max_valid_dt.strftime('%d/%m/%Y')}."
        )
        st.stop()
else:
    sliced_close = close_df
    sliced_volume = volume_df

rank_df = ms.compute_momentum_ranks(sliced_close, sliced_volume, lookbacks=tuple(selected_lbs))
raw_cmp_lookup, universe_syms = ms.build_raw_cmp_lookup(sliced_close)

actual_trading_dt = pd.to_datetime(sliced_close.index[-1]).date()
cmp_date_str = actual_trading_dt.strftime("%d-%b-%Y")

# Info Banner
b1, b2, b3 = st.columns([1, 1, 1])
with b1:
    if selected_date and selected_date != actual_trading_dt:
        st.info(f"📅 **Price As Of:** **`{cmp_date_str}`** *(Nearest prior trading close)*")
    else:
        st.info(f"📅 **Price Data As Of:** **`{cmp_date_str}`** *(NSE Closing)*")
with b2:
    slot_budget = capital / n_hold
    st.info(f"💰 **Budget Per Stock:** **`₹{slot_budget:,.2f}`** *(₹{capital:,.0f} ÷ {n_hold})*")
with b3:
    st.info(f"⏳ **Ranking Blend:** **`{lookback_tag}`** *(Buffer: Rank {exit_rank})*")

# --------------------------------------------------------------------------- #
# Stock Sizing Algorithm (Top Stocks for Fresh Allocation)
# --------------------------------------------------------------------------- #
allocations = []
skipped_stocks = []

for _, row in rank_df.iterrows():
    if len(allocations) >= n_hold:
        break
    sym = row["symbol"]
    cmp_val = float(row["cmp"])

    if cmp_val > slot_budget:
        skipped_stocks.append(f"{sym} (₹{cmp_val:,.2f})")
        continue

    shares = int(slot_budget // cmp_val)
    if shares < 1:
        continue

    est_val = round(shares * cmp_val, 2)
    allocations.append({
        "Symbol": sym,
        "Company": name_mapping.get(sym, sym),
        "Rank": int(row["rank"]),
        "CMP (₹)": round(cmp_val, 2),
        "CMP Date": row.get("cmp_date", cmp_date_str),
        "Shares": shares,
        "Est. Investment (₹)": est_val,
        "3M Ret %": row.get("ret_3m_%", 0.0),
        "6M Ret %": row.get("ret_6m_%", 0.0),
        "9M Ret %": row.get("ret_9m_%", 0.0),
        "Score": round(row.get("score", 0.0), 2)
    })

df_portfolio = pd.DataFrame(allocations)
if not df_portfolio.empty:
    df_portfolio.insert(0, "S.No", range(1, len(df_portfolio) + 1))

tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Top Stocks Screener",
    "📋 Buffer Watchlist",
    "🔄 Portfolio Reconciliation",
    "📜 Strategy Rules & Presets"
])

# --------------------------------------------------------------------------- #
# TAB 1: Top Stocks Screener (Fresh Allocation)
# --------------------------------------------------------------------------- #
with tab1:
    if not df_portfolio.empty:
        total_invested = df_portfolio["Est. Investment (₹)"].sum()
        cash_left = max(0.0, capital - total_invested)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Selected Stocks", len(df_portfolio))
        m2.metric("Total Capital", f"₹{capital:,.2f}")
        m3.metric("Total Invested", f"₹{total_invested:,.2f}")
        m4.metric("Unallocated Cash", f"₹{cash_left:,.2f}")

        st.markdown(f"### Top {n_hold} Momentum Stocks Based on **{lookback_tag}** *(As of {cmp_date_str})*")

        st.dataframe(
            df_portfolio.style.format({
                "CMP (₹)": "₹{:.2f}",
                "Est. Investment (₹)": "₹{:.2f}",
                "3M Ret %": "{:.1f}%",
                "6M Ret %": "{:.1f}%",
                "9M Ret %": "{:.1f}%",
                "Score": "{:.2f}"
            }),
            width="stretch",
            hide_index=True
        )

        if skipped_stocks:
            st.caption(
                f"💡 *Note: {len(skipped_stocks)} high-priced stocks skipped because 1 share exceeds slot budget of ₹{slot_budget:,.2f}:* "
                + ", ".join(skipped_stocks[:5])
            )

        csv_portfolio = df_portfolio.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=f"📥 Download Top {n_hold} ({lookback_tag}) CSV",
            data=csv_portfolio,
            file_name=f"momentum_top_{n_hold}_{lookback_tag.replace(' + ', '_')}_{cmp_date_str}.csv",
            mime="text/csv"
        )
    else:
        st.warning("No stocks fit within the selected budget. Try increasing total capital or reducing the number of stocks.")

# --------------------------------------------------------------------------- #
# TAB 2: Buffer Watchlist (Top Buffer Ranks / Search any stock)
# --------------------------------------------------------------------------- #
with tab2:
    st.subheader(f"Buffer Watchlist (Ranks 1 to {exit_rank} Based on {lookback_tag} as of {cmp_date_str})")
    st.markdown(rf"""
    **How to use with your Google Sheet:**
    1. Check your existing stocks in your Google Sheet.
    2. Search your stock symbol below.
    3. If its rank is **$\le {exit_rank}$**, keep holding it (**HOLD**).
    4. If it has fallen **above Rank {exit_rank}** (or is excluded), exit the stock (**SELL**) and pick a replacement from **Tab 1 (Top Stocks Screener)** or **Tab 3 (Portfolio Reconciliation)**.
    """)

    buffer_df = rank_df[rank_df["rank"] <= exit_rank].copy()
    buffer_display = []
    for _, r in buffer_df.iterrows():
        sym = r["symbol"]
        buffer_display.append({
            "Rank": int(r["rank"]),
            "Symbol": sym,
            "Company": name_mapping.get(sym, sym),
            "CMP (₹)": round(float(r["cmp"]), 2),
            "CMP Date": r.get("cmp_date", cmp_date_str),
            "3M Ret %": r.get("ret_3m_%", 0.0),
            "6M Ret %": r.get("ret_6m_%", 0.0),
            "9M Ret %": r.get("ret_9m_%", 0.0),
            "Score": round(float(r.get("score", 0.0)), 2),
            "Status": f"✅ HOLD (<= {exit_rank})"
        })

    df_buffer = pd.DataFrame(buffer_display)

    search_sym = st.text_input("🔍 Quick Search Symbol in Universe (e.g. INFY, TATAMOTORS, CUPID):").strip().upper().replace(".NS", "")
    if search_sym:
        match = rank_df[rank_df["symbol"] == search_sym]
        if not match.empty:
            m_rank = int(match.iloc[0]["rank"])
            m_cmp = float(match.iloc[0]["cmp"])
            if m_rank <= exit_rank:
                st.success(f"**{search_sym}** was **Rank #{m_rank}** on {cmp_date_str} (CMP: ₹{m_cmp:,.2f}). Result: **KEEP / HOLD** (Rank <= {exit_rank})")
            else:
                st.error(f"**{search_sym}** was **Rank #{m_rank}** on {cmp_date_str} (CMP: ₹{m_cmp:,.2f}). Result: **EXIT / SELL** (Rank fell below {exit_rank})")
        elif search_sym in universe_syms or search_sym in raw_cmp_lookup:
            raw_px = raw_cmp_lookup.get(search_sym)
            px_note = f" (CMP: ₹{raw_px:,.2f})" if raw_px is not None else ""
            st.error(
                f"**{search_sym}** is in the Nifty 500 price universe{px_note}, "
                "but was excluded by the bottom-10% liquidity or lookback history filter. Result: **EXIT / SELL**"
            )
        else:
            st.warning(f"Symbol '{search_sym}' not found in Nifty 500.")

    if not df_buffer.empty:
        st.dataframe(
            df_buffer.style.format({
                "CMP (₹)": "₹{:.2f}",
                "3M Ret %": "{:.1f}%",
                "6M Ret %": "{:.1f}%",
                "9M Ret %": "{:.1f}%",
                "Score": "{:.2f}"
            }),
            width="stretch",
            hide_index=True
        )

        csv_buffer = df_buffer.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=f"📥 Download Full Buffer List (Ranks 1-{exit_rank}) CSV",
            data=csv_buffer,
            file_name=f"momentum_buffer_ranks_1_{exit_rank}_{lookback_tag.replace(' + ', '_')}_{cmp_date_str}.csv",
            mime="text/csv"
        )
    else:
        st.info("No eligible ranked stocks available for the selected date.")

# --------------------------------------------------------------------------- #
# TAB 3: Portfolio Reconciliation Engine (Upload Excel / CSV)
# --------------------------------------------------------------------------- #
with tab3:
    st.subheader(f"Portfolio Reconciliation as of {cmp_date_str}")
    st.markdown(rf"""
    Upload the list of stocks you bought on an earlier date (e.g., **13/09/2026**).
    The engine will compare your stocks against market rankings on **{cmp_date_str}** and classify them into:
    * 🟢 **HOLD:** Rank $\le {exit_rank}$ *(Keep position)*
    * 🔴 **EXIT:** Rank $> {exit_rank}$ or excluded *(Sell at open)*
    * 🔵 **NEW BUY:** Top replacement stocks to fill vacant slots.
    """)

    # Download Sample Excel / CSV Template
    sample_df = pd.DataFrame({
        "Symbol": ["STLTECH", "WELCORP", "HFCL", "CUPID", "LAURUSLABS"],
        "Buy Date": ["13/09/2026", "13/09/2026", "13/09/2026", "13/09/2026", "13/09/2026"],
        "Shares": [11, 3, 42, 35, 5],
        "Buy Price": [897.40, 2676.60, 233.47, 280.00, 1968.16]
    })

    col_up1, col_up2 = st.columns([3, 1])
    with col_up1:
        uploaded_file = st.file_uploader(
            "📤 Upload Your Bought Stocks File (Excel .xlsx or CSV .csv):",
            type=["xlsx", "csv"],
            help="File should have at least a 'Symbol' column. 'Buy Date', 'Shares', and 'Buy Price' columns are optional."
        )
    with col_up2:
        st.write("")
        st.write("")
        sample_csv = sample_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Sample Template (CSV)",
            data=sample_csv,
            file_name="my_bought_stocks_template.csv",
            mime="text/csv",
            help="Click to download a ready-to-fill sample template."
        )

    col_opt1, col_opt2, col_opt3 = st.columns([2, 1, 1])
    with col_opt1:
        with st.expander("Or Paste Stock Symbols Directly (No file required)"):
            manual_symbols = st.text_area(
                "Enter symbols separated by comma or new line:",
                value="",
                placeholder="e.g. STLTECH, WELCORP, HFCL, CUPID, LAURUSLABS"
            )
    with col_opt2:
        use_default_buy_dt = st.checkbox(
            "Input Buy Date",
            value=False,
            help="Check to specify a Buy Date for pasted symbols or rows missing a 'Buy Date' column, used to compute Days Held."
        )
        default_buy_dt_input = None
        if use_default_buy_dt:
            default_buy_dt_input = st.date_input(
                "Buy Date (if not in file)",
                value=actual_trading_dt - datetime.timedelta(days=30),
                min_value=datetime.date(2010, 1, 1),
                max_value=actual_trading_dt,
                format="DD/MM/YYYY"
            )
    with col_opt3:
        override_cash = st.checkbox(
            "Specify Idle Broker Cash",
            value=False,
            help="Check to enter exact uninvested cash in your broker account instead of estimating from Capital."
        )
        idle_cash_input = None
        if override_cash:
            idle_cash_input = st.number_input(
                "Idle Cash in Broker (₹)",
                min_value=0.0,
                max_value=50000000.0,
                value=0.0,
                step=500.0
            )

    raw_user_df = None
    if uploaded_file is not None:
        try:
            if uploaded_file.name.lower().endswith(".xlsx"):
                raw_user_df = pd.read_excel(uploaded_file)
            else:
                raw_user_df = pd.read_csv(uploaded_file)
            st.success(f"✅ Loaded file: `{uploaded_file.name}` ({len(raw_user_df)} rows)")
        except Exception as e:
            st.error(f"Error reading uploaded file: {e}")
    elif manual_symbols.strip():
        syms = [s.strip().upper().replace(".NS", "") for s in manual_symbols.replace("\n", ",").split(",") if s.strip()]
        if syms:
            raw_user_df = pd.DataFrame({"Symbol": syms})

    if raw_user_df is not None and not raw_user_df.empty:
        try:
            holdings_norm, quantities_provided = ms.normalize_holdings_df(raw_user_df)
        except ValueError as err:
            st.error(str(err))
            holdings_norm = pd.DataFrame()
            quantities_provided = False

        if holdings_norm.empty:
            st.warning("No valid stock symbols found in your input.")
        else:
            if not quantities_provided:
                st.info(
                    "💡 *Shares column not provided (Quick Paste / Symbol-only input).* "
                    "Showing rank & HOLD/SELL status for your symbols; NEW BUY quantities are sized using your standard slot budget "
                    f"(₹{capital / n_hold:,.2f} per slot)."
                )

            orders_df, recon_summary = ms.reconcile_holdings(
                holdings_df=holdings_norm,
                rank_df=rank_df,
                name_mapping=name_mapping,
                capital=capital,
                n_hold=n_hold,
                exit_rank=exit_rank,
                raw_cmp_lookup=raw_cmp_lookup,
                universe_symbols=universe_syms,
                quantities_provided=quantities_provided,
                idle_cash=idle_cash_input,
                as_of_date=actual_trading_dt,
                default_buy_date=default_buy_dt_input,
            )

            rank_col_name = f"Rank on {cmp_date_str}"
            display_df = pd.DataFrame({
                "Action": orders_df["action"],
                "Symbol": orders_df["symbol"],
                "Company": orders_df["company"],
                rank_col_name: orders_df["rank"],
                "Buy Date": orders_df["buy_date"],
                "Days Held": orders_df["days_held"],
                "Buy Price (₹)": orders_df["buy_price"],
                "CMP (₹)": orders_df["cmp"],
                "Shares": orders_df["shares"],
                "Invested (₹)": orders_df["invested"],
                "Current Value (₹)": orders_df["est_value"],
                "P&L (₹)": orders_df["pnl"],
                "P&L %": orders_df["pnl_%"],
                "Reason / Status": orders_df["reason"],
            })

            # Avoid mixed int/str dtype errors in Streamlit Arrow serialization
            if (display_df[rank_col_name] == "Out").any():
                display_df[rank_col_name] = display_df[rank_col_name].astype(str)
            if (display_df["Days Held"] == "-").any():
                display_df["Days Held"] = display_df["Days Held"].astype(str)
            if not quantities_provided:
                display_df["Shares"] = display_df["Shares"].astype(str)

            holds = int((display_df["Action"] == "HOLD").sum())
            sells = int((display_df["Action"] == "SELL").sum())
            buys = int((display_df["Action"] == "BUY").sum())
            total_pnl = float(display_df[display_df["Action"].isin(["HOLD", "SELL"])]["P&L (₹)"].sum())
            total_inv_cost = float(recon_summary["total_invested_with_cost"])
            total_pnl_pct = (total_pnl / total_inv_cost * 100) if total_inv_cost > 0 else 0.0

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("🟢 Keep / HOLD", holds)
            m2.metric("🔴 Exit / SELL", sells)
            m3.metric("🔵 New BUYs", buys)
            m4.metric("Portfolio Value", f"₹{recon_summary['portfolio_value']:,.2f}" if quantities_provided else "—")
            m5.metric("Total P&L", f"₹{total_pnl:,.2f}" if quantities_provided else "—", f"{total_pnl_pct:+.2f}%" if quantities_provided else None)

            caption_parts = []
            if recon_summary.get("avg_days_held") is not None:
                caption_parts.append(f"⏳ *Avg Holding Period:* **{recon_summary['avg_days_held']:.0f} days** *(as of {cmp_date_str})*")
            if quantities_provided:
                caption_parts.append(
                    f"💵 *Cash Breakdown — Freed from SELLs:* ₹{recon_summary['freed_cash']:,.2f} | "
                    f"*Idle Cash Used:* ₹{recon_summary['unallocated_cash']:,.2f} | "
                    f"*Spent on NEW BUYs:* ₹{recon_summary['actual_buy_spend']:,.2f} | "
                    f"*Remaining Cash:* ₹{recon_summary['remaining_cash']:,.2f}"
                )
            if caption_parts:
                st.caption("  •  ".join(caption_parts))

            def style_action_recon(val):
                if val == "HOLD":
                    return "background-color: #d1e7dd; color: #0f5132; font-weight: bold;"
                elif val == "SELL":
                    return "background-color: #f8d7da; color: #842029; font-weight: bold;"
                elif val == "BUY":
                    return "background-color: #cff4fc; color: #055160; font-weight: bold;"
                return ""

            st.markdown(f"### Reconciled Action Plan *(Market Prices as of {cmp_date_str})*")
            st.dataframe(
                display_df.style.map(style_action_recon, subset=["Action"]).format({
                    "Buy Price (₹)": "₹{:.2f}",
                    "CMP (₹)": "₹{:.2f}",
                    "Invested (₹)": "₹{:.2f}",
                    "Current Value (₹)": "₹{:.2f}",
                    "P&L (₹)": "₹{:.2f}",
                    "P&L %": "{:+.2f}%"
                }),
                width="stretch",
                hide_index=True
            )

            csv_reconciled = display_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Reconciled Rebalance Orders (CSV)",
                data=csv_reconciled,
                file_name=f"reconciled_orders_{cmp_date_str}.csv",
                mime="text/csv",
                type="primary"
            )
    else:
        st.info("ℹ️ **No portfolio data entered.**\n\nPlease upload an Excel (`.xlsx`) or CSV (`.csv`) file above, or paste your stock symbols in the text box above to view your reconciled action plan.")

# --------------------------------------------------------------------------- #
# TAB 4: Strategy Rules & Presets
# --------------------------------------------------------------------------- #
with tab4:
    st.subheader("📜 Quantitative Strategy Rules & Standard Presets")

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        st.markdown("""
        ### 🚀 Preset 1: Aggressive Growth
        * **Capital:** **₹50,000** (or ₹30,000)
        * **Holdings:** **5 Stocks** (~₹10,000 per stock slot)
        * **Exit Buffer Rank:** **Rank 15** *(Sell only if rank > 15)*
        * **Verified Backtest Characteristics:**
          - **+99.1%** in 6-month pre-tax test (Apr–Oct 2026: ₹50,000 → ₹99,546)
          - **45.9% CAGR** over 2019–2026 post-tax (Max DD **-45.5%**) | **60.5% CAGR** pre-tax calendar-21st (Max DD **-34.9%**)
          - Concentrated 20% portfolio weight per stock; low churn (~1.5 sells/mo).
        """)

    with col_p2:
        st.markdown("""
        ### 🛡️ Preset 2: Balanced Stability
        * **Capital:** **₹1,00,000**
        * **Holdings:** **10 Stocks** (~₹10,000 per stock slot)
        * **Exit Buffer Rank:** **Rank 40** *(Sell only if rank > 40)*
        * **Verified Backtest Characteristics:**
          - **+45.2%** in 6-month pre-tax test on ₹50k (Apr–Oct 2026: ₹50,000 → ₹72,607)
          - **46.5% CAGR** over 2019–2026 post-tax (Max DD **-37.2%**)
          - Smoother equity curve and lower turnover than narrower exit buffers.
          - *(Note: In the 20-stock 2019–2026 test, Rank 40 buffer saved ₹36,026 in transaction costs vs Rank 20.)*
        """)

    st.markdown("---")
    st.markdown(r"""
    ### 📋 The 4 Golden Rules of Execution

    #### 1. Rebalance Only Once a Month (on the 21st)
    * **Signal Time:** On the **21st at 3:45 PM** (after market close), review updated rankings.
    * **Execution Time:** Next morning at **9:18 AM – 9:30 AM**, place your orders in your broker.
    * **Holiday Rule:** For live monthly execution, if the 21st falls on a weekend or market holiday, rebalance on the **next trading day (Monday)**. When inspecting a historical holiday date with the sidebar calendar, the app evaluates the **nearest prior trading close** ($\le$ selected date) to avoid future look-ahead.
    * **Zero Daily Trading:** Never churn positions mid-month between rebalance dates.

    #### 2. The Exit Buffer Rule (When to SELL vs HOLD)
    * Look up each of your held stocks in **Tab 2 (Buffer Watchlist)** or **Tab 3 (Portfolio Reconciliation)**.
    * **If its rank $\le$ Exit Buffer:** **`HOLD`**. Retain the position even through routine pullbacks.
    * **If its rank falls $>$ Exit Buffer (or drops out of eligible pool):** **`SELL`**. Exit the position and reinvest proceeds.

    #### 3. Filling Vacant Slots (When to BUY)
    * `Open Slots = Target Holdings - Retained Holdings`.
    * **Tab 3 (Portfolio Reconciliation)** automatically pools freed sale cash + available idle cash and computes whole-share quantities for incoming replacements.

    #### 4. Whole-Share Sizing
    * Indian equities trade in integer shares (`Shares = floor(Slot Budget / Price)`), preventing overspending.
    """)

    st.warning(
        "⚠️ **Backtest Disclosures:** Historical simulations use today's `ind_nifty500list.csv` constituents "
        "(survivorship bias applies — past results are an upper bound) and simplified transaction/tax models. "
        "Not financial or tax advice."
    )
