"""Trades & Charts — per-stock chart with your buy/sell points, TA, models + holdings table."""

import pandas as pd
import streamlit as st

from src import policy
from src.market_data import t212_ticker_to_yf
from src.technical_analysis import analyze as ta_analyze
from src.dashboard_common import (
    GREEN, RED, BLUE, get_portfolio_frame, load_history, load_intraday,
    load_ticker_markers, load_ml_bundle, build_candlestick,
)
import plotly.graph_objects as go

_WINDOW_DAYS = {"3M": 90, "6M": 180, "1Y": 365, "2Y": 730}


def render():
    st.title("Trades & Charts")

    cash, _, analyzer, df, _ = get_portfolio_frame()
    if df.empty:
        st.info("No open positions yet.")
        return

    sel_col, tf_col = st.columns([3, 2])
    with sel_col:
        selected = st.selectbox(
            "Select a holding",
            options=list(df["ticker"]),
            format_func=lambda t: f"{t} — {df[df['ticker']==t]['name'].values[0]}",
        )
    with tf_col:
        timeframe = st.radio(
            "Timeframe", ["Daily", "4-hour (intraday)"], horizontal=True,
            help="4-hour candles resampled from hourly data, last 60 days, market hours only.",
        )

    row = df[df["ticker"] == selected].iloc[0]
    yf_ticker = t212_ticker_to_yf(row["t212_ticker"])
    intraday = timeframe != "Daily"

    # All buy/sell fills for this specific holding (fast, ticker-filtered)
    marks = load_ticker_markers(row["t212_ticker"])

    if intraday:
        hist = load_intraday(yf_ticker, 60, 240)
    else:
        # Daily: user picks how far back; "Max" auto-fits to the oldest trade
        window = st.radio(
            "Window", ["3M", "6M", "1Y", "2Y", "Max"], horizontal=True, index=0,
            help="How far back the daily chart (and trade markers) reach.",
        )
        if window == "Max" and marks:
            earliest = min(pd.to_datetime(m["date"]) for m in marks)
            days = (pd.Timestamp.now(tz=earliest.tz) - earliest).days + 10
        else:
            days = _WINDOW_DAYS.get(window, 90)
        hist = load_history(yf_ticker, days)

    if hist.empty:
        st.warning(f"No price history available for {yf_ticker}.")
    else:
        fig = build_candlestick(hist, selected, intraday=intraday)

        fig.add_hline(y=row["averagePrice"], line_dash="dash", line_color=BLUE,
                      annotation_text=f"Avg entry {row['averagePrice']:.2f}",
                      annotation_position="top left")

        def _naive_utc(ts):
            ts = pd.to_datetime(ts)
            return ts.tz_convert("UTC").tz_localize(None) if ts.tzinfo else ts

        def marker_x(date_str):
            """Map a trade datetime to the chart's x value.

            Daily chart uses a datetime axis; the intraday chart uses a
            categorical axis, so snap the trade to its nearest bar's label.
            """
            ts = pd.to_datetime(date_str)
            if not intraday:
                return ts.tz_localize(None) if ts.tzinfo else ts
            idx = hist.index
            if idx.tz is not None:
                ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts
                ts = ts.tz_convert(idx.tz)
            elif ts.tzinfo is not None:
                ts = ts.tz_localize(None)
            pos = max(idx.get_indexer([ts], method="nearest")[0], 0)
            return idx[pos].strftime("%m-%d %H:%M")

        # Only show markers that fall inside the loaded chart window, otherwise
        # out-of-range markers stretch the axis and float without candles.
        lo, hi = _naive_utc(hist.index[0]), _naive_utc(hist.index[-1])
        visible = [m for m in marks if lo <= _naive_utc(m["date"]) <= hi]
        hidden = len(marks) - len(visible)

        buys = [m for m in visible if m["side"] == "BUY"]
        sells = [m for m in visible if m["side"] == "SELL"]
        if buys:
            fig.add_trace(go.Scatter(
                x=[marker_x(m["date"]) for m in buys],
                y=[m["price"] for m in buys], mode="markers", name="Your BUY",
                marker=dict(symbol="triangle-up", size=14, color=GREEN, line=dict(width=1, color="white")),
                text=[f"BUY {m['quantity']} @ {m['price']:.2f}" for m in buys], hoverinfo="text"))
        if sells:
            fig.add_trace(go.Scatter(
                x=[marker_x(m["date"]) for m in sells],
                y=[m["price"] for m in sells], mode="markers", name="Your SELL",
                marker=dict(symbol="triangle-down", size=14, color=RED, line=dict(width=1, color="white")),
                text=[f"SELL {abs(m['quantity'])} @ {m['price']:.2f}" for m in sells], hoverinfo="text"))

        fig.update_layout(height=500, yaxis_title="Price")
        st.plotly_chart(fig, use_container_width=True)

        shown = len(buys) + len(sells)
        msg = f"Showing {shown} of {len(marks)} trades for {selected} in this window."
        if hidden and not intraday:
            msg += " Widen the window (or pick Max) to see earlier trades."
        st.caption(msg)

        # Technical read
        ta = ta_analyze(hist)
        if ta:
            st.markdown(f"#### Technical Indicators ({timeframe})")
            for fs in ta["fresh_signals"]:
                (st.success if "ABOVE" in fs else st.error)(f"Fresh signal: {fs}")
            c = st.columns(7)
            c[0].metric("Signal", ta["recommendation"])
            c[1].metric("RSI(14)", f"{ta['rsi14']:.0f}")
            c[2].metric("MACD hist", f"{ta['macd_hist']:+.2f}")
            c[3].metric("Stoch %K", f"{ta['stoch_k']:.0f}")
            c[4].metric("Bollinger %", f"{ta['bb_pos']:.0f}")
            c[5].metric("OBV trend", f"{ta['obv_trend']:+.0f}%")
            c[6].metric("Your P&L", f"{row['ppl']:+.2f}", f"{row['ppl_percent']:+.2f}%")
            with st.expander("Why this technical signal?"):
                for reason in ta["reasons"]:
                    st.write(f"• {reason}")

        # Models + policy exposure for this holding
        st.markdown("#### Models & Policy Exposure")
        with st.spinner("Training and validating models (first run downloads ~10 years of history)…"):
            bundle = load_ml_bundle()
        lt = bundle["lt"].loc[yf_ticker] if bundle and yf_ticker in bundle["lt"].index else None
        nxt = bundle["st"].loc[yf_ticker] if bundle and yf_ticker in bundle["st"].index else None
        exps = bundle.get("exposures") if bundle else None
        exp = exps.loc[yf_ticker] if exps is not None and not exps.empty and yf_ticker in exps.index else None
        if lt is None and nxt is None:
            st.info("Not enough history to model this holding.")
        else:
            lt_rec = bundle["lt_eval"]["model"]
            p = st.columns(4)
            p[0].metric("Long-term screen", f"{int(lt['passed'])}/4" if lt is not None else "—")
            p[1].metric("Model P(beat benchmark, 3m)",
                        f"{lt['prob']:.0%}" if lt is not None and lt_rec["edge"] else "—",
                        help=f"Long-term model: {lt_rec['verdict']} (out-of-sample AUC {lt_rec['auc_3y']:.3f})")
            p[2].metric("Next-session range", f"{nxt['exp_range']:.1%}" if nxt is not None else "—")
            p[3].metric("Policy channels, 1m", f"{exp['policy_impact']:+.1%}" if exp is not None else "—",
                        help="Implied return from last month's moves in the channels (rates / dollar / "
                             "oil / China) this holding is significantly exposed to")
            with st.expander("Why"):
                if lt is not None:
                    st.markdown("**Long-term screen**")
                    for line in lt["screen_reasons"]:
                        st.write(f"• {line}")
                    st.markdown("**Long-term model drivers**"
                                + ("" if lt_rec["edge"] else " · model has no demonstrated edge"))
                    for line in lt["model_drivers"]:
                        st.write(f"• {line}")
                if nxt is not None:
                    st.markdown("**Next session**")
                    for line in nxt["reasons"]:
                        st.write(f"• {line}")
                if exp is not None:
                    st.markdown("**Policy exposure**")
                    for line in policy.exposure_reasons(exp):
                        st.write(f"• {line}")

    # ── Holdings table (moved here from Composition) ──
    st.divider()
    st.subheader("All Holdings")
    disp = df[["ticker", "name", "quantity", "averagePrice",
               "currentPrice", "value", "ppl", "ppl_percent"]].copy()
    disp.columns = ["Ticker", "Name", "Qty", "Avg Price", "Current", "Value", "P&L", "P&L %"]
    st.dataframe(
        disp.style.format({
            "Qty": "{:.4f}", "Avg Price": "{:.2f}", "Current": "{:.2f}",
            "Value": "{:,.2f}", "P&L": "{:+,.2f}", "P&L %": "{:+.2f}%",
        }).map(
            lambda v: f"color: {GREEN}" if isinstance(v, (int, float)) and v > 0
            else (f"color: {RED}" if isinstance(v, (int, float)) and v < 0 else ""),
            subset=["P&L", "P&L %"]),
        use_container_width=True, hide_index=True,
    )
