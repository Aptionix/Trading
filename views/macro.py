"""Macro & Policy — policy-channel moves, market mood, holdings' exposure, policy headlines."""

import pandas as pd
import streamlit as st

from src import policy
from src.market_data import t212_ticker_to_yf
from src.dashboard_common import (
    GREEN, RED, get_portfolio_frame, load_market_regime, load_policy_backdrop,
    load_policy_news, news_configured, render_regime_badge,
)


def _color(v):
    if isinstance(v, (int, float)) and pd.notna(v) and v != 0:
        return f"color: {GREEN}" if v > 0 else f"color: {RED}"
    return ""


def render():
    st.title("Macro & Policy")

    regime = load_market_regime()
    render_regime_badge(regime)
    if regime.get("reasons"):
        st.caption(" · ".join(regime["reasons"]))

    with st.spinner("Loading policy channels…"):
        bd = load_policy_backdrop()

    # ── Channels ──
    st.subheader("Policy channels")
    st.caption("How policy decisions reach prices. Bond ETFs move opposite to yields. "
               "z = how unusual the 1-month move is against the past 3 years of 1-month moves.")
    mv = bd["market_vol"]
    if mv:
        st.markdown(f"S&P 500 1-month realised volatility **{mv['vol_1m']:.0%}**, higher than "
                    f"{mv['percentile']:.0%} of readings over the last 3 years.")
    if bd["snapshot"]:
        snap = pd.DataFrame(bd["snapshot"])
        table = pd.DataFrame({
            "Channel": snap["name"], "Symbol": snap["symbol"], "Tracks": snap["meaning"],
            "1d": snap["ret_1d"], "1m": snap["ret_1m"], "3m": snap["ret_3m"], "1m z": snap["z_1m"],
        })
        st.dataframe(
            table.style.format({"1d": "{:+.2%}", "1m": "{:+.1%}", "3m": "{:+.1%}", "1m z": "{:+.1f}"},
                               na_rep="—").map(_color, subset=["1d", "1m", "3m"]),
            use_container_width=True, hide_index=True, height=35 * (len(table) + 1) + 3)
    else:
        st.info("Policy-channel data unavailable right now.")

    # ── Holdings' exposure ──
    st.subheader("Your holdings' policy exposure")
    st.caption("Joint regression of each holding's daily returns over the last year on its "
               "benchmark plus long Treasuries (rates), the dollar, oil and China large-caps. "
               "Beta (t-stat); |t| ≥ 2 is statistically meaningful. Implied 1m = sum of "
               "beta × last-month move over the significant channels only.")
    _, _, _, df, _ = get_portfolio_frame()
    exps = bd["exposures"]
    if df.empty or exps.empty:
        st.info("No holdings exposure available.")
    else:
        yf_of = {r["ticker"]: t212_ticker_to_yf(r["t212_ticker"]) for _, r in df.iterrows()}
        rows = []
        for ticker, yf_t in yf_of.items():
            if yf_t not in exps.index:
                continue
            e = exps.loc[yf_t]
            row = {"Ticker": ticker, "Market beta": e["beta_mkt"]}
            for key in policy.EXPOSURE_FACTORS:
                row[key.title()] = f"{e[f'{key}_beta']:+.2f} ({e[f'{key}_t']:+.1f})"
            row["Significant"] = policy.exposure_summary(e)
            row["Implied 1m"] = e["policy_impact"]
            row["R²"] = e["r2"]
            rows.append(row)
        if rows:
            st.dataframe(
                pd.DataFrame(rows).style.format(
                    {"Market beta": "{:.2f}", "Implied 1m": "{:+.1%}", "R²": "{:.2f}"}
                ).map(_color, subset=["Implied 1m"]),
                use_container_width=True, hide_index=True)
            for ticker, yf_t in yf_of.items():
                if yf_t in exps.index:
                    with st.expander(f"{ticker} — what the exposures mean"):
                        for line in policy.exposure_reasons(exps.loc[yf_t]):
                            st.write(f"• {line}")

    # ── Headlines ──
    st.subheader("Policy headlines")
    if not news_configured():
        st.caption("Add FINNHUB_API_KEY to .env to enable policy headlines.")
        return
    tickers = tuple(df["ticker"]) if not df.empty else ()
    with st.spinner("Scanning headlines…"):
        tagged = load_policy_news(tickers)
    counts = policy.topic_counts(tagged)
    st.caption(f"{len(tagged)} recent market and holdings headlines mention a policy topic "
               "(keyword match, not sentiment; holdings news covers the last 7 days).")
    if not counts:
        st.caption("No policy-related headlines right now.")
        return
    cols = st.columns(min(len(counts), 4))
    for i, (topic, n) in enumerate(counts.items()):
        cols[i % len(cols)].metric(topic, n)
    pick = st.selectbox("Topic", ["All topics"] + list(counts))
    items = tagged if pick == "All topics" else [a for a in tagged if pick in a["topics"]]
    box = st.container(height=520)
    with box:
        for art in items[:60]:
            meta = " · ".join(filter(None, [", ".join(art["topics"]), art.get("symbol"),
                                            art.get("source"), art.get("time_str")]))
            st.markdown(f"**[{art['headline']}]({art['url']})**  \n"
                        f"<span style='color:#888;font-size:12px'>{meta}</span>",
                        unsafe_allow_html=True)
            st.divider()
