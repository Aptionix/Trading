"""Ideas — long-term candidates, next-session (intraday) planning, technical scan."""

import pandas as pd
import streamlit as st

from src import policy
from src.market_data import ticker_name
from src.dashboard_common import (
    RETRY_AFTER_S, holdings_yf, load_ml_bundle, load_policy_backdrop, load_recommendations,
)


def _exposure_row(bundle, ticker):
    exps = bundle.get("exposures")
    if exps is None or exps.empty or ticker not in exps.index:
        return None
    return exps.loc[ticker]


def _record_box(title: str, rec: dict) -> None:
    with st.container(border=True):
        st.markdown(f"**{title}** · {rec['verdict']}")
        c = st.columns(4)
        c[0].metric("AUC, last 3y", f"{rec['auc_3y']:.3f}", help="0.50 = coin flip")
        c[1].metric("Rank IC, last 3y", f"{rec['ic_3y']:+.3f}",
                    help="Rank correlation between the score and the realised 3-month excess "
                         "return across stocks")
        c[2].metric("Top − bottom fifth", f"{rec['q5_q1_3y']:+.1%}",
                    help="Average 3-month excess return of the top-ranked fifth minus the bottom fifth")
        c[3].metric("Top-fifth hit rate", f"{rec['top_hit_3y']:.0%}",
                    help="Share of top-ranked stocks that beat their benchmark")
        st.caption(f"Rank IC t-stat {rec['ic_t_3y']:+.1f} (adjusted for overlapping 3-month windows) · "
                   "by year: " + " · ".join(f"{y} {v:+.2f}" for y, v in rec["ic_by_year"].items()))


def _render_long_term(bundle: dict) -> None:
    ev = bundle["lt_eval"]
    st.caption(
        "Which stocks are likely to beat their home benchmark (SPY for US, FTSE 100 for UK) over "
        f"the next 3 months? Out-of-sample record {ev['model']['test_from']} to "
        f"{ev['model']['test_to']}, retrained every quarter on data available at the time. "
        "The universe is today's watchlist, so stocks that later fell out of favour are missing "
        "from the history: hit rates are flattered, rank-based measures (AUC, IC) much less so.")
    a, b = st.columns(2)
    with a:
        _record_box("ML model · stock traits + macro / policy backdrop", ev["model"])
    with b:
        _record_box("Trend / risk screen · 4 rules", ev["screen"])

    model_edge = ev["model"]["edge"]
    if model_edge:
        st.info("Ranked by the ML model, which has cleared the out-of-sample bar.")
    elif ev["screen"]["edge"]:
        st.info("Ranked by the screen, which has cleared the out-of-sample bar; the ML model has not.")
    else:
        st.warning(
            "Neither the ML model nor the screen has shown a reliable edge in the last 3 years. "
            "The list is ranked by the screen: it describes trend and risk today. It is not a forecast.")

    market = st.radio("Market", ["All", "US", "UK"], horizontal=True, key="lt_market")
    lt = bundle["lt"] if market == "All" else bundle["lt"][bundle["lt"]["mkt"] == market]
    held = set(holdings_yf())

    st.markdown("#### Top 10")
    cols = st.columns(2)
    for i, (t, r) in enumerate(lt.head(10).iterrows()):
        with cols[i % 2].container(border=True):
            tag = " · **held**" if t in held else ""
            model = (f" · model P(beat benchmark, 3m) {r['prob']:.0%} · model pctile {r['model_pctile']:.0%}"
                     if model_edge else "")
            st.markdown(f"**{t}** — {ticker_name(t)}{tag}  \n"
                        f"Screen {int(r['passed'])}/4{model}")
            for line in r["screen_reasons"]:
                st.write(f"• {line}")
            exp = _exposure_row(bundle, t)
            if exp is not None:
                for line in policy.exposure_reasons(exp):
                    st.write(f"• {line}")
            with st.expander("Model drivers" + ("" if model_edge else " (model has no demonstrated edge)")):
                for line in r["model_drivers"]:
                    st.write(f"• {line}")

    st.markdown("#### Full list")
    table = pd.DataFrame({
        "Ticker": lt.index,
        "Name": [ticker_name(t) for t in lt.index],
        "Mkt": lt["mkt"].values,
        "Held": ["yes" if t in held else "" for t in lt.index],
        "Screen": [f"{int(p)}/4" for p in lt["passed"]],
        "12m mom": lt["mom_12_1"].values,
        "vs 200d": lt["ma200_gap"].values,
        "From 52w high": lt["dd_52w"].values,
        "3m vol": lt["vol_3m"].values,
        "Beta": lt["beta"].values,
        "Policy sensitivity": [policy.exposure_summary(_exposure_row(bundle, t)) for t in lt.index],
    })
    if model_edge:
        table["Model P"] = lt["prob"].values
        table["Model pctile"] = lt["model_pctile"].values
    st.dataframe(
        table.style.format({
            "12m mom": "{:+.1%}", "vs 200d": "{:+.1%}", "From 52w high": "{:+.1%}",
            "3m vol": "{:.0%}", "Beta": "{:.2f}", "Model P": "{:.0%}", "Model pctile": "{:.0%}",
        }, na_rep="—"),
        use_container_width=True, hide_index=True)
    st.caption("Policy sensitivity: betas to long Treasuries (rates), the dollar, oil and China "
               "large-caps that are statistically significant (|t| ≥ 2) over the last year, "
               "holding the market fixed. Positive rates beta = gains when yields fall.")


def _render_intraday(bundle: dict) -> None:
    ev, rv = bundle["st_eval"], bundle["range_eval"]
    asof = " · ".join(f"{m} {d}" for m, d in sorted(bundle["asof"].items()))
    st.caption(f"For a position opened and closed within the next session after the last completed "
               f"one ({asof}).")
    with st.container(border=True):
        st.markdown(f"**Direction model** · {ev['verdict']} · out-of-sample "
                    f"{ev['test_from']} to {ev['test_to']}")
        c = st.columns(4)
        c[0].metric("AUC", f"{ev['auc']:.3f}", help="0.50 = coin flip")
        base = max(ev["base_rate_up"], 1 - ev["base_rate_up"])
        c[1].metric("Accuracy", f"{ev['accuracy']:.1%}",
                    help=f"Always predicting the more common outcome would score {base:.1%}")
        c[2].metric("Top-decile long, after costs", f"{ev['top_decile_net_bp']:+.1f} bp",
                    help=f"Average open-to-close return of the 10% of stocks the model liked most, minus "
                         f"that day's average stock ({ev['top_decile_excess_bp']:+.1f} bp) and minus "
                         "the round-trip cost of its market. Long side only (no shorting in Invest / ISA).")
        c[3].metric("Round-trip cost (est.)", f"{ev['cost_bp_us']:.0f} / {ev['cost_bp_uk']:.0f} bp",
                    help="US / UK in a GBP Trading 212 account: 0.15% FX fee each way for US "
                         "shares, 0.5% stamp duty on UK buys, plus spread")
        vix = f" · VIX {rv['vix']:.1f}, {rv['vix_ts']:.2f}x its 3-month level" if "vix" in rv else ""
        st.markdown(f"**Range model** · out-of-sample R² {rv['r2']:.2f} vs {rv['r2_naive']:.2f} "
                    f"for 'same range as last session' · sessions after an earnings report move "
                    f"~{rv['earn_mult']:.1f}x more{vix}")
    if not ev["edge"]:
        why = []
        if not ev["beats_chance"]:
            why.append("did no better than a coin flip")
        if not ev["beats_cost"]:
            why.append("its best decile earned less than the cost of a round trip")
        st.warning(
            f"No direction is shown: over the last two years the direction model {' and '.join(why)}. "
            "What is predictable is how far a stock is likely to move, shown below against the cost hurdle.")

    snap = {r["symbol"]: r for r in load_policy_backdrop()["snapshot"]}
    shocks = [f"{snap[s]['name']} {snap[s]['ret_1d']:+.2%}" for s in ("SPY", "SHY", "IEF", "UUP", "USO", "FXI")
              if s in snap and snap[s]["ret_1d"] is not None]
    if shocks:
        st.caption("Last session's policy-channel moves: " + " · ".join(shocks))

    stt = bundle["st"]
    held = set(holdings_yf())
    st.markdown("#### Largest expected range relative to cost")
    st.caption("A bigger expected range leaves more room to cover costs and also means more risk.")
    cols = st.columns(2)
    for i, (t, r) in enumerate(stt.head(10).iterrows()):
        with cols[i % 2].container(border=True):
            tag = " · **held**" if t in held else ""
            st.markdown(f"**{t}** — {ticker_name(t)}{tag}  \n"
                        f"Expected range {r['exp_range']:.1%} · {r['range_to_cost']:.1f}x cost")
            for line in r["reasons"]:
                st.write(f"• {line}")

    st.markdown("#### All stocks")
    table = pd.DataFrame({
        "Ticker": stt.index,
        "Name": [ticker_name(t) for t in stt.index],
        "Mkt": stt["mkt"].values,
        "Held": ["yes" if t in held else "" for t in stt.index],
        "Earnings": ["yes" if e else "" for e in stt["earn_next"]],
        "Exp. range": stt["exp_range"].values,
        "Range / cost": stt["range_to_cost"].values,
        "5d vs 22d range": stt["rng_5_22"].values,
        "Last session": stt["r1"].values,
        "Open→close": stt["intra"].values,
        "Volume vs 20d": stt["vlm_ratio"].values,
    })
    if ev["edge"]:
        table["P(close > open)"] = stt["p_up"].values
    st.dataframe(
        table.style.format({
            "Exp. range": "{:.1%}", "Range / cost": "{:.1f}x", "5d vs 22d range": "{:.2f}x",
            "Last session": "{:+.1%}", "Open→close": "{:+.1%}", "Volume vs 20d": "{:.1f}x",
            "P(close > open)": "{:.0%}",
        }, na_rep="—"),
        use_container_width=True, hide_index=True)


def _render_technical() -> None:
    market = st.selectbox(
        "Recommendation universe",
        options=["all", "tech", "us", "uk"],
        format_func=lambda x: {
            "all": "All watchlists", "tech": "US fast-tech",
            "us": "US large-cap", "uk": "UK top 20",
        }[x],
    )
    st.caption("Rule-based indicator score, ranked by strength · MA5/MA10 · EMA · RSI · MACD · "
               "Bollinger · Stochastic · OBV · crossovers. Not validated out of sample.")

    with st.spinner("Scanning watchlist…"):
        recs = load_recommendations(market)

    if not recs:
        st.info("No strong signals right now. Try a different universe.")
        return

    longs = [r for r in recs if r["score"] > 0]
    shorts = [r for r in recs if r["score"] < 0]
    col_long, col_short = st.columns(2)

    def render_card(r):
        with st.container(border=True):
            st.markdown(f"**{r['ticker']}** — {r['name']}  \n"
                        f"`{r['recommendation']}`  ·  score **{r['score']:+d}**")
            a, b, c = st.columns(3)
            a.metric("Price", f"{r['price']:.2f}")
            b.metric("Day", f"{r['daily_change']:+.2f}%")
            c.metric("RSI", f"{r['rsi14']:.0f}")
            for reason in r["reasons"]:
                st.write(f"• {reason}")

    with col_long:
        st.markdown("### Long candidates")
        for r in longs:
            render_card(r)
    with col_short:
        st.markdown("### Short candidates")
        for r in shorts:
            render_card(r)


def render():
    st.title("Ideas")
    tab_lt, tab_st, tab_ta = st.tabs(["Long-term (3 months)", "Intraday (next session)", "Technical scan"])
    with tab_ta:
        _render_technical()

    with st.spinner("Training and validating models (first run downloads ~10 years of history "
                    "for ~100 stocks)…"):
        bundle = load_ml_bundle()

    for tab, render_tab in ((tab_lt, _render_long_term), (tab_st, _render_intraday)):
        with tab:
            if bundle is None:
                st.error(f"Models unavailable: the market-data download failed or could not be "
                         f"modelled. Retrying within {RETRY_AFTER_S // 60} minutes.")
                continue
            if bundle["incomplete"]:
                st.warning(f"Some symbols are missing from the latest download, so they may be absent "
                           f"below. Retrying within {RETRY_AFTER_S // 60} minutes.")
            render_tab(bundle)
