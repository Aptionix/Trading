"""Suggested Actions — portfolio signals + per-holding technical, long-term, intraday and policy view."""

import pandas as pd
import streamlit as st

from src import policy
from src.market_data import t212_ticker_to_yf
from src.market_regime import apply_regime_to_score
from src.risk_analysis import RiskAnalyzer
from src.trading_signals import SignalGenerator
from src.technical_analysis import analyze as ta_analyze, label_for_score
from src.dashboard_common import (
    get_portfolio_frame, load_history, load_ml_bundle,
    load_market_regime, render_regime_badge,
)


def holding_rows(df: pd.DataFrame, regime: dict, bundle) -> list:
    """Per-holding technical + model + policy facts with their reasons (shared with the email)."""
    lt = bundle["lt"] if bundle else pd.DataFrame()
    stt = bundle["st"] if bundle else pd.DataFrame()
    exps = bundle.get("exposures") if bundle else None
    rows = []
    for _, h in df.iterrows():
        yf_t = t212_ticker_to_yf(h["t212_ticker"])
        ta = ta_analyze(load_history(yf_t, days=120))
        row = {"ticker": h["ticker"], "yf": yf_t, "name": h.get("name", ""),
               "value": h.get("value"), "ppl_percent": h["ppl_percent"], "ta": ta,
               "lt": lt.loc[yf_t] if yf_t in lt.index else None,
               "st": stt.loc[yf_t] if yf_t in stt.index else None,
               "exp": exps.loc[yf_t] if exps is not None and not exps.empty and yf_t in exps.index else None}
        if ta:
            row["adj_score"] = apply_regime_to_score(ta["score"], regime)
            delta = row["adj_score"] - ta["score"]
            row["regime_note"] = (f"{regime.get('regime', '—').title()} market "
                                  f"{'lifted' if delta > 0 else 'cut'} the technical score by {abs(delta)} pts"
                                  if delta else "Market regime left the technical score unchanged")
        rows.append(row)
    return rows


def render():
    st.title("Suggested Actions")

    cash, _, _, df, summary = get_portfolio_frame()
    if df.empty:
        st.info("No holdings to analyse.")
        return

    total_value = summary.get("total_value", 0)

    # Market context — technical scores below are adjusted for this regime.
    regime = load_market_regime()
    render_regime_badge(regime)

    st.subheader("Portfolio-Level Signals")
    risk = RiskAnalyzer(df, cash.get("free", 0))
    conc, liq = risk.get_concentration_risk(), risk.get_liquidity_analysis()
    r = st.columns(3)
    r[0].metric("Concentration Risk", conc.get("risk_level", "—"))
    r[1].metric("Top Position Weight", f"{conc.get('top_position_weight', 0):.1f}%")
    r[2].metric("Cash Ratio", f"{liq.get('cash_ratio_percent', 0):.1f}%")

    signals = SignalGenerator(df, total_value).get_all_signals()

    def render_signals(title, items):
        st.markdown(f"**{title}**")
        if not items:
            st.success("Nothing flagged.")
            return
        for s in items:
            st.warning(f"**{s.get('ticker','—')}** → {s['action']}  \n{s.get('reason','')}")

    cols = st.columns(3)
    with cols[0]:
        render_signals("Rebalance", signals["rebalance"])
    with cols[1]:
        render_signals("Momentum", signals["momentum"])
    with cols[2]:
        render_signals("Risk Reduction", signals["risk_reduction"])

    st.divider()
    st.subheader("Per-Holding View")
    st.caption("Technical: rule-based indicator score; **Mkt Score** adjusts it for the market regime. "
               "Screen: 4 long-term trend / risk checks. Model P: calibrated probability of beating "
               "the benchmark over 3 months (shown once the model has a demonstrated edge). "
               "Exp. range: forecast high-low range of the next session. "
               "Policy 1m: implied return from last month's moves in the channels this holding is "
               "significantly exposed to (rates / dollar / oil / China). "
               "Open a holding below for the reasons.")

    with st.spinner("Analysing holdings (technical + models)…"):
        bundle = load_ml_bundle()
        rows = holding_rows(df, regime, bundle)

    model_edge = bool(bundle) and bundle["lt_eval"]["model"]["edge"]
    table = []
    for r in rows:
        ta, lt, stt, exp = r["ta"], r["lt"], r["st"], r["exp"]
        table.append({
            "Ticker": r["ticker"],
            "Technical": label_for_score(r["adj_score"]) if ta else "—",
            "Score": ta["score"] if ta else None,
            "Mkt Score": r.get("adj_score"),
            "RSI": ta["rsi14"] if ta else None,
            "Screen": f"{int(lt['passed'])}/4" if lt is not None else "—",
            "Model P": lt["prob"] if lt is not None else None,
            "Exp. range": stt["exp_range"] if stt is not None else None,
            "Policy 1m": exp["policy_impact"] if exp is not None else None,
            "Your P&L %": r["ppl_percent"],
        })
    action_df = pd.DataFrame(table).sort_values("Mkt Score", ascending=False, na_position="last")
    if not model_edge:
        action_df = action_df.drop(columns="Model P")
    st.dataframe(
        action_df.style.format({
            "Score": "{:+.0f}", "Mkt Score": "{:+.0f}", "RSI": "{:.0f}", "Model P": "{:.0%}",
            "Exp. range": "{:.1%}", "Policy 1m": "{:+.1%}", "Your P&L %": "{:+.2f}%",
        }, na_rep="—"),
        use_container_width=True, hide_index=True)

    for r in sorted(rows, key=lambda x: x.get("adj_score", -999), reverse=True):
        ta, lt, stt, exp = r["ta"], r["lt"], r["st"], r["exp"]
        title = f"{r['ticker']} — why"
        if ta:
            title += f" · {label_for_score(r['adj_score'])} ({r['adj_score']:+d})"
        with st.expander(title):
            if ta:
                st.markdown("**Technical**")
                for reason in ta["reasons"]:
                    st.write(f"• {reason}")
                st.write(f"• {r['regime_note']}")
            if lt is not None:
                st.markdown(f"**Long-term screen** · {int(lt['passed'])}/4 checks")
                for line in lt["screen_reasons"]:
                    st.write(f"• {line}")
                st.markdown(f"**Long-term model** · P(beat benchmark, 3m) {lt['prob']:.0%}" if model_edge
                            else "**Long-term model drivers** · model has no demonstrated edge")
                for line in lt["model_drivers"]:
                    st.write(f"• {line}")
            if stt is not None:
                st.markdown("**Next session**")
                for line in stt["reasons"]:
                    st.write(f"• {line}")
            if exp is not None:
                st.markdown("**Policy exposure**")
                for line in policy.exposure_reasons(exp):
                    st.write(f"• {line}")
