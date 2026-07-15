"""
AI Advisor — market status + DeepSeek per-ticker verdicts + chat
================================================================

Three sections:
  1. Market Status   — deterministic regime (VIX + index breadth + mover spread).
                       Always works, no API key needed.
  2. Ticker Verdict  — technical score, regime-adjusted score, and (on demand) a
                       DeepSeek plain-language verdict that reads the technicals
                       *in the context of* the market regime + headlines.
  3. Chat            — free-form Q&A about a ticker or the market.

DeepSeek calls cost money, so they only fire when you click the button / send a
message. Without a key the page still shows the market status and adjusted
scores, plus setup instructions.
"""

import os

import streamlit as st

from src.ai_advisor import AIAdvisor
from src.market_data import t212_ticker_to_yf
from src.market_regime import adjusted_recommendation
from src.technical_analysis import analyze as ta_analyze
from src.dashboard_common import (
    load_market_regime, render_regime_badge, get_portfolio_frame,
    load_history, load_company_news, news_configured, GREEN, RED, GREY,
)

# Whether portfolio details (holdings, P&L) may be sent to DeepSeek by default.
# Gated because requests go to a third-party provider; user can flip it per-session.
_INCLUDE_HOLDINGS_DEFAULT = os.getenv("AI_INCLUDE_HOLDINGS", "false").lower() == "true"


def _score_color(score: int) -> str:
    return GREEN if score > 0 else RED if score < 0 else GREY


def _setup_banner():
    st.info(
        "**DeepSeek is not configured yet.** The market status and regime-adjusted "
        "scores below work without it, but the AI verdict and chat need a key:\n\n"
        "1. Create a key at **platform.deepseek.com** → API keys\n"
        "2. Add it to your `.env`:  `DEEPSEEK_API_KEY=sk-...`\n"
        "3. (Optional) `DEEPSEEK_MODEL=deepseek-reasoner` for deeper reasoning\n"
        "4. `pip install openai` if you haven't, then refresh.",
        icon="🔑",
    )


# ────────────────────────────────────────────────────────────
# Sections
# ────────────────────────────────────────────────────────────

def _render_market_status(regime: dict):
    st.subheader("Market Status")
    render_regime_badge(regime)
    comp = regime.get("components", {})
    cols = st.columns(4)
    vix = comp.get("vix_level")
    cols[0].metric("VIX", f"{vix:.1f}" if vix is not None else "—",
                   f"{comp.get('vix_change_pct'):+.1f}%" if comp.get("vix_change_pct") is not None else None)
    cols[1].metric("Stress", f"{regime.get('stress', 0):.0f}/100")
    eq = comp.get("equity_avg_pct")
    cols[2].metric("Indices avg", f"{eq:+.2f}%" if eq is not None else "—", comp.get("equity_down"))
    mdf = comp.get("mover_down_frac")
    cols[3].metric("Movers down", f"{mdf:.0%}" if mdf is not None else "—")
    with st.expander("Why this reading?"):
        for r in regime.get("reasons", []):
            st.write(f"• {r}")
        st.caption("Regime = VIX (50%) + equity-index breadth (35%) + top-mover "
                   "spread (15%), renormalised over whatever data is available.")


def _render_ticker_verdict(regime: dict, advisor: AIAdvisor, include_holdings: bool):
    st.subheader("Ticker Verdict")

    _, _, _, df, _ = get_portfolio_frame()
    holdings = {}
    if not df.empty:
        holdings = {r["ticker"]: r for _, r in df.iterrows()}

    pick = st.selectbox(
        "Holding",
        options=["— custom ticker —", *holdings.keys()],
    )
    if pick == "— custom ticker —":
        symbol = st.text_input("Ticker (yfinance symbol, e.g. AAPL or BP.L)", value="").strip().upper()
        yf_ticker = symbol
        news_symbol = symbol
        holding_row = None
    else:
        holding_row = holdings[pick]
        yf_ticker = t212_ticker_to_yf(holding_row["t212_ticker"])
        news_symbol = pick
        symbol = pick

    if not yf_ticker:
        st.caption("Pick a holding or enter a ticker to analyse.")
        return

    ta = ta_analyze(load_history(yf_ticker, days=120))
    if not ta:
        st.warning(f"Not enough price history to analyse {yf_ticker}.")
        return

    rec = adjusted_recommendation(ta["score"], regime)

    c1, c2, c3 = st.columns(3)
    c1.metric("Technical (raw)", f"{rec['raw_score']:+d}", rec["raw_label"])
    c2.metric("Market-adjusted", f"{rec['adj_score']:+d}", rec["adj_label"])
    c3.metric("RSI", f"{ta['rsi14']:.0f}")
    st.caption(f"⚙️ {rec['note']}.")

    # DeepSeek verdict (on demand — costs money)
    verdict_key = f"verdict::{symbol}"
    btn_col, _ = st.columns([1, 3])
    disabled = not advisor.configured
    if btn_col.button("🤖 Get DeepSeek verdict", disabled=disabled, key=f"btn_{symbol}"):
        headlines = load_company_news(news_symbol) if news_configured() else []
        ta_for_prompt = {**ta, **{"raw_score": rec["raw_score"], "adj_score": rec["adj_score"]}}
        holding_ctx = None
        if include_holdings and holding_row is not None:
            holding_ctx = {
                "quantity": round(float(holding_row.get("quantity", 0)), 4),
                "ppl_percent": round(float(holding_row.get("ppl_percent", 0)), 2),
                "value": round(float(holding_row.get("value", 0)), 2),
            }
        with st.spinner("Asking DeepSeek…"):
            st.session_state[verdict_key] = advisor.ticker_verdict(
                symbol, ta_for_prompt, regime, headlines, holding_ctx
            )

    if disabled:
        st.caption("🔒 Add DEEPSEEK_API_KEY to enable the AI verdict.")
    if st.session_state.get(verdict_key):
        st.markdown(
            f"<div style='background:#11161c;border-left:3px solid #29B6F6;"
            f"padding:12px 16px;border-radius:6px'>{st.session_state[verdict_key]}</div>",
            unsafe_allow_html=True,
        )

    with st.expander("Technical reasons"):
        for r in ta.get("reasons", []):
            st.write(f"• {r}")


def _render_chat(regime: dict, advisor: AIAdvisor, include_holdings: bool):
    st.subheader("Ask the Advisor")
    if not advisor.configured:
        st.caption("🔒 Chat needs DEEPSEEK_API_KEY (see the notice above).")
        return

    if "advisor_chat" not in st.session_state:
        st.session_state.advisor_chat = []

    # Build the context block sent as system context on every turn.
    ctx_lines = [
        f"Market regime: {regime.get('regime')} (stress {regime.get('stress')}/100) — "
        f"{regime.get('headline')}",
        *[f"  - {r}" for r in regime.get("reasons", [])],
    ]
    if include_holdings:
        _, _, _, df, summary = get_portfolio_frame()
        if not df.empty:
            ctx_lines.append(f"Portfolio value ~{summary.get('total_value', 0):,.0f}, "
                             f"{len(df)} holdings; top: "
                             + ", ".join(df.nlargest(5, 'value')['ticker'].tolist()))
    context = "\n".join(ctx_lines)

    for m in st.session_state.advisor_chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    if prompt := st.chat_input("e.g. 'Is now a good time to add to my tech names?'"):
        st.session_state.advisor_chat.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                reply = advisor.chat(st.session_state.advisor_chat, context=context)
            st.markdown(reply)
        st.session_state.advisor_chat.append({"role": "assistant", "content": reply})

    if st.session_state.advisor_chat:
        if st.button("Clear chat"):
            st.session_state.advisor_chat = []
            st.rerun()


# ────────────────────────────────────────────────────────────
# Page
# ────────────────────────────────────────────────────────────

def render():
    st.title("AI Advisor")
    st.caption("Market-aware analysis: technicals read in the context of the current "
               "market regime, with optional DeepSeek verdicts and chat.")

    advisor = AIAdvisor()

    # Privacy toggle for sharing portfolio context with DeepSeek.
    include_holdings = st.sidebar.toggle(
        "Share holdings with AI",
        value=_INCLUDE_HOLDINGS_DEFAULT,
        help="When on, your positions/P&L may be included in prompts sent to "
             "DeepSeek for richer answers. Off = market & technical data only.",
    )

    if not advisor.configured:
        _setup_banner()

    with st.spinner("Reading the market…"):
        regime = load_market_regime()

    _render_market_status(regime)
    st.divider()
    _render_ticker_verdict(regime, advisor, include_holdings)
    st.divider()
    _render_chat(regime, advisor, include_holdings)
