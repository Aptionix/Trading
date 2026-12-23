"""On-demand email report — gathers the dashboard's analysis and sends it (sidebar button)."""

from datetime import datetime

import streamlit as st

from src import email_report
from src.trading_signals import SignalGenerator
from src.dashboard_common import (
    DEMO, get_portfolio_frame, load_market_regime, load_ml_bundle,
    load_policy_backdrop, load_policy_news, news_configured,
)
from views.actions import holding_rows


def build_context() -> dict:
    _, _, _, df, summary = get_portfolio_frame()
    regime = load_market_regime()
    bundle = load_ml_bundle()
    tickers = tuple(df["ticker"]) if not df.empty else ()
    return {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "account": "Practice" if DEMO else "Live",
        "regime": regime,
        "backdrop": load_policy_backdrop(),
        "news": load_policy_news(tickers) if news_configured() else [],
        "bundle": bundle,
        "holdings": holding_rows(df, regime, bundle) if not df.empty else [],
        "signals": (SignalGenerator(df, summary.get("total_value", 0)).get_all_signals() if not df.empty
                    else {"rebalance": [], "momentum": [], "risk_reduction": []}),
    }


def render_button() -> None:
    """Sidebar button: build the report from cached data and email it."""
    ready = email_report.configured()
    clicked = st.button(
        "Email report", use_container_width=True, disabled=not ready,
        help="Send the current analysis to EMAIL_RECIPIENT" if ready
        else "Set EMAIL_SENDER, EMAIL_PASSWORD and EMAIL_RECIPIENT in .env",
    )
    if not clicked:
        return
    try:
        with st.spinner("Building and sending report…"):
            subject, html_body, text_body = email_report.render(build_context())
            to = email_report.send(subject, html_body, text_body)
        st.success(f"Report sent to {to}")
    except Exception as e:
        st.error(f"Email failed: {type(e).__name__}: {e}")
