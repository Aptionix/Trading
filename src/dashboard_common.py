"""
Dashboard Common

Shared constants, cached data loaders, and helpers used across all
dashboard pages. Streamlit's cache is process-global, so any page calling
these loaders shares the same cached results (and the same rate-limit budget).
"""

import time
import traceback
from typing import Optional

import os

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# Dark Plotly template app-wide, with transparent backgrounds so charts
# blend into the Terminal Dark theme.
pio.templates.default = "plotly_dark"
pio.templates["plotly_dark"].layout.paper_bgcolor = "rgba(0,0,0,0)"
pio.templates["plotly_dark"].layout.plot_bgcolor = "rgba(0,0,0,0)"

from src.api_client import Trading212Client
from src.portfolio import PortfolioAnalyzer
from src.market_data import MarketDataClient, t212_ticker_to_yf, ALL_WATCHLIST, PEER_GROUPS
from src.technical_analysis import sma, ema
from src import ml_predictor as ml
from src import policy
from src.news_client import NewsClient

# ────────────────────────────────────────────────────────────
# Theme constants
# ────────────────────────────────────────────────────────────

GREEN = "#00E5A0"   # neon green (gains)
RED   = "#FF5252"   # neon red (losses)
BLUE  = "#29B6F6"   # cyan accent
GREY  = "#6b7280"
BLACK = "#000000"

# Single source of truth: set TRADING212_DEMO in .env (true=practice, false=live)
DEMO = os.getenv("TRADING212_DEMO", "true").lower() == "true"

# Currency code → display symbol
_CURRENCY_SYMBOLS = {"GBP": "£", "USD": "$", "EUR": "€", "JPY": "¥"}


def currency_symbol(code: str) -> str:
    """Return the display symbol for a currency code (falls back to 'code ')."""
    return _CURRENCY_SYMBOLS.get((code or "").upper(), f"{code} ")


# ────────────────────────────────────────────────────────────
# Trading 212 loaders
# ────────────────────────────────────────────────────────────

@st.cache_data(ttl=120, show_spinner=False)
def load_account():
    return Trading212Client(demo=DEMO).get_account_cash()


@st.cache_data(ttl=120, show_spinner=False)
def load_positions():
    client = Trading212Client(demo=DEMO)
    time.sleep(1)
    return client.get_portfolio()


@st.cache_data(ttl=120, show_spinner=False)
def load_trade_markers():
    client = Trading212Client(demo=DEMO)
    time.sleep(1)
    return client.get_trade_markers()


@st.cache_data(ttl=300, show_spinner=False)
def load_ticker_markers(t212_ticker: str):
    """All buy/sell fills for one instrument (via the history ticker filter)."""
    return Trading212Client(demo=DEMO).get_ticker_markers(t212_ticker)


# ────────────────────────────────────────────────────────────
# Market-data loaders
# ────────────────────────────────────────────────────────────

# Yahoo occasionally fails a burst of requests (throttling / transient network
# drops). A failed fetch returns an empty result, which st.cache_data would
# otherwise pin for the whole TTL. Each yfinance-backed loader therefore goes
# through _fetch: a failed result is evicted so a later rerun retries it, but at
# most once every RETRY_AFTER_S seconds, so reruns do not hammer a throttled source.

RETRY_AFTER_S = 180
_failed: dict = {}  # (loader, args) -> (time of the failed fetch, its result)


def _fetch(loader, *args, failed=lambda out: not out):
    key = (loader, args)
    if key in _failed and time.time() - _failed[key][0] < RETRY_AFTER_S:
        return _failed[key][1]
    out = loader(*args)
    if failed(out):
        loader.clear(*args)
        _failed[key] = (time.time(), out)
    else:
        _failed.pop(key, None)
    return out


@st.cache_data(ttl=300, show_spinner=False)
def _history_cached(yf_ticker: str, days: int):
    return MarketDataClient().get_stock_history(yf_ticker, days=days)


def load_history(yf_ticker: str, days: int = 120):
    return _fetch(_history_cached, yf_ticker, days, failed=lambda h: h.empty)


@st.cache_data(ttl=300, show_spinner=False)
def _intraday_cached(yf_ticker: str, days: int, interval_minutes: int):
    return MarketDataClient().get_intraday_history(
        yf_ticker, days=days, interval_minutes=interval_minutes
    )


def load_intraday(yf_ticker: str, days: int = 60, interval_minutes: int = 240):
    return _fetch(_intraday_cached, yf_ticker, days, interval_minutes, failed=lambda h: h.empty)


@st.cache_data(ttl=300, show_spinner=False)
def _market_summary_cached():
    return MarketDataClient().get_market_summary()


def load_market_summary():
    return _fetch(_market_summary_cached)


@st.cache_data(ttl=600, show_spinner=False)
def _recommendations_cached(market: str):
    return MarketDataClient().get_long_short_recommendations(market=market, top_n=12)


def load_recommendations(market: str):
    return _fetch(_recommendations_cached, market)


def holdings_yf() -> tuple:
    """Current holdings as yfinance symbols (sorted, for stable cache keys)."""
    _, _, _, df, _ = get_portfolio_frame()
    if df.empty:
        return ()
    return tuple(sorted({t212_ticker_to_yf(t) for t in df["t212_ticker"]}))


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _ml_bundle_cached(holdings: tuple, session: str):
    """~10y daily history for watchlist + peers + holdings, then train/validate/score."""
    peers = [m for g in PEER_GROUPS.values() for m in g["members"]]
    tickers = list(dict.fromkeys(ALL_WATCHLIST + peers + list(holdings)))
    client = MarketDataClient()
    raw = client.get_batch_history(tickers + policy.policy_symbols() + ml.VOL_INDEX,
                                   days=ml.HISTORY_DAYS, period="10y")
    if ml.US_BENCH not in raw:
        return None
    try:
        bundle = ml.run(raw, tickers, earnings=client.get_earnings_dates(tickers))
    except Exception:
        traceback.print_exc()  # logged here; pages show the models as unavailable
        return None
    if bundle is not None:
        bundle["exposures"] = policy.exposures(ml.prepare(raw), tickers)
        # Throttling drops symbols from a batch silently: retry when a benchmark,
        # a holding or more than a tenth of the universe is missing.
        missing = [t for t in tickers if t not in raw]
        bundle["incomplete"] = (policy.UK_BENCH not in raw or any(h not in raw for h in holdings)
                                or len(missing) > 0.1 * len(tickers))
    return bundle


def load_ml_bundle():
    """
    Long-term + next-session model outputs (see src/ml_predictor.py), plus
    policy-channel exposures for every modelled stock. Cached 6h and refreshed
    once a new session completes; the first run downloads ~10 years for ~100
    tickers.
    """
    return _fetch(_ml_bundle_cached, holdings_yf(), ml.session_key(),
                  failed=lambda b: b is None or b["incomplete"])


@st.cache_data(ttl=1800, show_spinner=False)
def _policy_backdrop_cached(holdings: tuple):
    raw = MarketDataClient().get_batch_history(
        list(holdings) + policy.policy_symbols(), days=1200, period="5y")
    data = ml.prepare(raw)
    return {
        "snapshot": policy.factor_snapshot(data),
        "market_vol": policy.market_volatility(data),
        "exposures": policy.exposures(data, list(holdings)),
    }


def load_policy_backdrop():
    """Policy-channel moves, market volatility and holdings' exposures (cached 30 min)."""
    want = set(policy.policy_symbols())
    return _fetch(_policy_backdrop_cached, holdings_yf(),
                  failed=lambda o: not {r["symbol"] for r in o["snapshot"]} >= want)


@st.cache_data(ttl=600, show_spinner=False)
def _peer_comparison_cached(display_ticker: str, window_days: int):
    return MarketDataClient().get_peer_comparison(display_ticker, window_days=window_days)


def load_peer_comparison(display_ticker: str, window_days: int = 180):
    return _fetch(_peer_comparison_cached, display_ticker, window_days, failed=lambda pc: pc is None)


@st.cache_data(ttl=300, show_spinner=False)
def _todays_moves_cached(yf_tickers: tuple):
    data = load_batch_history(yf_tickers, days=5)
    out = {}
    for t, h in data.items():
        c = h["Close"].dropna()
        if len(c) >= 2 and c.iloc[-2] != 0:
            out[t] = (c.iloc[-1] - c.iloc[-2]) / c.iloc[-2] * 100
    return out


def load_todays_moves(yf_tickers: tuple):
    """Return {yf_ticker: today's % change} from the last two daily closes."""
    return _fetch(_todays_moves_cached, yf_tickers, failed=lambda m: bool(yf_tickers) and not m)


@st.cache_data(ttl=600, show_spinner=False)
def _batch_history_cached(tickers: tuple, days: int):
    import yfinance as yf
    if not tickers:
        return {}
    raw = yf.download(
        " ".join(tickers), period=f"{days}d", auto_adjust=True,
        progress=False, group_by="ticker",
    )
    out = {}
    for t in tickers:
        try:
            if len(tickers) == 1:
                sub = raw
            elif t in raw.columns.get_level_values(0):
                sub = raw[t]
            else:
                continue
            sub = sub.dropna(subset=["Close"])
            if len(sub) > 1:
                out[t] = sub
        except Exception:
            continue
    return out


def load_batch_history(tickers: tuple, days: int = 90):
    """Batch-download daily history for several tickers (compare grid)."""
    return _fetch(_batch_history_cached, tickers, days, failed=lambda d: bool(tickers) and not d)


# ────────────────────────────────────────────────────────────
# News loaders
# ────────────────────────────────────────────────────────────

@st.cache_data(ttl=600, show_spinner=False)
def load_market_news(category: str = "general"):
    return NewsClient().get_market_news(category=category)


@st.cache_data(ttl=600, show_spinner=False)
def load_industry_news(tickers: tuple):
    return NewsClient().get_industry_news(list(tickers))


@st.cache_data(ttl=600, show_spinner=False)
def load_company_news(symbol: str):
    return NewsClient().get_company_news(symbol)


def news_configured() -> bool:
    return NewsClient().configured


@st.cache_data(ttl=600, show_spinner=False)
def load_policy_news(symbols: tuple):
    """Market + holdings headlines (last 7 days) that mention a policy topic."""
    client = NewsClient()
    items = client.get_market_news("general", limit=100)
    for sym in symbols:
        items += client.get_company_news(sym)
    return policy.tag_policy_news(items)


# ────────────────────────────────────────────────────────────
# Market-regime loader + badge (deterministic; no API key needed)
# ────────────────────────────────────────────────────────────

@st.cache_data(ttl=300, show_spinner=False)
def _market_regime_cached():
    from src.market_regime import compute_regime
    indices = load_market_summary()
    try:
        movers = MarketDataClient().get_trending_stocks(n=40, market="all")
    except Exception:
        movers = []
    return compute_regime(indices, movers)


def load_market_regime():
    """
    Current market mood (CALM / CAUTIOUS / FEAR / PANIC) from VIX + index
    breadth + top-mover spread. Reuses the cached indices snapshot; the movers
    fetch is best-effort and the regime renormalises if it is unavailable.
    Returns {} when there is no market data at all, rather than a stress-0 CALM.
    """
    no_data = lambda r: all(v is None for v in r.get("components", {}).values())
    regime = _fetch(_market_regime_cached, failed=no_data)
    return {} if no_data(regime) else regime


def render_regime_badge(regime: dict, inline: bool = False) -> None:
    """Render a colored market-mood pill. `inline` keeps it compact for headers."""
    if not regime:
        return
    color = regime.get("color", GREY)
    emoji = regime.get("emoji", "")
    label = regime.get("regime", "—")
    stress = regime.get("stress", 0)
    headline = regime.get("headline", "")
    pad = "4px 10px" if inline else "6px 14px"
    size = "13px" if inline else "15px"
    st.markdown(
        f"<span style='background:{color}22;border:1px solid {color};color:{color};"
        f"border-radius:14px;padding:{pad};font-weight:700;font-size:{size}'>"
        f"{emoji} {label} · stress {stress:.0f}/100</span>"
        + ("" if inline else f"<span style='color:#8b919c;margin-left:10px'>{headline}</span>"),
        unsafe_allow_html=True,
    )


# ────────────────────────────────────────────────────────────
# Portfolio frame helper
# ────────────────────────────────────────────────────────────

def get_portfolio_frame():
    """
    Return (cash, positions, analyzer, df, summary) using cached loaders.
    Call from any page; it shares the same cached data.
    """
    cash = load_account()
    positions = load_positions()
    analyzer = PortfolioAnalyzer(positions, cash)
    summary = analyzer.get_portfolio_summary()
    return cash, positions, analyzer, analyzer.df, summary


def _quote_row(name: str, value_str: str, pct: Optional[float], change_str: str) -> None:
    """
    One quote line: grey name on the left, brighter right-aligned value,
    then a colored change line (arrow + amount + %). Shared by the indices
    and top-holdings sidebar boxes for a consistent format.
    pct=None renders an em-dash (market data unavailable) instead of a fake 0.
    """
    if pct is None:
        change_html = "<div style='color:#8b919c;text-align:right'>—</div>"
    else:
        color = GREEN if pct >= 0 else RED
        arrow = "▲" if pct >= 0 else "▼"
        sign = "+" if pct >= 0 else ""
        change_html = (f"<div style='color:{color};text-align:right'>{arrow} {change_str} "
                       f"({sign}{pct:.2f}%)</div>")
    st.markdown(
        f"<div style='font-size:12px;line-height:1.3;margin-bottom:6px'>"
        f"<div style='display:flex;justify-content:space-between;align-items:baseline'>"
        f"<span style='color:#8b919c'>{name}</span>"
        f"<span style='color:#FFFFFF;font-weight:700;font-size:13px'>{value_str}</span>"
        f"</div>"
        f"{change_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_sidebar_indices() -> None:
    """Indices box: level (bright, right-aligned) + point & % change."""
    indices = load_market_summary()
    if not indices:
        return
    st.sidebar.markdown("**Indices**")
    box = st.sidebar.container(border=True)
    with box:
        for idx in indices:
            chg, pct = idx.get("change", 0), idx["change_percent"]
            sign = "+" if chg >= 0 else ""
            _quote_row(idx["name"], f"{idx['price']:,.0f}", pct, f"{sign}{chg:,.0f}")


def render_sidebar_holdings() -> None:
    """Top-5 holdings (by value) box: position value + today's £ and % move."""
    _, _, _, df, _ = get_portfolio_frame()
    if df.empty or "value" not in df.columns:
        return

    top = df.nlargest(5, "value")
    yf_map = {r["ticker"]: t212_ticker_to_yf(r["t212_ticker"]) for _, r in top.iterrows()}
    moves = load_todays_moves(tuple(yf_map.values()))

    st.sidebar.markdown("**Top Holdings** · today's move")
    box = st.sidebar.container(border=True)
    with box:
        for _, r in top.iterrows():
            pct = moves.get(yf_map[r["ticker"]])
            value = r["value"]
            if pct is None:
                # No market data (e.g. Yahoo fetch failed) — show unknown,
                # not a fake flat move.
                _quote_row(r["ticker"], f"£{value:,.0f}", None, "")
                continue
            amt = value * pct / 100.0  # approx GBP move today (ignores intraday FX)
            sign = "+" if amt >= 0 else ""
            _quote_row(r["ticker"], f"£{value:,.0f}", pct, f"{sign}£{amt:,.0f}")


# ────────────────────────────────────────────────────────────
# Shared chart builder
# ────────────────────────────────────────────────────────────

def intraday_labels(index) -> list:
    """Format an intraday datetime index into compact category labels."""
    return [t.strftime("%m-%d %H:%M") for t in index]


def build_candlestick(
    hist: pd.DataFrame,
    label: str,
    intraday: bool = False,
    show_ma: bool = True,
) -> go.Figure:
    """
    Build a candlestick figure with MA5/MA10 + EMA12/26 overlays.

    For intraday data we use a CATEGORICAL x-axis (one evenly-spaced slot per
    bar). This removes both the overnight/weekend gaps AND the candle overlap
    that a datetime axis + rangebreaks produces when the bar width (e.g. 4h)
    exceeds the collapsed visual spacing.
    """
    x = intraday_labels(hist.index) if intraday else hist.index

    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=x, open=hist["Open"], high=hist["High"],
        low=hist["Low"], close=hist["Close"], name=label,
        increasing_line_color=GREEN, decreasing_line_color=RED,
    ))
    if show_ma:
        fig.add_trace(go.Scatter(x=x, y=sma(hist["Close"], 5),
                                 name="MA5", line=dict(color="orange", width=1)))
        fig.add_trace(go.Scatter(x=x, y=sma(hist["Close"], 10),
                                 name="MA10", line=dict(color="purple", width=1)))
        fig.add_trace(go.Scatter(x=x, y=ema(hist["Close"], 12),
                                 name="EMA12", line=dict(color="#00bcd4", width=1, dash="dot")))
        fig.add_trace(go.Scatter(x=x, y=ema(hist["Close"], 26),
                                 name="EMA26", line=dict(color="#e91e63", width=1, dash="dot")))

    if intraday:
        fig.update_xaxes(type="category", nticks=10, tickangle=0)

    fig.update_layout(
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h"),
        margin=dict(t=20, b=20),
    )
    return fig
