"""
Macro & Policy Module
=====================

Policy decisions (central banks, tariffs, export controls, fiscal moves,
sanctions) reach stock prices through a few market channels. This module
tracks those channels with liquid ETFs, measures how sensitive each stock is
to them, and tags policy-related headlines.

Channels (ETF proxies)
    SHY  1-3y Treasuries   Fed rate-path expectations
    IEF  7-10y Treasuries  long-term rates
    TLT  20y+ Treasuries   long end; TLT minus SHY tracks the yield-curve slope
    UUP  US dollar         dollar strength (FX / trade policy)
    USO  Oil               energy supply, sanctions, OPEC
    GLD  Gold              policy uncertainty, real rates
    HYG  High-yield bonds  HYG minus IEF tracks credit conditions
    FXI  China large-caps  China and tariff policy

Bond-ETF prices move opposite to yields: SHY falling means the market is
pricing a higher Fed path; IEF falling means long-term yields are rising.

Everything here is descriptive (what moved, how exposed a stock has been),
not a forecast.
"""

import re
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

US_BENCH = "SPY"
UK_BENCH = "^FTSE"

FACTORS: Dict[str, tuple] = {
    "SHY": ("1-3y Treasuries", "Fed rate-path expectations (falls when hikes are priced in)"),
    "IEF": ("7-10y Treasuries", "Long-term rates (falls when yields rise)"),
    "TLT": ("20y+ Treasuries", "Long end of the curve"),
    "UUP": ("US dollar", "Dollar strength"),
    "USO": ("Oil", "Energy supply, sanctions, OPEC"),
    "GLD": ("Gold", "Policy uncertainty, real rates"),
    "HYG": ("High-yield credit", "Credit conditions, risk appetite"),
    "FXI": ("China large-caps", "China and tariff policy"),
}

# Factors used for per-stock sensitivity (joint regression with the market).
EXPOSURE_FACTORS: Dict[str, str] = {"rates": "IEF", "dollar": "UUP", "oil": "USO", "china": "FXI"}


def benchmark_for(ticker: str) -> str:
    """Home benchmark: FTSE 100 for London listings, SPY otherwise."""
    return UK_BENCH if ticker.endswith(".L") else US_BENCH


def market_of(ticker: str) -> str:
    return "UK" if ticker.endswith(".L") or ticker == UK_BENCH else "US"


def policy_symbols() -> List[str]:
    """Benchmarks + channel ETFs needed by this module and the ML models."""
    return [US_BENCH, UK_BENCH] + list(FACTORS)


def _pct(close: pd.Series, n: int) -> Optional[float]:
    if len(close) <= n:
        return None
    return float(close.iloc[-1] / close.iloc[-1 - n] - 1)


def _move_z(close: pd.Series, n: int = 21, lookback: int = 756) -> Optional[float]:
    """How unusual the latest n-day move is vs the past `lookback` days of n-day moves."""
    moves = (close / close.shift(n) - 1).dropna().iloc[-lookback:]
    if len(moves) < 100 or moves.std() == 0:
        return None
    return float((moves.iloc[-1] - moves.mean()) / moves.std())


# ────────────────────────────────────────────────────────────
# Channel snapshot
# ────────────────────────────────────────────────────────────

def factor_snapshot(data: Dict[str, pd.DataFrame]) -> List[Dict[str, Any]]:
    """
    Latest 1-day / 1-month / 3-month moves for the benchmarks and each policy
    channel, plus how unusual the 1-month move is (z-score vs the past 3 years).
    Two derived spreads are included: yield curve (TLT - SHY) and credit (HYG - IEF).
    """
    rows: List[Dict[str, Any]] = []

    def add(symbol, name, meaning, close):
        close = close.dropna()
        if len(close) < 2:
            return
        rows.append({
            "symbol": symbol, "name": name, "meaning": meaning,
            "last": float(close.iloc[-1]),
            "ret_1d": _pct(close, 1), "ret_1m": _pct(close, 21), "ret_3m": _pct(close, 63),
            "z_1m": _move_z(close),
        })

    if US_BENCH in data:
        add(US_BENCH, "S&P 500 (SPY)", "US equities", data[US_BENCH]["Close"])
    if UK_BENCH in data:
        add(UK_BENCH, "FTSE 100", "UK equities", data[UK_BENCH]["Close"])
    for sym, (name, meaning) in FACTORS.items():
        if sym in data:
            add(sym, name, meaning, data[sym]["Close"])

    def spread(a, b, symbol, name, meaning):
        if a in data and b in data:
            ca = data[a]["Close"]
            cb = data[b]["Close"].reindex(ca.index).ffill()
            # Relative-performance index: rises when `a` outperforms `b`.
            add(symbol, name, meaning, (ca / cb).dropna())

    spread("TLT", "SHY", "TLT/SHY", "Yield curve (long vs short bonds)",
           "Falls when the curve steepens (long yields rising faster)")
    spread("HYG", "IEF", "HYG/IEF", "Credit vs Treasuries",
           "Falls when credit spreads widen (risk-off)")
    return rows


def market_volatility(data: Dict[str, pd.DataFrame]) -> Optional[Dict[str, float]]:
    """SPY 1-month realised volatility (annualised) and its percentile over 3 years."""
    if US_BENCH not in data:
        return None
    r = data[US_BENCH]["Close"].pct_change()
    vol = (r.rolling(21).std() * np.sqrt(252)).dropna().iloc[-756:]
    if vol.empty:
        return None
    return {"vol_1m": float(vol.iloc[-1]), "percentile": float((vol <= vol.iloc[-1]).mean())}


# ────────────────────────────────────────────────────────────
# Per-stock sensitivity to the policy channels
# ────────────────────────────────────────────────────────────

def exposures(data: Dict[str, pd.DataFrame], tickers: List[str], window: int = 252) -> pd.DataFrame:
    """
    Joint OLS over the last `window` days of daily returns:

        stock = a + b_mkt * benchmark + b_rates * IEF + b_dollar * UUP
                  + b_oil * USO + b_china * FXI + e

    Each factor beta is the stock's sensitivity to that channel holding the
    others (and the market) fixed. `*_impact` = beta x the factor's last
    21-day move: the approximate return contribution of recent policy-driven
    moves. |t| >= 2 marks an exposure that is statistically distinguishable
    from zero; `policy_impact` sums only those.
    """
    rows = []
    for t in tickers:
        h = data.get(t)
        b = data.get(benchmark_for(t))
        if h is None or b is None or any(f not in data for f in EXPOSURE_FACTORS.values()):
            continue
        close = h["Close"]
        cols = {"stock": close.pct_change(), "mkt": b["Close"].reindex(close.index).ffill().pct_change()}
        for key, f in EXPOSURE_FACTORS.items():
            cols[key] = data[f]["Close"].reindex(close.index).ffill().pct_change()
        df = pd.DataFrame(cols).dropna().iloc[-window:]
        if len(df) < 120:
            continue
        X = np.column_stack([np.ones(len(df))] + [df[k].values for k in ["mkt", *EXPOSURE_FACTORS]])
        y = df["stock"].values
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ coef
        dof = len(y) - X.shape[1]
        cov = (resid @ resid / dof) * np.linalg.pinv(X.T @ X)
        se = np.sqrt(np.diag(cov))
        r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))

        row = {"ticker": t, "beta_mkt": float(coef[1]), "r2": float(r2)}
        total = 0.0
        for i, (key, f) in enumerate(EXPOSURE_FACTORS.items(), start=2):
            move = _pct(data[f]["Close"].dropna(), 21) or 0.0
            row[f"{key}_beta"] = float(coef[i])
            row[f"{key}_t"] = float(coef[i] / se[i]) if se[i] > 0 else 0.0
            row[f"{key}_move"] = move
            row[f"{key}_impact"] = float(coef[i]) * move
            if abs(row[f"{key}_t"]) >= 2:
                total += row[f"{key}_impact"]
        row["policy_impact"] = total
        rows.append(row)
    return pd.DataFrame(rows).set_index("ticker") if rows else pd.DataFrame()


def exposure_reasons(row: pd.Series) -> List[str]:
    """Readable lines for the statistically meaningful exposures of one stock."""
    names = {"rates": ("long-term Treasuries (IEF)", "falling yields help", "rising yields help"),
             "dollar": ("the US dollar (UUP)", "a stronger dollar helps", "a weaker dollar helps"),
             "oil": ("oil (USO)", "higher oil helps", "lower oil helps"),
             "china": ("China large-caps (FXI)", "a stronger China helps", "a weaker China helps")}
    out = []
    for key, (label, pos, neg) in names.items():
        beta, t = row.get(f"{key}_beta"), row.get(f"{key}_t")
        if beta is None or pd.isna(beta) or abs(t) < 2:
            continue
        out.append(f"Sensitive to {label}: beta {beta:+.2f} (t {t:+.1f}), {pos if beta > 0 else neg}. "
                   f"Last month {label.split(' (')[0]} moved {row[f'{key}_move']:+.1%} "
                   f"→ about {row[f'{key}_impact']:+.1%} for this stock")
    if not out:
        out.append("No statistically significant sensitivity to rates, dollar, oil or China "
                   "beyond the market itself (1y of daily returns)")
    return out


def exposure_summary(row: Optional[pd.Series]) -> str:
    """Compact 'rates -1.21, oil -0.10' list of the significant (|t| >= 2) exposures."""
    if row is None:
        return "—"
    parts = [f"{key} {row[f'{key}_beta']:+.2f}" for key in EXPOSURE_FACTORS
             if pd.notna(row.get(f"{key}_t")) and abs(row[f"{key}_t"]) >= 2]
    return ", ".join(parts) if parts else "none significant"


# ────────────────────────────────────────────────────────────
# Policy headline tagging (keyword match, not sentiment)
# ────────────────────────────────────────────────────────────

POLICY_TOPICS: Dict[str, List[str]] = {
    "Central banks / rates": [
        "fed", "federal reserve", "fomc", "powell", "rate cut", "rate cuts", "rate hike",
        "rate hikes", "interest rate", "interest rates", "monetary policy", "central bank",
        "ecb", "bank of england", "boe", "bank of japan", "boj", "quantitative tightening",
        "quantitative easing",
    ],
    "Trade / tariffs": [
        "tariff", "tariffs", "trade war", "trade deal", "trade talks", "import duties",
        "retaliatory", "customs duties", "section 232", "section 301",
    ],
    "Export controls / tech restrictions": [
        "export control", "export controls", "export ban", "entity list", "chip ban",
        "chips act", "chip curbs", "chip exports",
    ],
    "Regulation / antitrust": [
        "antitrust", "ftc", "competition and markets authority", "cma", "regulator",
        "regulators", "regulatory", "probe", "digital markets act", "sec charges",
    ],
    "Fiscal / tax / budget": [
        "budget", "tax cut", "tax cuts", "tax hike", "tax bill", "stimulus", "spending bill",
        "debt ceiling", "government shutdown", "fiscal", "deficit", "treasury secretary",
        "chancellor",
    ],
    "Sanctions / geopolitics": [
        "sanction", "sanctions", "embargo", "ceasefire", "opec", "invasion", "military",
        "missile", "geopolitical",
    ],
    "Healthcare policy": [
        "drug pricing", "drug prices", "medicare", "medicaid", "fda", "most favored nation",
    ],
}

_TOPIC_RE = {
    topic: re.compile(r"\b(?:" + "|".join(re.escape(k) for k in kws) + r")\b", re.IGNORECASE)
    for topic, kws in POLICY_TOPICS.items()
}


def tag_policy_news(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return only the articles whose headline/summary hits a policy topic, with `topics` added."""
    out, seen = [], set()
    for art in items:
        key = art.get("id") or art.get("url")
        if key in seen:
            continue
        seen.add(key)
        text = f"{art.get('headline', '')} {art.get('summary', '')}"
        topics = [t for t, rx in _TOPIC_RE.items() if rx.search(text)]
        if topics:
            out.append({**art, "topics": topics})
    out.sort(key=lambda a: a.get("datetime", 0), reverse=True)
    return out


def topic_counts(tagged: List[Dict[str, Any]]) -> Dict[str, int]:
    counts = {t: 0 for t in POLICY_TOPICS}
    for art in tagged:
        for t in art["topics"]:
            counts[t] += 1
    return {t: n for t, n in sorted(counts.items(), key=lambda kv: -kv[1]) if n}
