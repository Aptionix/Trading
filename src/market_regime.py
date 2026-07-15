"""
Market Regime Module
====================

Derives a market-wide *mood* — CALM / CAUTIOUS / FEAR / PANIC — from live data,
and folds that mood into a per-ticker technical score.

Why this exists
---------------
The technical analysis in `technical_analysis.py` scores a stock in isolation:
a name can read "oversold → bounce / LONG" while the entire market is in
free-fall, where oversold usually just gets *more* oversold. This module gives
the dashboard awareness of the broader tape so a STRONG LONG during a panic is
discounted rather than taken at face value.

Inputs (all already fetched elsewhere — no new credentials needed)
------------------------------------------------------------------
  - VIX level + 1-day change   — the classic "fear index" (^VIX in the indices)
  - Equity-index breadth/trend — today's % moves across S&P / NASDAQ / Dow / FTSE
  - Top-mover spread           — advancers vs decliners among today's big movers

News sentiment (the 4th signal you picked) is read by the DeepSeek advisor,
which sees headlines directly; the deterministic regime here stays purely
numeric so the dashboard still works with no API key.

These are educational signals, NOT financial advice.
"""

from typing import Dict, Any, List, Optional

from src.technical_analysis import label_for_score


# ────────────────────────────────────────────────────────────
# Regime buckets — ordered calm → panic
# ────────────────────────────────────────────────────────────

# label: (max_stress_exclusive, color, emoji, long-score factor, additive bias, short factor)
#   long_factor : multiply a positive (long) score by this — risk-off caps longs
#   bias        : flat add (always <= 0 in stress) — pulls everything risk-off
#   short_factor: multiply a negative (short) score by this — modest extra short
#                 conviction when the tape is weak (capped to avoid chasing)
_REGIMES = [
    # label,       max_stress, color,     emoji, long_f, bias, short_f
    ("CALM",        25.0,      "#00E5A0", "🟢",   1.00,    0,   1.00),
    ("CAUTIOUS",    50.0,      "#FFC107", "🟡",   0.85,   -3,   1.00),
    ("FEAR",        75.0,      "#FF9800", "🟠",   0.60,   -8,   1.10),
    ("PANIC",      1e9,        "#FF5252", "🔴",   0.40,  -15,   1.20),
]

# yfinance index symbol used for the VIX in the indices snapshot
_VIX_SYMBOL = "^VIX"
# Equity indices used for breadth (everything except VIX)
_EQUITY_SYMBOLS = {"^GSPC", "^IXIC", "^DJI", "^FTSE"}


def _regime_for_stress(stress: float) -> tuple:
    for entry in _REGIMES:
        if stress < entry[1]:
            return entry
    return _REGIMES[-1]


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _interp(x: float, points: List[tuple]) -> float:
    """
    Piecewise-linear interpolation. `points` is an ascending list of (x, y).
    Values below/above the range clamp to the first/last y.
    """
    if x <= points[0][0]:
        return points[0][1]
    if x >= points[-1][0]:
        return points[-1][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x <= x1:
            t = (x - x0) / (x1 - x0) if x1 != x0 else 0.0
            return y0 + t * (y1 - y0)
    return points[-1][1]


# ────────────────────────────────────────────────────────────
# Component → stress contributions (each 0..100, higher = more fear)
# ────────────────────────────────────────────────────────────

def _vix_stress(vix_level: Optional[float], vix_change_pct: Optional[float]) -> float:
    """
    VIX is the dominant gauge. Rough convention:
      <15 complacent · ~15-20 normal · 20-30 elevated · 30-40 fear · >40 panic.
    A sharp 1-day VIX spike adds extra stress even from a low base.
    """
    if vix_level is None:
        return None
    base = _interp(vix_level, [(12, 0), (15, 10), (20, 30), (30, 70), (40, 92), (55, 100)])
    spike = 0.0
    if vix_change_pct is not None and vix_change_pct > 0:
        spike = _interp(vix_change_pct, [(0, 0), (10, 8), (25, 18), (50, 25)])
    return _clamp(base + spike, 0, 100)


def _index_stress(equity_moves: List[float]) -> Optional[float]:
    """
    Breadth + depth of today's equity-index moves. A broad, deep selloff
    (most indices down, average move sharply negative) reads as high stress.
    """
    if not equity_moves:
        return None
    avg = sum(equity_moves) / len(equity_moves)
    down_frac = sum(1 for m in equity_moves if m < 0) / len(equity_moves)
    # Average move: +1% → calm, flat → mild, -2% → fear, -3.5%+ → panic.
    depth = _interp(avg, [(-3.5, 100), (-2.0, 70), (-1.0, 45), (0.0, 20), (1.0, 5), (2.0, 0)])
    # Breadth scales the depth: all-down amplifies, all-up dampens.
    breadth = 0.4 + 0.6 * down_frac
    return _clamp(depth * breadth, 0, 100)


def _mover_stress(movers: List[Dict[str, Any]]) -> Optional[float]:
    """
    Among today's biggest movers, what share are *down*? Broad selling
    (decliners dominating the big moves) is a risk-off tell.
    """
    if not movers:
        return None
    downs = sum(1 for m in movers if m.get("change_percent", 0) < 0)
    total = len(movers)
    if total == 0:
        return None
    down_frac = downs / total
    # 50/50 → neutral, 80% down → elevated, ~all down → high.
    return _clamp(_interp(down_frac, [(0.4, 0), (0.5, 20), (0.7, 50), (0.85, 75), (1.0, 100)]), 0, 100)


# ────────────────────────────────────────────────────────────
# Public: compute the regime
# ────────────────────────────────────────────────────────────

def compute_regime(
    indices: List[Dict[str, Any]],
    movers: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Combine the available signals into a single market regime.

    Args:
        indices: output of MarketDataClient.get_market_summary() — a list of
                 {name, symbol, price, change, change_percent}, expected to
                 include the VIX (^VIX) and the equity indices.
        movers:  optional list of today's movers (each with change_percent),
                 used for the breadth/spread signal. Safe to omit.

    Returns:
        Dict describing the regime: label, stress (0..100), color/emoji,
        a one-line headline, human-readable reasons, and the raw components.
        Weights renormalise across whichever components are available, so the
        function still returns a sensible regime if (say) the VIX is missing.
    """
    indices = indices or []
    by_symbol = {i.get("symbol"): i for i in indices}

    # VIX
    vix = by_symbol.get(_VIX_SYMBOL)
    vix_level = vix.get("price") if vix else None
    vix_change = vix.get("change_percent") if vix else None

    # Equity-index moves (exclude VIX itself)
    equity_moves = [
        i.get("change_percent", 0.0)
        for i in indices
        if i.get("symbol") in _EQUITY_SYMBOLS
    ]

    # Component stresses (None when their input is unavailable)
    comp = {
        "vix":   (_vix_stress(vix_level, vix_change), 0.50),
        "index": (_index_stress(equity_moves),        0.35),
        "mover": (_mover_stress(movers or []),        0.15),
    }

    # Weighted average over available components, renormalising weights.
    num = sum(val * w for val, w in comp.values() if val is not None)
    den = sum(w for val, w in comp.values() if val is not None)
    stress = round(num / den, 1) if den > 0 else 0.0

    label, _max, color, emoji, long_f, bias, short_f = _regime_for_stress(stress)

    # Build reasons
    reasons: List[str] = []
    if vix_level is not None:
        chg = f" ({vix_change:+.1f}% today)" if vix_change is not None else ""
        reasons.append(f"VIX at {vix_level:.1f}{chg} — "
                       + ("low/complacent" if vix_level < 17 else
                          "elevated" if vix_level < 25 else
                          "high fear" if vix_level < 35 else "extreme"))
    if equity_moves:
        avg = sum(equity_moves) / len(equity_moves)
        n_down = sum(1 for m in equity_moves if m < 0)
        reasons.append(f"Equity indices avg {avg:+.2f}% today, "
                       f"{n_down}/{len(equity_moves)} lower")
    if movers:
        downs = sum(1 for m in movers if m.get("change_percent", 0) < 0)
        reasons.append(f"Top movers skew {downs}/{len(movers)} to the downside")

    headline = {
        "CALM":     "Markets calm — risk-on conditions",
        "CAUTIOUS": "Markets cautious — mild risk-off undertone",
        "FEAR":     "Markets under stress — risk-off",
        "PANIC":    "Markets in panic — broad risk-off / capitulation",
    }[label]

    return {
        "regime": label,
        "stress": stress,
        "color": color,
        "emoji": emoji,
        "headline": headline,
        "reasons": reasons,
        "adjust": {"long_factor": long_f, "bias": bias, "short_factor": short_f},
        "components": {
            "vix_level": vix_level,
            "vix_change_pct": vix_change,
            "equity_avg_pct": round(sum(equity_moves) / len(equity_moves), 2) if equity_moves else None,
            "equity_down": f"{sum(1 for m in equity_moves if m < 0)}/{len(equity_moves)}" if equity_moves else None,
            "mover_down_frac": round(sum(1 for m in (movers or []) if m.get('change_percent', 0) < 0) / len(movers), 2) if movers else None,
        },
    }


# ────────────────────────────────────────────────────────────
# Public: fold the regime into a technical score
# ────────────────────────────────────────────────────────────

def apply_regime_to_score(score: int, regime: Dict[str, Any]) -> int:
    """
    Adjust a -100..+100 technical score for the current market regime.

    Long (positive) conviction is dampened in risk-off tape and a flat risk-off
    bias is applied; short (negative) conviction is modestly amplified when the
    tape is weak. Calm markets leave the score unchanged.
    """
    adj = regime.get("adjust", {})
    long_f = adj.get("long_factor", 1.0)
    short_f = adj.get("short_factor", 1.0)
    bias = adj.get("bias", 0)

    if score >= 0:
        out = score * long_f + bias
    else:
        out = score * short_f + bias
    return int(_clamp(round(out), -100, 100))


def adjusted_recommendation(score: int, regime: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convenience: return the regime-adjusted score and its label alongside the
    raw ones, plus a short note on what the regime changed.

    Returns {raw_score, raw_label, adj_score, adj_label, note}.
    """
    adj_score = apply_regime_to_score(score, regime)
    raw_label = label_for_score(score)
    adj_label = label_for_score(adj_score)
    delta = adj_score - score
    if delta == 0:
        note = "unchanged by market regime"
    else:
        note = (f"{regime.get('regime', '—').title()} market "
                f"{'lifted' if delta > 0 else 'cut'} conviction by {abs(delta)} pts")
    return {
        "raw_score": score,
        "raw_label": raw_label,
        "adj_score": adj_score,
        "adj_label": adj_label,
        "note": note,
    }
