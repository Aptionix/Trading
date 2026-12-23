"""
Machine-Learning Models
=======================

Two pooled models, trained across the whole watchlist (~100 US/UK stocks,
~10 years of daily bars) plus your holdings, instead of one tiny model per
stock.

1. Long-term: 3-month outperformance
   Target  : does the stock beat its home benchmark (SPY for US, FTSE 100 for
             UK) over the next 63 trading days?
   Features: stock characteristics ranked within their market on each date
             (momentum, trend, volatility, drawdown, beta, trading activity)
             plus the macro / policy backdrop shared by all stocks (Fed path,
             long rates, yield curve, dollar, oil, gold, credit, China,
             market volatility and drawdown). The backdrop lets the model
             learn that what works in a calm, falling-rate market differs
             from what works in a rate shock.

2. Next session (intraday, flat by the close)
   Direction: P(close > open) for the next session. Inputs include each
              stock's 3-month intraday and overnight returns relative to its
              market: intraday returns tend to persist during the day, while
              strong overnight returns are followed by weaker days (Lou, Polk
              & Skouras, 2019).
   Range    : expected (high - low) / open for the next session, from a
              log-linear model on recent ranges, market volatility and range,
              implied volatility (VIX level and its 30-day vs 3-month ratio),
              volume, and whether the session follows an earnings report.
              Volatility clusters, so this is far more predictable than
              direction.

Honesty mechanics
-----------------
- Features at date t use data up to t only. Today's bar is dropped while its
  session is still open, so a half-finished day never looks like a close.
- Walk-forward validation: retrain every quarter on everything before it,
  test on the following quarter, with a purge gap so no training label
  overlaps the test window.
- Out-of-sample predictions calibrate the live probabilities (isotonic):
  "55%" means about 55% of similar past calls came true.
- A model whose recent out-of-sample record does not clear MIN_AUC (and,
  for intraday, estimated trading costs) is flagged "no demonstrated edge";
  the dashboard then shows no direction for it.

Educational tool, not financial advice.
"""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, roc_auc_score

from src.policy import FACTORS, US_BENCH, benchmark_for, market_of

LT_HORIZON = 63            # trading days (~3 months)
HISTORY_DAYS = 3650        # ~10 years of daily bars
LT_TEST_DAYS = 5 * 252     # walk-forward test window, long-term model
ST_TEST_DAYS = 2 * 252     # walk-forward test window, next-session models
BLOCK = 63                 # retrain once a quarter during walk-forward
MIN_AUC = 0.52             # out-of-sample AUC below this = no demonstrated edge
WARMUP = 260               # rows before this have most features undefined

# Estimated round-trip cost of one intraday trade in a GBP Trading 212 account
# (assumption): US shares pay the 0.15% FX fee in and out plus spread; UK
# shares pay 0.5% stamp duty on the buy plus spread.
ROUND_TRIP_COST = {"US": 0.0033, "UK": 0.0055}

# Session close (exchange local time) — used to drop an unfinished daily bar.
_SESSION_CLOSE = {"US": ("America/New_York", 16, 0), "UK": ("Europe/London", 16, 35)}

LT_STOCK = ["mom_12_1", "mom_6_1", "ret_1m", "exc_3m", "vol_3m", "vol_ratio",
            "dd_52w", "ma200_gap", "beta", "dv_trend"]
LT_MACRO = ["spy_ret_1m", "spy_vol_1m", "spy_dd", "shy_1m", "ief_1m", "ief_3m", "curve_3m",
            "usd_3m", "oil_3m", "gold_3m", "credit_1m", "china_3m", "bench_ret_3m", "bench_vol_1m"]
LT_FEATS = [f + "_rk" for f in LT_STOCK] + LT_MACRO

ST_FEATS = ["r1_z", "r5_z", "gap_z", "intra_z", "clv", "rng_ratio", "rng_5_22", "vlm_ratio",
            "ma5_gap_z", "ma20_gap_z", "exc1_z", "bench_r1", "bench_intra", "bench_vol_1m",
            "shy_1d", "ief_1d", "uup_1d", "uso_1d", "hyg_1d", "beta", "imom_63", "omom_63"]
RANGE_FEATS = ["rng_1", "rng_5", "rng_22", "bench_vol_1m", "bench_rng", "vlm_ratio",
               "vix_1d", "vix_ts"]  # used in logs
VOL_INDEX = ["^VIX", "^VIX3M"]  # S&P 500 implied volatility, 30-day and 3-month

# label, value format ("pct" | "x" | "num")
LT_LABELS = {
    "mom_12_1": ("12-month momentum (excl. last month)", "pct"),
    "mom_6_1": ("6-month momentum (excl. last month)", "pct"),
    "ret_1m": ("1-month return", "pct"),
    "exc_3m": ("3-month return vs benchmark", "pct"),
    "vol_3m": ("3-month volatility (annualised)", "pct"),
    "vol_ratio": ("1-month vs 6-month volatility", "x"),
    "dd_52w": ("Distance from 52-week high", "pct"),
    "ma200_gap": ("Price vs 200-day average", "pct"),
    "beta": ("Market beta (1y)", "num"),
    "dv_trend": ("Trading activity, 1m vs 6m", "x"),
}


def _model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=500,
        l2_regularization=1.0, random_state=0,
    )


def _ret(s: pd.Series, n: int) -> pd.Series:
    return s / s.shift(n) - 1


# ────────────────────────────────────────────────────────────
# Data preparation
# ────────────────────────────────────────────────────────────

def _completed_bars(h: pd.DataFrame, mkt: str, now: Optional[pd.Timestamp]) -> pd.DataFrame:
    """Drop today's bar if that market's session has not closed yet."""
    tz, hh, mm = _SESSION_CLOSE[mkt]
    now = (now or pd.Timestamp.now(tz="UTC")).tz_convert(tz)
    if len(h) and h.index[-1].date() == now.date() and (now.hour, now.minute) < (hh, mm):
        return h.iloc[:-1]
    return h


def session_key(now: Optional[pd.Timestamp] = None) -> str:
    """Last completed session per market by the clock (weekends skipped, holidays not) — a cache key."""
    now = now or pd.Timestamp.now(tz="UTC")
    out = []
    for mkt, (tz, hh, mm) in _SESSION_CLOSE.items():
        t = now.tz_convert(tz)
        d = t.normalize().tz_localize(None)
        if (t.hour, t.minute) < (hh, mm):
            d -= pd.Timedelta(days=1)
        while d.weekday() >= 5:
            d -= pd.Timedelta(days=1)
        out.append(f"{mkt}:{d.date()}")
    return "|".join(out)


def prepare(data: Dict[str, pd.DataFrame], now: Optional[pd.Timestamp] = None) -> Dict[str, pd.DataFrame]:
    """Normalise every history to a sorted, tz-naive date index of completed sessions."""
    out = {}
    for sym, h in data.items():
        if h is None or h.empty or "Close" not in h.columns:
            continue
        h = h.copy()
        idx = pd.DatetimeIndex(h.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        h.index = idx.normalize()
        h = h[~h.index.duplicated(keep="last")].sort_index().dropna(subset=["Close"])
        for col in ("Open", "High", "Low"):
            if col not in h.columns:
                h[col] = h["Close"]
        if "Volume" not in h.columns:
            h["Volume"] = 0.0
        out[sym] = _completed_bars(h, market_of(sym), now)
    return out


def _macro_frame(data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Policy / macro backdrop, one row per US trading day (shared by all stocks)."""
    spy = data[US_BENCH]["Close"]
    c = {f: (data[f]["Close"].reindex(spy.index).ffill() if f in data
             else pd.Series(np.nan, index=spy.index)) for f in FACTORS}
    m = pd.DataFrame(index=spy.index)
    m["spy_ret_1m"] = _ret(spy, 21)
    m["spy_vol_1m"] = spy.pct_change().rolling(21).std() * np.sqrt(252)
    m["spy_dd"] = spy / spy.rolling(252).max() - 1
    m["shy_1m"] = _ret(c["SHY"], 21)
    m["ief_1m"] = _ret(c["IEF"], 21)
    m["ief_3m"] = _ret(c["IEF"], 63)
    m["curve_3m"] = _ret(c["TLT"], 63) - _ret(c["SHY"], 63)
    m["usd_3m"] = _ret(c["UUP"], 63)
    m["oil_3m"] = _ret(c["USO"], 63)
    m["gold_3m"] = _ret(c["GLD"], 63)
    m["credit_1m"] = _ret(c["HYG"], 21) - _ret(c["IEF"], 21)
    m["china_3m"] = _ret(c["FXI"], 63)
    for f in ("SHY", "IEF", "UUP", "USO", "HYG"):
        m[f"{f.lower()}_1d"] = c[f].pct_change()
    vix, vix3m = (data[s]["Close"].reindex(spy.index).ffill() if s in data
                  else pd.Series(np.nan, index=spy.index) for s in VOL_INDEX)
    m["vix_1d"] = vix / 100 / np.sqrt(252)  # implied daily volatility
    m["vix_ts"] = vix / vix3m               # above 1 when near-term fear exceeds 3-month
    return m


def _earnings_next(idx: pd.DatetimeIndex, mkt: str, when: Optional[pd.DatetimeIndex]) -> pd.Series:
    """
    1.0 where the following session reacts to an earnings report: one released
    after the previous close or before that session's own close. Report dates
    are scheduled in advance, so this is known before the session opens.
    """
    flag = pd.Series(0.0, index=idx)
    if when is None or len(when) == 0 or len(idx) < 2:
        return flag
    tz, hh, mm = _SESSION_CLOSE[mkt]
    local = when.tz_convert(tz) if when.tz is not None else when
    day = pd.DatetimeIndex(local.tz_localize(None) if local.tz is not None else local).normalize()
    after_close = np.array([(x.hour, x.minute) >= (hh, mm) for x in local], dtype=bool)
    react = pd.DatetimeIndex(np.where(after_close, day + pd.offsets.BDay(1), day + pd.offsets.BDay(0)))
    pos = idx.searchsorted(react)
    sessions = set(idx[pos[pos < len(idx)]]) | set(react[pos >= len(idx)])  # snap to real sessions
    nxt = idx[1:].append(pd.DatetimeIndex([idx[-1] + pd.offsets.BDay(1)]))
    return pd.Series(nxt.isin(list(sessions)).astype(float), index=idx)


def _stock_frame(t: str, h: pd.DataFrame, bench: pd.DataFrame, macro: pd.DataFrame,
                 earnings: Optional[pd.DatetimeIndex] = None) -> pd.DataFrame:
    """All features + labels for one ticker. Row t uses data up to t only (labels excepted)."""
    idx = h.index
    c, o, hi, lo, v = (h[k] for k in ("Close", "Open", "High", "Low", "Volume"))
    bc = bench["Close"].reindex(idx).ffill()
    bo = bench["Open"].reindex(idx).ffill()
    r1, rb = c.pct_change(), bc.pct_change()

    d = pd.DataFrame(index=idx)
    d.index.name = "date"
    # Long-term characteristics
    d["mom_12_1"] = c.shift(21) / c.shift(252) - 1
    d["mom_6_1"] = c.shift(21) / c.shift(126) - 1
    d["ret_1m"] = _ret(c, 21)
    d["bench_ret_3m"] = _ret(bc, 63)
    d["exc_3m"] = _ret(c, 63) - d["bench_ret_3m"]
    d["vol_3m"] = r1.rolling(63).std() * np.sqrt(252)
    sd22 = r1.rolling(22).std()
    d["vol_ratio"] = sd22 / r1.rolling(126).std()
    d["dd_52w"] = c / c.rolling(252).max() - 1
    d["ma200_gap"] = c / c.rolling(200).mean() - 1
    d["beta"] = r1.rolling(252).cov(rb) / rb.rolling(252).var()
    dv = c * v
    d["dv_trend"] = dv.rolling(21).mean() / dv.rolling(126).mean().replace(0, np.nan)
    d["bench_vol_1m"] = rb.rolling(21).std() * np.sqrt(252)

    # Next-session features, scaled by the stock's own recent volatility
    sd = sd22.replace(0, np.nan)
    d["r1"] = r1
    d["intra"] = c / o.replace(0, np.nan) - 1
    d["r1_z"] = r1 / sd
    d["r5_z"] = _ret(c, 5) / (sd * np.sqrt(5))
    d["gap_z"] = (o / c.shift(1) - 1) / sd
    d["intra_z"] = d["intra"] / sd
    d["clv"] = ((c - lo) / (hi - lo).replace(0, np.nan)).clip(0, 1)
    rng = ((hi - lo) / o.replace(0, np.nan)).where(lambda x: x > 0)
    d["rng_1"] = rng
    d["rng_5"] = rng.rolling(5, min_periods=3).mean()
    d["rng_22"] = rng.rolling(22, min_periods=15).mean()
    d["rng_ratio"] = rng / d["rng_22"]
    d["rng_5_22"] = d["rng_5"] / d["rng_22"]
    d["vlm_ratio"] = v / v.rolling(20).mean().replace(0, np.nan)
    d["ma5_gap_z"] = (c / c.rolling(5).mean() - 1) / sd
    d["ma20_gap_z"] = (c / c.rolling(20).mean() - 1) / sd
    d["exc1_z"] = (r1 - d["beta"].fillna(1.0) * rb) / sd
    d["bench_r1"] = rb
    d["bench_intra"] = bc / bo.replace(0, np.nan) - 1
    d["bench_rng"] = ((bench["High"] - bench["Low"]) / bench["Open"].replace(0, np.nan)).reindex(idx)
    d["earn_next"] = _earnings_next(idx, market_of(t), earnings)

    # A London close comes before the same day's US close, so UK rows see the last US
    # session completed before that day — identical in training and live scoring.
    if market_of(t) == "UK":
        mac = macro.reindex(idx - pd.Timedelta(days=1), method="ffill").set_axis(idx)
    else:
        mac = macro.reindex(idx).ffill()
    for col in mac.columns:
        d[col] = mac[col]

    # Labels (future data — never used as features). *_end = date the label is known,
    # on the stock's own exchange calendar; used to purge training rows.
    dates = pd.Series(idx, index=idx)
    d["lt_end"] = dates.shift(-LT_HORIZON)
    d["st_end"] = dates.shift(-1)
    fwd = c.shift(-LT_HORIZON) / c - 1 - (bc.shift(-LT_HORIZON) / bc - 1)
    d["lt_fwd"] = fwd
    d["lt_y"] = (fwd > 0).astype(float).where(fwd.notna())
    nxt = c.shift(-1) / o.shift(-1) - 1
    d["st_fwd"] = nxt
    d["st_y"] = (nxt > 0).astype(float).where(nxt.notna())
    d["rng_next"] = rng.shift(-1)

    d["ticker"] = t
    d["mkt"] = market_of(t)
    return d


def _build_panel(data: Dict[str, pd.DataFrame], tickers: List[str],
                 earnings: Optional[Dict[str, pd.DatetimeIndex]] = None) -> pd.DataFrame:
    macro = _macro_frame(data)
    earnings = earnings or {}
    frames = [
        _stock_frame(t, data[t], data[benchmark_for(t)], macro, earnings.get(t))
        for t in tickers
        if t in data and benchmark_for(t) in data and len(data[t]) > 60
    ]
    p = pd.concat(frames).reset_index().replace([np.inf, -np.inf], np.nan)
    p["onight"] = np.log1p(p["r1"]) - np.log1p(p["intra"])
    g = p.groupby(["date", "mkt"])
    for f in LT_STOCK:
        p[f + "_rk"] = g[f].rank(pct=True)
    # 3-month average intraday / overnight return relative to the same market's cross-section
    for col, src in (("imom_63", "intra"), ("omom_63", "onight")):
        rel = p[src] - g[src].transform("mean")
        p[col] = rel.groupby(p["ticker"]).transform(lambda x: x.rolling(63, min_periods=31).mean())
    return p


# ────────────────────────────────────────────────────────────
# Walk-forward validation
# ────────────────────────────────────────────────────────────

def _walk_forward(lab: pd.DataFrame, cal: pd.DatetimeIndex, feats: List[str], ycol: str,
                  endcol: str, test_days: int, horizon: int, step: int = 1):
    """
    Out-of-sample predictions for the last `test_days` sessions. Each quarter is
    predicted by a model trained only on rows whose label was known before that
    quarter starts (purge by each row's own label end date).

    Returns (predictions, model of the latest fold). The latest fold model is the
    one scored live, so the validated record and the calibration describe exactly
    the model in use.
    """
    start = max(len(cal) - test_days - horizon, WARMUP + 252)
    thin = cal[::step]
    preds, model = [], None
    for i0 in range(start, len(cal), BLOCK):
        b0 = cal[i0]
        b1 = cal[i0 + BLOCK] if i0 + BLOCK < len(cal) else cal[-1] + pd.Timedelta(days=1)
        tr = lab[lab[endcol] < b0]
        if step > 1:
            tr = tr[tr["date"].isin(thin)]
        te = lab[(lab["date"] >= b0) & (lab["date"] < b1)]
        if len(tr) < 5000 or te.empty:
            continue
        model = _model().fit(tr[feats], tr[ycol])
        preds.append(te.assign(p_raw=model.predict_proba(te[feats])[:, 1]))
    return (pd.concat(preds) if preds else pd.DataFrame()), model


def _ic_by_date(o: pd.DataFrame, score: str, fwd: str) -> pd.Series:
    """Spearman rank correlation of score vs realised outcome within each (date, market)."""
    keys = ["date", "mkt"]
    o = o.dropna(subset=[score, fwd])
    g = o.groupby(keys)
    r = pd.DataFrame({"date": o["date"], "mkt": o["mkt"],
                      "x": g[score].rank(), "y": g[fwd].rank()})
    r = r[g[score].transform("size") >= 15]
    r["xy"], r["xx"], r["yy"] = r.x * r.y, r.x ** 2, r.y ** 2
    a = r.groupby(keys)[["x", "y", "xy", "xx", "yy"]].mean()
    ic = (a.xy - a.x * a.y) / np.sqrt((a.xx - a.x ** 2) * (a.yy - a.y ** 2))
    return ic.groupby(level="date").mean().dropna()


def _rank_record(o: pd.DataFrame, score: str) -> Dict[str, Any]:
    """Out-of-sample record of a long-term ranking score (model or screen)."""
    ic = _ic_by_date(o, score, "lt_fwd")
    yearly = ic.groupby(ic.index.year).mean()
    recent_start = o["date"].max() - pd.DateOffset(years=3)
    rec = o[o["date"] >= recent_start]
    ic_rec = ic[ic.index >= recent_start]
    # Daily ICs overlap (3-month labels), so the effective sample is ~1 per quarter.
    n_eff = len(ic_rec) / LT_HORIZON
    sd = ic_rec.std(ddof=1)
    t_stat = float(ic_rec.mean() / sd * np.sqrt(n_eff)) if n_eff > 2 and sd > 0 else 0.0

    q = rec.groupby(["date", "mkt"])[score].rank(pct=True, method="first")
    top = rec[q >= 0.8].groupby("date")
    spread = (top["lt_fwd"].mean() - rec[q <= 0.2].groupby("date")["lt_fwd"].mean()).mean()

    auc = float(roc_auc_score(rec["lt_y"], rec[score]))
    edge = auc >= MIN_AUC and t_stat >= 1.0
    neg_years = int((yearly < 0).sum())
    if not edge:
        verdict = "No demonstrated edge"
    elif neg_years >= 2:
        verdict = "Weak, unstable edge"
    else:
        verdict = "Weak edge"
    return {
        "verdict": verdict, "edge": edge,
        "auc_3y": auc, "ic_3y": float(ic_rec.mean()), "ic_t_3y": t_stat,
        "q5_q1_3y": float(spread), "top_hit_3y": float(top["lt_y"].mean().mean()),
        "ic_by_year": {int(y): float(v) for y, v in yearly.items()},
        "test_from": str(o["date"].min().date()), "test_to": str(o["date"].max().date()),
        "n_oos": int(len(o)),
    }


def _st_evaluation(o: pd.DataFrame) -> Dict[str, Any]:
    """
    Direction record. Edge requires AUC >= MIN_AUC and a positive average for the
    model's top decile after removing that day's average move (market drift is not
    skill) and each market's round-trip cost. Long side only: a Trading 212
    Invest / ISA account cannot short.
    """
    auc = float(roc_auc_score(o["st_y"], o["p_raw"]))
    q = o.groupby("date")["p_raw"].rank(pct=True, method="first")
    excess = o["st_fwd"] - o.groupby("date")["st_fwd"].transform("mean")
    top = o.assign(excess=excess, net=excess - o["mkt"].map(ROUND_TRIP_COST))[q >= 0.9].groupby("date")
    excess_bp = float(top["excess"].mean().mean() * 1e4)
    net_bp = float(top["net"].mean().mean() * 1e4)
    acc = float(((o["p_raw"] > 0.5) == (o["st_y"] == 1)).mean())
    beats_chance, beats_cost = auc >= MIN_AUC, net_bp > 0
    edge = beats_chance and beats_cost
    return {
        "verdict": "Edge after costs" if edge else "No demonstrated edge",
        "edge": edge, "beats_chance": beats_chance, "beats_cost": beats_cost,
        "auc": auc, "accuracy": acc, "base_rate_up": float(o["st_y"].mean()),
        "top_decile_excess_bp": excess_bp, "top_decile_net_bp": net_bp,
        "cost_bp_us": ROUND_TRIP_COST["US"] * 1e4, "cost_bp_uk": ROUND_TRIP_COST["UK"] * 1e4,
        "test_from": str(o["date"].min().date()), "test_to": str(o["date"].max().date()),
    }


# ────────────────────────────────────────────────────────────
# Long-term screen (transparent rules, validated like the model)
# ────────────────────────────────────────────────────────────

def _screen(df: pd.DataFrame) -> pd.DataFrame:
    """
    Four plain trend / risk checks per stock, plus a score for ranking:
    checks passed + risk-adjusted 12-month momentum percentile as tie-break.
    Expects LT_STOCK columns and their *_rk ranks (within date and market).
    """
    checks = pd.DataFrame({
        "uptrend": df["ma200_gap"] > 0,
        "momentum": (df["mom_12_1"] > 0) & (df["mom_12_1_rk"] >= 0.5),
        "near_high": df["dd_52w"] >= -0.20,
        "not_extreme_vol": df["vol_3m_rk"] <= 0.8,
    }, index=df.index)
    ram = (df["mom_12_1"] / df["vol_3m"]).groupby([df["date"], df["mkt"]]).rank(pct=True)
    checks["passed"] = checks[["uptrend", "momentum", "near_high", "not_extreme_vol"]].sum(axis=1)
    checks["screen_score"] = checks["passed"] + ram.fillna(0)
    return checks


def _screen_reasons(r: pd.Series) -> List[str]:
    def mark(ok):
        return "Pass" if ok else "Fail"

    def pctile(rk):
        return f", pctile {rk * 100:.0f} in {r.mkt} universe" if pd.notna(rk) else ""

    return [
        f"{mark(r.uptrend)}: price {_fmt(r.ma200_gap, 'pct')} vs its 200-day average",
        f"{mark(r.momentum)}: 12-month momentum (excl. last month) "
        f"{_fmt(r.mom_12_1, 'pct')}{pctile(r.mom_12_1_rk)}",
        f"{mark(r.near_high)}: {_fmt(r.dd_52w, 'pct')} from its 52-week high",
        f"{mark(r.not_extreme_vol)}: 3-month volatility {_fmt(r.vol_3m, 'pct').lstrip('+')} "
        f"annualised{pctile(r.vol_3m_rk)}",
    ]


# ────────────────────────────────────────────────────────────
# Explanations
# ────────────────────────────────────────────────────────────

def _fmt(value: float, kind: str) -> str:
    if pd.isna(value):
        return "n/a"
    return {"pct": f"{value:+.1%}", "x": f"{value:.2f}x", "num": f"{value:.2f}"}[kind]


def _lt_reasons(model, latest: pd.DataFrame) -> Dict[str, List[str]]:
    """
    Per-stock drivers by occlusion: reset one characteristic to the universe
    median and see how far the probability moves. Up to 3 supporting and 2
    opposing drivers, each with its raw value and universe percentile.
    """
    X = latest[LT_FEATS]
    base = model.predict_proba(X)[:, 1]
    contrib = {}
    for f in LT_STOCK:
        Xo = X.copy()
        Xo[f + "_rk"] = 0.5
        contrib[f] = base - model.predict_proba(Xo)[:, 1]
    C = pd.DataFrame(contrib, index=X.index)

    out = {}
    for t in X.index:
        row = C.loc[t].sort_values()
        pos = [f for f, v in row[::-1].items() if v > 0.002][:3]
        neg = [f for f, v in row.items() if v < -0.002][:2]
        lines = []
        for f in pos + neg:
            label, kind = LT_LABELS[f]
            rk = latest.at[t, f + "_rk"]
            pct = f"pctile {rk * 100:.0f} in {latest.at[t, 'mkt']} universe" if pd.notna(rk) else "no rank"
            lines.append(f"{label} {_fmt(latest.at[t, f], kind)} ({pct}): "
                         f"{'+' if C.at[t, f] > 0 else '-'}{abs(C.at[t, f]) * 100:.1f} pts")
        out[t] = lines or ["No single characteristic moves the probability by more than 0.2 pts"]
    return out


def _range_X(df: pd.DataFrame) -> pd.DataFrame:
    """Range-model inputs: logs of RANGE_FEATS plus the earnings flag."""
    X = np.log(df[RANGE_FEATS].clip(lower=1e-4))
    X["vlm_ratio"] = np.log(df["vlm_ratio"].clip(lower=0.05))
    X["earn_next"] = df["earn_next"]
    return X


def _st_reasons(row: Any, edge: bool, auc: float, earn_mult: float) -> List[str]:
    avgs = ", ".join(f"{n}-day avg {v:.1%}" for n, v in ((5, row.rng_5), (22, row.rng_22)) if pd.notna(v))
    lines = [f"Expected range next session ~{row.exp_range:.1%} of price" + (f" ({avgs})" if avgs else "")]
    if row.earn_next:
        lines.append(f"Earnings report due: in the past, ranges on such sessions were ~{earn_mult:.1f}x "
                     "what recent ranges alone implied")
    if pd.notna(row.rng_5_22) and row.rng_5_22 > 1.2:
        lines.append(f"Volatility expanding: 5-day range {row.rng_5_22:.1f}x the 22-day average")
    elif pd.notna(row.rng_5_22) and row.rng_5_22 < 0.8:
        lines.append(f"Volatility contracting: 5-day range {row.rng_5_22:.1f}x the 22-day average")
    lines.append(f"Estimated round-trip cost {row.cost:.2%}; expected range covers it "
                 f"{row.range_to_cost:.1f}x")
    if pd.notna(row.r1):
        clv = f", closed at {row.clv:.0%} of the day's range" if pd.notna(row.clv) else ""
        lines.append(f"Last session {row.r1:+.1%} close-to-close, {row.intra:+.1%} open-to-close{clv}")
    if pd.notna(row.vlm_ratio) and row.vlm_ratio > 1.5:
        lines.append(f"Volume {row.vlm_ratio:.1f}x its 20-day average")
    if edge:
        lines.append(f"Direction model: P(close > open) {row.p_up:.0%} (walk-forward AUC {auc:.2f})")
    return lines


# ────────────────────────────────────────────────────────────
# Public entry point
# ────────────────────────────────────────────────────────────

def run(raw: Dict[str, pd.DataFrame], tickers: List[str], now: Optional[pd.Timestamp] = None,
        earnings: Optional[Dict[str, pd.DatetimeIndex]] = None) -> Optional[Dict[str, Any]]:
    """
    Train, validate and score both models.

    Args:
        raw:     {symbol: daily OHLCV} for the stocks plus benchmarks and the
                 policy-channel ETFs (see src.policy.policy_symbols()).
        tickers: stocks to model (watchlist + holdings, yfinance symbols).
        earnings: {symbol: earnings announcement timestamps}, optional; feeds the
                 range model's earnings flag.

    Live scores come from the latest walk-forward fold, i.e. the validated model.

    Returns dict (None if the US benchmark is missing or history is too short
    for an out-of-sample record):
        lt        DataFrame by ticker: prob (calibrated P(outperform, 3m)),
                  model_pctile (within its market), screen checks and
                  screen_score, raw characteristics, screen_reasons,
                  model_drivers; sorted by lt_eval["ranked_by"]
        lt_eval   walk-forward records {"model", "screen", "ranked_by"}
        st        DataFrame by ticker: exp_range, cost, range_to_cost, earn_next,
                  p_up, reasons
        st_eval   walk-forward record of the direction model
        range_eval  out-of-sample R^2 of the range model vs a naive one, the
                  range multiple on earnings sessions, and the latest VIX level
                  and 30-day / 3-month ratio (when available)
        asof      {"US": date, "UK": date} last completed session per market;
                  the next-session view is for the session after it
    """
    data = prepare(raw, now)
    if US_BENCH not in data:
        return None
    cal = data[US_BENCH].index
    panel = _build_panel(data, [t for t in dict.fromkeys(tickers) if t in data], earnings)

    latest = panel.sort_values("date").groupby("ticker").tail(1).set_index("ticker")
    latest = latest[latest["date"] >= cal[-1] - pd.Timedelta(days=10)].copy()  # drop stale series
    asof = latest.groupby("mkt")["date"].max().dt.strftime("%Y-%m-%d").to_dict()
    # Rank today's snapshot within each market even if a series is a session behind.
    latest["date"] = latest.groupby("mkt")["date"].transform("max")
    for f in LT_STOCK:
        latest[f + "_rk"] = latest.groupby("mkt")[f].rank(pct=True)

    # ── Long-term: model and screen, validated on the same out-of-sample rows ──
    lab = panel.dropna(subset=["lt_y"])
    oos, lt_model = _walk_forward(lab, cal, LT_FEATS, "lt_y", "lt_end", LT_TEST_DAYS, LT_HORIZON, step=5)
    if oos.empty:
        return None  # not enough history for an out-of-sample record
    oos["screen_score"] = _screen(oos)["screen_score"]
    lt_eval = {"model": _rank_record(oos, "p_raw"), "screen": _rank_record(oos, "screen_score")}
    # Rank by the model only once it has shown an edge; otherwise by the transparent screen.
    lt_eval["ranked_by"] = "model" if lt_eval["model"]["edge"] else "screen"
    iso = IsotonicRegression(out_of_bounds="clip").fit(oos["p_raw"], oos["lt_y"])

    lt = latest[["date", "mkt"] + LT_STOCK + [f + "_rk" for f in LT_STOCK]].copy()
    lt["p_raw"] = lt_model.predict_proba(latest[LT_FEATS])[:, 1]
    lt["prob"] = iso.predict(lt["p_raw"])
    lt["model_pctile"] = lt.groupby("mkt")["p_raw"].rank(pct=True)
    lt = lt.join(_screen(lt))
    lt["screen_reasons"] = [_screen_reasons(r) for _, r in lt.iterrows()]
    lt["model_drivers"] = pd.Series(_lt_reasons(lt_model, latest))
    lt = lt.sort_values("p_raw" if lt_eval["ranked_by"] == "model" else "screen_score", ascending=False)

    # ── Next session: direction ──
    lab = panel[panel["date"] >= cal[WARMUP]].dropna(subset=["st_y"])
    oos, st_model = _walk_forward(lab, cal, ST_FEATS, "st_y", "st_end", ST_TEST_DAYS, 1)
    if oos.empty:
        return None
    st_eval = _st_evaluation(oos)
    iso = IsotonicRegression(out_of_bounds="clip").fit(oos["p_raw"], oos["st_y"])

    # ── Next session: range (log-linear; see _range_X) ──
    core = ["rng_1", "rng_5", "rng_22", "bench_vol_1m", "rng_next"]
    rl = panel.dropna(subset=core)
    rl = rl[(rl[core] > 0).all(axis=1)]
    Xr, yr = _range_X(rl), np.log(rl["rng_next"])
    fill = Xr.median().fillna(0.0)
    Xr = Xr.fillna(fill)
    split = (rl["date"] < cal[-ST_TEST_DAYS]).values
    rm = LinearRegression().fit(Xr[split], yr[split])
    range_eval = {
        "r2": float(r2_score(yr[~split], rm.predict(Xr[~split]))),
        "r2_naive": float(r2_score(yr[~split], Xr.loc[~split, "rng_1"])),  # tomorrow = today
    }
    rm = LinearRegression().fit(Xr, yr)
    range_eval["earn_mult"] = float(np.exp(rm.coef_[list(Xr.columns).index("earn_next")]))
    vx = panel.loc[panel["mkt"] == "US", ["date", "vix_1d", "vix_ts"]].dropna().sort_values("date")
    if len(vx):
        range_eval["vix"] = float(vx["vix_1d"].iloc[-1] * 100 * np.sqrt(252))
        range_eval["vix_ts"] = float(vx["vix_ts"].iloc[-1])

    st_ = latest[["date", "mkt", "r1", "intra", "clv", "vlm_ratio", "rng_5", "rng_22", "rng_5_22",
                  "earn_next"]].copy()
    st_["p_up"] = iso.predict(st_model.predict_proba(latest[ST_FEATS])[:, 1])
    st_["exp_range"] = np.exp(rm.predict(_range_X(latest).fillna(fill)))
    st_["cost"] = st_["mkt"].map(ROUND_TRIP_COST)
    st_["range_to_cost"] = st_["exp_range"] / st_["cost"]
    st_["reasons"] = [_st_reasons(r, st_eval["edge"], st_eval["auc"], range_eval["earn_mult"])
                      for r in st_.itertuples()]
    st_ = st_.sort_values("range_to_cost", ascending=False)

    return {
        "lt": lt, "lt_eval": lt_eval,
        "st": st_, "st_eval": st_eval, "range_eval": range_eval,
        "asof": asof,
        "n_tickers": int(panel["ticker"].nunique()),
    }
