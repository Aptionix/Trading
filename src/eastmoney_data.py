"""
Eastmoney Data Client

Free, key-free market data from Eastmoney's public quote API — reachable
from mainland China without a VPN (Yahoo/yfinance is not). Used as the
default data source; yfinance remains available as a fallback/toggle.

Symbols use yfinance conventions (AAPL, AZN.L, ^GSPC) and are translated
to Eastmoney "secid" identifiers:
    105.X / 106.X / 107.X   NASDAQ / NYSE / AMEX (resolved by probing)
    155.X                   London Stock Exchange (.L suffix)
    100.X                   global indices (static map)

Requests try a direct connection first (bypassing any VPN proxy — Eastmoney
throttles foreign VPN exit IPs), then fall back to the system proxy.
"""

import time
from typing import Dict, List, Optional

import pandas as pd
import requests

# The kline endpoint is served from several mirror hosts; Eastmoney
# throttles them individually, so rotate until one answers.
_KLINE_HOSTS = [
    "push2his.eastmoney.com",
    "44.push2his.eastmoney.com",
    "92.push2his.eastmoney.com",
    "23.push2his.eastmoney.com",
]
_QUOTE_URL = "https://push2.eastmoney.com/api/qt/ulist.np/get"

# yfinance index symbol → Eastmoney secid. No entry for ^VIX: Eastmoney
# carries VIX ETFs but not the raw CBOE index — callers fall back to yfinance.
_STATIC_SECIDS: Dict[str, str] = {
    "^GSPC": "100.SPX",
    "^IXIC": "100.NDX",   # Eastmoney's NASDAQ Composite
    "^DJI":  "100.DJIA",
    "^FTSE": "100.FTSE",
}

_US_MARKETS = ("105", "106", "107")  # NASDAQ, NYSE, AMEX

# Resolved yfinance symbol → secid (None = known-unresolvable)
_SECID_CACHE: Dict[str, Optional[str]] = {}


def _sessions() -> List[requests.Session]:
    direct = requests.Session()
    direct.trust_env = False
    proxied = requests.Session()
    for s in (direct, proxied):
        s.headers["User-Agent"] = "Mozilla/5.0"
    return [direct, proxied]


_SESSIONS = _sessions()


def _get_json(url: str, params: dict) -> Optional[dict]:
    """GET with direct-then-proxied fallback. Returns parsed JSON or None."""
    for session in _SESSIONS:
        try:
            r = session.get(url, params=params, timeout=10)
            if r.status_code == 200:
                return r.json()
        except Exception:
            continue
    return None


def _quote_rows(secids: List[str]) -> List[dict]:
    """One bulk snapshot request. Invalid secids are silently omitted."""
    if not secids:
        return []
    data = _get_json(_QUOTE_URL, {
        "fltt": 2,  # values as floats (not price*100 ints)
        "secids": ",".join(secids),
        "fields": "f2,f3,f4,f5,f12,f13,f14",
    })
    rows = (data or {}).get("data", {}).get("diff") or []
    if isinstance(rows, dict):
        rows = list(rows.values())
    return [r for r in rows if isinstance(r.get("f2"), (int, float))]


def resolve_secid(symbol: str) -> Optional[str]:
    resolve_secids([symbol])
    return _SECID_CACHE.get(symbol)


def resolve_secids(symbols: List[str]) -> Dict[str, str]:
    """
    Map yfinance symbols to secids. Unknown US symbols are probed against
    NASDAQ/NYSE/AMEX in bulk (one quote request per ~20 symbols); results
    are cached for the process lifetime.
    """
    for sym in symbols:
        if sym in _SECID_CACHE:
            continue
        if sym in _STATIC_SECIDS:
            _SECID_CACHE[sym] = _STATIC_SECIDS[sym]
        elif sym.endswith(".L"):
            _SECID_CACHE[sym] = f"155.{sym[:-2]}"
        elif sym.startswith("^"):
            _SECID_CACHE[sym] = None  # index without a known Eastmoney id

    unknown = [s for s in symbols if s not in _SECID_CACHE]
    for i in range(0, len(unknown), 20):
        chunk = unknown[i:i + 20]
        probes = [f"{m}.{s}" for s in chunk for m in _US_MARKETS]
        found: Dict[str, str] = {}
        for row in _quote_rows(probes):
            code, market = str(row.get("f12")), str(row.get("f13"))
            # First market in _US_MARKETS order wins on the rare dual listing
            if code in chunk and code not in found:
                found[code] = f"{market}.{code}"
        for s in chunk:
            _SECID_CACHE[s] = found.get(s)

    return {s: sid for s in symbols if (sid := _SECID_CACHE.get(s))}


def get_quotes(symbols: List[str]) -> Dict[str, dict]:
    """
    Bulk snapshot: {symbol: {price, change, change_percent, volume}}.
    One HTTP request per 50 symbols (vs one per symbol with yfinance).
    """
    secid_map = resolve_secids(symbols)
    by_secid = {sid: sym for sym, sid in secid_map.items()}
    out: Dict[str, dict] = {}
    secids = list(by_secid)
    for i in range(0, len(secids), 50):
        for row in _quote_rows(secids[i:i + 50]):
            sym = by_secid.get(f"{row.get('f13')}.{row.get('f12')}")
            if sym is None:
                continue
            out[sym] = {
                "price": float(row["f2"]),
                "change": float(row["f4"]) if isinstance(row.get("f4"), (int, float)) else 0.0,
                "change_percent": float(row["f3"]) if isinstance(row.get("f3"), (int, float)) else 0.0,
                "volume": int(row["f5"]) if isinstance(row.get("f5"), (int, float)) else 0,
            }
    return out


def _market_tz(secid: str) -> str:
    market, _, code = secid.partition(".")
    if market == "155" or (market == "100" and code == "FTSE"):
        return "Europe/London"
    return "America/New_York"


def get_history(symbol: str, days: int, interval_minutes: Optional[int] = None) -> pd.DataFrame:
    """
    OHLCV history in yfinance schema (Open/High/Low/Close/Volume columns,
    DatetimeIndex). `days` is a calendar window like yfinance's period.
    interval_minutes=None → daily bars; 60 → hourly bars (tz-aware, converted
    from Eastmoney's Beijing timestamps to the exchange's local time).
    """
    secid = resolve_secid(symbol)
    if secid is None:
        return pd.DataFrame()

    if interval_minutes is None:
        klt, lmt = 101, int(days * 252 / 365) + 8
    else:
        klt, lmt = 60, days * 8 + 8

    params = {
        "secid": secid, "klt": klt, "fqt": 1,  # fqt=1 ≈ auto_adjust=True
        "end": "20500101", "lmt": lmt,
        "fields1": "f1,f2,f3", "fields2": "f51,f52,f53,f54,f55,f56",
    }
    klines = []
    for i, host in enumerate(_KLINE_HOSTS):
        data = _get_json(f"https://{host}/api/qt/stock/kline/get", params)
        klines = ((data or {}).get("data") or {}).get("klines") or []
        if klines:
            if i:  # remember the working mirror for subsequent calls
                _KLINE_HOSTS.insert(0, _KLINE_HOSTS.pop(i))
            break
    if not klines:
        return pd.DataFrame()

    rows = [k.split(",") for k in klines]
    df = pd.DataFrame(rows, columns=["Date", "Open", "Close", "High", "Low", "Volume"])
    df.index = pd.to_datetime(df.pop("Date"))
    df = df.astype(float)[["Open", "High", "Low", "Close", "Volume"]]
    if interval_minutes is not None:
        df.index = df.index.tz_localize("Asia/Shanghai").tz_convert(_market_tz(secid))
    return df


def get_batch_history(symbols: List[str], days: int) -> Dict[str, pd.DataFrame]:
    """Daily history for several symbols (one kline request each, paced)."""
    resolve_secids(symbols)  # bulk-resolve first to avoid per-symbol probes
    out: Dict[str, pd.DataFrame] = {}
    misses = 0
    for sym in symbols:
        hist = get_history(sym, days)
        if len(hist) > 1:
            out[sym] = hist
        else:
            misses += 1
            if misses >= 3 and not out:
                return {}  # endpoint unreachable — let the caller fall back
        time.sleep(0.1)
    return out
