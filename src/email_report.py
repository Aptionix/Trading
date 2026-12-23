"""
On-demand Email Report
======================

Renders the dashboard's analysis as one HTML email and sends it through
Gmail SMTP. Sent only when you press "Email report" in the sidebar.

Required .env variables:
    EMAIL_SENDER      Gmail address used to send
    EMAIL_PASSWORD    Gmail App Password (not your login password)
    EMAIL_RECIPIENT   Destination address (can be the same as the sender)

Report structure
    1. Summary              market mood, biggest policy-channel moves, model verdicts
    2. Macro & policy       channel moves, policy headlines
    3. Your holdings        technical / long-term / next-session / policy view + reasons
    4. Portfolio signals    rebalance, momentum, risk-reduction flags + reasons
    5. Long-term ideas      top 10 with reasons
    6. Intraday planning    top 10 by expected range vs cost, with reasons
    7. How reliable         out-of-sample record of every model and the screen
"""

import html
import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Any, Dict, List

import pandas as pd

from src import policy
from src.market_data import ticker_name
from src.technical_analysis import label_for_score

SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 465

_GREEN, _RED, _GREY = "#0a7d4f", "#c62828", "#6b7280"


def configured() -> bool:
    return all(os.getenv(k) for k in ("EMAIL_SENDER", "EMAIL_PASSWORD", "EMAIL_RECIPIENT"))


def send(subject: str, html_body: str, text_body: str) -> str:
    """Send the report; returns the recipient address."""
    sender, password = os.getenv("EMAIL_SENDER"), os.getenv("EMAIL_PASSWORD")
    recipient = os.getenv("EMAIL_RECIPIENT")
    recipients = [r.strip() for r in recipient.split(",") if r.strip()]
    msg = MIMEMultipart("alternative")
    msg["Subject"], msg["From"], msg["To"] = subject, sender, ", ".join(recipients)
    msg.attach(MIMEText(text_body, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))
    with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, timeout=30) as smtp:
        smtp.login(sender, password)
        smtp.sendmail(sender, recipients, msg.as_string())
    return ", ".join(recipients)


# ────────────────────────────────────────────────────────────
# HTML helpers
# ────────────────────────────────────────────────────────────

def _e(x: Any) -> str:
    return html.escape(str(x))


def _pct(v, digits=1, sign=True) -> str:
    if v is None or pd.isna(v):
        return "—"
    return f"{v:+.{digits}%}" if sign else f"{v:.{digits}%}"


def _colored(v, text=None) -> str:
    if v is None or pd.isna(v):
        return "—"
    color = _GREEN if v > 0 else _RED if v < 0 else _GREY
    return f"<span style='color:{color}'>{_e(text if text is not None else _pct(v))}</span>"


def _table(headers: List[str], rows: List[List[str]]) -> str:
    th = "".join(f"<th style='text-align:left;padding:4px 8px;border-bottom:1px solid #ccc;"
                 f"font-size:12px;color:#444'>{_e(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td style='padding:4px 8px;border-bottom:1px solid #eee;font-size:13px'>{c}</td>"
                         for c in r) + "</tr>"
        for r in rows)
    return f"<table style='border-collapse:collapse;margin:6px 0 14px'><tr>{th}</tr>{body}</table>"


def _bullets(lines: List[str]) -> str:
    return "<ul style='margin:4px 0 10px;padding-left:20px'>" + "".join(
        f"<li style='font-size:13px;margin:2px 0'>{_e(l)}</li>" for l in lines) + "</ul>"


def _h2(text: str) -> str:
    return f"<h2 style='font-size:17px;margin:22px 0 6px;border-bottom:2px solid #222'>{_e(text)}</h2>"


def _h3(text: str) -> str:
    return f"<h3 style='font-size:14px;margin:12px 0 4px'>{_e(text)}</h3>"


def _note(text: str) -> str:
    return f"<p style='font-size:12px;color:{_GREY};margin:2px 0 8px'>{_e(text)}</p>"


# ────────────────────────────────────────────────────────────
# Sections
# ────────────────────────────────────────────────────────────

def _summary(ctx) -> List[str]:
    lines = []
    reg = ctx["regime"] or {}
    mv = ctx["backdrop"].get("market_vol")
    mood = (f"Market mood {reg['regime']} (stress {reg['stress']:.0f}/100)" if reg
            else "Market mood unavailable (no market data)")
    if mv:
        mood += f"; S&P 500 1-month volatility {mv['vol_1m']:.0%}, above {mv['percentile']:.0%} of the last 3 years"
    lines.append(mood)
    channels = [r for r in ctx["backdrop"]["snapshot"] if r["symbol"] in policy.FACTORS or "/" in r["symbol"]]
    snap = sorted((r for r in channels if r["z_1m"] is not None), key=lambda r: -abs(r["z_1m"]))[:3]
    if snap:
        lines.append("Most unusual policy-channel moves (1 month): " + "; ".join(
            f"{r['name']} {_pct(r['ret_1m'])} (z {r['z_1m']:+.1f})" for r in snap))
    counts = policy.topic_counts(ctx["news"])
    if counts:
        lines.append("Policy headlines: " + ", ".join(f"{t} {n}" for t, n in list(counts.items())[:4]))
    b = ctx["bundle"]
    if b:
        lt = b["lt_eval"]
        lines.append(f"Long-term model: {lt['model']['verdict']} (AUC {lt['model']['auc_3y']:.3f}); "
                     f"screen: {lt['screen']['verdict']}. Ideas ranked by the {lt['ranked_by']}.")
        lines.append(f"Intraday direction model: {b['st_eval']['verdict']} (AUC {b['st_eval']['auc']:.3f}); "
                     f"range model R² {b['range_eval']['r2']:.2f} vs {b['range_eval']['r2_naive']:.2f} naive")
    n_flags = sum(len(v) for v in ctx["signals"].values())
    lines.append(f"Portfolio signals flagged: {n_flags}")
    return lines


def _macro_section(ctx) -> str:
    out = _h2("2. Macro & policy backdrop")
    rows = [[_e(r["name"]), _e(r["symbol"]), _colored(r["ret_1d"], _pct(r["ret_1d"], 2)),
             _colored(r["ret_1m"]), _colored(r["ret_3m"]),
             "—" if r["z_1m"] is None else f"{r['z_1m']:+.1f}", _e(r["meaning"])]
            for r in ctx["backdrop"]["snapshot"]]
    out += _table(["Channel", "Symbol", "1d", "1m", "3m", "1m z", "Tracks"], rows)
    out += _note("Bond ETFs move opposite to yields. z = how unusual the 1-month move is against the "
                 "past 3 years.")
    news = ctx["news"]
    if news:
        out += _h3("Policy headlines (keyword-tagged)")
        out += "<ul style='margin:4px 0 10px;padding-left:20px'>" + "".join(
            f"<li style='font-size:13px;margin:2px 0'><a href='{_e(a['url'])}'>{_e(a['headline'])}</a> "
            f"<span style='color:{_GREY};font-size:11px'>{_e(', '.join(a['topics']))} · "
            f"{_e(a.get('source', ''))} · {_e(a.get('time_str', ''))}</span></li>"
            for a in news[:12]) + "</ul>"
    return out


def _holdings_section(ctx) -> str:
    rows_in = ctx["holdings"]
    if not rows_in:
        return _h2("3. Your holdings") + _note("No holdings.")
    total = sum((r["value"] or 0) for r in rows_in) or 1
    b = ctx["bundle"]
    model_edge = bool(b) and b["lt_eval"]["model"]["edge"]
    rows = []
    for r in rows_in:
        ta, lt, nxt, exp = r["ta"], r["lt"], r["st"], r["exp"]
        rows.append([
            f"<b>{_e(r['ticker'])}</b>", _pct((r["value"] or 0) / total, 1, sign=False),
            _colored(r["ppl_percent"] / 100),
            _e(f"{label_for_score(r['adj_score'])} ({r['adj_score']:+d})") if ta else "—",
            _e(f"{int(lt['passed'])}/4") if lt is not None else "—",
            _pct(lt["prob"], 0, sign=False) if lt is not None and model_edge else "—",
            _pct(nxt["exp_range"], 1, sign=False) if nxt is not None else "—",
            _colored(exp["policy_impact"]) if exp is not None else "—",
        ])
    out = _h2("3. Your holdings")
    out += _table(["Ticker", "Weight", "P&L", "Technical (regime-adj.)", "Screen", "Model P 3m",
                   "Exp. range", "Policy 1m"], rows)
    for r in rows_in:
        ta, lt, nxt, exp = r["ta"], r["lt"], r["st"], r["exp"]
        out += _h3(f"{r['ticker']} — {r['name'] or ticker_name(r['yf'])}")
        lines = []
        if ta:
            lines += [f"Technical: {x}" for x in ta["reasons"][:4]] + [r["regime_note"]]
        if lt is not None:
            lines += [f"Long-term screen: {x}" for x in lt["screen_reasons"]]
        if nxt is not None:
            lines += [f"Next session: {x}" for x in nxt["reasons"][:2]]
        if exp is not None:
            lines += [f"Policy: {x}" for x in policy.exposure_reasons(exp)]
        out += _bullets(lines)
    return out


def _signals_section(ctx) -> str:
    out = _h2("4. Portfolio signals")
    flagged = [(k, s) for k, items in ctx["signals"].items() for s in items]
    if not flagged:
        return out + _note("Nothing flagged.")
    return out + _bullets([f"{k.replace('_', ' ').title()}: {s.get('ticker', '—')} → {s['action']} — "
                           f"{s.get('reason', '')}" for k, s in flagged])


def _long_term_section(ctx) -> str:
    b = ctx["bundle"]
    out = _h2("5. Long-term ideas (3-month horizon)")
    if not b:
        return out + _note("Models unavailable.")
    ev = b["lt_eval"]
    out += _note(f"Ranked by the {ev['ranked_by']}. Model: {ev['model']['verdict']}; screen: "
                 f"{ev['screen']['verdict']}. A ranking without a demonstrated edge describes trend and "
                 "risk today; it is not a forecast.")
    exps = b.get("exposures")
    for t, r in b["lt"].head(10).iterrows():
        model = f" · model P {r['prob']:.0%}" if ev["model"]["edge"] else ""
        out += _h3(f"{t} — {ticker_name(t)} · screen {int(r['passed'])}/4{model}")
        lines = list(r["screen_reasons"])
        if exps is not None and not exps.empty and t in exps.index:
            lines += policy.exposure_reasons(exps.loc[t])
        out += _bullets(lines)
    return out


def _intraday_section(ctx) -> str:
    b = ctx["bundle"]
    out = _h2("6. Intraday planning (next session)")
    if not b:
        return out + _note("Models unavailable.")
    ev = b["st_eval"]
    out += _note(f"Direction model: {ev['verdict']} (AUC {ev['auc']:.3f}; best decile "
                 f"{ev['top_decile_excess_bp']:+.1f} bp above the average stock, "
                 f"{ev['top_decile_net_bp']:+.1f} bp after ~{ev['cost_bp_us']:.0f} bp US / "
                 f"{ev['cost_bp_uk']:.0f} bp UK round-trip cost). "
                 + ("" if ev["edge"] else "No direction is given. ")
                 + "Ranked by expected range relative to cost.")
    rows = []
    for t, r in b["st"].head(10).iterrows():
        rows.append([f"<b>{_e(t)}</b>", _e(ticker_name(t)), "yes" if r["earn_next"] else "",
                     _pct(r["exp_range"], 1, sign=False),
                     _e(f"{r['range_to_cost']:.1f}x"), _colored(r["r1"]), _colored(r["intra"]),
                     "—" if pd.isna(r["rng_5_22"]) else _e(f"{r['rng_5_22']:.2f}x")]
                    + ([_pct(r["p_up"], 0, sign=False)] if ev["edge"] else []))
    out += _table(["Ticker", "Name", "Earnings", "Exp. range", "Range / cost", "Last session", "Open→close",
                   "5d vs 22d range"] + (["P(close > open)"] if ev["edge"] else []), rows)
    return out


def _reliability_section(ctx) -> str:
    b = ctx["bundle"]
    out = _h2("7. How reliable is this?")
    if not b:
        return out
    rows = []
    for name, rec in (("Long-term ML model", b["lt_eval"]["model"]), ("Long-term screen", b["lt_eval"]["screen"])):
        rows.append([_e(name), _e(rec["verdict"]), f"{rec['auc_3y']:.3f}",
                     _e(f"{rec['ic_3y']:+.3f} (t {rec['ic_t_3y']:+.1f})"), _colored(rec["q5_q1_3y"]),
                     _e(" · ".join(f"{y} {v:+.2f}" for y, v in rec["ic_by_year"].items()))])
    out += _table(["Ranking", "Verdict", "AUC 3y", "Rank IC 3y", "Top − bottom fifth / qtr", "IC by year"], rows)
    ev, rv = b["st_eval"], b["range_eval"]
    out += _bullets([
        f"Intraday direction: AUC {ev['auc']:.3f}, accuracy {ev['accuracy']:.1%} "
        f"(always-majority {max(ev['base_rate_up'], 1 - ev['base_rate_up']):.1%}), "
        f"{ev['test_from']} to {ev['test_to']}",
        f"Next-session range: out-of-sample R² {rv['r2']:.2f} vs {rv['r2_naive']:.2f} for 'same as last session'; "
        f"sessions after an earnings report move ~{rv['earn_mult']:.1f}x more",
        f"Walk-forward: retrained every quarter on data available at the time; {b['n_tickers']} stocks, "
        f"~10 years of daily bars; last completed session "
        + ", ".join(f"{m} {d}" for m, d in sorted(b["asof"].items())),
        "The universe is today's watchlist (survivorship): hit rates are flattered, "
        "rank-based measures (AUC, IC) much less so",
    ])
    return out


def render(ctx: Dict[str, Any]) -> tuple:
    """Return (subject, html, text) for the report context built by the dashboard."""
    stamp = ctx["generated"]
    subject = f"Portfolio analysis — {stamp}"
    summary = _summary(ctx)
    body = (
        "<div style='font-family:Helvetica,Arial,sans-serif;color:#111;max-width:900px'>"
        "<h1 style='font-size:20px;margin:0 0 4px'>Portfolio analysis</h1>"
        + _note(f"{stamp} · {ctx['account']} account")
        + _h2("1. Summary") + _bullets(summary)
        + _macro_section(ctx) + _holdings_section(ctx) + _signals_section(ctx)
        + _long_term_section(ctx) + _intraday_section(ctx) + _reliability_section(ctx)
        + _note("Objective information from market data and statistical models. Not financial advice.")
        + "</div>"
    )
    text = f"Portfolio analysis — {stamp}\n\n" + "\n".join(f"- {l}" for l in summary) + \
        "\n\nOpen this email in an HTML-capable client for the full report."
    return subject, body, text
