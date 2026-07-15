"""
AI Advisor — DeepSeek
=====================

A thin wrapper around the DeepSeek API that turns the dashboard's numeric
signals into a plain-language opinion. Two entry points:

  - ticker_verdict()  : a short per-ticker call ("oversold but market in panic —
                        wait") combining technicals + market regime + headlines.
  - chat()            : free-form Q&A about a ticker or the market.

DeepSeek is OpenAI-compatible, so we use the `openai` client pointed at
`https://api.deepseek.com`. Configuration (in .env):

    DEEPSEEK_API_KEY   your key from https://platform.deepseek.com  (required)
    DEEPSEEK_MODEL     "deepseek-chat" (V3, default) or "deepseek-reasoner" (R1)

Safety / scope
--------------
This is an ADVICE-ONLY assistant. It reads market data and writes opinions; it
has no access to the broker and never places orders. Portfolio details are only
included in prompts when the caller explicitly passes them (the dashboard gates
this behind a setting), since requests are sent to a third-party provider.
"""

import os
from typing import Dict, Any, List, Optional

from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"

_SYSTEM_PROMPT = (
    "You are a concise market analyst embedded in a personal trading dashboard. "
    "You weigh three things together: (1) the stock's technical signals, "
    "(2) the current market regime / mood (e.g. calm vs panic), and "
    "(3) recent news headlines. Crucially, you put the technicals in the context "
    "of the broader market: an 'oversold, buy-the-dip' technical reading means "
    "something very different in a calm tape than during a market-wide panic, "
    "where oversold often gets more oversold. "
    "Be direct and brief. Give a clear stance and name the single biggest risk. "
    "This is educational analysis, not financial advice, and you never have "
    "access to place trades."
)


class AIAdvisor:
    """DeepSeek-backed advisor. Degrades gracefully when unconfigured."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ):
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        self.model = model or os.getenv("DEEPSEEK_MODEL", DEFAULT_MODEL)

    # ------------------------------------------------------------------ #
    # Status                                                               #
    # ------------------------------------------------------------------ #

    @property
    def configured(self) -> bool:
        """True if an API key is present (the package is checked lazily)."""
        return bool(self.api_key)

    def _client(self):
        """
        Build the OpenAI-compatible client lazily so importing this module
        never requires the `openai` package to be installed.
        """
        try:
            from openai import OpenAI
        except ImportError as e:
            raise RuntimeError(
                "The 'openai' package is required for the AI advisor. "
                "Install it with: pip install openai"
            ) from e
        return OpenAI(api_key=self.api_key, base_url=BASE_URL)

    def _complete(self, messages: List[Dict[str, str]], max_tokens: int = 600) -> str:
        """Single chat completion → assistant text, with errors surfaced inline."""
        if not self.configured:
            return ("⚠️ DeepSeek is not configured. Add DEEPSEEK_API_KEY to your "
                    ".env (get one at platform.deepseek.com).")
        try:
            client = self._client()
            resp = client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.4,
                stream=False,
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            return f"⚠️ DeepSeek request failed: {type(e).__name__}: {e}"

    # ------------------------------------------------------------------ #
    # Per-ticker verdict                                                   #
    # ------------------------------------------------------------------ #

    def ticker_verdict(
        self,
        ticker: str,
        ta: Dict[str, Any],
        regime: Dict[str, Any],
        headlines: Optional[List[Dict[str, Any]]] = None,
        holding: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Produce a short verdict for one ticker.

        Args:
            ticker:   display symbol.
            ta:       technical_analysis.analyze() output (+ optional adjusted score).
            regime:   market_regime.compute_regime() output.
            headlines: recent news dicts (uses 'headline' / 'summary').
            holding:  optional {quantity, ppl_percent, value} — only pass if the
                      user has opted to share portfolio context.
        """
        msg = self._render_ticker_prompt(ticker, ta, regime, headlines, holding)
        return self._complete(
            [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": msg},
            ],
            max_tokens=450,
        )

    @staticmethod
    def _render_ticker_prompt(
        ticker: str,
        ta: Dict[str, Any],
        regime: Dict[str, Any],
        headlines: Optional[List[Dict[str, Any]]],
        holding: Optional[Dict[str, Any]],
    ) -> str:
        lines = [f"Ticker: {ticker}", ""]

        lines.append("MARKET REGIME:")
        lines.append(f"  Mood: {regime.get('regime', '—')} "
                     f"(stress {regime.get('stress', '—')}/100) — {regime.get('headline', '')}")
        for r in regime.get("reasons", []):
            lines.append(f"  - {r}")
        lines.append("")

        lines.append("TECHNICALS:")
        raw = ta.get("raw_score", ta.get("score"))
        adj = ta.get("adj_score")
        if adj is not None and adj != raw:
            lines.append(f"  Technical score: {raw:+d} (raw) → {adj:+d} after market-regime adjustment")
        else:
            lines.append(f"  Technical score: {ta.get('score'):+d} ({ta.get('recommendation', '')})")
        lines.append(f"  Price {ta.get('price')}, day {ta.get('daily_change')}%, "
                     f"RSI {ta.get('rsi14')}, MACD hist {ta.get('macd_hist')}, "
                     f"Bollinger pos {ta.get('bb_pos')}%, Stoch %K {ta.get('stoch_k')}")
        for reason in ta.get("reasons", [])[:8]:
            lines.append(f"  - {reason}")
        lines.append("")

        if headlines:
            lines.append("RECENT HEADLINES:")
            for h in headlines[:6]:
                head = h.get("headline", "").strip()
                if head:
                    lines.append(f"  - {head}")
            lines.append("")

        if holding:
            lines.append("MY POSITION (context):")
            lines.append(f"  Holding {holding.get('quantity', '—')} units, "
                         f"P&L {holding.get('ppl_percent', '—')}%, "
                         f"value {holding.get('value', '—')}")
            lines.append("")

        lines.append(
            "In 3-4 sentences: give a stance (Buy / Accumulate / Hold / Trim / "
            "Avoid / Short-bias), explain how the market regime changes the read "
            "of the technicals, and name the single biggest risk right now."
        )
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    # Free-form chat                                                       #
    # ------------------------------------------------------------------ #

    def chat(
        self,
        history: List[Dict[str, str]],
        context: Optional[str] = None,
    ) -> str:
        """
        Continue a chat conversation.

        Args:
            history: list of {role: "user"|"assistant", content: str}.
            context: optional system-level context block (market regime,
                     and — only if the user opted in — portfolio summary).
        """
        system = _SYSTEM_PROMPT
        if context:
            system = f"{_SYSTEM_PROMPT}\n\nCurrent context:\n{context}"
        messages = [{"role": "system", "content": system}, *history]
        return self._complete(messages, max_tokens=800)
