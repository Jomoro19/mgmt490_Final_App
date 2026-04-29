"""News-headline sentiment scoring (VADER).

VADER is offline, deterministic, and free — no API keys. Used here to compute
an average compound sentiment score in [-1, +1] across recent yfinance news
headlines for one ticker.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from shared.data_provider import fetch_news

# A single analyzer instance is fine — VADER is pure-Python and stateless.
_ANALYZER = SentimentIntensityAnalyzer()


def _to_datetime(pub: Any) -> datetime | None:
    """Best-effort parse of yfinance publish_time (epoch int or ISO string)."""
    if pub is None:
        return None
    # epoch seconds
    if isinstance(pub, (int, float)):
        try:
            return datetime.fromtimestamp(float(pub), tz=timezone.utc)
        except (ValueError, OSError, OverflowError):
            return None
    # ISO string
    if isinstance(pub, str):
        s = pub.replace("Z", "+00:00")
        try:
            return datetime.fromisoformat(s)
        except ValueError:
            try:
                return datetime.fromtimestamp(float(pub), tz=timezone.utc)
            except (ValueError, OSError, OverflowError):
                return None
    return None


def score_text(text: str) -> float:
    """Return VADER compound score in [-1, +1] for a single string."""
    if not text:
        return 0.0
    return float(_ANALYZER.polarity_scores(text)["compound"])


def score_headlines(
    items: list[dict[str, Any]],
    lookback_days: int = 14,
) -> dict[str, Any]:
    """Filter headlines to ``lookback_days`` and compute the average compound score.

    Returns a dict with ``compound`` (float), ``n_articles`` (int), and
    ``top`` (the 3 most extreme-magnitude headlines used).
    """
    if not items:
        return {"compound": 0.0, "n_articles": 0, "top": []}

    cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)
    scored: list[dict[str, Any]] = []
    for it in items:
        title = it.get("title") or ""
        if not title:
            continue
        dt = _to_datetime(it.get("publish_time"))
        # If we cannot parse a date, include it (lookback filter is best-effort)
        if dt is not None and dt < cutoff:
            continue
        c = score_text(title)
        scored.append({"title": title, "compound": c, "datetime": dt})

    if not scored:
        return {"compound": 0.0, "n_articles": 0, "top": []}

    avg = sum(s["compound"] for s in scored) / len(scored)
    top = sorted(scored, key=lambda s: abs(s["compound"]), reverse=True)[:3]
    return {
        "compound": float(avg),
        "n_articles": len(scored),
        "top": top,
    }


def fetch_and_score(
    ticker: str,
    lookback_days: int = 14,
    max_items: int = 25,
) -> dict[str, Any]:
    """End-to-end: fetch headlines for one ticker and score them."""
    news = fetch_news(ticker, max_items=max_items)
    if not news.get("ok"):
        return {
            "ok": False,
            "error": news.get("error", "news fetch failed"),
            "compound": 0.0,
            "n_articles": 0,
            "top": [],
        }
    scored = score_headlines(news["items"], lookback_days=lookback_days)
    return {"ok": True, "error": None, **scored}
