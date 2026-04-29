"""Centralized data provider.

All yfinance calls go through here so the same ticker is fetched once per
session (Streamlit cache key = function args). Every public function catches
exceptions and returns an explicit error structure — the caller is expected to
display the error, not crash.
"""
from __future__ import annotations

import warnings
from datetime import date
from typing import Any

import pandas as pd
import streamlit as st
import yfinance as yf

warnings.filterwarnings("ignore")


# ───────────────────────────────────────────────────────────────────────────
# Financials (per-ticker)
# ───────────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=600, show_spinner=False)
def fetch_financials(ticker: str) -> dict[str, Any]:
    """Fetch annual financials, info, market price, and shares for one ticker.

    Returns a dict. On failure returns ``{"ok": False, "error": "..."}``;
    on success returns ``{"ok": True, ...}`` with the keys expected by the
    DCF engine.
    """
    if not ticker or not ticker.strip():
        return {"ok": False, "error": "Empty ticker."}

    ticker = ticker.upper().strip()

    try:
        tk = yf.Ticker(ticker)
        try:
            info: dict = tk.info or {}
        except Exception:
            info = {}

        market_price = info.get("regularMarketPrice") or info.get("previousClose")
        if market_price is None:
            return {
                "ok": False,
                "error": f"Ticker '{ticker}' not found or has no price data.",
            }

        income_stmt = tk.financials
        balance_sheet = tk.balance_sheet
        cashflow = tk.cashflow

        if income_stmt is None or income_stmt.empty:
            return {
                "ok": False,
                "error": f"No income-statement data available for '{ticker}'.",
            }

        return {
            "ok": True,
            "ticker": ticker,
            "info": info,
            "income_stmt": income_stmt,
            "balance_sheet": balance_sheet,
            "cashflow": cashflow,
            "market_price": float(market_price),
            "shares_outstanding": info.get("sharesOutstanding"),
            "company_name": info.get("shortName") or info.get("longName") or ticker,
        }
    except Exception as exc:
        return {"ok": False, "error": f"Error fetching '{ticker}': {exc}"}


# ───────────────────────────────────────────────────────────────────────────
# Price panel (multi-ticker, for portfolio optimization)
# ───────────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=600, show_spinner=False)
def fetch_prices(
    tickers: tuple[str, ...],
    start: date,
    end: date,
) -> dict[str, Any]:
    """Download adjusted-close prices for several tickers.

    Returns ``{"ok": True, "prices": DataFrame, "valid": [...], "dropped": [...]}``
    or ``{"ok": False, "error": "..."}``.
    """
    if not tickers:
        return {"ok": False, "error": "No tickers provided."}
    if start >= end:
        return {"ok": False, "error": "Start date must be before end date."}

    try:
        data = yf.download(
            list(tickers),
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
        )
        if data is None or data.empty:
            return {"ok": False, "error": "No price data returned."}

        if isinstance(data.columns, pd.MultiIndex):
            prices = data["Close"]
        else:
            # Single ticker — yfinance returns flat columns
            prices = data[["Close"]]
            prices.columns = list(tickers)

        valid = [
            t for t in tickers
            if t in prices.columns and prices[t].notna().sum() > 30
        ]
        dropped = [t for t in tickers if t not in valid]

        if not valid:
            return {"ok": False, "error": "No tickers had sufficient price data."}

        return {
            "ok": True,
            "prices": prices[valid].dropna(how="all"),
            "valid": valid,
            "dropped": dropped,
        }
    except Exception as exc:
        return {"ok": False, "error": f"Price download failed: {exc}"}


# ───────────────────────────────────────────────────────────────────────────
# News headlines (per ticker, for sentiment)
# ───────────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=600, show_spinner=False)
def fetch_news(ticker: str, max_items: int = 20) -> dict[str, Any]:
    """Fetch recent news headlines via yfinance.

    Returns ``{"ok": True, "items": [{title, publish_time}, ...]}`` or
    ``{"ok": False, "error": "..."}``.
    """
    if not ticker or not ticker.strip():
        return {"ok": False, "error": "Empty ticker."}

    try:
        tk = yf.Ticker(ticker.upper().strip())
        raw = tk.news or []
        items: list[dict[str, Any]] = []
        for n in raw[:max_items]:
            # yfinance returns slightly different shapes across versions
            content = n.get("content", n) if isinstance(n, dict) else {}
            title = (
                content.get("title")
                or n.get("title")
                or n.get("Title")
                or ""
            )
            pub = (
                content.get("pubDate")
                or n.get("providerPublishTime")
                or n.get("publishedAt")
            )
            if title:
                items.append({"title": str(title), "publish_time": pub})
        return {"ok": True, "items": items}
    except Exception as exc:
        return {"ok": False, "error": f"News fetch failed for '{ticker}': {exc}"}
