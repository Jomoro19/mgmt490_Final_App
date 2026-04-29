"""Display formatting helpers. Pure functions, no Streamlit imports."""
from __future__ import annotations

import math
from typing import Any


def fmt_money(value: float | None, decimals: int = 1, prefix: str = "$") -> str:
    """Format a number into human-readable form (T / B / M / K).

    Returns "N/A" for None or NaN. Uses a proper minus sign for negatives.
    """
    if value is None:
        return "N/A"
    if isinstance(value, float) and math.isnan(value):
        return "N/A"
    abs_val = abs(value)
    sign = "−" if value < 0 else ""
    if abs_val >= 1e12:
        return f"{sign}{prefix}{abs_val / 1e12:,.{decimals}f}T"
    if abs_val >= 1e9:
        return f"{sign}{prefix}{abs_val / 1e9:,.{decimals}f}B"
    if abs_val >= 1e6:
        return f"{sign}{prefix}{abs_val / 1e6:,.{decimals}f}M"
    if abs_val >= 1e3:
        return f"{sign}{prefix}{abs_val / 1e3:,.{decimals}f}K"
    return f"{sign}{prefix}{abs_val:,.{decimals}f}"


def fmt_pct(value: float | None, decimals: int = 2) -> str:
    """Format a decimal as a percentage. 0.123 -> '12.30%'."""
    if value is None:
        return "N/A"
    if isinstance(value, float) and math.isnan(value):
        return "N/A"
    return f"{value * 100:.{decimals}f}%"


def fmt_price(value: float | None, decimals: int = 2) -> str:
    """Format a per-share price."""
    if value is None:
        return "N/A"
    if isinstance(value, float) and math.isnan(value):
        return "N/A"
    return f"${value:,.{decimals}f}"


def safe_float(value: Any) -> float | None:
    """Convert to float, returning None on failure or NaN."""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(f):
        return None
    return f
