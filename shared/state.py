"""Session-state schema + helpers.

We keep all cross-component state in ``st.session_state["app"]`` so each
component can read upstream outputs (e.g., PAR reads DCF + portfolio results).
"""
from __future__ import annotations

from typing import Any

import streamlit as st


# Default global inputs — every value here is user-adjustable in the sidebar.
DEFAULT_INPUTS: dict[str, Any] = {
    # Universe
    "tickers": ["AAPL", "MSFT", "GOOGL", "AMZN", "JPM"],
    # Portfolio price history range (years)
    "history_years": 3,
    # DCF assumptions
    "horizon": 5,
    "revenue_growth": 0.05,
    "ebitda_margin": 0.25,
    "tax_rate": 0.21,
    "da_pct": 0.04,
    "capex_pct": 0.05,
    "nwc_pct": 0.01,
    "wacc": 0.10,
    "terminal_method": "Perpetual Growth",
    "terminal_growth": 0.025,
    "exit_multiple": 10.0,
    "use_simplified": False,
    "fcf_margin": 0.15,
    # Portfolio settings
    "objective": "Maximum Sharpe Ratio",
    "risk_free_rate": 0.05,
    "target_return": 0.15,
    "max_weight": 0.40,
    "min_weight": 0.00,
    # PAR settings
    "par_w_val": 0.60,
    "par_w_alloc": 0.40,
    "par_w_sent": 0.00,          # 0 by default = sentiment off
    "par_use_sentiment": False,
    "par_sent_lookback": 14,
    "par_sent_veto": False,
    "par_threshold": 0.25,
    # Run flag (set True after user clicks "Run")
    "ran": False,
}


def init_state() -> None:
    """Initialize session_state on first load."""
    if "app" not in st.session_state:
        st.session_state["app"] = {
            "inputs": dict(DEFAULT_INPUTS),
            "outputs": {
                "dcf": {},        # ticker -> dcf result dict
                "portfolio": {},  # full portfolio result dict
                "sentiment": {},  # ticker -> sentiment dict
                "par": None,      # PAR action DataFrame
            },
        }


def inputs() -> dict[str, Any]:
    """Convenience accessor for the inputs dict."""
    return st.session_state["app"]["inputs"]


def outputs() -> dict[str, Any]:
    """Convenience accessor for the outputs dict."""
    return st.session_state["app"]["outputs"]


def reset_outputs() -> None:
    """Wipe cached component outputs (called when ticker universe changes)."""
    st.session_state["app"]["outputs"] = {
        "dcf": {},
        "portfolio": {},
        "sentiment": {},
        "par": None,
    }
