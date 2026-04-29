"""
MGMT 490 — AI for Finance | Final Capstone
==========================================
Integrated Finance Application combining:
  1. DCF Corporate Valuation (Project 1)
  2. Mean-Variance Portfolio Optimizer (Project 2)
  3. Position Action Recommender — PAR (own component)

Single entry point. Modular components in ./components, shared utilities
in ./shared. Global sidebar drives all components; cross-component
sensitivity is demonstrated in the Sensitivity tab.
"""
from __future__ import annotations

from datetime import date, timedelta

import streamlit as st

from shared import state
from shared.data_provider import fetch_financials, fetch_prices
from components.dcf import view as dcf_view
from components.portfolio import view as port_view
from components.par import view as par_view
from components.sensitivity import view as sens_view

# ───────────────────────────────────────────────────────────────────────────
# Page config
# ───────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Integrated Finance App — MGMT 490",
    page_icon="📈",
    layout="wide",
)

state.init_state()

# ───────────────────────────────────────────────────────────────────────────
# Light styling — keeps the app readable in both light and dark themes
# ───────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* Tighter top padding so the title sits closer to the toolbar */
    .block-container { padding-top: 2rem; }
    /* Make tab labels easier to scan */
    button[data-baseweb="tab"] { font-size: 0.95rem; font-weight: 600; }
    /* Soft accent on metric cards */
    div[data-testid="stMetric"] {
        background: rgba(99, 110, 250, 0.06);
        border: 1px solid rgba(99, 110, 250, 0.18);
        border-radius: 10px;
        padding: 10px 14px;
    }
    /* Right-align expander chevrons consistently */
    details > summary { font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ───────────────────────────────────────────────────────────────────────────
# Header
# ───────────────────────────────────────────────────────────────────────────
st.title("📈 Integrated Finance Application")
st.caption(
    "DCF Valuation × Portfolio Optimization × Position Action Recommender — "
    "MGMT 490 Final Capstone"
)

# ───────────────────────────────────────────────────────────────────────────
# Global sidebar — universe + run trigger
# (Component-specific sliders live inside each tab to keep the sidebar short.)
# ───────────────────────────────────────────────────────────────────────────
inp = state.inputs()

with st.sidebar:
    st.header("🎯 Universe")
    tickers_raw = st.text_input(
        "Tickers (comma-separated)",
        value=", ".join(inp["tickers"]),
        help="1–15 US stock tickers. Example: AAPL, MSFT, JPM, JNJ, XOM",
    )
    new_tickers = [
        t.strip().upper() for t in tickers_raw.split(",") if t.strip()
    ]

    st.caption(f"{len(new_tickers)} ticker(s) entered")

    st.subheader("Price History")
    history_years = st.slider(
        "Years of history (for portfolio)",
        min_value=1, max_value=10, value=inp["history_years"],
    )

    st.divider()
    run_button = st.button(
        "🚀 Load Data & Run All",
        type="primary",
        use_container_width=True,
    )

    st.caption(
        "Click **Run** after changing tickers. "
        "All other parameters live inside each tab and update live."
    )

# Persist universe + history
if new_tickers != inp["tickers"]:
    inp["tickers"] = new_tickers
    state.reset_outputs()
inp["history_years"] = history_years

# ───────────────────────────────────────────────────────────────────────────
# Run handler — fetches data once for the whole app
# ───────────────────────────────────────────────────────────────────────────
if run_button:
    if not inp["tickers"]:
        st.error("Please enter at least one ticker.")
        st.stop()
    if len(inp["tickers"]) > 15:
        st.error("Please enter no more than 15 tickers.")
        st.stop()

    end_d = date.today()
    start_d = end_d - timedelta(days=int(365 * history_years))

    # Fetch financials per ticker
    financials_status: dict[str, str] = {}
    with st.spinner("Fetching financials…"):
        for tk in inp["tickers"]:
            res = fetch_financials(tk)
            if res["ok"]:
                state.outputs()["dcf"][tk] = {"raw": res}
                financials_status[tk] = "✅"
            else:
                financials_status[tk] = f"❌ {res['error']}"

    # Fetch price panel for portfolio
    with st.spinner("Fetching price panel…"):
        price_res = fetch_prices(tuple(inp["tickers"]), start_d, end_d)

    state.outputs()["portfolio"] = {"prices": price_res}
    st.session_state["app"]["inputs"]["ran"] = True
    st.session_state["app"]["fetch_status"] = {
        "financials": financials_status,
        "prices": price_res,
        "start": start_d,
        "end": end_d,
    }

# ───────────────────────────────────────────────────────────────────────────
# Tabs
# ───────────────────────────────────────────────────────────────────────────
tab_home, tab_dcf, tab_port, tab_par, tab_sens = st.tabs(
    ["🏠 Home", "💰 DCF Valuation", "📊 Portfolio", "🎯 PAR", "🔥 Sensitivity"]
)

with tab_home:
    cL, cR = st.columns([3, 2])

    with cL:
        st.markdown("### What this app does")
        st.markdown(
            """
            For any list of US stock tickers it runs three things in sequence
            and combines them into a single actionable recommendation:

            1. **💰 DCF Valuation** — intrinsic per-share value vs. market price.
            2. **📊 Portfolio Optimizer** — mean-variance optimal weight per stock.
            3. **🎯 PAR (Position Action Recommender)** — own component;
               combines the two outputs (and optional VADER news sentiment) into
               a per-ticker **TRIM / HOLD / ADD** verdict with rationale and CSV
               export.
            4. **🔥 Sensitivity** — re-runs the whole pipeline under a scenario
               (e.g. WACC +200 bps) and shows which verdicts flipped.
            """
        )

        st.markdown("### Data flow")
        st.markdown(
            """
            ```
            Tickers + parameters
                    │
                    ▼
              Shared data layer (yfinance, cached)
                    │
            ┌───────┼─────────────┐
            ▼       ▼             ▼
           DCF   Portfolio    Sentiment (optional)
            │       │             │
            └───────┴───┬─────────┘
                       ▼
                PAR  →  TRIM / HOLD / ADD
                       │
                       ▼
                 Sensitivity panel
            ```
            """
        )

    with cR:
        st.markdown("### Quick start")
        st.markdown(
            """
            1. Enter tickers in the **sidebar** (1–15).
            2. Click **🚀 Load Data & Run All**.
            3. Open the **DCF**, **Portfolio**, and **PAR** tabs in order.
            4. Use the **Sensitivity** tab to demo cross-component effects.

            **Defensible defaults** are pre-loaded so the app produces
            something sensible on the very first run. Every parameter that
            affects the output is a visible slider/input in its tab.
            """
        )

        if st.session_state["app"]["inputs"].get("ran"):
            st.success("✅ Data loaded — open any tab to continue.")
        else:
            st.info("👈 Sidebar → enter tickers → click **Load Data & Run All**.")

    if st.session_state["app"]["inputs"].get("ran"):
        status = st.session_state["app"].get("fetch_status", {})
        with st.expander("Fetch status", expanded=False):
            st.write("**Financials per ticker:**")
            for tk, s in status.get("financials", {}).items():
                st.write(f"- `{tk}` → {s}")
            pr = status.get("prices", {})
            if pr.get("ok"):
                st.write(
                    f"**Prices:** {len(pr['valid'])} valid "
                    f"({', '.join(pr['valid'])}) — "
                    f"history {status['start']} → {status['end']}"
                )
                if pr.get("dropped"):
                    st.warning(
                        f"Dropped (insufficient data): {', '.join(pr['dropped'])}"
                    )
            else:
                st.error(f"Price fetch error: {pr.get('error', 'unknown')}")

with tab_dcf:
    dcf_view.render()

with tab_port:
    port_view.render()

with tab_par:
    par_view.render()

with tab_sens:
    sens_view.render()

# ───────────────────────────────────────────────────────────────────────────
# Footer
# ───────────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Educational use only — not investment advice. "
    "Data: Yahoo Finance via `yfinance`. "
    "MGMT 490 Final Capstone, Spring 2026."
)
