"""DCF tab view. Reads inputs from session_state, runs engine for every
ticker in the universe, and renders sliders + summary + drilldown.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.dcf import engine as dcf_engine
from shared import state
from shared.formatting import fmt_money, fmt_pct, fmt_price


def _assumption_sliders() -> dict[str, Any]:
    """Render the DCF assumption sliders inside the tab; persist to state."""
    inp = state.inputs()

    with st.expander("⚙️ Assumptions (apply to every ticker)", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            inp["horizon"] = st.slider(
                "Forecast horizon (years)", 3, 15, value=int(inp["horizon"])
            )
            inp["revenue_growth"] = st.slider(
                "Revenue growth (%)",
                -10.0, 30.0,
                value=float(inp["revenue_growth"] * 100),
                step=0.5,
            ) / 100.0
            inp["ebitda_margin"] = st.slider(
                "EBITDA margin (%)",
                1.0, 60.0,
                value=float(inp["ebitda_margin"] * 100),
                step=0.5,
            ) / 100.0
        with c2:
            inp["tax_rate"] = st.slider(
                "Tax rate (%)",
                0.0, 50.0,
                value=float(inp["tax_rate"] * 100),
                step=0.5,
            ) / 100.0
            inp["da_pct"] = st.slider(
                "D&A (% revenue)",
                0.0, 20.0,
                value=float(inp["da_pct"] * 100),
                step=0.5,
            ) / 100.0
            inp["capex_pct"] = st.slider(
                "Capex (% revenue)",
                0.0, 25.0,
                value=float(inp["capex_pct"] * 100),
                step=0.5,
            ) / 100.0
            inp["nwc_pct"] = st.slider(
                "ΔNWC (% revenue)",
                -5.0, 10.0,
                value=float(inp["nwc_pct"] * 100),
                step=0.5,
            ) / 100.0
        with c3:
            inp["wacc"] = st.slider(
                "WACC (%)",
                4.0, 20.0,
                value=float(inp["wacc"] * 100),
                step=0.25,
            ) / 100.0
            inp["terminal_method"] = st.radio(
                "Terminal method",
                ["Perpetual Growth", "Exit Multiple"],
                index=0 if inp["terminal_method"] == "Perpetual Growth" else 1,
                horizontal=True,
            )
            if inp["terminal_method"] == "Perpetual Growth":
                inp["terminal_growth"] = st.slider(
                    "Terminal growth (%)",
                    0.0, 6.0,
                    value=float(inp["terminal_growth"] * 100),
                    step=0.25,
                ) / 100.0
                if inp["terminal_growth"] >= inp["wacc"]:
                    st.error(
                        f"Terminal growth ({inp['terminal_growth']:.2%}) ≥ "
                        f"WACC ({inp['wacc']:.2%}). Perpetuity invalid."
                    )
            else:
                inp["exit_multiple"] = st.slider(
                    "Exit EBITDA multiple",
                    3.0, 30.0,
                    value=float(inp["exit_multiple"]),
                    step=0.5,
                )

        inp["use_simplified"] = st.checkbox(
            "Use simplified model (UFCF = Revenue × FCF margin)",
            value=bool(inp["use_simplified"]),
        )
        if inp["use_simplified"]:
            inp["fcf_margin"] = st.slider(
                "FCF margin (%)",
                1.0, 40.0,
                value=float(inp["fcf_margin"] * 100),
                step=0.5,
            ) / 100.0

    return inp


def _summary_table(results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Build the per-ticker summary DataFrame."""
    rows: list[dict[str, Any]] = []
    for tk, r in results.items():
        if r.get("error"):
            rows.append({
                "Ticker": tk,
                "Company": "—",
                "Market Price": "—",
                "Intrinsic Value": "—",
                "Upside": "—",
                "Verdict": "❌ error",
                "Note": r["error"],
            })
            continue
        market = r["market_price"]
        intrinsic = r["intrinsic_per_share"]
        upside = r["upside"]
        if upside is None:
            verdict = "—"
        elif upside > 0.15:
            verdict = "🟢 Undervalued"
        elif upside < -0.15:
            verdict = "🔴 Overvalued"
        else:
            verdict = "🟡 Fairly Valued"
        rows.append({
            "Ticker": tk,
            "Company": r["cleaned"]["company_name"],
            "Market Price": fmt_price(market),
            "Intrinsic Value": fmt_price(intrinsic),
            "Upside": fmt_pct(upside) if upside is not None else "—",
            "Verdict": verdict,
            "Note": r["terminal_msg"] or "",
        })
    return pd.DataFrame(rows)


def _heatmap(sens_df: pd.DataFrame, terminal_method: str) -> go.Figure:
    """Render the WACC × terminal-param heatmap."""
    z = sens_df.values.astype(float)
    text = [
        ["N/A" if np.isnan(v) else f"${v:,.2f}" for v in row]
        for row in z
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=sens_df.columns.tolist(),
            y=sens_df.index.tolist(),
            text=text,
            texttemplate="%{text}",
            textfont={"size": 11},
            colorscale="RdYlGn",
            colorbar=dict(title="$ / Share"),
        )
    )
    param_label = (
        "Terminal Growth Rate"
        if terminal_method == "Perpetual Growth"
        else "Exit EBITDA Multiple"
    )
    fig.update_layout(
        title=f"Sensitivity — WACC vs {param_label}",
        xaxis_title=param_label,
        yaxis_title="WACC",
        yaxis=dict(autorange="reversed"),
        height=440,
        margin=dict(l=80, r=40, t=60, b=60),
    )
    return fig


def render() -> None:
    """Top-level entry for the DCF tab."""
    st.subheader("💰 DCF Valuation")

    inp = state.inputs()
    out = state.outputs()

    if not inp.get("ran"):
        st.info(
            "👈 Click **Load Data & Run All** in the sidebar first."
        )
        return

    if not out["dcf"]:
        st.warning("No financials loaded yet.")
        return

    assumptions = _assumption_sliders()

    # Run DCF for every ticker that has cached financials
    results: dict[str, dict[str, Any]] = {}
    for tk, bundle in out["dcf"].items():
        raw = bundle.get("raw")
        if not raw or not raw.get("ok"):
            results[tk] = {"error": raw.get("error", "no data")}
            continue
        results[tk] = dcf_engine.run_dcf_for_ticker(raw, assumptions)
        # store back into state for downstream PAR
        out["dcf"][tk]["result"] = results[tk]

    # ─── Summary table ────────────────────────────────────────────
    st.markdown("#### Per-ticker valuation summary")
    summary = _summary_table(results)
    st.dataframe(summary, hide_index=True, use_container_width=True)

    st.caption(
        "🟢 Undervalued = intrinsic > market by more than 15%   "
        "🟡 Fairly Valued = within ±15%   "
        "🔴 Overvalued = intrinsic < market by more than 15%"
    )

    # ─── Drilldown ────────────────────────────────────────────────
    valid_tickers = [
        tk for tk, r in results.items() if not r.get("error")
    ]
    if not valid_tickers:
        return

    st.divider()
    st.markdown("#### Drilldown")
    pick = st.selectbox("Inspect ticker", valid_tickers, index=0)
    r = results[pick]

    st.markdown(f"**{r['cleaned']['company_name']}  ({pick})**")

    if r["cleaned"]["warnings"]:
        with st.expander("Data quality notes"):
            for w in r["cleaned"]["warnings"]:
                st.write(f"- {w}")

    if r["terminal_msg"]:
        if r["terminal_value"] == 0.0 and assumptions["terminal_method"] == "Perpetual Growth":
            st.error(r["terminal_msg"])
        else:
            st.warning(r["terminal_msg"])

    # Top-line metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Market Price", fmt_price(r["market_price"]))
    m2.metric("Intrinsic Value", fmt_price(r["intrinsic_per_share"]))
    upside = r["upside"]
    m3.metric(
        "Upside / Downside",
        fmt_pct(upside) if upside is not None else "—",
    )
    m4.metric("Enterprise Value", fmt_money(r["result"]["enterprise_value"]))

    # Forecast table
    st.markdown("**Projected free cash flow forecast**")
    if r["force_simplified"]:
        st.caption("_Simplified model: UFCF = Revenue × FCF margin_")
    else:
        st.caption("_Detailed model: UFCF = EBIT×(1−t) + D&A − Capex − ΔNWC_")

    display_df = r["forecast"].copy()
    for col in display_df.columns:
        if col == "Year":
            display_df[col] = display_df[col].astype(int)
        else:
            display_df[col] = display_df[col].apply(
                lambda v: fmt_money(v)
                if (v is not None and not (isinstance(v, float) and math.isnan(v)))
                else "—"
            )
    st.dataframe(display_df, hide_index=True, use_container_width=True)

    # Sensitivity heatmap
    st.markdown("**Sensitivity — WACC × terminal parameter**")
    wacc_arr = np.arange(0.06, 0.14 + 0.005, 0.01)
    if assumptions["terminal_method"] == "Perpetual Growth":
        param_arr = np.arange(0.01, 0.04 + 0.0025, 0.005)
    else:
        param_arr = np.arange(6.0, 14.0 + 0.5, 1.0)

    sens_df = dcf_engine.run_sensitivity(
        forecast=r["forecast"],
        net_debt=r["cleaned"]["net_debt"],
        shares=r["cleaned"]["shares"],
        wacc_range=wacc_arr,
        terminal_param_range=param_arr,
        terminal_method=assumptions["terminal_method"],
    )
    st.plotly_chart(
        _heatmap(sens_df, assumptions["terminal_method"]),
        use_container_width=True,
    )
