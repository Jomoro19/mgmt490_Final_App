"""Portfolio Optimizer tab view."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.portfolio import engine as port_engine
from shared import state


def _settings_panel() -> dict[str, Any]:
    """Render the optimization settings; persist to session state."""
    inp = state.inputs()

    with st.expander("⚙️ Optimization settings", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            inp["objective"] = st.radio(
                "Objective",
                ["Maximum Sharpe Ratio", "Minimum Variance", "Target Return"],
                index=[
                    "Maximum Sharpe Ratio",
                    "Minimum Variance",
                    "Target Return",
                ].index(inp["objective"]),
            )
        with c2:
            inp["risk_free_rate"] = st.slider(
                "Risk-free rate (%)",
                0.0, 10.0,
                value=float(inp["risk_free_rate"] * 100),
                step=0.25,
            ) / 100.0
            if inp["objective"] == "Target Return":
                inp["target_return"] = st.slider(
                    "Target annual return (%)",
                    0.0, 60.0,
                    value=float(inp["target_return"] * 100),
                    step=0.5,
                ) / 100.0
        with c3:
            inp["max_weight"] = st.slider(
                "Max weight per stock (%)",
                5, 100,
                value=int(round(inp["max_weight"] * 100)),
                step=5,
            ) / 100.0
            inp["min_weight"] = st.slider(
                "Min weight per stock (%)",
                0, 50,
                value=int(round(inp["min_weight"] * 100)),
                step=1,
            ) / 100.0

    return inp


def _bar_chart(weights_by_ticker: dict[str, float]) -> go.Figure:
    df = pd.DataFrame(
        {"Ticker": list(weights_by_ticker), "Weight": list(weights_by_ticker.values())}
    ).sort_values("Weight", ascending=False)
    fig = go.Figure(
        go.Bar(
            x=df["Ticker"],
            y=df["Weight"],
            marker_color="#636EFA",
            text=[f"{w:.1%}" for w in df["Weight"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Optimal Portfolio Weights",
        yaxis_tickformat=".0%",
        yaxis_title="Weight",
        xaxis_title="Ticker",
        height=380,
    )
    return fig


def _frontier_chart(result: dict[str, Any]) -> go.Figure:
    fr = result["frontier"]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fr["vols"], y=fr["rets"],
            mode="markers",
            marker=dict(
                size=4, color=fr["sharpes"],
                colorscale="Viridis", colorbar=dict(title="Sharpe"),
                opacity=0.6,
            ),
            text=[f"Sharpe: {s:.2f}" for s in fr["sharpes"]],
            hovertemplate=(
                "Volatility: %{x:.2%}<br>"
                "Return: %{y:.2%}<br>%{text}<extra></extra>"
            ),
            name="Random Portfolios",
        )
    )
    rf = result["risk_free_rate"]
    sr = (
        (result["ref_sharpe_ret"] - rf) / result["ref_sharpe_vol"]
        if result["ref_sharpe_vol"] > 0 else 0.0
    )
    fig.add_trace(go.Scatter(
        x=[result["ref_sharpe_vol"]], y=[result["ref_sharpe_ret"]],
        mode="markers",
        marker=dict(symbol="star", size=18, color="#EF553B",
                    line=dict(width=1, color="white")),
        name=f"Max Sharpe (SR={sr:.2f})",
    ))
    fig.add_trace(go.Scatter(
        x=[result["ref_minvar_vol"]], y=[result["ref_minvar_ret"]],
        mode="markers",
        marker=dict(symbol="diamond", size=14, color="#00CC96",
                    line=dict(width=1, color="white")),
        name=f"Min Variance (Vol={result['ref_minvar_vol']:.2%})",
    ))
    fig.add_trace(go.Scatter(
        x=[result["opt_vol"]], y=[result["opt_ret"]],
        mode="markers",
        marker=dict(symbol="x", size=16, color="#FFA15A",
                    line=dict(width=2, color="white")),
        name=f"Your Portfolio ({result['objective']})",
    ))
    fig.update_layout(
        title="Efficient Frontier — Risk vs. Return",
        xaxis_title="Annual Volatility",
        yaxis_title="Annual Expected Return",
        xaxis_tickformat=".0%", yaxis_tickformat=".0%",
        height=520,
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    )
    return fig


def _correlation_heatmap(daily_returns: pd.DataFrame) -> go.Figure:
    corr = daily_returns.corr()
    return go.Figure(
        go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.index.tolist(),
            colorscale="RdBu_r",
            zmin=-1, zmax=1,
            text=np.round(corr.values, 2),
            texttemplate="%{text}",
        )
    ).update_layout(title="Return Correlation Matrix", height=460)


def render() -> None:
    st.subheader("📊 Mean-Variance Portfolio Optimizer")

    inp = state.inputs()
    out = state.outputs()

    if not inp.get("ran"):
        st.info("👈 Click **Load Data & Run All** in the sidebar first.")
        return

    price_bundle = out.get("portfolio", {}).get("prices")
    if not price_bundle or not price_bundle.get("ok"):
        err = price_bundle.get("error") if price_bundle else "no prices"
        st.error(f"Cannot run portfolio: {err}")
        return

    if price_bundle.get("dropped"):
        st.warning(
            f"Dropped (insufficient price history): {', '.join(price_bundle['dropped'])}"
        )

    settings = _settings_panel()

    if settings["min_weight"] > settings["max_weight"]:
        st.error("Min weight cannot exceed max weight.")
        return

    result = port_engine.optimize(price_bundle["prices"], settings)
    if result["error"]:
        st.error(result["error"])
        return

    out["portfolio"]["result"] = result  # store for PAR

    # ─── KPI row ──────────────────────────────────────────────
    k1, k2, k3 = st.columns(3)
    k1.metric("Expected Annual Return", f"{result['opt_ret']:.2%}")
    k2.metric("Expected Annual Volatility", f"{result['opt_vol']:.2%}")
    k3.metric("Sharpe Ratio", f"{result['opt_sharpe']:.2f}")

    # ─── Weight chart + table ─────────────────────────────────
    cL, cR = st.columns([3, 2])
    with cL:
        st.plotly_chart(
            _bar_chart(result["weights_by_ticker"]),
            use_container_width=True,
        )
    with cR:
        wdf = pd.DataFrame(
            {"Ticker": list(result["weights_by_ticker"]),
             "Weight": list(result["weights_by_ticker"].values())}
        ).sort_values("Weight", ascending=False)
        wdf["Weight"] = wdf["Weight"].apply(lambda x: f"{x:.2%}")
        st.dataframe(wdf, hide_index=True, use_container_width=True)

    # ─── Efficient frontier ───────────────────────────────────
    st.markdown("#### Efficient Frontier")
    st.plotly_chart(_frontier_chart(result), use_container_width=True)

    # ─── Correlation heatmap ──────────────────────────────────
    st.markdown("#### Return Correlation")
    st.plotly_chart(
        _correlation_heatmap(result["daily_returns"]),
        use_container_width=True,
    )

    # ─── Comparison table ─────────────────────────────────────
    st.markdown("#### Portfolio Comparison")
    rf = result["risk_free_rate"]
    cmp_df = pd.DataFrame({
        "Portfolio": [
            "Max Sharpe Ratio",
            "Minimum Variance",
            f"Current ({result['objective']})",
        ],
        "Expected Return": [
            f"{result['ref_sharpe_ret']:.2%}",
            f"{result['ref_minvar_ret']:.2%}",
            f"{result['opt_ret']:.2%}",
        ],
        "Volatility": [
            f"{result['ref_sharpe_vol']:.2%}",
            f"{result['ref_minvar_vol']:.2%}",
            f"{result['opt_vol']:.2%}",
        ],
        "Sharpe": [
            f"{(result['ref_sharpe_ret'] - rf) / result['ref_sharpe_vol']:.2f}"
            if result['ref_sharpe_vol'] > 0 else "—",
            f"{(result['ref_minvar_ret'] - rf) / result['ref_minvar_vol']:.2f}"
            if result['ref_minvar_vol'] > 0 else "—",
            f"{result['opt_sharpe']:.2f}",
        ],
    })
    st.dataframe(cmp_df, hide_index=True, use_container_width=True)
