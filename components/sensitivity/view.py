"""Cross-component sensitivity tab.

Re-runs the entire DCF → Portfolio → PAR pipeline twice — once at the user's
current "baseline" inputs, once with a scenario perturbation — and shows how
many verdicts change and which ones flip. This is the explicit demonstration
of cross-component sensitivity required by the capstone rubric.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.dcf import engine as dcf_engine
from components.portfolio import engine as port_engine
from components.par import engine as par_engine
from components.par import sentiment as par_sentiment
from shared import state


# ───────────────────────────────────────────────────────────────────────────
# Preset definitions — each returns (modified_inputs, label)
# ───────────────────────────────────────────────────────────────────────────
PRESETS: dict[str, dict[str, Any]] = {
    "Custom (manual)": {},
    "📈 Raise WACC +200 bps": {"wacc_delta": +0.02},
    "📉 Lower WACC −200 bps": {"wacc_delta": -0.02},
    "🎯 Cap max weight at 15%": {"max_weight": 0.15},
    "📰 Sentiment ON @ 30%": {
        "par_use_sentiment": True,
        "par_w_sent": 0.30,
    },
    "🐢 Slow growth (−3 pp)": {"growth_delta": -0.03},
    "🛑 Sentiment veto ON": {
        "par_use_sentiment": True,
        "par_w_sent": 0.30,
        "par_sent_veto": True,
    },
}


# ───────────────────────────────────────────────────────────────────────────
# Pipeline runner — pure orchestration, no UI side effects
# ───────────────────────────────────────────────────────────────────────────
def _build_assumptions(inp: dict[str, Any]) -> dict[str, Any]:
    """Pull the DCF assumption dict out of inputs."""
    return {
        "horizon": inp["horizon"],
        "revenue_growth": inp["revenue_growth"],
        "ebitda_margin": inp["ebitda_margin"],
        "tax_rate": inp["tax_rate"],
        "da_pct": inp["da_pct"],
        "capex_pct": inp["capex_pct"],
        "nwc_pct": inp["nwc_pct"],
        "wacc": inp["wacc"],
        "terminal_method": inp["terminal_method"],
        "terminal_growth": inp["terminal_growth"],
        "exit_multiple": inp["exit_multiple"],
        "use_simplified": inp["use_simplified"],
        "fcf_margin": inp["fcf_margin"],
    }


def _build_port_settings(inp: dict[str, Any]) -> dict[str, Any]:
    return {
        "objective": inp["objective"],
        "risk_free_rate": inp["risk_free_rate"],
        "target_return": inp["target_return"],
        "max_weight": inp["max_weight"],
        "min_weight": inp["min_weight"],
    }


def _build_par_settings(inp: dict[str, Any]) -> dict[str, Any]:
    return {
        "par_w_val": inp["par_w_val"],
        "par_w_alloc": inp["par_w_alloc"],
        "par_w_sent": inp["par_w_sent"],
        "par_use_sentiment": inp["par_use_sentiment"],
        "par_sent_veto": inp["par_sent_veto"],
        "par_threshold": inp["par_threshold"],
    }


def _run_pipeline(
    raw_dcf_bundles: dict[str, dict[str, Any]],
    price_bundle: dict[str, Any],
    inp: dict[str, Any],
    sent_scores: dict[str, dict[str, Any]] | None,
) -> dict[str, Any]:
    """End-to-end DCF → Portfolio → PAR. Returns dict with df + summary."""
    # 1. DCF per ticker
    assumptions = _build_assumptions(inp)
    dcf_results: dict[str, dict[str, Any]] = {}
    for tk, bundle in raw_dcf_bundles.items():
        raw = bundle.get("raw")
        if not raw or not raw.get("ok"):
            dcf_results[tk] = {"result": {"error": "no data"}}
            continue
        dcf_results[tk] = {"result": dcf_engine.run_dcf_for_ticker(raw, assumptions)}

    # 2. Portfolio
    if not price_bundle or not price_bundle.get("ok"):
        return {"error": "Price data missing.", "df": None}
    port_settings = _build_port_settings(inp)
    port_result = port_engine.optimize(price_bundle["prices"], port_settings)
    if port_result.get("error"):
        return {"error": f"Portfolio: {port_result['error']}", "df": None}

    # 3. PAR
    par_settings = _build_par_settings(inp)
    par_res = par_engine.compute_actions(
        dcf_outputs=dcf_results,
        portfolio_result=port_result,
        par_settings=par_settings,
        sentiment_scores=sent_scores or {},
    )
    if par_res.get("error"):
        return {"error": f"PAR: {par_res['error']}", "df": None}

    return {
        "error": None,
        "df": par_res["df"],
        "port_ret": port_result["opt_ret"],
        "port_vol": port_result["opt_vol"],
        "port_sharpe": port_result["opt_sharpe"],
    }


def _apply_preset(inp: dict[str, Any], preset: str) -> dict[str, Any]:
    """Return a *new* inputs dict with the preset modifications applied."""
    new = deepcopy(inp)
    spec = PRESETS.get(preset, {})
    if "wacc_delta" in spec:
        new["wacc"] = max(0.01, min(0.30, new["wacc"] + spec["wacc_delta"]))
    if "growth_delta" in spec:
        new["revenue_growth"] = new["revenue_growth"] + spec["growth_delta"]
    if "max_weight" in spec:
        new["max_weight"] = spec["max_weight"]
    if "par_use_sentiment" in spec:
        new["par_use_sentiment"] = spec["par_use_sentiment"]
    if "par_w_sent" in spec:
        new["par_w_sent"] = spec["par_w_sent"]
    if "par_sent_veto" in spec:
        new["par_sent_veto"] = spec["par_sent_veto"]
    return new


def _action_only(s: str) -> str:
    """Strip the emoji prefix to get just ADD / HOLD / TRIM."""
    for tag in ("ADD", "HOLD", "TRIM"):
        if tag in str(s):
            return tag
    return "?"


def _diff_table(baseline: pd.DataFrame, scenario: pd.DataFrame) -> pd.DataFrame:
    """Merge baseline & scenario on Ticker and tag verdict changes."""
    if baseline is None or baseline.empty or scenario is None or scenario.empty:
        return pd.DataFrame()
    b = baseline[["Ticker", "Action", "Score"]].copy()
    b.columns = ["Ticker", "Baseline Action", "Baseline Score"]
    s = scenario[["Ticker", "Action", "Score"]].copy()
    s.columns = ["Ticker", "Scenario Action", "Scenario Score"]
    merged = b.merge(s, on="Ticker", how="outer")
    merged["Δ Score"] = (
        merged["Scenario Score"].astype(float)
        - merged["Baseline Score"].astype(float)
    ).round(3)
    merged["Flipped?"] = merged.apply(
        lambda r: "✅ same"
        if _action_only(r["Baseline Action"]) == _action_only(r["Scenario Action"])
        else f"⚠️ {_action_only(r['Baseline Action'])} → {_action_only(r['Scenario Action'])}",
        axis=1,
    )
    return merged.sort_values("Δ Score", ascending=False).reset_index(drop=True)


def _distribution_chart(
    baseline: pd.DataFrame, scenario: pd.DataFrame
) -> go.Figure:
    """Stacked bar showing verdict distribution shift."""
    def _counts(df: pd.DataFrame) -> dict[str, int]:
        c = {"ADD": 0, "HOLD": 0, "TRIM": 0}
        if df is None or df.empty:
            return c
        for a in df["Action"]:
            tag = _action_only(a)
            if tag in c:
                c[tag] += 1
        return c

    cb = _counts(baseline)
    cs = _counts(scenario)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Baseline",
        x=["ADD", "HOLD", "TRIM"],
        y=[cb["ADD"], cb["HOLD"], cb["TRIM"]],
        marker_color="#636EFA",
        text=[cb["ADD"], cb["HOLD"], cb["TRIM"]],
        textposition="outside",
    ))
    fig.add_trace(go.Bar(
        name="Scenario",
        x=["ADD", "HOLD", "TRIM"],
        y=[cs["ADD"], cs["HOLD"], cs["TRIM"]],
        marker_color="#EF553B",
        text=[cs["ADD"], cs["HOLD"], cs["TRIM"]],
        textposition="outside",
    ))
    fig.update_layout(
        title="Verdict distribution: Baseline vs Scenario",
        barmode="group",
        height=340,
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="center", x=0.5),
        yaxis_title="# tickers",
    )
    return fig


# ───────────────────────────────────────────────────────────────────────────
# Top-level render
# ───────────────────────────────────────────────────────────────────────────
def render() -> None:
    st.subheader("🔥 Cross-Component Sensitivity")

    inp = state.inputs()
    out = state.outputs()

    if not inp.get("ran"):
        st.info("👈 Click **Load Data & Run All** in the sidebar first.")
        return

    if not out["dcf"] or not out.get("portfolio", {}).get("prices"):
        st.warning("Visit DCF, Portfolio, and PAR tabs first to populate state.")
        return

    st.markdown(
        "Pick a scenario; the app re-runs the **entire DCF → Portfolio → PAR "
        "pipeline** under the perturbed inputs and shows which verdicts flip. "
        "This is the cross-component sensitivity demo for the oral exam."
    )

    preset = st.selectbox(
        "Scenario preset",
        list(PRESETS.keys()),
        index=1,  # "Raise WACC +200 bps" by default
    )

    # If "Custom", let the user move sliders manually
    custom_inp = deepcopy(inp)
    if preset == "Custom (manual)":
        with st.expander("Manual scenario inputs", expanded=True):
            c1, c2, c3 = st.columns(3)
            with c1:
                custom_inp["wacc"] = st.slider(
                    "Scenario WACC (%)", 4.0, 20.0,
                    value=float(inp["wacc"] * 100), step=0.25,
                ) / 100.0
                custom_inp["revenue_growth"] = st.slider(
                    "Scenario revenue growth (%)", -10.0, 30.0,
                    value=float(inp["revenue_growth"] * 100), step=0.5,
                ) / 100.0
            with c2:
                custom_inp["max_weight"] = st.slider(
                    "Scenario max weight (%)", 5, 100,
                    value=int(round(inp["max_weight"] * 100)), step=5,
                ) / 100.0
                custom_inp["par_threshold"] = st.slider(
                    "Scenario action threshold", 0.05, 0.50,
                    value=float(inp["par_threshold"]), step=0.05,
                )
            with c3:
                custom_inp["par_use_sentiment"] = st.checkbox(
                    "Sentiment ON",
                    value=bool(inp["par_use_sentiment"]),
                )
                custom_inp["par_w_sent"] = st.slider(
                    "Sentiment weight",
                    0.0, 1.0,
                    value=max(float(inp["par_w_sent"]), 0.20)
                    if custom_inp["par_use_sentiment"]
                    else float(inp["par_w_sent"]),
                    step=0.05,
                    disabled=not custom_inp["par_use_sentiment"],
                )

    # Build scenario inputs
    if preset == "Custom (manual)":
        scenario_inp = custom_inp
    else:
        scenario_inp = _apply_preset(inp, preset)

    # Sentiment scores: re-fetch if scenario needs them and we don't have them
    sent_scores = out.get("sentiment", {})
    if scenario_inp["par_use_sentiment"] and not sent_scores:
        with st.spinner("Scoring headlines for scenario…"):
            sent_scores = {
                tk: par_sentiment.fetch_and_score(
                    tk, lookback_days=int(scenario_inp["par_sent_lookback"])
                )
                for tk in out["dcf"].keys()
            }

    # ─── Run baseline + scenario ──────────────────────────────
    raw_bundles = out["dcf"]
    prices = out["portfolio"]["prices"]

    baseline = _run_pipeline(raw_bundles, prices, inp, sent_scores)
    scenario = _run_pipeline(raw_bundles, prices, scenario_inp, sent_scores)

    if baseline.get("error"):
        st.error(f"Baseline failed: {baseline['error']}")
        return
    if scenario.get("error"):
        st.error(f"Scenario failed: {scenario['error']}")
        return

    # ─── Side-by-side input summary ───────────────────────────
    st.markdown("#### Inputs that changed")
    fields = [
        ("WACC", "wacc", "pct"),
        ("Revenue growth", "revenue_growth", "pct"),
        ("Max weight", "max_weight", "pct"),
        ("Action threshold", "par_threshold", "raw"),
        ("Sentiment on", "par_use_sentiment", "bool"),
        ("Sentiment weight", "par_w_sent", "pct"),
        ("Sentiment veto", "par_sent_veto", "bool"),
    ]
    rows = []
    for label, key, kind in fields:
        bv = inp[key]
        sv = scenario_inp[key]
        if bv == sv:
            continue
        if kind == "pct":
            bs, ss = f"{bv*100:.2f}%", f"{sv*100:.2f}%"
        elif kind == "bool":
            bs, ss = str(bv), str(sv)
        else:
            bs, ss = f"{bv}", f"{sv}"
        rows.append({"Parameter": label, "Baseline": bs, "Scenario": ss})
    if rows:
        st.dataframe(
            pd.DataFrame(rows), hide_index=True, use_container_width=True
        )
    else:
        st.caption("_No input differences yet — pick a preset or move a slider._")

    # ─── Portfolio-level deltas ───────────────────────────────
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Portfolio Return",
        f"{scenario['port_ret']:.2%}",
        delta=f"{(scenario['port_ret'] - baseline['port_ret']) * 100:+.2f} pp",
    )
    c2.metric(
        "Portfolio Volatility",
        f"{scenario['port_vol']:.2%}",
        delta=f"{(scenario['port_vol'] - baseline['port_vol']) * 100:+.2f} pp",
        delta_color="inverse",
    )
    c3.metric(
        "Sharpe",
        f"{scenario['port_sharpe']:.2f}",
        delta=f"{scenario['port_sharpe'] - baseline['port_sharpe']:+.2f}",
    )

    # ─── Verdict diff table ───────────────────────────────────
    st.markdown("#### Verdict changes")
    diff = _diff_table(baseline["df"], scenario["df"])
    if diff.empty:
        st.info("No verdicts to compare.")
        return

    flips = diff[diff["Flipped?"].str.startswith("⚠️")]
    n_total = len(diff)
    n_flipped = len(flips)

    if n_flipped == 0:
        st.success(
            f"All {n_total} verdicts unchanged under this scenario."
        )
    else:
        st.warning(
            f"**{n_flipped} of {n_total} verdicts changed.** "
            f"Flips: " + ", ".join(
                f"`{r['Ticker']}` {_action_only(r['Baseline Action'])}→"
                f"{_action_only(r['Scenario Action'])}"
                for _, r in flips.iterrows()
            )
        )
    st.dataframe(diff, hide_index=True, use_container_width=True)

    # ─── Distribution chart ───────────────────────────────────
    st.plotly_chart(
        _distribution_chart(baseline["df"], scenario["df"]),
        use_container_width=True,
    )
