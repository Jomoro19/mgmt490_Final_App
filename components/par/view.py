"""PAR tab view: TRIM / HOLD / ADD recommender."""
from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.par import engine as par_engine
from components.par import sentiment as par_sentiment
from shared import state


def _settings_panel() -> dict[str, Any]:
    """Render PAR weights, thresholds, and sentiment controls."""
    inp = state.inputs()

    with st.expander("⚙️ PAR settings", expanded=True):
        c1, c2 = st.columns(2)

        with c1:
            st.markdown("**Signal weights**")
            inp["par_w_val"] = st.slider(
                "Valuation weight",
                0.0, 1.0,
                value=float(inp["par_w_val"]),
                step=0.05,
                help="How strongly DCF mispricing drives the verdict.",
            )
            inp["par_w_alloc"] = st.slider(
                "Allocation weight",
                0.0, 1.0,
                value=float(inp["par_w_alloc"]),
                step=0.05,
                help="How strongly under/overweight vs. optimizer drives the verdict.",
            )
            sent_toggle = st.checkbox(
                "Include sentiment",
                value=bool(inp["par_use_sentiment"]),
                help=(
                    "When enabled, news sentiment becomes a third signal. "
                    "Headlines pulled via yfinance, scored offline with VADER."
                ),
            )
            # First time the toggle flips on, give sentiment a non-zero weight
            # so the demo is immediately visible.
            if sent_toggle and not inp["par_use_sentiment"] and inp["par_w_sent"] == 0.0:
                inp["par_w_sent"] = 0.20
            inp["par_use_sentiment"] = sent_toggle
            inp["par_w_sent"] = st.slider(
                "Sentiment weight",
                0.0, 1.0,
                value=float(inp["par_w_sent"]),
                step=0.05,
                disabled=not inp["par_use_sentiment"],
            )
            inp["par_sent_veto"] = st.checkbox(
                "Suppress ADD if sentiment strongly negative",
                value=bool(inp["par_sent_veto"]),
                disabled=not inp["par_use_sentiment"],
            )

        with c2:
            st.markdown("**Thresholds & scaling**")
            inp["par_threshold"] = st.slider(
                "Action threshold",
                0.05, 0.50,
                value=float(inp["par_threshold"]),
                step=0.05,
                help=(
                    "Composite score above +threshold = ADD; below −threshold = TRIM; "
                    "in between = HOLD."
                ),
            )
            val_scale = st.slider(
                "Valuation saturation (mispricing → full signal)",
                0.10, 1.00,
                value=float(par_engine.VAL_SCALE_DEFAULT),
                step=0.05,
                help="A 50% mispricing maps to ±1.0 by default.",
            )
            alloc_scale = st.slider(
                "Allocation saturation (pp gap → full signal)",
                0.05, 0.50,
                value=float(par_engine.ALLOC_SCALE_DEFAULT),
                step=0.05,
                help="A 20pp under/overweight maps to ±1.0 by default.",
            )
            inp["par_sent_lookback"] = st.slider(
                "Sentiment lookback (days)",
                3, 60,
                value=int(inp["par_sent_lookback"]),
                disabled=not inp["par_use_sentiment"],
            )

    return {
        "par_w_val": inp["par_w_val"],
        "par_w_alloc": inp["par_w_alloc"],
        "par_w_sent": inp["par_w_sent"],
        "par_use_sentiment": inp["par_use_sentiment"],
        "par_sent_veto": inp["par_sent_veto"],
        "par_threshold": inp["par_threshold"],
        "val_scale": val_scale,
        "alloc_scale": alloc_scale,
    }


def _contribution_chart(df: pd.DataFrame) -> go.Figure:
    """Stacked bar showing each signal's contribution to the score per ticker."""
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Valuation",
        x=df["Ticker"], y=df["Val Contrib"],
        marker_color="#636EFA",
    ))
    fig.add_trace(go.Bar(
        name="Allocation",
        x=df["Ticker"], y=df["Alloc Contrib"],
        marker_color="#EF553B",
    ))
    fig.add_trace(go.Bar(
        name="Sentiment",
        x=df["Ticker"], y=df["Sent Contrib"],
        marker_color="#00CC96",
    ))
    fig.update_layout(
        title="Action Score — signal contributions per ticker",
        barmode="relative",
        yaxis_title="Score contribution",
        xaxis_title="Ticker",
        height=380,
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="center", x=0.5),
    )
    fig.add_hline(y=0, line_color="rgba(255,255,255,0.3)", line_width=1)
    return fig


def render() -> None:
    st.subheader("🎯 Position Action Recommender (PAR)")

    inp = state.inputs()
    out = state.outputs()

    if not inp.get("ran"):
        st.info("👈 Click **Load Data & Run All** in the sidebar first.")
        return

    if not out["dcf"]:
        st.warning("Run the **DCF** tab first to populate intrinsic values.")
        return
    if not any(b.get("result") for b in out["dcf"].values()):
        st.warning(
            "DCF results not yet computed. Visit the **DCF** tab to run "
            "valuation for the universe."
        )
        return

    port_result = out.get("portfolio", {}).get("result")
    if not port_result:
        st.warning(
            "Portfolio not yet optimized. Visit the **Portfolio** tab first."
        )
        return

    par_settings = _settings_panel()

    # Sentiment: fetch + score per ticker if the toggle is on
    sent_scores: dict[str, dict] = {}
    if par_settings["par_use_sentiment"]:
        lookback = int(inp["par_sent_lookback"])
        with st.spinner("Scoring headlines with VADER…"):
            for tk in out["dcf"].keys():
                sent_scores[tk] = par_sentiment.fetch_and_score(
                    tk, lookback_days=lookback
                )
        out["sentiment"] = sent_scores
    else:
        out["sentiment"] = {}

    res = par_engine.compute_actions(
        dcf_outputs=out["dcf"],
        portfolio_result=port_result,
        par_settings=par_settings,
        sentiment_scores=sent_scores,
    )
    if res["error"]:
        st.error(res["error"])
        return

    df: pd.DataFrame = res["df"]
    out["par"] = df  # store for the Sensitivity tab

    if df is None or df.empty:
        st.warning("No tickers had both a valid DCF and a portfolio weight.")
        if res["meta"].get("skipped"):
            with st.expander("Skipped tickers"):
                for tk, why in res["meta"]["skipped"]:
                    st.write(f"- `{tk}` — {why}")
        return

    meta = res["meta"]

    # Top-line: counts per verdict
    counts = (
        df["Action"].str.extract(r"(ADD|HOLD|TRIM)")[0].value_counts().to_dict()
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total positions", len(df))
    c2.metric("🟢 ADD", counts.get("ADD", 0))
    c3.metric("🟡 HOLD", counts.get("HOLD", 0))
    c4.metric("🔴 TRIM", counts.get("TRIM", 0))

    st.caption(
        f"Effective weights — Val: {meta['weights_used']['val']:.0%}, "
        f"Alloc: {meta['weights_used']['alloc']:.0%}, "
        f"Sent: {meta['weights_used']['sent']:.0%}   •   "
        f"Threshold: ±{meta['threshold']:.2f}   •   "
        f"Reference allocation: equal-weight {meta['ref_weight']:.1%}"
    )

    # Action table
    st.markdown("#### Action table")
    st.dataframe(df, hide_index=True, use_container_width=True)

    # CSV export
    st.download_button(
        "📥 Download action table (CSV)",
        data=par_engine.csv_export(df),
        file_name="par_actions.csv",
        mime="text/csv",
        use_container_width=False,
    )

    # Contribution chart
    st.markdown("#### Score breakdown")
    st.plotly_chart(_contribution_chart(df), use_container_width=True)

    # ─── Sentiment drilldown ──────────────────────────────────
    if par_settings["par_use_sentiment"] and sent_scores:
        st.markdown("#### News sentiment (VADER, last "
                    f"{int(inp['par_sent_lookback'])} days)")
        sent_rows = []
        for tk, s in sent_scores.items():
            if not s.get("ok"):
                sent_rows.append({
                    "Ticker": tk,
                    "Compound": "—",
                    "# Articles": 0,
                    "Note": s.get("error", "no data"),
                })
            else:
                sent_rows.append({
                    "Ticker": tk,
                    "Compound": f"{s['compound']:+.2f}",
                    "# Articles": s["n_articles"],
                    "Note": (
                        "🟢 positive" if s["compound"] > 0.20
                        else "🔴 negative" if s["compound"] < -0.20
                        else "🟡 neutral"
                    ) if s["n_articles"] > 0 else "no recent headlines",
                })
        st.dataframe(
            pd.DataFrame(sent_rows),
            hide_index=True,
            use_container_width=True,
        )

        with st.expander("📰 Top headlines per ticker"):
            for tk, s in sent_scores.items():
                if not s.get("ok") or not s.get("top"):
                    continue
                st.markdown(f"**{tk}** — avg compound {s['compound']:+.2f}, "
                            f"n={s['n_articles']}")
                for h in s["top"]:
                    score_label = (
                        "🟢" if h["compound"] > 0.05
                        else "🔴" if h["compound"] < -0.05
                        else "🟡"
                    )
                    when = (
                        h["datetime"].strftime("%Y-%m-%d")
                        if h["datetime"] is not None else "—"
                    )
                    st.write(
                        f"  {score_label} `{h['compound']:+.2f}` — "
                        f"{h['title']}  *(*{when}*)*"
                    )

        # Veto demonstration
        veto_hits = [
            r for _, r in df.iterrows()
            if "[sentiment veto applied]" in str(r.get("Rationale", ""))
        ]
        if veto_hits:
            st.info(
                f"🛑 Sentiment veto applied to {len(veto_hits)} ticker(s): "
                + ", ".join(r["Ticker"] for r in veto_hits)
            )

    # Skipped tickers (if any)
    if meta.get("skipped"):
        with st.expander(f"Skipped {len(meta['skipped'])} ticker(s)"):
            for tk, why in meta["skipped"]:
                st.write(f"- `{tk}` — {why}")
