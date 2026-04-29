"""Position Action Recommender (PAR) engine — pure functions.

Inputs (per ticker):
    valuation_gap = (intrinsic - market) / market         from DCF
    allocation_gap = optimal_weight - reference_weight    from Portfolio
    sentiment       (optional, in [-1, +1])               from VADER

Each gap is normalized to [-1, +1] using a configurable scale, weighted by
user sliders, and combined into an Action Score in [-1, +1]. Thresholds map
the score to TRIM / HOLD / ADD.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


# Default normalization scales. Documented so the analyst can defend them:
#   VAL_SCALE = 0.50  → ±50% mispricing saturates the valuation signal
#   ALLOC_SCALE = 0.20 → ±20pp under/overweight vs. baseline saturates allocation
VAL_SCALE_DEFAULT = 0.50
ALLOC_SCALE_DEFAULT = 0.20


def _clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return float(max(lo, min(hi, x)))


def _normalize_val(val_gap: float | None, scale: float) -> float | None:
    if val_gap is None:
        return None
    return _clip(val_gap / scale)


def _normalize_alloc(alloc_gap: float, scale: float) -> float:
    return _clip(alloc_gap / scale)


def _verdict(score: float, threshold: float) -> str:
    if score > threshold:
        return "ADD"
    if score < -threshold:
        return "TRIM"
    return "HOLD"


def _emoji(verdict: str) -> str:
    return {"ADD": "🟢 ADD", "HOLD": "🟡 HOLD", "TRIM": "🔴 TRIM"}.get(
        verdict, verdict
    )


def _rationale(
    ticker: str,
    val_norm: float | None,
    alloc_norm: float,
    sent_norm: float | None,
    use_sentiment: bool,
    verdict: str,
) -> str:
    parts: list[str] = []
    if val_norm is None:
        parts.append("valuation N/A")
    elif val_norm > 0.2:
        parts.append("DCF says undervalued")
    elif val_norm < -0.2:
        parts.append("DCF says overvalued")
    else:
        parts.append("DCF roughly fair")

    if alloc_norm > 0.2:
        parts.append("optimizer wants more")
    elif alloc_norm < -0.2:
        parts.append("optimizer wants less")
    else:
        parts.append("optimizer at target")

    if use_sentiment and sent_norm is not None:
        if sent_norm > 0.2:
            parts.append("news positive")
        elif sent_norm < -0.2:
            parts.append("news negative")
        else:
            parts.append("news neutral")

    return f"{ticker}: " + ", ".join(parts) + f" → {verdict}"


def compute_actions(
    dcf_outputs: dict[str, dict[str, Any]],
    portfolio_result: dict[str, Any] | None,
    par_settings: dict[str, Any],
    sentiment_scores: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute the per-ticker action table.

    Parameters
    ----------
    dcf_outputs
        ``state.outputs()["dcf"]``: ticker -> {"raw": ..., "result": ...}.
    portfolio_result
        ``state.outputs()["portfolio"]["result"]`` or None.
    par_settings
        Dict with keys: par_w_val, par_w_alloc, par_w_sent,
        par_use_sentiment, par_threshold,
        plus optional ``val_scale``, ``alloc_scale``, ``par_sent_veto``.
    sentiment_scores
        ticker -> {"compound": float, "n_articles": int}; ignored if
        ``par_use_sentiment`` is False.

    Returns
    -------
    dict with keys ``error`` (str | None), ``df`` (DataFrame), ``meta`` (dict).
    """
    if not dcf_outputs:
        return {"error": "No DCF outputs available.", "df": None, "meta": {}}
    if portfolio_result is None or portfolio_result.get("error"):
        port_err = (
            portfolio_result.get("error") if portfolio_result else "missing"
        )
        return {
            "error": f"Portfolio result unavailable ({port_err}).",
            "df": None,
            "meta": {},
        }

    weights = portfolio_result.get("weights_by_ticker", {})
    if not weights:
        return {
            "error": "Portfolio has no weight assignments.",
            "df": None,
            "meta": {},
        }

    # Tickers PAR can act on: must have BOTH a valid DCF result and an
    # optimizer weight. Tickers missing either are listed in `meta["skipped"]`.
    skipped: list[tuple[str, str]] = []
    rows: list[dict[str, Any]] = []

    val_scale = float(par_settings.get("val_scale", VAL_SCALE_DEFAULT))
    alloc_scale = float(par_settings.get("alloc_scale", ALLOC_SCALE_DEFAULT))

    use_sent = bool(par_settings.get("par_use_sentiment", False))
    sent_veto = bool(par_settings.get("par_sent_veto", False))
    threshold = float(par_settings.get("par_threshold", 0.25))

    # Effective signal weights (renormalize so they sum to 1)
    w_val = float(par_settings.get("par_w_val", 0.6))
    w_alloc = float(par_settings.get("par_w_alloc", 0.4))
    w_sent = float(par_settings.get("par_w_sent", 0.0)) if use_sent else 0.0
    total = w_val + w_alloc + w_sent
    if total <= 0:
        return {"error": "All PAR weights are zero.", "df": None, "meta": {}}
    w_val, w_alloc, w_sent = w_val / total, w_alloc / total, w_sent / total

    # Reference allocation = equal-weight baseline (clearly documented)
    n_in_port = len(weights)
    ref_w = 1.0 / n_in_port if n_in_port > 0 else 0.0

    for tk, bundle in dcf_outputs.items():
        result = bundle.get("result")
        if not result or result.get("error"):
            err = result.get("error") if result else "no DCF result"
            skipped.append((tk, f"DCF: {err}"))
            continue
        if tk not in weights:
            skipped.append((tk, "not in portfolio (price data missing)"))
            continue

        market = result.get("market_price")
        intrinsic = result.get("intrinsic_per_share")

        # Valuation gap
        if market and market > 0 and intrinsic is not None:
            val_gap = (intrinsic - market) / market
        else:
            val_gap = None
        val_norm = _normalize_val(val_gap, val_scale)

        # Allocation gap (optimal vs equal-weight baseline)
        opt_w = float(weights[tk])
        alloc_gap = opt_w - ref_w
        alloc_norm = _normalize_alloc(alloc_gap, alloc_scale)

        # Sentiment
        sent_norm: float | None = None
        n_articles = 0
        if use_sent and sentiment_scores and tk in sentiment_scores:
            s = sentiment_scores[tk]
            if s and s.get("ok") is not False:
                sent_norm = _clip(float(s.get("compound", 0.0)))
                n_articles = int(s.get("n_articles", 0))

        # Composite score
        score_components: list[float] = []
        contrib_val = (w_val * val_norm) if val_norm is not None else 0.0
        score_components.append(contrib_val)
        contrib_alloc = w_alloc * alloc_norm
        score_components.append(contrib_alloc)
        contrib_sent = (
            (w_sent * sent_norm) if (use_sent and sent_norm is not None) else 0.0
        )
        score_components.append(contrib_sent)
        score = float(sum(score_components))

        verdict = _verdict(score, threshold)

        # Sentiment veto: if enabled and sentiment is strongly negative,
        # never recommend ADD.
        sent_veto_applied = False
        if (
            sent_veto
            and use_sent
            and sent_norm is not None
            and sent_norm < -0.5
            and verdict == "ADD"
        ):
            verdict = "HOLD"
            sent_veto_applied = True

        rows.append({
            "Ticker": tk,
            "Action": _emoji(verdict),
            "Score": round(score, 3),
            "Val Gap": (
                f"{val_gap:+.1%}" if val_gap is not None else "N/A"
            ),
            "Alloc Gap": f"{alloc_gap:+.1%}",
            "Sentiment": (
                f"{sent_norm:+.2f} (n={n_articles})"
                if (use_sent and sent_norm is not None) else "—"
            ),
            "Val Contrib": round(contrib_val, 3),
            "Alloc Contrib": round(contrib_alloc, 3),
            "Sent Contrib": round(contrib_sent, 3),
            "Optimal Weight": f"{opt_w:.2%}",
            "Rationale": _rationale(
                tk, val_norm, alloc_norm, sent_norm, use_sent, verdict
            ) + (" [sentiment veto applied]" if sent_veto_applied else ""),
        })

    df = (
        pd.DataFrame(rows)
        .sort_values("Score", ascending=False)
        .reset_index(drop=True)
        if rows else pd.DataFrame()
    )

    return {
        "error": None,
        "df": df,
        "meta": {
            "skipped": skipped,
            "weights_used": {"val": w_val, "alloc": w_alloc, "sent": w_sent},
            "threshold": threshold,
            "use_sentiment": use_sent,
            "ref_weight": ref_w,
            "val_scale": val_scale,
            "alloc_scale": alloc_scale,
        },
    }


def csv_export(df: pd.DataFrame) -> bytes:
    """Serialize the action table to CSV bytes."""
    if df is None or df.empty:
        return b""
    return df.to_csv(index=False).encode("utf-8")
