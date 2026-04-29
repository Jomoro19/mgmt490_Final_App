"""DCF valuation engine — pure functions, no Streamlit imports.

Public API:
    clean_financials(raw)      -> dict of cleaned scalars
    build_forecast(...)        -> DataFrame of UFCF projections
    compute_terminal_value(...)-> (tv, message)
    compute_dcf(...)           -> dict (EV, equity, per-share)
    run_sensitivity(...)       -> DataFrame heatmap
    run_dcf_for_ticker(raw, assumptions) -> dict bundling all of the above
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


# ───────────────────────────────────────────────────────────────────────────
# Helpers
# ───────────────────────────────────────────────────────────────────────────
def _safe_get(
    df: pd.DataFrame | None,
    labels: list[str],
    col: int = 0,
) -> float | None:
    """Return the first matching row value in *df* for column *col*.

    Handles duplicate index labels by normalising get_loc results.
    """
    if df is None or df.empty:
        return None
    for label in labels:
        if label in df.index:
            loc = df.index.get_loc(label)
            if isinstance(loc, (slice, np.ndarray)):
                pos = (
                    loc.start
                    if isinstance(loc, slice)
                    else int(np.flatnonzero(loc)[0])
                )
            else:
                pos = int(loc)
            try:
                val = df.iloc[pos, col]
            except (IndexError, KeyError):
                continue
            if pd.notna(val):
                return float(val)
    return None


# ───────────────────────────────────────────────────────────────────────────
# 1. Cleaning
# ───────────────────────────────────────────────────────────────────────────
def clean_financials(raw: dict[str, Any]) -> dict[str, Any]:
    """Extract latest-FY scalars from a raw fetch_financials() result.

    Expects ``raw`` to be the dict returned by
    ``shared.data_provider.fetch_financials`` with ``ok=True``.
    """
    inc = raw["income_stmt"]
    bs = raw["balance_sheet"]
    cf = raw["cashflow"]
    info = raw["info"]
    warns: list[str] = []

    revenue = _safe_get(inc, ["Total Revenue", "Revenue"])
    if revenue is None or revenue == 0.0:
        warns.append("Revenue not found or zero — forecasts unreliable.")
        revenue = revenue or 0.0

    ebitda = _safe_get(inc, ["EBITDA", "Normalized EBITDA"])
    ebitda_fallback = False
    if ebitda is None:
        ebit_val = _safe_get(inc, ["EBIT", "Operating Income"])
        da_val = _safe_get(cf, [
            "Depreciation And Amortization",
            "Depreciation & Amortization",
            "Depreciation",
        ])
        if ebit_val is not None and da_val is not None:
            ebitda = ebit_val + abs(da_val)
            ebitda_fallback = True
            warns.append("EBITDA estimated as EBIT + D&A.")
        else:
            warns.append("EBITDA unavailable — simplified model required.")

    ebit = _safe_get(inc, ["EBIT", "Operating Income"])
    da = _safe_get(cf, [
        "Depreciation And Amortization",
        "Depreciation & Amortization",
        "Depreciation",
    ])
    if da is not None:
        da = abs(da)

    capex = _safe_get(cf, ["Capital Expenditure", "Capital Expenditures"])
    if capex is not None:
        capex = abs(capex)

    raw_nwc = _safe_get(cf, [
        "Change In Working Capital",
        "Changes In Working Capital",
    ])
    delta_nwc = -raw_nwc if raw_nwc is not None else None

    fcf_reported = _safe_get(cf, ["Free Cash Flow"])

    total_debt = _safe_get(bs, [
        "Total Debt",
        "Long Term Debt",
        "Long Term Debt And Capital Lease Obligation",
    ])
    if total_debt is None:
        total_debt = 0.0
        warns.append("Total debt missing — defaulting to $0.")

    cash = _safe_get(bs, [
        "Cash And Cash Equivalents",
        "Cash Cash Equivalents And Short Term Investments",
        "Cash Financial",
    ])
    if cash is None:
        cash = 0.0
        warns.append("Cash missing — defaulting to $0.")

    net_debt = total_debt - cash

    shares = raw.get("shares_outstanding")
    if shares is None or shares <= 0:
        shares = info.get("sharesOutstanding")
    if shares is None or shares <= 0:
        warns.append("Shares outstanding missing — per-share will be approximate.")
        shares = 1.0

    tax_expense = _safe_get(inc, ["Tax Provision", "Income Tax Expense"])
    pretax = _safe_get(inc, ["Pretax Income", "Income Before Tax"])
    if tax_expense is not None and pretax is not None and pretax != 0.0:
        eff_tax = max(0.0, min(tax_expense / pretax, 0.60))
    else:
        eff_tax = 0.21
        warns.append("Effective tax rate missing — defaulting to 21%.")

    ebitda_margin = ebitda / revenue if (ebitda and revenue) else None
    fcf_margin = fcf_reported / revenue if (fcf_reported and revenue) else None

    return {
        "ticker": raw["ticker"],
        "company_name": raw["company_name"],
        "revenue": revenue,
        "ebitda": ebitda,
        "ebitda_fallback": ebitda_fallback,
        "ebit": ebit,
        "da": da,
        "capex": capex,
        "delta_nwc": delta_nwc,
        "fcf_reported": fcf_reported,
        "total_debt": total_debt,
        "cash": cash,
        "net_debt": net_debt,
        "shares": shares,
        "effective_tax_rate": eff_tax,
        "ebitda_margin_hist": ebitda_margin,
        "fcf_margin_hist": fcf_margin,
        "market_price": raw["market_price"],
        "warnings": warns,
    }


# ───────────────────────────────────────────────────────────────────────────
# 2. Forecast
# ───────────────────────────────────────────────────────────────────────────
def build_forecast(
    cleaned: dict[str, Any],
    horizon: int,
    revenue_growth: float,
    ebitda_margin: float,
    da_pct: float,
    capex_pct: float,
    nwc_pct: float,
    tax_rate: float,
    use_simplified: bool,
    fcf_margin: float,
) -> pd.DataFrame:
    """Build multi-year UFCF forecast."""
    base_rev = cleaned["revenue"]
    rows: list[dict[str, Any]] = []

    for yr in range(1, horizon + 1):
        rev = base_rev * ((1.0 + revenue_growth) ** yr)
        if use_simplified:
            ufcf = rev * fcf_margin
            rows.append({
                "Year": yr, "Revenue": rev,
                "EBITDA": np.nan, "EBIT": np.nan,
                "D&A": np.nan, "Capex": np.nan,
                "ΔNWC": np.nan, "NOPAT": np.nan, "UFCF": ufcf,
            })
        else:
            ebitda_proj = rev * ebitda_margin
            da_proj = rev * da_pct
            ebit_proj = ebitda_proj - da_proj
            nopat = ebit_proj * (1.0 - tax_rate)
            capex_proj = rev * capex_pct
            nwc_proj = rev * nwc_pct
            ufcf = nopat + da_proj - capex_proj - nwc_proj
            rows.append({
                "Year": yr, "Revenue": rev,
                "EBITDA": ebitda_proj, "EBIT": ebit_proj,
                "D&A": da_proj, "Capex": capex_proj,
                "ΔNWC": nwc_proj, "NOPAT": nopat, "UFCF": ufcf,
            })
    return pd.DataFrame(rows)


# ───────────────────────────────────────────────────────────────────────────
# 3. Terminal value
# ───────────────────────────────────────────────────────────────────────────
def compute_terminal_value(
    last_ufcf: float,
    wacc: float,
    method: str,
    terminal_growth: float = 0.025,
    exit_multiple: float = 10.0,
    last_ebitda: float | None = None,
) -> tuple[float, str | None]:
    """Compute terminal value. Returns (tv, message)."""
    if method == "Perpetual Growth":
        if terminal_growth >= wacc:
            return 0.0, (
                f"Terminal growth ({terminal_growth:.2%}) ≥ WACC "
                f"({wacc:.2%}) — perpetuity invalid; TV = $0."
            )
        spread = wacc - terminal_growth
        msg = None
        if spread < 0.01:
            msg = (
                f"WACC − g = {spread:.2%} (< 1pp). "
                "TV is extremely sensitive."
            )
        tv = last_ufcf * (1.0 + terminal_growth) / spread
        return tv, msg

    base = (
        last_ebitda
        if (last_ebitda is not None and not math.isnan(last_ebitda))
        else last_ufcf
    )
    return base * exit_multiple, None


# ───────────────────────────────────────────────────────────────────────────
# 4. DCF
# ───────────────────────────────────────────────────────────────────────────
def compute_dcf(
    forecast: pd.DataFrame,
    terminal_value: float,
    wacc: float,
    net_debt: float,
    shares: float,
) -> dict[str, float]:
    """Discount UFCF + TV → EV → Equity → Per-Share."""
    horizon = len(forecast)
    pv_ufcf = sum(
        row["UFCF"] / ((1.0 + wacc) ** row["Year"])
        for _, row in forecast.iterrows()
    )
    pv_tv = terminal_value / ((1.0 + wacc) ** horizon)
    ev = pv_ufcf + pv_tv
    equity = ev - net_debt
    per_share = equity / shares if shares and shares > 0 else 0.0
    return {
        "pv_ufcf": pv_ufcf,
        "pv_terminal": pv_tv,
        "enterprise_value": ev,
        "equity_value": equity,
        "per_share_value": per_share,
    }


# ───────────────────────────────────────────────────────────────────────────
# 5. Sensitivity
# ───────────────────────────────────────────────────────────────────────────
def run_sensitivity(
    forecast: pd.DataFrame,
    net_debt: float,
    shares: float,
    wacc_range: np.ndarray,
    terminal_param_range: np.ndarray,
    terminal_method: str,
) -> pd.DataFrame:
    """2-D sensitivity table (rows = WACC, cols = terminal param)."""
    last_ufcf = float(forecast["UFCF"].iloc[-1])
    last_ebitda_raw = forecast["EBITDA"].iloc[-1]
    if (
        last_ebitda_raw is not None
        and not (
            isinstance(last_ebitda_raw, float) and math.isnan(last_ebitda_raw)
        )
    ):
        last_ebitda = float(last_ebitda_raw)
    else:
        last_ebitda = None
    horizon = len(forecast)

    results: dict[str, list[float]] = {}
    for param in terminal_param_range:
        col_vals: list[float] = []
        for w in wacc_range:
            pv_ufcf = sum(
                row["UFCF"] / ((1.0 + w) ** row["Year"])
                for _, row in forecast.iterrows()
            )
            if terminal_method == "Perpetual Growth":
                g = float(param)
                if g >= w:
                    col_vals.append(float("nan"))
                    continue
                tv = last_ufcf * (1.0 + g) / (w - g)
            else:
                base = last_ebitda if last_ebitda is not None else last_ufcf
                tv = base * float(param)
            pv_tv = tv / ((1.0 + w) ** horizon)
            eq = (pv_ufcf + pv_tv) - net_debt
            ps = eq / shares if shares and shares > 0 else 0.0
            col_vals.append(round(ps, 2))

        col_label = (
            f"{param:.1%}"
            if terminal_method == "Perpetual Growth"
            else f"{param:.1f}x"
        )
        results[col_label] = col_vals

    df = pd.DataFrame(results, index=[f"{w:.1%}" for w in wacc_range])
    df.index.name = "WACC ↓ \\ Terminal →"
    return df


# ───────────────────────────────────────────────────────────────────────────
# 6. One-shot DCF for a single ticker — used by the universe runner
# ───────────────────────────────────────────────────────────────────────────
def run_dcf_for_ticker(
    raw: dict[str, Any],
    assumptions: dict[str, Any],
) -> dict[str, Any]:
    """Run the full pipeline for one ticker.

    Returns a dict with keys:
        cleaned, forecast, terminal_value, terminal_msg,
        result, intrinsic_per_share, market_price, upside,
        force_simplified, error
    On any failure returns ``{"error": "...", ...}`` with whatever could be
    computed; never raises.
    """
    try:
        cleaned = clean_financials(raw)
    except Exception as exc:
        return {"error": f"Cleaning failed: {exc}"}

    force_simplified = bool(assumptions.get("use_simplified", False))
    if cleaned["ebitda"] is None:
        force_simplified = True

    try:
        forecast = build_forecast(
            cleaned=cleaned,
            horizon=int(assumptions["horizon"]),
            revenue_growth=float(assumptions["revenue_growth"]),
            ebitda_margin=float(assumptions["ebitda_margin"]),
            da_pct=float(assumptions["da_pct"]),
            capex_pct=float(assumptions["capex_pct"]),
            nwc_pct=float(assumptions["nwc_pct"]),
            tax_rate=float(assumptions["tax_rate"]),
            use_simplified=force_simplified,
            fcf_margin=float(assumptions["fcf_margin"]),
        )
    except Exception as exc:
        return {"error": f"Forecast failed: {exc}", "cleaned": cleaned}

    last_ufcf = float(forecast["UFCF"].iloc[-1])
    last_ebitda_raw = forecast["EBITDA"].iloc[-1]
    last_ebitda = None
    if not force_simplified and pd.notna(last_ebitda_raw):
        last_ebitda = float(last_ebitda_raw)

    tv, tv_msg = compute_terminal_value(
        last_ufcf=last_ufcf,
        wacc=float(assumptions["wacc"]),
        method=str(assumptions["terminal_method"]),
        terminal_growth=float(assumptions["terminal_growth"]),
        exit_multiple=float(assumptions["exit_multiple"]),
        last_ebitda=last_ebitda,
    )

    result = compute_dcf(
        forecast=forecast,
        terminal_value=tv,
        wacc=float(assumptions["wacc"]),
        net_debt=cleaned["net_debt"],
        shares=cleaned["shares"],
    )

    intrinsic = result["per_share_value"]
    market = cleaned["market_price"]
    upside = (intrinsic - market) / market if (market and market > 0) else None

    return {
        "cleaned": cleaned,
        "forecast": forecast,
        "terminal_value": tv,
        "terminal_msg": tv_msg,
        "result": result,
        "intrinsic_per_share": intrinsic,
        "market_price": market,
        "upside": upside,
        "force_simplified": force_simplified,
        "error": None,
    }
