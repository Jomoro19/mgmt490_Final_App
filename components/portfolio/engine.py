"""Mean-variance portfolio optimizer — pure functions, no Streamlit imports.

Public API:
    compute_returns_cov(prices)               -> (mean_annual, cov_annual)
    portfolio_return(w, mean_annual)          -> float
    portfolio_volatility(w, cov_annual)       -> float
    optimize(prices, settings)                -> dict (full result bundle)
    simulate_frontier(mean, cov, ...)         -> (vols, rets, sharpes, weights)
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252


# ───────────────────────────────────────────────────────────────────────────
# Returns & covariance
# ───────────────────────────────────────────────────────────────────────────
def compute_returns_cov(prices: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Daily returns → annualized mean and covariance."""
    daily = prices.pct_change().dropna()
    return daily.mean() * TRADING_DAYS, daily.cov() * TRADING_DAYS


def portfolio_return(w: np.ndarray, mean_annual: pd.Series) -> float:
    return float(np.dot(w, mean_annual.values))


def portfolio_volatility(w: np.ndarray, cov_annual: pd.DataFrame) -> float:
    return float(np.sqrt(np.dot(w, np.dot(cov_annual.values, w))))


# ───────────────────────────────────────────────────────────────────────────
# Single optimization
# ───────────────────────────────────────────────────────────────────────────
def _optimize_one(
    objective: str,
    mean_annual: pd.Series,
    cov_annual: pd.DataFrame,
    risk_free_rate: float,
    min_w: float,
    max_w: float,
    target_return: float | None = None,
) -> tuple[np.ndarray, bool]:
    """Run a single SLSQP optimization. Returns (weights, success)."""
    n = len(mean_annual)
    bounds = tuple((min_w, max_w) for _ in range(n))
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    if objective == "Target Return" and target_return is not None:
        constraints.append({
            "type": "eq",
            "fun": lambda w, tr=target_return: portfolio_return(w, mean_annual) - tr,
        })
        obj_fn = lambda w: portfolio_volatility(w, cov_annual)
    elif objective == "Minimum Variance":
        obj_fn = lambda w: portfolio_volatility(w, cov_annual)
    else:  # Max Sharpe
        def obj_fn(w):
            pr = portfolio_return(w, mean_annual)
            pv = portfolio_volatility(w, cov_annual)
            return -(pr - risk_free_rate) / pv if pv > 0 else 0.0

    init = np.array([1.0 / n] * n)
    res = minimize(
        obj_fn,
        init,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    return res.x, bool(res.success)


# ───────────────────────────────────────────────────────────────────────────
# Frontier simulation (for visualization only)
# ───────────────────────────────────────────────────────────────────────────
def simulate_frontier(
    mean_annual: pd.Series,
    cov_annual: pd.DataFrame,
    risk_free_rate: float,
    min_w: float,
    max_w: float,
    n_samples: int = 3000,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate random feasible portfolios for the efficient-frontier scatter."""
    n = len(mean_annual)
    rng = np.random.default_rng(seed)
    raw = rng.dirichlet(np.ones(n), size=n_samples)
    # Clip to bounds and renormalize
    clipped = np.clip(raw, min_w, max_w)
    sums = clipped.sum(axis=1, keepdims=True)
    sums[sums == 0] = 1.0
    weights = clipped / sums

    rets = weights @ mean_annual.values
    vols = np.array([portfolio_volatility(w, cov_annual) for w in weights])
    sharpes = np.where(vols > 0, (rets - risk_free_rate) / vols, 0.0)
    return {"weights": weights, "rets": rets, "vols": vols, "sharpes": sharpes}


# ───────────────────────────────────────────────────────────────────────────
# Top-level optimization runner
# ───────────────────────────────────────────────────────────────────────────
def optimize(
    prices: pd.DataFrame,
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Run optimization for the user-selected objective + reference portfolios.

    Returns a dict including ``error`` (None on success). Never raises.
    """
    if prices is None or prices.empty:
        return {"error": "No price data."}
    if prices.shape[1] < 2:
        return {
            "error": (
                "Portfolio optimization requires at least 2 valid tickers."
            )
        }

    try:
        mean_annual, cov_annual = compute_returns_cov(prices)
        tickers = list(prices.columns)
        n = len(tickers)

        min_w = float(settings["min_weight"])
        max_w = float(settings["max_weight"])
        rf = float(settings["risk_free_rate"])

        # Constraint feasibility
        if min_w * n > 1.0:
            return {
                "error": (
                    f"Min weight {min_w:.0%} × {n} = {min_w * n:.0%} > 100%. "
                    "Lower the minimum."
                )
            }
        if max_w * n < 1.0:
            return {
                "error": (
                    f"Max weight {max_w:.0%} × {n} = {max_w * n:.0%} < 100%. "
                    "Raise the maximum."
                )
            }

        # User-selected objective
        objective = str(settings["objective"])
        target = (
            float(settings["target_return"])
            if objective == "Target Return"
            else None
        )
        opt_w, opt_ok = _optimize_one(
            objective, mean_annual, cov_annual, rf, min_w, max_w, target
        )

        # Reference portfolios
        ref_sharpe_w, _ = _optimize_one(
            "Maximum Sharpe Ratio", mean_annual, cov_annual, rf, min_w, max_w
        )
        ref_minvar_w, _ = _optimize_one(
            "Minimum Variance", mean_annual, cov_annual, rf, min_w, max_w
        )

        if not opt_ok:
            return {
                "error": (
                    "Optimization did not converge. Try relaxing constraints "
                    "or selecting a different objective / target return."
                )
            }

        # Metrics
        opt_ret = portfolio_return(opt_w, mean_annual)
        opt_vol = portfolio_volatility(opt_w, cov_annual)
        opt_sharpe = (opt_ret - rf) / opt_vol if opt_vol > 0 else 0.0

        ref_sharpe_ret = portfolio_return(ref_sharpe_w, mean_annual)
        ref_sharpe_vol = portfolio_volatility(ref_sharpe_w, cov_annual)
        ref_minvar_ret = portfolio_return(ref_minvar_w, mean_annual)
        ref_minvar_vol = portfolio_volatility(ref_minvar_w, cov_annual)

        # Frontier scatter
        frontier = simulate_frontier(
            mean_annual, cov_annual, rf, min_w, max_w
        )

        # Per-ticker dict for downstream consumption (PAR)
        weights_by_ticker = {tk: float(w) for tk, w in zip(tickers, opt_w)}
        ref_sharpe_by_ticker = {
            tk: float(w) for tk, w in zip(tickers, ref_sharpe_w)
        }
        ref_minvar_by_ticker = {
            tk: float(w) for tk, w in zip(tickers, ref_minvar_w)
        }

        return {
            "error": None,
            "tickers": tickers,
            "mean_annual": mean_annual,
            "cov_annual": cov_annual,
            "daily_returns": prices.pct_change().dropna(),
            "weights": opt_w,
            "weights_by_ticker": weights_by_ticker,
            "opt_ret": opt_ret,
            "opt_vol": opt_vol,
            "opt_sharpe": opt_sharpe,
            "ref_sharpe_w": ref_sharpe_w,
            "ref_sharpe_by_ticker": ref_sharpe_by_ticker,
            "ref_sharpe_ret": ref_sharpe_ret,
            "ref_sharpe_vol": ref_sharpe_vol,
            "ref_minvar_w": ref_minvar_w,
            "ref_minvar_by_ticker": ref_minvar_by_ticker,
            "ref_minvar_ret": ref_minvar_ret,
            "ref_minvar_vol": ref_minvar_vol,
            "frontier": frontier,
            "objective": objective,
            "risk_free_rate": rf,
            "settings": settings,
        }
    except Exception as exc:
        return {"error": f"Optimization failed: {exc}"}
