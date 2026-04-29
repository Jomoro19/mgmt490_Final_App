# Integrated Finance Application — MGMT 490 Final Capstone

A unified Streamlit application that combines DCF valuation, mean-variance
portfolio optimization, and an original component — the **Position Action
Recommender (PAR)** — that fuses both outputs (plus optional VADER news
sentiment) into a per-position **TRIM / HOLD / ADD** verdict.

Built for **MGMT 490 — AI for Finance**, Purdue University, Spring 2026.

---

## What the app does

For any list of 1–15 US stock tickers:

1. **DCF Valuation** — projects unlevered free cash flow over a user-chosen
   horizon, discounts at WACC, applies a terminal value (Perpetual Growth or
   Exit Multiple), and converts EV → Equity → Per-Share intrinsic value for
   every ticker. Sensitivity heatmap on WACC × terminal parameter included.
2. **Portfolio Optimizer** — pulls 1–10 years of adjusted-close prices,
   annualizes daily returns and covariance, and runs SciPy SLSQP under one of
   three objectives (Max Sharpe / Min Variance / Target Return) subject to
   user-set min/max weight bounds. Returns optimal weights, the full efficient
   frontier (3,000 random portfolios), correlation heatmap, and a comparison
   table.
3. **PAR — Position Action Recommender (own component)** — for each ticker:
   - **Valuation gap** = `(intrinsic − market) / market`
   - **Allocation gap** = `optimal_weight − equal_weight_baseline`
   - **Sentiment** (optional) = average VADER compound score of yfinance
     headlines over a user-chosen lookback window

   Each signal is normalized to `[−1, +1]` via documented saturation scales,
   weighted by user sliders, summed into a composite Action Score, and mapped
   to **ADD / HOLD / TRIM** through a user-tunable threshold. An optional
   *sentiment veto* downgrades ADD to HOLD when news is strongly negative. The
   action table is downloadable as CSV.
4. **Cross-Component Sensitivity** — re-runs the full DCF → Portfolio → PAR
   pipeline twice (baseline vs. scenario) and shows exactly which verdicts
   flipped under preset perturbations (WACC ±200 bps, max-weight cap,
   sentiment toggle, slow-growth scenario, sentiment veto, or fully manual).

---

## Quick start

```bash
# from the project root
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

1. Sidebar → enter tickers (default: `AAPL, MSFT, GOOGL, AMZN, JPM`)
2. Click **🚀 Load Data & Run All**
3. Open the **DCF**, **Portfolio**, **PAR**, and **Sensitivity** tabs in order

All parameters are visible sliders/inputs inside each tab; outputs update
live.

---

## Repository layout

```
Final_Project/
├── app.py                          # Single Streamlit entry point
├── requirements.txt                # Consolidated deps (no API keys)
├── README.md                       # This file
├── DRIVER.md                       # DRIVER documentation
├── .gitignore
│
├── shared/
│   ├── state.py                    # Session-state schema & helpers
│   ├── data_provider.py            # Cached yfinance fetchers (financials/prices/news)
│   └── formatting.py               # fmt_money, fmt_pct, fmt_price
│
└── components/
    ├── dcf/
    │   ├── engine.py               # Pure: clean / forecast / TV / DCF / sensitivity
    │   └── view.py                 # Streamlit DCF tab
    ├── portfolio/
    │   ├── engine.py               # Pure: returns/cov, SLSQP optimizer, frontier
    │   └── view.py                 # Streamlit Portfolio tab
    ├── par/
    │   ├── engine.py               # Pure: signal normalization → verdict
    │   ├── sentiment.py            # VADER scoring of yfinance headlines
    │   └── view.py                 # Streamlit PAR tab
    └── sensitivity/
        └── view.py                 # Cross-component scenario comparison
```

Each component has a clean separation between `engine.py` (pure functions, no
Streamlit imports — unit-testable) and `view.py` (presentation only).

---

## Cross-component sensitivity (what to demo)

The capstone rubric requires that changing one upstream input visibly changes
downstream output. Concrete chains baked into the app:

| Move this … | … and this changes |
|---|---|
| **WACC** in DCF tab | DCF intrinsic ↓ → valuation gap shrinks → some PAR verdicts flip ADD → HOLD |
| **Max weight** in Portfolio tab | weights flatten → allocation gap changes → PAR verdicts shift |
| **Action threshold** in PAR tab | ADD/TRIM bands widen or narrow → verdict counts shift |
| **Sentiment toggle** in PAR tab | new tilt factor enters score → some ADDs may flip to HOLD |
| **Sensitivity preset** in Sensitivity tab | side-by-side baseline vs scenario diff with explicit "X verdicts flipped" callout and a distribution chart |

---

## Data sources & dependencies

| Dependency | Use | Cost |
|---|---|---|
| `streamlit` | UI | Free |
| `yfinance` | Financials, prices, news headlines | Free, no API key |
| `pandas`, `numpy` | Numerics | Free |
| `scipy.optimize` | SLSQP portfolio optimizer | Free |
| `plotly` | Interactive charts | Free |
| `vaderSentiment` | Offline news sentiment | Free, lexicon-based, deterministic |

**No API keys are required or committed to the repo.**

---

## AI Usage Disclosure

AI tools were used in the development of this capstone. Specifically:

- **Claude (Anthropic)** assisted with scaffolding the modular architecture,
  porting and refactoring the DCF and portfolio engines from the two source
  projects, designing the PAR scoring logic, writing the cross-component
  sensitivity panel, and drafting documentation.
- The developer authored requirements, reviewed every diff, made design
  decisions (e.g. equal-weight baseline for the allocation gap, saturation
  scales for signal normalization, VADER over an LLM for free deterministic
  sentiment), validated correctness against the two source projects, and
  manually tested edge cases (invalid tickers, terminal-growth ≥ WACC,
  infeasible portfolio constraints).
- AI was **not** used to generate the video presentation, oral-defense
  answers, or any submission artifacts beyond reviewed code and documentation.

---

## Limitations (and how to defend them)

1. **Equal-weight is the allocation baseline.** PAR compares the optimizer's
   weight to `1/N`, not the user's actual current holdings. This is documented
   in the UI and is the cleanest assumption when current holdings are not an
   input. Adding a "current weights" upload would be a one-line extension.
2. **VADER on financial news is imperfect.** VADER was trained on social-media
   sentiment, so finance-specific phrasing ("plunged", "guided lower") can
   score weakly. This is acknowledged in PAR's rationale strings and in
   DRIVER.md as a known limitation; mitigations include the *sentiment veto*
   toggle and the deliberate cap of sentiment weight to a user-chosen share of
   the composite score.
3. **Yfinance data coverage is uneven** for OTC, foreign, and very new
   tickers. Failed fetches are surfaced as `❌` rows on the Home tab and as
   "Skipped tickers" expanders inside DCF and PAR — never as crashes.
4. **Constant DCF assumptions.** Revenue growth, margins, and capex are
   single-value forecasts (no year-by-year variation). Same simplification as
   Project 1; consistent with course material.
5. **Sensitivity panel is bilateral.** Scenarios compare two states only,
   not full Monte Carlo. The seven preset perturbations cover every component
   and are sufficient for the rubric's "cross-component sensitivity
   demonstrated" criterion.

---

## Oral-defense talking points

- **Architecture**: pure engine / view separation in every component;
  one entry point; one shared data layer; failure-as-data (every cached
  fetcher returns `{"ok": ...}` so nothing reaches the UI as an exception).
- **Why PAR**: it is the only place where the DCF and Portfolio outputs
  meet; without it the two projects are two siloed apps. PAR turns them
  into one decision.
- **Why sentiment is optional**: it is a tilt, not a foundation. Disabled by
  default; auto-bumped to 20% when first toggled on.
- **Why equal-weight baseline**: explicit, defensible without extra inputs;
  shown in the UI; trivially extensible to user-uploaded current weights.
- **Cross-component evidence**: the Sensitivity tab is the answer to
  "demonstrate sensitivity live" — pick a preset, watch verdicts flip.

---

## License & disclaimer

Educational use only — not investment advice. Past performance is not
indicative of future results.
