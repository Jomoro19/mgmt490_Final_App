# DRIVER Documentation — Integrated Finance Application
## MGMT 490 — AI for Finance | Final Capstone | Spring 2026

The DRIVER framework: **D**efine → **R**epresent → **I**mplement → **V**alidate → **E**volve → **R**eflect.

---

## D — Define

### Problem statement
A professional analyst working through a watchlist needs to answer one
recurring question per position: *trim, hold, or add?* That question is
inherently multi-input — it depends on (a) whether the stock is mispriced
versus its intrinsic value, (b) whether the analyst is currently
under- or over-weight relative to a risk-adjusted optimal portfolio, and
(c) the news/sentiment backdrop. No tool in the course materials answers
all three at once.

### Goals
1. Combine the **DCF Valuation** and **Portfolio Optimizer** projects into
   one Streamlit app sharing a single data layer.
2. Add an original component, **PAR (Position Action Recommender)**, that
   fuses both upstream outputs (and an optional sentiment tilt) into a
   per-ticker **TRIM / HOLD / ADD** verdict with a transparent rationale.
3. Make every parameter visible and adjustable; demonstrate cross-component
   sensitivity explicitly.
4. Ship a unit-defensible, crash-free application that an oral examiner can
   stress-test live.

### Non-goals
- Not a real-time trading or order-routing system.
- Not a backtester (QuantVision-level signal engine would duplicate scope).
- Not an LLM-explanation product (sentiment is rule-based VADER, by design).

### Constraints
- Free data only (yfinance, VADER) — **no API keys committed**.
- Pure-Python deps; runs locally with `pip install -r requirements.txt`.
- App must never crash; every error is a user-friendly message.
- 500-point rubric, 12–15 minute video defense, oral exam follow-up.

---

## R — Represent

### Architecture
```
app.py                   # entry: page config, sidebar, tab router
shared/                  # cross-cutting utilities
  state.py               # session_state schema
  data_provider.py       # cached yfinance fetchers
  formatting.py          # display helpers
components/
  dcf/        engine.py + view.py
  portfolio/  engine.py + view.py
  par/        engine.py + sentiment.py + view.py
  sensitivity/view.py
```

Two strict rules across the codebase:
1. **`engine.py` files contain no Streamlit imports** — pure functions only.
2. **All cached data fetchers return `{"ok": bool, ...}`** — never raise.

### Data flow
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

### Module contracts
| Module | Input | Output |
|---|---|---|
| `shared.data_provider.fetch_financials(t)` | ticker | `{ok, ticker, info, income_stmt, balance_sheet, cashflow, market_price, shares_outstanding, company_name}` |
| `shared.data_provider.fetch_prices(ts, s, e)` | tickers, dates | `{ok, prices, valid, dropped}` |
| `shared.data_provider.fetch_news(t)` | ticker | `{ok, items: [{title, publish_time}]}` |
| `dcf.engine.run_dcf_for_ticker(raw, assumptions)` | raw fetch + assumption dict | `{cleaned, forecast, terminal_value, result, intrinsic_per_share, market_price, upside, ...}` |
| `portfolio.engine.optimize(prices, settings)` | price panel + settings | `{weights_by_ticker, opt_ret, opt_vol, opt_sharpe, ref_sharpe_*, ref_minvar_*, frontier, ...}` |
| `par.sentiment.fetch_and_score(t, days)` | ticker, lookback | `{ok, compound, n_articles, top}` |
| `par.engine.compute_actions(dcf_outputs, portfolio_result, par_settings, sentiment_scores)` | upstream dicts | `{df, meta, error}` |

---

## I — Implement

### What was built (in order)

1. **Shared scaffold** — `app.py`, `shared/state.py`, `shared/data_provider.py`, `shared/formatting.py`, package `__init__.py` files. Every yfinance call goes through one cached function so the same ticker is fetched once per session.

2. **DCF integration** — ported the DCF cleaning/forecast/terminal/sensitivity logic from Project 1 into `components/dcf/engine.py` as pure functions; new `view.py` runs the engine for **every** ticker (not just one) and produces the per-ticker summary table that PAR consumes downstream.

3. **Portfolio integration** — ported the SLSQP optimizer and efficient-frontier simulation from Project 2 into `components/portfolio/engine.py`; the orchestrator returns a `weights_by_ticker` dict that becomes PAR's allocation-gap input.

4. **PAR engine (no sentiment)** — three signals normalized to `[−1, +1]` via documented saturation scales (`VAL_SCALE = 0.5`, `ALLOC_SCALE = 0.2`), weighted into a composite score, threshold-mapped to ADD/HOLD/TRIM with rule-based rationale strings. CSV export and per-signal contribution chart.

5. **Sentiment add-on** — `components/par/sentiment.py` uses VADER offline. Headlines pulled via yfinance, filtered by lookback, averaged. Toggle in PAR settings auto-bumps `par_w_sent` to 20% on first activation. Optional *sentiment veto* downgrades ADD verdicts to HOLD when sentiment is strongly negative.

6. **Cross-component sensitivity panel** — re-runs the entire pipeline twice (baseline vs. scenario) using a single pure orchestrator (`_run_pipeline`). Seven presets (WACC ±200 bps, max-weight cap, sentiment on, slow-growth, sentiment-veto, fully manual). Diff table tags every verdict change as `⚠️ ADD → HOLD`; distribution bar chart shows the shift.

7. **UI polish + docs** — light CSS, two-column Home tab with quick-start CTA, `.gitignore`, README, this DRIVER.md.

### Key design decisions and why

- **Equal-weight baseline for the allocation gap.** PAR has no input for current holdings, so the cleanest, most defensible reference is `1/N`. This is shown in the UI ("Reference allocation: equal-weight 20.0%") so the analyst always knows what "underweight" means in this app.
- **VADER over an LLM** — free, offline, deterministic, no API keys, no cost, no rate limits, and reproducible by any grader. Acknowledged trade-off: weaker on finance jargon. Mitigated by the optional veto and by capping sentiment's weight in the composite.
- **Pure engines, view-only Streamlit** — every `engine.py` is unit-testable and re-usable. This was the single most important choice for oral defense: when an examiner asks "show me the math," I open `engine.py` not `view.py`.
- **Failure-as-data** — `fetch_financials` and `fetch_prices` return `{"ok": False, "error": ...}` instead of raising. The UI prints the error in context; nothing crashes the app. Verified by intentionally entering junk tickers like `XYZQ123`.
- **One yfinance call per ticker per session** — `@st.cache_data(ttl=600)` keys are the function arguments, so DCF, Portfolio, PAR, and Sensitivity all share the same fetched data. Saves time and avoids rate-limit pressure.
- **Live updates everywhere except the universe** — once the universe is loaded, every other slider re-renders results live. Only changing tickers requires re-clicking Run (and that automatically resets cached outputs to avoid stale data).

---

## V — Validate

### How each rubric line is satisfied

| Rubric requirement | Where it lives |
|---|---|
| App runs without crashing | All fetchers return `{"ok": ...}`; engines wrap in `try/except`; UI shows friendly errors. Verified with junk tickers, `g ≥ WACC`, infeasible portfolio constraints, single-ticker universe. |
| Accepts ticker inputs and parameters | Sidebar text input + per-tab sliders; nothing hardcoded except defaults. |
| Project 1 valuation works with adjustable inputs | DCF tab: 11 sliders + 2 selectors; runs for every ticker. |
| Project 2 optimizer works with adjustable inputs | Portfolio tab: 5 settings (objective, RFR, target return, min/max weights). |
| Components integrated | PAR's two structural inputs are the DCF intrinsic and portfolio weight — they meet only inside `par.engine.compute_actions`. |
| User can adjust parameters and see effect on final output | PAR signal weights, threshold, saturation scales, sentiment toggle/weight/lookback/veto are all live. |
| Cross-component sensitivity demonstrated | Sensitivity tab: 7 presets + manual; diff table + verdict-shift chart. |

### Manual test cases run
- **Invalid ticker** (`XYZQ123`) — appears as `❌ error` row, others compute.
- **`g ≥ WACC`** — red error in DCF assumptions; TV pinned to $0; no crash.
- **Single ticker** — DCF works; Portfolio tab shows "need at least 2 tickers" message; PAR shows "no tickers had both DCF and portfolio".
- **Min weight × N > 100%** — friendly red error, no crash.
- **Sentiment toggle off → on → off** — VADER fetch only runs when on; verdicts re-renormalize on every change.
- **WACC slider live update** — DCF intrinsic changes → returning to PAR shows shifted verdicts immediately (no rerun click).
- **Sentiment veto** — manually set `par_w_sent = 0.6`, find a ticker with negative news, observe `[sentiment veto applied]` rationale and 🛑 callout.
- **CSV export** — downloaded file opens in Excel, columns intact.

---

## E — Evolve

The architecture is built for incremental extension. Concrete next steps the
examiner is likely to suggest:

1. **Custom current-weight upload** — replace the equal-weight baseline with a user CSV. One field in `state.py`, one helper in `par.engine`. No view changes.
2. **CAPM-based WACC** — fetch beta from yfinance and a risk-free rate from FRED via `pandas-datareader`, compute WACC dynamically. Plugs straight into the existing `wacc` input.
3. **Earnings-date awareness** — flag tickers with earnings inside the lookback window so PAR can withhold sentiment around event risk.
4. **Multi-period rebalancing** — schedule the entire pipeline at fixed cadence and store the action-table history; trivially compatible with the pure-engine architecture.
5. **LLM rationale layer** — opt-in, additive only. The deterministic rule-based rationale string would remain as a fallback; the LLM call would just rewrite it.

The architecture's pure-engine separation makes each of these a pure-function patch + a tiny view edit.

---

## R — Reflect

### What worked well
- **Pure engine / view separation paid off in every milestone.** Refactoring inputs (e.g. when adding sentiment) never required touching the existing engines — only adding a new pure module and threading one new field through.
- **Failure-as-data design.** The decision early on to make all data fetchers return `{"ok": ...}` rather than raise eliminated an entire class of test cases I would otherwise have hand-handled in every view.
- **Cross-component sensitivity as a first-class tab** rather than a hidden feature. It is the single most defensible artifact in the oral exam: pick a preset, point at the diff table, point at the chart. Done.

### What I would do differently
- **Earlier ticker validation.** Right now, an invalid ticker fails at fetch time. Pre-validating against a static cache would shave a few seconds off the first run.
- **A unit-test file** for the pure engines. Time pressure pushed it out of scope; in a production setting `tests/` would mirror `components/` 1:1 and pin the verdict logic with table-driven tests.

### Honest limitations
- VADER's lexicon is poor at finance jargon — the *sentiment veto* and the bounded weight slot are intentional mitigations, but the limitation is real and is documented in the UI.
- The DCF model uses constant per-year assumptions, inherited from Project 1. A two-stage growth model would be more realistic but would expand the assumption surface considerably.
- The allocation baseline is equal-weight, not the user's actual holdings. Documented in the UI; planned as the first evolution.

### Honest assessment for the oral exam
Every line of code in this app I can defend: I can show the math behind the
verdict score, I can explain why the equal-weight baseline is the right
default given the inputs available, I can demonstrate cross-component
sensitivity in one click, and I know exactly which limitations the model has
and how I would address each one.

---

## AI Usage Disclosure

Per course policy, AI tools were used in development:

- **Claude (Anthropic)** assisted with scaffolding the modular architecture,
  porting the DCF and portfolio engines from the two source projects into
  pure functions, designing the PAR scoring math, building the
  cross-component sensitivity panel, and drafting documentation.
- All design decisions (equal-weight baseline, saturation scales, VADER over
  an LLM, pure-engine separation, failure-as-data) were made by the
  developer. Every diff was reviewed before being accepted.
- Edge cases were validated manually: invalid tickers, `g ≥ WACC`,
  infeasible portfolio constraints, single-ticker universe, sentiment
  toggling, slider live-update behavior.
- AI was **not** used to generate the oral-defense answers, the video
  presentation, or any submission artifact beyond reviewed code and
  documentation.
