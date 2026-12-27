# Model Portfolio Domain (`Stage 12: RSP + PE_50 + Trail10% + HYST_88_to_60 + XLE Fallback + Pair126/CPI3Acc Gated Top-2`)

Tab 6 (**Model Portfolio**, placed right before **Conspiratorial**) exposes the Stage 12 equal-weight S&P 500 macro-factor strategy (`RSP`, `GLD`, `TLT`, `XLE` Cash-only fallback, `Cash`) exported from `research/macro_factor_alloc/`.

## Pipeline & Files
- **Exporter**: `research/macro_factor_alloc/src/export_model_portfolio.py` → writes `backend/app/assets/model_portfolio_bundle.json.gz` (~178.5 KB gzip, zero PyTorch/SciPy at runtime), calling `simulate_gated_top2(..., pair_corr_thr=0.10, pair_corr_win=126, gate_single_mask=cpi3_acc_mask, score_power=2.0, use_div_boost=True)` from `stage12_single_vs_top2_gate.py` (with `stage10_single` exported inside `benchmarks_2008_2026`).
- **Backend Service**: `backend/app/services/model_portfolio.py` — mtime-cached bundle loader + live staleness evaluator checking:
  - Bundle `as_of_date` age (`>5d` warning, `>14d` critical).
  - All 28 upstream feeds against their `max_age_days` thresholds (`fred_CP` uses `200d` for BEA quarter-start stamping; `fred_CPIAUCSL` uses `75d`).
  - Live SQLite observation dates from `market_bars` (`SPY`, `GLD`, `^VIX`, `^VIX3M`, `^VVIX`), `sp500_daily_bars`, and `vx_futures_bars`, flagging whenever the live DB is `>= 4` days ahead of the snapshot.
- **Router**: `backend/app/routers/model_portfolio.py`
  - `GET /api/model-portfolio/overview` — public, pre-gzipped cached JSON (includes optional `allocation_gate` payload with live `SINGLE`/`TOP2` mode, top-2 `126d` EWMA corr, `CPI YoY`/`6m accel`, and historical duty cycle).
  - `POST /api/model-portfolio/refresh` — admin-only (`require_admin_token`, `403` publicly); clears cache & re-evaluates freshness.
- **Frontend**: `frontend/src/components/ModelPortfolioTab.tsx`
  - Prominent educational / non-financial-advice legal disclaimer banner (no warranty, hypothetical backtest / selection bias, leverage risk).
  - Stale-data warning banner + collapsible Feed Health Table.
  - Header **`Gate: SINGLE / TOP2`** badge + **Stage 12 Gate Status Strip** inside the Target Allocation card (`RSP/GLD 126d corr`, `CPI YoY / 6m accel`, `60.5% SINGLE / 39.5% TOP-2` history).
  - Unified **Target Allocation, Signals & Trailing Stops** table (`RSP`, `GLD`, `TLT`, `XLE`, `Cash`) supporting simultaneous multi-asset `ACTIVE stop` display, inline SVG pie-slice weight indicators, `Last Close`, `Active -10% Stop`, `Model Score`, `PE_50`, `2Y Pct`, `Regime`, `PE Mult`, `Pred DSV`, `Guardrail Status`, plus compact top summary pills (`Gross`, `Margin`, `252d DD`, `DD Brake -12.76% / rel -8.70%`, `Cooldown`) and last-exit/schedule footer.
  - Interactive SVG equity + stacked allocation (incl. `XLE` orange sleeve) + drawdown chart (`1Y/3Y/5Y/10Y/MAX`, Log/Linear, benchmark toggles, bold labeled `STOP <ASSET>` trailing-stop exit markers & vertical drop lines, `-12.76%` stop & `-8.70%` release lines in drawdown strip, and 14-exit summary strip).
  - **How to Implement** 5-step educational checklist (`RSP/GLD/TLT/XLE/SGOV`, leverage cap `2.0×` gross / `1.5×` `XLE`, `21d` cadence + Gated Top-2 rule, `-10%` close-based trailing stop & `10d` cooldown, DD brake hysteresis `-12.76% / -8.70%`, next-open execution).
  - Filterable full-width Rebalancing Events Log.
  - Collapsed-by-default **Model Drift & Refit Monitor** right above `ChartGuideCard` (`drift_monitor`, `~+3.7 KB` gz): 4-layer status scorecard (matured 252d OOS Rank IC, realized/predicted DSV calibration ratio, `|z|>3` covariate shift across 353 features, 2Y Sortino / 1Y MaxDD / stops), 2 inline SVG sparklines, per-asset IC & DSV table, 1Y shadow comparison (`Stage 12` vs `Stage 10` vs `EW-3`), and top feature outliers.
  - `ChartGuideCard` with Stage 12 rules, gap-risk/CPI-lag caveats, and production upgrade roadmap.

## Strategy Summary (Stage 12, `2008–2026`, `5 bps + 100 bps borrow`, `lag=1d`)
- **Signals**: Core macro-factor Ridge/ElasticNet/PLS + 3-expert Soft-MoE + Mamba-Lite downside-vol blend (`RSP/GLD/TLT`), plus purged expanding-window `MacroRidge` (`alpha=200`) for **`XLE`** Cash-only fallback.
- **Entropy Gate**: Exact Bandt-Pompe Normalized Permutation Entropy (`m=3, win=50` on closing prices) mapped via 2Y rolling percentile to `[0.70×, 1.30×]` multiplier (capped at `2.0×` gross / `1.5×` `XLE`).
- **Gated Top-2 Allocation (`Pair126_0.10+CPI3Acc`, `GlobalCD`)**: On monthly rebalance days when `≥ 2` core ETFs clear `+0.08`, hold **Top-2** weighted by `(score − 0.08)²` with correlation-adjusted vol target **only if** `EWMA_126d_corr(Top1, Top2) ≤ +0.10` **and NOT** (`CPI YoY > 3.0%` & `6m accel > 0`). Otherwise concentrate in **`#1` (`SINGLE`)**. Historical duty cycle: **`60.5% SINGLE / 39.5% TOP-2`**.
- **Risk Guardrails**: Monthly (`21` trading days) + **`-10%` trailing stop-loss (`10d` global cooldown)** + **rolling-252d DD brake hysteresis** (stop `-12.76%`, release **`-8.70%`**). `XLE` only activates when DD Brake is clear and all 3 core ETFs score `≤ +0.08`.
- **Metrics**: **`1.949` Sortino (`p=0.015` vs Stage 10 `1.708`), `1.278` Sharpe, `22.56%` CAGR, `-17.63%` MaxDD**, `08–16 = 1.819`, `17–26 = 2.059`, `ex-22/26 = 2.083`, `15 bps = 1.745`, `2022 = +11.0%`, `2026 = +16.6%`, `14` trailing-stop exits, `5` DD-brake exits, max underwater `709d` (vs `751d`).
- **Rejected Rules**: Stage 11 expanded 15-ETF universe (`1.898` vs core `1.951`), per-asset cooldown switching (`1.694` vs `1.708`), equal 50/50 Top-2 (`1.643`), Volume Profile as `PE_50` replacement (`1.397–1.575`) or additive sizing multiplier (`18/19` hurt; `0/23` pass BH-FDR on returns, though `9/23` pass on downside vol and +0.011–0.015 IC inside `MacroRidge`), Stage 10 `FullCompete` `UUP`/`DBC`/`XLE`/`TIP`, early DD-brake releases, fast event triggers (`1.2σ`, drift, flip, tight stops `-5%/-7%`).
- **Honest Caveats & Selection-Bias Note**: In `SINGLE` mode (including Jan 2026 `GLD`), full single-asset gap risk remains (`Worst 1d = -15.46%` vs `-8.03%` ungated Top-2). Adding `+21d` extra CPI lag lowers Sortino `1.949 → 1.890`. `CPI3Acc` trades some `2008` / `ex-22/26` return (`2.205 → 2.083`) to recover `2022` (`+11.0%`). Plan for **`~1.0–1.4` Sortino** and **`-20% to -26%` MaxDD** live.
