# Model Portfolio Domain (`RSP + PE_50 + Trail10% + HYST_88_to_60 + XLE Fallback`)

Tab 6 (**Model Portfolio**, placed right before **Conspiratorial**) exposes the Stage 10 equal-weight S&P 500 macro-factor strategy (`RSP`, `GLD`, `TLT`, `XLE` Cash-only fallback, `Cash`) exported from `research/macro_factor_alloc/`.

## Pipeline & Files
- **Exporter**: `research/macro_factor_alloc/src/export_model_portfolio.py` → writes `backend/app/assets/model_portfolio_bundle.json.gz` (~176 KB gzip, zero PyTorch/SciPy at runtime), calling `simulate_multi_asset_hyst60(..., extra_cols=["XLE"], mode="cash_fallback")` from `stage10_stagflation_sleeves.py`.
- **Backend Service**: `backend/app/services/model_portfolio.py` — mtime-cached bundle loader + live staleness evaluator checking:
  - Bundle `as_of_date` age (`>5d` warning, `>14d` critical).
  - All 28 upstream feeds against their `max_age_days` thresholds (`fred_CP` uses `200d` for BEA quarter-start stamping; `fred_CPIAUCSL` uses `75d`).
  - Live SQLite observation dates from `market_bars` (`SPY`, `GLD`, `^VIX`, `^VIX3M`, `^VVIX`), `sp500_daily_bars`, and `vx_futures_bars`, flagging whenever the live DB is `>= 4` days ahead of the snapshot.
- **Router**: `backend/app/routers/model_portfolio.py`
  - `GET /api/model-portfolio/overview` — public, pre-gzipped cached JSON.
  - `POST /api/model-portfolio/refresh` — admin-only (`require_admin_token`, `403` publicly); clears cache & re-evaluates freshness.
- **Frontend**: `frontend/src/components/ModelPortfolioTab.tsx`
  - Prominent educational / non-financial-advice legal disclaimer banner (no warranty, hypothetical backtest / selection bias, leverage risk).
  - Stale-data warning banner + collapsible Feed Health Table.
  - Unified **Target Allocation, Signals & Trailing Stops** table (`RSP`, `GLD`, `TLT`, `XLE`, `Cash`) with inline SVG pie-slice weight indicators, `Last Close`, `Active / Ref -10% Stop`, `Model Score`, `PE_50`, `2Y Pct`, `Regime`, `PE Mult`, `Pred DSV`, `Guardrail Status`, plus compact top summary pills (`Gross`, `Margin`, `252d DD`, `DD Brake -12.76% / rel -8.70%`, `Cooldown`) and last-exit/schedule footer.
  - Interactive SVG equity + stacked allocation (incl. `XLE` orange sleeve) + drawdown chart (`1Y/3Y/5Y/10Y/MAX`, Log/Linear, benchmark toggles, bold labeled `STOP <ASSET>` trailing-stop exit markers & vertical drop lines, `-12.76%` stop & `-8.70%` release lines in drawdown strip, and 13-exit summary strip).
  - **How to Implement** 5-step educational checklist (`RSP/GLD/TLT/XLE/SGOV`, leverage cap `2.0×` core / `1.5×` `XLE`, `21d` cadence, `-10%` close-based trailing stop & `10d` cooldown, DD brake hysteresis `-12.76% / -8.70%`, next-open execution).
  - Filterable full-width Rebalancing Events Log.
  - `ChartGuideCard` with selection-bias caveat and production upgrade roadmap.

## Strategy Summary (Stage 10, `2008–2026`, `5 bps + 100 bps borrow`, `lag=1d`)
- **Signals**: Core macro-factor Ridge/ElasticNet/PLS + 3-expert Soft-MoE + Mamba-Lite downside-vol blend (`RSP/GLD/TLT`), plus purged expanding-window `MacroRidge` (`alpha=200`) for **`XLE`** Cash-only fallback.
- **Entropy Gate**: Exact Bandt-Pompe Normalized Permutation Entropy (`m=3, win=50` on closing prices) mapped via 2Y rolling percentile to `[0.70×, 1.30×]` multiplier (capped at `2.0×` core / `1.5×` `XLE`).
- **3-Tier Rebalancing & Risk Rule (`MR_CashFB_+XLE` + `HYST_88_to_60`)**: Monthly (`21` trading days) + **`-10%` trailing stop-loss (`10d` cooldown)** + **rolling-252d DD brake hysteresis** (stop `-12.76%`, release **`-8.70%`**). `XLE` only activates when DD Brake is clear and all 3 core ETFs score `≤ +0.08` (`2.6%` of days).
- **Metrics**: **`1.708` Sortino, `1.145` Sharpe, `20.33%` CAGR, `-20.00%` MaxDD**, `08–16 = 1.464`, `17–26 = 1.902`, `15–26 = 1.686`, `2022 = +11.0%` (up from `+4.3%`), `13` trailing-stop exits (`10` core + `3` `XLE`), `4` DD-brake exits.
- **Rejected Rules**: `FullCompete` `UUP`/`DBC`/`XLE`/`TIP`, `UUP`/`TIP` hedges, early DD-brake releases, fast event triggers (`1.2σ`, drift, flip, tight stops `-5%/-7%`).
- **Selection-Bias Note**: `XLE` fallback lift `Δ=+0.023` has `p=0.326` (stagflation tail hedge, not broad alpha). Plan for `~1.0–1.3` Sortino and `-20% to -26%` MaxDD live.
