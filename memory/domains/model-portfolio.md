# Model Portfolio Domain (`RSP + PE_50 + Trail10% + HYST_88_to_60`)

Tab 6 (**Model Portfolio**, placed right before **Conspiratorial**) exposes the Stage 9 equal-weight S&P 500 macro-factor strategy (`RSP`, `GLD`, `TLT`, `Cash`) exported from `research/macro_factor_alloc/`.

## Pipeline & Files
- **Exporter**: `research/macro_factor_alloc/src/export_model_portfolio.py` → writes `backend/app/assets/model_portfolio_bundle.json.gz` (~174 KB gzip, zero PyTorch/SciPy at runtime), calling `simulate_dd_release` from `stage9_dd_brake_release.py` (`HYST_88_to_60`).
- **Backend Service**: `backend/app/services/model_portfolio.py` — mtime-cached bundle loader + live staleness evaluator checking:
  - Bundle `as_of_date` age (`>5d` warning, `>14d` critical).
  - All 27 upstream feeds against their `max_age_days` thresholds (`fred_CP` uses `200d` for BEA quarter-start stamping; `fred_CPIAUCSL` uses `75d`).
  - Live SQLite observation dates from `market_bars` (`SPY`, `GLD`, `^VIX`, `^VIX3M`, `^VVIX`), `sp500_daily_bars`, and `vx_futures_bars`, flagging whenever the live DB is `>= 4` days ahead of the snapshot.
- **Router**: `backend/app/routers/model_portfolio.py`
  - `GET /api/model-portfolio/overview` — public, pre-gzipped cached JSON.
  - `POST /api/model-portfolio/refresh` — admin-only (`require_admin_token`, `403` publicly); clears cache & re-evaluates freshness.
- **Frontend**: `frontend/src/components/ModelPortfolioTab.tsx`
  - Prominent educational / non-financial-advice legal disclaimer banner (no warranty, hypothetical backtest / selection bias, leverage risk).
  - Stale-data warning banner + collapsible Feed Health Table.
  - Unified **Target Allocation, Signals & Trailing Stops** table (`RSP`, `GLD`, `TLT`, `Cash`) with inline SVG pie-slice weight indicators, `Last Close`, `Active / Ref -10% Stop`, `Model Score`, `PE_50`, `2Y Pct`, `Regime`, `PE Mult`, `Pred DSV`, `Guardrail Status`, plus compact top summary pills (`Gross`, `Margin`, `252d DD`, `DD Brake -12.76% / rel -8.70%`, `Cooldown`) and last-exit/schedule footer.
  - Interactive SVG equity + stacked allocation + drawdown chart (`1Y/3Y/5Y/10Y/MAX`, Log/Linear, benchmark toggles, bold labeled `STOP <ASSET>` trailing-stop exit markers & vertical drop lines, `-12.76%` stop & `-8.70%` release lines in drawdown strip, and 10-exit summary strip).
  - **How to Implement** 5-step educational checklist (`RSP/GLD/TLT/SGOV`, leverage cap, `21d` cadence, `-10%` close-based trailing stop & `10d` cooldown, DD brake hysteresis `-12.76% / -8.70%`, next-open execution).
  - Filterable full-width Rebalancing Events Log.
  - `ChartGuideCard` with selection-bias caveat and production upgrade roadmap.

## Strategy Summary (Stage 9, `2008–2026`, `5 bps + 100 bps borrow`, `lag=1d`)
- **Signals**: Macro-factor Ridge/ElasticNet/PLS + 3-expert Soft-MoE + Mamba-Lite downside-vol blend.
- **Entropy Gate**: Exact Bandt-Pompe Normalized Permutation Entropy (`m=3, win=50` on closing prices) mapped via 2Y rolling percentile to `[0.70×, 1.30×]` multiplier (capped at `2.0×` gross).
- **Rebalancing & Risk Rule (`HYST_88_to_60`)**: Monthly (`21` trading days) + **`-10%` trailing stop-loss (`10d` cooldown)** + **rolling-252d DD brake hysteresis** (stop to Cash at `-12.76%`, release back to market only once DD heals above **`-8.70%`**): **`1.685` Sortino, `1.129` Sharpe, `20.03%` CAGR, `-20.00%` MaxDD**, `08–16 = 1.466`, `17–26 = 1.857`, `15–26 = 1.642`, `10 bps = 1.586`, `19.95×` turnover, `10` trailing-stop exits, `4` DD-brake exits (down from `10`).
- **Rejected Rules**: Early DD-brake releases (`WIN_42d–126d`, `LOCK_21d–126d`, `FLOOR_10–25%`, `REGIME_21–42d`, `NO_DD_BRAKE` `-47.2%` DD), plus fast event triggers (`1.2σ`, drift, flip, tight stops `-5%/-7%`).
- **Selection-Bias Note**: Plan for `~1.0–1.3` Sortino and `-20% to -26%` MaxDD live.
