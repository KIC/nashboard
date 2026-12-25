# Model Portfolio Domain (`RSP + PE_50 + Trail10%`)

Tab 6 (**Model Portfolio**, placed right before **Conspiratorial**) exposes the Stage 8 equal-weight S&P 500 macro-factor strategy (`RSP`, `GLD`, `TLT`, `Cash`) exported from `research/macro_factor_alloc/`.

## Pipeline & Files
- **Exporter**: `research/macro_factor_alloc/src/export_model_portfolio.py` → writes `backend/app/assets/model_portfolio_bundle.json.gz` (~175 KB gzip, zero PyTorch/SciPy at runtime).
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
  - Unified **Target Allocation, Signals & Trailing Stops** table (`RSP`, `GLD`, `TLT`, `Cash`) with inline SVG pie-slice weight indicators, `Last Close`, `Active / Ref -10% Stop`, `Model Score`, `PE_50`, `2Y Pct`, `Regime`, `PE Mult`, `Pred DSV`, `Guardrail Status`, plus compact top summary pills (`Gross`, `Margin`, `252d DD`, `DD Brake`, `Cooldown`) and last-exit/schedule footer.
  - Interactive SVG equity + stacked allocation + drawdown chart (`1Y/3Y/5Y/10Y/MAX`, Log/Linear, benchmark toggles, bold labeled `STOP <ASSET>` trailing-stop exit markers & vertical drop lines, `-12.76%` DD Brake line in drawdown strip, and 10-exit summary strip).
  - **How to Implement** 5-step educational checklist (`RSP/GLD/TLT/SGOV`, leverage cap, `21d` cadence, `-10%` close-based trailing stop & `10d` cooldown, next-open execution).
  - Filterable full-width Rebalancing Events Log.
  - `ChartGuideCard` with selection-bias caveat and production upgrade roadmap.

## Strategy Summary (Stage 8, `2008–2026`, `5 bps + 100 bps borrow`, `lag=1d`)
- **Signals**: Macro-factor Ridge/ElasticNet/PLS + 3-expert Soft-MoE + Mamba-Lite downside-vol blend.
- **Entropy Gate**: Exact Bandt-Pompe Normalized Permutation Entropy (`m=3, win=50` on closing prices) mapped via 2Y rolling percentile to `[0.70×, 1.30×]` multiplier (capped at `2.0×` gross).
- **Rebalancing Rule**: Monthly (`21` trading days) + daily risk/DD brake + **`-10%` trailing stop-loss (`10d` cooldown)** (`STOP_Trail10%_cd10`: `1.628` Sortino, `1.094` Sharpe, `19.4%` CAGR, `-20.2%` MaxDD, `10` stop triggers in 19 years, bootstrap `p = 0.0020` vs `BASE_Monthly_21d` `1.564`).
- **Rejected Rules**: `1.2σ` (`1.244`), `1.5σ` (`1.411`), weight-drift `0.20–0.70` (`1.296–1.370`), asset-flip (`1.199`), tight stops `-5%/-7%` (`1.244/1.476`).
- **Selection-Bias Note**: Plan for `~1.0–1.3` Sortino and `-20% to -26%` MaxDD live.
