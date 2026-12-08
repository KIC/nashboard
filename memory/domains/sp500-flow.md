# Domain: S&P 500 Relative Dollar-Volume Flow (Tab 3 — "S&P 500 Flow")

## Key Files
- Config: `config/sp500.yaml` (`refresh_hours`, `schedule_reference_time`, `schedule_timezone`, `stream_max_years`, `history_max_tickers`, `metadata_refresh_hours`, `color_saturation_pct`, `sector_etfs`).
- Backend pipeline & analytics: `backend/app/services/sp500.py`, `backend/app/routers/sp500.py`, `backend/app/models.py`, `backend/app/db.py`.
- Frontend components: `frontend/src/components/Sp500Tab.tsx`, `Sp500Treemap.tsx`, plus DRY shared `SquarifiedTreemap.tsx`, `Streamgraph.tsx`, `SegmentedControl.tsx`, `ChartGuideCard.tsx`, `CandlestickIchimokuPanel.tsx`, `frontend/src/utils/treemap.ts`, `frontend/src/utils/sentiment.ts`.
- Selecting any stock in the Treemap, Table, or `By Stocks` Streamgraph loads its Candlestick + Ichimoku + Up-Bar Percentile chart (`CandlestickIchimokuPanel` backed by `GET /api/sp500/stock/{symbol}/history`) directly below the Streamgraph, with buttons to pin it in the Streamgraph or open the daily flow breakdown drawer.
- Selecting any GICS sector ribbon/pill in the `By Sectors` Streamgraph (or clicking a sector header in the grouped Treemap) loads its mapped Select Sector SPDR ETF (`XLC`, `XLY`, `XLP`, `XLE`, `XLF`, `XLV`, `XLI`, `XLK`, `XLB`, `XLRE`, `XLU`) Candlestick + Ichimoku + Up-Bar Percentile chart backed by `GET /api/sp500/sector/{sector}/history` (stored incrementally in `market_bars` + `market_sync_state`), with a toggle button to filter the Heatmap to that sector.

## Data Sync Pipeline (`sp500.py`)
1. **Constituent list**: Primary CSV from `datasets/s-and-p-500-companies` (`httpx` + `csv.DictReader`), fallback Wikipedia `<table id="constituents">` (`html.parser`); maps `.` tickers (`BRK.B` → `BRK-B`) for Yahoo Finance while keeping `display_symbol` for UI display; soft-deactivates removed tickers (`is_active = 0`) without deleting historical bars.
2. **Metadata**: Threaded `yf.Ticker(sym).fast_info` (`max_workers=8`) populates `market_cap` and `shares_outstanding`, refreshing only missing or stale (`> metadata_refresh_hours`) entries.
3. **Daily OHLCV bars (`1995-01-01` seed, zero pruning)**: Guarded by `asyncio.Lock` and `needs_recent_delta_sync(..., eod_only=True)` from `market_store.py`. Cold/unbackfilled constituents (`bars_covered_since IS NULL OR > '1995-01-01'`) seed from `1995-01-01` in 25-ticker `yf.download(..., group_by="ticker", auto_adjust=False)` batches (covering dot-com crisis onward) and set `bars_covered_since = '1995-01-01'`; routine runs fetch 5d deltas in 100-ticker batches into `sp500_daily_bars`.

## Flow & Visualization Math
- **Daily relative dollar volume**: $\text{rel\_vol}_t = 100 \times \frac{\text{close}_t \times \text{volume}_t}{\text{shares} \times \text{close}_t}$ (falls back to `market_cap` if `shares` is unavailable).
- **Daily signed flow**: $\text{signed\_flow}_t = \text{sign}(\text{close}_t - \text{close}_{t-1}) \times \text{rel\_vol}_t$.
- **Treemap tile size & ranking**: $|\sum_{t \in P} \text{signed\_flow}_t|$ (absolute net signed flow %, so pure negative-day names rank faithfully alongside positive-day names).
- **Treemap tile color**: Cumulative period price move mapped onto Red → Slate → Green (`divergingColor(returnToColorScore(ret, sat * sqrt(K)))`), plus `⚡` indicator when net flow sign diverges from period price return sign (`|net_flow| >= 0.5%`, `|ret| >= 0.25%`).
- **Streamgraph (`Streamgraph.tsx`)**: Plots top-$N$ configured tickers (`history_max_tickers`, or user-focused tickers, or all 11 GICS sectors via SQLite `LAG` CTE) over a parametric `1d–30d` moving-average window with an independent Streamgraph timeframe selector (`1M`, `3M`, `6M`, `1Y`, and capped `stream_max_years` button `3Y` or `ALL` when `0`), plus concise reading guides on both the Flow Heatmap and Streamgraph:
  - **Ribbon thickness** = rolling MA of **gross** daily relative dollar volume (`% of mcap / day`), so heavy disbelief churn stays visible instead of cancelling out.
  - **Ribbon color** = rolling volume-weighted daily return (supportive emerald vs distribution crimson vs neutral slate on conflicted churn).
