# Domain: World Indices & Volatility (Tabs 3 & 4)

## Shared Incremental Persistence (`backend/app/services/market_store.py`)
- Both **Indices** and **Volatility** share `market_bars`, `market_sync_state` (guarded by loop-scoped per-`(symbol, interval)` `asyncio.Lock`), and unified period normalization (`1mo`, `3mo`, `6mo`, `1y`, `2y`, `3y`, `5y`, `max` via `normalize_period`).
- `get_incremental_bars(db_path, symbol, period, interval, ttl_seconds, extra_warmup_days)`:
  - Initial seed pulls `5y` (plus `extra_warmup_days` when requested, e.g. `380d` for Volatility) or `max`, and sets `covered_since`.
  - Subsequent restarts / TTL expirations use `needs_recent_delta_sync` (trading-day & weekend freshness gate) and pull **only** `latest_date - 4d` (daily) or `-14d` (weekly) deltas — healing multi-day/week downtime gaps in one contiguous delta without re-fetching full history or unchanged weekend closes.
  - Only backfills earlier dates if requested range predates `covered_since` by >14 days (avoids re-backfilling newly listed tickers).
- `load_recent_market_bars(db_path, symbol, interval, limit)`: reads the most recent cached bars from SQLite without triggering network downloads (used to compute full 2Y `PE_50` rolling percentiles on short chart windows and weekly views).
- `sync_recent_quote_bars` / `sync_recent_quote_bars_batch`: keeps 18-index watchlist quotes and configured ratio component quotes fresh via shared `_sync_recent_delta` (4d deltas, symbol deduplication, and bounded concurrency), skipping unnecessary weekend re-fetches once Friday's close is synced.

## Tab 3: World Indices & Ratios
- **Files**: `backend/app/services/indices.py`, `backend/app/services/perm_entropy.py`, `backend/app/routers/indices.py`, `config/ratios.yaml`, `frontend/src/components/IndicesTab.tsx`, `PeRegimeBadge.tsx`, `TradingChart.tsx`, `ichimokuSeries.ts`, `frontend/src/utils/format.ts`.
- **Features**:
  - 18 whitelisted indices across Americas, Europe, Asia-Pacific (`INDEX_MAP`; unknown symbols → `404`).
  - **Ratios** box directly beneath World Indices, loaded dynamically from `config/ratios.yaml` (`load_ratios_config`, whitelisted per YAML; unconfigured `ratio_id` → `404`), pre-populated with `GDX/GLD`, `SPY/GLD`, `LBR=F/GLD`, `GLD/SLV`.
  - Synthetic ratio OHLC bars (`compute_ratio_bars`) inner-join aligned dates (`_canonical_bar_key` normalizes Sunday futures week-opens to Monday for `1wk` alignment), skip non-positive prices, compute `open = ao/bo`, `close = ac/bc`, `high = max(o, c, ah/bh)`, `low = min(o, c, al/bl)`, `volume = 0.0`, and keep 6-decimal Ichimoku precision.
  - `TradingChart.tsx`: TradingView `lightweight-charts` v5 candlestick + conditional volume chart (volume histogram omitted when `volume == 0`), adaptive price-scale precision via `getPricePrecision` / `formatPrice`, custom `IchimokuCloudSeries` (`ICustomSeriesPaneView`), forward/backward Ichimoku spans, **custom `KalmanConeSeries` (`±1σ/±2σ` pure-NumPy GRU Kalman-Net forward volatility cone + damped median path, toggled via `Kalman Cone` toolbar button + optional `Filtered Level` line)**, live `EV` (per-bar causal 21-bar annualized expected vol % from `historical_vol_ann_pct`, directly comparable to options IV) at the end of the `O/H/L/C/T/K` legend, and live `createSeriesMarkers` highlighting top `percentile` up-bars (`open_to_close` default / `close_to_close`). Clicking any row in the flagged up-bar table centers the chart on that date.

## Tab 4: Volatility
- **Files**: `backend/app/services/volatility.py`, `backend/app/routers/volatility.py`, `frontend/src/components/VolatilityTab.tsx`, `VolatilityCharts.tsx`.
- **Timeframes**: Matches World Indices (`3M`, `6M`, `1Y`, `2Y`, `5Y`, `MAX`) using `normalize_period` and `compute_period_start_date`. Switching between `3M` and `5Y` is served directly from pre-seeded `5y + 380d` SQLite history; `MAX` seeds/loads full history (`VX_HISTORY_START_DATE = "2004-05-01"`).
- **Data Sources**:
  - `SPY`, `^VIX`, `^VIX3M`, and `^VVIX` synced via `market_store.py` (`extra_warmup_days=380` for `SPY`/`^VIX` to support client-side correlation windows up to `252` trading days; `30` for `^VIX3M`/`^VVIX`).
  - Historical monthly **CBOE VX Futures** CSVs (`https://cdn.cboe.com/data/us/futures/market_statistics/historical_data/VX/VX_{expiry}.csv`) resolved via `vx_expiry_candidates(year, month)` (3rd Friday of following month − 30d, with −1d Tue holiday fallback) and stored in `vx_futures_bars` + `vx_contracts_sync`:
    - Expired contracts (`expiry_date < today - 2d`) and confirmed-404 past months stay `is_expired=1` permanently and are never re-fetched.
    - Active contracts skip redundant EOD re-fetches via `needs_recent_delta_sync(..., eod_only=True)` once the expected trading day's settlement is stored.
    - Continuous `M1` & `M2` roll strictly on `expiry_date > trade_date`. Fallback to `^VIX3M − ^VIX` if VX unavailable.
- **Unified Multi-Pane Chart (`UnifiedVolatilityChart` in `VolatilityCharts.tsx`)**:
  - Single native `lightweight-charts` v5 multi-pane chart (`chart.panes()[0]` + `chart.addPane()`) with draggable dividers, shared `alignedDates` timeline padded via `WhitespaceData`, and a high-contrast dashed full-chart crosshair spanning all panels (also enabled on `TradingChart.tsx` for World Indices):
    - **Pane 0 — Rolling Correlation**: Pearson correlation between daily `SPY %` return and daily `ΔVIX` points (`10D/20D/30D/60D/120D` presets + `5–252D` slider), optional `Corr: VIX` and `Corr: SPY` overlays.
    - **Pane 1 — VIX Term Structure**: Green (`> 0` Contango) / Red (`< 0` Backwardation) `BaselineSeries` with `VX Futures (M2−M1)` vs `VIX3M−VIX`, `% Spread` vs `Pts Spread`, `Term: M1 / M2`, `Term: SPY`, and live `Spot VIX` + `M1..M6` forward curve strip.
    - **Pane 2 — VVIX (Vol of VIX)**: `^VVIX` `BaselineSeries` anchored at `100` (rose `> 100` Elevated / violet `<= 100` Normal), optional `VVIX: VIX` overlay, and dedicated summary KPI card.
