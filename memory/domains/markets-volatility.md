# Domain: World Indices & Volatility (Tabs 3 & 4)

## Shared Incremental Persistence (`backend/app/services/market_store.py`)
- Both **Indices** and **Volatility** share `market_bars` and `market_sync_state` (guarded by loop-scoped per-`(symbol, interval)` `asyncio.Lock`).
- `get_incremental_bars(db_path, symbol, period, interval, ttl_seconds, extra_warmup_days)`:
  - Initial seed pulls `5y` (or `max` if requested, or `start` if warmup predates 5y) and sets `covered_since`.
  - Subsequent restarts / TTL expirations pull **only** `latest_date - 7d` (daily) or `-21d` (weekly) deltas.
  - Only backfills earlier dates if requested range predates `covered_since` by >14 days (avoids re-backfilling newly listed tickers).
- `sync_recent_quote_bars`: keeps 18-index watchlist quotes fresh via 7–10d deltas.

## Tab 3: World Indices
- **Files**: `backend/app/services/indices.py`, `backend/app/routers/indices.py`, `frontend/src/components/IndicesTab.tsx`, `TradingChart.tsx`, `ichimokuSeries.ts`.
- **Features**:
  - 18 whitelisted indices across Americas, Europe, Asia-Pacific (`INDEX_MAP`; unknown symbols → `404`).
  - `TradingChart.tsx`: TradingView `lightweight-charts` v5 candlestick + volume chart, custom `IchimokuCloudSeries` (`ICustomSeriesPaneView`), forward/backward Ichimoku spans, and live `createSeriesMarkers` highlighting top `percentile` up-bars (`close_to_close` / `open_to_close`). Clicking any row in the flagged up-bar table centers the chart on that date.

## Tab 4: Volatility
- **Files**: `backend/app/services/volatility.py`, `backend/app/routers/volatility.py`, `frontend/src/components/VolatilityTab.tsx`, `VolatilityCharts.tsx`.
- **Data Sources**:
  - `SPY`, `^VIX`, `^VIX3M` synced via `market_store.py` with `extra_warmup_days=380` (supports instant client-side correlation windows up to `252` trading days without refetching).
  - Historical monthly **CBOE VX Futures** CSVs (`https://cdn.cboe.com/data/us/futures/market_statistics/historical_data/VX/VX_{expiry}.csv`) resolved via `vx_expiry_candidates(year, month)` (3rd Friday of following month − 30d, with −1d Tue holiday fallback) and stored in `vx_futures_bars` + `vx_contracts_sync` (`is_expired=1` contracts never re-fetched). Continuous `M1` & `M2` roll strictly on `expiry_date > trade_date`. Fallback to `^VIX3M − ^VIX` if VX unavailable.
- **Charts**:
  - **Rolling Correlation (`RollingCorrelationChart`)**: Pearson correlation between daily `SPY %` return and daily `ΔVIX` points (`10D/20D/30D/60D/120D` presets + `5–252D` slider), optional `Overlay VIX` (`pink`) and `Overlay SPY` (`silver`).
  - **Contango vs Backwardation (`ContangoHistoryChart`)**: Green (`> 0` Contango) / Red (`< 0` Backwardation) `BaselineSeries` with `VX Futures (M2−M1)` vs `VIX3M−VIX`, `% Spread` vs `Pts Spread`, `Overlay M1 / M2`, `Overlay SPY`, and live `Spot VIX` + `M1..M6` forward curve strip.
