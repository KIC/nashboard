# Architecture Reference

## Repository Layout

```text
nashboard/
├── .github/workflows/
│   ├── ci.yml                             # Backend lint/tests + frontend typecheck/build on all open PRs
│   └── docker-publish.yml                 # Check + build/push linux/amd64 image to ghcr.io/kic/nashboard on master
├── AGENTS.md                              # Root rules & memory pointer (loaded automatically)
├── README.md                              # Setup, local/prod Docker, bind-mount overview
├── Dockerfile                             # 2-stage build (node:22-slim pnpm -> python:3.12-slim uv)
├── docker-compose.yml                     # Local build & run on port 8000
├── docker-compose.prod.yml                # Prebuilt GHCR pull + healthcheck for production
├── config/
│   ├── news.yaml                          # Scheduled briefing YAML config (mounted :ro)
│   ├── conspiracy.yaml                    # Scheduled weekly macro-synthesis YAML config (mounted :ro)
│   ├── heatmap.yaml                       # Scheduled heatmap + RSS outlets YAML config (mounted :ro)
│   ├── ratios.yaml                        # Configurable Market Ratios YAML config (mounted :ro)
│   ├── sp500.yaml                         # S&P 500 relative $-volume flow YAML config (mounted :ro)
│   ├── analytics.sample.yaml              # Sample GA4/GTM & cookie consent YAML (copy to gitignored analytics.yaml)
│   └── legal.sample.yaml                  # Sample Impressum & Privacy YAML (copy to gitignored legal.yaml)
├── prompts/
│   ├── news.prompt                        # User-owned daily briefing template ([DATE], [TODAY])
│   └── conspiracy.prompt                  # Weekly OSINT macro-synthesis sci-fi worldbuilding template ([DATE], [TODAY])
├── data/                                  # Gitignored host SQLite storage (nashboard.db + WAL)
├── memory/                                # Git-tracked hierarchical Markdown knowledge base
├── research/
│   ├── sp500_flow/                        # Self-contained S&P 500 dollar-volume flow forecasting study (REPORT.md, src/, results/, figures/)
│   ├── kalman_net/                        # Differentiable single-asset & multivariate DCC Kalman-Net study
│   └── macro_factor_alloc/                # Sparse Sortino macro-factor allocator study (SPY/GLD/TLT/Cash, Granger, GEX/DIX, flow & Kalman)
├── backend/
│   ├── AGENTS.md
│   ├── pyproject.toml & uv.lock
│   ├── app/
│   │   ├── main.py                        # FastAPI app, APScheduler lifespan, static SPA mount
│   │   ├── config.py                      # Settings + fresh YAML loaders + sexagesimal time normalizer
│   │   ├── db.py                          # SQLite WAL init_db() & get_conn()
│   │   ├── models.py                      # Pydantic response/request contracts
│   │   ├── security.py                    # require_admin_token (X-Admin-Token / 403)
│   │   ├── assets/
│   │   │   ├── kalman_single_weights.npz  # Exported float64 single-asset GRU Kalman-Net weights (~241 KB, no PyTorch)
│   │   │   ├── kalman_multi_dcc_weights.npz # Exported float64 multivariate DCC Kalman-Net weights (~443 KB, no PyTorch/SciPy)
│   │   │   ├── kalman_multi_dcc_oos_diag.npz # Strictly purged expanding-window OOS (2008-2026) daily vols & disp scales (~193 KB)
│   │   │   ├── model_portfolio_weights.npz # Quarterly frozen Stage 13 pure-NumPy weights (~172 KB, zero PyTorch/SciPy)
│   │   │   └── model_portfolio_oos_preds.csv.gz # Compact expanding-OOS predictions seed (~229 KB) for zero-touch VPS bootstrap
│   │   ├── routers/                       # news.py, conspiracy.py, heatmap.py, sp500.py, indices.py, volatility.py, model_portfolio.py
│   │   └── services/
│   │       ├── openrouter.py              # Web-search briefing + conspiracy Stage-2 + two-pass LLM clustering
│   │       ├── news_list.py               # Briefing prompt rendering (t - lookback_days) & archive
│   │       ├── conspiracy.py              # Weekly macro-synthesis dossiers, top-5 cross-check & theory history
│   │       ├── outlets.py                 # Default 22 global RSS feeds fallback across USA, Europe, Asia, Rest
│   │       ├── heatmap.py                 # RSS collection, 36h freshness gate, matrix & history agg
│   │       ├── http_cache.py              # Pre-serialized + pre-gzipped JSON payload cache & response builder
│   │       ├── sp500.py                   # S&P 500 constituent/bar sync & relative $-volume flow math
│   │       ├── sector_rotation.py         # Track B PLS(2)+Ridge(alpha=50) GICS sector rotation predictor & OOS eval
│   │       ├── kalman_sector_risk.py      # Pure-NumPy multivariate DCC Kalman-Net risk/dispersion telemetry overlay
│   │       ├── scheduler.py               # Wall-clock reference-time slot & trigger math
│   │       ├── market_store.py            # Incremental SQLite OHLCV bar store + delta sync
│   │       ├── indices.py                 # 18 world indices, Ichimoku, up-bar percentiles, Kalman cone & PE_50 attach
│   │       ├── kalman_cone.py             # Pure-NumPy single-asset GRU Kalman-Net forward volatility cone
│   │       ├── perm_entropy.py            # Exact Bandt-Pompe PE_50 (m=3, win=50) current regime & 2Y percentile
│   │       ├── model_portfolio.py         # SQLite-backed Model Portfolio reader & live staleness checker
│   │       ├── model_portfolio_np.py      # Pure-NumPy Stage 13 inference engine (linear + Soft-MoE + Mamba-Lite + XLE Ridge)
│   │       ├── model_portfolio_daily.py   # Daily incremental feed fetcher, causal features & SQLite updater
│   │       └── volatility.py              # SPY/ΔVIX rolling corr + CBOE VX futures contango
│   └── tests/                             # pytest suite (..., test_model_portfolio, test_volatility, test_analytics_config)
└── frontend/
    ├── AGENTS.md
    ├── package.json, pnpm-lock.yaml, pnpm-workspace.yaml
    ├── public/                            # favicon.svg, favicon.ico, favicon-32x32.png, apple-touch-icon.png
    └── src/
        ├── App.tsx                        # Responsive 7-tab navigation (mobile hamburger), header health status, footer & GA4/cookie wiring
        ├── api/client.ts                  # Typed REST client
        ├── hooks/useTheme.ts              # OS/browser prefers-color-scheme listener hook
        ├── types/index.ts                 # Shared TS interfaces mirroring backend/app/models.py
        ├── utils/
        │   ├── analytics.ts               # Strict opt-in GA4 gtag loader, SPA page_view helper & cookie cleanup
        │   ├── sentiment.ts             # diverging red-slate-green color math + streamgraph palettes
        │   ├── treemap.ts                 # reusable squarified treemap layout engine
        │   └── format.ts                # adaptive price/ratio & compact USD formatting
        └── components/
            ├── CookieConsentBanner.tsx    # GDPR-compliant opt-in cookie banner with details & revocation
            ├── LegalModal.tsx             # Brief Swiss hobby-project Impressum & Privacy Policy modal
            ├── NewsListTab.tsx            # Tab 1: Schedule sidebar, archive, spacious Markdown cards
            ├── ConspiracyTab.tsx          # Tab 6: Competing theories Streamgraph, Top-5 scoreboard, weekly dossier archive
            ├── ConspiracyStreamgraph.tsx  # Conspiratorial Streamgraph adapter over Streamgraph
            ├── HeatmapTab.tsx             # Tab 2: Controls, Treemap/Table switcher, Streamgraph, drawer
            ├── NewsTreemap.tsx            # News Heatmap adapter over SquarifiedTreemap
            ├── TopicStreamgraph.tsx       # News Streamgraph adapter over Streamgraph
            ├── Sp500Tab.tsx               # Tab 3: S&P 500 Flow Treemap/Table, Streamgraph, Stock drawer
            ├── Sp500Treemap.tsx           # S&P 500 Flow adapter over SquarifiedTreemap
            ├── SectorRotationPredictor.tsx # Tab 3 Track B GICS sector rotation rankings & OOS equity curve
            ├── SquarifiedTreemap.tsx      # Shared Finviz-style grouped/flat Treemap container
            ├── Streamgraph.tsx            # Shared moving-average SVG Streamgraph
            ├── SegmentedControl.tsx       # Shared segmented button bar
            ├── LoadingState.tsx           # Shared LoadingSpinner & translucent LoadingOverlay components
            ├── ChartGuideCard.tsx         # Shared bottom chart reading guide card
            ├── MarkdownArticle.tsx        # Shared MarkdownContent & CitationsList (NewsListTab + ConspiracyTab)
            ├── chartTheme.ts              # Shared lightweight-charts base theme options (TradingChart + VolatilityCharts)
            ├── CandlestickIchimokuPanel.tsx # Shared candlestick + Ichimoku + up-bar percentile + PE_50 regime badge panel
            ├── PeRegimeBadge.tsx          # Shared Model Portfolio PE_50 regime pill (Ordered / Neutral / Random)
            ├── IndicesTab.tsx             # Tab 4: Watchlist, chart toolbar, percentile & Ichimoku panes
            ├── TradingChart.tsx           # lightweight-charts v5 candlesticks + Kumo + Kalman cone + v5 markers
            ├── ichimokuSeries.ts          # Custom ICustomSeriesPaneView cloud renderer
            ├── kalmanConeSeries.ts        # Custom ICustomSeriesPaneView ±1σ/±2σ volatility cone renderer
            ├── VolatilityTab.tsx          # Tab 5: 5 KPI cards, unified panel controls, curve strip
            ├── VolatilityCharts.tsx       # Single 3-pane chart (Correlation + Contango + VVIX) & full crosshair
            └── ModelPortfolioTab.tsx      # Tab 6: Stale-data banner, target weights, interactive SVG curve w/ rebalance markers & Stage 8 study
```

## API Surface

| Method & Path | Auth | Purpose |
| :--- | :--- | :--- |
| `GET /api/health` | Public | Server readiness, `openrouter_configured`, `default_model` |
| `GET /api/analytics/config` | Public | Resolved `config/analytics.yaml` (`enabled`, `ga_measurement_id` with `.env` fallback) |
| `GET /api/legal/config` | Public | Resolved `config/legal.yaml` (`enabled`, `operator_name`, `location`, `contact_email`) |
| `GET /api/news/config` | Public | Resolved `config/news.yaml`, computed `schedule_slots`, `next_run_at`, `lookback_days` |
| `GET /api/news/briefings` | Public | Cached daily briefings metadata list |
| `GET /api/news/briefings/{briefing_date}` | Public | Full Markdown briefing, rendered prompt, and citations (optional `model` & `id` filters) |
| `POST /api/news/generate` | `X-Admin-Token` (`403` default) | Force/run briefing generation on demand |
| `GET /api/conspiracy/config` | Public | Resolved `config/conspiracy.yaml`, weekly `schedule_slots`, `next_run_at`, `max_tracked_theories` |
| `GET /api/conspiracy/editions` | Public | Cached weekly macro-synthesis dossier metadata list |
| `GET /api/conspiracy/editions/{edition_date}` | Public | Full weekly dossier Markdown, cross-check table, citations (`model` & `id` filters) |
| `GET /api/conspiracy/history` | Public | Competing theory Streamgraph series + active Top-5 & superseded theory cards |
| `POST /api/conspiracy/generate` | `X-Admin-Token` (`403` default) | Force/run weekly macro-synthesis & theory cross-check on demand |
| `GET /api/heatmap/config` | Public | Resolved `config/heatmap.yaml`, `schedule_slots`, `next_run_at`, `max_article_age_hours`, `history_max_topics`, YAML-derived `regions` |
| `GET /api/heatmap/outlets` | Public | List of configured RSS outlets from `config/heatmap.yaml` |
| `GET /api/heatmap/snapshots` | Public | Recent collection runs + failed outlets |
| `POST /api/heatmap/collect` | `X-Admin-Token` (`403` default) | Trigger immediate RSS collection & scoring |
| `GET /api/heatmap/matrix` | Public | Aggregated topic × region/outlet matrix with articles & disagreement metrics |
| `GET /api/heatmap/history` | Public | Daily + moving-average time series by topic and by region |
| `GET /api/sp500/config` | Public | Resolved `config/sp500.yaml`, `schedule_slots`, `next_run_at`, sync thresholds, `sector_etfs` |
| `GET /api/sp500/heatmap` | Public | S&P 500 relative $-volume flow ranking, sector summary (`etf_symbol`), & sync status |
| `GET /api/sp500/history` | Public | Rolling MA relative $-volume & weighted-return Streamgraph series |
| `GET /api/sp500/sector-rotation` | Public | Track B `PLS(2) + Ridge(α=50)` 11-sector rotation ranking, OOS stats, SVG equity curve & optional `kalman_risk` (`1m`/`3m`/`6m`/`1y`) |
| `GET /api/sp500/stock/{symbol}` | Public (`404` if not in `sp500_constituents`) | Stock period flow summary & daily OHLCV/flow breakdown |
| `GET /api/sp500/stock/{symbol}/history` | Public (`404` if not in `sp500_constituents`) | OHLCV candlesticks, Ichimoku lines/cloud, up-bar percentiles |
| `GET /api/sp500/sector/{sector}/history` | Public (`404` if not in `sector_etfs`) | Select Sector SPDR ETF candlesticks, Ichimoku lines/cloud, up-bar percentiles (`market_bars`) |
| `POST /api/sp500/sync` | `X-Admin-Token` (`403` default) | Trigger immediate S&P 500 constituent/bar sync |
| `GET /api/indices/list` | Public | Quotes for the 18 whitelisted `WORLD_INDICES` |
| `GET /api/indices/{symbol}/history` | Public (`404` if not in `INDEX_MAP`) | OHLCV bars, Ichimoku lines/cloud, up-bar percentile markers |
| `GET /api/indices/ratios` | Public | Quotes for configured ratios from `config/ratios.yaml` |
| `GET /api/indices/ratios/{ratio_id}/history` | Public (`404` if not in `config/ratios.yaml`) | Synthetic OHLC ratio bars, Ichimoku lines/cloud, up-bar percentile markers |
| `GET /api/volatility/overview` | Public | SPY/VIX daily corr buffer, CBOE VX M1/M2 contango history, VIX3M spread, M1–M6 curve |
| `GET /api/model-portfolio/overview` | Public | SQLite-backed Stage 13 weights, diagnostics, 2008–present history, rebalance events, Stage 8 study, live staleness & sync health |
| `GET /api/model-portfolio/logs` | `X-Admin-Token` (`403` default) | Recent daily Model Portfolio sync debug logs (failed feeds, missing features, errors & tracebacks) |
| `POST /api/model-portfolio/refresh` | `X-Admin-Token` (`403` default) | Trigger daily pure-NumPy Model Portfolio sync & refresh SQLite state |

## SQLite Schema (`data/nashboard.db`, WAL mode)

- **`briefings`** (`id`, `briefing_date`, `model`, `prompt_rendered`, `content_markdown`, `citations_json`, `created_at`) — indexed on `(briefing_date DESC, created_at DESC, id DESC)`; stores all scheduled editions instead of overwriting same-day/same-model runs.
- **`heatmap_snapshots`** (`id`, `collected_at`, `outlet_count`, `failed_outlets_json`, `headline_count`, `model`)
- **`headlines`** (`id`, `snapshot_id`, `region`, `outlet_id`, `outlet_name`, `title`, `url`, `published_at`, `published_day`, `UNIQUE(outlet_id, url)`)
- **`topic_mentions`** (`id`, `snapshot_id`, `headline_id`, `topic_slug`, `topic_label`, `region`, `outlet_id`, `outlet_name`, `sentiment`, `framing_note`, `published_day`, `UNIQUE(headline_id, topic_slug)`) — indexed on `published_day`, `topic_slug`, `region`.
- **`market_bars`** (`symbol`, `interval`, `bar_date`, `open`, `high`, `low`, `close`, `volume`, `PRIMARY KEY(symbol, interval, bar_date)`)
- **`market_sync_state`** (`symbol`, `interval`, `earliest_date`, `latest_date`, `covered_since`, `has_max_history`, `last_synced_at`, `PRIMARY KEY(symbol, interval)`)
- **`vx_futures_bars`** (`expiry_date`, `trade_date`, `contract_label`, `open`, `high`, `low`, `close`, `settle`, `volume`, `open_interest`, `PRIMARY KEY(expiry_date, trade_date)`)
- **`vx_contracts_sync`** (`expiry_date`, `contract_month`, `is_expired`, `last_synced_at`) — marks expired contracts `is_expired=1` permanently.
- **`sp500_constituents`** (`symbol`, `display_symbol`, `name`, `sector`, `sub_industry`, `market_cap`, `shares_outstanding`, `is_active`, `metadata_synced_at`, `bars_covered_since`, `updated_at`) — indexed on `(is_active, sector)`.
- **`sp500_daily_bars`** (`symbol`, `bar_date`, `open`, `high`, `low`, `close`, `volume`, `PRIMARY KEY(symbol, bar_date)`) — indexed on `(bar_date, symbol)`.
- **`sp500_sync_state`** (`id = 1`, `constituents_synced_at`, `bars_synced_at`, `latest_bar_date`, `synced_symbol_count`, `total_symbol_count`, `last_error`).
- **`conspiracy_editions`** (`id`, `edition_date`, `model`, `prompt_rendered`, `content_markdown`, `citations_json`, `cross_check_summary`, `primary_theory_slug`, `created_at`) — indexed on `(edition_date DESC, created_at DESC, id DESC)`.
- **`conspiracy_theories`** (`slug PRIMARY KEY`, `title`, `endgame_summary`, `early_warnings_json`, `first_seen_edition_id`, `first_seen_date`, `last_seen_edition_id`, `last_seen_date`, `latest_likelihood`, `status`).
- **`conspiracy_theory_scores`** (`id`, `edition_id`, `edition_date`, `theory_slug`, `title`, `likelihood_pct`, `prev_likelihood_pct`, `delta_pct`, `verdict`, `evidence_note`, `endgame_summary`, `early_warnings_json`, `is_primary`, `rank`, `UNIQUE(edition_id, theory_slug)`) — indexed on `(edition_id, rank)` and `(theory_slug, edition_date)`.
- **`model_portfolio_state`** (`id = 1`, `model_version`, `weights_trained_at`, `as_of_date`, `last_updated_at`, `last_error`, `overview_json`) — singleton metadata, metrics, diagnostics, gate, stops, and drift monitor cached in SQLite.
- **`model_portfolio_history`** (`day PRIMARY KEY`, `equity`, `drawdown_pct`, `row_json`) — daily equity curve, benchmarks, weights, and `PE_50`.
- **`model_portfolio_events`** (`id`, `event_date`, `category`, `event_json`) — indexed on `(event_date, id)`.
- **`model_portfolio_daily_preds`** (`day PRIMARY KEY`, `spy_score`, `gld_score`, `tlt_score`, `xle_score`, `spy_dsv`, `gld_dsv`, `tlt_dsv`, `weights_version`, `source`, `updated_at`) — preserves 2008–present `oos_history` plus daily `live_inference` rows.
- **`model_portfolio_feeds`** (`source_id PRIMARY KEY`, `label`, `group_name`, `last_date`, `max_age_days`, `live_db_symbol`, `updated_at`).
- **`model_portfolio_raw_series`** (`source_id`, `obs_date`, `value`, `PRIMARY KEY(source_id, obs_date)`) — incrementally updated FRED/CBOE/YF/SqueezeMetrics/Shiller daily cache.
- **`model_portfolio_sync_logs`** (`id`, `started_at`, `finished_at`, `trigger`, `status`, `duration_ms`, `as_of_date`, `fetched_points`, `new_predictions`, `missing_features_count`, `missing_features_json`, `failed_feeds_json`, `error_message`, `traceback`) — automatically rotated to last 100 rows for low disk usage and token-gated debugging.
- **`index_cache`** (`cache_key`, `fetched_at`, `payload_json`) — legacy cache table kept for backwards schema compatibility; `indices.py` now reads `market_bars`.
