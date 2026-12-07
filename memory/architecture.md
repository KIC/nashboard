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
│   ├── heatmap.yaml                       # Scheduled heatmap + RSS outlets YAML config (mounted :ro)
│   └── ratios.yaml                        # Configurable Market Ratios YAML config (mounted :ro)
├── prompts/
│   └── news.prompt                        # User-owned daily briefing template ([DATE], [TODAY])
├── data/                                  # Gitignored host SQLite storage (nashboard.db + WAL)
├── memory/                                # Git-tracked hierarchical Markdown knowledge base
├── backend/
│   ├── AGENTS.md
│   ├── pyproject.toml & uv.lock
│   ├── app/
│   │   ├── main.py                        # FastAPI app, APScheduler lifespan, static SPA mount
│   │   ├── config.py                      # Settings + fresh YAML loaders + sexagesimal time normalizer
│   │   ├── db.py                          # SQLite WAL init_db() & get_conn()
│   │   ├── models.py                      # Pydantic response/request contracts
│   │   ├── security.py                    # require_admin_token (X-Admin-Token / 403)
│   │   ├── routers/                       # news.py, heatmap.py, indices.py, volatility.py
│   │   └── services/
│   │       ├── openrouter.py              # Web-search briefing + two-pass LLM clustering
│   │       ├── news_list.py               # Briefing prompt rendering (t - lookback_days) & archive
│   │       ├── outlets.py                 # Default 22 global RSS feeds fallback across USA, Europe, Asia, Rest
│   │       ├── heatmap.py                 # RSS collection, 36h freshness gate, matrix & history agg
│   │       ├── scheduler.py               # Wall-clock reference-time slot & trigger math
│   │       ├── market_store.py            # Incremental SQLite OHLCV bar store + delta sync
│   │       ├── indices.py                 # 18 world indices, Ichimoku, up-bar percentiles
│   │       └── volatility.py              # SPY/ΔVIX rolling corr + CBOE VX futures contango
│   └── tests/                             # pytest suite (test_news_prompt, test_heatmap_agg, test_indices_math, test_volatility)
└── frontend/
    ├── AGENTS.md
    ├── package.json, pnpm-lock.yaml, pnpm-workspace.yaml
    ├── public/                            # favicon.svg, favicon.ico, favicon-32x32.png, apple-touch-icon.png
    └── src/
        ├── App.tsx                        # Responsive 4-tab navigation (mobile hamburger) + header health status
        ├── api/client.ts                  # Typed REST client
        ├── hooks/useTheme.ts              # OS/browser prefers-color-scheme listener hook
        ├── types/index.ts                 # Shared TS interfaces mirroring backend/app/models.py
        ├── utils/
│         │   ├── sentiment.ts             # diverging red-slate-green color math
│         │   └── format.ts                # adaptive price/ratio decimal precision formatting
        └── components/
            ├── NewsListTab.tsx            # Tab 1: Schedule sidebar, archive, spacious Markdown cards
            ├── HeatmapTab.tsx             # Tab 2: Controls, Treemap/Table switcher, Streamgraph, drawer
            ├── NewsTreemap.tsx            # Finviz-style squarified Treemap with disagreement gradients
            ├── TopicStreamgraph.tsx       # SVG Streamgraph (Sentiment & Topic coloring)
            ├── IndicesTab.tsx             # Tab 3: Watchlist, chart toolbar, percentile & Ichimoku panes
            ├── TradingChart.tsx           # lightweight-charts v5 candlesticks + Kumo + v5 markers
            ├── ichimokuSeries.ts          # Custom ICustomSeriesPaneView cloud renderer
            ├── VolatilityTab.tsx          # Tab 4: 5 KPI cards, unified panel controls, curve strip
            └── VolatilityCharts.tsx       # Single 3-pane chart (Correlation + Contango + VVIX) & full crosshair
```

## API Surface

| Method & Path | Auth | Purpose |
| :--- | :--- | :--- |
| `GET /api/health` | Public | Server readiness, `openrouter_configured`, `default_model` |
| `GET /api/news/config` | Public | Resolved `config/news.yaml`, computed `schedule_slots`, `next_run_at`, `lookback_days` |
| `GET /api/news/briefings` | Public | Cached daily briefings metadata list |
| `GET /api/news/briefings/{briefing_date}` | Public | Full Markdown briefing, rendered prompt, and web-search citations |
| `POST /api/news/generate` | `X-Admin-Token` (`403` default) | Force/run briefing generation on demand |
| `GET /api/heatmap/config` | Public | Resolved `config/heatmap.yaml`, `schedule_slots`, `next_run_at`, `max_article_age_hours`, `history_max_topics`, YAML-derived `regions` |
| `GET /api/heatmap/outlets` | Public | List of configured RSS outlets from `config/heatmap.yaml` |
| `GET /api/heatmap/snapshots` | Public | Recent collection runs + failed outlets |
| `POST /api/heatmap/collect` | `X-Admin-Token` (`403` default) | Trigger immediate RSS collection & scoring |
| `GET /api/heatmap/matrix` | Public | Aggregated topic × region/outlet matrix with articles & disagreement metrics |
| `GET /api/heatmap/history` | Public | Daily + moving-average time series by topic and by region |
| `GET /api/indices/list` | Public | Quotes for the 18 whitelisted `WORLD_INDICES` |
| `GET /api/indices/{symbol}/history` | Public (`404` if not in `INDEX_MAP`) | OHLCV bars, Ichimoku lines/cloud, up-bar percentile markers |
| `GET /api/indices/ratios` | Public | Quotes for configured ratios from `config/ratios.yaml` |
| `GET /api/indices/ratios/{ratio_id}/history` | Public (`404` if not in `config/ratios.yaml`) | Synthetic OHLC ratio bars, Ichimoku lines/cloud, up-bar percentile markers |
| `GET /api/volatility/overview` | Public | SPY/VIX daily corr buffer, CBOE VX M1/M2 contango history, VIX3M spread, M1–M6 curve |

## SQLite Schema (`data/nashboard.db`, WAL mode)

- **`briefings`** (`id`, `briefing_date`, `model`, `prompt_rendered`, `content_markdown`, `citations_json`, `created_at`, `UNIQUE(briefing_date, model)`)
- **`heatmap_snapshots`** (`id`, `collected_at`, `outlet_count`, `failed_outlets_json`, `headline_count`, `model`)
- **`headlines`** (`id`, `snapshot_id`, `region`, `outlet_id`, `outlet_name`, `title`, `url`, `published_at`, `published_day`, `UNIQUE(outlet_id, url)`)
- **`topic_mentions`** (`id`, `snapshot_id`, `headline_id`, `topic_slug`, `topic_label`, `region`, `outlet_id`, `outlet_name`, `sentiment`, `framing_note`, `published_day`, `UNIQUE(headline_id, topic_slug)`) — indexed on `published_day`, `topic_slug`, `region`.
- **`market_bars`** (`symbol`, `interval`, `bar_date`, `open`, `high`, `low`, `close`, `volume`, `PRIMARY KEY(symbol, interval, bar_date)`)
- **`market_sync_state`** (`symbol`, `interval`, `earliest_date`, `latest_date`, `covered_since`, `has_max_history`, `last_synced_at`, `PRIMARY KEY(symbol, interval)`)
- **`vx_futures_bars`** (`expiry_date`, `trade_date`, `contract_label`, `open`, `high`, `low`, `close`, `settle`, `volume`, `open_interest`, `PRIMARY KEY(expiry_date, trade_date)`)
- **`vx_contracts_sync`** (`expiry_date`, `contract_month`, `is_expired`, `last_synced_at`) — marks expired contracts `is_expired=1` permanently.
- **`index_cache`** (`cache_key`, `fetched_at`, `payload_json`) — legacy cache table kept for backwards schema compatibility; `indices.py` now reads `market_bars`.
