# Domain: Global News Heatmap (Tab 2 — "Heatmap")

## Key Files
- RSS outlets catalog: `config/heatmap.yaml` (`outlets:` list, 36 outlets across YAML-driven regions `USA`, `Europe`, `Asia`, `Rest`, `FX` — adding any custom `region:` automatically drives Treemap boxes, Table columns, Streamgraph series, and filter options; includes `zerohedge_geo` with `url_contains: /geopolitical/`, `arirang` & `taiwanplus` under `Asia`, and 11 FX feeds `investinglive`, `fxstreet`, `marketwatch`, `investing_com`, `bloomberg_markets`, `cnbc_finance`, `wsj_markets`, `ft`, `economist_finance`, `bbc_business`, `actionforex` under `FX`), with `backend/app/services/outlets.py` (`DEFAULT_OUTLETS`) as fallback when omitted.
- Collection, freshness & aggregation: `backend/app/services/heatmap.py`.
- Two-pass LLM clustering: `backend/app/services/openrouter.py` (`discover_story_topics`, `cluster_and_score_headlines`, `_parse_assignments_json`).
- Config & API: `config/heatmap.yaml`, `backend/app/routers/heatmap.py`.
- Frontend: `frontend/src/components/HeatmapTab.tsx`, `NewsTreemap.tsx`, `TopicStreamgraph.tsx`, `frontend/src/utils/sentiment.ts`.

## Data Collection & Two-Pass Pipeline
1. Fetches all enabled RSS feeds configured in `config/heatmap.yaml` concurrently (capped at `max_items_per_outlet`, default `8`); `is_fresh_timestamp` rejects entries with missing timestamps, >2h future timestamps, or age > `max_article_age_hours` (36h default), and `is_april_fools_entry` (`app/services/april_fools.py`) drops any article published on April 1st (in UTC or source-local timezone).
2. Deduplicates headlines against `headlines(outlet_id, url)`.
3. Selects only recent unscored non-April-1st headlines (`published_at >= cutoff` and `published_day NOT LIKE '%-04-01'`, capped at `max_headlines_per_run`, default `90`, `0` = unlimited) to prevent old rows or April Fools' items from entering history. Matrix and history queries also apply `published_day NOT LIKE '%-04-01'`.
4. **Pass 1 (`discover_story_topics`)**: Generates canonical story slugs/labels without a fixed bucket cap and forbids vague geography buckets.
5. **Pass 2 (`cluster_and_score_headlines`)**: Processes 30-headline chunks sequentially into SQLite `topic_mentions`, enforcing canonical topics with an `"other"` (`"Unclassified"`) fallback, `"reasoning": {"enabled": False}`, `max_tokens: 8192`, `allow_fallback=False`, and truncated JSON salvage.

## Visualization (`HeatmapTab.tsx`)
- **Treemap (`NewsTreemap.tsx`)**: Squarified layout where tile area = outlet count; `By Region` or `Global` grouping; sentiment color diverges red → slate → green; tiles with outlet disagreement fade horizontally red→green (hover card shows stats; click opens Source Inspector drawer).
- **Table view**: Regional or per-outlet matrix view toggle (`Treemap | Table`).
- **Historic Evolution (`TopicStreamgraph.tsx`)**: Pure SVG stacked streamgraph (`543px` tall) supporting `By Topics | By Regions`, `Color: Sentiment` (per-day horizontal SVG `<linearGradient>`) or `Color: Topic`, region filter, independent timeframe selector (`7D`, `14D`, `1M`, `3M`, `6M`, `1Y`, `ALL`), 150 ms debounced moving-average window slider (`1d–30d`), concise chart reading guides, and `history_max_topics` cap configured in `config/heatmap.yaml` (default `8`, `0` = unlimited).
- **Performance & Caching**: `heatmap.py` caches pre-serialized/pre-gzipped `/api/heatmap/matrix` and `/api/heatmap/history` responses keyed on `_heatmap_data_version(db_path)` (invalidated on `collect_snapshot()` or DB inserts, with `warm_heatmap_caches` pre-warming default `3d` matrix + `30d` history on startup and post-collect) and precomputes per-day `(count, sum, min, max)` tuples in `_build_moving_series`; `Streamgraph.tsx` and `SquarifiedTreemap.tsx` memoize SVG `<defs>`/ribbons and treemap tiles with `requestAnimationFrame`-throttled hover updates so cursor movement never re-renders paths or tiles.
- **Filters**: Timeframe selector (`24h`, `3d` default, `7d`, `14d`, `30d`, `All`), `Min Outlets` integer selector (default `2`, presets `1, 2, 3, 5` + custom integer `1–50`), `Show Unclassified` optional toggle.
