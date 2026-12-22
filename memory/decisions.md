# Architectural Decisions & Resolved Pitfalls

1. **Pinned OpenRouter Free Model + Reasoning Token Fix**
   - *Decision*: Pin `nvidia/nemotron-3.5-super-vl:free` across `config/news.yaml` and `config/heatmap.yaml`, and pass `"reasoning": {"enabled": False}` with `max_tokens: 8192` in clustering calls.
   - *Why*: `google/gemma-4-31b-it:free` frequently returned upstream HTTP 429; `nemotron-3.5-super-vl:free` exhausted a 4096-token budget on hidden reasoning leaving `content` empty until reasoning was disabled.
   - *Invariant*: Keep `allow_fallback=False` for Heatmap (`app/services/heatmap.py`) so longitudinal sentiment history never mixes different scoring models.

2. **Commented YAML Bind-Mounted Configs (`config/*.yaml`)**
   - *Decision*: Use `config/news.yaml` and `config/heatmap.yaml` parsed via PyYAML on demand (`app/config.py`) instead of JSON.
   - *Why*: Operators need inline `#` comments documenting tuning parameters and wall-clock schedules.
   - *Pitfall Guard*: PyYAML (`yaml.safe_load`, YAML 1.1) parses unquoted `HH:MM` values such as `06:00` as sexagesimal integers (`360`). `_normalize_reference_time` converts integer minutes `< 1440` back to `"HH:MM"`.

3. **Prompt Lookback Window (`t - lookback_days`) & Wall-Clock Reference Scheduler**
   - *Decision*: Substitute `[DATE]` with `t - lookback_days` (default `1`) and `[TODAY]` with `t` while storing the briefing under edition date `t`. Anchor APScheduler jobs to `schedule_reference_time` + `schedule_timezone` (`CronTrigger` for 24h divisors, anchored `IntervalTrigger` otherwise) with one-shot startup catch-up if a scheduled slot was missed.
   - *Why*: Morning runs at e.g. `06:00` would miss overnight news if constrained to `t` only; container-startup-relative timers drifted after every deploy/reboot.

4. **Public Lockdown & Whitelisted Market Tickers**
   - *Decision*: Remove manual trigger buttons and model selectors from `NewsListTab.tsx` and `HeatmapTab.tsx`; enforce `require_admin_token` (`403` when `ADMIN_API_TOKEN` is unset or mismatched) on `POST /api/news/generate` and `POST /api/heatmap/collect`; restrict `GET /api/indices/{symbol}/history` to `INDEX_MAP` (`404` otherwise).
   - *Why*: Safe public deployment without exposing LLM token spend or arbitrary Yahoo Finance scraping.

5. **Two-Pass Story-First Clustering & 36h RSS Freshness Gate**
   - *Decision*: `discover_story_topics` builds a canonical story list (no rigid bucket cap, forbids geography-generic buckets like `asia-crime`); `cluster_and_score_headlines` assigns headlines in 30-item incremental chunks with an `"other"` (`"Unclassified"`) escape hatch and `_parse_assignments_json` truncation salvage. `is_fresh_timestamp` drops undated, future (`>+2h`), and stale (`>max_article_age_hours`) RSS entries before insertion.
   - *Why*: Dead/frozen feeds (legacy CNN 2022, NHK cat6 Aug-2026) once leaked stale dates into history, and forced bucketing misclassified unrelated regional stories.

6. **Treemap + SVG Streamgraph (No Recharts)**
   - *Decision*: Visualize Heatmap topics via a custom Finviz-style squarified Treemap (`NewsTreemap.tsx`) and historical evolution via a custom SVG Streamgraph (`TopicStreamgraph.tsx`), removing `recharts` completely.
   - *Why*: Recharts bloated the JS bundle past 1 MB and was harder to style with per-day horizontal disagreement/sentiment gradients.

7. **Incremental SQLite Market & VX Futures Store**
   - *Decision*: Store OHLCV bars in `market_bars` with `market_sync_state.covered_since` (`market_store.py`) and CBOE monthly VX settlements in `vx_futures_bars` / `vx_contracts_sync` (`volatility.py`).
   - *Why*: Prevents full multi-year re-downloads on every restart (`sync_recent_quote_bars` and `get_incremental_bars` fetch only recent deltas; expired VX CSVs never need re-fetching). `covered_since` prevents young tickers from triggering repeated backfills.

8. **Markdown Typography Without `@tailwindcss/typography`**
   - *Decision*: Render briefing Markdown cards using explicit Tailwind utility `components={{ ... }}` in `NewsListTab.tsx`.
   - *Why*: `@tailwindcss/typography` is not installed, so `prose` classes had no effect against Tailwind v4 Preflight.

9. **Classic Docker Builder Compatibility + GHCR CI/CD**
   - *Decision*: Avoid BuildKit-only `Dockerfile` directives so classic local Docker builds succeed, while `.github/workflows/ci.yml` runs backend/frontend checks on every open PR and `.github/workflows/docker-publish.yml` builds/pushes `ghcr.io/kic/nashboard` strictly on pushes/merges to `master`.

10. **Unified Multi-Pane Volatility Chart (`chart.addPane()`) + Full-Chart Crosshair**
    - *Decision*: Render Volatility panels inside a single native `lightweight-charts` v5 multi-pane `UnifiedVolatilityChart` (`Pane 0`: SPY/ΔVIX Correlation, `Pane 1`: VX/VIX3M Term Structure, `Pane 2`: `^VVIX`), padded across a shared `alignedDates` union with `WhitespaceData` and fitted with a crisp dashed full-chart crosshair (also enabled on `TradingChart.tsx`).
    - *Why*: Separate chart instances with independent left/right price-scale widths cannot guarantee pixel-identical horizontal alignment when overlays differ across panels; a single multi-pane chart shares one `timeScale`, one unified crosshair, and draggable panel dividers natively.

11. **Automatic OS/Browser Light & Dark Theme (`prefers-color-scheme`)**
    - *Decision*: Remove the static `class="dark"` from `frontend/index.html`, declare `color-scheme: light dark` in `index.html` and `src/index.css`, rely on Tailwind CSS v4's native `@media (prefers-color-scheme: dark)` `dark:` variant across all UI components, and sync canvas/SVG elements (`TradingChart.tsx`, `UnifiedVolatilityChart`, `TopicStreamgraph.tsx`, `HeatmapTab.tsx`) live via `usePrefersDark()` (`src/hooks/useTheme.ts`).
    - *Why*: Matches OS and browser appearance automatically with zero flash of wrong theme on load and live updates when the user toggles system appearance, without needing a manual theme switcher or persisted override state.

12. **S&P 500 Relative Dollar-Volume Flow: Isolated Additive Tables, Market-Cap Denominator & Disbelief Streamgraph**
    - *Decision*: Store S&P 500 constituents and daily bars (seeded since `1995-01-01` with `bars_covered_since` tracking and zero pruning) in isolated `sp500_*` tables (`CREATE TABLE IF NOT EXISTS` + additive `ALTER TABLE` on `sp500_constituents` only); use `shares_outstanding × close_t` via `yfinance.fast_info` (with `market_cap` fallback) as the relative dollar-volume denominator; size/rank Treemap tiles by `|Σ signed_flow_%|` while coloring by price return intensity; render Streamgraph thickness from **gross** MA relative dollar volume with color from volume-weighted MA daily return capped at `stream_max_years` (`3Y` default, `0 = ALL`) and computed via SQLite `LAG` CTE + targeted ticker queries. Extract `SquarifiedTreemap.tsx`, `Streamgraph.tsx`, `CandlestickIchimokuPanel.tsx`, `SegmentedControl.tsx`, `ChartGuideCard.tsx`, `utils/treemap.ts`, and `divergingColor` for DRY reuse across tabs.
    - *Why*: Additive tables guarantee zero risk to live production SQLite data; 1995+ seeding unlocks dot-com crisis through today for Candlestick/Ichimoku (`3M..MAX`) directly from local SQLite; capping the Streamgraph via `stream_max_years` keeps multi-ticker ribbon rendering fast and legible; and separating gross turnover thickness from volume-weighted return color prevents heavy two-way "disbelief" churn from disappearing to zero width.

13. **Multi-Edition Daily Briefings Archive & Conversational-Deferral Guard**
    - *Decision*: Inject `BRIEFING_SYSTEM_PROMPT` instructing models not to ask confirmation in the automated pipeline; validate responses with `validate_briefing_output` and perform corrective multi-turn retries (`generate_web_search_briefing`); treat invalid latest rows as stale in `latest_briefing_created_at` (`news_list.py`); and drop `UNIQUE(briefing_date, model)` from `briefings` (via idempotent count-verified migration in `db.py`) so every scheduled edition is inserted with its own `id` and selectable in `NewsListTab.tsx`.
    - *Why*: Chat/reasoning models (`openai/gpt-5-nano`) occasionally responded with `"Do you want me to go ahead and fetch live news...?"` (`0 sources`), which combined with `ON CONFLICT(briefing_date, model) DO UPDATE` overwrote and erased earlier valid briefings from the same day.

14. **S&P 500 `ORDER BY bar_date ASC` Index Search, Shared Versioned Caches & GZipMiddleware**
    - *Decision*: Change `_load_constituents_and_bars` (`app/services/sp500.py`) from `ORDER BY symbol ASC, bar_date ASC` to `ORDER BY bar_date ASC`; add thread-safe versioned in-memory caches (`_RANKED_CACHE`, `_HISTORY_CACHE`, and span-reusable `_SECTOR_DAILY_CACHE`) cleared by `clear_sp500_caches()` on bar/constituent writes; compute rolling MAs via O(days) prefix sums (`_build_stream_points`); and enable FastAPI `GZipMiddleware(minimum_size=1000)` in `app/main.py`.
    - *Why*: `ORDER BY symbol ASC, bar_date ASC` forced SQLite to scan the entire 3.35M-row primary-key index (`sqlite_autoindex_sp500_daily_bars_1`) instead of using `idx_sp500_daily_bars_date (bar_date, symbol)`, and uncached duplicate ranking + MA window cache-busting + uncompressed multi-MB JSON payloads slowed down S&P 500 Flow tab loads.

15. **Content-Keyed YAML Cache, Pre-Gzipped Payload Cache & Memoized SVG/Treemap Hover Rendering**
    - *Decision*: Cache `yaml.safe_load` results keyed by `(str(path), file_text)` in `app/config.py`; serve pre-serialized and pre-gzipped JSON bytes (`app/services/http_cache.py`) for S&P 500 and News Heatmap/History endpoints keyed on SQLite data versions and config signatures; skip ticker bar queries when `include_tickers=false`; debounce MA slider API calls (150 ms); and memoize SVG `<defs>`/ribbons (`Streamgraph.tsx`, capped at 96 gradient stops & 240 path vertices) and treemap tiles (`SquarifiedTreemap.tsx`) with `requestAnimationFrame`-throttled hover state.
    - *Why*: Eliminates ~20–30 ms of repeated YAML parsing, ~120–360 ms of redundant Pydantic JSON serialization + gzipping on large cached payloads (e.g. 3Y S&P 500 Streamgraph), and browser main-thread lag from re-reconciling thousands of SVG/DOM nodes on every `mousemove` pixel.

16. **Event-Loop SQLite Thread Offload, WAL Pragma Tuning, Startup Cache Warm-Up & Safe `requestJson` Error Parsing**
    - *Decision*: Offload all synchronous SQLite operations inside `sync_sp500_data` and `get_sp500_stock_history` (`app/services/sp500.py`) to `asyncio.to_thread`, replace 3.35M-row `GROUP BY symbol` / `COUNT(DISTINCT symbol)` scans with PK point/offset probes, chunk `upsert_sp500_bars` commits (10k rows/tx), configure `busy_timeout=30000`, `synchronous=NORMAL`, `temp_store=MEMORY`, `cache_size=-32000` in `app/db.py`, schedule non-blocking startup (`main.py`) + post-sync cache warm-ups (`warm_sp500_caches`, `warm_heatmap_caches`), and read `resp.text()` once before `JSON.parse()` in `frontend/src/api/client.ts`.
    - *Why*: Synchronous SQLite scans/writes inside `async def` background syncs blocked uvicorn's asyncio event loop and stalled all API routes on VPS deployments (triggering proxy 502/504 HTML pages whose `.json()` -> `.text()` fallback threw `Response: body stream already read`).

17. **Runtime-Configured GA4 / GTM & Strict Opt-In GDPR Cookie Consent**
   - *Decision*: Configure Google Analytics 4 / Google Tag / Google Tag Manager (`enabled`, `ga_measurement_id` validated against `^(?:G|GT|GTM)-[A-Za-z0-9]{4,20}$`) at runtime via `config/analytics.yaml` (with fallback to `GA_MEASUREMENT_ID` in `.env`) served over `GET /api/analytics/config`, paired with `CookieConsentBanner.tsx` and `utils/analytics.ts`. Delay loading `gtm.js` (for `GTM-*`) or `gtag/js` (for `G-*`/`GT-*`) until explicit **Accept** (`nashboard_cookie_consent` in `localStorage`), push native `Arguments` to `window.dataLayer`, emit explicit SPA tab `page_view` events (`send_page_view: false` on `G-*`/`GT-*` config; `gtm.js` handles the initial load for `GTM-*`), keep ad signals denied, and support full consent revocation from the footer (**Cookie settings**), which sets `window['ga-disable-<ID>'] = true`, sends Consent Mode `update` (`analytics_storage: "denied"`), removes the injected script tag, and expires `_ga` / `_ga_*` / `_gid` / `_gat*` cookies.
   - *Why*: Prebuilt GHCR production images must support enabling/configuring GA4 via bind-mounted YAML or `.env` without rebuilding the frontend bundle, while GDPR compliance requires zero tracking scripts or analytics cookies before affirmative consent and easy revocation afterward.

18. **Broad Orthogonal Global Briefing Prompt, `10/100` Web Search Budget & Ordered-List Attribute Forwarding**
    - *Decision*: Replace `prompts/news.prompt` with a 100% global, MECE 5-section briefing prompt (`Geopolitics, Policy & Infrastructure`, `Markets, Macro & Supply Chains`, `Science, Technology & Security`, `Overlooked, Unusual & Non-Obvious Developments`, `Actionable Global Calendar`) with zero local news, strict zero-redundancy single placement, signal-over-publication-volume anti-churn rules, dry neutral wire-editor tone (removing "Good news today" and reassuring sign-offs), and mandatory 8–10 distinct orthogonal web searches; mirror the multi-query directive in `BRIEFING_SYSTEM_PROMPT`; expand OpenRouter `openrouter:web_search` defaults (`config/news.yaml`, `.env.example`, `config.py`, `openrouter.py`) from `5/40` to `10/100` with a `240s` request timeout; and forward `start`/`reversed`/`type` on `ol` and `value` on `li` (without leaking `node`) in `NewsListTab.tsx`.
    - *Why*: Generic briefing prompts caused the model to run 1–2 headline-roundup queries producing repetitive mainstream churn (Ukraine/G20) and local filler while missing underreported high-signal developments; custom `react-markdown` `ol`/`li` wrappers previously dropped HTML `start`/`value` attributes, resetting split ordered lists to `1.`.

19. **Conspiratorial Tab: Weekly Two-Stage Cross-Check, Exact 100% Renormalization & Deterministic Streamgraph Colors**
    - *Decision*: Implement Tab 6 (**Conspiratorial**) with isolated additive SQLite tables (`conspiracy_editions`, `conspiracy_theories`, `conspiracy_theory_scores`), weekly weekday-anchored APScheduler support (`refresh_hours == 168` + `schedule_day_of_week`), Stage 1 OpenRouter `web_search` synthesis (`CONSPIRACY_SYSTEM_PROMPT`), and Stage 2 structured JSON cross-check (`evaluate_conspiracy_theories`, `"reasoning": {"enabled": False}`, `max_tokens: 8192`). Python deterministically caps theories at `max_tracked_theories` (default `5`), renormalizes `likelihood_pct` to exact `100.0`, computes `delta_pct` and `verdict`, and preserves Stage-1 dossiers via `_build_fallback_crosscheck` if Stage 2 fails. Add optional `color?: string` on `StreamgraphSeries` so `insideOutOrder` reordering never decouples ribbon colors from scoreboard card dots.
    - *Why*: LLM arithmetic frequently drifts from 100% or invents inconsistent deltas/verdicts, while `insideOutOrder` previously assigned colors by post-sort index. Isolating the new weekly feature in additive tables keeps existing production briefings, heatmaps, and market history completely untouched.
