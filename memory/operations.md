# Operations, Configuration & Deployment

## Bind-Mounted Configuration Files (`./config:/app/config:ro`)

YAML configs are read fresh from disk by `app/config.py` — host edits take effect immediately without rebuilding the container (restart only if changing `refresh_hours` / `schedule_reference_time` / `schedule_timezone` for already-registered APScheduler triggers).

### `config/news.yaml`
| Field | Default | Purpose |
| :--- | :--- | :--- |
| `model` | `nvidia/nemotron-3.5-super-vl:free` | Pinned OpenRouter model for daily briefings |
| `refresh_hours` | `6` | Cadence in hours (`0` disables scheduler) |
| `lookback_days` | `1` | Prompt `[DATE] = t - lookback_days`, `[TODAY] = t` |
| `schedule_reference_time` | `"06:00"` | Wall-clock anchor `"HH:MM"` |
| `schedule_timezone` | `UTC` | IANA timezone for slots & edition date rollover |
| `web_search_max_results` | `10` | OpenRouter `web_search` results per search query |
| `web_search_max_total_results` | `100` | Max total search results per briefing run |

### `config/conspiracy.yaml`
| Field | Default | Purpose |
| :--- | :--- | :--- |
| `model` | `nvidia/nemotron-3.5-super-vl:free` | Pinned OpenRouter model for weekly OSINT macro-synthesis & theory cross-check |
| `refresh_hours` | `168` | Cadence in hours (`168` = weekly; `0` disables scheduler) |
| `lookback_days` | `3` | Prompt `[DATE] = t - lookback_days`, `[TODAY] = t` (~72h window) |
| `schedule_day_of_week` | `sun` | Weekday anchoring weekly runs (`mon`..`sun`) |
| `schedule_reference_time` | `"08:00"` | Wall-clock anchor `"HH:MM"` |
| `schedule_timezone` | `UTC` | IANA timezone for weekly schedule & edition date rollover |
| `max_tracked_theories` | `5` | Maximum competing theories carried forward and cross-checked each week |
| `web_search_max_results` | `10` | OpenRouter `web_search` results per search query |
| `web_search_max_total_results` | `60` | Max total search results per weekly dossier run |

### `config/heatmap.yaml`
| Field | Default | Purpose |
| :--- | :--- | :--- |
| `model` | `nvidia/nemotron-3.5-super-vl:free` | Pinned OpenRouter model (no cross-model fallback) |
| `refresh_hours` | `6` | Cadence in hours (`0` disables scheduler) |
| `schedule_reference_time` | `"06:00"` | Wall-clock anchor `"HH:MM"` |
| `schedule_timezone` | `UTC` | IANA timezone for recurring slots |
| `max_article_age_hours` | `36` | Rejects RSS items older than 36h, undated, or >2h future |
| `max_items_per_outlet` | `8` | Max fresh RSS entries collected per outlet per snapshot (`>= 1`) |
| `max_headlines_per_run` | `90` | Max unscored headlines sent to LLM per snapshot (`0` = unlimited) |
| `history_max_topics` | `8` | Max top topics in Historic Evolution timeseries (`0` = unlimited) |
| `outlets` | `DEFAULT_OUTLETS` (22) | List of RSS feeds (`name`, `region` — any YAML-driven group such as `USA`, `Europe`, `Asia`, `Rest`, `FX`, `rss_url`, optional `id`, `country`, `homepage_url`, `enabled`, `url_contains`) |

### `config/ratios.yaml`
Configurable watchlist ratios (`ratios:` list) for the **Ratios** box on the **Indices** tab. Accepts mapping entries (`numerator`, `denominator`, optional `name`, `description`, `id`), `expression: "A/B"` mappings, or bare `"A/B"` strings. Pre-configured defaults: `GDX/GLD`, `SPY/GLD`, `LBR=F/GLD`, `GLD/SLV`.

### `config/sp500.yaml`
| Field | Default | Purpose |
| :--- | :--- | :--- |
| `refresh_hours` | `4` | Cadence in hours between scheduled S&P 500 bar syncs (`0` disables) |
| `schedule_reference_time` | `"21:30"` | Wall-clock anchor `"HH:MM"` |
| `schedule_timezone` | `UTC` | IANA timezone for recurring sync slots |
| `stream_max_years` | `3` | Max years shown in Flow Streamgraph & rightmost button label (`3Y`; `0` = `ALL` since `1995-01-01`) |
| `history_max_tickers` | `12` | Max top-ranked tickers plotted in Flow Streamgraph (`0` = up to 25) |
| `metadata_refresh_hours` | `24` | Constituent roster & `fast_info` market-cap/shares refresh cadence |
| `color_saturation_pct` | `3.0` | Daily return (%) at which green/red color intensity reaches 100% |
| `sector_etfs` | 11 GICS → SPDR | Mapping from GICS sector name to Select Sector SPDR ETF (`XLC`, `XLY`, `XLP`, `XLE`, `XLF`, `XLV`, `XLI`, `XLK`, `XLB`, `XLRE`, `XLU`) |

### `config/analytics.yaml` *(gitignored; copy from `config/analytics.sample.yaml`)*
| Field | Default | Purpose |
| :--- | :--- | :--- |
| `enabled` | `true` | Master switch for the GDPR cookie consent banner and Google Analytics / Tag Manager |
| `ga_measurement_id` | `""` | GA4 (`G-...`), Google Tag (`GT-...`), or GTM (`GTM-...`) ID; falls back to `GA_MEASUREMENT_ID` in `.env` when empty |

### `config/legal.yaml` *(gitignored; copy from `config/legal.sample.yaml`)*
| Field | Default | Purpose |
| :--- | :--- | :--- |
| `enabled` | `true` | Show the `Impressum` & `Privacy` modal links in the footer and cookie banner |
| `operator_name` | `""` | Optional operator name shown in the Impressum |
| `location` | `Switzerland` | Brief location shown in the Impressum & Privacy notice |
| `contact_email` | `""` | Optional contact email shown in the Impressum & Privacy notice |

## Environment Variables (`.env`)
See `.env.example` for template keys (never commit or inspect `.env` in logs):
- `OR_API_KEY` — OpenRouter API key (enables schedulers & `web_search`).
- `ADMIN_API_TOKEN` — Optional secret enabling `X-Admin-Token` access to `POST /api/news/generate`, `POST /api/conspiracy/generate`, `POST /api/heatmap/collect`, and `POST /api/sp500/sync` (when empty, all four endpoints return `403`).
- `DB_PATH`, `NEWS_PROMPT_PATH`, `NEWS_CONFIG_PATH`, `CONSPIRACY_PROMPT_PATH`, `CONSPIRACY_CONFIG_PATH`, `HEATMAP_CONFIG_PATH`, `RATIOS_CONFIG_PATH`, `SP500_CONFIG_PATH`, `ANALYTICS_CONFIG_PATH`, `LEGAL_CONFIG_PATH`, `GA_MEASUREMENT_ID`, `STATIC_DIR`, `INDEX_CACHE_TTL_SECONDS`.

## Persistence & Backups (`./data:/app/data`)
- `./data/nashboard.db` (+ `-wal` / `-shm`) is bind-mounted on the host. Back up safely using SQLite's online backup (`sqlite3 data/nashboard.db ".backup 'backup.db'"`).
- `backupdb.sh` creates an integrity-checked `VACUUM INTO` snapshot (retaining 10 local copies), compresses (`zstd` preferred, `gzip` fallback), encrypts (`age` public key via `DB_BACKUP_AGE_RECIPIENT` preferred, or `openssl` AES-256-CBC PBKDF2 via `DB_BACKUP_PASSPHRASE`), verifies `gh` is installed, and overwrites a single release asset (`GH_BACKUP_TAG`, default `db-backup-latest`) via `gh release upload --clobber` using `GH_TOKEN` from `.env` (no SSH key needed).

## Docker & Production CI/CD
- **Local build & run**: `docker compose up --build -d` (listens on `8000`).
- **Production prebuilt run**: `docker compose -f docker-compose.prod.yml pull && docker compose -f docker-compose.prod.yml up -d` (pulls `ghcr.io/kic/nashboard:latest`, supports `PORT` & `NASHBOARD_IMAGE` overrides, includes Python stdlib `urllib.request` healthcheck).
- **GitHub Actions**:
  - `.github/workflows/ci.yml`: Runs backend (`uv run ruff check app tests`, `pytest -v`) and frontend (`pnpm exec tsc --noEmit`, `pnpm build`) on every open `pull_request` to verify mergeability.
  - `.github/workflows/docker-publish.yml`: Triggers **only** on `push` / merge to `master`; runs `check` and then builds & pushes `linux/amd64` to `ghcr.io/kic/nashboard` (no PR or non-`master` image pushes).
  - `.github/workflows/retrain-model-portfolio.yml`: Runs weekly Saturday (`0 6 * * 6` UTC, `timeout-minutes: 180`) with a `>= 63` weekday cadence guard (or manual `workflow_dispatch` with optional `force` override); downloads & decrypts `db-backup-latest` (`nashboard_latest.db.zst.age`) using `DB_BACKUP_AGE_IDENTITY`, installs CPU-only PyTorch via `research/macro_factor_alloc/uv.lock`, runs `fetch_data.py --refresh` → `load_db.py` → `features.py` → `retrain_production.py` → `export_model_portfolio.py` → `export_model_weights.py` → `validate_bundle.py`, verifies backend `ruff` + `pytest`, deletes decrypted DB/keys defensively, and opens a review PR (`bot/model-portfolio-retrain` via `peter-evans/create-pull-request@v7`) updating `backend/app/assets/model_portfolio_weights.npz`, `backend/app/assets/model_portfolio_oos_preds.csv.gz`, and `backend/app/assets/kalman_oos_history.csv.gz`. Merging the PR triggers `ci.yml` + `docker-publish.yml`.
  - First push note: verify GHCR package visibility is set to **Public** so production `pull` requires no token.
- **Background Market Sync (`app/main.py`, `sync_market_history`, `sync_sp500_data`, `sync_model_portfolio_daily`)**:
  - `AsyncIOScheduler` runs unconditionally (even when `OR_API_KEY` is unset) to incrementally sync the 18 World Indices, configured Ratio component tickers, `SPY`, `^VIX`, `^VIX3M`, and CBOE VX futures every 4h (plus a 10s startup catch-up outside `pytest`), syncs S&P 500 constituents + daily bars on `config/sp500.yaml`'s wall-clock schedule (plus a 20s startup catch-up when stale outside `pytest`), and runs pure-NumPy Model Portfolio inference twice daily (`02:00` / `14:00 UTC`, `refresh_hours=12`, plus 15–30s startup catch-up when stale or missing monitor/features outside `pytest`), healing multi-day downtime gaps and late CBOE/DIX/FRED publishes automatically.
