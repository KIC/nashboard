# Operations, Configuration & Deployment

## Bind-Mounted Configuration Files (`./config:/app/config:ro`)

Both YAML configs are read fresh from disk by `app/config.py` — host edits take effect immediately without rebuilding the container (restart only if changing `refresh_hours` / `schedule_reference_time` / `schedule_timezone` for already-registered APScheduler triggers).

### `config/news.yaml`
| Field | Default | Purpose |
| :--- | :--- | :--- |
| `model` | `nvidia/nemotron-3.5-super-vl:free` | Pinned OpenRouter model for daily briefings |
| `refresh_hours` | `6` | Cadence in hours (`0` disables scheduler) |
| `lookback_days` | `1` | Prompt `[DATE] = t - lookback_days`, `[TODAY] = t` |
| `schedule_reference_time` | `"06:00"` | Wall-clock anchor `"HH:MM"` |
| `schedule_timezone` | `UTC` | IANA timezone for slots & edition date rollover |
| `web_search_max_results` | `5` | OpenRouter `web_search` results per search query |
| `web_search_max_total_results` | `40` | Max total search results per briefing run |

### `config/heatmap.yaml`
| Field | Default | Purpose |
| :--- | :--- | :--- |
| `model` | `nvidia/nemotron-3.5-super-vl:free` | Pinned OpenRouter model (no cross-model fallback) |
| `refresh_hours` | `6` | Cadence in hours (`0` disables scheduler) |
| `schedule_reference_time` | `"06:00"` | Wall-clock anchor `"HH:MM"` |
| `schedule_timezone` | `UTC` | IANA timezone for recurring slots |
| `max_article_age_hours` | `36` | Rejects RSS items older than 36h, undated, or >2h future |

## Environment Variables (`.env`)
See `.env.example` for template keys (never commit or inspect `.env` in logs):
- `OR_API_KEY` — OpenRouter API key (enables schedulers & `web_search`).
- `ADMIN_API_TOKEN` — Optional secret enabling `X-Admin-Token` access to `POST /api/news/generate` and `POST /api/heatmap/collect` (when empty, both endpoints return `403`).
- `DB_PATH`, `NEWS_PROMPT_PATH`, `NEWS_CONFIG_PATH`, `HEATMAP_CONFIG_PATH`, `STATIC_DIR`, `INDEX_CACHE_TTL_SECONDS`.

## Persistence & Backups (`./data:/app/data`)
- `./data/nashboard.db` (+ `-wal` / `-shm`) is bind-mounted on the host. Back up safely using SQLite's online backup (`sqlite3 data/nashboard.db ".backup 'backup.db'"`).

## Docker & Production CI/CD
- **Local build & run**: `docker compose up --build -d` (listens on `8000`).
- **Production prebuilt run**: `docker compose -f docker-compose.prod.yml pull && docker compose -f docker-compose.prod.yml up -d` (pulls `ghcr.io/kic/nashboard:latest`, supports `PORT` & `NASHBOARD_IMAGE` overrides, includes Python stdlib `urllib.request` healthcheck).
- **GitHub Actions (`.github/workflows/docker-publish.yml`)**:
  - Runs backend (`uv run ruff check app tests`, `pytest -v`) and frontend (`pnpm exec tsc --noEmit`, `pnpm build`), then builds & pushes `linux/amd64` to `ghcr.io/kic/nashboard` on pushes to `main`/`master` or `v*` tags.
  - First push note: verify GHCR package visibility is set to **Public** so production `pull` requires no token.
