# The Nashboard

**The Nashboard** is a public-safe, Dockerized news aggregation and market intelligence dashboard featuring 5 interactive tabs, scheduled OpenRouter news pipelines, incremental SQLite market persistence, and TradingView-style charting.

---

## Features

### 1. Daily Briefing
- Scheduled international news briefings powered by OpenRouter `web_search` and `prompts/news.prompt` (`[DATE]` / `[TODAY]` lookback window, defaulting to `t-1` through `t`).
- Pinned single model and wall-clock cadence via `config/news.yaml`.
- Multi-edition archive preserving same-day briefings alongside clickable source citations.

### 2. News Heatmap
- Scheduled RSS collection across 36 configurable global news and FX outlets (`config/heatmap.yaml`) organized into YAML-driven regions (`USA`, `Europe`, `Asia`, `Rest`, `FX`).
- Two-pass single-model LLM topic discovery and headline sentiment scoring.
- **Squarified Treemap & Matrix Table**: Tile size reflects outlet coverage; diverging red → slate → green sentiment coloring fades horizontally from red to green when outlets disagree, with hover stats and a Source Inspector drawer.
- **Historic Evolution Streamgraph**: Moving-average SVG streamgraph (`By Topics` / `By Regions`, `1d–30d` window) tracking topic volume and sentiment over time.

### 3. S&P 500 Flow
- Scheduled S&P 500 relative dollar-volume flow tracker (`config/sp500.yaml`), with daily OHLCV bars backfilled to `1995-01-01`.
- **Finviz-style Treemap & Table**: Sized by net signed relative dollar-volume flow and colored by cumulative price return, with `⚡` markers highlighting flow-vs-price divergence.
- **Flow Streamgraph & Drill-Down Charts**: Rolling moving-average Flow Streamgraph (`By Stocks` / `By Sectors`) with click-through Candlestick + Ichimoku + Up-Bar Percentile charts for individual stocks and Select Sector SPDR ETFs (`XLC`–`XLU`).
- **GICS Sector Rotation Predictor**: Walk-forward out-of-sample `PLS(2) + Ridge(α=50)` ensemble across `1m` / `3m` / `6m` / `1y` horizons (see [research/sp500_flow/REPORT.md](research/sp500_flow/REPORT.md)).

### 4. Indices
- 18 Yahoo Finance world indices across Americas, Europe, and Asia-Pacific plus YAML-configurable synthetic **Ratios** (`config/ratios.yaml`, e.g., `GDX/GLD`, `SPY/GLD`, `LBR=F/GLD`, `GLD/SLV`).
- Powered by TradingView `lightweight-charts` v5 candlesticks, a custom Ichimoku Kumo cloud renderer, and interactive biggest up-bar percentile markers (`close-to-close` / `open-to-close`) with a clickable date jump table.

### 5. Volatility
- Unified 3-pane `lightweight-charts` v5 view with synchronized crosshair and 5 KPI cards:
  - **Rolling Correlation**: Pearson correlation between daily `SPY %` return and `ΔVIX` (`5–252D` window, with optional overlays).
  - **VIX Term Structure**: Contango/Backwardation from historical CBOE VX Futures (`M2 − M1`, with `VIX3M − VIX` toggle, `%`/`Pts` spread, and live `Spot VIX` + `M1–M6` forward curve strip).
  - **VVIX**: Volatility of VIX (`^VVIX`) anchored at `100`.

---

## Tech Stack & Security Model

- **Backend**: Python 3.12 (`uv`), FastAPI, SQLite (WAL mode) with incremental market bar & CBOE VX futures persistence, APScheduler (wall-clock anchored slots + startup catch-up), `yfinance`, `httpx`, and `numpy`.
- **Frontend**: React, TypeScript (`pnpm` `12.24.0`), Vite, Tailwind CSS, TradingView `lightweight-charts` v5, responsive 5-tab navigation, automatic light/dark system theme, and optional GDPR opt-in analytics + Impressum/Privacy modal.
- **Public-safe scheduled mode**: News Briefing, News Heatmap, and S&P 500 syncs run on server schedules (market and S&P 500 syncs run even when `OR_API_KEY` is unset). Manual trigger endpoints (`POST /api/news/generate`, `POST /api/heatmap/collect`, `POST /api/sp500/sync`) return `403` publicly unless `ADMIN_API_TOKEN` is set in `.env` and sent via the `X-Admin-Token` header. Market history endpoints are strictly whitelisted to configured indices, ratios, S&P 500 constituents, and sector ETFs.

---

## Running with Docker (Recommended)

Copy [`.env.example`](.env.example) to `.env` and set `OR_API_KEY` (optional if you only use the market tabs; required for the News Briefing and News Heatmap LLM pipelines):

```bash
cp .env.example .env
docker compose up --build -d
```

Open `http://localhost:8000`.

---

## Configuration & Bind Mounts

YAML configs are read fresh from disk by the backend—most edits take effect immediately without rebuilding the container (restart the container if you change APScheduler `refresh_hours`, `schedule_reference_time`, or `schedule_timezone`).

| Host Path | Container Mount | Purpose |
| :--- | :--- | :--- |
| `prompts/news.prompt` | `./prompts:/app/prompts:ro` | Daily briefing prompt template (`[DATE]`, `[TODAY]`). |
| `config/news.yaml` | `./config:/app/config:ro` | Pinned briefing model, refresh cadence, `lookback_days`, wall-clock reference time/timezone, and OpenRouter `web_search` budget. |
| `config/heatmap.yaml` | `./config:/app/config:ro` | Pinned scoring model, cadence, max RSS age/item caps, `history_max_topics`, and 36 customizable RSS outlets & regions. |
| `config/sp500.yaml` | `./config:/app/config:ro` | S&P 500 sync cadence, `stream_max_years`, `history_max_tickers`, metadata refresh hours, color saturation, and 11 GICS-to-SPDR ETF mappings. |
| `config/ratios.yaml` | `./config:/app/config:ro` | Synthetic market ratios (`symbolA/symbolB`) displayed on the **Indices** tab. |
| `config/analytics.yaml` | `./config:/app/config:ro` | *(Gitignored — copy from `config/analytics.sample.yaml`)* Opt-in cookie consent banner and GA4 / Google Tag / GTM ID (`G-`, `GT-`, or `GTM-`, falling back to `GA_MEASUREMENT_ID` in `.env`). |
| `config/legal.yaml` | `./config:/app/config:ro` | *(Gitignored — copy from `config/legal.sample.yaml`)* Optional Impressum & Privacy Policy modal (`enabled`, `operator_name`, `location`, `contact_email`). |
| `./data/nashboard.db` | `./data:/app/data` | SQLite database (WAL mode) persisted on the host. |

To create a consistent online backup of the SQLite database while the container is running:

```bash
sqlite3 data/nashboard.db ".backup 'backup.db'"
```

---

## Production Deployment (Prebuilt GHCR Image)

### CI/CD
- [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs backend lint/tests and frontend typecheck/build on open pull requests.
- [`.github/workflows/docker-publish.yml`](.github/workflows/docker-publish.yml) runs on pushes to `master`, executes the same checks, and publishes a `linux/amd64` image to `ghcr.io/kic/nashboard` (`latest`, `master`, and `sha-...` tags).

### Running in Production
Ensure `.env`, `prompts/`, `config/`, `./data`, and the external `public` Docker network exist on the host (`docker network create public` if needed), then pull and start the prebuilt image:

```bash
docker compose -f docker-compose.prod.yml pull
docker compose -f docker-compose.prod.yml up -d
```

- **Overrides** (via shell environment or `.env`):
  - `PORT` (default `8000`) — host port bound to `127.0.0.1` for reverse proxying.
  - `NASHBOARD_IMAGE` (default `ghcr.io/kic/nashboard:latest`) — pin a specific image tag.
- **Healthcheck**: `docker-compose.prod.yml` polls `http://127.0.0.1:8000/api/health` every 30s.
- **First GHCR push note**: If GitHub creates the package with private visibility by default, open **Packages → nashboard → Package settings → Change visibility → Public** once so `docker compose -f docker-compose.prod.yml pull` works unauthenticated.

---

## Local Development & Verification

### Dev Servers
Backend:
```bash
cd backend
uv sync
uv run uvicorn app.main:app --reload --port 8000
```

Frontend:
```bash
cd frontend
pnpm install
pnpm dev
```

### Verification Commands
```bash
# Backend lint + tests
cd backend && uv run ruff check app tests && uv run pytest -v

# Frontend typecheck + production bundle
cd frontend && pnpm exec tsc --noEmit && pnpm build
```
