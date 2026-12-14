# The Nashboard

The nashboard is a news aggregation for personal use. Connect to openrouter with an API key
provided in a .env file.

## The app has 3 tabs:

**News as List**
replace the `[DATE]` placeholder in the `news.prompt` and collect the news as instructed by
enableling openrouters web search tool: https://openrouter.ai/docs/guides/features/server-tools/web-search

**Heatmap**
Make a heatmap of all major news front-page topic per region like: USA, Europe, Asia, rest.
Major outlets are: https://en.wikipedia.org/wiki/List_of_world_news_channels
Kepp a history of those topics and heatmaps such that we can plot some graph how the
headlines change over time. Also add a way to show where the source of the news and the
sentiment as heatmap color. show where newsoutlets disagree in sentiment, this could be done
by fading color from green (all positive) to red (all negative). The time frame for the
heatmap should be a parameter teh user can manipulate. As well as the historic view, think
of a moving average where the window length is a paramter and we can see how news and
sentiment ovolved over time of aggregated windows.

**Indices**
Plot the major stock market indices like these: https://finance.yahoo.com/markets/world-indices/
Use a candlestick plot with some interactivity maybe plotly or something that looks like
tradingview, i am sure meanwhile there are some clones out there. Then add a pane where i
can control a percentile. This percentile is then used to find the biggest up bars of that
percentile. Those days should then be plotted/marked on the chart. I also want to plot an
ichimoku indicator.


## Stack
Make the app deployment in docker

## Running Locally & with Docker

Implemented with a **Python (`uv` + FastAPI + SQLite + `yfinance`)** backend and **React / TypeScript (`pnpm` + Vite + Tailwind + TradingView `lightweight-charts` v5)** frontend.

### Docker (Recommended)
Ensure `.env` contains `OR_API_KEY=...` (see `.env.example`), then run:
```bash
docker compose up --build -d
```
Open http://localhost:8000.

> **Bind mounts (prompt, configs & database):**
> - `prompts/news.prompt` (`./prompts:/app/prompts:ro`) — daily briefing prompt template.
> - `config/news.yaml` (`./config:/app/config:ro`) — YAML config pinning the daily briefing model, 6h refresh cadence, `lookback_days` (`1` for `>= t-1`), reference time (`schedule_reference_time` / `schedule_timezone`), and web-search budget.
> - `config/heatmap.yaml` (`./config:/app/config:ro`) — YAML config pinning the Heatmap scoring model, refresh cadence, reference time (`schedule_reference_time` / `schedule_timezone`), and max RSS age so longitudinal sentiment history stays consistent.
> - `config/ratios.yaml` (`./config:/app/config:ro`) — YAML config defining synthetic market ratios (`symbolA/symbolB`) displayed in the **Ratios** box on the **Indices** tab.
> - `config/analytics.yaml` (`./config:/app/config:ro`, gitignored — copy from `config/analytics.sample.yaml`) — YAML config enabling the cookie consent banner and Google Analytics 4 / Tag Manager ID (`G-`, `GT-`, or `GTM-`, falling back to `GA_MEASUREMENT_ID` in `.env`).
> - `config/legal.yaml` (`./config:/app/config:ro`, gitignored — copy from `config/legal.sample.yaml`) — YAML config for the brief Impressum & Privacy Policy modal (`enabled`, `operator_name`, `location`, `contact_email`).
> - `./data/nashboard.db` (`./data:/app/data`) — SQLite database stored on your host for easy backups.
>
> **Public-safe scheduled mode:** Both **News as List** and **Heatmap** run exclusively on their server schedules. Manual generation endpoints (`POST /api/news/generate`, `POST /api/heatmap/collect`) return `403` publicly unless `ADMIN_API_TOKEN` is set in `.env` and passed in the `X-Admin-Token` header.

### Production (Prebuilt GHCR Image)
Pushes to `master`/`main` or `v*` tags trigger [.github/workflows/docker-publish.yml](.github/workflows/docker-publish.yml), which runs backend and frontend checks and publishes `ghcr.io/kic/nashboard:latest` (plus branch, `sha-...`, and semver tags).

On a production host with `.env` (`OR_API_KEY=...`), `prompts/`, `config/`, and `./data`, pull and start the prebuilt image without building locally:
```bash
docker compose -f docker-compose.prod.yml pull
docker compose -f docker-compose.prod.yml up -d
```

Optional overrides (via shell environment or `.env`):
- `PORT` (default `8000`) — host port mapped to container port `8000`
- `NASHBOARD_IMAGE` (default `ghcr.io/kic/nashboard:latest`) — pin a specific version tag such as `ghcr.io/kic/nashboard:v1.0.0`

> **First GHCR push note:** If GitHub creates the new package with private visibility by default, open **Packages → nashboard → Package settings → Change visibility → Public** once so `docker compose -f docker-compose.prod.yml pull` works unauthenticated.

### Local Development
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
