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

> **Bind mounts (prompt, heatmap config & database):**
> - `prompts/news.prompt` (`./prompts:/app/prompts:ro`) — prompt edits apply immediately on **Refresh** without restarting Docker.
> - `config/heatmap.json` (`./config:/app/config:ro`) — pins the Heatmap scoring model, refresh cadence, and max RSS age so longitudinal sentiment history stays consistent.
> - `./data/nashboard.db` (`./data:/app/data`) — SQLite database stored on your host for easy backups.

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
