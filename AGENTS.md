# The Nashboard — Project Instructions & Memory

**The Nashboard** (`KIC/nashboard`) is a public-safe, Dockerized news & market aggregation dashboard with 7 tabs:
1. **Daily Briefing** — Scheduled international briefing (`openrouter:web_search`, `prompts/news.prompt`, `config/news.yaml`).
2. **News Heatmap** — Scheduled RSS story clustering & sentiment disagreement Treemap + SVG Streamgraph (`config/heatmap.yaml`).
3. **S&P 500 Flow** — Scheduled S&P 500 Finviz-style Treemap + Streamgraph sized by relative dollar volume vs market cap (`config/sp500.yaml`).
4. **Indices** — 18 Yahoo Finance world indices + YAML-configurable Ratios (`config/ratios.yaml`) with TradingView `lightweight-charts` v5 candlesticks, custom Ichimoku Kumo cloud, and up-bar percentile markers.
5. **Volatility** — Rolling SPY-return vs ΔVIX Pearson correlation + historical CBOE VX futures (`M2 - M1`) Contango/Backwardation charts.
6. **Model Portfolio** — Stage 13 `RSP` / `GLD` / `TLT` / `XLE` (Cash-only fallback) / `Cash` macro-factor + `Pair126_0.10+CPI3Acc` gated Top-2 + `0.75×` DSV floor + `PE_50` + trailing `-10%` stop + DD-brake hysteresis (`-12.76% / -8.70%`) portfolio running daily pure-NumPy inference from frozen quarterly `model_portfolio_weights.npz` with all results cached in SQLite.
7. **Conspiratorial** — Weekly OSINT sci-fi worldbuilding macro-synthesis & top-5 competing theories cross-check Streamgraph (`prompts/conspiracy.prompt`, `config/conspiracy.yaml`).

## Non-Negotiable Rules & Constraints
- **Secrets**: NEVER print, log, commit, or edit `.env` (`OR_API_KEY`). Use `.env.example` for documentation.
- **User-owned prompt**: NEVER edit `prompts/news.prompt` (or `main.prompt`) unless the user explicitly asks.
- **Toolchains**: Always use `uv` for Python (`backend/`) and `pnpm` (`12.24.0`) for JS/TS (`frontend/`).
- **Public lockdown**: `POST /api/news/generate`, `POST /api/conspiracy/generate`, `POST /api/heatmap/collect`, `POST /api/sp500/sync`, and `POST /api/model-portfolio/refresh` must remain gated by `require_admin_token` (`403` publicly unless `ADMIN_API_TOKEN` matches `X-Admin-Token`). Do NOT expose manual generate/sync buttons or model selectors in the UI.
- **Docker deployment**: Always rebuild and restart the local Docker deployment (`docker compose up --build -d`) after code or configuration changes and verify the running container is healthy.
- **Docker builder compatibility**: Keep `Dockerfile` free of BuildKit-only syntax (`--mount=type=cache`, etc.) so classic `docker compose up --build` works locally while CI uses Buildx.
- **Market ticker security**: Keep `GET /api/indices/{symbol}/history` restricted to `INDEX_MAP`, `GET /api/indices/ratios/{ratio_id}/history` restricted to `config/ratios.yaml`, `GET /api/sp500/stock/{symbol}` restricted to `sp500_constituents`, and `GET /api/sp500/sector/{sector}/history` restricted to `config/sp500.yaml` `sector_etfs` (`404` otherwise).

## Verification Commands
```bash
# Backend lint + tests
cd backend && uv run ruff check app tests && uv run pytest -v

# Frontend typecheck + production bundle
cd frontend && pnpm exec tsc --noEmit && pnpm build

# Local Docker rebuild & start
docker compose up --build -d
```

## Hierarchical Memory Map
Directory-scoped agent rules load automatically via `AGENTS.md`, `backend/AGENTS.md`, and `frontend/AGENTS.md`. Read the relevant `memory/` documents on demand before modifying that area:
- [memory/README.md](memory/README.md) — Index and update rules for this knowledge base.
- [memory/architecture.md](memory/architecture.md) — Directory layout, API surface, and SQLite schema.
- [memory/decisions.md](memory/decisions.md) — Architectural decision log (model pinning, clustering, RSS freshness, classic Docker, etc.).
- [memory/operations.md](memory/operations.md) — YAML configs, bind mounts, backups, scheduler mechanics, local/prod Compose, and GHCR CI/CD.
- [memory/domains/news-briefing.md](memory/domains/news-briefing.md) — Tab 1 (**Daily Briefing**) pipeline, `[DATE]` / `[TODAY]` lookback, and April 1st exclusion rules.
- [memory/domains/heatmap.md](memory/domains/heatmap.md) — Tab 2 (**News Heatmap**) RSS outlets, two-pass clustering, Treemap & Streamgraph specs.
- [memory/domains/sp500-flow.md](memory/domains/sp500-flow.md) — Tab 3 (**S&P 500 Flow**) constituent/bar sync, relative $-volume flow math, Treemap & Streamgraph specs.
- [memory/domains/markets-volatility.md](memory/domains/markets-volatility.md) — Tabs 4 & 5 (**Indices** & **Volatility**) incremental SQLite bar store and CBOE VX futures sync.
- [memory/domains/model-portfolio.md](memory/domains/model-portfolio.md) — Tab 6 (**Model Portfolio**) `RSP + PE_50 + Trail10%` bundle export, live DB staleness checks, and production roadmap.
- [memory/domains/conspiracy.md](memory/domains/conspiracy.md) — Tab 7 (**Conspiratorial**) weekly OSINT synthesis, top-5 cross-check & competing theories Streamgraph.

## Memory Maintenance Protocol (Mandatory)
Every session MUST keep this git-tracked memory accurate before finishing a task:
- New or changed endpoints / SQLite tables / top-level layout → update `memory/architecture.md`.
- Changed YAML config fields, Compose files, workflows, or scheduler rules → update `memory/operations.md`.
- Domain logic changes → update the matching file in `memory/domains/`.
- Non-obvious architectural trade-offs or bug-fix invariants → add an entry to `memory/decisions.md`.
- Keep root `AGENTS.md` concise (< 6 KB) so it remains fast and never exceeds the workspace rules budget.
