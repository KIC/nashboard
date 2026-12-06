# The Nashboard — Project Instructions & Memory

**The Nashboard** (`KIC/nashboard`) is a public-safe, Dockerized news & market aggregation dashboard with 4 tabs:
1. **News as List** — Scheduled international briefing (`openrouter:web_search`, `prompts/news.prompt`, `config/news.yaml`).
2. **Heatmap** — Scheduled 22-outlet RSS story clustering & sentiment disagreement Treemap + SVG Streamgraph (`config/heatmap.yaml`).
3. **Indices** — 18 Yahoo Finance world indices + YAML-configurable Ratios (`config/ratios.yaml`) with TradingView `lightweight-charts` v5 candlesticks, custom Ichimoku Kumo cloud, and up-bar percentile markers.
4. **Volatility** — Rolling SPY-return vs ΔVIX Pearson correlation + historical CBOE VX futures (`M2 - M1`) Contango/Backwardation charts.

## Non-Negotiable Rules & Constraints
- **Secrets**: NEVER print, log, commit, or edit `.env` (`OR_API_KEY`). Use `.env.example` for documentation.
- **User-owned prompt**: NEVER edit `prompts/news.prompt` (or `main.prompt`) unless the user explicitly asks.
- **Toolchains**: Always use `uv` for Python (`backend/`) and `pnpm` (`12.24.0`) for JS/TS (`frontend/`).
- **Public lockdown**: Both `POST /api/news/generate` and `POST /api/heatmap/collect` must remain gated by `require_admin_token` (`403` publicly unless `ADMIN_API_TOKEN` matches `X-Admin-Token`). Do NOT expose manual generate buttons or model selectors in the UI.
- **Docker deployment**: Always rebuild and restart the local Docker deployment (`docker compose up --build -d`) after code or configuration changes and verify the running container is healthy.
- **Docker builder compatibility**: Keep `Dockerfile` free of BuildKit-only syntax (`--mount=type=cache`, etc.) so classic `docker compose up --build` works locally while CI uses Buildx.
- **Index security**: Keep `GET /api/indices/{symbol}/history` restricted to `INDEX_MAP` and `GET /api/indices/ratios/{ratio_id}/history` restricted to `config/ratios.yaml` (`404` for unknown symbols/IDs).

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
- [memory/domains/news-briefing.md](memory/domains/news-briefing.md) — Tab 1 (**News as List**) pipeline & `[DATE]` / `[TODAY]` lookback rules.
- [memory/domains/heatmap.md](memory/domains/heatmap.md) — Tab 2 (**Heatmap**) RSS outlets, two-pass clustering, Treemap & Streamgraph specs.
- [memory/domains/markets-volatility.md](memory/domains/markets-volatility.md) — Tabs 3 & 4 (**Indices** & **Volatility**) incremental SQLite bar store and CBOE VX futures sync.

## Memory Maintenance Protocol (Mandatory)
Every session MUST keep this git-tracked memory accurate before finishing a task:
- New or changed endpoints / SQLite tables / top-level layout → update `memory/architecture.md`.
- Changed YAML config fields, Compose files, workflows, or scheduler rules → update `memory/operations.md`.
- Domain logic changes → update the matching file in `memory/domains/`.
- Non-obvious architectural trade-offs or bug-fix invariants → add an entry to `memory/decisions.md`.
- Keep root `AGENTS.md` concise (< 6 KB) so it remains fast and never exceeds the workspace rules budget.
