# Nashboard Hierarchical Memory Index

This directory is the git-tracked architectural and operational memory for **The Nashboard**. It is designed so every new session can orient immediately via `AGENTS.md` and read only the relevant domain/ops files on demand.

## File Map & Update Matrix

| File | Scope | Update When You Change... |
| :--- | :--- | :--- |
| [../AGENTS.md](../AGENTS.md) | Root rules, toolchain constraints, memory index | Top-level tabs, critical invariants, or verification commands |
| [../backend/AGENTS.md](../backend/AGENTS.md) | Backend conventions & pitfalls | Python dependencies, core backend patterns, test commands |
| [../frontend/AGENTS.md](../frontend/AGENTS.md) | Frontend conventions & build constraints | JS dependencies, chart libraries, UI lockdown rules |
| [architecture.md](architecture.md) | Directory tree, FastAPI routes, SQLite schema | Files/modules, API endpoints, Pydantic schemas, SQLite tables |
| [decisions.md](decisions.md) | Chronological ADRs & resolved pitfalls | Any major technical choice, bug root cause, or regression guard |
| [operations.md](operations.md) | YAML configs, scheduler, Docker, Compose, GHCR CI | `config/*.yaml`, env vars, Compose files, GitHub Actions, backups |
| [domains/news-briefing.md](domains/news-briefing.md) | Tab 1 (**Daily Briefing**) implementation details | Briefing prompt rules, `t - lookback_days`, OpenRouter search, April 1st ban |
| [domains/heatmap.md](domains/heatmap.md) | Tab 2 (**News Heatmap**) RSS, clustering, Treemap & Streamgraph | `outlets.py`, 36h freshness filter, clustering prompts, UI viz |
| [domains/sp500-flow.md](domains/sp500-flow.md) | Tab 3 (**S&P 500 Flow**) constituent sync, flow math, Treemap & Streamgraph | `sp500.py`, `config/sp500.yaml`, `Sp500Tab.tsx`, shared Treemap/Streamgraph |
| [domains/markets-volatility.md](domains/markets-volatility.md) | Tabs 4 & 5 (**Indices** & **Volatility**) math & data sync | `market_store.py`, indices list, Ichimoku/up-bars, CBOE VX sync |
| [domains/model-portfolio.md](domains/model-portfolio.md) | Tab 6 (**Model Portfolio**) `RSP + PE_50` export, freshness checks & Stage 8 rules | `export_model_portfolio.py`, `model_portfolio.py`, `ModelPortfolioTab.tsx` |
| [domains/conspiracy.md](domains/conspiracy.md) | Tab 7 (**Conspiratorial**) weekly OSINT synthesis & competing theories tracker | `conspiracy.py`, `config/conspiracy.yaml`, `prompts/conspiracy.prompt`, `ConspiracyTab.tsx` |
