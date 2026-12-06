# Backend Guide (`backend/`)

## Stack & Structure
- **Runtime**: Python `>=3.12`, managed strictly with `uv` (`pyproject.toml`, `uv.lock`).
- **Framework**: FastAPI (`app/main.py`) with `APScheduler` (`AsyncIOScheduler`), SQLite WAL (`app/db.py`), `httpx`, `PyYAML`, `feedparser`, `yfinance`, `numpy`, `pandas`.
- **Entrypoint**: `uv run uvicorn app.main:app --host 0.0.0.0 --port 8000` (static SPA mounted at `/` when `STATIC_DIR` exists).

## Critical Backend Conventions
1. **YAML config reloads on demand (`app/config.py`)**:
   - `load_news_config` and `load_heatmap_config` read `config/news.yaml` and `config/heatmap.yaml` fresh on each call (never cache parsed YAML across requests).
   - Keep `_normalize_reference_time` so YAML 1.1 unquoted sexagesimal integers (e.g. `06:00` → `360`) convert cleanly back to `"HH:MM"`.
2. **Single-model longitudinal consistency (`app/services/openrouter.py`, `app/services/heatmap.py`)**:
   - Heatmap scoring calls OpenRouter with `allow_fallback=False` and `"reasoning": {"enabled": False}` (`max_tokens=8192`) so history always reflects the pinned model. Do not re-enable silent fallback for Heatmap.
3. **Reference-time scheduler (`app/services/scheduler.py`, `app/main.py`)**:
   - Both News Briefing and Heatmap jobs lock to wall-clock slots via `schedule_reference_time` + `schedule_timezone` (`CronTrigger` when `24 % refresh_hours == 0`, else anchored `IntervalTrigger`), plus a one-shot startup catch-up job when `is_run_stale_for_schedule` detects a missed slot.
4. **Incremental market & futures persistence (`app/services/market_store.py`, `app/services/volatility.py`)**:
   - Never revert `indices` or `volatility` to full re-downloads on restart. `market_bars` + `market_sync_state` pull only recent deltas (`~7d` daily / `~21d` weekly) and handle young symbols via `covered_since`.
   - Expired CBOE VX monthly CSVs (`vx_contracts_sync.is_expired = 1`) are cached permanently in `vx_futures_bars`.
5. **Testing & Linting**:
   - Run `cd backend && uv run ruff check app tests && uv run pytest -v` after any Python edit.
   - See `../memory/architecture.md` and `../memory/domains/` for full schema and API contracts.
