# Domain: News Briefing (Tab 1 — "News as List")

## Key Files
- Prompt template: `prompts/news.prompt` (user-owned; bind-mounted `./prompts:/app/prompts:ro`).
- Schedule & model config: `config/news.yaml` (`load_news_config` in `backend/app/config.py`).
- Pipeline & archive: `backend/app/services/news_list.py`, `backend/app/services/openrouter.py` (`build_web_search_payload`, `generate_web_search_briefing`, `extract_citations`).
- Router & UI: `backend/app/routers/news.py`, `frontend/src/components/NewsListTab.tsx`.

## How a Scheduled Briefing Works
1. APScheduler fires `news_periodic_generate` (or `news_periodic_generate_startup_catchup` if `is_briefing_stale` sees the latest `briefings.created_at` precedes the most recent wall-clock slot).
2. `today_iso` is computed in `news_cfg.schedule_timezone`.
3. `compute_prompt_date_window(today_iso, lookback_days=news_cfg.lookback_days)` returns `(start_date, today_date)`:
   - `[DATE]` ← `start_date` (`t - lookback_days`, default `t - 1`).
   - `[TODAY]` ← `today_date` (`t`).
4. `generate_web_search_briefing` enables server-side `openrouter:web_search` (`max_results: 5`, `max_total_results: 40`), collects Markdown + `url_citation` annotations + inline links, and upserts into `briefings` keyed by `(briefing_date=t, model)`.

## UI Behavior
- Read-only briefing viewer: left sidebar displays schedule cadence, wall-clock slots, `t-1 → t` window, pinned model, search budget, and briefing archive history.
- Main pane renders Markdown with explicit Tailwind component styling in `NewsListTab.tsx` (16px `leading-7`, card-padded `<li>` news items) plus clickable citation cards below.
