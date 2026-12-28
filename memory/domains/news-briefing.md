# Domain: Daily Briefing (Tab 1 — "Daily Briefing")

## Key Files
- Prompt template: `prompts/news.prompt` (user-owned; bind-mounted `./prompts:/app/prompts:ro`).
- Schedule & model config: `config/news.yaml` (`load_news_config` in `backend/app/config.py`).
- Pipeline & archive: `backend/app/services/news_list.py`, `backend/app/services/april_fools.py`, `backend/app/services/openrouter.py` (`build_web_search_payload`, `generate_web_search_briefing`, `extract_citations`).
- Router & UI: `backend/app/routers/news.py`, `frontend/src/components/NewsListTab.tsx`.

## How a Scheduled Briefing Works
1. APScheduler fires `news_periodic_generate` (or `news_periodic_generate_startup_catchup` if `is_briefing_stale` sees the latest `briefings.created_at` precedes the most recent wall-clock slot — or sees a rejected deferral/empty briefing in the latest row, enabling automatic self-healing on startup).
2. `today_iso` is computed in `news_cfg.schedule_timezone`.
3. `compute_prompt_date_window(today_iso, lookback_days=news_cfg.lookback_days)` returns `(start_date, today_date)`:
   - `[DATE]` ← `start_date` (`t - lookback_days`, default `t - 1`).
   - `[TODAY]` ← `today_date` (`t`).
4. `build_web_search_payload` sends `BRIEFING_SYSTEM_PROMPT` (explicit non-interactive instruction directing the model to run 8–10 distinct, targeted orthogonal web searches across beats, primary sources, and world regions rather than 1–2 generic headline roundups, and to return a strictly neutral, zero-redundancy Markdown briefing using `## ` headings and flat `- ` bullets) alongside the rendered user prompt and `openrouter:web_search` (`max_results: 10`, `max_total_results: 100`, `240s` request timeout).
5. `generate_web_search_briefing` checks each reply with `validate_briefing_output` (rejecting empty text or conversational deferrals like `"Do you want me to..."` with zero sources) and retries up to 3 attempts with a corrective assistant/user nudge before accepting or raising `OpenRouterError`.
6. Valid editions are inserted (`INSERT INTO briefings`, indexed on `(briefing_date DESC, created_at DESC, id DESC)`) rather than upserted on `(briefing_date, model)`, preserving morning/noon/evening editions side-by-side in the archive.

## UI Behavior
- Read-only briefing viewer: sticky left sidebar displays schedule cadence, wall-clock slots, `t-1 → t` window, pinned model, and search budget.
- Main pane renders Markdown with explicit Tailwind component styling in `NewsListTab.tsx` (16px `leading-7`, card-padded `<li>` news items) plus clickable citation cards below. Custom `ol` and `li` components explicitly forward `start`/`reversed`/`type` and `value` attributes (with `pl-6` marker padding) so split ordered lists preserve continuous numbering instead of resetting to `1.`.
- Full-width **Briefings Archive** sits below the current briefing (responsive multi-column grid with timestamp badges and `id`-scoped selection; selecting an entry scrolls back up to the briefing top).

## April 1st Exclusion Rule
- Scheduled briefing generation skips April 1st (and startup catch-up is suppressed on April 1st); `generate_briefing` rejects April 1st target dates with `ValueError` (`400`).
- `BRIEFING_SYSTEM_PROMPT`, `prompts/news.prompt`, and `render_news_prompt` (whenever the `[DATE]..[TODAY]` window touches April 1st) forbid April 1st articles and April Fools' jokes/hoaxes.
- `strip_april_fools_content` removes any citations and Markdown bullets/continuations referencing April 1st URLs on both save and read; `list_briefings` / `get_briefing` exclude `%-04-01` rows.
