# Domain: Conspiratorial Macro-Synthesis (Tab 6 — "Conspiratorial")

## Key Files
- Prompt template: `prompts/conspiracy.prompt` (bind-mounted `./prompts:/app/prompts:ro`).
- Schedule & model config: `config/conspiracy.yaml` (`load_conspiracy_config` in `backend/app/config.py`).
- Pipeline & cross-check: `backend/app/services/conspiracy.py`, `backend/app/services/openrouter.py` (`CONSPIRACY_SYSTEM_PROMPT`, `evaluate_conspiracy_theories`, `_parse_conspiracy_crosscheck_json`).
- Weekly scheduler support: `backend/app/services/scheduler.py` (`normalize_day_of_week` + optional `day_of_week` parameter for `refresh_hours == 168`).
- Router & UI: `backend/app/routers/conspiracy.py`, `frontend/src/components/ConspiracyTab.tsx`, `frontend/src/components/ConspiracyStreamgraph.tsx`.

## How a Weekly Edition Works
1. APScheduler fires `conspiracy_periodic_generate` weekly on `schedule_day_of_week` (default `sun 08:00 UTC`, `refresh_hours: 168`), plus a one-shot startup catch-up (`catchup_delay_seconds=35`, skipped under `pytest`) when `is_conspiracy_stale` detects a missed weekly slot or invalid latest output.
2. `compute_prompt_date_window(edition_date, lookback_days=3)` computes a ~72h window (`[DATE]` → `[TODAY]`).
3. **Stage 1 (`generate_web_search_briefing` with `CONSPIRACY_SYSTEM_PROMPT`)**: Runs targeted web searches across all 4 distinct sectors (*Monetary Policy & Financial System*, *Commodities, Energy & Infrastructure*, *Technology & AI*, *Geopolitics & Regulation*) and outputs a 5-section analytical strategy memo (*Situation Picture*, *Surface Narrative*, *Mechanics*, *Endgame 2–3y / 3–10y*, *Early Warning Indicators*).
4. **Stage 2 (`evaluate_conspiracy_theories`)**: Uses `_run_json_with_fallbacks` (`"reasoning": {"enabled": False}`, `max_tokens: 8192`) to cross-check the latest edition's top `max_tracked_theories` (default `5`) competing hypotheses and their early-warning indicators against the new dossier signals. On week 1, seeds 3–4 competing hypotheses (primary + rivals).
5. `normalize_theory_scores` deduplicates slugs, enforces the hard `max_tracked_theories` cap, renormalizes `likelihood_pct` to exact `100.0`, and deterministically calculates `delta_pct` and `verdict` (`strengthened` / `weakened` / `unchanged` / `emerging`). If Stage 2 fails after Stage 1 succeeds, `_build_fallback_crosscheck` preserves the dossier by carrying prior active theories forward unchanged.
6. Persists atomically across `conspiracy_editions`, `conspiracy_theories` (marking displaced theories `status = 'superseded'`), and `conspiracy_theory_scores`. April 1st editions are skipped/rejected (`is_april_fools_date` / `NOT LIKE '%-04-01'`), `CONSPIRACY_SYSTEM_PROMPT` & `prompts/conspiracy.prompt` forbid April 1st/April Fools' items, and `strip_april_fools_content` filters any April 1st URL bullets/citations on save and read.

## UI Behavior
- Read-only dashboard tab (no manual generate button or model selector; `POST /api/conspiracy/generate` is gated by `require_admin_token`).
- Top card renders `ConspiracyStreamgraph` (adapter over shared `Streamgraph.tsx`, using stable per-theory `color` overrides so card dots always match ribbons; ribbon width = relative likelihood `%`, `Color: Theory | Momentum`) + the **Active Top-5 Competing Theories Scoreboard** + collapsible **Superseded Theories**.
- Bottom 12-column grid mirrors `NewsListTab.tsx`: weekly schedule & dossier archive sidebar on the left; cross-check assessment table, explicit Tailwind-styled 5-section Markdown dossier, and verified citation cards on the right.
