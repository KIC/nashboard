 Here is a practical blueprint, the real repo-specific gotchas we need to handle, and a clean 3-phase plan.
  ──────
  1. The 4 Real Gotchas in This Repo

  1. Local SQLite dependency (data/nashboard.db is not in Git):
  research/macro_factor_alloc/src/fetch_data.py uses 100% free public sources (FRED, CBOE, SqueezeMetrics, Shiller, Yahoo Finance — zero API keys), but research/macro_factor_alloc/src/load_db.py reads three local things:
      • vx_futures_bars → Easy fix: pull directly from CBOE CDN in GH Actions.
      • research/kalman_net/cache/ → Easy fix: run pure-NumPy inference using the already-committed backend/app/assets/kalman_multi_dcc_weights.npz (443 KB).
      • sp500_daily_bars (~377 MB SQLite for Money Flow flow.pkl) → Needs a choice: either upload a tiny daily/weekly flow.parquet snapshot from your VPS (or a GitHub Release asset / private bucket), or expose a read-only token-gated export endpoint
      on your live Nashboard server that the Action calls.
  2. PyTorch training time:
  Full 19-year Soft-MoE + Mamba-Lite DSV training from scratch on CPU takes ~15–40 min.
  Fix: Cache historical wf_preds_cache.pkl / stage6_outputs.pkl in GitHub Actions Cache (or a rolling Release asset) and run an incremental refit of just the newest quarterly window (~2–5 min).
  3. GITHUB_TOKEN won't trigger docker-publish.yml:
  Commits pushed by default GITHUB_TOKEN intentionally do not trigger downstream on: push workflows (infinite-loop protection).
  Fix: Either open a PR (you click Merge — great safety check!), use a GitHub App/fine-grained PAT, or call docker-publish.yml directly via workflow_call.
  4. Quarterly refit ≠ fresh daily weights:
  If Docker only rebuilds every 63 trading days, your as_of_date target weights, PE_50, Pair126, CPI, trailing stops, and DD brake still go stale after 5 days (and trigger the stale banner!).
  ──────
  2. Recommended Architecture: Two-Speed Pipeline

  Separating weights refit from daily inference gives you both freshness and safety:
    QUARTERLY (~63 trading days, GitHub Action: retrain-model-portfolio.yml)
	schedule: '0 6 1 */3 *'  (+ workflow_dispatch + optional weekly check >=63 NYSE days)
	1. Fetch fresh FRED / CBOE / SqueezeMetrics / Shiller / YF + flow.parquet
	2. Run incremental purged refit (core Ridge/ENet/PLS, Soft-MoE, Mamba-Lite DSV, XLE Ridge)
	3. Export backend/app/assets/model_portfolio_bundle.json.gz
	4. Automated Sanity Gate (must pass all!):
	     - as_of_date advanced & 0 missing/stale feeds
	     - 252d core Rank IC > 0.00 & DSV calib < 1.50x
	     - No NaN weights & sum(weights) == 100%
	     - Backend ruff + pytest (92+ tests) pass
	5. Open PR to master (or auto-merge on green) -> triggers docker-publish.yml -> GHCR
	6. VPS pulls new image (Watchtower / cron `docker compose pull && up -d`)

    OPTIONAL PHASE 2 — DAILY/WEEKLY (Zero PyTorch, Zero Docker Rebuild, ~10s)
      Lightweight pure-NumPy job (inside container or GH Action) uses the frozen quarterly
      model weights + fresh daily prices/FRED/SQLite to write `data/model_portfolio_live.json.gz`.
      Backend prefers the newer file (falls back to baked-in bundle).
  ──────
  3. Suggested Rollout (Smallest Safe Steps)

  1. Phase 1 — Reproducible Quarterly Retrain Workflow (PR-gated):
      • Add a dedicated research/macro_factor_alloc/pyproject.toml (CPU-only torch, scikit-learn, scipy, pandas, yfinance, httpx).
      • Refactor load_db.py to support CBOE VX + kalman_multi_dcc_weights.npz + an HTTP/artifact flow.parquet source so zero nashboard.db is needed on the runner.
      • Add .github/workflows/retrain-model-portfolio.yml with the automated sanity gate and PR creation (so you review the diff summary — new as_of_date, weights, 252d IC, DSV calib, Sortino — before merging).
  2. Phase 2 — Auto-Deploy + Alerts:
      • Wire Watchtower (or a small VPS cron) to pull ghcr.io/kic/nashboard:latest automatically after merge.
      • Optional webhook alert (Discord/Telegram/email) whenever a retrain PR opens, fails the sanity gate, or the Drift Monitor flips to Watch / Review.
  3. Phase 3 — Frozen .npz Daily Updater (only if you want daily weights without waiting 63d):
      • Export frozen quarterly linear/MoE matrices as .npz (~a few hundred KB) so Nashboard itself refreshes weights daily on your live VPS using pure NumPy + SQLite.

  ──────
  Two Decisions to Lock In Before Building

  1. Human PR review vs. fully hands-off auto-deploy? (I recommend PR-gated for the first 2–3 quarters, then switch to auto-merge once it proves boring and reliable.)
  2. How should the GH Action get S&P 500 flow.pkl?
      • A) Add a small admin-token-gated export route on your live Nashboard API (cleanest — always fresh from prod SQLite), or
      • B) Store a periodically exported flow.parquet as a GitHub Release asset / skip money_flow (we'd verify Sortino impact of dropping money_flow first — earlier ablation showed -0.09 Sortino if dropped, so A is definitely better).


  Also note: if we keep Dockerfile untouched, local classic Docker builds continue working identically and CI uses Buildx as before. Want to start scoping Phase 1?

  
machen wir dann das retraining mit held out data oder, weil wir jetzt ja OOS metriken bzw overfitting daten haben immer alle daten?
 ┃ 
 ┃   Kurzantwort: Beides – aber sauber getrennt.
 ┃   
 ┃   • Für die Live-Gewichte (Produktion): immer alle verfügbaren Daten bis heute − 21 Handelstage (purge_gap) nutzen.
 ┃   • Für OOS-Metriken & Drift-Monitor: nur echte Walk-Forward-Vorhersagen bewerten (also Prognosen, die zum jeweiligen Zeitpunkt auf noch ungesehenen Daten erzeugt wurden).


