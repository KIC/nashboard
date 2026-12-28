# Automated Quarterly Retrain & Container Rebuild Plan (`Stage 13`)

Concrete implementation plan for starting in a fresh session. Everything in **Prerequisites (Done)** is already live and verified.

---

## 1. Current Production Baseline & Prerequisites (Done)

- **Active Model (`Stage 13`)**: `stage13-rsp-pe50-trail10-hyst60-xle-pair126-cpi3acc-dsv75-v1`
  - Exported bundle: `backend/app/assets/model_portfolio_bundle.json.gz` (`182.5 KB` gz, pure JSON at runtime)
  - Ruleset: `RSP / GLD / TLT / XLE (Cash-only fallback) / Cash` + `PE_50` + `Pair126_0.10+CPI3Acc` gated Top-2 (`score_power=2.0`, `use_div_boost=True`) + `0.75×` realized DSV floor (`max(pred_dsv, 0.75 * max(rdsv_21, rdsv_63))`) + `-10%` trailing stop (`10d` global cooldown) + DD-brake hysteresis (`-12.76% / -8.70%`)
  - Metrics (`2008–2026`, `lag=1d`, `5 bps + 100 bps` borrow): **`1.975` Sortino, `1.295` Sharpe, `22.24%` CAGR, `-17.40%` MaxDD**, `13` stops, `6` DD brakes
  - Embedded **4-layer Drift Monitor**: `252d` Rank IC (`+0.137`), DSV calib (`1.22×`), `|z|>3` (`0.6%`), `2Y` Sortino (`1.51`) — currently **`healthy`**
- **Encrypted DB Backup Pipeline (Live & Verified)**:
  - `backupdb.sh` creates an integrity-checked SQLite snapshot (`VACUUM` → switched to `.timeout 30000` + `.backup` for live WAL DBs), retains 10 local unencrypted `.db` files, compresses (`zstd -10`, `gzip -9` fallback), encrypts with classic X25519 `age` public key (`age-keygen -pq=false`), and uploads with `--clobber` to `KIC/nashboard@db-backup-latest` as a single overwritten asset (`nashboard_latest.db.zst.age`, **`112 MB`**, down from `377.4 MB`).
  - Restore verified end-to-end (`PRAGMA integrity_check` → `ok`).
  - Server `.env` holds `GH_TOKEN` (fine-grained PAT, **`Contents: Read and write`** only — no SSH key), `GH_BACKUP_REPO`, `GH_BACKUP_TAG=db-backup-latest`, `DB_BACKUP_AGE_RECIPIENT=age1...`, plus `DB_FILE`/`DB_BACKUP_FILE` (`set -a; source "$ENV_FILE"; set +a`).
  - GitHub Actions repository secret **`DB_BACKUP_AGE_IDENTITY`** is already set (`AGE-SECRET-KEY-1...`).
- **Pre-committed Kalman-Net Weights (Already in Git)**:
  - `backend/app/assets/kalman_multi_dcc_weights.npz`
  - `backend/app/assets/kalman_multi_dcc_oos_diag.npz`
  - `backend/app/assets/kalman_single_weights.npz`
- **Existing CI/CD**:
  - `.github/workflows/ci.yml`: runs backend (`ruff` + `pytest`) and frontend (`tsc` + `vite build`) on PRs.
  - `.github/workflows/docker-publish.yml`: runs `check` then builds & pushes `linux/amd64` to `ghcr.io/kic/nashboard:latest` on `push` to `master`.

---

## 2. Training Data Principle (No Leakage)

- **Live target weights (production)**: train/refit on **all available data up to `today − 21 trading days` (`purge_gap`)** so the latest regime is included without forward-label leakage.
- **OOS metrics & Drift Monitor**: evaluate **strictly walk-forward** predictions (each date scored only by a model fitted before its forward 21d window started).
- **Policy thresholds stay frozen** (`entry_thr=0.08`, `PE_50`, `-10%` stop, `-12.76% / -8.70%` DD brake, `Pair126 ≤ +0.10`, `CPI > 3% & accel`, `0.75×` DSV floor). Only the ML model weights (`Ridge/ENet/PLS`, `Soft-MoE`, `Mamba-Lite DSV`, `XLE MacroRidge`) are refit quarterly (`~63` trading days).

---

## 3. Exact Files to Create / Modify (Phase 1)

### Step 1 — Dedicated Python Environment for Research Pipeline
Create **`research/macro_factor_alloc/pyproject.toml`** (keep `torch` completely out of `backend/pyproject.toml` and `Dockerfile`!):
- `requires-python = ">=3.12"`
- Dependencies: `numpy`, `pandas`, `scipy`, `scikit-learn`, `httpx`, `yfinance`, `matplotlib`, CPU-only `torch` (configure `tool.uv.index` pointing to `https://download.pytorch.org/whl/cpu` so runners download ~200 MB instead of ~2 GB CUDA wheels).
- Generate and commit `research/macro_factor_alloc/uv.lock`.

### Step 2 — Decouple `load_db.py` from Local `research/kalman_net/cache/`
Edit **`research/macro_factor_alloc/src/load_db.py`**:
- Keep `flow.pkl`, `sector_returns.pkl`, and `vx.pkl` loading directly from the decrypted **`data/nashboard.db`** (already has `sp500_daily_bars` + `vx_futures_bars` + `market_bars`!).
- Update `load_kalman_oos_features()` so when `research/kalman_net/cache/` is absent (GitHub Actions runner), it computes `kalman.pkl` directly via pure-NumPy inference using:
  - `backend/app/assets/kalman_multi_dcc_weights.npz` (via `backend/app/services/kalman_sector_risk.py` logic)
  - `backend/app/assets/kalman_single_weights.npz` (via `backend/app/services/kalman_cone.py` logic)
- Verify feature column names and shapes match existing `research/macro_factor_alloc/data/db_cache/kalman.pkl` (`kn_ew_vol_pct_3y`, `kn_avg_corr`, `kn_corr_chg_21d`, `kn_spy_*`, `kn_mkt_ew_*`) so `features.py` stays untouched.

### Step 3 — Verify Full Dependency Chain of `stage6_outputs.pkl`
Exact current script order (verified in repo):
1. `research/macro_factor_alloc/src/fetch_data.py` → `data/{fred,cboe,yf,misc,vx_futures}/`
2. `research/macro_factor_alloc/src/load_db.py` → `data/db_cache/{flow,sector_returns,vx,kalman}.pkl`
3. `research/macro_factor_alloc/src/features.py` → `data/feature_dataset.pkl`
4. `research/macro_factor_alloc/src/stage1_predict.py` → `data/wf_preds_cache.pkl`
5. `research/macro_factor_alloc/src/stage4_pure_alpha_push.py` → `data/stage4_outputs.pkl`
6. `research/macro_factor_alloc/src/stage6_arch_shootout.py` → `data/stage6_outputs.pkl` (reads `feature_dataset.pkl`, `wf_preds_cache.pkl`, `stage4_outputs.pkl`)
7. `research/macro_factor_alloc/src/export_model_portfolio.py` → `backend/app/assets/model_portfolio_bundle.json.gz`

**Runtime optimization (recommended after first green run):**
- Cache `research/macro_factor_alloc/data/` intermediate pickles (`wf_preds_cache.pkl`, `stage4_outputs.pkl`, `stage6_outputs.pkl`) via `actions/cache@v4` (keyed on a schema/code hash) OR run a clean single entrypoint `research/macro_factor_alloc/src/retrain_production.py` that skips unused exploratory ablation branches (e.g., `abl_cum`/`abl_solo`/`abl_lobo`, extra unused Stage 6 architectures, and matplotlib plot generation) and only refits the production signals (`Blend_Champ+MoESoft`, `ssm_dsv`, `XLE MacroRidge`).
- Add a **`--dry-run`** / sanity-check script **`research/macro_factor_alloc/src/validate_bundle.py`** (see Step 5).

### Step 4 — Automated Sanity Gate (`validate_bundle.py`)
Must fail the workflow (exit non-zero, **no PR opened**) if ANY check fails:
1. `as_of_date` is strictly newer than the previous `backend/app/assets/model_portfolio_bundle.json.gz` (unless `workflow_dispatch` with `force=true`).
2. `has_stale_data` is `False` (when evaluated against run date) and `len(data_sources) >= 20`.
3. `current_weights_pct` has no `NaN`/inf values and sums to `100.0 ± 0.2`.
4. `len(history) > 4500`, `len(events) > 500`, `metrics_2008_2026.sortino >= 1.50`, `metrics_2008_2026.max_dd_pct >= -25.0`.
5. `drift_monitor.overall_status != "critical"` (warn in PR body if `"warning"` — do NOT silently deploy a broken refit!).
6. Write a crisp Markdown summary table (`GITHUB_STEP_SUMMARY` + PR body) comparing **Old vs New**: `as_of_date`, `next_scheduled_rebalance`, target weights, `allocation_gate` (`SINGLE/TOP2`, `126d corr`, `CPI`), `Sortino / Sharpe / CAGR / MaxDD`, `Drift Monitor` status & all 4 signals (`252d IC`, `DSV Calib`, `|z|>3`, `2Y Sortino`).

### Step 5 — GitHub Actions Workflow (`.github/workflows/retrain-model-portfolio.yml`)
- **Triggers**:
  - `schedule`: `cron: '0 6 * * 0'` (weekly Sunday 06:00 UTC) with an early exit step if `< 63` trading days have elapsed since `model_portfolio_bundle.json.gz`'s `as_of_date` — **or** simpler `cron: '0 6 1 */3 *'` (quarterly). Weekly guard guarantees exact `~63 trading days` cadence!
  - `workflow_dispatch`: manual trigger with optional `force` boolean input.
- **Permissions**: `contents: write`, `pull-requests: write`.
- **Important `GITHUB_TOKEN` rule**: commits pushed directly to `master` by `GITHUB_TOKEN` do **not** trigger `docker-publish.yml`. Opening a **Pull Request** (via `peter-evans/create-pull-request@v7`) lets you review the metrics/drift diff in 10 seconds — clicking **Merge** (using your GitHub account) triggers both `ci.yml` checks and `docker-publish.yml` → `ghcr.io/kic/nashboard:latest` automatically!
- **Workflow steps**:
  1. `actions/checkout@v4`
  2. Install `age` and `zstd` (`sudo apt-get update && sudo apt-get install -y age zstd`)
  3. Download encrypted DB release asset using `GH_TOKEN: ${{ github.token }}`:
     ```bash
     gh release download db-backup-latest \
       --repo "${{ github.repository }}" \
       -p nashboard_latest.db.zst.age \
       -O /tmp/nashboard_latest.db.zst.age
     mkdir -p data
     printf '%s\n' "${{ secrets.DB_BACKUP_AGE_IDENTITY }}" > /tmp/age.key
     age -d -i /tmp/age.key /tmp/nashboard_latest.db.zst.age | zstd -d -o data/nashboard.db
     rm -f /tmp/age.key /tmp/nashboard_latest.db.zst.age
     ```
     *(Make sure `data/` stays gitignored and never gets committed!)*
  4. `astral-sh/setup-uv@v5` → `uv sync --frozen` in `research/macro_factor_alloc/`
  5. Restore `actions/cache@v4` for `research/macro_factor_alloc/data/` (speeds up public fetch + warm caches)
  6. Run `fetch_data.py` → `load_db.py` → `features.py` → `retrain_production.py` (or `stage1` → `stage4` → `stage6`) → `export_model_portfolio.py`
  7. Run `validate_bundle.py` (compares old `HEAD` bundle vs newly exported bundle, emits PR body Markdown)
  8. Run backend lint + tests (`cd backend && uv sync --frozen && uv run ruff check app tests && uv run pytest -v`) — remember to update `test_model_portfolio.py` to avoid hardcoding exact `as_of_date == "2026-12-23"` / `stop_loss_events_count == 13` once retraining rolls forward!
  9. Remove `data/nashboard.db` before PR creation (defensive cleanup).
  10. `peter-evans/create-pull-request@v7` on branch `bot/model-portfolio-retrain`, committing **only** `backend/app/assets/model_portfolio_bundle.json.gz`, with the Old-vs-New summary table in the PR body.

### Step 6 — Adjust Brittle Hardcoded Assertions in `backend/tests/test_model_portfolio.py`
Before enabling automated retrains, loosen assertions that would break when `as_of_date` advances:
- Change `fresh.as_of_date == "2026-12-23"` → read `as_of_date` dynamically from `load_raw_bundle()` and test `today = as_of + 2d` (fresh) vs `today = as_of + 23d` (stale), seeding live DB bars at `as_of + 1d`.
- Change exact `stop_loss_events_count == 13` / `dd_brake_events_count == 6` → invariant checks (`>= 10`, `== len(fresh.stop_exits)`, `>= 3`).
- Change `active_trailing_stops.dd_brake_active is True` and `allocation_gate.active_mode == "SINGLE"` → type/range invariants (since live state changes every quarter!).

---

## 4. Phase 2 — Server Auto-Deploy & Freshness (Optional Follow-Up)

1. **Auto-pull rebuilt container on VPS**: add Watchtower (or a simple root cron: `docker compose -f docker-compose.prod.yml pull && docker compose -f docker-compose.prod.yml up -d`) so merging the retrain PR automatically updates the live site within minutes.
2. **Notifications**: optional Discord/Telegram webhook step in `retrain-model-portfolio.yml` when a retrain PR opens, fails sanity checks, or reports `drift_monitor.overall_status != "healthy"`.
3. **Optional Two-Speed Daily Weights (only if you want `< 5d` weight freshness without waiting 63d)**:
   - Export frozen quarterly linear/Soft-MoE matrices to a small `.npz` asset so a daily pure-NumPy job inside the container (or scheduled Action) refreshes `data/model_portfolio_live.json.gz` on the bind mount; `backend/app/services/model_portfolio.py` reads the newer file with fallback to the baked-in bundle.

---

## 5. Quick Kickoff Prompt for a Fresh Session

> Read `retrain-plan.md` and implement Phase 1 end-to-end: add `research/macro_factor_alloc/pyproject.toml` (CPU-only torch), update `load_db.py` to generate `kalman.pkl` from the committed `backend/app/assets/kalman_*.npz` weights when `research/kalman_net/cache/` is absent, add `retrain_production.py` + `validate_bundle.py`, loosen date/count-locked assertions in `backend/tests/test_model_portfolio.py`, and create `.github/workflows/retrain-model-portfolio.yml`. Verify backend/frontend checks pass and do not touch `.env` or `Dockerfile` BuildKit compatibility.
