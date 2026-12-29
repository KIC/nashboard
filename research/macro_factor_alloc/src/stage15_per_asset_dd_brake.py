"""Stage 15: Per-Asset DD Brake vs Portfolio DD Brake vs Blended Approaches.

Tests whether replacing (or blending) the Stage 13 rolling-252d portfolio DD brake
(stop -12.76% / release -8.70%) with individual-asset DD brakes lets the portfolio
rotate into other strong-trend assets instead of locking 100% in Cash for ~1 year.

Families evaluated on the exact Stage 13 stack
(RSP/GLD/TLT + XLE Cash-only fallback + Pair126_0.10/CPI3Acc + PE_50 + Trail10% + DSV 0.75x):
1. BASELINE & REFERENCES:
   - Exact Stage 13 portfolio hysteresis (-12.76% / -8.70%)
   - NO_DD_BRAKE (TrailStop -10% only)
   - Hard portfolio budget reference (18% / 20% / 22%)
2. FAMILY A — Per-Asset Underlying Price DD Brake (replaces portfolio brake):
   - Uses each asset's own rolling-252d total-return price DD with 0.88/0.60 hysteresis.
   - Threshold sweep (fixed % and vol-normalized) + pure rotation vs zero-only.
   - Also shorter asset DD windows (126d, 189d) since asset prices recover naturally.
3. FAMILY B — Per-Asset Attributed Strategy Equity DD Brake (replaces portfolio brake):
   - Tracks each asset's virtual realized sleeve equity (P&L earned while held by portfolio).
   - Exact mirror of portfolio brake, but GLD's leveraged crash only locks out GLD!
   - Tested with pure 252d rolling peak roll-off and with shorter windows (126d, 189d).
   - Also tested with `PxHeal` variant: when a sleeve is stopped by its DD brake, release
     if 252d sleeve DD heals below release threshold OR underlying price makes a new recovery
     (reclaims >50% of drop / hits new 63d high while signal > entry_thr).
4. FAMILY C — Blends of Per-Asset & Portfolio DD Brakes:
   - C1: Two-Tier (Per-Asset Brake + Wider Catastrophic Portfolio Backstop at 16%-25%)
   - C2: Soft Blended Sizing (alpha * port_dd_scale + (1 - alpha) * asset_dd_scale)
   - C3: Culprit-Exclusion / Partial Cash-Lock (when portfolio DD brake triggers, keep
         non-culprit / unbraked assets tradable at reduced scale 0.35x/0.50x/0.75x/1.00x,
         with optional catastrophic portfolio cap)
   - C4: Intersection (Portfolio Brake AND Asset Brake — strict safety check)
5. Episode-by-episode diagnostic of every Stage 13 DD-brake lock:
   - Trigger date, culprit asset, lock duration, Stage 13 return vs best asset return
     during lock vs top alternatives.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stage7_entropy_sectors_rsp import _read_tr_ret, run_custom_backtest
from stage7b_perm_entropy_exact import rolling_price_perm_entropy
from stage9_dd_brake_release import _block_bootstrap_diff
from stage10_stagflation_sleeves import _build_candidate_signals, _read_tr_px

ROOT = SRC_DIR.parents[0]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"


def _compute_ex_years_sortino(eq: pd.Series, rf: pd.Series, drop_years: tuple[int, ...]) -> float:
    r = eq.pct_change().fillna(0.0)
    mask = ~r.index.year.isin(drop_years)
    ex = (r[mask] - rf.reindex(r.index).fillna(0.0)[mask]).to_numpy(dtype=np.float64)
    if len(ex) < 100:
        return float("nan")
    mu = float(np.mean(ex)) * 252.0
    dn = np.minimum(ex, 0.0)
    dd = math.sqrt(float(np.mean(dn * dn))) * math.sqrt(252.0)
    return round(mu / max(dd, 1e-6), 3)


def _max_underwater_days(eq: np.ndarray) -> int:
    peak = eq[0]
    cur = 0
    mx = 0
    for x in eq:
        if x >= peak - 1e-12:
            peak = x
            cur = 0
        else:
            cur += 1
            if cur > mx:
                mx = cur
    return mx


def _max_cash_streak(gross: np.ndarray, thr: float = 0.01) -> int:
    cur = 0
    mx = 0
    for g in gross:
        if g <= thr:
            cur += 1
            if cur > mx:
                mx = cur
        else:
            cur = 0
    return mx


def _compute_dd_scale_from_dd(cur_dd: float, dd_budget: float, dd_cd: int, in_brake: bool) -> float:
    if in_brake:
        return 0.0
    if dd_cd > 0:
        return 0.20
    if cur_dd > 0.30 * dd_budget:
        return float(np.clip(((max(dd_budget - cur_dd, 0.0) / dd_budget) / 0.70) ** 1.15, 0.05, 1.0))
    return 1.0


def simulate_dd_variants(
    scores_all: pd.DataFrame,
    dsv_all: pd.DataFrame,
    rets_all: pd.DataFrame,
    cash_ret: pd.Series,
    X_full: pd.DataFrame,
    pe50_all: pd.DataFrame,
    spy_orig: pd.Series,
    *,
    # Mode controls
    port_brake_mode: str = "hyst",       # "hyst" | "none" | "partial_nonculprit"
    port_dd_budget: float = 0.145,       # used for portfolio brake stop/rel
    port_dd_stop_frac: float = 0.88,
    port_dd_rel_frac: float = 0.60,
    port_dd_window: int = 252,
    port_soft_ramp: bool = True,         # keep 0.30..0.88 portfolio soft ramp

    # Per-asset brake mode
    asset_brake_mode: str = "none",      # "none" | "px" | "sleeve" | "sleeve_pxheal" | "culprit_only"
    asset_dd_budget: float = 0.145,      # stop = 0.88 * budget, release = 0.60 * budget
    asset_dd_stop_frac: float = 0.88,
    asset_dd_rel_frac: float = 0.60,
    asset_dd_window: int = 252,
    asset_vol_norm_mult: float | None = None,  # if set, asset_stop = mult * ewma_vol_252[j], rel = 0.68*stop
    asset_exclude_on_rebal: bool = True, # if True, skip braked asset in _desired() and rotate to next
    asset_soft_ramp: bool = False,       # apply 0.30..0.88 soft ramp per asset too
    asset_dd_cooldown: int = 4,

    # Blends
    blend_alpha: float | None = None,    # if set in (0,1): scale_j = alpha*port_scale + (1-alpha)*asset_scale
    partial_alt_scale: float = 0.50,     # for port_brake_mode="partial_nonculprit"
    culprit_sleeve_thr: float = 0.05,    # asset blamed if its rolling 252d sleeve DD >= thr (or largest contributor)
    culprit_use_top1_only: bool = False, # if True, only blame single worst contributor to 252d DD
    culprit_port_cap: float | None = None,  # catastrophic portfolio cap (fraction, e.g. 0.22)
    pxheal_high_win: int = 63,           # for sleeve_pxheal: release if px makes new high over this window

    # Stage 12/13 exact defaults
    pair_corr_thr: float = 0.10,
    pair_corr_win: int = 126,
    gate_single_mask: np.ndarray | None = None,
    score_power: float = 2.0,
    use_div_boost: bool = True,
    core_cols: list[str] = ["RSP", "GLD", "TLT"],
    extra_cols: list[str] = ["XLE"],
    dd_cooldown: int = 4,
    base_interval: int = 21,
    stop_loss_pct: float = 0.10,
    stop_cooldown: int = 10,
    entry_thr: float = 0.08,
    high_thr: float = 0.48,
    target_dvol: float = 0.075,
    gap_vol_cap: float = 0.30,
    smooth_span: int = 10,
    pe_span: float = 0.30,
    max_gross: float = 2.0,
    extra_cap: float = 1.5,
    cost_bps: float = 5.0,
    borrow_spread_bps: float = 100.0,
    start_date: str = "2008-01-02",
    record_diagnostics: bool = False,
) -> dict[str, Any]:
    cols = list(core_cols) + list(extra_cols)
    n_core = len(core_cols)
    nc = len(cols)
    idx = rets_all.loc[start_date:].index
    n = len(idx)

    sc_s = scores_all[cols].reindex(rets_all.index).loc[: idx[-1]].ewm(span=smooth_span, min_periods=1).mean()
    sc_np = sc_s.reindex(idx).to_numpy(dtype=np.float64)
    sv_np = np.maximum(dsv_all[cols].reindex(idx).to_numpy(dtype=np.float64), 0.035)
    r_full = rets_all[cols].fillna(0.0)
    r_idx = r_full.reindex(idx)
    rv5 = (r_full.ewm(span=5, min_periods=3).std() * math.sqrt(252.0)).reindex(idx).to_numpy(dtype=np.float64)
    rv21 = (r_full.ewm(span=21, min_periods=10).std() * math.sqrt(252.0)).reindex(idx).to_numpy(dtype=np.float64)
    rv252 = (r_full.ewm(span=252, min_periods=63).std() * math.sqrt(252.0)).reindex(idx).to_numpy(dtype=np.float64)
    rv_shock = np.maximum(np.maximum(rv5, rv21), 0.05)

    ew_vals = r_idx.ewm(span=pair_corr_win, min_periods=21).cov().to_numpy(dtype=np.float64).reshape(n, nc, nc)
    cov_np = np.zeros((n, nc, nc), dtype=np.float64)
    corr_np = np.zeros((n, nc, nc), dtype=np.float64)
    for j in range(nc):
        cov_np[:, j, j] = sv_np[:, j] ** 2
        corr_np[:, j, j] = 1.0
    for t in range(n):
        C = ew_vals[t]
        if np.all(np.isfinite(C)):
            sd = np.sqrt(np.maximum(np.diag(C), 1e-10))
            cr = np.clip(C / np.outer(sd, sd), -0.95, 0.95)
            np.fill_diagonal(cr, 1.0)
            corr_np[t] = cr
            cov_np[t] = cr * np.outer(sv_np[t], sv_np[t])

    pe_mult = np.ones((n, nc), dtype=np.float64)
    for j, c in enumerate(cols):
        pr = pe50_all[c].reindex(rets_all.index).rolling(504, min_periods=63).rank(pct=True).fillna(0.5)
        pe_mult[:, j] = np.clip((1.0 + pe_span) - (2.0 * pe_span) * pr.reindex(idx).to_numpy(dtype=np.float64), 1.0 - pe_span, 1.0 + pe_span)

    vix_t = X_full["vix_term_3m_1m"].reindex(idx).to_numpy(dtype=np.float64)
    vx_c = X_full["vx_contango_pct"].reindex(idx).to_numpy(dtype=np.float64)
    vix_l = X_full["vix"].reindex(idx).to_numpy(dtype=np.float64)
    kn_vp = X_full["kn_ew_vol_pct_3y"].reindex(idx).to_numpy(dtype=np.float64)
    fl_br = X_full["flow_vwap_breadth_126"].reindex(idx).to_numpy(dtype=np.float64)

    risk_r = r_idx.to_numpy(dtype=np.float64)
    cash_r = cash_ret.reindex(idx).fillna(0.0).to_numpy(dtype=np.float64)

    weights = np.zeros((n, nc), dtype=np.float64)
    eq_hist = np.ones(n, dtype=np.float64)
    port_brake_hist = np.zeros(n, dtype=bool)
    any_asset_brake_hist = np.zeros(n, dtype=bool)
    alt_invested_while_braked = np.zeros(n, dtype=bool)
    asset_px_hist = np.ones((n, nc), dtype=np.float64)
    sleeve_eq_hist = np.ones((n, nc), dtype=np.float64)
    cum_log_contrib = np.zeros((n, nc), dtype=np.float64)

    eq = 1.0
    sleeve_eq = np.ones(nc, dtype=np.float64)
    asset_px = np.ones(nc, dtype=np.float64)
    entry_peak_px = np.ones(nc, dtype=np.float64)
    cur_w = np.zeros(nc, dtype=np.float64)
    stop_cd = np.zeros(nc, dtype=int)
    active_w_raw = np.zeros(nc, dtype=np.float64)

    dd_cd = 0
    in_port_brake = False
    in_asset_brake = np.zeros(nc, dtype=bool)
    asset_dd_cd = np.zeros(nc, dtype=int)
    culprit_mask = np.zeros(nc, dtype=bool)
    in_cat_brake = False

    n_port_stops = 0
    n_asset_stops = 0
    n_trail_stops = 0
    port_episodes: list[dict[str, Any]] = []
    cur_ep: dict[str, Any] | None = None

    d_spread = (borrow_spread_bps * 1e-4) / 252.0
    tx_rate = cost_bps * 1e-4

    def _raw(t: int, j: int, bs: float) -> float:
        if bs <= entry_thr:
            return 0.0
        frac = float(np.clip((bs - entry_thr) / max(high_thr - entry_thr, 0.10), 0.0, 1.8))
        conv = float(np.clip(0.45 + 1.55 * (frac ** 1.35), 0.35, 2.25))
        rm = 1.0
        if j == 0:
            vt = vx_c[t] if np.isfinite(vx_c[t]) else vix_t[t]
            if np.isfinite(vt):
                rm *= 0.35 if vt < -0.02 else (1.20 if vt > 0.05 else 1.0)
            if np.isfinite(kn_vp[t]):
                rm *= 0.60 if kn_vp[t] > 0.85 else (1.15 if kn_vp[t] < 0.35 else 1.0)
            if np.isfinite(fl_br[t]) and fl_br[t] > 0.60:
                rm *= 1.12
            if np.isfinite(vix_l[t]) and vix_l[t] > 32.0:
                rm *= 0.55
        cap_w = max_gross if j < n_core else extra_cap
        return float(np.clip((target_dvol / float(sv_np[t, j])) * conv * rm, 0.0, cap_w))

    def _desired(t: int, blocked_mask: np.ndarray) -> np.ndarray:
        out = np.zeros(nc, dtype=np.float64)
        row = sc_np[t]
        if not np.any(np.isfinite(row)):
            return out
        avail = (stop_cd == 0) & (~blocked_mask)
        cand = [j for j in range(n_core) if avail[j] and np.isfinite(row[j]) and row[j] > entry_thr]
        if not cand:
            cand = [j for j in range(n_core, nc) if avail[j] and np.isfinite(row[j]) and row[j] > entry_thr]
        if not cand:
            return out
        cand.sort(key=lambda j: float(row[j]), reverse=True)
        j0 = cand[0]
        w0 = _raw(t, j0, float(row[j0]))
        if len(cand) < 2:
            out[j0] = w0
            return out
        j1 = cand[1]
        is_cpi_single = bool(gate_single_mask[t]) if gate_single_mask is not None else False
        if is_cpi_single or float(corr_np[t, j0, j1]) > pair_corr_thr:
            out[j0] = w0
            return out
        use = [j0, j1]
        ex = np.array([
            max(float(row[j0]) - entry_thr, 1e-4) ** score_power,
            max(float(row[j1]) - entry_thr, 1e-4) ** score_power,
        ])
        shares = ex / ex.sum()
        if use_div_boost:
            raw_unit = np.array([shares[k] / sv_np[t, j] for k, j in enumerate(use)])
            pv_u = math.sqrt(max(float(raw_unit @ cov_np[t][np.ix_(use, use)] @ raw_unit), 1e-8))
            w_sub = raw_unit * ((w0 * sv_np[t, j0]) / pv_u)
        else:
            w_sub = shares * w0
        for k, j in enumerate(use):
            out[j] = min(float(w_sub[k]), max_gross if j < n_core else extra_cap)
        tot = float(out.sum())
        if tot > max_gross:
            out *= max_gross / tot
        return out

    for t in range(n):
        asset_px *= np.maximum(1.0 + risk_r[t], 0.1)
        asset_px_hist[t] = asset_px
        if t > 0:
            cw = 1.0 - float(np.sum(cur_w))
            gross_cur = float(np.sum(cur_w))
            b_cost = max(-cw, 0.0) * d_spread
            port_pr = float(np.dot(cur_w, risk_r[t])) + cw * float(cash_r[t]) - b_cost
            eq *= max(1.0 + port_pr, 0.01)
            # Attributed per-asset sleeve return (includes pro-rata margin cost when leveraged)
            for j in range(nc):
                b_j = b_cost * (cur_w[j] / max(gross_cur, 1e-12)) if gross_cur > 1e-12 else 0.0
                sl_r = float(cur_w[j] * risk_r[t, j]) - b_j
                sleeve_eq[j] *= max(1.0 + sl_r, 0.01)
                cum_log_contrib[t, j] = cum_log_contrib[t - 1, j] + math.log(max(1.0 + sl_r, 0.01))
        sleeve_eq_hist[t] = sleeve_eq
        eq_hist[t] = eq

        # Portfolio rolling DD
        p_start = max(0, t - port_dd_window)
        p_peak_rel = int(np.argmax(eq_hist[p_start : t + 1]))
        p_peak_idx = p_start + p_peak_rel
        p_peak = max(float(eq_hist[p_peak_idx]), 1e-12)
        cur_port_dd = 1.0 - eq / p_peak

        # Per-asset rolling DD (both price and sleeve equity)
        a_start = max(0, t - asset_dd_window)
        asset_px_dd = np.zeros(nc, dtype=np.float64)
        asset_sl_dd = np.zeros(nc, dtype=np.float64)
        for j in range(nc):
            pk_px = max(float(np.max(asset_px_hist[a_start : t + 1, j])), 1e-12)
            asset_px_dd[j] = 1.0 - float(asset_px[j]) / pk_px
            pk_sl = max(float(np.max(sleeve_eq_hist[a_start : t + 1, j])), 1e-12)
            asset_sl_dd[j] = 1.0 - float(sleeve_eq[j]) / pk_sl

        # Update stop cooldowns & trailing peaks
        stop_cd = np.maximum(stop_cd - 1, 0)
        if dd_cd > 0:
            dd_cd -= 1
        asset_dd_cd = np.maximum(asset_dd_cd - 1, 0)
        for j in range(nc):
            if cur_w[j] > 0.05 and asset_px[j] > entry_peak_px[j]:
                entry_peak_px[j] = float(asset_px[j])

        # ---- Update portfolio brake state ----
        port_brake_just_triggered = False
        if port_brake_mode in ("hyst", "partial_nonculprit"):
            if cur_port_dd >= port_dd_stop_frac * port_dd_budget:
                if not in_port_brake:
                    n_port_stops += 1
                    port_brake_just_triggered = True
                    if record_diagnostics:
                        contribs = {
                            cols[j]: round((math.exp(cum_log_contrib[t, j] - cum_log_contrib[p_peak_idx, j]) - 1.0) * 100.0, 2)
                            for j in range(nc)
                        }
                        worst_j = min(range(nc), key=lambda jj: contribs[cols[jj]])
                        cur_ep = {
                            "start_date": idx[t].strftime("%Y-%m-%d"),
                            "start_idx": t,
                            "peak_date": idx[p_peak_idx].strftime("%Y-%m-%d"),
                            "dd_at_start": round(cur_port_dd * 100.0, 2),
                            "culprit": cols[worst_j],
                            "contribs": contribs,
                        }
                in_port_brake = True
                dd_cd = dd_cooldown
            elif in_port_brake and cur_port_dd < port_dd_rel_frac * port_dd_budget:
                in_port_brake = False
                if record_diagnostics and cur_ep is not None:
                    cur_ep["end_date"] = idx[t].strftime("%Y-%m-%d")
                    cur_ep["end_idx"] = t
                    cur_ep["days"] = t - cur_ep["start_idx"]
                    port_episodes.append(cur_ep)
                    cur_ep = None

        # Catastrophic portfolio backstop (optional for blends)
        if culprit_port_cap is not None:
            if cur_port_dd >= port_dd_stop_frac * culprit_port_cap:
                in_cat_brake = True
                dd_cd = dd_cooldown
            elif in_cat_brake and cur_port_dd < port_dd_rel_frac * culprit_port_cap:
                in_cat_brake = False

        # ---- Update per-asset brake state ----
        if asset_brake_mode == "culprit_only":
            if port_brake_just_triggered or (in_port_brake and not np.any(culprit_mask)):
                # Attribute drawdown from portfolio peak to t
                dd_contribs = np.array([
                    cum_log_contrib[t, j] - cum_log_contrib[p_peak_idx, j] for j in range(nc)
                ])
                if culprit_use_top1_only:
                    culprit_mask[int(np.argmin(dd_contribs))] = True
                else:
                    for j in range(nc):
                        if dd_contribs[j] <= -culprit_sleeve_thr or asset_sl_dd[j] >= culprit_sleeve_thr:
                            culprit_mask[j] = True
                    if not np.any(culprit_mask):
                        culprit_mask[int(np.argmin(dd_contribs))] = True
            # Also add any additional asset whose own sleeve DD breaches culprit_sleeve_thr while port brake active
            if in_port_brake and not culprit_use_top1_only:
                for j in range(nc):
                    if asset_sl_dd[j] >= port_dd_stop_frac * port_dd_budget:
                        culprit_mask[j] = True
            # When portfolio DD recovers below release, clear culprit locks
            if not in_port_brake:
                culprit_mask[:] = False
            in_asset_brake = culprit_mask.copy()
        elif asset_brake_mode in ("px", "sleeve", "sleeve_pxheal"):
            cur_a_dd = asset_px_dd if asset_brake_mode == "px" else asset_sl_dd
            for j in range(nc):
                if asset_vol_norm_mult is not None:
                    v_ref = float(rv252[t, j]) if np.isfinite(rv252[t, j]) else 0.16
                    stop_thr_j = max(0.06, asset_vol_norm_mult * v_ref)
                    rel_thr_j = (asset_dd_rel_frac / max(asset_dd_stop_frac, 1e-6)) * stop_thr_j
                else:
                    stop_thr_j = asset_dd_stop_frac * asset_dd_budget
                    rel_thr_j = asset_dd_rel_frac * asset_dd_budget

                if cur_a_dd[j] >= stop_thr_j:
                    if not in_asset_brake[j]:
                        n_asset_stops += 1
                    in_asset_brake[j] = True
                    asset_dd_cd[j] = asset_dd_cooldown
                elif in_asset_brake[j]:
                    healed = cur_a_dd[j] < rel_thr_j
                    if not healed and asset_brake_mode == "sleeve_pxheal":
                        # Release early if underlying asset breaks to a new pxheal_high_win high
                        h_start = max(0, t - pxheal_high_win)
                        if t > h_start and asset_px[j] >= float(np.max(asset_px_hist[h_start : t + 1, j])) - 1e-12:
                            if np.isfinite(sc_np[t, j]) and sc_np[t, j] > entry_thr:
                                healed = True
                    if healed:
                        in_asset_brake[j] = False

        # Compute portfolio scale
        if port_brake_mode == "hyst":
            port_scale = _compute_dd_scale_from_dd(cur_port_dd, port_dd_budget, dd_cd, in_port_brake)
        elif port_brake_mode == "partial_nonculprit":
            if in_cat_brake:
                port_scale = 0.0
            elif in_port_brake:
                port_scale = partial_alt_scale
            else:
                port_scale = _compute_dd_scale_from_dd(cur_port_dd, port_dd_budget, dd_cd, False)
        else:  # "none"
            if in_cat_brake:
                port_scale = 0.0
            elif port_soft_ramp:
                port_scale = _compute_dd_scale_from_dd(cur_port_dd, port_dd_budget, dd_cd if culprit_port_cap is not None else 0, False)
            else:
                port_scale = 1.0

        # Compute per-asset scale
        asset_scale = np.ones(nc, dtype=np.float64)
        if asset_brake_mode != "none":
            cur_a_dd = asset_px_dd if asset_brake_mode == "px" else asset_sl_dd
            for j in range(nc):
                if in_asset_brake[j]:
                    asset_scale[j] = 0.0
                elif asset_soft_ramp and asset_brake_mode != "culprit_only":
                    bud_j = (
                        (asset_vol_norm_mult * float(rv252[t, j]) / max(asset_dd_stop_frac, 1e-6))
                        if (asset_vol_norm_mult is not None and np.isfinite(rv252[t, j]))
                        else asset_dd_budget
                    )
                    asset_scale[j] = _compute_dd_scale_from_dd(cur_a_dd[j], max(bud_j, 0.08), int(asset_dd_cd[j]), False)
                elif asset_dd_cd[j] > 0:
                    asset_scale[j] = 0.20

        # Determine blocked mask for _desired() rotation
        blocked_for_des = np.zeros(nc, dtype=bool)
        if asset_exclude_on_rebal and asset_brake_mode != "none":
            blocked_for_des = in_asset_brake.copy()

        # Rebalance & trailing-stop triggers
        is_sched = (t == 0) or (t % base_interval == 0)
        trigger = is_sched
        stopped_any = False
        for j in range(nc):
            if cur_w[j] > 0.05 and stop_cd[j] == 0:
                pos_dd = 1.0 - float(asset_px[j]) / max(entry_peak_px[j], 1e-12)
                if pos_dd >= stop_loss_pct:
                    active_w_raw[j] = 0.0
                    stop_cd[j] = max(1, stop_cooldown)
                    stopped_any = True
                    n_trail_stops += 1

        # Exact Stage 12/13 GlobalCD behavior for trailing stops
        if stopped_any:
            active_w_raw[:] = 0.0
        elif trigger and not np.any(stop_cd > 0):
            active_w_raw = _desired(t, blocked_for_des)

        # Combine scales per asset
        w_new = np.zeros(nc, dtype=np.float64)
        for j in range(nc):
            if stop_cd[j] > 0 or active_w_raw[j] <= 0.0:
                continue
            if blend_alpha is not None:
                sc_j = blend_alpha * port_scale + (1.0 - blend_alpha) * float(asset_scale[j])
                # Hard catastrophic stop still overrides blend
                if in_cat_brake:
                    sc_j = 0.0
            elif port_brake_mode == "partial_nonculprit":
                # If culprit/braked asset -> 0.0; else -> partial_alt_scale when in_port_brake
                if in_cat_brake:
                    sc_j = 0.0
                elif asset_brake_mode != "none" and in_asset_brake[j]:
                    sc_j = 0.0
                else:
                    sc_j = port_scale
            else:
                sc_j = port_scale * float(asset_scale[j])

            if sc_j <= 0.0:
                continue

            v_sh = float(rv_shock[t, j])
            wt = min(float(active_w_raw[j]), gap_vol_cap / max(v_sh, 0.05))
            if (
                port_brake_mode == "hyst"
                and cur_port_dd > 0.30 * port_dd_budget
                and dd_cd == 0
                and not in_port_brake
                and blend_alpha is None
            ):
                wt = min(wt * sc_j, max((port_dd_budget - cur_port_dd) * 3.2, 0.05) / max(v_sh, 0.05))
            else:
                wt *= sc_j
            wt *= pe_mult[t, j]
            w_new[j] = float(np.clip(wt, 0.0, max_gross if j < n_core else extra_cap))

        tot_w = float(w_new.sum())
        if tot_w > max_gross:
            w_new *= max_gross / tot_w

        # If asset brake fired mid-cycle and left us in Cash while another asset qualifies, wait for next trigger
        # (no intra-cycle churn unless triggered — matches Stage 12/13)
        if (not trigger) and (not stopped_any) and float(np.sum(np.abs(w_new - cur_w))) < 0.08 and float(np.sum(w_new)) > 0.0:
            w_new = cur_w.copy()

        trade_l1 = float(np.sum(np.abs(w_new - cur_w)))
        for j in range(nc):
            if w_new[j] > 0.05 and cur_w[j] <= 0.05:
                entry_peak_px[j] = float(asset_px[j])
        if t > 0 and trade_l1 > 0:
            eq *= max(1.0 - trade_l1 * tx_rate, 0.01)
            eq_hist[t] = eq
        cur_w = w_new
        weights[t] = cur_w

        port_brake_hist[t] = in_port_brake or in_cat_brake
        any_asset_brake_hist[t] = bool(np.any(in_asset_brake))
        if (bool(np.any(in_asset_brake)) or in_port_brake) and float(np.sum(cur_w)) > 0.05:
            alt_invested_while_braked[t] = True

    if record_diagnostics and cur_ep is not None:
        cur_ep["end_date"] = idx[-1].strftime("%Y-%m-%d")
        cur_ep["end_idx"] = n - 1
        cur_ep["days"] = (n - 1) - cur_ep["start_idx"]
        cur_ep["ongoing"] = True
        port_episodes.append(cur_ep)

    w_df = pd.DataFrame(weights, index=idx, columns=cols)
    rb = run_custom_backtest(w_df, rets_all[cols], cash_ret, spy_orig, cost_bps, borrow_spread_bps, max_gross=max_gross)
    rb["weights_df"] = w_df
    rb["daily_net"] = rb["equity"].pct_change().fillna(0.0).to_numpy(dtype=np.float64)
    gross = w_df.sum(axis=1).to_numpy(dtype=np.float64)
    rb["cash_pct"] = round(float(np.mean(gross <= 0.01) * 100.0), 1)
    rb["max_cash_d"] = _max_cash_streak(gross, 0.01)
    mask26 = idx.year == 2026
    rb["cash_26_pct"] = round(float(np.mean(gross[mask26] <= 0.01) * 100.0), 1) if np.any(mask26) else 0.0
    rb["port_brk_pct"] = round(float(np.mean(port_brake_hist) * 100.0), 1)
    rb["any_a_brk_pct"] = round(float(np.mean(any_asset_brake_hist) * 100.0), 1)
    rb["alt_inv_pct"] = round(float(np.mean(alt_invested_while_braked) * 100.0), 1)
    rb["max_uw"] = _max_underwater_days(rb["equity"].to_numpy(dtype=np.float64))
    rb["n_port_stops"] = n_port_stops
    rb["n_asset_stops"] = n_asset_stops
    rb["n_trail_stops"] = n_trail_stops
    rb["port_episodes"] = port_episodes
    for yr in [2008, 2011, 2018, 2020, 2022, 2024, 2025, 2026]:
        ey = rb["equity"].loc[f"{yr}-01-01":f"{yr}-12-31"]
        rb[f"ret_{yr}"] = round(float((ey.iloc[-1] / ey.iloc[0] - 1.0) * 100.0), 1) if len(ey) >= 2 else 0.0
    return rb


def main() -> int:
    t0 = time.time()
    ds = pd.read_pickle(DATA_DIR / "feature_dataset.pkl")
    s6 = pd.read_pickle(DATA_DIR / "stage6_outputs.pkl")
    rets, cash_ret, X_full = ds["returns"], ds["cash_ret"], ds["features"]
    grid = rets.index
    idx08 = rets.loc["2008-01-02":].index
    rf_s = cash_ret.reindex(idx08).fillna(0.0)
    rf_arr = rf_s.to_numpy(dtype=np.float64)

    macro_blocks = ["macro_pmi_earn", "rates_liq_credit", "commodities_fx", "vol_contango", "granger"]
    macro_cols = list(dict.fromkeys([c for bk in macro_blocks for c in ds["blocks"][bk].columns if c in X_full.columns]))
    X_macro = X_full[macro_cols].apply(pd.to_numeric, errors="coerce")

    core = ["RSP", "GLD", "TLT"]
    cols = core + ["XLE"]
    rets_all = pd.DataFrame({
        "RSP": _read_tr_ret("RSP", grid),
        "GLD": rets["GLD"],
        "TLT": rets["TLT"],
        "XLE": _read_tr_ret("XLE", grid),
    }, index=grid)
    xle_px = _read_tr_px("XLE", grid)
    pe50_all = pd.DataFrame({
        "RSP": rolling_price_perm_entropy((1.0 + rets_all["RSP"].fillna(0.0)).cumprod(), 50, 3),
        "GLD": rolling_price_perm_entropy(ds["prices"]["GLD"], 50, 3),
        "TLT": rolling_price_perm_entropy(ds["prices"]["TLT"], 50, 3),
        "XLE": rolling_price_perm_entropy(xle_px, 50, 3),
    }, index=grid)

    scores_all = s6["preds"]["Blend_Champ+MoESoft"].rename(columns={"SPY": "RSP"}).reindex(grid).copy()
    scores_all["XLE"], _ = _build_candidate_signals("XLE", rets_all["XLE"], xle_px, cash_ret, X_macro, grid)

    # Exact Stage 13 DSV 0.75x floor
    dsv_base = s6["ssm_dsv"].rename(columns={"SPY": "RSP"}).reindex(grid).copy()
    dn_xle = np.minimum(rets_all["XLE"].fillna(0.0) - cash_ret.fillna(0.0), 0.0)
    dsv_base["XLE"] = (dn_xle.ewm(span=63, min_periods=21).std() * math.sqrt(252.0) * math.sqrt(2.0)).clip(lower=0.035)
    rdsv_21 = pd.DataFrame(index=grid)
    rdsv_63 = pd.DataFrame(index=grid)
    for s in cols:
        dn = np.minimum(rets_all[s].fillna(0.0) - cash_ret.fillna(0.0), 0.0)
        rdsv_21[s] = (dn.ewm(span=21, min_periods=10).std() * math.sqrt(252.0) * math.sqrt(2.0)).clip(lower=0.035)
        rdsv_63[s] = (dn.ewm(span=63, min_periods=21).std() * math.sqrt(252.0) * math.sqrt(2.0)).clip(lower=0.035)
    dsv_s13 = np.maximum(dsv_base, 0.75 * np.maximum(rdsv_21, rdsv_63))

    cpi_yoy = X_full["cpi_yoy"].reindex(idx08)
    cpi_acc = X_full["cpi_accel_6m"].reindex(idx08)
    cpi3_acc = ((cpi_yoy > 0.03) & (cpi_acc > 0.0)).fillna(False).to_numpy()

    variants: list[tuple[str, str, dict[str, Any]]] = [
        # ---- BASELINE & REFERENCES ----
        ("BASE_S13_PortHyst_88_60", "BASE", dict(port_brake_mode="hyst", asset_brake_mode="none")),
        ("REF_NO_DD_BRAKE_PureTrail10", "REF", dict(port_brake_mode="none", port_soft_ramp=False, asset_brake_mode="none")),
        ("REF_PortSoftRampOnly_NoStop", "REF", dict(port_brake_mode="none", port_soft_ramp=True, asset_brake_mode="none")),
        ("REF_PortHyst_Budget18%", "REF", dict(port_brake_mode="hyst", port_dd_budget=0.18, asset_brake_mode="none")),
        ("REF_PortHyst_Budget22%", "REF", dict(port_brake_mode="hyst", port_dd_budget=0.22, asset_brake_mode="none")),
        ("REF_PortHyst_126d", "REF", dict(port_brake_mode="hyst", port_dd_window=126, asset_brake_mode="none")),

        # ---- FAMILY A: PER-ASSET UNDERLYING PRICE DD BRAKE (REPLACES PORT BRAKE) ----
        ("A_AssetPx_10%_NoPortRamp", "A_Px", dict(port_brake_mode="none", port_soft_ramp=False, asset_brake_mode="px", asset_dd_budget=0.10/0.88, asset_dd_window=252)),
        ("A_AssetPx_12.8%_NoPortRamp", "A_Px", dict(port_brake_mode="none", port_soft_ramp=False, asset_brake_mode="px", asset_dd_budget=0.145, asset_dd_window=252)),
        ("A_AssetPx_15%_NoPortRamp", "A_Px", dict(port_brake_mode="none", port_soft_ramp=False, asset_brake_mode="px", asset_dd_budget=0.15/0.88, asset_dd_window=252)),
        ("A_AssetPx_18%_NoPortRamp", "A_Px", dict(port_brake_mode="none", port_soft_ramp=False, asset_brake_mode="px", asset_dd_budget=0.18/0.88, asset_dd_window=252)),
        ("A_AssetPx_20%_NoPortRamp", "A_Px", dict(port_brake_mode="none", port_soft_ramp=False, asset_brake_mode="px", asset_dd_budget=0.20/0.88, asset_dd_window=252)),
        ("A_AssetPx_12.8%_NoRotate", "A_Px", dict(port_brake_mode="none", port_soft_ramp=False, asset_brake_mode="px", asset_dd_budget=0.145, asset_exclude_on_rebal=False)),
        ("A_AssetPx_12.8%_SoftRamp", "A_Px", dict(port_brake_mode="none", port_soft_ramp=False, asset_brake_mode="px", asset_dd_budget=0.145, asset_soft_ramp=True)),
        ("A_AssetPx_VolNorm_0.75x", "A_Px", dict(port_brake_mode="none", port_soft_ramp=False, asset_brake_mode="px", asset_vol_norm_mult=0.75)),
        ("A_AssetPx_VolNorm_1.00x", "A_Px", dict(port_brake_mode="none", port_soft_ramp=False, asset_brake_mode="px", asset_vol_norm_mult=1.00)),
        ("A_AssetPx_12.8%_Win126d", "A_Px", dict(port_brake_mode="none", port_soft_ramp=False, asset_brake_mode="px", asset_dd_budget=0.145, asset_dd_window=126)),
        ("A_AssetPx_12.8%_PlusPortRamp", "A_Px", dict(port_brake_mode="none", port_soft_ramp=True, asset_brake_mode="px", asset_dd_budget=0.145)),

        # ---- FAMILY B: PER-ASSET ATTRIBUTED SLEEVE EQUITY DD BRAKE (REPLACES PORT BRAKE) ----
        ("B_SleeveEq_8%_NoPortRamp", "B_Sleeve", dict(port_brake_mode="none", port_soft_ramp=False, asset_brake_mode="sleeve", asset_dd_budget=0.08/0.88, asset_dd_window=252)),
        ("B_SleeveEq_10%_NoPortRamp", "B_Sleeve", dict(port_brake_mode="none", port_soft_ramp=False, asset_brake_mode="sleeve", asset_dd_budget=0.10/0.88, asset_dd_window=252)),
        ("B_SleeveEq_12.8%_NoPortRamp", "B_Sleeve", dict(port_brake_mode="none", port_soft_ramp=False, asset_brake_mode="sleeve", asset_dd_budget=0.145, asset_dd_window=252)),
        ("B_SleeveEq_12.8%_NoRotate", "B_Sleeve", dict(port_brake_mode="none", port_soft_ramp=False, asset_brake_mode="sleeve", asset_dd_budget=0.145, asset_exclude_on_rebal=False)),
        ("B_SleeveEq_12.8%_SoftRamp", "B_Sleeve", dict(port_brake_mode="none", port_soft_ramp=False, asset_brake_mode="sleeve", asset_dd_budget=0.145, asset_soft_ramp=True)),
        ("B_SleeveEq_12.8%_PlusPortRamp", "B_Sleeve", dict(port_brake_mode="none", port_soft_ramp=True, asset_brake_mode="sleeve", asset_dd_budget=0.145)),
        ("B_SleeveEq_12.8%_Win126d", "B_Sleeve", dict(port_brake_mode="none", port_soft_ramp=False, asset_brake_mode="sleeve", asset_dd_budget=0.145, asset_dd_window=126)),
        ("B_SleeveEq_12.8%_Win189d", "B_Sleeve", dict(port_brake_mode="none", port_soft_ramp=False, asset_brake_mode="sleeve", asset_dd_budget=0.145, asset_dd_window=189)),
        ("B_SleeveEq_12.8%_PxHeal63d", "B_Sleeve", dict(port_brake_mode="none", port_soft_ramp=False, asset_brake_mode="sleeve_pxheal", asset_dd_budget=0.145, pxheal_high_win=63)),
        ("B_SleeveEq_12.8%_PxHeal126d", "B_Sleeve", dict(port_brake_mode="none", port_soft_ramp=False, asset_brake_mode="sleeve_pxheal", asset_dd_budget=0.145, pxheal_high_win=126)),

        # ---- FAMILY C1: TWO-TIER (PER-ASSET BRAKE + WIDER CATASTROPHIC PORTFOLIO CAP) ----
        ("C1_Slv12.8%+PortCap16%", "C1_TwoTier", dict(port_brake_mode="none", port_soft_ramp=True, asset_brake_mode="sleeve", asset_dd_budget=0.145, culprit_port_cap=0.16/0.88)),
        ("C1_Slv12.8%+PortCap18%", "C1_TwoTier", dict(port_brake_mode="none", port_soft_ramp=True, asset_brake_mode="sleeve", asset_dd_budget=0.145, culprit_port_cap=0.18/0.88)),
        ("C1_Slv12.8%+PortCap20%", "C1_TwoTier", dict(port_brake_mode="none", port_soft_ramp=True, asset_brake_mode="sleeve", asset_dd_budget=0.145, culprit_port_cap=0.20/0.88)),
        ("C1_Slv12.8%+PortCap22%", "C1_TwoTier", dict(port_brake_mode="none", port_soft_ramp=True, asset_brake_mode="sleeve", asset_dd_budget=0.145, culprit_port_cap=0.22/0.88)),
        ("C1_Slv12.8%+PortCap25%", "C1_TwoTier", dict(port_brake_mode="none", port_soft_ramp=True, asset_brake_mode="sleeve", asset_dd_budget=0.145, culprit_port_cap=0.25/0.88)),
        ("C1_Slv10%+PortCap18%", "C1_TwoTier", dict(port_brake_mode="none", port_soft_ramp=True, asset_brake_mode="sleeve", asset_dd_budget=0.10/0.88, culprit_port_cap=0.18/0.88)),
        ("C1_Slv10%+PortCap20%", "C1_TwoTier", dict(port_brake_mode="none", port_soft_ramp=True, asset_brake_mode="sleeve", asset_dd_budget=0.10/0.88, culprit_port_cap=0.20/0.88)),
        ("C1_Px12.8%+PortCap18%", "C1_TwoTier", dict(port_brake_mode="none", port_soft_ramp=True, asset_brake_mode="px", asset_dd_budget=0.145, culprit_port_cap=0.18/0.88)),
        ("C1_Px12.8%+PortCap20%", "C1_TwoTier", dict(port_brake_mode="none", port_soft_ramp=True, asset_brake_mode="px", asset_dd_budget=0.145, culprit_port_cap=0.20/0.88)),
        ("C1_Px15%+PortCap18%", "C1_TwoTier", dict(port_brake_mode="none", port_soft_ramp=True, asset_brake_mode="px", asset_dd_budget=0.15/0.88, culprit_port_cap=0.18/0.88)),
        ("C1_Px15%+PortCap20%", "C1_TwoTier", dict(port_brake_mode="none", port_soft_ramp=True, asset_brake_mode="px", asset_dd_budget=0.15/0.88, culprit_port_cap=0.20/0.88)),

        # ---- FAMILY C2: SOFT BLENDED SIZING (ALPHA * PORT + (1-ALPHA) * ASSET) ----
        ("C2_Blend50_Port+Slv12.8%", "C2_Blend", dict(port_brake_mode="hyst", asset_brake_mode="sleeve", asset_dd_budget=0.145, blend_alpha=0.50)),
        ("C2_Blend30_Port+Slv12.8%", "C2_Blend", dict(port_brake_mode="hyst", asset_brake_mode="sleeve", asset_dd_budget=0.145, blend_alpha=0.30)),
        ("C2_Blend70_Port+Slv12.8%", "C2_Blend", dict(port_brake_mode="hyst", asset_brake_mode="sleeve", asset_dd_budget=0.145, blend_alpha=0.70)),
        ("C2_Blend50_Port+Px12.8%", "C2_Blend", dict(port_brake_mode="hyst", asset_brake_mode="px", asset_dd_budget=0.145, blend_alpha=0.50)),
        ("C2_Blend30_Port+Px12.8%", "C2_Blend", dict(port_brake_mode="hyst", asset_brake_mode="px", asset_dd_budget=0.145, blend_alpha=0.30)),
        ("C2_Blend50_Port+Slv12.8%+Cap20%", "C2_Blend", dict(port_brake_mode="hyst", asset_brake_mode="sleeve", asset_dd_budget=0.145, blend_alpha=0.50, culprit_port_cap=0.20/0.88)),

        # ---- FAMILY C3: CULPRIT-ONLY EXCLUSION WHEN PORTFOLIO BRAKE TRIGGERS ----
        ("C3_CulpritOnly_Alt1.00x", "C3_Culprit", dict(port_brake_mode="partial_nonculprit", asset_brake_mode="culprit_only", partial_alt_scale=1.00, culprit_use_top1_only=True)),
        ("C3_CulpritOnly_Alt0.75x", "C3_Culprit", dict(port_brake_mode="partial_nonculprit", asset_brake_mode="culprit_only", partial_alt_scale=0.75, culprit_use_top1_only=True)),
        ("C3_CulpritOnly_Alt0.50x", "C3_Culprit", dict(port_brake_mode="partial_nonculprit", asset_brake_mode="culprit_only", partial_alt_scale=0.50, culprit_use_top1_only=True)),
        ("C3_CulpritOnly_Alt0.35x", "C3_Culprit", dict(port_brake_mode="partial_nonculprit", asset_brake_mode="culprit_only", partial_alt_scale=0.35, culprit_use_top1_only=True)),
        ("C3_Culprit5%_Alt1.00x", "C3_Culprit", dict(port_brake_mode="partial_nonculprit", asset_brake_mode="culprit_only", partial_alt_scale=1.00, culprit_sleeve_thr=0.05)),
        ("C3_Culprit5%_Alt0.50x", "C3_Culprit", dict(port_brake_mode="partial_nonculprit", asset_brake_mode="culprit_only", partial_alt_scale=0.50, culprit_sleeve_thr=0.05)),
        ("C3_CulpritOnly_Alt0.50x+Cap18%", "C3_Culprit", dict(port_brake_mode="partial_nonculprit", asset_brake_mode="culprit_only", partial_alt_scale=0.50, culprit_use_top1_only=True, culprit_port_cap=0.18/0.88)),
        ("C3_CulpritOnly_Alt0.50x+Cap20%", "C3_Culprit", dict(port_brake_mode="partial_nonculprit", asset_brake_mode="culprit_only", partial_alt_scale=0.50, culprit_use_top1_only=True, culprit_port_cap=0.20/0.88)),
        ("C3_CulpritOnly_Alt0.75x+Cap20%", "C3_Culprit", dict(port_brake_mode="partial_nonculprit", asset_brake_mode="culprit_only", partial_alt_scale=0.75, culprit_use_top1_only=True, culprit_port_cap=0.20/0.88)),
        ("C3_CulpritOnly_Alt1.00x+Cap20%", "C3_Culprit", dict(port_brake_mode="partial_nonculprit", asset_brake_mode="culprit_only", partial_alt_scale=1.00, culprit_use_top1_only=True, culprit_port_cap=0.20/0.88)),
        ("C3_CulpritOnly_Alt1.00x+Cap18%", "C3_Culprit", dict(port_brake_mode="partial_nonculprit", asset_brake_mode="culprit_only", partial_alt_scale=1.00, culprit_use_top1_only=True, culprit_port_cap=0.18/0.88)),
        ("C3_Culprit5%_Alt1.00x+Cap18%", "C3_Culprit", dict(port_brake_mode="partial_nonculprit", asset_brake_mode="culprit_only", partial_alt_scale=1.00, culprit_sleeve_thr=0.05, culprit_port_cap=0.18/0.88)),
        ("C3_Culprit5%_Alt0.75x+Cap18%", "C3_Culprit", dict(port_brake_mode="partial_nonculprit", asset_brake_mode="culprit_only", partial_alt_scale=0.75, culprit_sleeve_thr=0.05, culprit_port_cap=0.18/0.88)),
        ("C3_Culprit5%_Alt0.75x+Cap20%", "C3_Culprit", dict(port_brake_mode="partial_nonculprit", asset_brake_mode="culprit_only", partial_alt_scale=0.75, culprit_sleeve_thr=0.05, culprit_port_cap=0.20/0.88)),
        ("C3_Culprit5%_Alt0.50x+Cap18%", "C3_Culprit", dict(port_brake_mode="partial_nonculprit", asset_brake_mode="culprit_only", partial_alt_scale=0.50, culprit_sleeve_thr=0.05, culprit_port_cap=0.18/0.88)),

        # ---- FAMILY C4: INTERSECTION (PORT AND ASSET BRAKE) ----
        ("C4_AND_Port+Slv12.8%", "C4_AND", dict(port_brake_mode="hyst", asset_brake_mode="sleeve", asset_dd_budget=0.145)),
        ("C4_AND_Port+Px12.8%", "C4_AND", dict(port_brake_mode="hyst", asset_brake_mode="px", asset_dd_budget=0.145)),
    ]

    rows = []
    results_map: dict[str, dict[str, Any]] = {}
    base_ret = None
    for name, fam, kwargs in variants:
        rb = simulate_dd_variants(
            scores_all, dsv_s13, rets_all, cash_ret, X_full, pe50_all, rets["SPY"],
            core_cols=core, extra_cols=["XLE"],
            pair_corr_thr=0.10, pair_corr_win=126, gate_single_mask=cpi3_acc,
            score_power=2.0, use_div_boost=True,
            record_diagnostics=(name == "BASE_S13_PortHyst_88_60"),
            **kwargs,
        )
        results_map[name] = rb
        m = rb["metrics"]
        w = rb["weights_df"]
        r = rb["daily_net"]
        if base_ret is None:
            base_ret = r
            pv = 1.0
            d_srt = 0.0
        else:
            d_srt, pv, _, _ = _block_bootstrap_diff(r, base_ret, rf_arr, B=2000, block=21, seed=42)
        m0816 = run_custom_backtest(w.loc["2008":"2016"], rets_all[cols], cash_ret, rets["SPY"], 5.0, 100.0)["metrics"]
        m1726 = run_custom_backtest(w.loc["2017":"2026"], rets_all[cols], cash_ret, rets["SPY"], 5.0, 100.0)["metrics"]
        m1526 = run_custom_backtest(w.loc["2015":"2026"], rets_all[cols], cash_ret, rets["SPY"], 5.0, 100.0)["metrics"]
        m10bps = run_custom_backtest(w, rets_all[cols], cash_ret, rets["SPY"], 10.0, 100.0)["metrics"]
        ex26 = _compute_ex_years_sortino(rb["equity"], rf_s, (2026,))
        rows.append({
            "fam": fam,
            "variant": name,
            "SRt": m["sortino"],
            "d_SRt": round(m["sortino"] - results_map["BASE_S13_PortHyst_88_60"]["metrics"]["sortino"], 3),
            "p": round(pv, 3),
            "Shp": m["sharpe"],
            "CAGR": round(m["cagr"] * 100, 2),
            "MaxDD": round(m["max_dd"] * 100, 2),
            "Calmar": round(m["cagr"] / max(abs(m["max_dd"]), 1e-6), 2),
            "W1d": round(float(np.min(r) * 100), 2),
            "S_08_16": m0816["sortino"],
            "S_17_26": m1726["sortino"],
            "S_15_26": m1526["sortino"],
            "S_ex26": ex26,
            "S_10bps": m10bps["sortino"],
            "Turn": m["ann_turnover"],
            "Cash%": rb["cash_pct"],
            "MaxCsD": rb["max_cash_d"],
            "Csh26%": rb["cash_26_pct"],
            "AltInv%": rb["alt_inv_pct"],
            "MaxUW": rb["max_uw"],
            "PStp": rb["n_port_stops"],
            "AStp": rb["n_asset_stops"],
            "R08": rb["ret_2008"],
            "R18": rb["ret_2018"],
            "R20": rb["ret_2020"],
            "R22": rb["ret_2022"],
            "R25": rb["ret_2025"],
            "R26": rb["ret_2026"],
        })

    df = pd.DataFrame(rows).sort_values("SRt", ascending=False)
    out_csv = RES_DIR / "stage15_per_asset_dd_brake.csv"
    df.to_csv(out_csv, index=False)

    print(f"=== Stage 15: Per-Asset vs Portfolio vs Blended DD Brake ({time.time()-t0:.1f}s) ===")
    cols_show = [
        "fam", "variant", "SRt", "d_SRt", "p", "Shp", "CAGR", "MaxDD", "Calmar",
        "S_08_16", "S_17_26", "S_ex26", "S_10bps", "Turn", "Cash%", "MaxCsD", "Csh26%", "AltInv%", "MaxUW", "R22", "R26",
    ]
    print(df[cols_show].to_string(index=False))

    # Episode-by-episode diagnostic of every Stage 13 DD-brake lock
    base_rb = results_map["BASE_S13_PortHyst_88_60"]
    print("\n=== Stage 13 Historical Portfolio DD-Brake Episodes (What Did Other Assets Do?) ===")
    top_pick_names = [
        "BASE_S13_PortHyst_88_60",
        "REF_NO_DD_BRAKE_PureTrail10",
    ]
    # Pick best from each non-base family
    for f in ["A_Px", "B_Sleeve", "C1_TwoTier", "C2_Blend", "C3_Culprit", "C4_AND"]:
        sub = df[df["fam"] == f]
        if len(sub) > 0:
            top_pick_names.append(str(sub.iloc[0]["variant"]))

    ep_rows = []
    for ep in base_rb["port_episodes"]:
        s_dt = ep["start_date"]
        e_dt = ep["end_date"]
        rec: dict[str, Any] = {
            "start": s_dt,
            "end": e_dt,
            "days": ep["days"],
            "culprit": ep["culprit"],
            "dd0%": ep["dd_at_start"],
        }
        for sym in cols:
            r_seg = rets_all[sym].loc[s_dt:e_dt].fillna(0.0)
            rec[f"{sym}%"] = round(float(((1.0 + r_seg).prod() - 1.0) * 100.0), 1)
        cash_seg = cash_ret.loc[s_dt:e_dt].fillna(0.0)
        rec["Cash%"] = round(float(((1.0 + cash_seg).prod() - 1.0) * 100.0), 1)
        for nm in top_pick_names:
            eq_seg = results_map[nm]["equity"].loc[s_dt:e_dt]
            short = nm.split("_")[0] + "_" + nm.split("_")[1][:6]
            if nm == "BASE_S13_PortHyst_88_60":
                short = "S13"
            elif nm == "REF_NO_DD_BRAKE_PureTrail10":
                short = "NoBrk"
            rec[f"pt_{short}%"] = round(float((eq_seg.iloc[-1] / eq_seg.iloc[0] - 1.0) * 100.0), 1) if len(eq_seg) >= 2 else 0.0
        ep_rows.append(rec)

    ep_df = pd.DataFrame(ep_rows)
    ep_df.to_csv(RES_DIR / "stage15_dd_brake_episodes.csv", index=False)
    print(ep_df.to_string(index=False))

    # Print year-by-year comparison for baseline + best per family
    print("\n=== Best Per Family — Full Key Year Returns & Current Status ===")
    print(df[df["variant"].isin(top_pick_names)][[
        "variant", "SRt", "Shp", "CAGR", "MaxDD", "W1d", "S_08_16", "S_17_26", "S_ex26",
        "Cash%", "MaxCsD", "Csh26%", "AltInv%", "R08", "R18", "R20", "R22", "R25", "R26",
    ]].to_string(index=False))

    return 0


if __name__ == "__main__":
    sys.exit(main())
