"""Stage 15b: Clean Follow-Up on Stage 15 Per-Asset DD Brake Findings.

Investigates 4 specific questions surfaced by Stage 15:
1. Reconcile exact Stage 13 baseline (1.955 vs 1.975 — check `eq_hist[t]` tx-cost update
   and `rel_frac` boundary parity with stage12_single_vs_top2_gate.py).
2. Full plateau sweep of `SleeveEq` threshold (6%..16%) WITH `PortSoftRamp` ON
   (in Stage 15, `Slv10% + PortSoftRamp` hit 1.885 with 63d max cash lock vs 227d,
   so check if it's a smooth plateau or a single-point spike).
3. Why did `C3_CulpritOnly` blow out MaxDD to -28.8%? (Because exiting the soft ramp
   jumped scale from ~0.10 -> 0.75!) Test clean non-jumping Culprit-Only and
   "strong-trend escape hatch" rules during an active portfolio DD brake:
   - Only non-culprit assets with `score > thr` (0.20/0.30/0.40/0.48) OR `px > SMA126/200`
     OR `asset_252d_dd < 5%` may trade at `scale = 0.25x / 0.50x / 0.75x`.
   - Also test a **clean two-tier** where `port_dd_budget` keeps protecting equity,
     plus `ex-2022` / `ex-2026` / `ex-22&26` anti-overfitting audit.
4. Check `SleeveEq` + `2022` mechanics (what S13 vs Slv10% held in 2022 and 2026,
   and whether `XLE` fallback triggered when core assets were braked).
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
from stage12_single_vs_top2_gate import simulate_gated_top2
from stage15_per_asset_dd_brake import (
    _compute_dd_scale_from_dd,
    _compute_ex_years_sortino,
    _max_cash_streak,
    _max_underwater_days,
    simulate_dd_variants,
)

ROOT = SRC_DIR.parents[0]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"


def simulate_escape_hatch(
    scores_all: pd.DataFrame,
    dsv_all: pd.DataFrame,
    rets_all: pd.DataFrame,
    cash_ret: pd.Series,
    X_full: pd.DataFrame,
    pe50_all: pd.DataFrame,
    spy_orig: pd.Series,
    *,
    # Base: exact Stage 13 portfolio DD brake (-12.76% / -8.70%)
    mode: str = "s13_base",
    # For mode="escape_hatch": while in_port_brake, allow non-culprit asset j if it clears gate
    escape_scale: float = 0.50,
    escape_score_thr: float = 0.08,   # e.g. 0.08 (any signal), 0.25, 0.35, 0.48 (high conviction)
    escape_sma_win: int | None = None,# e.g. 126 or 200 (must be > SMA)
    escape_max_px_dd: float | None = None, # e.g. 0.05 (must be within 5% of 252d high)
    escape_cap_port_dd: float | None = 0.18, # hard stop everything if portfolio DD hits this
    escape_exclude_culprit_mode: str = "top1", # "top1" | "neg_contrib" | "sleeve_dd5" | "sleeve_dd10"
    escape_allow_reset_peak_on_exit: bool = False, # compare with/without re-anchoring peak
    # Stage 13 exact defaults
    gate_single_mask: np.ndarray | None = None,
    pair_corr_thr: float = 0.10,
    pair_corr_win: int = 126,
    score_power: float = 2.0,
    use_div_boost: bool = True,
    core_cols: list[str] = ["RSP", "GLD", "TLT"],
    extra_cols: list[str] = ["XLE"],
    port_dd_budget: float = 0.145,
    port_dd_stop_frac: float = 0.88,
    port_dd_rel_frac: float = 0.60,
    port_dd_window: int = 252,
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
    respect_soft_ramp_on_escape: bool = False,
    per_asset_sleeve_lock: bool = False,
    sleeve_dd_stop: float = 0.10,
    sleeve_dd_rel: float = 0.068,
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
    rv_shock = np.maximum(np.maximum(rv5, rv21), 0.05)

    # Full price series for SMA trend checks (strictly causal)
    px_full = (1.0 + r_full).cumprod()
    sma_ok = np.ones((n, nc), dtype=bool)
    if escape_sma_win is not None:
        sma_df = px_full.rolling(escape_sma_win, min_periods=max(21, escape_sma_win // 3)).mean()
        sma_ok = (px_full > sma_df).reindex(idx).fillna(False).to_numpy(dtype=bool)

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
    asset_px_hist = np.ones((n, nc), dtype=np.float64)
    sleeve_eq_hist = np.ones((n, nc), dtype=np.float64)
    cum_log_contrib = np.zeros((n, nc), dtype=np.float64)
    alt_inv_hist = np.zeros(n, dtype=bool)

    eq = 1.0
    sleeve_eq = np.ones(nc, dtype=np.float64)
    asset_px = np.ones(nc, dtype=np.float64)
    entry_peak_px = np.ones(nc, dtype=np.float64)
    cur_w = np.zeros(nc, dtype=np.float64)
    stop_cd = np.zeros(nc, dtype=int)
    active_w_raw = np.zeros(nc, dtype=np.float64)
    dd_cd = 0
    in_port_brake = False
    in_cat_brake = False
    culprit_mask = np.zeros(nc, dtype=bool)
    in_sleeve_brake = np.zeros(nc, dtype=bool)
    n_port_stops = 0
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

    def _desired(t: int, blocked: np.ndarray, min_score: float = entry_thr) -> np.ndarray:
        out = np.zeros(nc, dtype=np.float64)
        row = sc_np[t]
        if not np.any(np.isfinite(row)):
            return out
        avail = (stop_cd == 0) & (~blocked)
        cand = [j for j in range(n_core) if avail[j] and np.isfinite(row[j]) and row[j] > min_score]
        if not cand:
            cand = [j for j in range(n_core, nc) if avail[j] and np.isfinite(row[j]) and row[j] > min_score]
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
            for j in range(nc):
                b_j = b_cost * (cur_w[j] / max(gross_cur, 1e-12)) if gross_cur > 1e-12 else 0.0
                sl_r = float(cur_w[j] * risk_r[t, j]) - b_j
                sleeve_eq[j] *= max(1.0 + sl_r, 0.01)
                cum_log_contrib[t, j] = cum_log_contrib[t - 1, j] + math.log(max(1.0 + sl_r, 0.01))
        sleeve_eq_hist[t] = sleeve_eq
        eq_hist[t] = eq

        p_start = max(0, t - port_dd_window)
        p_peak_idx = p_start + int(np.argmax(eq_hist[p_start : t + 1]))
        p_peak = max(float(eq_hist[p_peak_idx]), 1e-12)
        cur_port_dd = 1.0 - eq / p_peak

        asset_px_dd = np.array([
            1.0 - float(asset_px[j]) / max(float(np.max(asset_px_hist[p_start : t + 1, j])), 1e-12)
            for j in range(nc)
        ])
        asset_sl_dd = np.array([
            1.0 - float(sleeve_eq[j]) / max(float(np.max(sleeve_eq_hist[p_start : t + 1, j])), 1e-12)
            for j in range(nc)
        ])

        stop_cd = np.maximum(stop_cd - 1, 0)
        if dd_cd > 0:
            dd_cd -= 1
        for j in range(nc):
            if cur_w[j] > 0.05 and asset_px[j] > entry_peak_px[j]:
                entry_peak_px[j] = float(asset_px[j])

        # Portfolio brake transitions
        just_braked = False
        if cur_port_dd >= port_dd_stop_frac * port_dd_budget:
            if not in_port_brake:
                n_port_stops += 1
                just_braked = True
            in_port_brake = True
            dd_cd = dd_cooldown
        elif in_port_brake and cur_port_dd < port_dd_rel_frac * port_dd_budget:
            in_port_brake = False
            culprit_mask[:] = False

        if escape_cap_port_dd is not None and mode == "escape_hatch":
            if cur_port_dd >= escape_cap_port_dd:
                in_cat_brake = True
                dd_cd = dd_cooldown
            elif in_cat_brake and cur_port_dd < (port_dd_rel_frac / port_dd_stop_frac) * escape_cap_port_dd:
                in_cat_brake = False

        # Update culprit mask during active portfolio brake
        if mode == "escape_hatch" and in_port_brake:
            dd_contribs = np.array([cum_log_contrib[t, j] - cum_log_contrib[p_peak_idx, j] for j in range(nc)])
            if just_braked or not np.any(culprit_mask):
                if escape_exclude_culprit_mode == "top1":
                    culprit_mask[int(np.argmin(dd_contribs))] = True
                elif escape_exclude_culprit_mode == "neg_contrib":
                    for j in range(nc):
                        if dd_contribs[j] < -0.02:
                            culprit_mask[j] = True
                    if not np.any(culprit_mask):
                        culprit_mask[int(np.argmin(dd_contribs))] = True
                elif escape_exclude_culprit_mode == "sleeve_dd5":
                    for j in range(nc):
                        if dd_contribs[j] <= -0.05 or asset_sl_dd[j] >= 0.05:
                            culprit_mask[j] = True
                    if not np.any(culprit_mask):
                        culprit_mask[int(np.argmin(dd_contribs))] = True
                elif escape_exclude_culprit_mode == "sleeve_dd10":
                    for j in range(nc):
                        if dd_contribs[j] <= -0.10 or asset_sl_dd[j] >= 0.10:
                            culprit_mask[j] = True
                    if not np.any(culprit_mask):
                        culprit_mask[int(np.argmin(dd_contribs))] = True
            # Also lock out any asset that subsequently blows up while escaping
            for j in range(nc):
                if asset_sl_dd[j] >= port_dd_stop_frac * port_dd_budget:
                    culprit_mask[j] = True

        # Optional per-asset sleeve lock (independent of port brake)
        if per_asset_sleeve_lock:
            for j in range(nc):
                if asset_sl_dd[j] >= sleeve_dd_stop:
                    in_sleeve_brake[j] = True
                elif in_sleeve_brake[j] and asset_sl_dd[j] < sleeve_dd_rel:
                    in_sleeve_brake[j] = False

        # Trailing stop
        is_sched = (t == 0) or (t % base_interval == 0)
        stopped_any = False
        for j in range(nc):
            if cur_w[j] > 0.05 and stop_cd[j] == 0:
                pos_dd = 1.0 - float(asset_px[j]) / max(entry_peak_px[j], 1e-12)
                if pos_dd >= stop_loss_pct:
                    active_w_raw[j] = 0.0
                    stop_cd[j] = max(1, stop_cooldown)
                    stopped_any = True

        # Build blocked mask for _desired()
        blocked = in_sleeve_brake.copy() if per_asset_sleeve_lock else np.zeros(nc, dtype=bool)
        min_sc = entry_thr
        if mode == "escape_hatch" and in_port_brake and not in_cat_brake:
            blocked = blocked | culprit_mask
            min_sc = escape_score_thr
            if escape_sma_win is not None:
                blocked = blocked | (~sma_ok[t])
            if escape_max_px_dd is not None:
                blocked = blocked | (asset_px_dd > escape_max_px_dd)

        if stopped_any:
            active_w_raw[:] = 0.0
        elif is_sched and not np.any(stop_cd > 0):
            active_w_raw = _desired(t, blocked, min_score=min_sc)

        # Scaling
        w_new = np.zeros(nc, dtype=np.float64)
        if mode == "s13_base":
            port_scale = _compute_dd_scale_from_dd(cur_port_dd, port_dd_budget, dd_cd, in_port_brake)
            if port_scale > 0.0:
                for j in range(nc):
                    if stop_cd[j] == 0 and active_w_raw[j] > 0.0 and not blocked[j]:
                        v_sh = float(rv_shock[t, j])
                        wt = min(float(active_w_raw[j]), gap_vol_cap / max(v_sh, 0.05))
                        if cur_port_dd > 0.30 * port_dd_budget and dd_cd == 0 and not in_port_brake:
                            wt = min(wt * port_scale, max((port_dd_budget - cur_port_dd) * 3.2, 0.05) / max(v_sh, 0.05))
                        else:
                            wt *= port_scale
                        wt *= pe_mult[t, j]
                        w_new[j] = float(np.clip(wt, 0.0, max_gross if j < n_core else extra_cap))
        else:  # escape_hatch
            if in_cat_brake:
                pass
            elif in_port_brake:
                # Only allow clean, unblocked strong-trend assets at escape_scale
                if dd_cd == 0:
                    for j in range(nc):
                        if stop_cd[j] == 0 and active_w_raw[j] > 0.0 and not blocked[j]:
                            v_sh = float(rv_shock[t, j])
                            wt = min(float(active_w_raw[j]), gap_vol_cap / max(v_sh, 0.05)) * escape_scale
                            if respect_soft_ramp_on_escape:
                                wt *= 0.25
                            wt *= pe_mult[t, j]
                            w_new[j] = float(np.clip(wt, 0.0, max_gross if j < n_core else extra_cap))
            else:
                port_scale = _compute_dd_scale_from_dd(cur_port_dd, port_dd_budget, dd_cd, False)
                for j in range(nc):
                    if stop_cd[j] == 0 and active_w_raw[j] > 0.0 and not blocked[j]:
                        v_sh = float(rv_shock[t, j])
                        wt = min(float(active_w_raw[j]), gap_vol_cap / max(v_sh, 0.05))
                        if cur_port_dd > 0.30 * port_dd_budget and dd_cd == 0:
                            wt = min(wt * port_scale, max((port_dd_budget - cur_port_dd) * 3.2, 0.05) / max(v_sh, 0.05))
                        else:
                            wt *= port_scale
                        wt *= pe_mult[t, j]
                        w_new[j] = float(np.clip(wt, 0.0, max_gross if j < n_core else extra_cap))

        tot_w = float(w_new.sum())
        if tot_w > max_gross:
            w_new *= max_gross / tot_w

        if (not is_sched) and (not stopped_any) and float(np.sum(np.abs(w_new - cur_w))) < 0.08 and float(np.sum(w_new)) > 0.0:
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
        if in_port_brake and float(np.sum(cur_w)) > 0.05:
            alt_inv_hist[t] = True

    w_df = pd.DataFrame(weights, index=idx, columns=cols)
    rb = run_custom_backtest(w_df, rets_all[cols], cash_ret, spy_orig, cost_bps, borrow_spread_bps, max_gross=max_gross)
    rb["weights_df"] = w_df
    rb["daily_net"] = rb["equity"].pct_change().fillna(0.0).to_numpy(dtype=np.float64)
    gross = w_df.sum(axis=1).to_numpy(dtype=np.float64)
    rb["cash_pct"] = round(float(np.mean(gross <= 0.01) * 100.0), 1)
    rb["max_cash_d"] = _max_cash_streak(gross, 0.01)
    mask26 = idx.year == 2026
    rb["cash_26_pct"] = round(float(np.mean(gross[mask26] <= 0.01) * 100.0), 1)
    rb["alt_inv_pct"] = round(float(np.mean(alt_inv_hist) * 100.0), 1)
    rb["max_uw"] = _max_underwater_days(rb["equity"].to_numpy(dtype=np.float64))
    for yr in [2008, 2020, 2022, 2026]:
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

    # 1. Parity check vs stage12_single_vs_top2_gate.simulate_gated_top2
    rb_s13_orig = simulate_gated_top2(
        scores_all, dsv_s13, rets_all, cash_ret, X_full, pe50_all, rets["SPY"],
        core_cols=core, extra_cols=["XLE"],
        pair_corr_thr=0.10, pair_corr_win=126, gate_single_mask=cpi3_acc,
        score_power=2.0, use_div_boost=True,
    )
    print(f"=== PARITY CHECK: stage12.simulate_gated_top2 exact Stage 13 ===")
    print(f"  stage12 fn: SRt={rb_s13_orig['metrics']['sortino']}, CAGR={rb_s13_orig['metrics']['cagr']*100:.2f}%, MaxDD={rb_s13_orig['metrics']['max_dd']*100:.2f}%, R22={rb_s13_orig['ret_2022']}, R26={rb_s13_orig['ret_2026']}")

    # 2. Plateau sweep of SleeveEq% WITH PortSoftRamp ON
    print("\n=== PART 1: SleeveEq% Plateau Sweep WITH Portfolio Soft-Ramp ON (no hard port stop) ===")
    base_rb = simulate_dd_variants(
        scores_all, dsv_s13, rets_all, cash_ret, X_full, pe50_all, rets["SPY"],
        gate_single_mask=cpi3_acc, port_brake_mode="hyst", asset_brake_mode="none",
    )
    base_ret = base_rb["daily_net"]
    print(f"  prod-parity S13: SRt={base_rb['metrics']['sortino']}, CAGR={base_rb['metrics']['cagr']*100:.2f}%, MaxDD={base_rb['metrics']['max_dd']*100:.2f}%, R22={base_rb['ret_2022']}, R26={base_rb['ret_2026']}")

    # Show 2022 holdings difference for S13 vs Slv10%+SoftRamp
    w_base_22 = base_rb["weights_df"].loc["2022-01-01":"2022-12-31"]
    print("  S13 2022 avg weights:", w_base_22.mean().round(3).to_dict())
    print("  S13 2022 XLE days (>0.05):", int((w_base_22["XLE"] > 0.05).sum()))

    rows_slv = []
    for thr_pct in [6, 7, 8, 9, 10, 11, 12, 12.76, 14, 15, 16]:
        nm = f"Slv{thr_pct:.1f}%+PortRamp"
        rb = simulate_dd_variants(
            scores_all, dsv_s13, rets_all, cash_ret, X_full, pe50_all, rets["SPY"],
            gate_single_mask=cpi3_acc,
            port_brake_mode="none", port_soft_ramp=True,
            asset_brake_mode="sleeve", asset_dd_budget=(thr_pct / 100.0) / 0.88,
        )
        m = rb["metrics"]
        w = rb["weights_df"]
        r = rb["daily_net"]
        _, pv, _, _ = _block_bootstrap_diff(r, base_ret, rf_arr, B=2000, block=21, seed=42)
        m0816 = run_custom_backtest(w.loc["2008":"2016"], rets_all[cols], cash_ret, rets["SPY"], 5.0, 100.0)["metrics"]
        m1726 = run_custom_backtest(w.loc["2017":"2026"], rets_all[cols], cash_ret, rets["SPY"], 5.0, 100.0)["metrics"]
        ex22 = _compute_ex_years_sortino(rb["equity"], rf_s, (2022,))
        ex26 = _compute_ex_years_sortino(rb["equity"], rf_s, (2026,))
        ex22_26 = _compute_ex_years_sortino(rb["equity"], rf_s, (2022, 2026))
        rows_slv.append({
            "variant": nm,
            "SRt": m["sortino"], "p": round(pv, 3), "Shp": m["sharpe"],
            "CAGR": round(m["cagr"]*100, 2), "MaxDD": round(m["max_dd"]*100, 2),
            "S_08_16": m0816["sortino"], "S_17_26": m1726["sortino"],
            "S_ex22": ex22, "S_ex26": ex26, "S_ex22_26": ex22_26,
            "Cash%": rb["cash_pct"], "MaxCsD": rb["max_cash_d"], "Csh26%": rb["cash_26_pct"],
            "AltInv%": rb["alt_inv_pct"], "Turn": m["ann_turnover"],
            "R22": rb["ret_2022"], "R26": rb["ret_2026"],
        })
    df_slv = pd.DataFrame(rows_slv)
    print(df_slv.to_string(index=False))

    # 3. Also test SleeveEq% plateau with NO soft ramp + PortCap 18%/20%
    print("\n=== PART 2: SleeveEq% + HARD PortCap 18% (NO PortSoftRamp) ===")
    rows_slv_nr = []
    for thr_pct in [8, 10, 12, 12.76, 15]:
        for cap_pct in [16, 18, 20]:
            nm = f"Slv{thr_pct:.1f}%_NoRamp_Cap{cap_pct}%"
            rb = simulate_dd_variants(
                scores_all, dsv_s13, rets_all, cash_ret, X_full, pe50_all, rets["SPY"],
                gate_single_mask=cpi3_acc,
                port_brake_mode="none", port_soft_ramp=False,
                asset_brake_mode="sleeve", asset_dd_budget=(thr_pct / 100.0) / 0.88,
                culprit_port_cap=(cap_pct / 100.0) / 0.88,
            )
            m = rb["metrics"]
            w = rb["weights_df"]
            r = rb["daily_net"]
            _, pv, _, _ = _block_bootstrap_diff(r, base_ret, rf_arr, B=2000, block=21, seed=42)
            m0816 = run_custom_backtest(w.loc["2008":"2016"], rets_all[cols], cash_ret, rets["SPY"], 5.0, 100.0)["metrics"]
            m1726 = run_custom_backtest(w.loc["2017":"2026"], rets_all[cols], cash_ret, rets["SPY"], 5.0, 100.0)["metrics"]
            ex26 = _compute_ex_years_sortino(rb["equity"], rf_s, (2026,))
            rows_slv_nr.append({
                "variant": nm,
                "SRt": m["sortino"], "p": round(pv, 3), "Shp": m["sharpe"],
                "CAGR": round(m["cagr"]*100, 2), "MaxDD": round(m["max_dd"]*100, 2),
                "S_08_16": m0816["sortino"], "S_17_26": m1726["sortino"], "S_ex26": ex26,
                "Cash%": rb["cash_pct"], "MaxCsD": rb["max_cash_d"], "Csh26%": rb["cash_26_pct"],
                "AltInv%": rb["alt_inv_pct"], "R22": rb["ret_2022"], "R26": rb["ret_2026"],
            })
    df_slv_nr = pd.DataFrame(rows_slv_nr).sort_values("SRt", ascending=False)
    print(df_slv_nr.to_string(index=False))

    # 4. Strong-Trend Escape Hatch during active Portfolio DD Brake
    print("\n=== PART 3: Strong-Trend Escape Hatch During Active Portfolio DD Brake ===")
    escape_specs = [
        ("BASE_S13", dict(mode="s13_base")),
        ("ESC_Top1_sc0.08_s0.25_cap18", dict(mode="escape_hatch", escape_scale=0.25, escape_score_thr=0.08, escape_cap_port_dd=0.18)),
        ("ESC_Top1_sc0.08_s0.50_cap18", dict(mode="escape_hatch", escape_scale=0.50, escape_score_thr=0.08, escape_cap_port_dd=0.18)),
        ("ESC_Top1_sc0.25_s0.50_cap18", dict(mode="escape_hatch", escape_scale=0.50, escape_score_thr=0.25, escape_cap_port_dd=0.18)),
        ("ESC_Top1_sc0.35_s0.50_cap18", dict(mode="escape_hatch", escape_scale=0.50, escape_score_thr=0.35, escape_cap_port_dd=0.18)),
        ("ESC_Top1_sc0.48_s0.50_cap18", dict(mode="escape_hatch", escape_scale=0.50, escape_score_thr=0.48, escape_cap_port_dd=0.18)),
        ("ESC_Top1_sc0.25_s0.75_cap18", dict(mode="escape_hatch", escape_scale=0.75, escape_score_thr=0.25, escape_cap_port_dd=0.18)),
        ("ESC_Top1_sc0.35_s0.75_cap18", dict(mode="escape_hatch", escape_scale=0.75, escape_score_thr=0.35, escape_cap_port_dd=0.18)),
        ("ESC_Top1_sc0.48_s0.75_cap18", dict(mode="escape_hatch", escape_scale=0.75, escape_score_thr=0.48, escape_cap_port_dd=0.18)),
        ("ESC_Top1_SMA126_s0.50_cap18", dict(mode="escape_hatch", escape_scale=0.50, escape_score_thr=0.08, escape_sma_win=126, escape_cap_port_dd=0.18)),
        ("ESC_Top1_SMA200_s0.50_cap18", dict(mode="escape_hatch", escape_scale=0.50, escape_score_thr=0.08, escape_sma_win=200, escape_cap_port_dd=0.18)),
        ("ESC_Top1_SMA200_s0.75_cap18", dict(mode="escape_hatch", escape_scale=0.75, escape_score_thr=0.08, escape_sma_win=200, escape_cap_port_dd=0.18)),
        ("ESC_Top1_SMA200_s1.00_cap18", dict(mode="escape_hatch", escape_scale=1.00, escape_score_thr=0.08, escape_sma_win=200, escape_cap_port_dd=0.18)),
        ("ESC_Top1_PxDD5_s0.50_cap18", dict(mode="escape_hatch", escape_scale=0.50, escape_score_thr=0.08, escape_max_px_dd=0.05, escape_cap_port_dd=0.18)),
        ("ESC_Top1_PxDD5_s0.75_cap18", dict(mode="escape_hatch", escape_scale=0.75, escape_score_thr=0.08, escape_max_px_dd=0.05, escape_cap_port_dd=0.18)),
        ("ESC_Top1_PxDD5+SMA200_s0.50_c18", dict(mode="escape_hatch", escape_scale=0.50, escape_score_thr=0.08, escape_max_px_dd=0.05, escape_sma_win=200, escape_cap_port_dd=0.18)),
        ("ESC_Top1_sc0.25+SMA200_s0.50_c18", dict(mode="escape_hatch", escape_scale=0.50, escape_score_thr=0.25, escape_sma_win=200, escape_cap_port_dd=0.18)),
        ("ESC_Top1_sc0.25+PxDD5_s0.50_c18", dict(mode="escape_hatch", escape_scale=0.50, escape_score_thr=0.25, escape_max_px_dd=0.05, escape_cap_port_dd=0.18)),
        ("ESC_NegC_SMA200_s0.50_cap18", dict(mode="escape_hatch", escape_scale=0.50, escape_score_thr=0.08, escape_sma_win=200, escape_exclude_culprit_mode="neg_contrib", escape_cap_port_dd=0.18)),
        ("ESC_NegC_sc0.25_s0.50_cap18", dict(mode="escape_hatch", escape_scale=0.50, escape_score_thr=0.25, escape_exclude_culprit_mode="neg_contrib", escape_cap_port_dd=0.18)),
        ("ESC_NegC_PxDD5_s0.50_cap18", dict(mode="escape_hatch", escape_scale=0.50, escape_score_thr=0.08, escape_max_px_dd=0.05, escape_exclude_culprit_mode="neg_contrib", escape_cap_port_dd=0.18)),
        ("ESC_Top1_sc0.25_s0.50_noCap", dict(mode="escape_hatch", escape_scale=0.50, escape_score_thr=0.25, escape_cap_port_dd=None)),
        ("ESC_Top1_SMA200_s0.50_noCap", dict(mode="escape_hatch", escape_scale=0.50, escape_score_thr=0.08, escape_sma_win=200, escape_cap_port_dd=None)),
        ("ESC_Top1_PxDD5_s0.50_noCap", dict(mode="escape_hatch", escape_scale=0.50, escape_score_thr=0.08, escape_max_px_dd=0.05, escape_cap_port_dd=None)),
    ]

    rows_esc = []
    for nm, kw in escape_specs:
        rb = simulate_escape_hatch(
            scores_all, dsv_s13, rets_all, cash_ret, X_full, pe50_all, rets["SPY"],
            gate_single_mask=cpi3_acc, **kw,
        )
        m = rb["metrics"]
        w = rb["weights_df"]
        r = rb["daily_net"]
        _, pv, _, _ = (0, 1.0, 0, 0) if nm == "BASE_S13" else _block_bootstrap_diff(r, base_ret, rf_arr, B=2000, block=21, seed=42)
        m0816 = run_custom_backtest(w.loc["2008":"2016"], rets_all[cols], cash_ret, rets["SPY"], 5.0, 100.0)["metrics"]
        m1726 = run_custom_backtest(w.loc["2017":"2026"], rets_all[cols], cash_ret, rets["SPY"], 5.0, 100.0)["metrics"]
        ex22 = _compute_ex_years_sortino(rb["equity"], rf_s, (2022,))
        ex26 = _compute_ex_years_sortino(rb["equity"], rf_s, (2026,))
        ex22_26 = _compute_ex_years_sortino(rb["equity"], rf_s, (2022, 2026))
        rows_esc.append({
            "variant": nm,
            "SRt": m["sortino"], "p": round(pv, 3), "Shp": m["sharpe"],
            "CAGR": round(m["cagr"]*100, 2), "MaxDD": round(m["max_dd"]*100, 2),
            "Calmar": round(m["cagr"]/max(abs(m["max_dd"]), 1e-6), 2),
            "S_08_16": m0816["sortino"], "S_17_26": m1726["sortino"],
            "S_ex22": ex22, "S_ex26": ex26, "S_ex22_26": ex22_26,
            "Cash%": rb["cash_pct"], "MaxCsD": rb["max_cash_d"], "Csh26%": rb["cash_26_pct"],
            "AltInv%": rb["alt_inv_pct"], "R22": rb["ret_2022"], "R26": rb["ret_2026"],
        })
    df_esc = pd.DataFrame(rows_esc).sort_values("SRt", ascending=False)
    print(df_esc.to_string(index=False))

    # 5. Also check **Per-Asset Sleeve Brake + Portfolio Soft-Ramp** with `XLE` NOT blocked by Core scores > 0.08?
    # Wait: just check why 2022 was -3.9% for Slv10%+PortRamp vs +16.4% for S13!
    rb_slv10 = simulate_dd_variants(
        scores_all, dsv_s13, rets_all, cash_ret, X_full, pe50_all, rets["SPY"],
        gate_single_mask=cpi3_acc, port_brake_mode="none", port_soft_ramp=True,
        asset_brake_mode="sleeve", asset_dd_budget=0.10 / 0.88,
    )
    w_s10_22 = rb_slv10["weights_df"].loc["2022-01-01":"2022-12-31"]
    print("\n=== 2022 Diagnostic: S13 vs Slv10%+PortRamp ===")
    print("  S13 2022 avg weights:", w_base_22.mean().round(3).to_dict(), "R22:", base_rb["ret_2022"])
    print("  Slv10 2022 avg weights:", w_s10_22.mean().round(3).to_dict(), "R22:", rb_slv10["ret_2022"])
    print("  XLE 2022 days (Slv10):", int((w_s10_22["XLE"] > 0.05).sum()))

    df_slv.to_csv(RES_DIR / "stage15b_sleeve_plateau.csv", index=False)
    df_slv_nr.to_csv(RES_DIR / "stage15b_sleeve_noramp_cap.csv", index=False)
    df_esc.to_csv(RES_DIR / "stage15b_escape_hatch.csv", index=False)
    print(f"\nDone in {time.time()-t0:.1f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
