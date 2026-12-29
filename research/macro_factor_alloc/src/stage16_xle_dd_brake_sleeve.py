"""Stage 16: Dedicated XLE Signal & DD-Brake Sleeve Experiment Matrix.

Tests the hypothesis that XLE — with a dedicated energy/trend signal and independent
risk guardrails — can replace Cash *during* an active Stage 13 portfolio DD brake
(instead of locking 100% in Cash for ~1 year).

Structure:
1. Standalone XLE Signal Audit (2008-2026, all ~4,775 days — before touching the brake):
   - MR: existing generic MacroRidge (alpha=200)
   - ER_200 / ER_50: focused EnergyRidge (oil/brent/contango/ovx/xle-rel/cpi/dxy/gr_oil)
   - TR: parameter-free CausalTrend (vol-scaled 63/126/252d excess return)
   - Blends & agreement gates: Blend_MR_TR, Blend_ER_TR, Blend_MR_ER_TR, Agree_MR_TR, Agree_ER_TR
   - Evaluates OOS Rank IC (all, 08-16, 17-26, ex-22/26, 2014-16 oil crash, 2020, 2022, 2026),
     hit rate, and standalone vol-targeted Sortino/MaxDD.
2. DD-Brake XLE Sleeve Matrix (exact prod-parity Stage 13 outside the brake, SRt=1.955):
   - Signals x gates (score>0.08/0.25/0.50, SMA200, oil_ret_126>0, OVX_z<1.5, agree)
   - Sizing scales (0.25x, 0.50x, 0.75x, 1.00x) & weight caps (0.75, 1.00, 1.50)
   - Independent guardrails: trailing stop (-8%/-10%), per-brake XLE sleeve loss stop
     (-5% / -8% / None), and optional catastrophic portfolio DD cap (-18% / -20% / None)
   - Timing/lag stress (+21d, +63d shifted signal)
3. Asset Placebo Controls (exact same brake-only sleeve rule on RSP, GLD, TLT, DBC, UUP):
   - Proves whether XLE is uniquely effective vs simply staying invested in another asset.
4. Episode-by-Episode Table across all 7 historical Stage 13 DD-brake locks + full
   anti-overfitting audit (ex-2022, ex-2026, ex-22/26, 08-16, 17-26, 10 bps, bootstrap p).
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stage7_entropy_sectors_rsp import _read_tr_ret, run_custom_backtest
from stage7b_perm_entropy_exact import rolling_price_perm_entropy
from stage9_dd_brake_release import _block_bootstrap_diff
from stage10_stagflation_sleeves import _build_candidate_signals, _read_tr_px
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


def _build_focused_ridge(
    sym: str,
    ret: pd.Series,
    cash_ret: pd.Series,
    X_sub: pd.DataFrame,
    grid: pd.DatetimeIndex,
    alpha: float = 200.0,
    horizon: int = 21,
    refit: int = 63,
    min_train: int = 378,
) -> pd.Series:
    """Strictly causal purged expanding-window Ridge on a focused feature subset."""
    ex_r = ret.fillna(0.0) - cash_ret.fillna(0.0)
    fwd = (1.0 + ex_r).rolling(horizon).apply(np.prod, raw=True).shift(-horizon) - 1.0
    r63 = (1.0 + ex_r).rolling(63, min_periods=21).apply(np.prod, raw=True) - 1.0
    r126 = (1.0 + ex_r).rolling(126, min_periods=42).apply(np.prod, raw=True) - 1.0
    r252 = (1.0 + ex_r).rolling(252, min_periods=63).apply(np.prod, raw=True) - 1.0
    rv21 = ex_r.ewm(span=21, min_periods=10).std() * math.sqrt(252.0)

    X = pd.concat([
        X_sub,
        pd.DataFrame({f"{sym}_r63": r63, f"{sym}_r126": r126, f"{sym}_r252": r252, f"{sym}_rv21": rv21}, index=grid),
    ], axis=1).reindex(grid)
    valid_mask = X.notna().sum(axis=1) >= 4
    X_np = X.to_numpy(dtype=np.float64)
    y_np = fwd.to_numpy(dtype=np.float64)
    n = len(grid)
    preds = np.full(n, np.nan, dtype=np.float64)

    first_valid = int(np.argmax(valid_mask.to_numpy() & np.isfinite(ret.to_numpy())))
    start_t = max(first_valid + min_train, int(grid.searchsorted(pd.Timestamp("2008-01-02"))))

    for t in range(start_t, n, refit):
        tr_end = t - horizon
        if tr_end <= first_valid + 126:
            continue
        X_tr = X_np[first_valid:tr_end]
        y_tr = y_np[first_valid:tr_end]
        ok = np.isfinite(y_tr)
        if ok.sum() < 180:
            continue
        X_tr = X_tr[ok]
        y_tr = y_tr[ok]
        good_c = np.sum(np.isfinite(X_tr), axis=0) >= 60
        if good_c.sum() < 4:
            continue
        X_tr_g = X_tr[:, good_c]
        med = np.nanmedian(X_tr_g, axis=0)
        X_tr_g = np.where(np.isfinite(X_tr_g), X_tr_g, med)
        mu = X_tr_g.mean(axis=0)
        sd = np.where(X_tr_g.std(axis=0) < 1e-8, 1.0, X_tr_g.std(axis=0))
        X_tr_z = np.clip((X_tr_g - mu) / sd, -4.0, 4.0)
        y_sd = float(np.std(y_tr))
        y_tr_z = y_tr / max(y_sd, 1e-6)
        mdl = Ridge(alpha=alpha)
        mdl.fit(X_tr_z, y_tr_z)
        te_end = min(t + refit, n)
        X_te_g = X_np[t:te_end, good_c]
        X_te_g = np.where(np.isfinite(X_te_g), X_te_g, med)
        X_te_z = np.clip((X_te_g - mu) / sd, -4.0, 4.0)
        preds[t:te_end] = mdl.predict(X_te_z)

    return pd.Series(preds, index=grid, name=f"{sym}_focused_ridge")


def _rank_ic(sig: pd.Series, fwd: pd.Series) -> float:
    df = pd.concat([sig, fwd], axis=1).dropna()
    if len(df) < 30:
        return float("nan")
    val = spearmanr(df.iloc[:, 0], df.iloc[:, 1]).statistic
    return round(float(val), 3) if np.isfinite(val) else float("nan")


def _standalone_metrics(sig: pd.Series, ret: pd.Series, cash_ret: pd.Series, target_dvol: float = 0.075, entry_thr: float = 0.08) -> dict[str, float]:
    """Long-only causal monthly-ish vol-targeted standalone backtest on XLE (5 bps + 100 bps borrow)."""
    s = sig.ewm(span=10, min_periods=1).mean()
    ex = ret.fillna(0.0) - cash_ret.fillna(0.0)
    dn = np.minimum(ex, 0.0)
    dsv = np.maximum(
        dn.ewm(span=63, min_periods=21).std() * math.sqrt(252.0) * math.sqrt(2.0),
        dn.ewm(span=21, min_periods=10).std() * math.sqrt(252.0) * math.sqrt(2.0),
    ).clip(lower=0.035)
    raw_w = np.where(s > entry_thr, np.clip((target_dvol / dsv) * np.clip(0.45 + 1.55 * np.clip((s - entry_thr) / 0.40, 0.0, 1.8) ** 1.35, 0.35, 2.25), 0.0, 1.5), 0.0)
    # Monthly hold (rebal every 21d) to match portfolio cadence
    w = pd.Series(raw_w, index=ret.index)
    w_m = w.copy()
    w_m.iloc[:] = np.nan
    w_m.iloc[::21] = w.iloc[::21]
    w_m = w_m.ffill().fillna(0.0).shift(1).fillna(0.0)
    turn = w_m.diff().abs().fillna(0.0)
    borrow = np.maximum(w_m - 1.0, 0.0) * (0.01 / 252.0)
    pr = w_m * ret.fillna(0.0) + (1.0 - w_m) * cash_ret.fillna(0.0) - borrow - turn * 0.0005
    pr = pr.loc["2008-01-02":]
    rf = cash_ret.reindex(pr.index).fillna(0.0)
    ex_p = (pr - rf).to_numpy()
    mu = float(np.mean(ex_p)) * 252.0
    dn_p = np.minimum(ex_p, 0.0)
    dd = math.sqrt(float(np.mean(dn_p * dn_p))) * math.sqrt(252.0)
    sd = float(np.std(ex_p)) * math.sqrt(252.0)
    eq = (1.0 + pr).cumprod()
    mdd = float((eq / eq.cummax() - 1.0).min())
    yrs = len(pr) / 252.0
    cagr = float(eq.iloc[-1] ** (1.0 / max(yrs, 1e-6)) - 1.0)
    return {
        "SRt": round(mu / max(dd, 1e-6), 3),
        "Shp": round(mu / max(sd, 1e-6), 3),
        "CAGR": round(cagr * 100.0, 1),
        "MaxDD": round(mdd * 100.0, 1),
        "Duty%": round(float((w_m.loc["2008-01-02":] > 0.05).mean() * 100.0), 1),
    }


def simulate_brake_sleeve(
    scores_all: pd.DataFrame,
    dsv_all: pd.DataFrame,
    rets_all: pd.DataFrame,
    cash_ret: pd.Series,
    X_full: pd.DataFrame,
    pe50_all: pd.DataFrame,
    spy_orig: pd.Series,
    *,
    # Optional dedicated brake-only sleeve (asset name must be in cols_ext)
    brake_sym: str | None = None,
    brake_sig: pd.Series | None = None,     # raw unsmoothed signal for brake_sym
    brake_gate_mask: np.ndarray | None = None,  # optional extra boolean mask (True = allowed)
    brake_score_thr: float = 0.08,
    brake_scale: float = 0.50,              # multiplier on dvol-targeted weight during brake
    brake_max_w: float = 1.00,              # max weight of brake sleeve during brake
    brake_stop_pct: float = 0.10,           # trailing stop while held inside brake
    brake_sleeve_loss_cap: float | None = None,  # e.g. 0.06 => lock out if sleeve loses 6% during brake
    brake_cat_port_cap: float | None = None,     # e.g. 0.18 => hard cash stop if portfolio DD >= 18%
    brake_sig_shift: int = 0,               # timing/lag stress check (+21d, +63d)
    brake_check_daily: bool = False,        # False = rebal every 21d inside brake (low churn)
    # Exact prod-parity Stage 13 defaults
    core_cols: list[str] = ["RSP", "GLD", "TLT"],
    extra_cols: list[str] = ["XLE"],
    placebo_rets: dict[str, pd.Series] | None = None,
    placebo_pe50: dict[str, pd.Series] | None = None,
    gate_single_mask: np.ndarray | None = None,
    pair_corr_thr: float = 0.10,
    pair_corr_win: int = 126,
    score_power: float = 2.0,
    use_div_boost: bool = True,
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
) -> dict[str, Any]:
    cols_base = list(core_cols) + list(extra_cols)
    n_core = len(core_cols)
    nc_base = len(cols_base)
    idx = rets_all.loc[start_date:].index
    n = len(idx)

    # Allow brake_sym to be either in cols_base (RSP, GLD, TLT, XLE) OR an external placebo (DBC, UUP)
    ext_cols = list(cols_base)
    if brake_sym is not None and brake_sym not in ext_cols:
        ext_cols.append(brake_sym)
    nc = len(ext_cols)
    b_idx = ext_cols.index(brake_sym) if brake_sym is not None else -1

    rets_ext = rets_all[cols_base].copy()
    pe50_ext = pe50_all[cols_base].copy()
    dsv_ext = dsv_all[cols_base].copy()
    for s in ext_cols:
        if s not in cols_base:
            rs = placebo_rets[s].reindex(rets_all.index).fillna(0.0)
            rets_ext[s] = rs
            pe50_ext[s] = placebo_pe50[s].reindex(rets_all.index)
            dn_s = np.minimum(rs - cash_ret.reindex(rets_all.index).fillna(0.0), 0.0)
            dsv_ext[s] = np.maximum(
                dn_s.ewm(span=63, min_periods=21).std() * math.sqrt(252.0) * math.sqrt(2.0),
                0.75 * np.maximum(
                    dn_s.ewm(span=21, min_periods=10).std() * math.sqrt(252.0) * math.sqrt(2.0),
                    dn_s.ewm(span=63, min_periods=21).std() * math.sqrt(252.0) * math.sqrt(2.0),
                ),
            ).clip(lower=0.035)

    sc_s = scores_all[cols_base].reindex(rets_all.index).loc[: idx[-1]].ewm(span=smooth_span, min_periods=1).mean()
    sc_np = sc_s.reindex(idx).to_numpy(dtype=np.float64)
    sv_np = np.maximum(dsv_ext[ext_cols].reindex(idx).to_numpy(dtype=np.float64), 0.035)
    r_full = rets_ext[ext_cols].fillna(0.0)
    r_idx = r_full.reindex(idx)
    rv5 = (r_full.ewm(span=5, min_periods=3).std() * math.sqrt(252.0)).reindex(idx).to_numpy(dtype=np.float64)
    rv21 = (r_full.ewm(span=21, min_periods=10).std() * math.sqrt(252.0)).reindex(idx).to_numpy(dtype=np.float64)
    rv_shock = np.maximum(np.maximum(rv5, rv21), 0.05)

    # Brake signal (smoothed + optional lag stress)
    if brake_sym is not None and brake_sig is not None:
        bs_s = brake_sig.reindex(rets_all.index).loc[: idx[-1]].ewm(span=smooth_span, min_periods=1).mean()
        if brake_sig_shift > 0:
            bs_s = bs_s.shift(brake_sig_shift)
        bs_np = bs_s.reindex(idx).to_numpy(dtype=np.float64)
    else:
        bs_np = np.full(n, np.nan, dtype=np.float64)

    ew_vals = r_idx[cols_base].ewm(span=pair_corr_win, min_periods=21).cov().to_numpy(dtype=np.float64).reshape(n, nc_base, nc_base)
    cov_np = np.zeros((n, nc_base, nc_base), dtype=np.float64)
    corr_np = np.zeros((n, nc_base, nc_base), dtype=np.float64)
    for j in range(nc_base):
        cov_np[:, j, j] = sv_np[:, j] ** 2
        corr_np[:, j, j] = 1.0
    for t in range(n):
        C = ew_vals[t]
        if np.all(np.isfinite(C)):
            sd = np.sqrt(np.maximum(np.diag(C), 1e-10))
            cr = np.clip(C / np.outer(sd, sd), -0.95, 0.95)
            np.fill_diagonal(cr, 1.0)
            corr_np[t] = cr
            cov_np[t] = cr * np.outer(sv_np[t, :nc_base], sv_np[t, :nc_base])

    pe_mult = np.ones((n, nc), dtype=np.float64)
    for j, c in enumerate(ext_cols):
        pr = pe50_ext[c].reindex(rets_all.index).rolling(504, min_periods=63).rank(pct=True).fillna(0.5)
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
    brk_inv_hist = np.zeros(n, dtype=bool)
    eq = 1.0
    cur_w = np.zeros(nc, dtype=np.float64)
    asset_px = np.ones(nc, dtype=np.float64)
    entry_peak_px = np.ones(nc, dtype=np.float64)
    stop_cd = np.zeros(nc, dtype=int)
    active_w_raw = np.zeros(nc_base, dtype=np.float64)

    dd_cd = 0
    in_port_brake = False
    in_cat_brake = False
    brk_sleeve_eq = 1.0
    brk_sleeve_peak = 1.0
    brk_sleeve_locked = False
    brk_active_w = 0.0
    brk_cd = 0
    brk_entry_cd = 0
    brk_just_unlocked = False

    d_spread = (borrow_spread_bps * 1e-4) / 252.0
    tx_rate = cost_bps * 1e-4

    def _raw(t: int, j: int, bs: float, cap_override: float | None = None) -> float:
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
        cap_w = cap_override if cap_override is not None else (max_gross if j < n_core else extra_cap)
        return float(np.clip((target_dvol / float(sv_np[t, j])) * conv * rm, 0.0, cap_w))

    def _raw_brake(t: int, j: int, bs: float) -> float:
        if not np.isfinite(bs) or bs <= brake_score_thr:
            return 0.0
        frac = float(np.clip((bs - entry_thr) / max(high_thr - entry_thr, 0.10), 0.0, 1.8))
        conv = float(np.clip(0.45 + 1.55 * (frac ** 1.35), 0.35, 2.25))
        return float(np.clip((target_dvol / float(sv_np[t, j])) * conv, 0.0, 1.5))

    def _desired(t: int) -> np.ndarray:
        out = np.zeros(nc_base, dtype=np.float64)
        row = sc_np[t]
        if not np.any(np.isfinite(row)):
            return out
        avail = stop_cd[:nc_base] == 0
        cand = [j for j in range(n_core) if avail[j] and np.isfinite(row[j]) and row[j] > entry_thr]
        if not cand:
            cand = [j for j in range(n_core, nc_base) if avail[j] and np.isfinite(row[j]) and row[j] > entry_thr]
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
        if t > 0:
            cw = 1.0 - float(np.sum(cur_w))
            b_cost = max(-cw, 0.0) * d_spread
            port_pr = float(np.dot(cur_w, risk_r[t])) + cw * float(cash_r[t]) - b_cost
            eq *= max(1.0 + port_pr, 0.01)
            # Track brake sleeve P&L while inside a portfolio brake episode
            if in_port_brake and b_idx >= 0 and cur_w[b_idx] > 0.0:
                sl_r = float(cur_w[b_idx] * (risk_r[t, b_idx] - cash_r[t]))
                brk_sleeve_eq *= max(1.0 + sl_r, 0.01)
                if brk_sleeve_eq > brk_sleeve_peak:
                    brk_sleeve_peak = brk_sleeve_eq
        eq_hist[t] = eq
        ref_peak = max(float(np.max(eq_hist[max(0, t - port_dd_window) : t + 1])), 1e-12)
        cur_dd = 1.0 - eq / ref_peak

        stop_cd = np.maximum(stop_cd - 1, 0)
        if dd_cd > 0:
            dd_cd -= 1
        if brk_cd > 0:
            brk_cd -= 1
        brk_just_unlocked = False
        if brk_entry_cd > 0:
            brk_entry_cd -= 1
            if brk_entry_cd == 0:
                brk_just_unlocked = True
        for j in range(nc):
            if cur_w[j] > 0.05 and asset_px[j] > entry_peak_px[j]:
                entry_peak_px[j] = float(asset_px[j])

        # Portfolio DD brake hysteresis (exact Stage 13)
        just_entered_brake = False
        if cur_dd >= port_dd_stop_frac * port_dd_budget:
            if not in_port_brake:
                just_entered_brake = True
                brk_sleeve_eq = 1.0
                brk_sleeve_peak = 1.0
                brk_sleeve_locked = False
                brk_active_w = 0.0
                brk_cd = 0
                brk_entry_cd = dd_cooldown
            in_port_brake = True
            dd_cd = dd_cooldown
        elif in_port_brake and cur_dd < port_dd_rel_frac * port_dd_budget:
            in_port_brake = False
            brk_sleeve_locked = False
            brk_active_w = 0.0

        if brake_cat_port_cap is not None:
            if cur_dd >= brake_cat_port_cap:
                in_cat_brake = True
            elif in_cat_brake and cur_dd < (port_dd_rel_frac / port_dd_stop_frac) * brake_cat_port_cap:
                in_cat_brake = False

        # Brake sleeve independent loss cap check
        if in_port_brake and brake_sleeve_loss_cap is not None and not brk_sleeve_locked:
            if 1.0 - brk_sleeve_eq / max(brk_sleeve_peak, 1e-12) >= brake_sleeve_loss_cap:
                brk_sleeve_locked = True
                brk_active_w = 0.0

        is_sched = (t == 0) or (t % base_interval == 0)
        stopped_any = False
        for j in range(nc_base):
            if cur_w[j] > 0.05 and stop_cd[j] == 0:
                pos_dd = 1.0 - float(asset_px[j]) / max(entry_peak_px[j], 1e-12)
                if pos_dd >= stop_loss_pct:
                    active_w_raw[j] = 0.0
                    stop_cd[j] = max(1, stop_cooldown)
                    stopped_any = True

        # Trailing stop for dedicated brake sleeve while in brake
        brk_stopped = False
        if in_port_brake and b_idx >= 0 and cur_w[b_idx] > 0.05 and brk_cd == 0:
            pos_dd_b = 1.0 - float(asset_px[b_idx]) / max(entry_peak_px[b_idx], 1e-12)
            if pos_dd_b >= brake_stop_pct:
                brk_active_w = 0.0
                brk_cd = max(1, stop_cooldown)
                brk_stopped = True

        if stopped_any:
            active_w_raw[:] = 0.0
        elif is_sched and not np.any(stop_cd[:nc_base] > 0):
            active_w_raw = _desired(t)

        # Build w_new
        w_new = np.zeros(nc, dtype=np.float64)
        if not in_port_brake:
            # EXACT Stage 13 outside the brake
            port_scale = _compute_dd_scale_from_dd(cur_dd, port_dd_budget, dd_cd, False)
            for j in range(nc_base):
                if stop_cd[j] == 0 and active_w_raw[j] > 0.0:
                    v_sh = float(rv_shock[t, j])
                    wt = min(float(active_w_raw[j]), gap_vol_cap / max(v_sh, 0.05))
                    if cur_dd > 0.30 * port_dd_budget and dd_cd == 0:
                        wt = min(wt * port_scale, max((port_dd_budget - cur_dd) * 3.2, 0.05) / max(v_sh, 0.05))
                    else:
                        wt *= port_scale
                    wt *= pe_mult[t, j]
                    w_new[j] = float(np.clip(wt, 0.0, max_gross if j < n_core else extra_cap))
            tot_w = float(w_new.sum())
            if tot_w > max_gross:
                w_new *= max_gross / tot_w
            if (not is_sched) and (not stopped_any) and float(np.sum(np.abs(w_new - cur_w))) < 0.08 and float(np.sum(w_new)) > 0.0:
                w_new = cur_w.copy()
        else:
            # INSIDE portfolio DD brake: Cash unless dedicated brake sleeve qualifies
            if (
                brake_sym is not None
                and not in_cat_brake
                and not brk_sleeve_locked
                and not brk_stopped
                and brk_cd == 0
                and brk_entry_cd == 0
            ):
                gate_ok = True if brake_gate_mask is None else bool(brake_gate_mask[t])
                should_rebal_b = brake_check_daily or is_sched or brk_just_unlocked
                if should_rebal_b:
                    if gate_ok and np.isfinite(bs_np[t]) and bs_np[t] > brake_score_thr:
                        brk_active_w = _raw_brake(t, b_idx, float(bs_np[t]))
                    else:
                        brk_active_w = 0.0
                if brk_active_w > 0.0:
                    v_sh = float(rv_shock[t, b_idx])
                    wt = min(brk_active_w, gap_vol_cap / max(v_sh, 0.05)) * brake_scale * pe_mult[t, b_idx]
                    w_new[b_idx] = float(np.clip(wt, 0.0, brake_max_w))
            if (not is_sched) and (not brk_stopped) and (not just_entered_brake) and float(np.sum(np.abs(w_new - cur_w))) < 0.08 and float(np.sum(w_new)) > 0.0:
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
        if in_port_brake and b_idx >= 0 and cur_w[b_idx] > 0.05:
            brk_inv_hist[t] = True

    w_df = pd.DataFrame(weights, index=idx, columns=ext_cols)
    rb = run_custom_backtest(w_df, rets_ext[ext_cols], cash_ret, spy_orig, cost_bps, borrow_spread_bps, max_gross=max_gross)
    rb["weights_df"] = w_df
    rb["daily_net"] = rb["equity"].pct_change().fillna(0.0).to_numpy(dtype=np.float64)
    gross = w_df.sum(axis=1).to_numpy(dtype=np.float64)
    rb["cash_pct"] = round(float(np.mean(gross <= 0.01) * 100.0), 1)
    rb["max_cash_d"] = _max_cash_streak(gross, 0.01)
    mask26 = idx.year == 2026
    rb["cash_26_pct"] = round(float(np.mean(gross[mask26] <= 0.01) * 100.0), 1)
    rb["brk_inv_pct"] = round(float(np.mean(brk_inv_hist) * 100.0), 1)
    rb["max_uw"] = _max_underwater_days(rb["equity"].to_numpy(dtype=np.float64))
    for yr in [2008, 2018, 2020, 2022, 2025, 2026]:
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

    energy_cols = [
        c for c in X_full.columns
        if any(k in c.lower() for k in [
            "oil", "wti", "brent", "ovx", "xle", "cpi", "dxy", "t10y2y", "t10y3m", "real_yield",
        ])
    ]
    X_energy = X_full[energy_cols].apply(pd.to_numeric, errors="coerce")
    print(f"Focused EnergyRidge features ({len(energy_cols)}): {energy_cols}")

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

    # Placebo assets (DBC, UUP)
    placebo_rets = {}
    placebo_px = {}
    placebo_pe50 = {}
    for psym in ["DBC", "UUP"]:
        pr = _read_tr_ret(psym, grid)
        px = _read_tr_px(psym, grid)
        placebo_rets[psym] = pr
        placebo_px[psym] = px
        placebo_pe50[psym] = rolling_price_perm_entropy(px, 50, 3)

    # Core scores & Stage 13 DSV 0.75x floor
    scores_all = s6["preds"]["Blend_Champ+MoESoft"].rename(columns={"SPY": "RSP"}).reindex(grid).copy()
    xle_mr, xle_tr = _build_candidate_signals("XLE", rets_all["XLE"], xle_px, cash_ret, X_macro, grid)
    scores_all["XLE"] = xle_mr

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

    # =========================================================================
    # PART 1: STANDALONE XLE SIGNAL AUDIT (2008-2026, ALL ~4,775 DAYS)
    # =========================================================================
    xle_er200 = _build_focused_ridge("XLE", rets_all["XLE"], cash_ret, X_energy, grid, alpha=200.0)
    xle_er50 = _build_focused_ridge("XLE", rets_all["XLE"], cash_ret, X_energy, grid, alpha=50.0)
    xle_er500 = _build_focused_ridge("XLE", rets_all["XLE"], cash_ret, X_energy, grid, alpha=500.0)
    xle_sig_map: dict[str, pd.Series] = {
        "MR": xle_mr,
        "ER_200": xle_er200,
        "ER_50": xle_er50,
        "ER_500": xle_er500,
        "TR": xle_tr,
        "Blend_MR_TR": 0.5 * xle_mr.fillna(0.0) + 0.5 * xle_tr.fillna(0.0),
        "Blend_ER_TR": 0.5 * xle_er200.fillna(0.0) + 0.5 * xle_tr.fillna(0.0),
        "Blend_3": (xle_mr.fillna(0.0) + xle_er200.fillna(0.0) + xle_tr.fillna(0.0)) / 3.0,
        "Agree_MR_TR": np.where((xle_mr > 0) & (xle_tr > 0), np.minimum(xle_mr, xle_tr), -0.5),
        "Agree_ER_TR": np.where((xle_er200 > 0) & (xle_tr > 0), np.minimum(xle_er200, xle_tr), -0.5),
    }
    xle_sig_map["Agree_MR_TR"] = pd.Series(xle_sig_map["Agree_MR_TR"], index=grid)
    xle_sig_map["Agree_ER_TR"] = pd.Series(xle_sig_map["Agree_ER_TR"], index=grid)

    ex_xle = rets_all["XLE"].fillna(0.0) - cash_ret.fillna(0.0)
    fwd21 = (1.0 + ex_xle).rolling(21).apply(np.prod, raw=True).shift(-21) - 1.0
    print("\n=== PART 1: Standalone XLE Signal Audit (2008-2026, ALL days — before touching DD brake) ===")
    sig_rows = []
    for snm, sser in xle_sig_map.items():
        s08 = sser.loc["2008-01-02":]
        f08 = fwd21.loc["2008-01-02":]
        m_ex2226 = ~s08.index.year.isin([2022, 2026])
        sm = _standalone_metrics(sser, rets_all["XLE"], cash_ret)
        sig_rows.append({
            "signal": snm,
            "IC_all": _rank_ic(s08, f08),
            "IC_08_16": _rank_ic(s08.loc["2008":"2016"], f08.loc["2008":"2016"]),
            "IC_17_26": _rank_ic(s08.loc["2017":"2026"], f08.loc["2017":"2026"]),
            "IC_ex2226": _rank_ic(s08[m_ex2226], f08[m_ex2226]),
            "IC_14_16": _rank_ic(s08.loc["2014":"2016"], f08.loc["2014":"2016"]),
            "IC_2022": _rank_ic(s08.loc["2022"], f08.loc["2022"]),
            "IC_2026": _rank_ic(s08.loc["2026"], f08.loc["2026"]),
            **sm,
        })
    df_sig = pd.DataFrame(sig_rows)
    df_sig.to_csv(RES_DIR / "stage16_xle_standalone_signals.csv", index=False)
    print(df_sig.to_string(index=False))

    # =========================================================================
    # PART 2: DD-BRAKE XLE SLEEVE MATRIX (exact Stage 13 outside the brake)
    # =========================================================================
    # Extra causal gates on XLE
    sma200_xle = (xle_px > xle_px.rolling(200, min_periods=63).mean()).reindex(idx08).fillna(False).to_numpy(dtype=bool)
    oil_pos_126 = (X_full["oil_ret_126"] > 0.0).reindex(idx08).fillna(False).to_numpy(dtype=bool)
    ovx_calm = (X_full["ovx_z252"] < 1.5).reindex(idx08).fillna(True).to_numpy(dtype=bool)
    cpi_gt3 = (X_full["cpi_yoy"] > 0.03).reindex(idx08).fillna(False).to_numpy(dtype=bool)

    base_rb = simulate_brake_sleeve(
        scores_all, dsv_s13, rets_all, cash_ret, X_full, pe50_all, rets["SPY"],
        gate_single_mask=cpi3_acc,
    )
    base_ret = base_rb["daily_net"]
    # Confirm exact Stage 13 prod-parity baseline + capture exact 7 brake episodes
    s13_diag = simulate_dd_variants(
        scores_all, dsv_s13, rets_all, cash_ret, X_full, pe50_all, rets["SPY"],
        gate_single_mask=cpi3_acc, port_brake_mode="hyst", asset_brake_mode="none", record_diagnostics=True,
    )
    episodes = s13_diag["port_episodes"]
    print(f"\nParity BASE_S13: SRt={base_rb['metrics']['sortino']}, CAGR={base_rb['metrics']['cagr']*100:.2f}%, MaxDD={base_rb['metrics']['max_dd']*100:.2f}%, R22={base_rb['ret_2022']}, R26={base_rb['ret_2026']}, eps={len(episodes)}")

    specs: list[tuple[str, str, dict[str, Any]]] = [
        ("BASE_S13_CashInBrake", "BASE", dict()),
    ]
    # Signal x scale grid (clean, fixed cap=1.0, stop=-10%, sleeve_loss_cap=None)
    for snm in ["MR", "ER_200", "ER_500", "TR", "Blend_MR_TR", "Blend_ER_TR", "Blend_3", "Agree_MR_TR", "Agree_ER_TR"]:
        for sc in [0.25, 0.50, 0.75, 1.00]:
            specs.append((
                f"XLE_{snm}_s{sc:.2f}_c1.0",
                f"SIG_{snm}",
                dict(brake_sym="XLE", brake_sig=xle_sig_map[snm], brake_score_thr=0.08, brake_scale=sc, brake_max_w=1.00),
            ))
    # Gate matrix on top 4 signals at s=0.50 and s=0.75
    for snm in ["TR", "MR", "ER_200", "Blend_MR_TR", "Blend_ER_TR"]:
        for gnm, gmask, thr in [
            ("thr0.25", None, 0.25),
            ("thr0.50", None, 0.50),
            ("SMA200", sma200_xle, 0.08),
            ("Oil126>0", oil_pos_126, 0.08),
            ("OVXcalm", ovx_calm, 0.08),
            ("SMA+OVX", sma200_xle & ovx_calm, 0.08),
            ("CPI>3", cpi_gt3, 0.08),
        ]:
            specs.append((
                f"XLE_{snm}_{gnm}_s0.50",
                "GATE",
                dict(brake_sym="XLE", brake_sig=xle_sig_map[snm], brake_score_thr=thr, brake_gate_mask=gmask, brake_scale=0.50, brake_max_w=1.00),
            ))
    # Guardrails matrix on TR, Blend_MR_TR, Blend_ER_TR, Agree_MR_TR
    for snm in ["TR", "Blend_MR_TR", "Blend_ER_TR", "Agree_MR_TR", "MR"]:
        for lcap in [0.05, 0.08]:
            specs.append((
                f"XLE_{snm}_s0.50_slvCap{int(lcap*100)}%",
                "GUARD",
                dict(brake_sym="XLE", brake_sig=xle_sig_map[snm], brake_scale=0.50, brake_max_w=1.00, brake_sleeve_loss_cap=lcap),
            ))
        specs.append((
            f"XLE_{snm}_s0.75_c1.5_slvCap6%",
            "GUARD",
            dict(brake_sym="XLE", brake_sig=xle_sig_map[snm], brake_scale=0.75, brake_max_w=1.50, brake_sleeve_loss_cap=0.06),
        ))
        specs.append((
            f"XLE_{snm}_s0.50_stop8%_catCap18%",
            "GUARD",
            dict(brake_sym="XLE", brake_sig=xle_sig_map[snm], brake_scale=0.50, brake_max_w=1.00, brake_stop_pct=0.08, brake_cat_port_cap=0.18),
        ))
    # Timing / lag stress (+21d, +63d)
    for snm in ["TR", "MR", "Blend_MR_TR", "ER_200"]:
        for lag in [21, 63]:
            specs.append((
                f"LAG{lag}d_XLE_{snm}_s0.50",
                "LAG",
                dict(brake_sym="XLE", brake_sig=xle_sig_map[snm], brake_scale=0.50, brake_max_w=1.00, brake_sig_shift=lag),
            ))

    # =========================================================================
    # PART 3: ASSET PLACEBO CONTROLS (EXACT SAME BRAKE-ONLY RULE)
    # =========================================================================
    def _make_causal_trend(ret_s: pd.Series) -> pd.Series:
        ex_r = ret_s.fillna(0.0) - cash_ret.fillna(0.0)
        r63 = (1.0 + ex_r).rolling(63, min_periods=21).apply(np.prod, raw=True) - 1.0
        r126 = (1.0 + ex_r).rolling(126, min_periods=42).apply(np.prod, raw=True) - 1.0
        r252 = (1.0 + ex_r).rolling(252, min_periods=63).apply(np.prod, raw=True) - 1.0
        rv21 = ex_r.ewm(span=21, min_periods=10).std() * math.sqrt(252.0)
        om = ((r63 / 0.25 + r126 / 0.5 + r252 / 1.0) / 3.0) / rv21.clip(lower=0.04)
        return (om / om.rolling(504, min_periods=63).std().clip(lower=0.25)).clip(-3.5, 3.5)

    placebo_sigs_tr = {
        "RSP": _make_causal_trend(rets_all["RSP"]),
        "GLD": _make_causal_trend(rets_all["GLD"]),
        "TLT": _make_causal_trend(rets_all["TLT"]),
        "DBC": _make_causal_trend(placebo_rets["DBC"]),
        "UUP": _make_causal_trend(placebo_rets["UUP"]),
    }
    placebo_sigs_mdl = {
        "RSP": scores_all["RSP"],
        "GLD": scores_all["GLD"],
        "TLT": scores_all["TLT"],
    }
    for psym, psig in placebo_sigs_tr.items():
        specs.append((
            f"PLACEBO_{psym}_TR_s0.50_c1.0",
            "PLACEBO",
            dict(brake_sym=psym, brake_sig=psig, brake_scale=0.50, brake_max_w=1.00, placebo_rets=placebo_rets, placebo_pe50=placebo_pe50),
        ))
        specs.append((
            f"PLACEBO_{psym}_TR_s0.50_slvCap6%",
            "PLACEBO",
            dict(brake_sym=psym, brake_sig=psig, brake_scale=0.50, brake_max_w=1.00, brake_sleeve_loss_cap=0.06, placebo_rets=placebo_rets, placebo_pe50=placebo_pe50),
        ))
    for psym, psig in placebo_sigs_mdl.items():
        specs.append((
            f"PLACEBO_{psym}_MDL_s0.50_c1.0",
            "PLACEBO",
            dict(brake_sym=psym, brake_sig=psig, brake_scale=0.50, brake_max_w=1.00),
        ))

    # Run all specs
    rows = []
    res_map: dict[str, dict[str, Any]] = {}
    for nm, fam, kw in specs:
        rb = simulate_brake_sleeve(
            scores_all, dsv_s13, rets_all, cash_ret, X_full, pe50_all, rets["SPY"],
            gate_single_mask=cpi3_acc, **kw,
        )
        res_map[nm] = rb
        m = rb["metrics"]
        w = rb["weights_df"]
        r = rb["daily_net"]
        if nm == "BASE_S13_CashInBrake":
            pv = 1.0
        else:
            _, pv, _, _ = _block_bootstrap_diff(r, base_ret, rf_arr, B=2000, block=21, seed=42)
        m0816 = run_custom_backtest(w.loc["2008":"2016"], pd.concat([rets_all[cols], pd.DataFrame(placebo_rets, index=grid)], axis=1)[w.columns], cash_ret, rets["SPY"], 5.0, 100.0)["metrics"]
        m1726 = run_custom_backtest(w.loc["2017":"2026"], pd.concat([rets_all[cols], pd.DataFrame(placebo_rets, index=grid)], axis=1)[w.columns], cash_ret, rets["SPY"], 5.0, 100.0)["metrics"]
        m10bps = run_custom_backtest(w, pd.concat([rets_all[cols], pd.DataFrame(placebo_rets, index=grid)], axis=1)[w.columns], cash_ret, rets["SPY"], 10.0, 100.0)["metrics"]
        ex22 = _compute_ex_years_sortino(rb["equity"], rf_s, (2022,))
        ex26 = _compute_ex_years_sortino(rb["equity"], rf_s, (2026,))
        ex2226 = _compute_ex_years_sortino(rb["equity"], rf_s, (2022, 2026))
        rows.append({
            "fam": fam,
            "variant": nm,
            "SRt": m["sortino"],
            "d_SRt": round(m["sortino"] - base_rb["metrics"]["sortino"], 3),
            "p": round(pv, 3),
            "Shp": m["sharpe"],
            "CAGR": round(m["cagr"] * 100, 2),
            "MaxDD": round(m["max_dd"] * 100, 2),
            "Calmar": round(m["cagr"] / max(abs(m["max_dd"]), 1e-6), 2),
            "W1d": round(float(np.min(r) * 100), 2),
            "S_08_16": m0816["sortino"],
            "S_17_26": m1726["sortino"],
            "S_ex22": ex22,
            "S_ex26": ex26,
            "S_ex22_26": ex2226,
            "S_10bps": m10bps["sortino"],
            "Turn": m["ann_turnover"],
            "Cash%": rb["cash_pct"],
            "MaxCsD": rb["max_cash_d"],
            "Csh26%": rb["cash_26_pct"],
            "BrkInv%": rb["brk_inv_pct"],
            "R08": rb["ret_2008"],
            "R18": rb["ret_2018"],
            "R20": rb["ret_2020"],
            "R22": rb["ret_2022"],
            "R26": rb["ret_2026"],
        })

    df = pd.DataFrame(rows).sort_values("SRt", ascending=False)
    df.to_csv(RES_DIR / "stage16_xle_dd_brake_matrix.csv", index=False)

    show_cols = [
        "fam", "variant", "SRt", "d_SRt", "p", "Shp", "CAGR", "MaxDD", "Calmar",
        "S_08_16", "S_17_26", "S_ex22", "S_ex26", "S_ex22_26", "S_10bps",
        "Cash%", "MaxCsD", "Csh26%", "BrkInv%", "R22", "R26",
    ]
    print("\n=== PART 2A: Top 25 Variants (Full Matrix Sorted by Sortino) ===")
    print(df.head(25)[show_cols].to_string(index=False))

    print("\n=== PART 2B: Signal Comparison at Fixed s=0.50, c=1.0 vs BASE_S13 ===")
    sub_sig = df[df["variant"].isin(["BASE_S13_CashInBrake"] + [f"XLE_{s}_s0.50_c1.0" for s in xle_sig_map.keys()])]
    print(sub_sig[show_cols].to_string(index=False))

    print("\n=== PART 2C: Lag Stress (+21d, +63d) vs Zero-Lag ===")
    sub_lag = df[df["fam"].isin(["BASE", "LAG"]) | df["variant"].isin([f"XLE_{s}_s0.50_c1.0" for s in ["TR", "MR", "Blend_MR_TR", "ER_200"]])]
    print(sub_lag.sort_values(["variant"])[show_cols].to_string(index=False))

    print("\n=== PART 3: Asset Placebo Controls (Same Brake-Only Rule, s=0.50, c=1.0) vs XLE ===")
    sub_plc = df[df["fam"].isin(["BASE", "PLACEBO"]) | df["variant"].isin(["XLE_TR_s0.50_c1.0", "XLE_MR_s0.50_c1.0", "XLE_Blend_MR_TR_s0.50_c1.0", "XLE_TR_s0.50_slvCap5%"])]
    print(sub_plc.sort_values("SRt", ascending=False)[show_cols].to_string(index=False))

    # =========================================================================
    # PART 4: EPISODE-BY-EPISODE BREAKDOWN (7 STAGE 13 BRAKE LOCKS)
    # =========================================================================
    ep_picks = [
        "BASE_S13_CashInBrake",
        "XLE_TR_s0.50_c1.0",
        "XLE_MR_s0.50_c1.0",
        "XLE_Blend_MR_TR_s0.50_c1.0",
        "XLE_ER_200_s0.50_c1.0",
        "XLE_Agree_MR_TR_s0.50_c1.0",
        "PLACEBO_RSP_TR_s0.50_c1.0",
        "PLACEBO_GLD_TR_s0.50_c1.0",
        "PLACEBO_TLT_TR_s0.50_c1.0",
        "PLACEBO_DBC_TR_s0.50_c1.0",
        "PLACEBO_UUP_TR_s0.50_c1.0",
    ]
    ep_rows = []
    for ep in episodes:
        s_dt, e_dt = ep["start_date"], ep["end_date"]
        rec: dict[str, Any] = {"start": s_dt, "end": e_dt, "days": ep["days"], "cul": ep["culprit"]}
        x_seg = rets_all["XLE"].loc[s_dt:e_dt].fillna(0.0)
        rec["XLE%"] = round(float(((1.0 + x_seg).prod() - 1.0) * 100.0), 1)
        for nm in ep_picks:
            eq_seg = res_map[nm]["equity"].loc[s_dt:e_dt]
            short = (
                "S13" if nm == "BASE_S13_CashInBrake"
                else nm.replace("_s0.50_c1.0", "").replace("PLACEBO_", "P_").replace("Blend_MR_TR", "BlMR").replace("Agree_MR_TR", "AgMR")
            )
            rec[short] = round(float((eq_seg.iloc[-1] / eq_seg.iloc[0] - 1.0) * 100.0), 1) if len(eq_seg) >= 2 else 0.0
        ep_rows.append(rec)
    ep_df = pd.DataFrame(ep_rows)
    ep_df.to_csv(RES_DIR / "stage16_xle_episodes.csv", index=False)
    print("\n=== PART 4: Return Inside Each of the 7 Stage 13 DD-Brake Episodes ===")
    print(ep_df.to_string(index=False))

    print(f"\nDone in {time.time()-t0:.1f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
