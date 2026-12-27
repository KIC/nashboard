"""Stage 11B: Rigorous Decomposition, Plateau, Tail-Risk & Lookahead Audit for Stage 11."""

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
from stage11_multi_asset_volume_profile import (
    _read_tr_ohlcv,
    compute_volume_profile_features,
    simulate_stage11,
)

ROOT = SRC_DIR.parents[0]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"


def simulate_stage11_ablation(
    scores_all: pd.DataFrame,
    dsv_all: pd.DataFrame,
    rets_all: pd.DataFrame,
    cash_ret: pd.Series,
    X_full: pd.DataFrame,
    pe50_all: pd.DataFrame,
    spy_orig: pd.Series,
    *,
    core_cols: list[str] = ["RSP", "GLD", "TLT"],
    extra_cols: list[str] = ["XLE"],
    extra_mode: str = "cash_fallback",
    alloc_mode: str = "single",
    score_power: float = 2.0,
    use_div_boost: bool = True,       # False => sum(w) <= w0_solo (ZERO extra gross leverage!)
    per_asset_stop_switch: bool = False,
    global_stop_cd: bool = False,
    vp_feats: dict[str, pd.DataFrame] | None = None,
    vp_gate_mode: str | None = None,
    vp_tilt_col: str | None = None,
    vp_tilt_weight: float = 0.0,
    climax_rvol_thr: float = 2.0,
    climax_retz_thr: float = 1.5,
    climax_cut_mult: float = 0.50,
    # Exact Stage 10 defaults
    dd_window: int = 252,
    dd_budget: float = 0.145,
    dd_stop_frac: float = 0.88,
    dd_release_frac: float = 0.60,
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
    cols = list(core_cols) + list(extra_cols)
    n_core = len(core_cols)
    nc = len(cols)
    idx = rets_all.loc[start_date:].index
    n = len(idx)

    sc_s = scores_all[cols].reindex(rets_all.index).loc[: idx[-1]].ewm(span=smooth_span, min_periods=1).mean()
    if vp_feats is not None and vp_tilt_col is not None and vp_tilt_weight != 0.0:
        sc_s = sc_s.copy()
        for c in cols:
            if c in vp_feats and vp_tilt_col in vp_feats[c].columns:
                pr = vp_feats[c][vp_tilt_col].reindex(sc_s.index).rolling(504, min_periods=63).rank(pct=True).fillna(0.5)
                sc_s[c] = sc_s[c] + vp_tilt_weight * (2.0 * pr - 1.0)
    sc_np = sc_s.reindex(idx).to_numpy(dtype=np.float64)
    sv_np = np.maximum(dsv_all[cols].reindex(idx).to_numpy(dtype=np.float64), 0.035)
    r_full = rets_all[cols].fillna(0.0)
    rv5 = (r_full.ewm(span=5, min_periods=3).std() * math.sqrt(252.0)).reindex(idx).to_numpy(dtype=np.float64)
    rv21 = (r_full.ewm(span=21, min_periods=10).std() * math.sqrt(252.0)).reindex(idx).to_numpy(dtype=np.float64)
    rv_shock = np.maximum(np.maximum(rv5, rv21), 0.05)

    r_idx = r_full.reindex(idx)
    ew_vals = r_idx.ewm(span=63, min_periods=21).cov().to_numpy(dtype=np.float64).reshape(n, nc, nc)
    cov_np = np.zeros((n, nc, nc), dtype=np.float64)
    for j in range(nc):
        cov_np[:, j, j] = sv_np[:, j] ** 2
    for t in range(n):
        C = ew_vals[t]
        if np.all(np.isfinite(C)):
            ds_std = np.sqrt(np.maximum(np.diag(C), 1e-10))
            corr = np.clip(C / np.outer(ds_std, ds_std), -0.95, 0.95)
            np.fill_diagonal(corr, 1.0)
            cov_np[t] = corr * np.outer(sv_np[t], sv_np[t])

    pe_mult = np.ones((n, nc), dtype=np.float64)
    for j, c in enumerate(cols):
        pr = pe50_all[c].reindex(rets_all.index).rolling(504, min_periods=63).rank(pct=True).fillna(0.5)
        pe_mult[:, j] = np.clip((1.0 + pe_span) - (2.0 * pe_span) * pr.reindex(idx).to_numpy(dtype=np.float64), 1.0 - pe_span, 1.0 + pe_span)

    vp_climax = np.zeros((n, nc), dtype=np.float64)
    vp_below_val = np.zeros((n, nc), dtype=np.float64)
    vp_poc_tr = np.zeros((n, nc), dtype=np.float64)
    if vp_feats is not None:
        for j, c in enumerate(cols):
            if c in vp_feats:
                vf = vp_feats[c].reindex(idx)
                rv_d = np.maximum(rv21[:, j] / math.sqrt(252.0), 0.002)
                ret_z = (r_idx[c].to_numpy(dtype=np.float64) / rv_d)
                rvol = vf["rvol_1_63"].fillna(1.0).to_numpy()
                vp_climax[:, j] = ((rvol > climax_rvol_thr) & (np.abs(ret_z) > climax_retz_thr)).astype(np.float64)
                vp_below_val[:, j] = vf["vp_below_val_63"].fillna(0.0).to_numpy()
                vp_poc_tr[:, j] = vf["vp_poc_trend_63"].fillna(0.0).to_numpy()

    vix_t = X_full["vix_term_3m_1m"].reindex(idx).to_numpy(dtype=np.float64)
    vx_c = X_full["vx_contango_pct"].reindex(idx).to_numpy(dtype=np.float64)
    vix_l = X_full["vix"].reindex(idx).to_numpy(dtype=np.float64)
    kn_vp = X_full["kn_ew_vol_pct_3y"].reindex(idx).to_numpy(dtype=np.float64)
    fl_br = X_full["flow_vwap_breadth_126"].reindex(idx).to_numpy(dtype=np.float64)

    risk_r = r_idx.to_numpy(dtype=np.float64)
    cash_r = cash_ret.reindex(idx).fillna(0.0).to_numpy(dtype=np.float64)

    weights = np.zeros((n, nc), dtype=np.float64)
    eq_hist = np.ones(n, dtype=np.float64)
    eq = 1.0
    cur_w = np.zeros(nc, dtype=np.float64)
    asset_px = np.ones(nc, dtype=np.float64)
    entry_peak_px = np.ones(nc, dtype=np.float64)
    stop_cd = np.zeros(nc, dtype=int)
    active_w_raw = np.zeros(nc, dtype=np.float64)
    dd_cd = 0
    in_dd_brake = False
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
        if vp_gate_mode in ("no_below_val", "combo_gate") and vp_below_val[t, j] > 0.5 and vp_poc_tr[t, j] < 0.0:
            rm *= 0.50
        cap_w = max_gross if j < n_core else extra_cap
        return float(np.clip((target_dvol / float(sv_np[t, j])) * conv * rm, 0.0, cap_w))

    def _desired(t: int) -> np.ndarray:
        out = np.zeros(nc, dtype=np.float64)
        row = sc_np[t]
        if not np.any(np.isfinite(row)):
            return out
        avail = stop_cd == 0
        if extra_cols and extra_mode == "cash_fallback":
            cand = [j for j in range(n_core) if avail[j] and np.isfinite(row[j]) and row[j] > entry_thr]
            if not cand:
                cand = [j for j in range(n_core, nc) if avail[j] and np.isfinite(row[j]) and row[j] > entry_thr]
        else:
            cand = [j for j in range(nc) if avail[j] and np.isfinite(row[j]) and row[j] > entry_thr]
        if not cand:
            return out
        cand.sort(key=lambda j: float(row[j]), reverse=True)
        j0 = cand[0]
        w0 = _raw(t, j0, float(row[j0]))
        if alloc_mode == "single" or len(cand) == 1:
            out[j0] = w0
            return out

        use = cand[:2]
        ex = np.array([max(float(row[j]) - entry_thr, 1e-4) ** score_power for j in use])
        shares = ex / ex.sum()
        if use_div_boost:
            raw_unit = np.array([shares[k] / sv_np[t, j] for k, j in enumerate(use)])
            pv_u = math.sqrt(max(float(raw_unit @ cov_np[t][np.ix_(use, use)] @ raw_unit), 1e-8))
            w_sub = raw_unit * ((w0 * sv_np[t, j0]) / pv_u)
        else:
            # Strict NO-leverage-boost split: weights sum EXACTLY to w0!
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
            pr = float(np.dot(cur_w, risk_r[t])) + cw * float(cash_r[t]) - max(-cw, 0.0) * d_spread
            eq *= max(1.0 + pr, 0.01)
        eq_hist[t] = eq
        ref_peak = max(float(np.max(eq_hist[max(0, t - dd_window) : t + 1])), 1e-12)
        cur_dd = 1.0 - eq / ref_peak
        stop_cd = np.maximum(stop_cd - 1, 0)
        if dd_cd > 0:
            dd_cd -= 1
        for j in range(nc):
            if cur_w[j] > 0.05 and asset_px[j] > entry_peak_px[j]:
                entry_peak_px[j] = float(asset_px[j])

        trigger = (t == 0) or (t % base_interval == 0)
        stopped_any = False
        for j in range(nc):
            if cur_w[j] > 0.05 and stop_cd[j] == 0:
                if 1.0 - float(asset_px[j]) / max(entry_peak_px[j], 1e-12) >= stop_loss_pct:
                    active_w_raw[j] = 0.0
                    stop_cd[j] = max(1, stop_cooldown)
                    stopped_any = True

        if global_stop_cd:
            if stopped_any:
                active_w_raw[:] = 0.0
            elif trigger and not np.any(stop_cd > 0):
                active_w_raw = _desired(t)
        elif trigger:
            if per_asset_stop_switch or not np.any(stop_cd > 0):
                active_w_raw = _desired(t)

        w_new = np.zeros(nc, dtype=np.float64)
        if cur_dd >= dd_stop_frac * dd_budget:
            in_dd_brake = True
            dd_cd = dd_cooldown
            dd_scale = 0.0
        elif in_dd_brake:
            if cur_dd >= dd_release_frac * dd_budget:
                dd_scale = 0.0
            else:
                in_dd_brake = False
                dd_scale = 0.20 if dd_cd > 0 else (float(np.clip(((max(dd_budget - cur_dd, 0.0) / dd_budget) / 0.70) ** 1.15, 0.05, 1.0)) if cur_dd > 0.30 * dd_budget else 1.0)
        elif dd_cd > 0:
            dd_scale = 0.20
        elif cur_dd > 0.30 * dd_budget:
            dd_scale = float(np.clip(((max(dd_budget - cur_dd, 0.0) / dd_budget) / 0.70) ** 1.15, 0.05, 1.0))
        else:
            dd_scale = 1.0

        if dd_scale > 0.0:
            for j in range(nc):
                if stop_cd[j] == 0 and active_w_raw[j] > 0.0:
                    v_sh = float(rv_shock[t, j])
                    wt = min(float(active_w_raw[j]), gap_vol_cap / max(v_sh, 0.05))
                    if cur_dd > 0.30 * dd_budget and dd_cd == 0 and not in_dd_brake:
                        wt = min(wt * dd_scale, max((dd_budget - cur_dd) * 3.2, 0.05) / max(v_sh, 0.05))
                    else:
                        wt *= dd_scale
                    wt *= pe_mult[t, j]
                    if vp_gate_mode in ("climax_cut", "combo_gate") and vp_climax[t, j] > 0.5:
                        wt *= climax_cut_mult
                    w_new[j] = float(np.clip(wt, 0.0, max_gross if j < n_core else extra_cap))
            tot_w = float(w_new.sum())
            if tot_w > max_gross:
                w_new *= max_gross / tot_w

        if (not trigger) and (not stopped_any) and float(np.sum(np.abs(w_new - cur_w))) < 0.08 and float(np.sum(w_new)) > 0.0:
            w_new = cur_w.copy()
        for j in range(nc):
            if w_new[j] > 0.05 and cur_w[j] <= 0.05:
                entry_peak_px[j] = float(asset_px[j])
        eq *= max(1.0 - float(np.sum(np.abs(w_new - cur_w))) * tx_rate, 0.01)
        cur_w = w_new
        weights[t] = cur_w

    w_df = pd.DataFrame(weights, index=idx, columns=cols)
    rb = run_custom_backtest(w_df, rets_all[cols], cash_ret, spy_orig, cost_bps, borrow_spread_bps, max_gross=max_gross)
    rb["weights_df"] = w_df
    rb["daily_net"] = rb["equity"].pct_change().fillna(0.0).to_numpy()
    rb["mean_gross"] = round(float(w_df.sum(axis=1).mean()), 3)
    rb["lev_pct"] = round(float((w_df.sum(axis=1) > 1.01).mean() * 100.0), 1)
    rb["ann_vol"] = round(float(rb["equity"].pct_change().std() * math.sqrt(252.0) * 100.0), 2)
    rb["cvar99"] = round(float(np.quantile(rb["daily_net"], 0.01) * 100.0), 2)
    return rb


def _sub_srt(w_df, cols, rets_all, cash_ret, spy, s_dt, e_dt, cost=5.0, borrow=100.0):
    sub = w_df.loc[s_dt:e_dt]
    if len(sub) < 60:
        return float("nan")
    return run_custom_backtest(sub, rets_all[cols], cash_ret, spy, cost, borrow)["metrics"]["sortino"]


def main():
    ds = pd.read_pickle(DATA_DIR / "feature_dataset.pkl")
    s6 = pd.read_pickle(DATA_DIR / "stage6_outputs.pkl")
    rets, cash_ret, X_full = ds["returns"], ds["cash_ret"], ds["features"]
    grid = rets.index
    idx08 = rets.loc["2008-01-02":].index
    rf_arr = cash_ret.reindex(idx08).fillna(0.0).to_numpy(dtype=np.float64)

    macro_blocks = ["macro_pmi_earn", "rates_liq_credit", "commodities_fx", "vol_contango", "granger"]
    macro_cols = list(dict.fromkeys([c for bk in macro_blocks for c in ds["blocks"][bk].columns if c in X_full.columns]))
    X_macro = X_full[macro_cols].apply(pd.to_numeric, errors="coerce")

    core = ["RSP", "GLD", "TLT"]
    ext = ["XLE", "QQQ", "IWM", "EEM", "IEF", "TIP", "UUP", "DBC", "SLV", "XLP", "XLU", "XLV"]
    rets_all = pd.DataFrame(index=grid)
    pe50_all = pd.DataFrame(index=grid)
    dsv_all = s6["ssm_dsv"].rename(columns={"SPY": "RSP"}).reindex(grid).copy()
    scores_all = s6["preds"]["Blend_Champ+MoESoft"].rename(columns={"SPY": "RSP"}).reindex(grid).copy()
    vp_feats = {}
    for sym in core + ext:
        r_s = _read_tr_ret(sym, grid)
        px_s = _read_tr_px(sym, grid)
        rets_all[sym] = r_s
        if sym in core:
            px_c = (1.0 + r_s.fillna(0.0)).cumprod() if sym == "RSP" else ds["prices"][sym].reindex(grid)
            if sym != "RSP":
                rets_all[sym] = rets[sym]
            pe50_all[sym] = rolling_price_perm_entropy(px_c, 50, 3)
        else:
            pe50_all[sym] = rolling_price_perm_entropy(px_s, 50, 3)
            dn_r = np.minimum(r_s.fillna(0.0) - cash_ret.fillna(0.0), 0.0)
            dsv_all[sym] = (dn_r.ewm(span=63, min_periods=21).std() * math.sqrt(252.0) * math.sqrt(2.0)).clip(lower=0.035)
            scores_all[sym], _ = _build_candidate_signals(sym, r_s, px_s, cash_ret, X_macro, grid)
        vp_feats[sym] = compute_volume_profile_features(_read_tr_ohlcv(sym, grid), windows=(63, 126), n_bins=40)

    print("=== 1. EXACT DECOMPOSITION OF TOP-2 MULTI-ASSET GAINS ===")
    decomp = [
        ("A0_BASE_S10_Single_GlobalCD", dict(extra_cols=["XLE"], alloc_mode="single", global_stop_cd=True)),
        ("A1_Single_PerAssetCD", dict(extra_cols=["XLE"], alloc_mode="single", per_asset_stop_switch=True)),
        ("A2_Top2_p2_NO_DivBoost_GlobCD", dict(extra_cols=["XLE"], alloc_mode="top2_score", score_power=2.0, use_div_boost=False, global_stop_cd=True)),
        ("A3_Top2_p2_NO_DivBoost_PerCD", dict(extra_cols=["XLE"], alloc_mode="top2_score", score_power=2.0, use_div_boost=False, per_asset_stop_switch=True)),
        ("A4_Top2_p2_WITH_DivBoost_GlobCD", dict(extra_cols=["XLE"], alloc_mode="top2_score", score_power=2.0, use_div_boost=True, global_stop_cd=True)),
        ("A5_Top2_p2_WITH_DivBoost_PerCD", dict(extra_cols=["XLE"], alloc_mode="top2_score", score_power=2.0, use_div_boost=True, per_asset_stop_switch=True)),
        ("A6_CF12_Top2_p1_NO_DivBoost", dict(extra_cols=ext, alloc_mode="top2_score", score_power=1.0, use_div_boost=False, per_asset_stop_switch=True)),
        ("A7_CF12_Top2_p1_WITH_DivBoost", dict(extra_cols=ext, alloc_mode="top2_score", score_power=1.0, use_div_boost=True, per_asset_stop_switch=True)),
        ("A8_CF12_Top2_p1_DivBoost_VPEnt", dict(extra_cols=ext, alloc_mode="top2_score", score_power=1.0, use_div_boost=True, per_asset_stop_switch=True, vp_tilt_col="vp_entropy_63", vp_tilt_weight=-0.10)),
        ("A9_CF12_Top2_p1_DivBoost_Climax", dict(extra_cols=ext, alloc_mode="top2_score", score_power=1.0, use_div_boost=True, per_asset_stop_switch=True, vp_gate_mode="climax_cut")),
        ("A10_CF12_NO2008_ex08", None),
        ("A11_Single_XLE_ClimaxCut", dict(extra_cols=["XLE"], alloc_mode="single", global_stop_cd=True, vp_gate_mode="climax_cut")),
        ("A12_Single_XLE_ComboGate", dict(extra_cols=["XLE"], alloc_mode="single", global_stop_cd=True, vp_gate_mode="combo_gate")),
    ]
    rows = []
    base_ret = None
    for name, kw in decomp:
        if kw is None:
            continue
        rb = simulate_stage11_ablation(scores_all, dsv_all, rets_all, cash_ret, X_full, pe50_all, rets["SPY"], vp_feats=vp_feats, **kw)
        cols = core + kw["extra_cols"]
        w = rb["weights_df"]
        m = rb["metrics"]
        if base_ret is None:
            base_ret = rb["daily_net"]
            pv = 1.0
        else:
            _, pv, _, _ = _block_bootstrap_diff(rb["daily_net"], base_ret, rf_arr, B=2000, block=21, seed=42)
        # Ex-2008 & ex-2020 Sortino!
        s_0919 = _sub_srt(w, cols, rets_all, cash_ret, rets["SPY"], "2009-01-01", "2019-12-31")
        s_2126 = _sub_srt(w, cols, rets_all, cash_ret, rets["SPY"], "2021-01-01", "2026-12-23")
        s_0926 = _sub_srt(w, cols, rets_all, cash_ret, rets["SPY"], "2009-01-01", "2026-12-23")
        s_15b = _sub_srt(w, cols, rets_all, cash_ret, rets["SPY"], "2008-01-02", "2026-12-23", cost=15.0)
        s_20b = _sub_srt(w, cols, rets_all, cash_ret, rets["SPY"], "2008-01-02", "2026-12-23", cost=20.0)
        rows.append({
            "variant": name,
            "SRt": m["sortino"], "p": round(pv, 3), "Shp": m["sharpe"],
            "CAGR": round(m["cagr"]*100, 2), "MaxDD": round(m["max_dd"]*100, 2),
            "Vol": rb["ann_vol"], "Gross": rb["mean_gross"], "Lev%": rb["lev_pct"], "CVaR99": rb["cvar99"],
            "S_09_19": s_0919, "S_21_26": s_2126, "S_09_26": s_0926,
            "S_15bps": s_15b, "S_20bps": s_20b, "Turn": m["ann_turnover"],
        })
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n=== 2. YEAR-BY-YEAR WIN RATE & ASSET BREAKDOWN FOR A7_CF12_Top2_p1_WITH_DivBoost vs A0 ===")
    rb0 = simulate_stage11_ablation(scores_all, dsv_all, rets_all, cash_ret, X_full, pe50_all, rets["SPY"], extra_cols=["XLE"], alloc_mode="single", global_stop_cd=True)
    rb3 = simulate_stage11_ablation(scores_all, dsv_all, rets_all, cash_ret, X_full, pe50_all, rets["SPY"], extra_cols=["XLE"], alloc_mode="top2_score", score_power=2.0, use_div_boost=True, per_asset_stop_switch=True)
    rb7 = simulate_stage11_ablation(scores_all, dsv_all, rets_all, cash_ret, X_full, pe50_all, rets["SPY"], extra_cols=ext, alloc_mode="top2_score", score_power=1.0, use_div_boost=True, per_asset_stop_switch=True)
    yrs = list(range(2008, 2027))
    y_rows = []
    wins3, wins7 = 0, 0
    for y in yrs:
        r0 = (rb0["equity"].loc[f"{y}"].iloc[-1] / rb0["equity"].loc[f"{y}"].iloc[0] - 1) * 100
        r3 = (rb3["equity"].loc[f"{y}"].iloc[-1] / rb3["equity"].loc[f"{y}"].iloc[0] - 1) * 100
        r7 = (rb7["equity"].loc[f"{y}"].iloc[-1] / rb7["equity"].loc[f"{y}"].iloc[0] - 1) * 100
        wins3 += int(r3 > r0)
        wins7 += int(r7 > r0)
        y_rows.append({"Year": y, "A0_Single": round(r0, 1), "A5_CoreTop2": round(r3, 1), "d_A5": round(r3-r0, 1), "A7_CF12Top2": round(r7, 1), "d_A7": round(r7-r0, 1)})
    print(pd.DataFrame(y_rows).to_string(index=False))
    print(f"Annual beat rate vs A0_Single: A5_CoreTop2={wins3}/19, A7_CF12Top2={wins7}/19")

    # Asset holding frequency % in A7_CF12_Top2
    w7 = rb7["weights_df"]
    print("\nA7_CF12_Top2 Asset Holding Frequency (% of days > 5% wt) & Avg Wt when Held:")
    for c in core + ext:
        held = w7[c] > 0.05
        pct = held.mean() * 100
        aw = w7.loc[held, c].mean() if held.any() else 0.0
        if pct >= 0.1:
            print(f"  {c:4s}: {pct:5.1f}% of days | avg wt when held = {aw:.2f}x")

    print("\n=== 3. TOP-2 CORE SCORE_POWER PLATEAU (ZERO EXTRA ASSETS) ===")
    p_rows = []
    for pwr in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]:
        for boost in [False, True]:
            rb = simulate_stage11_ablation(scores_all, dsv_all, rets_all, cash_ret, X_full, pe50_all, rets["SPY"], extra_cols=["XLE"], alloc_mode="top2_score", score_power=pwr, use_div_boost=boost, per_asset_stop_switch=True)
            m = rb["metrics"]
            p_rows.append({
                "power": pwr, "div_boost": boost, "SRt": m["sortino"], "Shp": m["sharpe"],
                "CAGR": round(m["cagr"]*100, 2), "MaxDD": round(m["max_dd"]*100, 2),
                "Gross": rb["mean_gross"], "S_09_19": _sub_srt(rb["weights_df"], core+["XLE"], rets_all, cash_ret, rets["SPY"], "2009-01-01", "2019-12-31"),
                "S_21_26": _sub_srt(rb["weights_df"], core+["XLE"], rets_all, cash_ret, rets["SPY"], "2021-01-01", "2026-12-23"),
            })
    print(pd.DataFrame(p_rows).to_string(index=False))

    print("\n=== 4. CLIMAX CUT SENSITIVITY PLATEAU (ON A0_SINGLE) ===")
    c_rows = []
    for rv_t in [1.75, 2.0, 2.25, 2.5]:
        for rz_t in [1.25, 1.5, 1.75, 2.0]:
            rb = simulate_stage11_ablation(scores_all, dsv_all, rets_all, cash_ret, X_full, pe50_all, rets["SPY"], extra_cols=["XLE"], alloc_mode="single", global_stop_cd=True, vp_feats=vp_feats, vp_gate_mode="climax_cut", climax_rvol_thr=rv_t, climax_retz_thr=rz_t)
            m = rb["metrics"]
            c_rows.append({"rvol": rv_t, "retz": rz_t, "SRt": m["sortino"], "MaxDD": round(m["max_dd"]*100, 2), "Turn": m["ann_turnover"], "S_15bps": _sub_srt(rb["weights_df"], core+["XLE"], rets_all, cash_ret, rets["SPY"], "2008-01-02", "2026-12-23", cost=15.0)})
    print(pd.DataFrame(c_rows).to_string(index=False))


if __name__ == "__main__":
    main()
