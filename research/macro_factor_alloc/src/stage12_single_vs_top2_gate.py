"""Stage 12: Principled Macro & Correlation Gate for Single (L0<=1) vs Top-2 Multi-Asset.

Investigates whether a strictly causal, economically grounded indicator can tell the
portfolio WHEN to concentrate in Single (A0_Single, 1.708 Sortino, +11.0% in 2022,
+17.4% in 2026) vs diversify in Top2_p2.0_Bst (1.951 Sortino, -18.36% MaxDD, -3.6% in
2022, +6.2% in 2026) — WITHOUT overfitting specifically to 2022/2026.

Includes:
1. Month-by-month & macro-regime diagnostic of 2022, 2026, and full 2008-2026 daily
   return difference (r_Top2 - r_Single), separately reporting ex-2022/2026 stats.
2. Systematic shootout of causal Single-vs-Top2 gates across 5 economic families:
   - Pairwise / Stock-Bond Correlation (Markowitz diversification math)
   - Inflation / Stagflation / Real-Yield / Oil / USD macro regimes (PIT FRED)
   - Curve / Liquidity / Vol stress
   - Signal conviction gap / ratio
   - Combined correlation + stagflation & smooth continuous correlation taper
3. Anti-overfitting audit: full 2008-26, 2008-16, 2017-26, 2015-26, STRICT ex-2022/2026
   Sortino, bootstrap p-values vs BOTH Single and Top2, Single% duty cycle, 2022 & 2026
   returns, and current 2026-12-23 gate status heading into 2027.
4. Smooth threshold-plateau sweep on top principled candidates.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Callable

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


def simulate_gated_top2(
    scores_all: pd.DataFrame,
    dsv_all: pd.DataFrame,
    rets_all: pd.DataFrame,
    cash_ret: pd.Series,
    X_full: pd.DataFrame,
    pe50_all: pd.DataFrame,
    spy_orig: pd.Series,
    *,
    gate_single_mask: np.ndarray | None = None,  # True => force Single, False => Top2
    second_scale: np.ndarray | None = None,      # continuous [0, 1] multiplier on #2 weight
    pair_corr_thr: float | None = None,          # dynamic gate on correlation between Top-1 & Top-2 held
    pair_corr_win: int = 63,
    score_power: float = 2.0,
    use_div_boost: bool = True,
    # Exact Stage 10/11 defaults
    core_cols: list[str] = ["RSP", "GLD", "TLT"],
    extra_cols: list[str] = ["XLE"],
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
    pair_corr_taper: tuple[float, float] | None = None,  # (lo, hi): 1.0 at <=lo, 0.0 at >=hi
    always_single: bool = False,
    return_events: bool = False,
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
    forced_single_days = 0
    two_cand_days = 0
    last_mode = "SINGLE"
    events: list[dict[str, Any]] = []

    def _fmt_held_label(w_vec: np.ndarray) -> str:
        held = [cols[j] for j in range(nc) if float(w_vec[j]) > 0.05]
        return "+".join(sorted(held, key=lambda s: float(w_vec[cols.index(s)]), reverse=True)) if held else "Cash"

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

    def _desired(t: int) -> tuple[np.ndarray, bool, bool]:
        out = np.zeros(nc, dtype=np.float64)
        row = sc_np[t]
        if not np.any(np.isfinite(row)):
            return out, False, False
        avail = stop_cd == 0
        cand = [j for j in range(n_core) if avail[j] and np.isfinite(row[j]) and row[j] > entry_thr]
        if not cand:
            cand = [j for j in range(n_core, nc) if avail[j] and np.isfinite(row[j]) and row[j] > entry_thr]
        if not cand:
            return out, False, False
        cand.sort(key=lambda j: float(row[j]), reverse=True)
        j0 = cand[0]
        w0 = _raw(t, j0, float(row[j0]))
        has_two = len(cand) >= 2
        if always_single or not has_two:
            out[j0] = w0
            return out, has_two, True

        j1 = cand[1]
        # Compute gate scale s2 in [0, 1] for the 2nd asset
        s2 = 1.0
        if gate_single_mask is not None and gate_single_mask[t]:
            s2 = 0.0
        if second_scale is not None:
            s2 = min(s2, float(np.clip(second_scale[t], 0.0, 1.0)))
        if pair_corr_thr is not None and float(corr_np[t, j0, j1]) > pair_corr_thr:
            s2 = 0.0
        if pair_corr_taper is not None:
            lo, hi = pair_corr_taper
            rc = float(corr_np[t, j0, j1])
            tap = float(np.clip((hi - rc) / max(hi - lo, 1e-6), 0.0, 1.0))
            s2 = min(s2, tap)

        if s2 <= 1e-6:
            out[j0] = w0
            return out, has_two, True

        use = [j0, j1]
        ex = np.array([max(float(row[j0]) - entry_thr, 1e-4) ** score_power,
                       s2 * (max(float(row[j1]) - entry_thr, 1e-4) ** score_power)])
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
        return out, has_two, False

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

        trigger_label: str | None = "Initial" if t == 0 else ("Scheduled" if t % base_interval == 0 else None)
        trigger = trigger_label is not None
        stopped_any = False
        stopped_msgs: list[str] = []
        stopped_syms: list[str] = []
        for j in range(nc):
            if cur_w[j] > 0.05 and stop_cd[j] == 0:
                pos_dd = 1.0 - float(asset_px[j]) / max(entry_peak_px[j], 1e-12)
                if pos_dd >= stop_loss_pct:
                    active_w_raw[j] = 0.0
                    stop_cd[j] = max(1, stop_cooldown)
                    stopped_any = True
                    stopped_syms.append(cols[j])
                    stopped_msgs.append(f"TrailStop(-{pos_dd * 100:.1f}%)")
        if stopped_any:
            trigger_label = stopped_msgs[0]

        # Exact GlobalCD behavior (Stage 10 / Stage 11B / Stage 12 champion)
        if stopped_any:
            active_w_raw[:] = 0.0
        elif trigger and not np.any(stop_cd > 0):
            active_w_raw, h2, fs = _desired(t)
            if h2:
                two_cand_days += 1
                if fs:
                    forced_single_days += 1
            last_mode = "SINGLE" if fs else "TOP2"

        w_new = np.zeros(nc, dtype=np.float64)
        if cur_dd >= dd_stop_frac * dd_budget:
            in_dd_brake = True
            dd_cd = dd_cooldown
            dd_scale = 0.0
            if trigger_label is None:
                trigger_label = "DDBrakeStop"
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
                    w_new[j] = float(np.clip(wt, 0.0, max_gross if j < n_core else extra_cap))
            tot_w = float(w_new.sum())
            if tot_w > max_gross:
                w_new *= max_gross / tot_w

        if (not trigger) and (not stopped_any) and float(np.sum(np.abs(w_new - cur_w))) < 0.08 and float(np.sum(w_new)) > 0.0:
            w_new = cur_w.copy()
        trade_l1 = float(np.sum(np.abs(w_new - cur_w)))
        if return_events and trade_l1 >= 0.04:
            prev_map = {cols[j]: round(float(cur_w[j]), 3) for j in range(nc)}
            prev_map["Cash"] = round(float(1.0 - np.sum(cur_w)), 3)
            next_map = {cols[j]: round(float(w_new[j]), 3) for j in range(nc)}
            next_map["Cash"] = round(float(1.0 - np.sum(w_new)), 3)
            prev_lbl = "+".join(stopped_syms) if stopped_any and len(stopped_syms) > 0 else _fmt_held_label(cur_w)
            next_lbl = _fmt_held_label(w_new)
            events.append({
                "date": idx[t].strftime("%Y-%m-%d"),
                "trigger": trigger_label or "RiskAdj",
                "prev_asset": prev_lbl,
                "next_asset": next_lbl,
                "prev_w": prev_map,
                "next_w": next_map,
                "turnover": round(trade_l1, 3),
            })
        for j in range(nc):
            if w_new[j] > 0.05 and cur_w[j] <= 0.05:
                entry_peak_px[j] = float(asset_px[j])
        eq *= max(1.0 - trade_l1 * tx_rate, 0.01)
        cur_w = w_new
        weights[t] = cur_w

    w_df = pd.DataFrame(weights, index=idx, columns=cols)
    rb = run_custom_backtest(w_df, rets_all[cols], cash_ret, spy_orig, cost_bps, borrow_spread_bps, max_gross=max_gross)
    rb["weights_df"] = w_df
    rb["daily_net"] = rb["equity"].pct_change().fillna(0.0).to_numpy()
    rb["forced_single_pct"] = round(100.0 * forced_single_days / max(two_cand_days, 1), 1)
    rb["last_mode"] = last_mode
    rb["corr_np"] = corr_np
    for yr in [2008, 2018, 2020, 2022, 2024, 2025, 2026]:
        ey = rb["equity"].loc[f"{yr}-01-01":f"{yr}-12-31"]
        rb[f"ret_{yr}"] = round(float((ey.iloc[-1] / ey.iloc[0] - 1.0) * 100.0), 1) if len(ey) >= 2 else 0.0
    if return_events:
        rb["events"] = events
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
    rets_all = pd.DataFrame({"RSP": _read_tr_ret("RSP", grid), "GLD": rets["GLD"], "TLT": rets["TLT"], "XLE": _read_tr_ret("XLE", grid)}, index=grid)
    pe50_all = pd.DataFrame({
        "RSP": rolling_price_perm_entropy((1.0 + rets_all["RSP"].fillna(0.0)).cumprod(), 50, 3),
        "GLD": rolling_price_perm_entropy(ds["prices"]["GLD"], 50, 3),
        "TLT": rolling_price_perm_entropy(ds["prices"]["TLT"], 50, 3),
        "XLE": rolling_price_perm_entropy(_read_tr_px("XLE", grid), 50, 3),
    }, index=grid)
    dsv_all = s6["ssm_dsv"].rename(columns={"SPY": "RSP"}).reindex(grid).copy()
    dn_xle = np.minimum(rets_all["XLE"].fillna(0.0) - cash_ret.fillna(0.0), 0.0)
    dsv_all["XLE"] = (dn_xle.ewm(span=63, min_periods=21).std() * math.sqrt(252.0) * math.sqrt(2.0)).clip(lower=0.035)
    scores_all = s6["preds"]["Blend_Champ+MoESoft"].rename(columns={"SPY": "RSP"}).reindex(grid).copy()
    scores_all["XLE"], _ = _build_candidate_signals("XLE", rets_all["XLE"], _read_tr_px("XLE", grid), cash_ret, X_macro, grid)

    # Baselines
    rb_single = simulate_gated_top2(scores_all, dsv_all, rets_all, cash_ret, X_full, pe50_all, rets["SPY"], always_single=True)
    rb_top2 = simulate_gated_top2(scores_all, dsv_all, rets_all, cash_ret, X_full, pe50_all, rets["SPY"], always_single=False)
    r_single = rb_single["daily_net"]
    r_top2 = rb_top2["daily_net"]

    # =========================================================================
    # STEP 1: DIAGNOSE 2022, 2026 & FULL-SAMPLE REGIME DIFFERENCES
    # =========================================================================
    print("=== STEP 1A: MONTH-BY-MONTH DIAGNOSTIC OF 2022 & 2026 (Top2_p2.0_Bst vs Single) ===")
    diff_d = pd.Series(r_top2 - r_single, index=idx08)
    for yr in (2022, 2026):
        print(f"\n--- Year {yr} ---")
        ws = rb_single["weights_df"].loc[str(yr)]
        wt = rb_top2["weights_df"].loc[str(yr)]
        rs = pd.Series(r_single, index=idx08).loc[str(yr)]
        rt = pd.Series(r_top2, index=idx08).loc[str(yr)]
        for ym, grp in rs.groupby(rs.index.to_period("M")):
            m_idx = grp.index
            r_s_m = ((1.0 + rs.loc[m_idx]).prod() - 1.0) * 100
            r_t_m = ((1.0 + rt.loc[m_idx]).prod() - 1.0) * 100
            if abs(r_t_m - r_s_m) < 0.25:
                continue
            s_avg = ws.loc[m_idx].mean()
            t_avg = wt.loc[m_idx].mean()
            s_str = " ".join(f"{k}:{v:.2f}" for k, v in s_avg.items() if v > 0.05) or "Cash"
            t_str = " ".join(f"{k}:{v:.2f}" for k, v in t_avg.items() if v > 0.05) or "Cash"
            cpi = X_full["cpi_yoy"].reindex(m_idx).mean() * 100
            cr_st = X_full["corr_spy_tlt_63"].reindex(m_idx).mean()
            cr_sg = X_full["corr_spy_gld_63"].reindex(m_idx).mean()
            r10c = X_full["real10y_chg_126"].reindex(m_idx).mean()
            print(f"  {ym} | S:{r_s_m:+6.2f}% ({s_str:10s}) | T2:{r_t_m:+6.2f}% ({t_str:18s}) | d={r_t_m-r_s_m:+6.2f}% | CPI={cpi:4.1f}% cST={cr_st:+.2f} cSG={cr_sg:+.2f} dR10={r10c:+.2f}")

    # Build causal indicators aligned to idx08
    r_rsp = rets_all["RSP"].fillna(0.0)
    r_gld = rets_all["GLD"].fillna(0.0)
    r_tlt = rets_all["TLT"].fillna(0.0)
    corr_rsp_tlt_63 = r_rsp.rolling(63, min_periods=21).corr(r_tlt).reindex(idx08)
    corr_rsp_tlt_126 = r_rsp.rolling(126, min_periods=42).corr(r_tlt).reindex(idx08)
    corr_rsp_gld_63 = r_rsp.rolling(63, min_periods=21).corr(r_gld).reindex(idx08)
    corr_tlt_gld_63 = r_tlt.rolling(63, min_periods=21).corr(r_gld).reindex(idx08)
    corr_avg3_63 = (corr_rsp_tlt_63 + corr_rsp_gld_63 + corr_tlt_gld_63) / 3.0
    r_rsp63 = ((1.0 + r_rsp).rolling(63).apply(np.prod, raw=True) - 1.0).reindex(idx08)
    r_tlt63 = ((1.0 + r_tlt).rolling(63).apply(np.prod, raw=True) - 1.0).reindex(idx08)

    cpi_yoy = X_full["cpi_yoy"].reindex(idx08)
    core_cpi = X_full["core_cpi_yoy"].reindex(idx08)
    cpi_acc = X_full["cpi_accel_6m"].reindex(idx08)
    real10y = X_full["real10y"].reindex(idx08)
    real10y_c63 = X_full["real10y_chg_63"].reindex(idx08)
    real10y_c126 = X_full["real10y_chg_126"].reindex(idx08)
    t10y2y = X_full["t10y2y"].reindex(idx08)
    t10y3m = X_full["t10y3m"].reindex(idx08)
    oil_r126 = X_full["oil_ret_126"].reindex(idx08)
    oil_r252 = X_full["oil_ret_252"].reindex(idx08)
    dxy_z = X_full["dxy_z252"].reindex(idx08)
    dxy_r63 = X_full["dxy_ret_63"].reindex(idx08)
    pmi_c3 = X_full["pmi_proxy_chg_3m"].reindex(idx08)
    nfci = X_full["nfci"].reindex(idx08)
    net_liq_c63 = X_full["net_liq_chg_63"].reindex(idx08)
    vix_term = X_full["vix_term_3m_1m"].reindex(idx08)
    vx_c = X_full["vx_contango_pct"].reindex(idx08)
    cor1m = X_full["cor1m"].reindex(idx08)

    # Signal gap / ratio (causal smoothed core scores)
    sc_sm = scores_all[core].ewm(span=10, min_periods=1).mean().reindex(idx08).to_numpy(dtype=np.float64)
    sc_sorted = np.sort(np.where(np.isfinite(sc_sm), sc_sm, -999.0), axis=1)[:, ::-1]
    s1 = pd.Series(sc_sorted[:, 0], index=idx08)
    s2 = pd.Series(sc_sorted[:, 1], index=idx08)
    sc_gap = s1 - s2
    sc_ratio = s2 / s1.clip(lower=0.05)

    # Check FULL-SAMPLE & EX-2022/2026 mean diff (bps/yr) when indicator is HIGH vs LOW
    print("\n=== STEP 1B: FULL-SAMPLE vs EX-2022/2026 MEAN (Top2 - Single) IN HIGH vs LOW REGIMES (ann %) ===")
    ex_mask = ~idx08.year.isin([2022, 2026])
    active_diff = diff_d.abs() > 1e-6
    diag_ind = {
        "corr_rsp_tlt_63 > 0": corr_rsp_tlt_63 > 0.0,
        "corr_rsp_gld_63 > 0.2": corr_rsp_gld_63 > 0.2,
        "corr_tlt_gld_63 > 0.2": corr_tlt_gld_63 > 0.2,
        "corr_avg3_63 > 0.05": corr_avg3_63 > 0.05,
        "cpi_yoy > 3.0%": cpi_yoy > 0.03,
        "cpi_yoy > 3.5%": cpi_yoy > 0.035,
        "core_cpi_yoy > 3.0%": core_cpi > 0.03,
        "cpi_accel_6m > 0": cpi_acc > 0.0,
        "real10y > 1.5%": real10y > 1.5,
        "real10y_chg_126 > 0.25": real10y_c126 > 0.25,
        "real10y_chg_63 > 0.10": real10y_c63 > 0.10,
        "oil_ret_252 > 20%": oil_r252 > 0.20,
        "dxy_z252 > 1.0": dxy_z > 1.0,
        "t10y2y < 0.0": t10y2y < 0.0,
        "t10y3m < 0.0": t10y3m < 0.0,
        "nfci > 0.0": nfci > 0.0,
        "net_liq_chg_63 < 0": net_liq_c63 < 0.0,
        "pmi_chg_3m < 0": pmi_c3 < 0.0,
        "RSP63<0 & TLT63<0": (r_rsp63 < 0.0) & (r_tlt63 < 0.0),
        "vix_term < 0": vix_term < 0.0,
        "score_gap > 0.20": sc_gap > 0.20,
        "score_ratio < 0.50": sc_ratio < 0.50,
    }
    for label, cond in diag_ind.items():
        c = cond.fillna(False)
        d_on_all = float(diff_d[c & active_diff].mean() * 252 * 100) if (c & active_diff).sum() > 20 else float("nan")
        d_off_all = float(diff_d[~c & active_diff].mean() * 252 * 100) if (~c & active_diff).sum() > 20 else float("nan")
        d_on_ex = float(diff_d[c & active_diff & ex_mask].mean() * 252 * 100) if (c & active_diff & ex_mask).sum() > 20 else float("nan")
        d_off_ex = float(diff_d[~c & active_diff & ex_mask].mean() * 252 * 100) if (~c & active_diff & ex_mask).sum() > 20 else float("nan")
        now = "ON " if bool(c.iloc[-1]) else "off"
        pct = float(c.mean() * 100)
        print(f"  {label:24s} ({pct:4.1f}% | 2027={now}) | ALL: ON={d_on_all:+6.1f}% OFF={d_off_all:+6.1f}% | ex22/26: ON={d_on_ex:+6.1f}% OFF={d_off_ex:+6.1f}%")

    # =========================================================================
    # STEP 2: FULL GATE SHOOTOUT
    # =========================================================================
    print("\n=== STEP 2: CAUSAL SINGLE-VS-TOP2 GATE SHOOTOUT ===")
    gates: list[tuple[str, dict[str, Any], str]] = [
        ("REF_Always_Single", dict(always_single=True), "SINGLE"),
        ("REF_Always_Top2_p2Bst", dict(always_single=False), "TOP2"),
        # F1: Pairwise & stock-bond correlation
        ("CORR_Pair63_gt_0.00", dict(pair_corr_thr=0.00, pair_corr_win=63), "dyn"),
        ("CORR_Pair63_gt_0.15", dict(pair_corr_thr=0.15, pair_corr_win=63), "dyn"),
        ("CORR_Pair63_gt_0.25", dict(pair_corr_thr=0.25, pair_corr_win=63), "dyn"),
        ("CORR_Pair126_gt_0.10", dict(pair_corr_thr=0.10, pair_corr_win=126), "dyn"),
        ("CORR_Taper_Pair63_-0.1_0.3", dict(pair_corr_taper=(-0.10, 0.30), pair_corr_win=63), "taper"),
        ("CORR_Taper_Pair63_0.0_0.4", dict(pair_corr_taper=(0.00, 0.40), pair_corr_win=63), "taper"),
        ("CORR_RSP_TLT_63_gt_0.0", dict(gate_single_mask=(corr_rsp_tlt_63 > 0.0).fillna(False).to_numpy()), "ON" if bool((corr_rsp_tlt_63 > 0.0).iloc[-1]) else "off"),
        ("CORR_RSP_TLT_126_gt_0.0", dict(gate_single_mask=(corr_rsp_tlt_126 > 0.0).fillna(False).to_numpy()), "ON" if bool((corr_rsp_tlt_126 > 0.0).iloc[-1]) else "off"),
        ("CORR_RSP_GLD_63_gt_0.2", dict(gate_single_mask=(corr_rsp_gld_63 > 0.2).fillna(False).to_numpy()), "ON" if bool((corr_rsp_gld_63 > 0.2).iloc[-1]) else "off"),
        ("CORR_Avg3_63_gt_0.05", dict(gate_single_mask=(corr_avg3_63 > 0.05).fillna(False).to_numpy()), "ON" if bool((corr_avg3_63 > 0.05).iloc[-1]) else "off"),
        # F2: Inflation / Stagflation / Real Yield / Oil / USD
        ("MACRO_CPI_gt_3.0%", dict(gate_single_mask=(cpi_yoy > 0.03).fillna(False).to_numpy()), "ON" if bool((cpi_yoy > 0.03).iloc[-1]) else "off"),
        ("MACRO_CPI_gt_3.5%", dict(gate_single_mask=(cpi_yoy > 0.035).fillna(False).to_numpy()), "ON" if bool((cpi_yoy > 0.035).iloc[-1]) else "off"),
        ("MACRO_CoreCPI_gt_3.0%", dict(gate_single_mask=(core_cpi > 0.03).fillna(False).to_numpy()), "ON" if bool((core_cpi > 0.03).iloc[-1]) else "off"),
        ("MACRO_CPI3_and_Acc", dict(gate_single_mask=((cpi_yoy > 0.03) & (cpi_acc > 0.0)).fillna(False).to_numpy()), "ON" if bool(((cpi_yoy > 0.03) & (cpi_acc > 0.0)).iloc[-1]) else "off"),
        ("MACRO_CPI3_and_PMI_Dn", dict(gate_single_mask=((cpi_yoy > 0.03) & (pmi_c3 < 0.0)).fillna(False).to_numpy()), "ON" if bool(((cpi_yoy > 0.03) & (pmi_c3 < 0.0)).iloc[-1]) else "off"),
        ("MACRO_Real10Y_gt_1.5", dict(gate_single_mask=(real10y > 1.5).fillna(False).to_numpy()), "ON" if bool((real10y > 1.5).iloc[-1]) else "off"),
        ("MACRO_Real10Y_gt_2.0", dict(gate_single_mask=(real10y > 2.0).fillna(False).to_numpy()), "ON" if bool((real10y > 2.0).iloc[-1]) else "off"),
        ("MACRO_Real10Y_c126_gt_0.25", dict(gate_single_mask=(real10y_c126 > 0.25).fillna(False).to_numpy()), "ON" if bool((real10y_c126 > 0.25).iloc[-1]) else "off"),
        ("MACRO_Real10Y_c63_gt_0.10", dict(gate_single_mask=(real10y_c63 > 0.10).fillna(False).to_numpy()), "ON" if bool((real10y_c63 > 0.10).iloc[-1]) else "off"),
        ("MACRO_Oil252_gt_20%", dict(gate_single_mask=(oil_r252 > 0.20).fillna(False).to_numpy()), "ON" if bool((oil_r252 > 0.20).iloc[-1]) else "off"),
        ("MACRO_Oil126_gt_15%", dict(gate_single_mask=(oil_r126 > 0.15).fillna(False).to_numpy()), "ON" if bool((oil_r126 > 0.15).iloc[-1]) else "off"),
        ("MACRO_DXY_z_gt_1.0", dict(gate_single_mask=(dxy_z > 1.0).fillna(False).to_numpy()), "ON" if bool((dxy_z > 1.0).iloc[-1]) else "off"),
        ("MACRO_RSP_TLT_BothNeg", dict(gate_single_mask=((r_rsp63 < 0.0) & (r_tlt63 < 0.0)).fillna(False).to_numpy()), "ON" if bool(((r_rsp63 < 0.0) & (r_tlt63 < 0.0)).iloc[-1]) else "off"),
        ("MACRO_Stag_S10", dict(gate_single_mask=(((cpi_yoy > 0.03) & (cpi_acc > 0.0)) | ((r_rsp63 < -0.02) & (r_tlt63 < -0.02))).fillna(False).to_numpy()), "ON" if bool((((cpi_yoy > 0.03) & (cpi_acc > 0.0)) | ((r_rsp63 < -0.02) & (r_tlt63 < -0.02))).iloc[-1]) else "off"),
        ("MACRO_CPI3_or_R10c126", dict(gate_single_mask=((cpi_yoy > 0.035) | (real10y_c126 > 0.50)).fillna(False).to_numpy()), "ON" if bool(((cpi_yoy > 0.035) | (real10y_c126 > 0.50)).iloc[-1]) else "off"),
        # F3: Curve / Liquidity / Vol
        ("LIQ_T10Y2Y_Inv", dict(gate_single_mask=(t10y2y < 0.0).fillna(False).to_numpy()), "ON" if bool((t10y2y < 0.0).iloc[-1]) else "off"),
        ("LIQ_T10Y3M_Inv", dict(gate_single_mask=(t10y3m < 0.0).fillna(False).to_numpy()), "ON" if bool((t10y3m < 0.0).iloc[-1]) else "off"),
        ("LIQ_NFCI_gt_0", dict(gate_single_mask=(nfci > 0.0).fillna(False).to_numpy()), "ON" if bool((nfci > 0.0).iloc[-1]) else "off"),
        ("LIQ_NetLiq63_Neg", dict(gate_single_mask=(net_liq_c63 < 0.0).fillna(False).to_numpy()), "ON" if bool((net_liq_c63 < 0.0).iloc[-1]) else "off"),
        ("VOL_VIXTerm_Backw", dict(gate_single_mask=(vix_term < 0.0).fillna(False).to_numpy()), "ON" if bool((vix_term < 0.0).iloc[-1]) else "off"),
        # F4: Signal Conviction Gap / Ratio
        ("SIG_Gap_gt_0.15", dict(gate_single_mask=(sc_gap > 0.15).fillna(False).to_numpy()), "ON" if bool((sc_gap > 0.15).iloc[-1]) else "off"),
        ("SIG_Gap_gt_0.25", dict(gate_single_mask=(sc_gap > 0.25).fillna(False).to_numpy()), "ON" if bool((sc_gap > 0.25).iloc[-1]) else "off"),
        ("SIG_Ratio_lt_0.40", dict(gate_single_mask=(sc_ratio < 0.40).fillna(False).to_numpy()), "ON" if bool((sc_ratio < 0.40).iloc[-1]) else "off"),
        ("SIG_Ratio_lt_0.60", dict(gate_single_mask=(sc_ratio < 0.60).fillna(False).to_numpy()), "ON" if bool((sc_ratio < 0.60).iloc[-1]) else "off"),
        # F5: Combined Correlation + Stagflation
        ("COMBO_cRT0_or_CPI35", dict(gate_single_mask=((corr_rsp_tlt_63 > 0.0) | (cpi_yoy > 0.035)).fillna(False).to_numpy()), "ON" if bool(((corr_rsp_tlt_63 > 0.0) | (cpi_yoy > 0.035)).iloc[-1]) else "off"),
        ("COMBO_cRT0_or_StagS10", dict(gate_single_mask=((corr_rsp_tlt_63 > 0.0) | ((cpi_yoy > 0.03) & (cpi_acc > 0.0)) | ((r_rsp63 < -0.02) & (r_tlt63 < -0.02))).fillna(False).to_numpy()), "ON" if bool(((corr_rsp_tlt_63 > 0.0) | ((cpi_yoy > 0.03) & (cpi_acc > 0.0)) | ((r_rsp63 < -0.02) & (r_tlt63 < -0.02))).iloc[-1]) else "off"),
        ("COMBO_Pair015_or_CPI35", dict(pair_corr_thr=0.15, gate_single_mask=(cpi_yoy > 0.035).fillna(False).to_numpy()), "dyn"),
        ("COMBO_cRT0_and_R10pos", dict(gate_single_mask=((corr_rsp_tlt_63 > 0.0) & (real10y_c126 > 0.0)).fillna(False).to_numpy()), "ON" if bool(((corr_rsp_tlt_63 > 0.0) & (real10y_c126 > 0.0)).iloc[-1]) else "off"),
        ("COMBO_cRT0_or_R10c126_05", dict(gate_single_mask=((corr_rsp_tlt_63 > 0.0) | (real10y_c126 > 0.5)).fillna(False).to_numpy()), "ON" if bool(((corr_rsp_tlt_63 > 0.0) | (real10y_c126 > 0.5)).iloc[-1]) else "off"),
    ]

    rows = []
    for name, kw, state27 in gates:
        rb = simulate_gated_top2(scores_all, dsv_all, rets_all, cash_ret, X_full, pe50_all, rets["SPY"], **kw)
        m = rb["metrics"]
        w = rb["weights_df"]
        m_0816 = run_custom_backtest(w.loc["2008-01-02":"2016-12-31"], rets_all[cols], cash_ret, rets["SPY"], 5.0, 100.0)["metrics"]
        m_1726 = run_custom_backtest(w.loc["2017-01-01":"2026-12-23"], rets_all[cols], cash_ret, rets["SPY"], 5.0, 100.0)["metrics"]
        m_1526 = run_custom_backtest(w.loc["2015-01-01":"2026-12-23"], rets_all[cols], cash_ret, rets["SPY"], 5.0, 100.0)["metrics"]
        s_ex2226 = _compute_ex_years_sortino(rb["equity"], rf_s, (2022, 2026))
        _, p_s, _, _ = _block_bootstrap_diff(rb["daily_net"], r_single, rf_arr, B=2000, block=21, seed=42) if name != "REF_Always_Single" else (0, 1.0, 0, 0)
        _, p_t, _, _ = _block_bootstrap_diff(rb["daily_net"], r_top2, rf_arr, B=2000, block=21, seed=42) if name != "REF_Always_Top2_p2Bst" else (0, 1.0, 0, 0)
        rows.append({
            "gate": name,
            "SRt": m["sortino"],
            "d_T2": round(m["sortino"] - rb_top2["metrics"]["sortino"], 3),
            "p_T2": round(p_t, 3),
            "p_S1": round(p_s, 3),
            "Shp": m["sharpe"],
            "CAGR": round(m["cagr"] * 100, 2),
            "MaxDD": round(m["max_dd"] * 100, 2),
            "S_08_16": m_0816["sortino"],
            "S_17_26": m_1726["sortino"],
            "S_15_26": m_1526["sortino"],
            "S_ex22_26": s_ex2226,
            "Sng_%": rb["forced_single_pct"],
            "Turn": m["ann_turnover"],
            "R2008": rb["ret_2008"],
            "R2018": rb["ret_2018"],
            "R2020": rb["ret_2020"],
            "R2022": rb["ret_2022"],
            "R2025": rb["ret_2025"],
            "R2026": rb["ret_2026"],
            "G2027": state27,
        })
    df = pd.DataFrame(rows).sort_values("SRt", ascending=False)
    out_csv = RES_DIR / "stage12_single_vs_top2_gates.csv"
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))

    # =========================================================================
    # STEP 3: THRESHOLD PLATEAU SWEEP FOR KEY ECONOMIC GATES
    # =========================================================================
    print("\n=== STEP 3A: PLATEAU — corr(RSP, TLT, 63d) > tau ===")
    for tau in [-0.30, -0.20, -0.10, 0.00, 0.10, 0.20, 0.30]:
        rb = simulate_gated_top2(scores_all, dsv_all, rets_all, cash_ret, X_full, pe50_all, rets["SPY"], gate_single_mask=(corr_rsp_tlt_63 > tau).fillna(False).to_numpy())
        m = rb["metrics"]
        ex = _compute_ex_years_sortino(rb["equity"], rf_s, (2022, 2026))
        print(f"  tau={tau:+.2f} | SRt={m['sortino']:.3f} ex22/26={ex:.3f} Shp={m['sharpe']:.3f} CAGR={m['cagr']*100:5.2f}% DD={m['max_dd']*100:6.2f}% Sng%={rb['forced_single_pct']:4.1f}% R22={rb['ret_2022']:+5.1f}% R26={rb['ret_2026']:+5.1f}%")

    print("\n=== STEP 3B: PLATEAU — CPI YoY > tau ===")
    for tau in [0.020, 0.025, 0.030, 0.035, 0.040, 0.045, 0.050]:
        rb = simulate_gated_top2(scores_all, dsv_all, rets_all, cash_ret, X_full, pe50_all, rets["SPY"], gate_single_mask=(cpi_yoy > tau).fillna(False).to_numpy())
        m = rb["metrics"]
        ex = _compute_ex_years_sortino(rb["equity"], rf_s, (2022, 2026))
        print(f"  tau={tau*100:4.1f}% | SRt={m['sortino']:.3f} ex22/26={ex:.3f} Shp={m['sharpe']:.3f} CAGR={m['cagr']*100:5.2f}% DD={m['max_dd']*100:6.2f}% Sng%={rb['forced_single_pct']:4.1f}% R22={rb['ret_2022']:+5.1f}% R26={rb['ret_2026']:+5.1f}%")

    print("\n=== STEP 3C: PLATEAU — real10y_chg_126 > tau ===")
    for tau in [-0.25, 0.00, 0.15, 0.25, 0.40, 0.50, 0.75]:
        rb = simulate_gated_top2(scores_all, dsv_all, rets_all, cash_ret, X_full, pe50_all, rets["SPY"], gate_single_mask=(real10y_c126 > tau).fillna(False).to_numpy())
        m = rb["metrics"]
        ex = _compute_ex_years_sortino(rb["equity"], rf_s, (2022, 2026))
        print(f"  tau={tau:+.2f} | SRt={m['sortino']:.3f} ex22/26={ex:.3f} Shp={m['sharpe']:.3f} CAGR={m['cagr']*100:5.2f}% DD={m['max_dd']*100:6.2f}% Sng%={rb['forced_single_pct']:4.1f}% R22={rb['ret_2022']:+5.1f}% R26={rb['ret_2026']:+5.1f}%")

    print("\n=== STEP 3D: PLATEAU — pair_corr(Top1, Top2, 63d) > tau ===")
    for tau in [-0.20, -0.10, 0.00, 0.10, 0.20, 0.30, 0.40]:
        rb = simulate_gated_top2(scores_all, dsv_all, rets_all, cash_ret, X_full, pe50_all, rets["SPY"], pair_corr_thr=tau, pair_corr_win=63)
        m = rb["metrics"]
        ex = _compute_ex_years_sortino(rb["equity"], rf_s, (2022, 2026))
        print(f"  tau={tau:+.2f} | SRt={m['sortino']:.3f} ex22/26={ex:.3f} Shp={m['sharpe']:.3f} CAGR={m['cagr']*100:5.2f}% DD={m['max_dd']*100:6.2f}% Sng%={rb['forced_single_pct']:4.1f}% R22={rb['ret_2022']:+5.1f}% R26={rb['ret_2026']:+5.1f}%")

    print("\n=== STEP 3E: PLATEAU — real10y level > tau ===")
    for tau in [0.5, 1.0, 1.5, 2.0, 2.5]:
        rb = simulate_gated_top2(scores_all, dsv_all, rets_all, cash_ret, X_full, pe50_all, rets["SPY"], gate_single_mask=(real10y > tau).fillna(False).to_numpy())
        m = rb["metrics"]
        ex = _compute_ex_years_sortino(rb["equity"], rf_s, (2022, 2026))
        print(f"  tau={tau:4.1f}% | SRt={m['sortino']:.3f} ex22/26={ex:.3f} Shp={m['sharpe']:.3f} CAGR={m['cagr']*100:5.2f}% DD={m['max_dd']*100:6.2f}% Sng%={rb['forced_single_pct']:4.1f}% R22={rb['ret_2022']:+5.1f}% R26={rb['ret_2026']:+5.1f}%")

    print(f"\nDone in {time.time() - t0:.1f}s -> {out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
