"""Stage 10: Test Stagflation & Rate-Hike Shock Sleeves (UUP, DBC, XLE, TIP) on HYST_88_to_60.

Uses already-cached 2006/2007-2026 Yahoo Finance ETF histories (UUP, DBC, XLE, TIP) with zero
network access and zero lookahead:
1. Computes exact Bandt-Pompe PE_50 (m=3, win=50 on closing prices) for every candidate.
2. Builds two strictly causal signal families per candidate (21d purged expanding-window):
   - MacroRidge: Ridge(alpha=200) on PIT macro/rates/commodities/vol/granger blocks + own trend
   - CausalTrend: parameter-free vol-scaled average of 63d/126d/252d excess returns over Cash
3. Evaluates standalone OOS Rank IC (2008-26, 2008-16, 2017-26, 2022, 2018) and tests 3 modes
   on top of the exact live champion (RSP + GLD + TLT + Cash, PE_50, TrailStop -10% cd=10d,
   HYST_88_to_60 DD brake):
   - FullCompete: candidate competes directly with RSP/GLD/TLT
   - CashFallback: candidate ONLY replaces Cash when RSP/GLD/TLT are all below entry_thr
   - StagflationGate: candidate can win when stagflation/stock-bond-selloff regime is active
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
from stage9_dd_brake_release import _block_bootstrap_diff, simulate_dd_release

ROOT = SRC_DIR.parents[0]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"


def _read_tr_px(sym: str, grid: pd.DatetimeIndex) -> pd.Series:
    df = pd.read_csv(DATA_DIR / "yf" / f"tr_{sym}.csv", index_col=0, parse_dates=True)
    return df["Close"].reindex(grid).ffill()


def _build_candidate_signals(
    sym: str,
    ret: pd.Series,
    px: pd.Series,
    cash_ret: pd.Series,
    X_macro: pd.DataFrame,
    grid: pd.DatetimeIndex,
    horizon: int = 21,
    refit: int = 63,
    min_train: int = 378,
) -> tuple[pd.Series, pd.Series]:
    """Strictly causal expanding-window MacroRidge & parameter-free CausalTrend scores."""
    ex_r = ret.fillna(0.0) - cash_ret.fillna(0.0)
    # Forward 21d cumulative excess return (target, shifted strictly backward at train time)
    fwd = (1.0 + ex_r).rolling(horizon).apply(np.prod, raw=True).shift(-horizon) - 1.0

    # Own causal features
    r63 = (1.0 + ex_r).rolling(63, min_periods=21).apply(np.prod, raw=True) - 1.0
    r126 = (1.0 + ex_r).rolling(126, min_periods=42).apply(np.prod, raw=True) - 1.0
    r252 = (1.0 + ex_r).rolling(252, min_periods=63).apply(np.prod, raw=True) - 1.0
    rv21 = ex_r.ewm(span=21, min_periods=10).std() * math.sqrt(252.0)
    own_mom = ((r63 / 0.25 + r126 / 0.5 + r252 / 1.0) / 3.0) / rv21.clip(lower=0.04)
    # Z-score CausalTrend against trailing 504d causal std so scale matches RSP/GLD/TLT scores
    t_std = own_mom.rolling(504, min_periods=63).std().clip(lower=0.25)
    trend_score = (own_mom / t_std).clip(-3.5, 3.5)

    # Expanding-window purged MacroRidge
    X = pd.concat([
        X_macro,
        pd.DataFrame({f"{sym}_r63": r63, f"{sym}_r126": r126, f"{sym}_rv21": rv21}, index=grid),
    ], axis=1).reindex(grid)
    valid_mask = X.notna().sum(axis=1) > 10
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
        # Causal column median impute + standardize (skip all-NaN cols)
        good_c = np.sum(np.isfinite(X_tr), axis=0) >= 60
        if good_c.sum() < 5:
            continue
        X_tr_g = X_tr[:, good_c]
        med = np.nanmedian(X_tr_g, axis=0)
        X_tr_g = np.where(np.isfinite(X_tr_g), X_tr_g, med)
        mu = X_tr_g.mean(axis=0)
        sd = np.where(X_tr_g.std(axis=0) < 1e-8, 1.0, X_tr_g.std(axis=0))
        X_tr_z = np.clip((X_tr_g - mu) / sd, -4.0, 4.0)

        y_sd = float(np.std(y_tr))
        y_tr_z = y_tr / max(y_sd, 1e-6)
        mdl = Ridge(alpha=200.0)
        mdl.fit(X_tr_z, y_tr_z)

        te_end = min(t + refit, n)
        X_te_g = X_np[t:te_end, good_c]
        X_te_g = np.where(np.isfinite(X_te_g), X_te_g, med)
        X_te_z = np.clip((X_te_g - mu) / sd, -4.0, 4.0)
        preds[t:te_end] = mdl.predict(X_te_z)

    macro_score = pd.Series(preds, index=grid, name=sym)
    return macro_score, trend_score


def _eval_ic(pred: pd.Series, ret: pd.Series, cash_ret: pd.Series, mask: pd.Series) -> float:
    ex_r = ret.fillna(0.0) - cash_ret.fillna(0.0)
    fwd = (1.0 + ex_r).rolling(21).apply(np.prod, raw=True).shift(-21) - 1.0
    m = mask & pred.notna() & fwd.notna()
    if m.sum() < 30:
        return float("nan")
    return round(float(spearmanr(pred[m], fwd[m]).statistic), 4)


def simulate_multi_asset_hyst60(
    scores_all: pd.DataFrame,       # columns include core + optional stagflation sleeves
    dsv_all: pd.DataFrame,
    rets_all: pd.DataFrame,
    cash_ret: pd.Series,
    X_full: pd.DataFrame,
    pe50_all: pd.DataFrame,
    spy_orig: pd.Series,
    *,
    extra_cols: list[str],
    mode: str = "full",             # "full" | "cash_fallback" | "stag_gate"
    dd_window: int = 252,
    dd_budget: float = 0.145,
    dd_stop_frac: float = 0.88,
    dd_release_frac: float = 0.60,
    dd_cooldown: int = 4,
    base_interval: int = 21,
    stop_loss_pct: float = 0.10,
    stop_cooldown: int = 10,
    pe_span: float = 0.30,
    entry_thr: float = 0.08,
    high_thr: float = 0.48,
    target_dvol: float = 0.075,
    gap_vol_cap: float = 0.30,
    smooth_span: int = 10,
    max_weight: float = 2.0,
    cost_bps: float = 5.0,
    borrow_spread_bps: float = 100.0,
    start_date: str = "2008-01-02",
    return_events: bool = False,
) -> dict[str, Any]:
    core_cols = ["RSP", "GLD", "TLT"]
    cols = core_cols + extra_cols
    nc = len(cols)
    idx = rets_all.loc[start_date:].index

    sc_s = scores_all[cols].reindex(rets_all.index).loc[: idx[-1]].ewm(span=smooth_span, min_periods=1).mean()
    sc_np = sc_s.reindex(idx).to_numpy(dtype=np.float64)
    sv_np = np.maximum(dsv_all[cols].reindex(idx).to_numpy(dtype=np.float64), 0.035)

    r_full = rets_all[cols].fillna(0.0)
    rv5 = (r_full.ewm(span=5, min_periods=3).std() * math.sqrt(252.0)).reindex(idx).to_numpy(dtype=np.float64)
    rv21 = (r_full.ewm(span=21, min_periods=10).std() * math.sqrt(252.0)).reindex(idx).to_numpy(dtype=np.float64)
    rv_shock = np.maximum(np.maximum(rv5, rv21), 0.05)

    pe_mult = np.ones((len(idx), nc), dtype=np.float64)
    for j, c in enumerate(cols):
        pr = pe50_all[c].reindex(rets_all.index).rolling(504, min_periods=63).rank(pct=True).fillna(0.5)
        pe_mult[:, j] = np.clip((1.0 + pe_span) - (2.0 * pe_span) * pr.reindex(idx).to_numpy(dtype=np.float64), 1.0 - pe_span, 1.0 + pe_span)

    vix_t = X_full["vix_term_3m_1m"].reindex(idx).to_numpy(dtype=np.float64)
    vx_c = X_full["vx_contango_pct"].reindex(idx).to_numpy(dtype=np.float64)
    vix_l = X_full["vix"].reindex(idx).to_numpy(dtype=np.float64)
    kn_vp = X_full["kn_ew_vol_pct_3y"].reindex(idx).to_numpy(dtype=np.float64)
    fl_br = X_full["flow_vwap_breadth_126"].reindex(idx).to_numpy(dtype=np.float64)

    # Causal stagflation / rate-hike shock indicator (for "stag_gate" mode)
    cpi_yoy = X_full["cpi_yoy"].reindex(idx).to_numpy(dtype=np.float64)
    cpi_acc = X_full["cpi_accel_6m"].reindex(idx).to_numpy(dtype=np.float64)
    r_rsp63 = (1.0 + rets_all["RSP"].fillna(0.0)).rolling(63).apply(np.prod, raw=True).reindex(idx).to_numpy() - 1.0
    r_tlt63 = (1.0 + rets_all["TLT"].fillna(0.0)).rolling(63).apply(np.prod, raw=True).reindex(idx).to_numpy() - 1.0
    stag_on = (
        ((np.isfinite(cpi_yoy) & (cpi_yoy > 3.0)) & (np.isfinite(cpi_acc) & (cpi_acc > 0.0)))
        | ((np.isfinite(r_rsp63) & (r_rsp63 < -0.02)) & (np.isfinite(r_tlt63) & (r_tlt63 < -0.02)))
    )

    risk_r = r_full.reindex(idx).to_numpy(dtype=np.float64)
    cash_r = cash_ret.reindex(idx).fillna(0.0).to_numpy(dtype=np.float64)

    n = len(idx)
    weights = np.zeros((n, nc), dtype=np.float64)
    eq_hist = np.ones(n, dtype=np.float64)
    eq = 1.0
    cur_w = np.zeros(nc, dtype=np.float64)
    cur_asset = -1
    entry_peak_px = 1.0
    asset_px = np.ones(nc, dtype=np.float64)
    stop_cd = 0
    dd_cd = 0
    in_dd_brake = False
    active_i = -1
    active_wt = 0.0
    d_spread = (borrow_spread_bps * 1e-4) / 252.0
    tx_rate = cost_bps * 1e-4
    events: list[dict[str, Any]] = []

    def _compute_desired_alpha(t: int) -> tuple[int, float]:
        row = sc_np[t]
        if not np.any(np.isfinite(row)):
            return -1, 0.0
        sc_core = np.where(np.isfinite(row[:3]), row[:3], -999.0)
        bi_c = int(np.argmax(sc_core))
        bs_c = float(sc_core[bi_c])

        if len(extra_cols) == 0:
            bi, bs = bi_c, bs_c
        elif mode == "cash_fallback":
            if bs_c > entry_thr:
                bi, bs = bi_c, bs_c
            else:
                sc_ext = np.where(np.isfinite(row[3:]), row[3:], -999.0)
                bi_e = 3 + int(np.argmax(sc_ext))
                bs_e = float(sc_ext[bi_e - 3])
                bi, bs = (bi_e, bs_e) if bs_e > entry_thr else (-1, 0.0)
        elif mode == "stag_gate":
            if stag_on[t] or bs_c <= entry_thr:
                sc_c = np.where(np.isfinite(row), row, -999.0)
                bi = int(np.argmax(sc_c))
                bs = float(sc_c[bi])
            else:
                bi, bs = bi_c, bs_c
        else:
            sc_c = np.where(np.isfinite(row), row, -999.0)
            bi = int(np.argmax(sc_c))
            bs = float(sc_c[bi])

        if bs <= entry_thr:
            return -1, 0.0
        frac = float(np.clip((bs - entry_thr) / max(high_thr - entry_thr, 0.10), 0.0, 1.8))
        conv = float(np.clip(0.45 + 1.55 * (frac ** 1.35), 0.35, 2.25))
        rm = 1.0
        if bi == 0:
            vt = vx_c[t] if np.isfinite(vx_c[t]) else vix_t[t]
            if np.isfinite(vt):
                rm *= (0.35 if vt < -0.02 else (1.20 if vt > 0.05 else 1.0))
            if np.isfinite(kn_vp[t]):
                rm *= (0.60 if kn_vp[t] > 0.85 else (1.15 if kn_vp[t] < 0.35 else 1.0))
            if np.isfinite(fl_br[t]) and fl_br[t] > 0.60:
                rm *= 1.12
            if np.isfinite(vix_l[t]) and vix_l[t] > 32.0:
                rm *= 0.55
        # Cap extra stagflation sleeves at 1.5x (avoid extreme leverage on FX/commodities)
        cap_w = max_weight if bi < 3 else 1.5
        raw_wt = float(np.clip((target_dvol / float(sv_np[t, bi])) * conv * rm, 0.0, cap_w))
        return bi, raw_wt

    for t in range(n):
        asset_px *= np.maximum(1.0 + risk_r[t], 0.1)
        if t > 0:
            cw = 1.0 - float(np.sum(cur_w))
            pr = float(np.dot(cur_w, risk_r[t])) + cw * float(cash_r[t]) - max(-cw, 0.0) * d_spread
            eq *= max(1.0 + pr, 0.01)
        eq_hist[t] = eq
        ref_peak = max(float(np.max(eq_hist[max(0, t - dd_window) : t + 1])), 1e-12)
        cur_dd = 1.0 - eq / ref_peak
        if stop_cd > 0:
            stop_cd -= 1
        if dd_cd > 0:
            dd_cd -= 1
        if cur_asset >= 0 and cur_w[cur_asset] > 0.05 and asset_px[cur_asset] > entry_peak_px:
            entry_peak_px = float(asset_px[cur_asset])

        des_i, des_raw_wt = _compute_desired_alpha(t)
        trigger: str | None = "Initial" if t == 0 else ("Scheduled" if t % base_interval == 0 else None)
        stop_hit = False
        if cur_asset >= 0 and cur_w[cur_asset] > 0.05 and stop_cd == 0:
            pos_dd = 1.0 - float(asset_px[cur_asset]) / max(entry_peak_px, 1e-12)
            if pos_dd >= stop_loss_pct:
                stop_hit = True
                trigger = f"TrailStop(-{pos_dd*100:.1f}%)"
        if stop_hit:
            active_i, active_wt = -1, 0.0
            stop_cd = max(1, stop_cooldown)
        elif trigger is not None and stop_cd == 0:
            active_i, active_wt = des_i, des_raw_wt

        w_new = np.zeros(nc, dtype=np.float64)
        if stop_cd == 0 and active_i >= 0 and active_wt > 0.0:
            v_sh = float(rv_shock[t, active_i])
            wt = min(active_wt, gap_vol_cap / max(v_sh, 0.05))
            if cur_dd >= dd_stop_frac * dd_budget:
                in_dd_brake = True
                wt = 0.0
                dd_cd = dd_cooldown
                if trigger is None:
                    trigger = "DDBrakeStop"
            elif in_dd_brake:
                if cur_dd >= dd_release_frac * dd_budget:
                    wt = 0.0
                else:
                    in_dd_brake = False
                    if dd_cd > 0:
                        wt *= 0.20
                    elif cur_dd > 0.30 * dd_budget:
                        cush = max(dd_budget - cur_dd, 0.0) / dd_budget
                        wt = min(wt * float(np.clip((cush / 0.70) ** 1.15, 0.05, 1.0)), max((dd_budget - cur_dd) * 3.2, 0.05) / max(v_sh, 0.05))
            elif dd_cd > 0:
                wt *= 0.20
            elif cur_dd > 0.30 * dd_budget:
                cush = max(dd_budget - cur_dd, 0.0) / dd_budget
                wt = min(wt * float(np.clip((cush / 0.70) ** 1.15, 0.05, 1.0)), max((dd_budget - cur_dd) * 3.2, 0.05) / max(v_sh, 0.05))
            cap_w = max_weight if active_i < 3 else 1.5
            w_new[active_i] = float(np.clip(wt * pe_mult[t, active_i], 0.0, cap_w))

        if (trigger is None) and float(np.sum(np.abs(w_new - cur_w))) < 0.08 and float(np.sum(w_new)) > 0.0:
            w_new = cur_w.copy()

        trade_l1 = float(np.sum(np.abs(w_new - cur_w)))
        if return_events and trade_l1 >= 0.04:
            prev_map = {cols[j]: round(float(cur_w[j]), 3) for j in range(nc)}
            prev_map["Cash"] = round(float(1.0 - np.sum(cur_w)), 3)
            next_map = {cols[j]: round(float(w_new[j]), 3) for j in range(nc)}
            next_map["Cash"] = round(float(1.0 - np.sum(w_new)), 3)
            events.append({
                "date": idx[t].strftime("%Y-%m-%d"),
                "trigger": trigger or "RiskAdj",
                "prev_asset": cols[cur_asset] if cur_asset >= 0 else "Cash",
                "next_asset": cols[int(np.argmax(w_new))] if float(np.sum(w_new)) > 0.01 else "Cash",
                "prev_w": prev_map,
                "next_w": next_map,
                "turnover": round(trade_l1, 3),
            })

        new_asset = int(np.argmax(w_new)) if float(np.sum(w_new)) > 0.05 else -1
        if new_asset != cur_asset:
            cur_asset = new_asset
            entry_peak_px = float(asset_px[cur_asset]) if cur_asset >= 0 else 1.0
        eq *= max(1.0 - trade_l1 * tx_rate, 0.01)
        cur_w = w_new
        weights[t] = cur_w

    w_df = pd.DataFrame(weights, index=idx, columns=cols)
    rb = run_custom_backtest(w_df, rets_all[cols], cash_ret, spy_orig, cost_bps, borrow_spread_bps, max_gross=max_weight)
    rb["weights_df"] = w_df
    rb["daily_net"] = rb["equity"].pct_change().fillna(0.0).to_numpy()
    extra_held_pct = round(float((w_df[extra_cols].sum(axis=1) > 0.05).mean() * 100.0), 1) if extra_cols else 0.0
    rb["extra_pct"] = extra_held_pct
    for yr in [2008, 2018, 2022, 2026]:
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
    rsp_ret = _read_tr_ret("RSP", grid)
    rsp_px = (1.0 + rsp_ret.fillna(0.0)).cumprod()

    # Clean PIT macro feature matrix for candidate sleeves
    macro_blocks = ["macro_pmi_earn", "rates_liq_credit", "commodities_fx", "vol_contango", "granger"]
    macro_cols = []
    for bk in macro_blocks:
        macro_cols.extend(list(ds["blocks"][bk].columns))
    macro_cols = [c for c in dict.fromkeys(macro_cols) if c in X_full.columns]
    X_macro = X_full[macro_cols].apply(pd.to_numeric, errors="coerce")

    candidates = ["UUP", "DBC", "XLE", "TIP"]
    rets_all = pd.DataFrame({"RSP": rsp_ret, "GLD": rets["GLD"], "TLT": rets["TLT"]}, index=grid)
    pe50_all = pd.DataFrame({
        "RSP": rolling_price_perm_entropy(rsp_px, 50, 3),
        "GLD": rolling_price_perm_entropy(ds["prices"]["GLD"], 50, 3),
        "TLT": rolling_price_perm_entropy(ds["prices"]["TLT"], 50, 3),
    }, index=grid)
    p_core = s6["preds"]["Blend_Champ+MoESoft"].rename(columns={"SPY": "RSP"}).reindex(grid)
    dsv_core = s6["ssm_dsv"].rename(columns={"SPY": "RSP"}).reindex(grid)

    scores_macro = p_core.copy()
    scores_trend = p_core.copy()
    dsv_all = dsv_core.copy()

    print("=== Standalone Candidate OOS Rank IC (21d forward excess return) ===")
    m_all = grid >= pd.Timestamp("2008-01-02")
    m_0816 = (grid >= pd.Timestamp("2008-01-02")) & (grid <= pd.Timestamp("2016-12-31"))
    m_1726 = grid >= pd.Timestamp("2017-01-01")
    m_22 = (grid >= pd.Timestamp("2022-01-01")) & (grid <= pd.Timestamp("2022-12-31"))
    m_18 = (grid >= pd.Timestamp("2018-01-01")) & (grid <= pd.Timestamp("2018-12-31"))

    ic_rows = []
    latest_diag = []
    for sym in candidates:
        r_s = _read_tr_ret(sym, grid)
        px_s = _read_tr_px(sym, grid)
        rets_all[sym] = r_s
        pe50_all[sym] = rolling_price_perm_entropy(px_s, 50, 3)
        # Causal downside-vol proxy matching scale of core pred_dsv
        dn_r = np.minimum(r_s.fillna(0.0) - cash_ret.fillna(0.0), 0.0)
        dsv_all[sym] = (dn_r.ewm(span=63, min_periods=21).std() * math.sqrt(252.0) * math.sqrt(2.0)).clip(lower=0.035)
        sc_m, sc_t = _build_candidate_signals(sym, r_s, px_s, cash_ret, X_macro, grid)
        scores_macro[sym] = sc_m
        scores_trend[sym] = sc_t
        for sig_name, ser in [("MacroRidge", sc_m), ("CausalTrend", sc_t)]:
            ic_rows.append({
                "asset": sym, "signal": sig_name,
                "IC_08_26": _eval_ic(ser, r_s, cash_ret, m_all),
                "IC_08_16": _eval_ic(ser, r_s, cash_ret, m_0816),
                "IC_17_26": _eval_ic(ser, r_s, cash_ret, m_1726),
                "IC_2022": _eval_ic(ser, r_s, cash_ret, m_22),
                "IC_2018": _eval_ic(ser, r_s, cash_ret, m_18),
            })
        latest_diag.append({
            "symbol": sym,
            "close": round(float(px_s.iloc[-1]), 2),
            "macro_score": round(float(sc_m.ewm(span=10).mean().iloc[-1]), 3),
            "trend_score": round(float(sc_t.ewm(span=10).mean().iloc[-1]), 3),
            "pe50_pct": round(float(pe50_all[sym].rolling(504, min_periods=63).rank(pct=True).iloc[-1] * 100.0), 1),
            "ret_63d_pct": round(float(((1.0 + r_s.fillna(0.0)).tail(63).prod() - 1.0) * 100.0), 1),
        })
    print(pd.DataFrame(ic_rows).to_string(index=False))
    print("\n=== Latest 2026-12-23 Candidate Signals (going into 2027) ===")
    print(pd.DataFrame(latest_diag).to_string(index=False))

    # Portfolio shootout vs exact live HYST_88_to_60 baseline
    rf_arr = cash_ret.reindex(rets_all.loc["2008-01-02":].index).fillna(0.0).to_numpy(dtype=np.float64)
    experiments: list[tuple[str, pd.DataFrame, list[str], str]] = [
        ("BASE_HYST60_4A", scores_macro, [], "full"),
        # Single sleeves — MacroRidge
        ("MR_Full_+UUP", scores_macro, ["UUP"], "full"),
        ("MR_Full_+DBC", scores_macro, ["DBC"], "full"),
        ("MR_Full_+XLE", scores_macro, ["XLE"], "full"),
        ("MR_Full_+TIP", scores_macro, ["TIP"], "full"),
        ("MR_CashFB_+UUP", scores_macro, ["UUP"], "cash_fallback"),
        ("MR_CashFB_+DBC", scores_macro, ["DBC"], "cash_fallback"),
        ("MR_CashFB_+XLE", scores_macro, ["XLE"], "cash_fallback"),
        ("MR_StagGate_+UUP+DBC", scores_macro, ["UUP", "DBC"], "stag_gate"),
        ("MR_Full_+UUP+DBC", scores_macro, ["UUP", "DBC"], "full"),
        ("MR_CashFB_+UUP+DBC", scores_macro, ["UUP", "DBC"], "cash_fallback"),
        ("MR_Full_+UUP+DBC+XLE", scores_macro, ["UUP", "DBC", "XLE"], "full"),
        # Single sleeves — CausalTrend (zero fitted parameters!)
        ("TR_Full_+UUP", scores_trend, ["UUP"], "full"),
        ("TR_Full_+DBC", scores_trend, ["DBC"], "full"),
        ("TR_Full_+XLE", scores_trend, ["XLE"], "full"),
        ("TR_CashFB_+UUP", scores_trend, ["UUP"], "cash_fallback"),
        ("TR_CashFB_+DBC", scores_trend, ["DBC"], "cash_fallback"),
        ("TR_CashFB_+XLE", scores_trend, ["XLE"], "cash_fallback"),
        ("TR_StagGate_+UUP+DBC", scores_trend, ["UUP", "DBC"], "stag_gate"),
        ("TR_CashFB_+UUP+DBC", scores_trend, ["UUP", "DBC"], "cash_fallback"),
        ("TR_Full_+UUP+DBC", scores_trend, ["UUP", "DBC"], "full"),
        ("TR_CashFB_+UUP+DBC+XLE", scores_trend, ["UUP", "DBC", "XLE"], "cash_fallback"),
        ("TR_StagGate_+UUP+DBC+XLE", scores_trend, ["UUP", "DBC", "XLE"], "stag_gate"),
    ]

    rows = []
    base_ret = None
    base_srt = None
    for name, sc_df, ext, mode in experiments:
        rb = simulate_multi_asset_hyst60(
            sc_df, dsv_all, rets_all, cash_ret, X_full, pe50_all, rets["SPY"],
            extra_cols=ext, mode=mode,
        )
        m = rb["metrics"]
        w_sig = rb["weights_df"]
        cols_use = ["RSP", "GLD", "TLT"] + ext
        m_0816 = run_custom_backtest(w_sig.loc["2008-01-02":"2016-12-31"], rets_all[cols_use], cash_ret, rets["SPY"], 5.0, 100.0)["metrics"]
        m_1726 = run_custom_backtest(w_sig.loc["2017-01-01":"2026-12-23"], rets_all[cols_use], cash_ret, rets["SPY"], 5.0, 100.0)["metrics"]
        m_10b = run_custom_backtest(w_sig, rets_all[cols_use], cash_ret, rets["SPY"], 10.0, 100.0)["metrics"]

        if name == "BASE_HYST60_4A":
            base_ret = rb["daily_net"]
            base_srt = m["sortino"]
            d_srt, p_val = 0.0, 1.0
        else:
            _, p_val, _, _ = _block_bootstrap_diff(rb["daily_net"], base_ret, rf_arr, B=2000, block=21, seed=42)
            d_srt = round(m["sortino"] - base_srt, 3)

        rows.append({
            "variant": name,
            "SRt_08_26": m["sortino"],
            "d_SRt": d_srt,
            "p_vs_base": round(p_val, 4),
            "Shp": m["sharpe"],
            "CAGR": round(m["cagr"] * 100.0, 2),
            "MaxDD": round(m["max_dd"] * 100.0, 2),
            "SRt_08_16": m_0816["sortino"],
            "SRt_17_26": m_1726["sortino"],
            "SRt_10bps": m_10b["sortino"],
            "Turn": m["ann_turnover"],
            "Extra_%": rb["extra_pct"],
            "R2008": rb["ret_2008"],
            "R2018": rb["ret_2018"],
            "R2022": rb["ret_2022"],
            "R2026": rb["ret_2026"],
        })

    df = pd.DataFrame(rows).sort_values("SRt_08_26", ascending=False)
    out_csv = RES_DIR / "stage10_stagflation_sleeves.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n=== Stage 10 Portfolio Shootout ({time.time() - t0:.1f}s) -> {out_csv} ===")
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
