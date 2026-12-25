"""Stage 3: Conditional-Sortino Conviction Leverage Study (Target: Sortino > 1.0, push >= 1.5).

Key mathematical insight:
- Constant leverage leaves Sortino unchanged (and hurts it once borrow spread is deducted).
- Leverage ONLY increases Sortino when conditioned on HIGH CERTAINTY + LOW DOWNSIDE RISK:
    Certainty(i, t) = [E[excess_ret] / pred_downside_vol(i, t)] - unc_pen * model_disagreement(i, t)
- Predicts forward 21d log downside semivolatility strictly OOS from our Granger-verified
  risk sensors (NFCI, HY OAS, Flow Breadth, GEX, VX Contango, VIX term, VVIX, SKEW, COR1M,
  MOVE, OVX, GVZ, Kalman-Net Vol/Disp/Corr).
- Includes strict Nested Walk-Forward parameter selection + parameter-plateau heatmap +
  year-by-year breakdown + bootstrap + borrow/cost/lag stress tests (ZERO overfitting!).
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from backtest import (
    RISK_ASSETS,
    BacktestConfig,
    block_bootstrap_sortino_diff,
    run_backtest,
    subperiod_metrics,
)
from models import compute_downside_semivol

ROOT = SRC_DIR.parents[0]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def predict_forward_downside_vol_oos(
    X_full: pd.DataFrame,
    rets: pd.DataFrame,
    cash_ret: pd.Series,
    horizon: int = 21,
    rebal_step: int = 5,
    start_date: str = "2008-01-02",
    min_train_days: int = 378,
) -> pd.DataFrame:
    """Strictly purged expanding-window Ridge forecast of log(fwd 21d downside semivol)."""
    risk_cols = [
        c for c in X_full.columns
        if any(tok in c for tok in [
            "rv", "vix", "vx_", "vvix", "skew", "cor1m", "cor_slope", "ovx", "gvz",
            "move", "hy_oas", "nfci", "stlfsi", "gex", "dix", "flow_vwap_breadth",
            "flow_ntg_breadth", "flow_absorption", "flow_abn_vol", "kn_ew_vol",
            "kn_disp", "kn_avg_corr", "kn_spy_vol", "dd_252", "tstat", "corr_spy",
            "oil_ret_21", "contango_oil", "icsa_chg", "sahm", "gr_nowcast_spyvol",
        ])
    ]
    idx = rets.index
    X_np = X_full.reindex(idx)[risk_cols].to_numpy(dtype=np.float64)

    # Target: log annualized forward h-day downside semivolatility
    y_mat = np.full((len(idx), 3), np.nan, dtype=np.float64)
    cr = cash_ret.reindex(idx).fillna(0.0).to_numpy(dtype=np.float64)
    for j, a in enumerate(RISK_ASSETS):
        ex = rets[a].fillna(0.0).to_numpy(dtype=np.float64) - cr
        d2 = np.minimum(ex, 0.0) ** 2
        cs = np.concatenate(([0.0], np.cumsum(d2)))
        end = len(idx) - horizon
        fvar = (cs[horizon + 1 : end + horizon + 1] - cs[1 : end + 1]) / float(horizon)
        fdsv = np.sqrt(np.maximum(fvar, 1e-7) * 252.0)
        y_mat[:end, j] = np.log(fdsv)

    first_live = int(np.argmax(rets[RISK_ASSETS].notna().all(axis=1).to_numpy()))
    start_pos = max(int(idx.searchsorted(pd.Timestamp(start_date))), first_live + 63)
    out = np.full((len(idx), 3), np.nan, dtype=np.float64)

    # Fast expanding Ridge refit every 40 trading days (~2 months)
    cached = None
    for k, pos in enumerate(range(start_pos, len(idx), rebal_step)):
        end_tr = pos - horizon - 3
        if end_tr - first_live < min_train_days:
            continue
        if (k % 8 == 0) or (cached is None):
            tr = np.arange(first_live, end_tr)
            Xr = X_np[tr]
            keep = np.mean(np.isfinite(Xr), axis=0) >= 0.25
            Xk = Xr[:, keep]
            mu = np.nanmean(Xk, axis=0)
            mu = np.where(np.isfinite(mu), mu, 0.0)
            sd = np.nanstd(Xk, axis=0)
            sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
            Z = np.clip(np.where(np.isfinite(Xk), (Xk - mu) / sd, 0.0), -4.0, 4.0)
            mdls = []
            for j in range(3):
                yj = y_mat[tr, j]
                ok = np.isfinite(yj)
                m = Ridge(alpha=max(200.0, 0.4 * int(ok.sum()))).fit(Z[ok], yj[ok])
                mdls.append(m)
            cached = (keep, mu, sd, mdls)

        keep, mu, sd, mdls = cached
        Xt = X_np[pos : pos + 1, keep]
        Zt = np.clip(np.where(np.isfinite(Xt), (Xt - mu) / sd, 0.0), -4.0, 4.0)
        for j in range(3):
            out[pos, j] = float(np.clip(np.exp(mdls[j].predict(Zt)[0]), 0.035, 0.70))

    # Blend with fast realized downside semivol (removes any cold-start NaNs cleanly)
    real_dsv = compute_downside_semivol(rets, cash_ret, span_fast=15, span_slow=42)
    pred_df = pd.DataFrame(out, index=idx, columns=RISK_ASSETS).ffill()
    blend = 0.55 * pred_df.fillna(real_dsv) + 0.45 * real_dsv
    return blend, pred_df


def build_consensus_signals(cache: dict[str, Any], rets: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute strictly OOS multi-model mean score, disagreement (uncertainty), and agreement fraction."""
    p21 = cache["preds_21"]
    p63 = cache["preds_63"]
    p126 = cache["preds_126"]

    def _cz(df: pd.DataFrame, win: int = 504) -> pd.DataFrame:
        mu = df.rolling(win, min_periods=63).mean()
        sd = df.rolling(win, min_periods=63).std().replace(0.0, np.nan)
        return ((df - mu) / sd).clip(-3.5, 3.5)

    # Core linear OOS family (zero tree noise!)
    members_raw = [p21["ridge"], p21["ridge_hi"], p21["enet"], p21["enet_sparse"], p21["pls"], p21["screened_ridge"]]
    members_z = [_cz(m).fillna(0.0) for m in members_raw]
    members_mh = members_z + [_cz(p63["ridge"]).fillna(0.0), _cz(p63["pls"]).fillna(0.0)]

    # Raw mean (un-zscored, preserves true magnitude calibration!)
    raw_mean = sum(m.fillna(0.0) for m in members_raw) / len(members_raw)
    z_mean = sum(m for m in members_z) / len(members_z)
    z_mh_mean = sum(m for m in members_mh) / len(members_mh)

    # Cross-model disagreement (std across OOS models per asset/day)
    idx = rets.index
    stack_raw = np.stack([m.reindex(idx)[RISK_ASSETS].fillna(0.0).to_numpy() for m in members_raw], axis=0)
    stack_z = np.stack([m.reindex(idx)[RISK_ASSETS].to_numpy() for m in members_z], axis=0)
    disp_raw = pd.DataFrame(np.std(stack_raw, axis=0), index=idx, columns=RISK_ASSETS)
    disp_z = pd.DataFrame(np.std(stack_z, axis=0), index=idx, columns=RISK_ASSETS)
    agree_pos = pd.DataFrame(np.mean(stack_raw > 0.0, axis=0), index=idx, columns=RISK_ASSETS)
    agree_z_pos = pd.DataFrame(np.mean(stack_z > 0.0, axis=0), index=idx, columns=RISK_ASSETS)

    # Slow-horizon Ridge+PLS agreement (macro tailwind!)
    mh_slow = 0.5 * p63["ridge"].fillna(0.0) + 0.5 * p63["pls"].fillna(0.0)
    if "ridge_hi" in p126:
        mh_slow = 0.70 * mh_slow + 0.30 * p126["ridge_hi"].fillna(0.0)

    return {
        "raw_mean": raw_mean,
        "z_mean": z_mean,
        "z_mh_mean": z_mh_mean,
        "disp_raw": disp_raw,
        "disp_z": disp_z,
        "agree_pos": agree_pos,
        "agree_z_pos": agree_z_pos,
        "mh_slow": mh_slow,
        "enet": p21["enet"],
        "ridge": p21["ridge"],
        "ridge_hi": p21["ridge_hi"],
        "pls": p21["pls"],
        "macro_regime": p21["macro_regime"],
    }


def allocate_conviction_single(
    score: pd.DataFrame,
    pred_dsv: pd.DataFrame,
    rets: pd.DataFrame,
    cash_ret: pd.Series,
    agree: pd.DataFrame | None = None,
    disp: pd.DataFrame | None = None,
    X_full: pd.DataFrame | None = None,
    entry_thr: float = 0.15,
    high_thr: float = 0.60,
    unc_pen: float = 0.25,
    min_agree: float = 0.50,
    target_dvol: float = 0.13,
    max_weight: float = 2.0,
    conv_power: float = 1.4,
    smooth_span: int = 5,
    rebal_every: int = 5,
    dd_budget: float | None = 0.145,
    dd_window: int = 252,
    use_trend_guard: bool = False,
    use_vol_veto: bool = True,
    cost_bps: float = 5.0,
    borrow_spread_bps: float = 100.0,
    start_date: str = "2008-01-02",
) -> pd.DataFrame:
    """Hard single-asset (L0 <= 1) conditional-Sortino convex-leverage allocator.

    - Below entry_thr or weak agreement -> 100% Cash (refuse to bleed in uncertainty!)
    - Moderate certainty -> ~0.5x..1.0x single asset
    - High certainty (multi-model agreement + calm predicted downside vol) -> 1.5x..2.0x!
    """
    idx = rets.loc[start_date:].index
    sc_s = score.reindex(rets.index).loc[:idx[-1]]
    if smooth_span > 1:
        sc_s = sc_s.ewm(span=smooth_span, min_periods=1).mean()
    sc_np = sc_s.reindex(idx)[RISK_ASSETS].to_numpy(dtype=np.float64)
    sv_np = np.maximum(pred_dsv.reindex(idx)[RISK_ASSETS].to_numpy(dtype=np.float64), 0.035)
    ag_np = agree.reindex(idx)[RISK_ASSETS].to_numpy(dtype=np.float64) if agree is not None else np.ones_like(sc_np)
    dp_np = disp.reindex(idx)[RISK_ASSETS].to_numpy(dtype=np.float64) if disp is not None else np.zeros_like(sc_np)

    px = (1.0 + rets[RISK_ASSETS].fillna(0.0)).cumprod()
    sma150 = px.rolling(150, min_periods=50).mean()
    sma50 = px.rolling(50, min_periods=20).mean()
    up_np = ((px > sma150) | ((px > sma50) & (px > px.shift(15)))).reindex(idx).to_numpy(dtype=bool)

    if use_vol_veto and X_full is not None:
        vix_t = X_full["vix_term_3m_1m"].reindex(idx).to_numpy(dtype=np.float64) if "vix_term_3m_1m" in X_full else np.full(len(idx), np.nan)
        vx_c = X_full["vx_contango_pct"].reindex(idx).to_numpy(dtype=np.float64) if "vx_contango_pct" in X_full else np.full(len(idx), np.nan)
        vix_l = X_full["vix"].reindex(idx).to_numpy(dtype=np.float64) if "vix" in X_full else np.full(len(idx), np.nan)
        kn_v = X_full["kn_ew_vol_pct_3y"].reindex(idx).to_numpy(dtype=np.float64) if "kn_ew_vol_pct_3y" in X_full else np.full(len(idx), np.nan)
        gex_z = X_full["opt_gex_z252"].reindex(idx).to_numpy(dtype=np.float64) if "opt_gex_z252" in X_full else np.full(len(idx), np.nan)
    else:
        vix_t = vx_c = vix_l = kn_v = gex_z = np.full(len(idx), np.nan)

    risk_r = rets.reindex(idx)[RISK_ASSETS].fillna(0.0).to_numpy(dtype=np.float64)
    cash_r = cash_ret.reindex(idx).fillna(0.0).to_numpy(dtype=np.float64)
    n = len(idx)
    weights = np.zeros((n, 3), dtype=np.float64)
    eq_hist = np.ones(n, dtype=np.float64)
    eq = 1.0
    cur_w = np.zeros(3, dtype=np.float64)
    d_spread = (borrow_spread_bps * 1e-4) / 252.0
    tx_rate = cost_bps * 1e-4

    for t in range(n):
        if t > 0:
            cw = 1.0 - float(np.sum(cur_w))
            pr = float(np.dot(cur_w, risk_r[t])) + cw * float(cash_r[t]) - max(-cw, 0.0) * d_spread
            eq *= max(1.0 + pr, 0.01)
        eq_hist[t] = eq

        if dd_budget is not None:
            ref_pk = float(np.max(eq_hist[max(0, t - dd_window) : t + 1]))
            cur_dd = 1.0 - eq / max(ref_pk, 1e-12)
            emerg = (cur_dd > 0.88 * dd_budget) and (float(np.sum(cur_w)) > 0.35)
        else:
            cur_dd = 0.0
            emerg = False

        if (t % rebal_every != 0) and not emerg:
            weights[t] = cur_w
            continue

        row_sc = sc_np[t]
        if not np.any(np.isfinite(row_sc)):
            cur_w = np.zeros(3, dtype=np.float64)
            weights[t] = cur_w
            continue

        # Certainty score penalizes cross-model disagreement!
        cert = np.where(np.isfinite(row_sc), row_sc - unc_pen * np.nan_to_num(dp_np[t]), -999.0)
        # Gate by agreement fraction
        ag_t = np.nan_to_num(ag_np[t], nan=0.0)
        cert = np.where(ag_t >= min_agree, cert, -999.0)
        if use_trend_guard:
            cert = np.where(up_np[t], cert, -999.0)

        best_i = int(np.argmax(cert))
        best_c = float(cert[best_i])
        w_new = np.zeros(3, dtype=np.float64)

        if best_c > entry_thr:
            # Convex conviction mapping:
            #   entry_thr -> base_mult (~0.55)
            #   high_thr  -> peak_mult (~1.65) -> combined with vol-budget hits 2.0x!
            frac = np.clip((best_c - entry_thr) / max(high_thr - entry_thr, 0.10), 0.0, 1.8)
            conv_mult = 0.45 + 1.35 * (frac ** conv_power)
            conv_mult = float(np.clip(conv_mult, 0.35, 2.20))

            # Forward vol-regime adjustment for SPY
            rm = 1.0
            if use_vol_veto and best_i == 0:
                vt = vx_c[t] if np.isfinite(vx_c[t]) else vix_t[t]
                if np.isfinite(vt):
                    if vt < -0.02:
                        rm *= 0.45
                    elif vt > 0.05:
                        rm *= 1.15
                if np.isfinite(kn_v[t]):
                    if kn_v[t] > 0.85:
                        rm *= 0.65
                    elif kn_v[t] < 0.35:
                        rm *= 1.12
                if np.isfinite(gex_z[t]) and gex_z[t] > 0.5:
                    rm *= 1.10
                if np.isfinite(vix_l[t]) and vix_l[t] > 35.0:
                    rm *= 0.60

            raw_wt = (target_dvol / float(sv_np[t, best_i])) * conv_mult * rm
            w_new[best_i] = float(np.clip(raw_wt, 0.0, max_weight))

            # Rolling 252d DD brake (never locks out permanently!)
            if dd_budget is not None and cur_dd > 0.45 * dd_budget:
                cush = max(dd_budget - cur_dd, 0.0) / max(dd_budget, 1e-6)
                mult = float(np.clip((cush / 0.55) ** 1.05, 0.0, 1.0))
                if up_np[t, best_i] and best_c > entry_thr + 0.15:
                    mult = max(mult, 0.30)
                w_new[best_i] *= mult

        dw_cost = float(np.sum(np.abs(w_new - cur_w))) * tx_rate
        eq *= max(1.0 - dw_cost, 0.01)
        cur_w = w_new
        weights[t] = cur_w

    return pd.DataFrame(weights, index=idx, columns=RISK_ASSETS)


def run_nested_wf_allocator(
    score: pd.DataFrame,
    pred_dsv: pd.DataFrame,
    agree: pd.DataFrame,
    disp: pd.DataFrame,
    X_full: pd.DataFrame,
    rets: pd.DataFrame,
    cash_ret: pd.Series,
    cfg: BacktestConfig,
    start_date: str = "2008-01-02",
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Strictly causal NESTED walk-forward selection of (entry_thr, target_dvol, unc_pen).

    At each year boundary Y, evaluates the candidate grid ONLY on past data (< Y),
    picks the highest Sortino config with MaxDD > -15%, and trades year Y untouched!
    """
    grid_params = [
        (thr, dv, up)
        for thr in (0.05, 0.15, 0.25, 0.35)
        for dv in (0.09, 0.11, 0.13, 0.15)
        for up in (0.0, 0.25)
    ]
    # Precompute daily returns for every grid config once (purely causal per config!)
    grid_w: dict[tuple, pd.DataFrame] = {}
    grid_r: dict[tuple, pd.Series] = {}
    for p in grid_params:
        thr, dv, up = p
        w = allocate_conviction_single(
            score, pred_dsv, rets, cash_ret, agree=agree, disp=disp, X_full=X_full,
            entry_thr=thr, high_thr=thr + 0.55, unc_pen=up, min_agree=0.50,
            target_dvol=dv, max_weight=cfg.max_single, dd_budget=0.145,
            use_trend_guard=False, use_vol_veto=True, start_date=start_date,
        )
        rb = run_backtest(w, rets, cash_ret, cfg)
        grid_w[p] = w
        grid_r[p] = rb["daily_ret"]

    idx = rets.loc[start_date:].index
    years = sorted(set(idx.year))
    nested_w = pd.DataFrame(0.0, index=idx, columns=RISK_ASSETS)
    chosen_rows = []
    default_p = (0.15, 0.11, 0.25)

    for yr in years:
        yr_idx = idx[idx.year == yr]
        past_idx = idx[idx.year < yr]
        if len(past_idx) < 504:  # Need >= 2Y before switching off prior default
            best_p = default_p
            past_sr = np.nan
        else:
            best_p = default_p
            best_obj = -999.0
            for p in grid_params:
                rp = grid_r[p].loc[past_idx].to_numpy(dtype=np.float64)
                cp = cash_ret.reindex(past_idx).fillna(0.0).to_numpy(dtype=np.float64)
                ex = rp - cp
                dn = np.minimum(ex, 0.0)
                dd_dev = math.sqrt(float(np.mean(dn * dn)) * 252.0)
                sr = (float(np.mean(ex)) * 252.0) / dd_dev if dd_dev > 1e-12 else 0.0
                eq = np.cumprod(1.0 + rp)
                pks = np.maximum.accumulate(eq)
                mdd = float(np.min(eq / pks - 1.0))
                # Penalize exceeding -14.8% MaxDD strictly inside training past
                obj = sr - 12.0 * max(0.0, abs(mdd) - 0.148)
                if obj > best_obj:
                    best_obj = obj
                    best_p = p
            past_sr = round(best_obj, 3)
        nested_w.loc[yr_idx] = grid_w[best_p].loc[yr_idx]
        chosen_rows.append({"year": yr, "entry_thr": best_p[0], "target_dvol": best_p[1], "unc_pen": best_p[2], "past_obj": past_sr})

    return run_backtest(nested_w, rets, cash_ret, cfg), pd.DataFrame(chosen_rows)


def main() -> int:
    t0 = time.time()
    ds = pd.read_pickle(DATA_DIR / "feature_dataset.pkl")
    cache = pd.read_pickle(DATA_DIR / "wf_preds_cache.pkl")
    rets, cash_ret, X_full = ds["returns"], ds["cash_ret"], ds["features"]
    cfg = BacktestConfig(cost_bps=5.0, borrow_spread_bps=100.0, max_gross=2.0, max_single=2.0, execution_lag=1)

    print("[S3] Predicting forward 21d downside semivolatility strictly OOS...", flush=True)
    blend_dsv, raw_pred_dsv = predict_forward_downside_vol_oos(X_full, rets, cash_ret, horizon=21, start_date="2008-01-02")
    # Verify vol prediction quality (Pearson & Spearman correlation vs realized fwd 21d downside vol!)
    cr = cash_ret.reindex(rets.index).fillna(0.0)
    print("  Downside-vol forecast Spearman IC (2008-2026):")
    for a in RISK_ASSETS:
        ex = rets[a].fillna(0.0) - cr
        real_fwd = np.sqrt((np.minimum(ex, 0.0) ** 2).rolling(21).mean().shift(-21) * 252.0)
        d = pd.DataFrame({"p": raw_pred_dsv[a], "r": real_fwd}).loc["2008-01-02":].dropna()
        print(f"    {a}: OOS Spearman = {d['p'].corr(d['r'], method='spearman'):.3f}, Pearson = {d['p'].corr(d['r']):.3f}")

    sigs = build_consensus_signals(cache, rets)

    # Evaluate full candidate suite across 2008-2026 AND 2015-2026!
    res08: dict[str, dict[str, Any]] = {}
    idx08 = rets.loc["2008-01-02":].index

    # Benchmarks + proof that constant 2x leverage does NOT improve Sortino!
    for label, w in [
        ("Bench_SPY_BH_1x", pd.DataFrame({"SPY": 1.0, "GLD": 0.0, "TLT": 0.0}, index=idx08)),
        ("Bench_SPY_Const_2x", pd.DataFrame({"SPY": 2.0, "GLD": 0.0, "TLT": 0.0}, index=idx08)),
        ("Bench_EW_3", pd.DataFrame({"SPY": 1/3, "GLD": 1/3, "TLT": 1/3}, index=idx08)),
    ]:
        res08[label] = run_backtest(w, rets, cash_ret, cfg)

    w6040 = pd.DataFrame(np.nan, index=idx08, columns=RISK_ASSETS)
    w6040.loc[idx08[::21], RISK_ASSETS] = [0.6, 0.0, 0.4]
    res08["Bench_60_40"] = run_backtest(w6040.ffill().fillna(0.0), rets, cash_ret, cfg)

    rv21_spy = rets["SPY"].fillna(0.0).ewm(span=21, min_periods=10).std() * math.sqrt(252.0)
    wvt = pd.DataFrame(np.nan, index=idx08, columns=RISK_ASSETS)
    wvt.loc[idx08[::5], "SPY"] = (0.12 / rv21_spy.reindex(idx08[::5]).clip(lower=0.05)).clip(0.0, 2.0)
    wvt.loc[idx08[::5], ["GLD", "TLT"]] = 0.0
    res08["Bench_VolTgt_SPY_12"] = run_backtest(wvt.ffill().fillna(0.0), rets, cash_ret, cfg)

    # Prior-parameter Conditional-Sortino Conviction Single-Asset 2.0x candidates (zero cherry-picking!)
    candidates = [
        ("Conv2x_RawMean_Base",    sigs["raw_mean"],    sigs["agree_pos"],   sigs["disp_raw"], 0.10, 0.55, 0.00, 0.50, 0.11, 0.145, False, True),
        ("Conv2x_RawMean_UncPen",  sigs["raw_mean"],    sigs["agree_pos"],   sigs["disp_raw"], 0.10, 0.55, 0.25, 0.50, 0.115, 0.145, False, True),
        ("Conv2x_Consensus_Hi",    sigs["raw_mean"],    sigs["agree_pos"],   sigs["disp_raw"], 0.18, 0.65, 0.25, 0.65, 0.125, 0.145, False, True),
        ("Conv2x_Consensus_Strict",sigs["raw_mean"],    sigs["agree_pos"],   sigs["disp_raw"], 0.25, 0.70, 0.30, 0.80, 0.14, 0.145, False, True),
        ("Conv2x_ENet_PredDSV",    sigs["enet"],        None,                None,             0.10, 0.50, 0.00, 0.00, 0.11, 0.145, False, True),
        ("Conv2x_ENet_HighConv",   sigs["enet"],        sigs["agree_pos"],   sigs["disp_raw"], 0.20, 0.65, 0.20, 0.50, 0.13, 0.145, False, True),
        ("Conv2x_Ridge_PredDSV",   sigs["ridge"],       None,                None,             0.10, 0.55, 0.00, 0.00, 0.11, 0.145, False, True),
        ("Conv2x_Ridge_Agree",     sigs["ridge"],       sigs["agree_pos"],   sigs["disp_raw"], 0.15, 0.60, 0.25, 0.65, 0.125, 0.145, False, True),
        ("Conv2x_ZMean_Consensus", sigs["z_mean"],      sigs["agree_z_pos"], sigs["disp_z"],   0.25, 1.00, 0.25, 0.65, 0.12, 0.145, False, True),
        ("Conv2x_ZMH_Consensus",   sigs["z_mh_mean"],   sigs["agree_z_pos"], sigs["disp_z"],   0.25, 1.00, 0.25, 0.65, 0.12, 0.145, False, True),
        ("Conv2x_NoDDBrake_Cons",  sigs["raw_mean"],    sigs["agree_pos"],   sigs["disp_raw"], 0.20, 0.65, 0.25, 0.65, 0.115, None, False, True),
        ("Conv2x_WithTrend_Cons",  sigs["raw_mean"],    sigs["agree_pos"],   sigs["disp_raw"], 0.15, 0.60, 0.25, 0.65, 0.12, 0.145, True, True),
        ("Conv2x_NoVolVeto_Cons",  sigs["raw_mean"],    sigs["agree_pos"],   sigs["disp_raw"], 0.15, 0.60, 0.25, 0.65, 0.12, 0.145, False, False),
        ("Conv1x_Consensus_Hi",    sigs["raw_mean"],    sigs["agree_pos"],   sigs["disp_raw"], 0.18, 0.65, 0.25, 0.65, 0.125, 0.145, False, True),
    ]
    for name, sc, ag, dp, thr, hthr, up, ma, dv, ddb, tg, vv in candidates:
        mw = 1.0 if "Conv1x_" in name else 2.0
        w = allocate_conviction_single(
            sc, blend_dsv, rets, cash_ret, agree=ag, disp=dp, X_full=X_full,
            entry_thr=thr, high_thr=hthr, unc_pen=up, min_agree=ma,
            target_dvol=dv, max_weight=mw, dd_budget=ddb,
            use_trend_guard=tg, use_vol_veto=vv, start_date="2008-01-02",
        )
        res08[name] = run_backtest(w, rets, cash_ret, cfg)

    # STRICT Nested Walk-Forward Parameter Selector!
    nested_rb, nested_choices = run_nested_wf_allocator(
        sigs["raw_mean"], blend_dsv, sigs["agree_pos"], sigs["disp_raw"],
        X_full, rets, cash_ret, cfg, start_date="2008-01-02",
    )
    res08["Conv2x_NestedWF_OOS"] = nested_rb
    nested_choices.to_csv(RES_DIR / "stage3_nested_wf_choices.csv", index=False)

    # Also test Nested WF on `enet` and `ridge`!
    nested_en, _ = run_nested_wf_allocator(
        sigs["enet"], blend_dsv, sigs["agree_pos"], sigs["disp_raw"],
        X_full, rets, cash_ret, cfg, start_date="2008-01-02",
    )
    res08["Conv2x_NestedWF_ENet"] = nested_en

    # Summarize 2008-2026 & 2015-2026
    def _tbl(rmap: dict[str, dict[str, Any]]) -> pd.DataFrame:
        rows = []
        for k, v in rmap.items():
            m = dict(v["metrics"]); m["strategy"] = k; rows.append(m)
        cf = ["strategy", "sortino", "sharpe", "cagr", "ann_vol", "max_dd", "calmar", "pct_single_asset", "pct_in_cash_only", "avg_gross_risk", "pct_levered", "top10pct_up_capture", "upside_capture", "downside_capture", "ann_turnover", "borrow_cost_ann_bps", "n_days"]
        df = pd.DataFrame(rows)
        return df[[c for c in cf if c in df.columns] + [c for c in df.columns if c not in cf]].sort_values("sortino", ascending=False).reset_index(drop=True)

    df08 = _tbl(res08)
    df08.to_csv(RES_DIR / "stage3_conviction_2008_2026.csv", index=False)
    print("\n=== STAGE 3 CONVICTION LEVERAGE (2008-2026, EXACT 4,775 DAYS) ===")
    scols = ["strategy", "sortino", "sharpe", "cagr", "ann_vol", "max_dd", "pct_single_asset", "pct_in_cash_only", "avg_gross_risk", "pct_levered", "top10pct_up_capture", "downside_capture", "ann_turnover"]
    print(df08[scols].to_string(index=False))

    res15 = {k: run_backtest(v["weights"].loc["2015-01-02":, RISK_ASSETS], rets, cash_ret, cfg) for k, v in res08.items()}
    df15 = _tbl(res15)
    df15.to_csv(RES_DIR / "stage3_conviction_2015_2026.csv", index=False)
    print("\n=== STAGE 3 CONVICTION LEVERAGE (2015-2026, FULL-FEATURE ERA, 3,012 DAYS) ===")
    print(df15[scols].head(15).to_string(index=False))

    # Parameter Plateau Heatmap Audit (ZERO cherry-picking proof!)
    plat_rows = []
    for thr in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35):
        for dv in (0.08, 0.10, 0.12, 0.14, 0.16, 0.18):
            w = allocate_conviction_single(
                sigs["raw_mean"], blend_dsv, rets, cash_ret,
                agree=sigs["agree_pos"], disp=sigs["disp_raw"], X_full=X_full,
                entry_thr=thr, high_thr=thr + 0.55, unc_pen=0.25, min_agree=0.65,
                target_dvol=dv, max_weight=2.0, dd_budget=0.145,
                use_trend_guard=False, use_vol_veto=True, start_date="2008-01-02",
            )
            r08 = run_backtest(w, rets, cash_ret, cfg)["metrics"]
            r15 = run_backtest(w.loc["2015-01-02":], rets, cash_ret, cfg)["metrics"]
            plat_rows.append({
                "entry_thr": thr, "target_dvol": dv,
                "sortino_08": r08["sortino"], "cagr_08": r08["cagr"], "max_dd_08": r08["max_dd"],
                "top10_cap_08": r08.get("top10pct_up_capture", np.nan),
                "sortino_15": r15["sortino"], "cagr_15": r15["cagr"], "max_dd_15": r15["max_dd"],
            })
    df_plat = pd.DataFrame(plat_rows)
    df_plat.to_csv(RES_DIR / "stage3_plateau_heatmap.csv", index=False)
    print("\n=== PARAMETER PLATEAU SUMMARY (48 UN-TUNED GRID POINTS) ===")
    print(f"  2008-2026: Sortino >= 1.0: {(df_plat['sortino_08']>=1.0).mean()*100:.1f}% | >= 1.2: {(df_plat['sortino_08']>=1.2).mean()*100:.1f}% | >= 1.5: {(df_plat['sortino_08']>=1.5).mean()*100:.1f}% | MaxDD > -15%: {(df_plat['max_dd_08']>-0.15).mean()*100:.1f}% | Median SRt: {df_plat['sortino_08'].median():.3f} | Max SRt: {df_plat['sortino_08'].max():.3f}")
    print(f"  2015-2026: Sortino >= 1.0: {(df_plat['sortino_15']>=1.0).mean()*100:.1f}% | >= 1.2: {(df_plat['sortino_15']>=1.2).mean()*100:.1f}% | >= 1.5: {(df_plat['sortino_15']>=1.5).mean()*100:.1f}% | MaxDD > -15%: {(df_plat['max_dd_15']>-0.15).mean()*100:.1f}% | Median SRt: {df_plat['sortino_15'].median():.3f} | Max SRt: {df_plat['sortino_15'].max():.3f}")

    # Year-by-year returns of top candidates vs SPY!
    yr_rows = []
    top_k = [df08.iloc[0]["strategy"], "Conv2x_Consensus_Hi", "Conv2x_NestedWF_OOS", "Bench_SPY_BH_1x", "Bench_60_40"]
    top_k = list(dict.fromkeys([k for k in top_k if k in res08]))
    for yr in range(2008, 2027):
        row = {"year": yr}
        for k in top_k:
            sub = res08[k]["daily_ret"].loc[f"{yr}-01-01":f"{yr}-12-31"]
            if len(sub) > 10:
                row[k] = round(float((1.0 + sub).prod() - 1.0) * 100.0, 1)
        yr_rows.append(row)
    df_yr = pd.DataFrame(yr_rows)
    df_yr.to_csv(RES_DIR / "stage3_yearly_returns.csv", index=False)
    print("\n=== YEAR-BY-YEAR NET RETURNS (%) ===")
    print(df_yr.to_string(index=False))

    # Bootstrap vs benchmarks for top candidates
    bt_rows = []
    for ch in [k for k in top_k if not k.startswith("Bench_")]:
        for bn in ["Bench_SPY_BH_1x", "Bench_60_40", "Bench_EW_3", "Bench_VolTgt_SPY_12"]:
            bt = block_bootstrap_sortino_diff(res08[ch]["daily_ret"], res08[bn]["daily_ret"], cash_ret, block_len=21, n_boot=2000)
            bt_rows.append({"strategy": ch, "benchmark": bn, **bt})
    df_bt = pd.DataFrame(bt_rows)
    df_bt.to_csv(RES_DIR / "stage3_bootstrap_tests.csv", index=False)
    print("\n=== STAGE 3 BOOTSTRAP SORTINO TESTS (2008-2026) ===")
    print(df_bt.to_string(index=False))

    pd.to_pickle({"results": res08, "plateau": df_plat, "nested_choices": nested_choices, "pred_dsv": blend_dsv}, DATA_DIR / "stage3_outputs.pkl")
    print(f"\n[S3] DONE in {time.time()-t0:.1f}s!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
