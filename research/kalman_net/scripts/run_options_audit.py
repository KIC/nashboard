"""Step 7: Comprehensive SPY Options-Trading Edge Audit + 20-Year Long-Sample Validation."""

from __future__ import annotations

import json
import logging
import pickle
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from kf_nn import CACHE_DIR, RESULTS_DIR, load_config
from kf_nn.baselines import (
    ewma_variance_forecast,
    fit_garch11,
    fit_gjr_garch11,
    fit_har_rv,
    garch11_forecast,
    gjr_garch11_forecast,
    har_rv_forecast,
)
from kf_nn.data import compute_single_targets, load_research_data
from kf_nn.eval import (
    diebold_mariano_test,
    eval_variance_metrics,
    newey_west_tstat,
    qlike_np,
    stationary_bootstrap_sharpe_diff,
)
from kf_nn.options_edge import (
    apply_short_slippage_fix,
    compare_vs_benchmark,
    compute_tranche_pnls,
    ols_encompassing_hac,
    simulate_nonoverlapping_strategy,
    simulate_overlapping_signed,
    vol_managed_backtest,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("run_options_audit")


def _fit_spy_econometric_baselines(
    dates: pd.DatetimeIndex,
    spy_r: np.ndarray,
    mkt_ew_r: np.ndarray,
    spy_start_idx: int,
    h: int,
) -> dict[str, np.ndarray]:
    """Fit EWMA, GARCH(1,1), GJR-GARCH(1,1), and HAR-RV strictly causally with quarterly refits.

    Uses long-history mkt_ew_r prior to SPY start (2020-11) for stable MLE estimation, then
    feeds exact SPY returns through the filter forward.
    """
    n = len(dates)
    ew94 = ewma_variance_forecast(spy_r, 0.94, h)
    ew97 = ewma_variance_forecast(spy_r, 0.97, h)
    garch_p = np.full(n, np.nan, dtype=np.float64)
    gjr_p = np.full(n, np.nan, dtype=np.float64)
    har_p = np.full(n, np.nan, dtype=np.float64)

    # Stitched causal return history for fitting (mkt_ew prior to first SPY return, SPY thereafter)
    first_spy = int(np.where(np.isfinite(spy_r))[0][0])
    r_stitch = np.where(np.arange(n) >= first_spy, np.nan_to_num(spy_r, nan=0.0), np.nan_to_num(mkt_ew_r, nan=0.0))
    y_stitch = np.cumsum(r_stitch)
    v20_stitch = ewma_variance_forecast(r_stitch, 0.5 ** (1.0 / 20.0), 1)
    rv_stitch = compute_single_targets(y_stitch, r_stitch, v20_stitch, h)["rv_fwd"]

    t0 = spy_start_idx
    while t0 < n:
        t1 = min(t0 + 63, n)
        tr_end = t0 - h - 2
        r_tr = r_stitch[max(0, tr_end - 2520) : tr_end]
        rv_tr = rv_stitch[max(0, tr_end - 2520) : tr_end]
        om, a, b = fit_garch11(r_tr)
        garch_p[t0:t1] = garch11_forecast(r_stitch[:t1], om, a, b, h)[t0:t1]
        om2, a2, g2, b2 = fit_gjr_garch11(r_tr)
        gjr_p[t0:t1] = gjr_garch11_forecast(r_stitch[:t1], om2, a2, g2, b2, h)[t0:t1]
        coef, rvar = fit_har_rv(r_tr, rv_tr)
        har_p[t0:t1] = har_rv_forecast(r_stitch[:t1], coef, rvar)[t0:t1]
        t0 = t1

    return {"EWMA_94": ew94, "EWMA_97": ew97, "GARCH_11": garch_p, "GJR_GARCH": gjr_p, "HAR_RV": har_p}


def _causal_expanding_vol_scale(spy_var_proxy: np.ndarray, mkt_var_proxy: np.ndarray, start_idx: int) -> np.ndarray:
    """Strictly causal scaling factor matching sector proxy variance level to SPY variance level."""
    n = len(spy_var_proxy)
    out = np.full(n, 1.0, dtype=np.float64)
    for t in range(start_idx, n):
        s_hist = spy_var_proxy[:t]
        m_hist = mkt_var_proxy[:t]
        ok = np.isfinite(s_hist) & np.isfinite(m_hist) & (s_hist > 1e-10) & (m_hist > 1e-10)
        if int(np.sum(ok)) >= 60:
            ratio = float(np.median(s_hist[ok]) / np.median(m_hist[ok]))
            out[t] = float(np.clip(ratio, 0.25, 2.5))
    return out


def _causal_rolling_quantiles(x: np.ndarray, lo_q: float = 0.25, hi_q: float = 0.75, min_periods: int = 63, window: int = 252) -> tuple[np.ndarray, np.ndarray]:
    s = pd.Series(x)
    qlo = s.rolling(window, min_periods=min_periods).quantile(lo_q).to_numpy(dtype=np.float64)
    qhi = s.rolling(window, min_periods=min_periods).quantile(hi_q).to_numpy(dtype=np.float64)
    return qlo, qhi


def main() -> None:
    cfg = load_config()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    data = load_research_data(use_cache=True, cfg=cfg)

    with (CACHE_DIR / "single_asset_oos_bundle.pkl").open("rb") as fh:
        sa_bundle = pickle.load(fh)
    with (CACHE_DIR / "multivariate_oos_bundle.pkl").open("rb") as fh:
        mv_bundle = pickle.load(fh)

    dates = data.dates
    n = len(dates)
    opt_cfg = cfg["options"]
    r_free = float(opt_cfg["r_free"])
    delta_t = float(opt_cfg["delta_target"])
    skew_p = float(opt_cfg["skew_put_30d_pts"]) / 100.0
    skew_c = float(opt_cfg["skew_call_30d_pts"]) / 100.0
    blk = int(opt_cfg["bootstrap_blocks"])
    reps = int(opt_cfg["bootstrap_reps"])

    spy_df = data.aux_bars["SPY"].reindex(dates)
    vix_ser = data.aux_bars["^VIX"]["close"].reindex(dates)
    vix3m_ser = data.aux_bars["^VIX3M"]["close"].reindex(dates)
    vx_c_ser = data.vx_term["vx_contango_pct"].reindex(dates)

    spy_close = spy_df["close"].to_numpy(dtype=np.float64)
    spy_y = np.where(spy_close > 0, np.log(spy_close), np.nan)
    spy_r = np.full(n, np.nan, dtype=np.float64)
    spy_r[1:] = spy_y[1:] - spy_y[:-1]
    vix = vix_ser.to_numpy(dtype=np.float64)
    vix3m = vix3m_ser.to_numpy(dtype=np.float64)
    vx_contango = vx_c_ser.to_numpy(dtype=np.float64)
    mkt_ew_r = data.mkt_log_ret_ew.to_numpy(dtype=np.float64)
    mkt_dvw_r = data.mkt_log_ret_dvw.to_numpy(dtype=np.float64)

    eval_start_dt = pd.Timestamp("2021-01-04")
    eval_start = int(np.searchsorted(dates, eval_start_dt))
    eval_end = n

    # ---- 1. Assemble all causal h-step SPY variance forecasts ----
    preds_by_h: dict[int, dict[str, np.ndarray]] = {}
    rv_by_h: dict[int, np.ndarray] = {}
    iv_by_h: dict[int, np.ndarray] = {}

    for h in (5, 21, 63):
        ann_factor = 252.0 / float(h)
        v20_spy = ewma_variance_forecast(spy_r, 0.5 ** (1.0 / 20.0), 1)
        rv_h = compute_single_targets(spy_y, spy_r, v20_spy, h)["rv_fwd"]
        rv_by_h[h] = rv_h

        # Use VIX3M for h=63 where available, VIX for h=5, 21
        iv_ann = np.where(np.isfinite(vix3m), vix3m / 100.0, vix / 100.0) if h == 63 else (vix / 100.0)
        iv_by_h[h] = iv_ann

        bl = _fit_spy_econometric_baselines(dates, spy_r, mkt_ew_r, eval_start, h)
        # Causal SPY scaling for multivariate sector proxy (EW is ~0.97x SPY, DVW is ~1.35x SPY -> scale causally!)
        ew_scale = _causal_expanding_vol_scale(spy_r * spy_r, mkt_ew_r * mkt_ew_r, eval_start)
        mv_ew_raw = mv_bundle["spy_proxy_by_h"][h]["ew_port_var"]
        mv_sp_raw = mv_bundle["spy_proxy_by_h"][h]["spy_proxy_var_ew"]
        mv_sp_scaled = mv_sp_raw * ew_scale

        d_h: dict[str, np.ndarray] = {
            "KF_Single_Q": sa_bundle["spy_quarterly_oof"][h]["spy_oof"]["s2_hat"],
            "KF_Single_Ann": sa_bundle["spy_annual_oof"][h]["s2_hat"],
            "KF_Multi_EW": mv_ew_raw,
            "KF_Multi_Proxy": mv_sp_scaled,
            "EWMA_94": bl["EWMA_94"],
            "EWMA_97": bl["EWMA_97"],
            "GARCH_11": bl["GARCH_11"],
            "GJR_GARCH": bl["GJR_GARCH"],
            "HAR_RV": bl["HAR_RV"],
        }
        if h == 21 and "s6_flow_spy" in sa_bundle and sa_bundle["s6_flow_spy"] is not None:
            d_h["KF_Single_Flow"] = sa_bundle["s6_flow_spy"]["s2_hat"]
            dvw_scale = _causal_expanding_vol_scale(spy_r * spy_r, mkt_dvw_r * mkt_dvw_r, eval_start)
            d_h["KF_Multi_DVW_Scaled"] = mv_bundle["spy_proxy_dvw_h21"] * dvw_scale

        # Add causally bias-corrected VIX variance forecast (expanding MZ regression)
        vix_var = (iv_ann ** 2) * (h / 252.0)
        vix_bc = np.full(n, np.nan, dtype=np.float64)
        for t in range(eval_start, n):
            tr_end = t - h - 1
            if tr_end < 60:
                vix_bc[t] = vix_var[t]
                continue
            ok_v = np.isfinite(rv_h[:tr_end]) & np.isfinite(vix_var[:tr_end]) & (rv_h[:tr_end] > 1e-10) & (vix_var[:tr_end] > 1e-10)
            if int(np.sum(ok_v)) >= 40:
                lx = np.log(vix_var[:tr_end][ok_v])
                ly = np.log(rv_h[:tr_end][ok_v])
                slope = float(np.cov(lx, ly, ddof=0)[0, 1] / max(np.var(lx), 1e-12))
                inter = float(np.mean(ly) - slope * np.mean(lx))
                rvar = float(np.var(ly - (inter + slope * lx)))
                if np.isfinite(vix_var[t]) and vix_var[t] > 1e-10:
                    vix_bc[t] = float(np.exp(np.clip(inter + slope * np.log(vix_var[t]) + 0.5 * rvar, -15.0, 2.0)))
            else:
                vix_bc[t] = vix_var[t]
        d_h["VIX_Raw"] = vix_var
        d_h["VIX_Causal_BC"] = vix_bc
        preds_by_h[h] = d_h

    # ---- 2. Statistical Encompassing & SPY Volatility Shootout ----
    enc_rows = []
    for h in (5, 21, 63):
        rv_h = rv_by_h[h]
        iv_var = preds_by_h[h]["VIX_Raw"]
        mask_base = (np.arange(n) >= eval_start) & np.isfinite(rv_h) & np.isfinite(iv_var) & (rv_h > 1e-10) & (iv_var > 1e-10)
        ql_vix_bc = qlike_np(rv_h, preds_by_h[h]["VIX_Causal_BC"])
        for mname, s2 in preds_by_h[h].items():
            ok = mask_base & np.isfinite(s2) & (s2 > 1e-10)
            vm = eval_variance_metrics(rv_h[ok], s2[ok], h=h)
            dm_vix = diebold_mariano_test(qlike_np(rv_h[ok], s2[ok]), ql_vix_bc[ok], h=h) if mname != "VIX_Causal_BC" else {"dm_stat": 0.0, "p_better": 0.5}
            enc = ols_encompassing_hac(np.log(rv_h[ok]), np.log(iv_var[ok]), np.log(s2[ok]), max_lag=max(1, h - 1)) if "VIX" not in mname else {}
            enc_rows.append({
                "h": h, "model": mname, "n": vm["n"],
                "qlike": vm["qlike"], "log_mse": vm["log_mse"],
                "mz_r2_lvl": vm["mz_r2_lvl"], "mz_r2_log": vm["mz_r2_log"],
                "dm_vs_vixbc": dm_vix["dm_stat"], "p_better_vs_vixbc": dm_vix["p_better"],
                "enc_r2_iv_only": enc.get("r2_iv_only", np.nan),
                "enc_r2_both": enc.get("r2_both", np.nan),
                "enc_delta_r2": enc.get("delta_r2", np.nan),
                "enc_b_iv": enc.get("b_iv", np.nan), "enc_t_iv": enc.get("t_iv", np.nan),
                "enc_b_pred": enc.get("b_pred", np.nan), "enc_t_pred": enc.get("t_pred", np.nan),
            })
    enc_df = pd.DataFrame(enc_rows)
    enc_df.to_csv(RESULTS_DIR / "options_encompassing_spy.csv", index=False)

    # ---- 3. VRP Quantile Stratification (h=21 primary) ----
    h_p = 21
    rv21_ann = np.sqrt(np.maximum(rv_by_h[h_p] * (252.0 / h_p), 1e-10))
    iv21_ann = iv_by_h[h_p]
    realized_vrp = iv21_ann - rv21_ann  # positive => short vol wins
    vrp_rows = []
    for mname in ("KF_Single_Q", "KF_Single_Ann", "KF_Multi_Proxy", "KF_Multi_EW", "HAR_RV", "GJR_GARCH", "EWMA_94"):
        p_vol = np.sqrt(np.maximum(preds_by_h[h_p][mname] * (252.0 / h_p), 1e-10))
        sig_spread = iv21_ann - p_vol
        ok = (np.arange(n) >= eval_start) & np.isfinite(realized_vrp) & np.isfinite(sig_spread)
        pct_iv_lt_pred = float(np.mean(sig_spread[ok] < 0.0))
        pct_vrp_pos = float(np.mean(realized_vrp[ok] > 0.0))
        # Split into quintiles of predicted spread (IV - pred_vol)
        sp_ok = sig_spread[ok]
        rvrp_ok = realized_vrp[ok]
        log_vrp_ok = np.log(np.maximum(iv21_ann[ok], 1e-4) / np.maximum(rv21_ann[ok], 1e-4))
        qs = pd.qcut(sp_ok, 5, labels=["Q1_Low", "Q2", "Q3", "Q4", "Q5_High"])
        for qlbl in ["Q1_Low", "Q2", "Q3", "Q4", "Q5_High"]:
            qm = np.asarray(qs == qlbl)
            vrp_rows.append({
                "model": mname, "quintile": qlbl, "n": int(np.sum(qm)),
                "mean_iv_minus_pred": float(np.mean(sp_ok[qm])),
                "mean_realized_vrp": float(np.mean(rvrp_ok[qm])),
                "mean_log_iv_rv": float(np.mean(log_vrp_ok[qm])),
                "pct_rvrp_pos": float(np.mean(rvrp_ok[qm] > 0.0)),
                "pct_iv_lt_pred_overall": pct_iv_lt_pred,
                "pct_rvrp_pos_overall": pct_vrp_pos,
            })
        # Also test Rank IC(IV - pred_vol, realized_vrp) with HAC t-stat!
        sp_r = float(stats.spearmanr(sp_ok, rvrp_ok).statistic)
        mu_s, _se, t_s = newey_west_tstat(
            (stats.rankdata(sp_ok) - np.mean(stats.rankdata(sp_ok))) * (stats.rankdata(rvrp_ok) - np.mean(stats.rankdata(rvrp_ok))),
            max_lag=20,
        )
        vrp_rows.append({
            "model": mname, "quintile": "ALL_IC", "n": int(len(sp_ok)),
            "mean_iv_minus_pred": float(np.mean(sp_ok)),
            "mean_realized_vrp": float(np.mean(rvrp_ok)),
            "mean_log_iv_rv": float(np.mean(log_vrp_ok)),
            "pct_rvrp_pos": sp_r,  # store Spearman IC in this summary row
            "pct_iv_lt_pred_overall": pct_iv_lt_pred,
            "pct_rvrp_pos_overall": t_s,  # store HAC t-stat
        })
    vrp_df = pd.DataFrame(vrp_rows)
    vrp_df.to_csv(RESULTS_DIR / "options_vrp_quantiles.csv", index=False)

    # ---- 4. Precompute BSM 30-delta option tranche P&Ls ----
    # Primary: Skew-adjusted IV + 1% round-trip premium slippage, BOTH Delta-Hedged & Unhedged
    tr_dh_skew = apply_short_slippage_fix(
        compute_tranche_pnls(spy_close, vix, dte=21, delta_target=delta_t, r_free=r_free, skew_put=skew_p, skew_call=skew_c, slippage_pct=0.01, delta_hedged=True),
        slippage_pct=0.01, dte=21,
    )
    tr_uh_skew = apply_short_slippage_fix(
        compute_tranche_pnls(spy_close, vix, dte=21, delta_target=delta_t, r_free=r_free, skew_put=skew_p, skew_call=skew_c, slippage_pct=0.01, delta_hedged=False),
        slippage_pct=0.01, dte=21,
    )
    tr_dh_flat = apply_short_slippage_fix(
        compute_tranche_pnls(spy_close, vix, dte=21, delta_target=delta_t, r_free=r_free, skew_put=0.0, skew_call=0.0, slippage_pct=0.01, delta_hedged=True),
        slippage_pct=0.01, dte=21,
    )
    tr_dh_skew_5d = apply_short_slippage_fix(
        compute_tranche_pnls(spy_close, vix, dte=5, delta_target=delta_t, r_free=r_free, skew_put=skew_p, skew_call=skew_c, slippage_pct=0.01, delta_hedged=True),
        slippage_pct=0.01, dte=5,
    )

    # ---- 5. Tail-Asymmetry & Directional Audit for Trend + Strength Signals ----
    trend_signals = {
        "KF_Single_z_hat": sa_bundle["spy_quarterly_oof"][21]["spy_oof"]["z_hat"],
        "KF_Single_trend_z": sa_bundle["spy_quarterly_oof"][21]["spy_oof"]["trend_z"],
        "KF_Multi_port_trend_z": mv_bundle["spy_proxy_by_h"][21]["port_trend_z"],
        "KF_Multi_port_z_hat": mv_bundle["spy_proxy_by_h"][21]["port_z_hat"],
        "KF_Multi_DVW_port_tz": mv_bundle["port_tz_dvw_h21"],
        "SPY_Mom_20_60": (pd.Series(spy_y).diff(20).to_numpy() / np.sqrt(20.0) + pd.Series(spy_y).diff(60).to_numpy() / np.sqrt(60.0)) * 0.5 / np.sqrt(np.maximum(ewma_variance_forecast(spy_r, 0.5 ** (1.0 / 20.0), 1), 1e-10)),
    }
    fwd_ret_21 = pd.Series(spy_y).shift(-21).to_numpy() - spy_y
    hit_c = tr_dh_skew["hit_call"]
    hit_p = tr_dh_skew["hit_put"]
    # Relative short-put vs short-call payoff (unhedged, positive => short put beat short call => bullish!)
    put_minus_call_short = tr_uh_skew["put_pnl_tot_short"] - tr_uh_skew["call_pnl_tot_short"]

    tail_rows = []
    for sname, sarr in trend_signals.items():
        ok = (np.arange(n) >= eval_start) & np.isfinite(sarr) & np.isfinite(fwd_ret_21) & np.isfinite(hit_c) & np.isfinite(hit_p) & np.isfinite(put_minus_call_short)
        sv = sarr[ok]
        fr = fwd_ret_21[ok]
        ic_ret = float(stats.spearmanr(sv, fr).statistic)
        # HAC t-stat on sign(sv)*fr
        strat_r = np.sign(sv) * fr
        _, _, t_dir = newey_west_tstat(strat_r, max_lag=20)
        ic_pc = float(stats.spearmanr(sv, put_minus_call_short[ok]).statistic)
        hi = sv >= np.quantile(sv, 0.70)
        lo = sv <= np.quantile(sv, 0.30)
        tail_rows.append({
            "signal": sname, "n": int(np.sum(ok)),
            "ic_fwd_21d_ret": ic_ret,
            "t_sign_dir_21d": t_dir,
            "ic_short_put_minus_call": ic_pc,
            "hit_put_when_high_z": float(np.mean(hit_p[ok][hi])),
            "hit_put_when_low_z": float(np.mean(hit_p[ok][lo])),
            "hit_call_when_high_z": float(np.mean(hit_c[ok][hi])),
            "hit_call_when_low_z": float(np.mean(hit_c[ok][lo])),
            "fwd_ret_high_z": float(np.mean(fr[hi])),
            "fwd_ret_low_z": float(np.mean(fr[lo])),
        })
    tail_df = pd.DataFrame(tail_rows)
    tail_df.to_csv(RESULTS_DIR / "options_trend_tail_asymmetry.csv", index=False)

    # ---- 6. BSM Options Strategy Backtest (2021-2026) ----
    strat_rows = []
    equity_curves_dh: dict[str, pd.Series] = {}
    equity_curves_uh: dict[str, pd.Series] = {}

    def _run_pair(name: str, wc: np.ndarray, wp: np.ndarray, tr_set: dict, dte: int, regime: str, bench_res: dict | None = None, store_dict: dict | None = None):
        res_ov = simulate_overlapping_signed(dates, wc, wp, tr_set, dte=dte, lag=1, eval_start_idx=eval_start, eval_end_idx=eval_end)
        res_no = simulate_nonoverlapping_strategy(dates, wc, wp, tr_set, dte=dte, lag=1, eval_start_idx=eval_start, eval_end_idx=eval_end)
        boot = compare_vs_benchmark(res_ov, bench_res, block_len=blk, n_reps=reps, seed=42) if bench_res is not None else {"diff_sharpe": 0.0, "p_greater": 0.5}
        if store_dict is not None:
            store_dict[name] = res_ov["returns"]
        row = {
            "regime": regime, "dte": dte, "strategy": name,
            "ann_ret": res_ov["ann_ret"], "ann_vol": res_ov["ann_vol"],
            "sharpe": res_ov["sharpe"], "sortino": res_ov["sortino"],
            "max_dd": res_ov["max_dd"], "cvar_05": res_ov["cvar_05_daily"],
            "profit_factor": res_ov["profit_factor"], "win_rate": res_ov["win_rate_daily"],
            "pct_short": res_ov["pct_short"], "pct_long": res_ov["pct_long"], "pct_flat": res_ov["pct_flat"],
            "nonoverlap_sharpe": res_no["sharpe"], "nonoverlap_ann_ret": res_no["ann_ret"],
            "diff_sharpe_vs_short": boot["diff_sharpe"], "boot_p_gt_short": boot["p_greater"],
        }
        strat_rows.append(row)
        return res_ov

    for regime_lbl, tr_set, dte_v in [
        ("DH_Skew_21d", tr_dh_skew, 21),
        ("UH_Skew_21d", tr_uh_skew, 21),
        ("DH_Flat_21d", tr_dh_flat, 21),
        ("DH_Skew_5d", tr_dh_skew_5d, 5),
    ]:
        store = equity_curves_dh if regime_lbl == "DH_Skew_21d" else (equity_curves_uh if regime_lbl == "UH_Skew_21d" else None)
        ones = np.ones(n, dtype=np.float64)
        b_short = _run_pair("Bench_Always_Short_Strangle", -ones, -ones, tr_set, dte_v, regime_lbl, None, store)
        _run_pair("Bench_Always_Long_Strangle", ones, ones, tr_set, dte_v, regime_lbl, b_short, store)

        # Raw IV > pred_vol -> sell strangle, IV < pred_vol -> buy strangle
        iv_d = iv_by_h[dte_v]
        for mname in ("KF_Single_Q", "KF_Multi_Proxy", "HAR_RV", "GJR_GARCH", "EWMA_94"):
            p_vol = np.sqrt(np.maximum(preds_by_h[dte_v][mname] * (252.0 / dte_v), 1e-10))
            spread = iv_d - p_vol
            # Raw rule
            w_raw = np.where(np.isfinite(spread), np.where(spread > 0.0, -1.0, 1.0), 0.0)
            _run_pair(f"RawVol_{mname}", w_raw, w_raw, tr_set, dte_v, regime_lbl, b_short, store)

            # VRP-adjusted causal quantile rule (sell top 70%, flat mid, buy bottom 20%)
            qlo, qhi = _causal_rolling_quantiles(spread, lo_q=0.20, hi_q=0.35, min_periods=63, window=252)
            w_vrp = np.where(np.isfinite(spread) & np.isfinite(qhi), np.where(spread >= qhi, -1.0, np.where(spread <= qlo, 1.0, 0.0)), 0.0)
            _run_pair(f"VRPAdj_{mname}", w_vrp, w_vrp, tr_set, dte_v, regime_lbl, b_short, store)

        # VX Contango benchmark (contango > 0 => sell vol, backwardation < 0 => buy vol)
        w_vx = np.where(np.isfinite(vx_contango), np.where(vx_contango > 0.0, -1.0, 1.0), 0.0)
        _run_pair("RawVX_Contango_Sign", w_vx, w_vx, tr_set, dte_v, regime_lbl, b_short, store)

        # Directional Trend + Strength side selection (primary dte=21)
        if dte_v == 21:
            p_vol_kf = np.sqrt(np.maximum(preds_by_h[21]["KF_Single_Q"] * (252.0 / 21.0), 1e-10))
            sp_kf = iv_d - p_vol_kf
            qlo_k, qhi_k = _causal_rolling_quantiles(sp_kf, lo_q=0.20, hi_q=0.35, min_periods=63, window=252)

            for tname, zsig, tau in [
                ("KF_Single_tz_0.5", trend_signals["KF_Single_trend_z"], 0.5),
                ("KF_Single_tz_1.0", trend_signals["KF_Single_trend_z"], 1.0),
                ("KF_Single_zhat_0.5", trend_signals["KF_Single_z_hat"], 0.5),
                ("KF_Multi_ptz_0.5", trend_signals["KF_Multi_port_trend_z"], 0.5),
                ("KF_Multi_ptz_1.0", trend_signals["KF_Multi_port_trend_z"], 1.0),
            ]:
                # Variant A: Sell rich vol directionally (strong up -> sell put, strong down -> sell call, neutral -> strangle); buy cheap vol directionally
                wc_a = np.zeros(n, dtype=np.float64)
                wp_a = np.zeros(n, dtype=np.float64)
                wc_b = np.zeros(n, dtype=np.float64)  # Cash-shield variant: strong down -> flat instead of naked short call
                wp_b = np.zeros(n, dtype=np.float64)
                for t in range(n):
                    if not np.isfinite(sp_kf[t]) or not np.isfinite(zsig[t]):
                        continue
                    zv = zsig[t]
                    if sp_kf[t] > 0.0:  # IV rich -> sell side
                        if zv > tau:
                            wp_a[t], wp_b[t] = -1.0, -1.0  # strong uptrend: short put only
                        elif zv < -tau:
                            wc_a[t] = -1.0  # strong downtrend: short call only
                            # Variant B stays flat/protective during violent downtrends
                        else:
                            wc_a[t], wp_a[t] = -1.0, -1.0
                            wc_b[t], wp_b[t] = -1.0, -1.0
                    else:  # IV cheap -> buy convexity directionally
                        if zv > tau:
                            wc_a[t], wc_b[t] = 1.0, 1.0
                        elif zv < -tau:
                            wp_a[t], wp_b[t] = 1.0, 1.0
                        else:
                            wc_a[t], wp_a[t] = 1.0, 1.0
                            wc_b[t], wp_b[t] = 1.0, 1.0
                _run_pair(f"DirVol_{tname}", wc_a, wp_a, tr_set, dte_v, regime_lbl, b_short, store)
                _run_pair(f"DirShield_{tname}", wc_b, wp_b, tr_set, dte_v, regime_lbl, b_short, store)

    strat_df = pd.DataFrame(strat_rows)
    strat_df.to_csv(RESULTS_DIR / "options_strategy_backtest.csv", index=False)

    # Also test KalmanNet vs HAR_RV / GJR_GARCH directly (head-to-head bootstrap!)
    h2h_rows = []
    for key_kf, key_bl in [
        ("RawVol_KF_Single_Q", "RawVol_HAR_RV"),
        ("RawVol_KF_Single_Q", "RawVol_GJR_GARCH"),
        ("RawVol_KF_Single_Q", "RawVol_EWMA_94"),
        ("VRPAdj_KF_Single_Q", "VRPAdj_HAR_RV"),
        ("RawVol_KF_Multi_Proxy", "RawVol_HAR_RV"),
    ]:
        if key_kf in equity_curves_dh and key_bl in equity_curves_dh:
            bt = stationary_bootstrap_sharpe_diff(
                equity_curves_dh[key_kf].to_numpy(), equity_curves_dh[key_bl].to_numpy(),
                block_len=blk, n_reps=reps, seed=77,
            )
            h2h_rows.append({"kf_strategy": key_kf, "baseline": key_bl, "regime": "DH_Skew_21d", **bt})
    pd.DataFrame(h2h_rows).to_csv(RESULTS_DIR / "options_head_to_head_bootstrap.csv", index=False)

    # ---- 7. Slippage & Skew Sensitivity Sweep (h=21, DH) ----
    sens_rows = []
    p_vol_kf = np.sqrt(np.maximum(preds_by_h[21]["KF_Single_Q"] * (252.0 / 21.0), 1e-10))
    sp_kf = iv_by_h[21] - p_vol_kf
    w_raw_kf = np.where(np.isfinite(sp_kf), np.where(sp_kf > 0.0, -1.0, 1.0), 0.0)
    w_raw_har = np.where(np.isfinite(iv_by_h[21] - np.sqrt(np.maximum(preds_by_h[21]["HAR_RV"] * (252.0 / 21.0), 1e-10))),
                         np.where(iv_by_h[21] > np.sqrt(np.maximum(preds_by_h[21]["HAR_RV"] * (252.0 / 21.0), 1e-10)), -1.0, 1.0), 0.0)
    ones = np.ones(n, dtype=np.float64)
    for slip in opt_cfg["slippage_pct_grid"]:
        tr_s = apply_short_slippage_fix(
            compute_tranche_pnls(spy_close, vix, dte=21, delta_target=delta_t, r_free=r_free, skew_put=skew_p, skew_call=skew_c, slippage_pct=float(slip), delta_hedged=True),
            slippage_pct=float(slip), dte=21,
        )
        for lbl, wc, wp in [
            ("Always_Short", -ones, -ones),
            ("RawVol_KF_Single", w_raw_kf, w_raw_kf),
            ("RawVol_HAR_RV", w_raw_har, w_raw_har),
        ]:
            res = simulate_overlapping_signed(dates, wc, wp, tr_s, dte=21, lag=1, eval_start_idx=eval_start, eval_end_idx=eval_end)
            sens_rows.append({"slippage_pct": float(slip), "strategy": lbl, "ann_ret": res["ann_ret"], "ann_vol": res["ann_vol"], "sharpe": res["sharpe"], "max_dd": res["max_dd"]})
    pd.DataFrame(sens_rows).to_csv(RESULTS_DIR / "options_slippage_sensitivity.csv", index=False)

    # ---- 8. 20-Year Long-Sample Validation (2008-2026): Volatility-Managed Portfolio ----
    vm_rows = []
    vm_curves = {}
    ev_m21 = mv_bundle["eval_mask_h21"]
    ew_r_arr = mkt_ew_r.copy()
    # Build causal baselines on mkt_ew_r over 2008-2026
    ew94_long = ewma_variance_forecast(ew_r_arr, 0.94, 21)
    y_ew_long = np.cumsum(np.nan_to_num(ew_r_arr, nan=0.0))
    rv21_ew_long = compute_single_targets(y_ew_long, ew_r_arr, ewma_variance_forecast(ew_r_arr, 0.5 ** (1.0 / 20.0), 1), 21)["rv_fwd"]
    # Expanding GJR & HAR on mkt_ew_r (annual refit)
    gjr_long = np.full(n, np.nan, dtype=np.float64)
    har_long = np.full(n, np.nan, dtype=np.float64)
    idx_ev = np.where(ev_m21)[0]
    t0 = int(idx_ev[0])
    while t0 < n:
        t1 = min(t0 + 252, n)
        tr_e = t0 - 23
        r_tr = ew_r_arr[max(0, tr_e - 2520) : tr_e]
        rv_tr = rv21_ew_long[max(0, tr_e - 2520) : tr_e]
        om2, a2, g2, b2 = fit_gjr_garch11(r_tr)
        gjr_long[t0:t1] = gjr_garch11_forecast(ew_r_arr[:t1], om2, a2, g2, b2, 21)[t0:t1]
        coef, rvar = fit_har_rv(r_tr, rv_tr)
        har_long[t0:t1] = har_rv_forecast(ew_r_arr[:t1], coef, rvar)[t0:t1]
        t0 = t1

    # Buy & Hold baseline
    bh_r = pd.Series(np.expm1(np.clip(ew_r_arr[idx_ev[1:]], -0.95, 2.0)), index=dates[idx_ev[1:]])
    bh_ann = float(bh_r.mean() * 252.0)
    bh_vol = float(bh_r.std(ddof=1) * np.sqrt(252.0))
    bh_dd = float(((1.0 + bh_r).cumprod() / (1.0 + bh_r).cumprod().cummax() - 1.0).min())
    vm_rows.append({"strategy": "Buy_and_Hold_EW", "ann_ret": bh_ann, "ann_vol": bh_vol, "sharpe": bh_ann / bh_vol, "max_dd": bh_dd, "boot_p_vs_ewma": np.nan})
    vm_curves["Buy_and_Hold_EW"] = bh_r

    vm_ewma = vol_managed_backtest(dates, np.where(ev_m21, ew_r_arr, np.nan), ew94_long, h=21, target_ann_vol=0.15, cost_bps=5.0)
    for name, pv_arr in [
        ("VolMgmt_EWMA94", ew94_long),
        ("VolMgmt_GJR_GARCH", gjr_long),
        ("VolMgmt_HAR_RV", har_long),
        ("VolMgmt_KF_Single", sa_bundle["mkt_ew_annual_oof"][21]["s2_hat"]),
        ("VolMgmt_KF_Multi", mv_bundle["spy_proxy_by_h"][21]["ew_port_var"]),
    ]:
        pv_m = np.where(ev_m21, pv_arr, np.nan)
        res = vol_managed_backtest(dates, ew_r_arr, pv_m, h=21, target_ann_vol=0.15, cost_bps=5.0)
        bt = stationary_bootstrap_sharpe_diff(res["returns"].to_numpy(), vm_ewma["returns"].to_numpy(), block_len=21, n_reps=1500, seed=42) if name != "VolMgmt_EWMA94" else {"p_greater": 0.5}
        vm_rows.append({"strategy": name, "ann_ret": res["ann_ret"], "ann_vol": res["ann_vol"], "sharpe": res["sharpe"], "max_dd": res["max_dd"], "boot_p_vs_ewma": bt["p_greater"]})
        vm_curves[name] = res["returns"]
    pd.DataFrame(vm_rows).to_csv(RESULTS_DIR / "long_sample_vol_managed.csv", index=False)

    # Save aligned series for figures
    spy_plot_df = pd.DataFrame({
        "date": dates[eval_start:],
        "spy_close": spy_close[eval_start:],
        "vix_ann": vix[eval_start:] / 100.0,
        "rv21_ann": np.sqrt(np.maximum(rv_by_h[21][eval_start:] * (252.0 / 21.0), 1e-10)),
        "kf_single_vol21": np.sqrt(np.maximum(preds_by_h[21]["KF_Single_Q"][eval_start:] * (252.0 / 21.0), 1e-10)),
        "kf_multi_vol21": np.sqrt(np.maximum(preds_by_h[21]["KF_Multi_Proxy"][eval_start:] * (252.0 / 21.0), 1e-10)),
        "har_vol21": np.sqrt(np.maximum(preds_by_h[21]["HAR_RV"][eval_start:] * (252.0 / 21.0), 1e-10)),
        "ewma94_vol21": np.sqrt(np.maximum(preds_by_h[21]["EWMA_94"][eval_start:] * (252.0 / 21.0), 1e-10)),
        "kf_single_tz": sa_bundle["spy_quarterly_oof"][21]["spy_oof"]["trend_z"][eval_start:],
        "kf_multi_ptz": mv_bundle["spy_proxy_by_h"][21]["port_trend_z"][eval_start:],
        "vx_contango_pct": vx_contango[eval_start:],
    }).set_index("date")
    spy_plot_df.to_csv(RESULTS_DIR / "options_spy_timeseries_h21.csv")

    eq_dh_df = pd.DataFrame(equity_curves_dh)
    eq_dh_df.to_csv(RESULTS_DIR / "options_equity_dh_skew_21d.csv")
    eq_uh_df = pd.DataFrame(equity_curves_uh)
    eq_uh_df.to_csv(RESULTS_DIR / "options_equity_uh_skew_21d.csv")
    pd.DataFrame(vm_curves).to_csv(RESULTS_DIR / "long_sample_vol_managed_curves.csv")

    print("\n=== SPY VOLATILITY & ENCOMPASSING vs VIX (h=21, 2021-2026) ===")
    print(enc_df[enc_df["h"] == 21][["model", "qlike", "mz_r2_log", "dm_vs_vixbc", "p_better_vs_vixbc", "enc_delta_r2", "enc_b_pred", "enc_t_pred"]].to_string(index=False))
    print("\n=== OPTIONS STRATEGY BACKTEST (DH_Skew_21d, 1% slippage, lag=1, 2021-2026) ===")
    sub = strat_df[strat_df["regime"] == "DH_Skew_21d"].sort_values("sharpe", ascending=False)
    print(sub[["strategy", "ann_ret", "ann_vol", "sharpe", "max_dd", "pct_short", "pct_long", "nonoverlap_sharpe", "boot_p_gt_short"]].to_string(index=False))
    print("\n=== LONG-SAMPLE VOL-MANAGED (2008-2026, EW S&P 500, target=15%, 5 bps) ===")
    print(pd.DataFrame(vm_rows).to_string(index=False))


if __name__ == "__main__":
    main()
