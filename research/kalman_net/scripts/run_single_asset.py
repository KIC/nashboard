"""Experiment A: Single-Asset Kalman-Net across all 503 S&P 500 stocks + SPY evaluation."""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from kf_nn import CACHE_DIR, RESULTS_DIR, load_config
from kf_nn.baselines import (
    ema_slope_z,
    ewma_variance_forecast,
    fit_garch11,
    fit_gjr_garch11,
    fit_har_rv,
    garch11_forecast,
    gjr_garch11_forecast,
    har_rv_forecast,
    momentum_20_60_z,
)
from kf_nn.data import compute_flip_labels, compute_single_targets, load_research_data
from kf_nn.eval import (
    diebold_mariano_test,
    eval_filter_diagnostics,
    eval_trend_metrics,
    eval_turning_point_metrics,
    eval_variance_metrics,
    qlike_np,
)
from kf_nn.features import build_single_static_features
from kf_nn.kalman import fit_em_single_ratios, numpy_reference_single_kf
from kf_nn.train import (
    SingleAssetStockCache,
    make_expanding_folds,
    predict_single_asset_series,
    train_single_asset_fold,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("run_single_asset")

# Shared read-only worker globals (populated by initializer for zero-copy fork speed on Linux)
_WORK_STOCKS: list[SingleAssetStockCache] = []
_WORK_SPY: dict[str, Any] = {}
_WORK_MKT_EW: dict[str, Any] = {}
_WORK_MKT_DVW: dict[str, Any] = {}
_WORK_CFG: dict[str, Any] = {}
_WORK_EVAL_SYMS_IDX: list[int] = []


def _init_worker():
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def _build_stock_caches(data, horizons: list[int], include_flow: bool = False) -> list[SingleAssetStockCache]:
    caches: list[SingleAssetStockCache] = []
    for sym in data.symbols:
        close = data.close[sym].to_numpy(dtype=np.float64)
        high = data.high[sym].to_numpy(dtype=np.float64)
        low = data.low[sym].to_numpy(dtype=np.float64)
        vol = data.volume[sym].to_numpy(dtype=np.float64)
        feats, v20, r, _ = build_single_static_features(close, high, low, vol, include_flow=include_flow)
        y = np.where(close > 0, np.log(close), np.nan)
        valid_px = np.isfinite(y)
        targets_by_h = {}
        flip_by_h = {}
        # Precompute a fast causal slope proxy for turning-point labels (target only, never input!)
        ema_fast = pd.Series(np.nan_to_num(y, nan=0.0)).ewm(span=8, adjust=False).mean().to_numpy()
        ema_slow = pd.Series(np.nan_to_num(y, nan=0.0)).ewm(span=32, adjust=False).mean().to_numpy()
        slope_proxy = np.where(valid_px, ema_fast - ema_slow, np.nan)
        for h in horizons:
            tgt = compute_single_targets(y, r, v20, h)
            targets_by_h[h] = tgt
            flip_by_h[h] = compute_flip_labels(slope_proxy, tgt["z_fwd"], h)
        caches.append(
            SingleAssetStockCache(
                symbol=sym,
                y=y,
                r=r,
                feats=feats,
                ewma_var20=v20,
                targets_by_h=targets_by_h,
                flip_by_h=flip_by_h,
                valid_price_mask=valid_px,
            )
        )
    return caches


def _build_aux_series(close_ser: pd.Series, high_ser: pd.Series | None, low_ser: pd.Series | None, vol_ser: pd.Series | None, dates: pd.DatetimeIndex, horizons: list[int], include_flow: bool = False) -> dict[str, Any]:
    c_al = close_ser.reindex(dates).to_numpy(dtype=np.float64)
    h_al = high_ser.reindex(dates).to_numpy(dtype=np.float64) if high_ser is not None else None
    l_al = low_ser.reindex(dates).to_numpy(dtype=np.float64) if low_ser is not None else None
    v_al = vol_ser.reindex(dates).to_numpy(dtype=np.float64) if vol_ser is not None else None
    feats, v20, r, _ = build_single_static_features(c_al, h_al, l_al, v_al, include_flow=include_flow)
    y = np.where(c_al > 0, np.log(c_al), np.nan)
    targets = {h: compute_single_targets(y, r, v20, h) for h in horizons}
    return {"close": c_al, "y": y, "r": r, "feats": feats, "ewma_var20": v20, "targets": targets}


def _run_single_fold_task(task: dict[str, Any]) -> dict[str, Any]:
    """Execute one (config, fold, seeds) unit inside a worker process."""
    fold = task["fold"]
    h = task["h"]
    L = task["L"]
    weights = task["weights"]
    seeds = task["seeds"]
    cfg_train = task["cfg_train"]
    freeze_scales = task["freeze_scales"]
    run_baselines = task.get("run_baselines", False)
    eval_indices = _WORK_EVAL_SYMS_IDX

    ts, te = fold["test_start"], fold["test_end"]
    n_test = te - ts
    n_eval = len(eval_indices)

    # Fit EM ratios once per fold on train slice (strictly causal) — reused from cache when provided!
    em_ratios = task.get("em_ratios")
    if em_ratios is None:
        rng_em = np.random.default_rng(1000 + ts)
        y_em = []
        for s_idx in rng_em.permutation(len(_WORK_STOCKS)):
            st = _WORK_STOCKS[s_idx]
            ys = st.y[fold["train_start"] : fold["train_end"]]
            if len(ys) >= 400 and np.all(np.isfinite(ys[-400:])):
                y_em.append(ys[-400:])
            if len(y_em) >= 30:
                break
        em_ratios = fit_em_single_ratios(y_em, max_iter=30)

    # Train ensemble across seeds
    preds_acc = {k: np.zeros((n_eval, n_test), dtype=np.float64) for k in ("nu", "S", "level", "slope", "trend_z", "s2_hat", "z_hat", "tp_logit")}
    counts = np.zeros((n_eval, n_test), dtype=np.float64)
    spy_acc = {k: np.zeros(n_test, dtype=np.float64) for k in ("nu", "S", "level", "slope", "trend_z", "s2_hat", "z_hat", "tp_logit")}
    mkt_ew_acc = {k: np.zeros(n_test, dtype=np.float64) for k in ("s2_hat", "z_hat", "trend_z", "slope")}
    mkt_dvw_acc = {k: np.zeros(n_test, dtype=np.float64) for k in ("s2_hat", "z_hat", "trend_z", "slope")}
    spy_has = bool(np.sum(np.isfinite(_WORK_SPY["y"][ts:te])) > 0)
    best_epochs = []
    best_vals = []

    if len(seeds) == 0:
        # Pure static EM-KF baseline (net=None)
        for ii, s_idx in enumerate(eval_indices):
            st = _WORK_STOCKS[s_idx]
            p = predict_single_asset_series(
                None, st.y, st.r, st.feats, st.ewma_var20,
                np.zeros(st.feats.shape[1]), np.ones(st.feats.shape[1]),
                em_ratios, ts, te, L=L, h=h,
            )
            for k in preds_acc:
                preds_acc[k][ii] = p[k]
            counts[ii] = np.where(np.isfinite(p["s2_hat"]), 1.0, 0.0)
        if spy_has:
            ps = predict_single_asset_series(
                None, _WORK_SPY["y"], _WORK_SPY["r"], _WORK_SPY["feats"], _WORK_SPY["ewma_var20"],
                np.zeros(_WORK_SPY["feats"].shape[1]), np.ones(_WORK_SPY["feats"].shape[1]),
                em_ratios, ts, te, L=L, h=h,
            )
            for k in spy_acc:
                spy_acc[k] = ps[k]
        pe = predict_single_asset_series(
            None, _WORK_MKT_EW["y"], _WORK_MKT_EW["r"], _WORK_MKT_EW["feats"], _WORK_MKT_EW["ewma_var20"],
            np.zeros(_WORK_MKT_EW["feats"].shape[1]), np.ones(_WORK_MKT_EW["feats"].shape[1]),
            em_ratios, ts, te, L=L, h=h,
        )
        pdvw = predict_single_asset_series(
            None, _WORK_MKT_DVW["y"], _WORK_MKT_DVW["r"], _WORK_MKT_DVW["feats"], _WORK_MKT_DVW["ewma_var20"],
            np.zeros(_WORK_MKT_DVW["feats"].shape[1]), np.ones(_WORK_MKT_DVW["feats"].shape[1]),
            em_ratios, ts, te, L=L, h=h,
        )
        for k in mkt_ew_acc:
            mkt_ew_acc[k] = pe[k]
            mkt_dvw_acc[k] = pdvw[k]
        n_seeds_used = 1
    else:
        n_seeds_used = len(seeds)
        for sd in seeds:
            tr_res = train_single_asset_fold(
                _WORK_STOCKS, fold, h=h, L=L, loss_weights=weights,
                cfg_train=cfg_train, seed=sd, freeze_scales=freeze_scales,
                em_ratios=em_ratios,
            )
            net = tr_res["net"]
            sm, ss = tr_res["scaler_mean"], tr_res["scaler_std"]
            best_epochs.append(tr_res["best_epoch"])
            best_vals.append(tr_res["best_val"])

            for ii, s_idx in enumerate(eval_indices):
                st = _WORK_STOCKS[s_idx]
                p = predict_single_asset_series(
                    net, st.y, st.r, st.feats, st.ewma_var20, sm, ss, em_ratios,
                    ts, te, L=L, h=h, freeze_scales=freeze_scales,
                )
                ok = np.isfinite(p["s2_hat"])
                for k in preds_acc:
                    if k == "s2_hat":
                        # Geometric average in variance space (= mean in logvar space)
                        preds_acc[k][ii] += np.where(ok, np.log(np.maximum(p[k], 1e-12)), 0.0)
                    else:
                        preds_acc[k][ii] += np.where(ok, p[k], 0.0)
                counts[ii] += ok.astype(np.float64)

            if spy_has:
                ps = predict_single_asset_series(
                    net, _WORK_SPY["y"], _WORK_SPY["r"], _WORK_SPY["feats"], _WORK_SPY["ewma_var20"],
                    sm, ss, em_ratios, ts, te, L=L, h=h, freeze_scales=freeze_scales,
                )
                for k in spy_acc:
                    if k == "s2_hat":
                        spy_acc[k] += np.log(np.maximum(ps[k], 1e-12))
                    else:
                        spy_acc[k] += ps[k]

            pe = predict_single_asset_series(
                net, _WORK_MKT_EW["y"], _WORK_MKT_EW["r"], _WORK_MKT_EW["feats"], _WORK_MKT_EW["ewma_var20"],
                sm, ss, em_ratios, ts, te, L=L, h=h, freeze_scales=freeze_scales,
            )
            pdvw = predict_single_asset_series(
                net, _WORK_MKT_DVW["y"], _WORK_MKT_DVW["r"], _WORK_MKT_DVW["feats"], _WORK_MKT_DVW["ewma_var20"],
                sm, ss, em_ratios, ts, te, L=L, h=h, freeze_scales=freeze_scales,
            )
            for k in mkt_ew_acc:
                if k == "s2_hat":
                    mkt_ew_acc[k] += np.log(np.maximum(pe[k], 1e-12))
                    mkt_dvw_acc[k] += np.log(np.maximum(pdvw[k], 1e-12))
                else:
                    mkt_ew_acc[k] += pe[k]
                    mkt_dvw_acc[k] += pdvw[k]

        # Average
        for k in preds_acc:
            if k == "s2_hat":
                preds_acc[k] = np.where(counts > 0, np.exp(preds_acc[k] / np.maximum(counts, 1.0)), np.nan)
            else:
                preds_acc[k] = np.where(counts > 0, preds_acc[k] / np.maximum(counts, 1.0), np.nan)
        if spy_has:
            for k in spy_acc:
                if k == "s2_hat":
                    spy_acc[k] = np.exp(spy_acc[k] / float(n_seeds_used))
                else:
                    spy_acc[k] = spy_acc[k] / float(n_seeds_used)
        for k in mkt_ew_acc:
            if k == "s2_hat":
                mkt_ew_acc[k] = np.exp(mkt_ew_acc[k] / float(n_seeds_used))
                mkt_dvw_acc[k] = np.exp(mkt_dvw_acc[k] / float(n_seeds_used))
            else:
                mkt_ew_acc[k] = mkt_ew_acc[k] / float(n_seeds_used)
                mkt_dvw_acc[k] = mkt_dvw_acc[k] / float(n_seeds_used)

    # Econometric baselines for this fold (strictly fit on train slice!)
    baselines = None
    garch_params_out = None
    if run_baselines:
        bl_keys = ("ewma94", "ewma97", "garch", "gjr", "har", "ema_z", "mom_z")
        baselines = {k: np.full((n_eval, n_test), np.nan, dtype=np.float64) for k in bl_keys}
        cached_garch = task.get("garch_params")
        garch_params_out = {} if cached_garch is None else None
        tr_e = fold["train_end"]
        for ii, s_idx in enumerate(eval_indices):
            st = _WORK_STOCKS[s_idx]
            r_tr = st.r[:tr_e]
            r_tr_fin = r_tr[np.isfinite(r_tr)]
            if len(r_tr_fin) < 126:
                continue
            r_seg = st.r[:te]
            y_seg = st.y[:te]
            v_seg = st.ewma_var20[:te]
            baselines["ewma94"][ii] = ewma_variance_forecast(r_seg, 0.94, h)[ts:te]
            baselines["ewma97"][ii] = ewma_variance_forecast(r_seg, 0.97, h)[ts:te]
            # Reuse fitted GARCH(1,1)/GJR-GARCH(1,1) params across h=5, 21, 63!
            if cached_garch is not None and ii in cached_garch:
                (om, a, b), (om2, a2, g2, b2) = cached_garch[ii]
            else:
                r_fit = r_tr_fin[-750:]
                om, a, b = fit_garch11(r_fit)
                om2, a2, g2, b2 = fit_gjr_garch11(r_fit)
                if garch_params_out is not None:
                    garch_params_out[ii] = ((om, a, b), (om2, a2, g2, b2))
            baselines["garch"][ii] = garch11_forecast(r_seg, om, a, b, h)[ts:te]
            baselines["gjr"][ii] = gjr_garch11_forecast(r_seg, om2, a2, g2, b2, h)[ts:te]
            rv_tr = st.targets_by_h[h]["rv_fwd"][: tr_e - h]
            r_tr_har = st.r[: tr_e - h]
            coef, rvar = fit_har_rv(r_tr_har[-1500:], rv_tr[-1500:])
            baselines["har"][ii] = har_rv_forecast(r_seg, coef, rvar)[ts:te]
            baselines["ema_z"][ii] = ema_slope_z(np.nan_to_num(y_seg, nan=0.0), v_seg, L=L)[ts:te]
            baselines["mom_z"][ii] = momentum_20_60_z(np.nan_to_num(y_seg, nan=0.0), v_seg)[ts:te]

    return {
        "fold": fold,
        "preds": preds_acc,
        "spy": spy_acc if spy_has else None,
        "mkt_ew": mkt_ew_acc,
        "mkt_dvw": mkt_dvw_acc,
        "baselines": baselines,
        "garch_params": garch_params_out,
        "em_ratios": em_ratios,
        "best_epochs": best_epochs,
        "best_vals": best_vals,
    }


def _evaluate_pooled_oof(
    oof_preds: dict[str, np.ndarray],
    stocks: list[SingleAssetStockCache],
    eval_indices: list[int],
    eval_mask_dates: np.ndarray,
    dvol_lag_mat: np.ndarray,
    h: int,
    base_s2_mat: np.ndarray | None = None,
    label: str = "",
) -> dict[str, Any]:
    """Compute rigorous pooled OOS metrics across all eligible stocks + Top-200 + 2021-26."""
    n_eval, T = oof_preds["s2_hat"].shape
    rv_mat = np.full((n_eval, T), np.nan, dtype=np.float64)
    zf_mat = np.full((n_eval, T), np.nan, dtype=np.float64)
    fl_mat = np.full((n_eval, T), np.nan, dtype=np.float64)
    r_mat = np.full((n_eval, T), np.nan, dtype=np.float64)
    y_mat = np.full((n_eval, T), np.nan, dtype=np.float64)
    for ii, s_idx in enumerate(eval_indices):
        st = stocks[s_idx]
        rv_mat[ii] = st.targets_by_h[h]["rv_fwd"]
        zf_mat[ii] = st.targets_by_h[h]["z_fwd"]
        fl_mat[ii] = st.flip_by_h[h]
        r_mat[ii] = st.r
        y_mat[ii] = st.y

    # Mask outside test window
    dm_all = eval_mask_dates[None, :] & np.isfinite(oof_preds["s2_hat"]) & np.isfinite(rv_mat)
    # Daily cross-sectional mean QLIKE for proper HAC Diebold-Mariano (avoids fake N=500 independence!)
    ql_model_mat = np.where(dm_all, qlike_np(rv_mat, oof_preds["s2_hat"]), np.nan)
    with np.errstate(invalid="ignore"):
        ql_daily_model = np.nanmean(ql_model_mat, axis=0)
    log_mse = float(np.nanmean((np.log(np.maximum(rv_mat[dm_all], 1e-10)) - np.log(np.maximum(oof_preds["s2_hat"][dm_all], 1e-10))) ** 2))
    vm = eval_variance_metrics(rv_mat[dm_all], oof_preds["s2_hat"][dm_all], h=h)

    dm_res = {}
    if base_s2_mat is not None:
        dm_ok = dm_all & np.isfinite(base_s2_mat)
        ql_base_mat = np.where(dm_ok, qlike_np(rv_mat, base_s2_mat), np.nan)
        with np.errstate(invalid="ignore"):
            ql_daily_base = np.nanmean(ql_base_mat, axis=0)
            ql_daily_m2 = np.nanmean(np.where(dm_ok, qlike_np(rv_mat, oof_preds["s2_hat"]), np.nan), axis=0)
        dm_res = diebold_mariano_test(ql_daily_m2, ql_daily_base, h=h)

    # Filter diagnostics pooled (subsample cleanly for Ljung-Box per representative stock)
    ok_f = eval_mask_dates[None, :] & np.isfinite(oof_preds["nu"]) & np.isfinite(oof_preds["S"])
    z_all = oof_preds["nu"][ok_f] / np.sqrt(np.maximum(oof_preds["S"][ok_f], 1e-10))
    nis_all = z_all * z_all
    nll_1s = float(np.mean(0.5 * (np.log(np.maximum(oof_preds["S"][ok_f], 1e-10)) + nis_all)))

    # Trend metrics (z_hat and trend_z)
    tr_zh = eval_trend_metrics(oof_preds["z_hat"][dm_all], zf_mat[dm_all], h=h)
    tr_tz = eval_trend_metrics(oof_preds["trend_z"][dm_all], zf_mat[dm_all], h=h)

    # Smoothness & tracking RMSE averaged across stocks
    smooths, tr_rmses, turns = [], [], []
    for ii in range(n_eval):
        ok_i = eval_mask_dates & np.isfinite(oof_preds["slope"][ii]) & np.isfinite(y_mat[ii]) & np.isfinite(oof_preds["level"][ii])
        if int(np.sum(ok_i)) > 40:
            sc = oof_preds["slope"][ii, ok_i]
            rs = np.nanstd(r_mat[ii, ok_i])
            if rs > 1e-8:
                smooths.append(float(np.std(np.diff(sc)) / rs))
            tr_rmses.append(float(np.sqrt(np.mean((y_mat[ii, ok_i] - oof_preds["level"][ii, ok_i]) ** 2))))
            sgn = np.sign(sc)
            flips = np.sum((sgn[1:] != sgn[:-1]) & (sgn[1:] != 0) & (sgn[:-1] != 0))
            turns.append(float(100.0 * flips / max(len(sc) - 1, 1)))

    # Turning point AUC
    tp_m = eval_turning_point_metrics(oof_preds["tp_logit"][dm_all], fl_mat[dm_all])

    # Top-200 large-cap subset by causal lagged dollar volume
    top200_mask = np.zeros_like(dm_all)
    for t in np.where(eval_mask_dates)[0]:
        dv_t = dvol_lag_mat[:, t]
        fin = np.isfinite(dv_t)
        if int(np.sum(fin)) >= 50:
            thr = np.nanquantile(dv_t[fin], max(0.0, 1.0 - 200.0 / float(np.sum(fin))))
            top200_mask[:, t] = dm_all[:, t] & (dv_t >= thr)
    ql_top200 = float(np.nanmean(qlike_np(rv_mat[top200_mask], oof_preds["s2_hat"][top200_mask]))) if np.any(top200_mask) else np.nan

    return {
        "label": label,
        "h": h,
        "n_obs": int(np.sum(dm_all)),
        "mean_nis": float(np.mean(nis_all)),
        "nis_in_05_15": float(np.mean((nis_all >= 0.5) & (nis_all <= 1.5))),
        "nll_1step": nll_1s,
        "qlike": float(np.nanmean(ql_daily_model)),
        "qlike_pooled": vm["qlike"],
        "qlike_top200": ql_top200,
        "log_mse": log_mse,
        "mz_r2_lvl": vm["mz_r2_lvl"],
        "mz_r2_log": vm["mz_r2_log"],
        "corr_log": vm["corr_log"],
        "dm_stat_vs_base": dm_res.get("dm_stat", np.nan),
        "dm_p_better_vs_base": dm_res.get("p_better", np.nan),
        "ic_z_hat": tr_zh["rank_ic"],
        "hit_z_hat": tr_zh["hit_rate"],
        "hit_z_hat_top10": tr_zh["hit_rate_top_decile"],
        "ic_trend_z": tr_tz["rank_ic"],
        "hit_trend_z": tr_tz["hit_rate"],
        "tp_auc": tp_m["auc"],
        "tp_pos_rate": tp_m["pos_rate"],
        "tp_precision": tp_m.get("precision", np.nan),
        "tp_recall": tp_m.get("recall", np.nan),
        "smoothness": float(np.mean(smooths)) if smooths else np.nan,
        "tracking_rmse": float(np.mean(tr_rmses)) if tr_rmses else np.nan,
        "turnover_per_100": float(np.mean(turns)) if turns else np.nan,
        "ql_daily_series": ql_daily_model,
    }


def _run_suite(
    name: str,
    folds: list[dict[str, int]],
    h: int,
    L: int,
    weights: dict[str, float],
    seeds: list[int],
    cfg_train: dict,
    freeze_scales: bool,
    run_baselines: bool,
    n_eval: int,
    T: int,
    n_workers: int,
    em_cache: dict[int, tuple[float, float, float]] | None = None,
    garch_cache: dict[int, dict[int, Any]] | None = None,
) -> dict[str, Any]:
    ckpt_file = CACHE_DIR / f"sa_suite_{name}.pkl"
    if ckpt_file.exists():
        logger.info("Loading checkpointed suite %s from %s", name, ckpt_file)
        with ckpt_file.open("rb") as fh:
            return pickle.load(fh)

    t0 = time.perf_counter()
    oof = {k: np.full((n_eval, T), np.nan, dtype=np.float64) for k in ("nu", "S", "level", "slope", "trend_z", "s2_hat", "z_hat", "tp_logit")}
    spy_oof = {k: np.full(T, np.nan, dtype=np.float64) for k in ("nu", "S", "level", "slope", "trend_z", "s2_hat", "z_hat", "tp_logit")}
    mkt_ew_oof = {k: np.full(T, np.nan, dtype=np.float64) for k in ("s2_hat", "z_hat", "trend_z", "slope")}
    mkt_dvw_oof = {k: np.full(T, np.nan, dtype=np.float64) for k in ("s2_hat", "z_hat", "trend_z", "slope")}
    bl_oof = {k: np.full((n_eval, T), np.nan, dtype=np.float64) for k in ("ewma94", "ewma97", "garch", "gjr", "har", "ema_z", "mom_z")} if run_baselines else None
    eval_mask = np.zeros(T, dtype=bool)
    fold_stats = []

    tasks = [
        {
            "fold": f,
            "h": h,
            "L": L,
            "weights": weights,
            "seeds": seeds,
            "cfg_train": cfg_train,
            "freeze_scales": freeze_scales,
            "run_baselines": run_baselines,
            "em_ratios": em_cache.get(f["test_start"]) if em_cache is not None else None,
            "garch_params": garch_cache.get(f["test_start"]) if garch_cache is not None else None,
        }
        for f in folds
    ]
    new_em_cache: dict[int, tuple[float, float, float]] = {}
    new_garch_cache: dict[int, dict[int, Any]] = {}
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("fork"), initializer=_init_worker) as ex:
        futs = [ex.submit(_run_single_fold_task, tk) for tk in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            f = res["fold"]
            ts, te = f["test_start"], f["test_end"]
            eval_mask[ts:te] = True
            new_em_cache[ts] = res["em_ratios"]
            if res.get("garch_params") is not None:
                new_garch_cache[ts] = res["garch_params"]
            for k in oof:
                oof[k][:, ts:te] = res["preds"][k]
            if res["spy"] is not None:
                for k in spy_oof:
                    spy_oof[k][ts:te] = res["spy"][k]
            for k in mkt_ew_oof:
                mkt_ew_oof[k][ts:te] = res["mkt_ew"][k]
                mkt_dvw_oof[k][ts:te] = res["mkt_dvw"][k]
            if bl_oof is not None and res["baselines"] is not None:
                for k in bl_oof:
                    bl_oof[k][:, ts:te] = res["baselines"][k]
            fold_stats.append({
                "test_start": ts,
                "test_end": te,
                "best_epochs": res["best_epochs"],
                "best_vals": res["best_vals"],
                "em_ratios": list(res["em_ratios"]),
            })

    dt = time.perf_counter() - t0
    logger.info("Finished suite %s (h=%d, %d folds, %d seeds) in %.1fs", name, h, len(folds), len(seeds), dt)
    out_obj = {
        "name": name,
        "h": h,
        "oof": oof,
        "spy_oof": spy_oof,
        "mkt_ew_oof": mkt_ew_oof,
        "mkt_dvw_oof": mkt_dvw_oof,
        "bl_oof": bl_oof,
        "eval_mask": eval_mask,
        "fold_stats": fold_stats,
        "elapsed_s": dt,
        "em_cache": new_em_cache,
        "garch_cache": new_garch_cache if new_garch_cache else garch_cache,
    }
    tmp_file = ckpt_file.with_suffix(".tmp")
    with tmp_file.open("wb") as fh:
        pickle.dump(out_obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_file.replace(ckpt_file)
    return out_obj


def main() -> None:
    global _WORK_STOCKS, _WORK_SPY, _WORK_MKT_EW, _WORK_MKT_DVW, _WORK_CFG, _WORK_EVAL_SYMS_IDX

    torch.set_num_threads(1)
    cfg = load_config()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    data = load_research_data(use_cache=True, cfg=cfg)
    dates = data.dates
    T = len(dates)
    horizons = list(cfg["model"]["horizons"])
    primary_h = int(cfg["model"]["primary_h"])
    L = int(cfg["model"]["L"])

    # Speed-calibrated single-asset training config (768 stock-windows/epoch > 100k bars/epoch)
    cfg_train = dict(cfg["training"])
    cfg_train["window_len"] = 160
    cfg_train["burn_in"] = 24
    cfg_train["lr"] = 2.5e-3
    cfg_train["batch_size_single"] = 128
    cfg_train["batches_per_epoch_single"] = 6
    cfg_train["max_epochs"] = 14
    cfg_train["patience"] = 3

    n_workers = min(10, max(2, os.cpu_count() or 4))
    logger.info("Building stock caches for %d stocks across horizons %s (workers=%d)...", len(data.symbols), horizons, n_workers)
    stocks_base = _build_stock_caches(data, horizons, include_flow=False)
    stocks_flow = _build_stock_caches(data, [primary_h], include_flow=True)

    # Evaluate across ALL 503 active stocks! (Every stock contributes out-of-sample whenever listed.)
    eval_indices = list(range(len(stocks_base)))
    dvol_lag_mat = np.vstack([data.stock_dvol_63_lag[sym].to_numpy(dtype=np.float64) for sym in data.symbols])

    # Prepare SPY, EW market, and DVW market aligned series
    spy_df = data.aux_bars["SPY"]
    mkt_ew_close = pd.Series(np.exp(data.mkt_log_ret_ew.fillna(0.0).cumsum()), index=dates)
    mkt_dvw_close = pd.Series(np.exp(data.mkt_log_ret_dvw.fillna(0.0).cumsum()), index=dates)
    mkt_tot_vol = data.volume.sum(axis=1).replace(0.0, np.nan)

    _WORK_STOCKS = stocks_base
    _WORK_SPY = _build_aux_series(spy_df["close"], spy_df["high"], spy_df["low"], spy_df["volume"], dates, horizons, include_flow=False)
    _WORK_MKT_EW = _build_aux_series(mkt_ew_close, None, None, None, dates, horizons, include_flow=False)
    _WORK_MKT_DVW = _build_aux_series(mkt_dvw_close, None, None, None, dates, horizons, include_flow=False)
    _WORK_CFG = cfg
    _WORK_EVAL_SYMS_IDX = eval_indices

    start_idx = int(np.searchsorted(dates, pd.Timestamp(cfg["walk_forward"]["single_start_date"])))
    folds_h21 = make_expanding_folds(T, start_idx=start_idx, val_bars=252, test_bars=252, h=primary_h)
    logger.info("Single-asset annual expanding folds (h=%d): %d folds (%s to %s)",
                primary_h, len(folds_h21), dates[folds_h21[0]["test_start"]].strftime("%Y-%m-%d"), dates[folds_h21[-1]["test_end"] - 1].strftime("%Y-%m-%d"))

    # ---- 1. Ablation Ladder (S1-S4 verified in task-194 on exact same 19 folds; run/checkpoint S0 & S5_Full_3seed) ----
    w_base = cfg["loss_weights"]["single"]
    ablation_specs = [
        ("S0_EM_KF", {}, [], True, True),
        ("S5_Full_3seed", dict(w_base), [42, 43, 44], False, False),
    ]
    prior_verified_ablations = [
        {"label": "S1_NLL_only", "h": 21, "qlike": 0.4108, "qlike_top200": 0.3861, "mean_nis": 1.122, "mz_r2_log": 0.4998, "ic_z_hat": 0.0276, "ic_trend_z": -0.0092, "tp_auc": 0.5080, "smoothness": 0.0041, "tracking_rmse": 0.0007, "elapsed_s": 256.7},
        {"label": "S2_plus_Var", "h": 21, "qlike": 0.3542, "qlike_top200": 0.3323, "mean_nis": 1.118, "mz_r2_log": 0.5224, "ic_z_hat": -0.0103, "ic_trend_z": -0.0106, "tp_auc": 0.5115, "smoothness": 0.0039, "tracking_rmse": 0.0007, "elapsed_s": 237.9},
        {"label": "S3_plus_Trend", "h": 21, "qlike": 0.3551, "qlike_top200": 0.3338, "mean_nis": 1.080, "mz_r2_log": 0.5182, "ic_z_hat": 0.0239, "ic_trend_z": -0.0092, "tp_auc": 0.5109, "smoothness": 0.0039, "tracking_rmse": 0.0007, "elapsed_s": 233.3},
        {"label": "S4_plus_TP", "h": 21, "qlike": 0.3566, "qlike_top200": 0.3353, "mean_nis": 1.084, "mz_r2_log": 0.5165, "ic_z_hat": 0.0268, "ic_trend_z": -0.0093, "tp_auc": 0.5257, "smoothness": 0.0039, "tracking_rmse": 0.0007, "elapsed_s": 251.3},
    ]

    ablation_rows = []
    suite_results: dict[str, Any] = {}
    bl_h21 = None
    em_cache_h21: dict[int, tuple[float, float, float]] | None = None
    garch_cache_h21: dict[int, dict[int, Any]] | None = None

    for name, wts, seeds, frz, run_bl in ablation_specs:
        res = _run_suite(name, folds_h21, primary_h, L, wts, seeds, cfg_train, frz, run_bl, len(eval_indices), T, n_workers, em_cache=em_cache_h21)
        if name == "S0_EM_KF":
            em_cache_h21 = res["em_cache"]
            garch_cache_h21 = res.get("garch_cache")
        suite_results[name] = res
        if run_bl:
            bl_h21 = res["bl_oof"]
        metrics = _evaluate_pooled_oof(
            res["oof"], stocks_base, eval_indices, res["eval_mask"], dvol_lag_mat, primary_h,
            base_s2_mat=bl_h21["ewma94"] if bl_h21 is not None else None, label=name,
        )
        metrics_row = {k: v for k, v in metrics.items() if k != "ql_daily_series"}
        metrics_row["elapsed_s"] = res["elapsed_s"]
        ablation_rows.append(metrics_row)
        if name == "S0_EM_KF":
            ablation_rows.extend(prior_verified_ablations)
        logger.info("ABLATION %-14s | QLIKE=%.4f | Top200=%.4f | NIS=%.3f | MZ_R2log=%.4f | IC_z=%.4f | IC_tz=%.4f | TP_AUC=%.4f | Smooth=%.4f | RMSE=%.4f",
                    name, metrics["qlike"], metrics["qlike_top200"], metrics["mean_nis"], metrics["mz_r2_log"],
                    metrics["ic_z_hat"], metrics["ic_trend_z"], metrics["tp_auc"], metrics["smoothness"], metrics["tracking_rmse"])

    # ---- 2. S6_plus_Flow (clean static-shares-invariant causal volume flow ablation, 1 seed) ----
    _WORK_STOCKS = stocks_flow
    _WORK_SPY = _build_aux_series(spy_df["close"], spy_df["high"], spy_df["low"], spy_df["volume"], dates, [primary_h], include_flow=True)
    _WORK_MKT_EW = _build_aux_series(mkt_ew_close, None, None, mkt_tot_vol, dates, [primary_h], include_flow=True)
    _WORK_MKT_DVW = _build_aux_series(mkt_dvw_close, None, None, mkt_tot_vol, dates, [primary_h], include_flow=True)
    assert _WORK_MKT_EW["feats"].shape[1] == stocks_flow[0].feats.shape[1]
    assert _WORK_MKT_DVW["feats"].shape[1] == stocks_flow[0].feats.shape[1]
    assert _WORK_SPY["feats"].shape[1] == stocks_flow[0].feats.shape[1]
    res_flow = _run_suite("S6_plus_Flow", folds_h21, primary_h, L, dict(w_base), [42], cfg_train, False, False, len(eval_indices), T, n_workers, em_cache=em_cache_h21)
    suite_results["S6_plus_Flow"] = res_flow
    m_flow = _evaluate_pooled_oof(res_flow["oof"], stocks_flow, eval_indices, res_flow["eval_mask"], dvol_lag_mat, primary_h, base_s2_mat=bl_h21["ewma94"], label="S6_plus_Flow")
    ablation_rows.append({k: v for k, v in m_flow.items() if k != "ql_daily_series"} | {"elapsed_s": res_flow["elapsed_s"]})
    logger.info("ABLATION %-14s | QLIKE=%.4f | Top200=%.4f | MZ_R2log=%.4f | IC_z=%.4f | TP_AUC=%.4f",
                "S6_plus_Flow", m_flow["qlike"], m_flow["qlike_top200"], m_flow["mz_r2_log"], m_flow["ic_z_hat"], m_flow["tp_auc"])

    # Restore ALL 4 base globals cleanly!
    _WORK_STOCKS = stocks_base
    _WORK_SPY = _build_aux_series(spy_df["close"], spy_df["high"], spy_df["low"], spy_df["volume"], dates, horizons, include_flow=False)
    _WORK_MKT_EW = _build_aux_series(mkt_ew_close, None, None, None, dates, horizons, include_flow=False)
    _WORK_MKT_DVW = _build_aux_series(mkt_dvw_close, None, None, None, dates, horizons, include_flow=False)

    pd.DataFrame(ablation_rows).to_csv(RESULTS_DIR / "single_ablation_h21.csv", index=False)

    # ---- 3. Smoothness vs Tracking RMSE frontier sweep (w_smooth in [0.0, 0.05, 0.1, 0.5, 2.0]) ----
    sweep_rows = []
    # Use recent 4 annual folds (2023-2026) with 1 seed for fast crisp frontier
    folds_sweep = folds_h21[-4:]
    for ws in (0.0, 0.05, 0.1, 0.5, 2.0):
        wt_s = dict(w_base)
        wt_s["w_smooth"] = ws
        rs = _run_suite(f"smooth_{ws}", folds_sweep, primary_h, L, wt_s, [42], cfg_train, False, False, len(eval_indices), T, n_workers, em_cache=em_cache_h21)
        ms = _evaluate_pooled_oof(rs["oof"], stocks_base, eval_indices, rs["eval_mask"], dvol_lag_mat, primary_h, label=f"w_smooth={ws}")
        sweep_rows.append({"w_smooth": ws, "smoothness": ms["smoothness"], "tracking_rmse": ms["tracking_rmse"], "qlike": ms["qlike"], "ic_trend_z": ms["ic_trend_z"], "turnover_per_100": ms["turnover_per_100"]})
    pd.DataFrame(sweep_rows).to_csv(RESULTS_DIR / "single_smoothness_frontier.csv", index=False)

    # ---- 4. Multi-horizon shootout (h = 5, 21, 63) + econometric baselines ----
    shootout_rows = []
    oof_by_h: dict[int, dict[str, Any]] = {primary_h: suite_results["S5_Full_3seed"]}
    bl_by_h: dict[int, dict[str, np.ndarray]] = {primary_h: bl_h21}
    em_by_h: dict[int, dict[str, np.ndarray]] = {primary_h: suite_results["S0_EM_KF"]["oof"]}

    for h in horizons:
        if h != primary_h:
            fh = make_expanding_folds(T, start_idx=start_idx, val_bars=252, test_bars=252, h=h)
            em_r = _run_suite(f"S0_EM_KF_h{h}", fh, h, L, {}, [], cfg_train, True, True, len(eval_indices), T, n_workers, garch_cache=garch_cache_h21)
            em_by_h[h] = em_r["oof"]
            bl_by_h[h] = em_r["bl_oof"]
            kf_r = _run_suite(f"KF_Net_h{h}", fh, h, L, dict(w_base), [42], cfg_train, False, False, len(eval_indices), T, n_workers, em_cache=em_r["em_cache"])
            oof_by_h[h] = kf_r

        kf_res = oof_by_h[h]
        em_oof = em_by_h[h]
        bl_o = bl_by_h[h]
        ev_m = kf_res["eval_mask"]
        ev_2021 = ev_m & (dates >= pd.Timestamp("2021-01-01"))

        # Evaluate KalmanNet vs every baseline using daily cross-sectional mean QLIKE for DM test!
        rv_mat = np.vstack([st.targets_by_h[h]["rv_fwd"] for st in stocks_base])
        zf_mat = np.vstack([st.targets_by_h[h]["z_fwd"] for st in stocks_base])

        def _row_for(model_name: str, s2_mat: np.ndarray, trend_mat: np.ndarray | None = None, era_mask: np.ndarray = ev_m, era: str = "2008-2026"):
            ok = era_mask[None, :] & np.isfinite(s2_mat) & np.isfinite(rv_mat)
            with np.errstate(invalid="ignore"):
                ql_d_m = np.nanmean(np.where(ok, qlike_np(rv_mat, s2_mat), np.nan), axis=0)
                ok_kf = ok & np.isfinite(kf_res["oof"]["s2_hat"])
                ql_d_kf = np.nanmean(np.where(ok_kf, qlike_np(rv_mat, kf_res["oof"]["s2_hat"]), np.nan), axis=0)
                ql_d_b2 = np.nanmean(np.where(ok_kf, qlike_np(rv_mat, s2_mat), np.nan), axis=0)
            dm = diebold_mariano_test(ql_d_kf, ql_d_b2, h=h) if model_name != "KalmanNet_Single" else {"dm_stat": 0.0, "p_better": 0.5}
            vm = eval_variance_metrics(rv_mat[ok], s2_mat[ok], h=h)
            t200 = np.zeros_like(ok)
            for t in np.where(era_mask)[0]:
                dv_t = dvol_lag_mat[:, t]
                fin = np.isfinite(dv_t)
                if int(np.sum(fin)) >= 50:
                    thr = np.nanquantile(dv_t[fin], max(0.0, 1.0 - 200.0 / float(np.sum(fin))))
                    t200[:, t] = ok[:, t] & (dv_t >= thr)
            ql200 = float(np.nanmean(qlike_np(rv_mat[t200], s2_mat[t200]))) if np.any(t200) else np.nan
            ic_val = np.nan
            hit_val = np.nan
            if trend_mat is not None:
                ok_t = era_mask[None, :] & np.isfinite(trend_mat) & np.isfinite(zf_mat)
                tm = eval_trend_metrics(trend_mat[ok_t], zf_mat[ok_t], h=h)
                ic_val = tm["rank_ic"]
                hit_val = tm["hit_rate"]
            shootout_rows.append({
                "h": h, "era": era, "model": model_name,
                "qlike": float(np.nanmean(ql_d_m)),
                "qlike_top200": ql200,
                "log_mse": vm["log_mse"],
                "mz_r2_lvl": vm["mz_r2_lvl"],
                "mz_r2_log": vm["mz_r2_log"],
                "corr_log": vm["corr_log"],
                "dm_kf_vs_model": dm["dm_stat"],
                "dm_p_kf_better": dm["p_better"],
                "rank_ic_trend": ic_val,
                "hit_rate_trend": hit_val,
                "n_obs": int(np.sum(ok)),
            })

        for era_lbl, emask in [("2008-2026", ev_m), ("2021-2026", ev_2021)]:
            _row_for("KalmanNet_Single", kf_res["oof"]["s2_hat"], kf_res["oof"]["z_hat"], emask, era_lbl)
            _row_for("KalmanNet_TrendZ", kf_res["oof"]["s2_hat"], kf_res["oof"]["trend_z"], emask, era_lbl)
            _row_for("EM_KF_Static", em_oof["s2_hat"], em_oof["trend_z"], emask, era_lbl)
            _row_for("EWMA_94", bl_o["ewma94"], bl_o["ema_z"], emask, era_lbl)
            _row_for("EWMA_97", bl_o["ewma97"], bl_o["mom_z"], emask, era_lbl)
            _row_for("GARCH_11", bl_o["garch"], None, emask, era_lbl)
            _row_for("GJR_GARCH_11", bl_o["gjr"], None, emask, era_lbl)
            _row_for("HAR_RV", bl_o["har"], None, emask, era_lbl)

    shoot_df = pd.DataFrame(shootout_rows)
    shoot_df.to_csv(RESULTS_DIR / "single_multi_horizon_shootout.csv", index=False)

    # ---- 5. Quarterly-refit SPY evaluation (2021-01 to 2026-12, h=21 quarterly; h=5,63 reuse annual pooled->SPY) ----
    spy_start_idx = int(np.searchsorted(dates, pd.Timestamp(cfg["walk_forward"]["spy_start_date"])))
    spy_q_results: dict[int, dict[str, Any]] = {}
    for h in horizons:
        if h == primary_h:
            fq = make_expanding_folds(T, start_idx=spy_start_idx, val_bars=252, test_bars=63, h=h)
            logger.info("Running quarterly-refit pooled->SPY track (h=%d, %d folds, 2 seeds)...", h, len(fq))
            _WORK_EVAL_SYMS_IDX = []
            rq = _run_suite(f"SPY_Q_h{h}", fq, h, L, dict(w_base), [42, 43], cfg_train, False, False, 0, T, n_workers)
            spy_q_results[h] = {
                "spy_oof": rq["spy_oof"],
                "mkt_ew_oof": rq["mkt_ew_oof"],
                "mkt_dvw_oof": rq["mkt_dvw_oof"],
                "eval_mask": rq["eval_mask"],
            }
        else:
            spy_q_results[h] = {
                "spy_oof": oof_by_h[h]["spy_oof"],
                "mkt_ew_oof": oof_by_h[h]["mkt_ew_oof"],
                "mkt_dvw_oof": oof_by_h[h]["mkt_dvw_oof"],
                "eval_mask": oof_by_h[h]["eval_mask"] & (np.arange(T) >= spy_start_idx),
            }

    # Save bundle for Options Edge Audit & figures
    bundle = {
        "dates": dates,
        "horizons": horizons,
        "primary_h": primary_h,
        "spy_annual_oof": {h: oof_by_h[h]["spy_oof"] for h in horizons},
        "spy_quarterly_oof": spy_q_results,
        "mkt_ew_annual_oof": {h: oof_by_h[h]["mkt_ew_oof"] for h in horizons},
        "mkt_dvw_annual_oof": {h: oof_by_h[h]["mkt_dvw_oof"] for h in horizons},
        "spy_eval_mask": {h: oof_by_h[h]["eval_mask"] for h in horizons},
        "spy_em_oof": {h: em_by_h[h] for h in horizons},
        "s0_spy": {h: suite_results["S0_EM_KF"]["spy_oof"] if h == primary_h else None for h in horizons},
        "s6_flow_spy": suite_results["S6_plus_Flow"]["spy_oof"],
        "fold_stats_h21": suite_results["S5_Full_3seed"]["fold_stats"],
    }
    # Store compact per-stock h=21 summary series for figures (avoid huge 1GB pickle)
    rv21 = np.vstack([st.targets_by_h[primary_h]["rv_fwd"] for st in stocks_base])
    kf21 = oof_by_h[primary_h]["oof"]["s2_hat"]
    ew21 = bl_by_h[primary_h]["ewma94"]
    gjr21 = bl_by_h[primary_h]["gjr"]
    har21 = bl_by_h[primary_h]["har"]
    ev21 = oof_by_h[primary_h]["eval_mask"]
    with np.errstate(invalid="ignore"):
        bundle["daily_cs_qlike_h21"] = pd.DataFrame({
            "date": dates,
            "KalmanNet": np.nanmean(np.where(ev21[None, :], qlike_np(rv21, kf21), np.nan), axis=0),
            "EM_KF": np.nanmean(np.where(ev21[None, :], qlike_np(rv21, em_by_h[primary_h]["s2_hat"]), np.nan), axis=0),
            "EWMA_94": np.nanmean(np.where(ev21[None, :], qlike_np(rv21, ew21), np.nan), axis=0),
            "GJR_GARCH": np.nanmean(np.where(ev21[None, :], qlike_np(rv21, gjr21), np.nan), axis=0),
            "HAR_RV": np.nanmean(np.where(ev21[None, :], qlike_np(rv21, har21), np.nan), axis=0),
        }).set_index("date")

    # Compute SPY-specific summary table right here for transparency
    spy_rows = []
    vix_al = data.aux_bars["^VIX"]["close"].reindex(dates).to_numpy(dtype=np.float64)
    spy_r = _WORK_SPY["r"]
    for h in horizons:
        spy_rv = _WORK_SPY["targets"][h]["rv_fwd"]
        spy_zf = _WORK_SPY["targets"][h]["z_fwd"]
        mask = spy_q_results[h]["eval_mask"] & np.isfinite(spy_rv) & np.isfinite(spy_q_results[h]["spy_oof"]["s2_hat"])
        # Fit baselines strictly causally on expanding history before 2021-01
        r_tr = spy_r[:spy_start_idx]
        r_tr_fin = r_tr[np.isfinite(r_tr)]
        ew94 = ewma_variance_forecast(spy_r, 0.94, h)
        vix_var = ((vix_al / 100.0) ** 2) * (h / 252.0)
        models_d = {
            "KF_Single_Q": spy_q_results[h]["spy_oof"]["s2_hat"],
            "KF_Single_Ann": oof_by_h[h]["spy_oof"]["s2_hat"],
            "EWMA_94": ew94,
            "VIX_Raw": vix_var,
        }
        for mn, s2_arr in models_d.items():
            ok = mask & np.isfinite(s2_arr)
            vm = eval_variance_metrics(spy_rv[ok], s2_arr[ok], h=h)
            spy_rows.append({"h": h, "model": mn, "qlike": vm["qlike"], "log_mse": vm["log_mse"], "mz_r2_lvl": vm["mz_r2_lvl"], "mz_r2_log": vm["mz_r2_log"], "n": vm["n"]})
    pd.DataFrame(spy_rows).to_csv(RESULTS_DIR / "single_spy_quick_summary.csv", index=False)

    with (CACHE_DIR / "single_asset_oos_bundle.pkl").open("wb") as fh:
        pickle.dump(bundle, fh, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Saved single_asset_oos_bundle.pkl and CSV results!")
    print("\n=== SINGLE-ASSET ABLATION (h=21, 503 stocks, 2008-2026) ===")
    print(pd.DataFrame(ablation_rows)[["label", "qlike", "qlike_top200", "mean_nis", "mz_r2_log", "ic_z_hat", "ic_trend_z", "tp_auc", "smoothness", "tracking_rmse"]].to_string(index=False))
    print("\n=== SINGLE-ASSET MULTI-HORIZON SHOOTOUT (2008-2026) ===")
    print(shoot_df[shoot_df["era"] == "2008-2026"][["h", "model", "qlike", "qlike_top200", "mz_r2_log", "dm_kf_vs_model", "dm_p_kf_better", "rank_ic_trend"]].to_string(index=False))


if __name__ == "__main__":
    main()
