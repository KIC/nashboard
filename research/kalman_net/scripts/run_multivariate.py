"""Experiment B: Multivariate Sector Kalman-Net across 11 causal GICS sectors (K=3 PCA factors)."""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import stats

from kf_nn import CACHE_DIR, RESULTS_DIR, load_config
from kf_nn.baselines import ewma_cov_seq, ledoit_wolf_cov_seq, rolling_pca_cov_seq
from kf_nn.data import compute_multi_dispersion_targets, load_research_data
from kf_nn.eval import (
    backtest_minvar_portfolio,
    diebold_mariano_test,
    eval_covariance_random_portfolios,
    eval_multi_filter_diagnostics,
    eval_trend_metrics,
    eval_variance_metrics,
    generate_eval_portfolios,
    qlike_np,
)
from kf_nn.features import build_multivariate_features
from kf_nn.kalman import fit_em_multi_params
from kf_nn.train import make_expanding_folds, predict_multivariate_slice, train_multivariate_fold

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("run_multivariate")

_MV_Y: np.ndarray | None = None
_MV_R: np.ndarray | None = None
_MV_MF: dict[str, np.ndarray] | None = None
_MV_W_LIST: np.ndarray | None = None


def _init_worker():
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def _run_mv_fold(task: dict[str, Any]) -> dict[str, Any]:
    fold = task["fold"]
    h = task["h"]
    L = task["L"]
    weights = task["weights"]
    seeds = task["seeds"]
    cfg_train = task["cfg_train"]
    freeze_scales = task["freeze_scales"]

    ts, te = fold["test_start"], fold["test_end"]
    n_test = te - ts
    N = _MV_Y.shape[1]
    K = _MV_MF["lam_seq"].shape[2]

    em_params = task.get("em_params")
    if em_params is None:
        pca_warm = min(126, fold["train_end"] // 4)
        em_params = fit_em_multi_params(
            _MV_Y[pca_warm : fold["train_end"]],
            _MV_R[pca_warm : fold["train_end"]],
            _MV_MF["lam_seq"][pca_warm : fold["train_end"]],
            _MV_MF["refresh_mask"][pca_warm : fold["train_end"]],
            max_iter=25,
        )

    if len(seeds) == 0:
        p = predict_multivariate_slice(
            None, _MV_Y, _MV_MF,
            np.zeros(_MV_MF["pooled_feats"].shape[1]),
            np.ones(_MV_MF["pooled_feats"].shape[1]),
            em_params, ts, te, L=L, freeze_scales=True,
        )
        return {"fold": fold, "preds": p, "em_params": em_params}

    acc_nu = np.zeros((n_test, N), dtype=np.float64)
    acc_S = np.zeros((n_test, N, N), dtype=np.float64)
    acc_Sig = np.zeros((n_test, N, N), dtype=np.float64)
    acc_disp = np.zeros(n_test, dtype=np.float64)
    acc_zh = np.zeros((n_test, K), dtype=np.float64)
    acc_tz = np.zeros((n_test, K), dtype=np.float64)
    acc_mu = np.zeros((n_test, K), dtype=np.float64)
    acc_slp = np.zeros((n_test, K), dtype=np.float64)
    acc_spr = np.zeros((n_test, N), dtype=np.float64)
    lam_slice = None

    for sd in seeds:
        tr = train_multivariate_fold(
            _MV_Y, _MV_R, _MV_MF, fold, h=h, L=L, loss_weights=weights,
            cfg_train=cfg_train, w_list_np=_MV_W_LIST, seed=sd,
            freeze_scales=freeze_scales, em_params=em_params,
        )
        p = predict_multivariate_slice(
            tr["net"], _MV_Y, _MV_MF, tr["scaler_mean"], tr["scaler_std"],
            em_params, ts, te, L=L, freeze_scales=freeze_scales,
        )
        acc_nu += p["nu"]
        acc_S += p["S"]
        acc_Sig += p["Sigma_hat"]
        acc_disp += np.log(np.maximum(p["disp_hat"], 1e-8))
        acc_zh += p["z_hat"]
        acc_tz += p["trend_z"]
        acc_mu += p["mu"]
        acc_slp += p["slope"]
        acc_spr += p["spread"]
        lam_slice = p["lam"]

    ns = float(len(seeds))
    return {
        "fold": fold,
        "em_params": em_params,
        "preds": {
            "nu": acc_nu / ns,
            "S": acc_S / ns,
            "Sigma_hat": acc_Sig / ns,
            "disp_hat": np.exp(acc_disp / ns),
            "z_hat": acc_zh / ns,
            "trend_z": acc_tz / ns,
            "mu": acc_mu / ns,
            "slope": acc_slp / ns,
            "spread": acc_spr / ns,
            "lam": lam_slice,
        },
    }


def _run_mv_suite(
    name: str,
    folds: list[dict[str, int]],
    h: int,
    L: int,
    weights: dict[str, float],
    seeds: list[int],
    cfg_train: dict,
    freeze_scales: bool,
    T: int,
    N: int,
    K: int,
    n_workers: int,
    em_cache: dict[int, dict[str, np.ndarray]] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    oof = {
        "nu": np.full((T, N), np.nan, dtype=np.float64),
        "S": np.full((T, N, N), np.nan, dtype=np.float64),
        "Sigma_hat": np.full((T, N, N), np.nan, dtype=np.float64),
        "disp_hat": np.full(T, np.nan, dtype=np.float64),
        "z_hat": np.full((T, K), np.nan, dtype=np.float64),
        "trend_z": np.full((T, K), np.nan, dtype=np.float64),
        "mu": np.full((T, K), np.nan, dtype=np.float64),
        "slope": np.full((T, K), np.nan, dtype=np.float64),
        "spread": np.full((T, N), np.nan, dtype=np.float64),
        "lam": np.full((T, N, K), np.nan, dtype=np.float64),
    }
    eval_mask = np.zeros(T, dtype=bool)
    tasks = [
        {
            "fold": f, "h": h, "L": L, "weights": weights, "seeds": seeds,
            "cfg_train": cfg_train, "freeze_scales": freeze_scales,
            "em_params": em_cache.get(f["test_start"]) if em_cache is not None else None,
        }
        for f in folds
    ]
    new_em_cache: dict[int, dict[str, np.ndarray]] = {}
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("fork"), initializer=_init_worker) as ex:
        futs = [ex.submit(_run_mv_fold, tk) for tk in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            ts, te = res["fold"]["test_start"], res["fold"]["test_end"]
            eval_mask[ts:te] = True
            new_em_cache[ts] = res["em_params"]
            for k in oof:
                oof[k][ts:te] = res["preds"][k]
    dt = time.perf_counter() - t0
    logger.info("Finished MV suite %s (h=%d, %d folds, %d seeds) in %.1fs", name, h, len(folds), len(seeds), dt)
    return {"name": name, "h": h, "oof": oof, "eval_mask": eval_mask, "elapsed_s": dt, "em_cache": new_em_cache}


def _evaluate_mv_suite(
    dates: pd.DatetimeIndex,
    oof: dict[str, np.ndarray],
    eval_mask: np.ndarray,
    r_mat: np.ndarray,
    w_spy_proxy: np.ndarray,
    W_eval: np.ndarray,
    h: int,
    L: int,
    label: str,
    base_ql_t: np.ndarray | None = None,
) -> dict[str, Any]:
    T, N = r_mat.shape
    K = oof["z_hat"].shape[1]

    # Filter diagnostics
    idx = np.where(eval_mask)[0]
    f_diag = eval_multi_filter_diagnostics(oof["nu"][idx], oof["S"][idx])

    # 1,000 random portfolios covariance QLIKE
    sig_masked = np.where(eval_mask[:, None, None], oof["Sigma_hat"], np.nan)
    ql_mean, ql_t = eval_covariance_random_portfolios(sig_masked, r_mat, W_eval, h=h)
    dm_stat, dm_p = np.nan, np.nan
    if base_ql_t is not None:
        dm = diebold_mariano_test(ql_t, base_ql_t, h=h)
        dm_stat, dm_p = dm["dm_stat"], dm["p_better"]

    # Equal-weight & SPY-proxy portfolio variance forecast metrics
    ew_w = np.full(N, 1.0 / N, dtype=np.float64)
    ew_rv = np.full(T, np.nan, dtype=np.float64)
    ew_pv = np.full(T, np.nan, dtype=np.float64)
    spy_p_rv = np.full(T, np.nan, dtype=np.float64)
    spy_p_pv = np.full(T, np.nan, dtype=np.float64)
    port_tz = np.full(T, np.nan, dtype=np.float64)
    port_zhat = np.full(T, np.nan, dtype=np.float64)
    port_zfwd = np.full(T, np.nan, dtype=np.float64)

    for t in idx:
        if not np.all(np.isfinite(oof["Sigma_hat"][t])):
            continue
        pv_ew = float(h * (ew_w @ oof["Sigma_hat"][t] @ ew_w))
        ew_pv[t] = pv_ew
        wp = w_spy_proxy[t]
        pv_sp = float(h * (wp @ oof["Sigma_hat"][t] @ wp))
        spy_p_pv[t] = pv_sp

        # Portfolio trend strength (kalman-net.md line 161)
        vol_bar_ew = float(np.sqrt(max(ew_w @ oof["Sigma_hat"][t] @ ew_w, 1e-10)))
        port_tz[t] = float((ew_w @ oof["lam"][t] @ oof["slope"][t]) * np.sqrt(L) / vol_bar_ew)
        port_zhat[t] = float(np.mean(oof["z_hat"][t]))

        if t + h < T:
            r_win = r_mat[t + 1 : t + h + 1]
            if np.all(np.isfinite(r_win)):
                r_ew = r_win @ ew_w
                ew_rv[t] = float(np.sum(r_ew * r_ew))
                r_sp = r_win @ wp
                spy_p_rv[t] = float(np.sum(r_sp * r_sp))
                port_zfwd[t] = float(np.clip(np.sum(r_ew) / max(np.sqrt(h) * vol_bar_ew, 1e-8), -5.0, 5.0))

    vm_ew = eval_variance_metrics(ew_rv[idx], ew_pv[idx], h=h)
    vm_sp = eval_variance_metrics(spy_p_rv[idx], spy_p_pv[idx], h=h)

    # Dispersion forecast evaluation
    disp_t = compute_multi_dispersion_targets(r_mat, h)["disp_fwd"]
    ok_d = eval_mask & np.isfinite(disp_t) & np.isfinite(oof["disp_hat"]) & (disp_t > 1e-8) & (oof["disp_hat"] > 1e-8)
    ld_t, ld_p = np.log(disp_t[ok_d]), np.log(oof["disp_hat"][ok_d])
    disp_corr = float(np.corrcoef(ld_t, ld_p)[0, 1]) if len(ld_t) > 20 else np.nan
    disp_sp = float(stats.spearmanr(disp_t[ok_d], oof["disp_hat"][ok_d]).statistic) if len(ld_t) > 20 else np.nan
    ss_res = float(np.sum((ld_t - ld_p) ** 2))
    ss_tot = float(np.sum((ld_t - np.mean(ld_t)) ** 2))
    disp_r2 = 1.0 - ss_res / max(ss_tot, 1e-12) if len(ld_t) > 20 else np.nan

    # Trend metrics on portfolio & factor 0
    tr_port_zh = eval_trend_metrics(port_zhat[idx], port_zfwd[idx], h=h)
    tr_port_tz = eval_trend_metrics(port_tz[idx], port_zfwd[idx], h=h)

    # Long-only Min-Var sector portfolio backtest (rebalanced weekly, 5 bps ETF cost)
    mv_lo = backtest_minvar_portfolio(dates, oof["Sigma_hat"], r_mat, eval_mask, rebalance_every=5, cost_bps=5.0, long_only=True)
    mv_uc = backtest_minvar_portfolio(dates, oof["Sigma_hat"], r_mat, eval_mask, rebalance_every=5, cost_bps=5.0, long_only=False)

    # Smoothness of factor 1 slope
    slp0 = oof["slope"][idx, 0]
    slp0 = slp0[np.isfinite(slp0)]
    smooth = float(np.std(np.diff(slp0)) / max(float(np.nanstd(np.mean(r_mat[idx], axis=1))), 1e-8)) if len(slp0) > 20 else np.nan

    return {
        "row": {
            "label": label, "h": h,
            "qlike_1000p": ql_mean,
            "dm_stat_vs_base": dm_stat,
            "dm_p_better": dm_p,
            "mean_nis": f_diag["mean_nis"],
            "nll_1step": f_diag["nll_1step"],
            "lb_p": f_diag["lb_p"],
            "ew_port_qlike": vm_ew["qlike"],
            "ew_port_mz_r2_log": vm_ew["mz_r2_log"],
            "spy_proxy_qlike": vm_sp["qlike"],
            "spy_proxy_mz_r2_log": vm_sp["mz_r2_log"],
            "disp_r2_log": disp_r2,
            "disp_corr_log": disp_corr,
            "disp_spearman": disp_sp,
            "ic_port_zhat": tr_port_zh["rank_ic"],
            "ic_port_trend_z": tr_port_tz["rank_ic"],
            "hit_port_zhat": tr_port_zh["hit_rate"],
            "minvar_lo_vol": mv_lo["ann_vol"],
            "minvar_lo_ret": mv_lo["ann_ret"],
            "minvar_lo_sharpe": mv_lo["sharpe"],
            "minvar_lo_mdd": mv_lo["max_dd"],
            "minvar_uc_vol": mv_uc["ann_vol"],
            "minvar_uc_sharpe": mv_uc["sharpe"],
            "smoothness_f1": smooth,
        },
        "ql_t": ql_t,
        "ew_pv": ew_pv,
        "spy_p_pv": spy_p_pv,
        "port_tz": port_tz,
        "port_zhat": port_zhat,
        "minvar_lo_rets": mv_lo.get("returns"),
        "minvar_uc_rets": mv_uc.get("returns"),
    }


def main() -> None:
    global _MV_Y, _MV_R, _MV_MF, _MV_W_LIST

    torch.set_num_threads(1)
    cfg = load_config()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    data = load_research_data(use_cache=True, cfg=cfg)
    dates = data.dates
    T = len(dates)
    K = int(cfg["model"]["K"])
    W = int(cfg["model"]["W"])
    M = int(cfg["model"]["M"])
    L = int(cfg["model"]["L"])
    primary_h = int(cfg["model"]["primary_h"])
    horizons = list(cfg["model"]["horizons"])

    # Clean sector matrices
    r_ew = data.sec_log_ret_ew.fillna(0.0).to_numpy(dtype=np.float64)
    Y_ew = data.sec_log_price_ew.fillna(0.0).to_numpy(dtype=np.float64)
    r_dvw = data.sec_log_ret_dvw.fillna(0.0).to_numpy(dtype=np.float64)
    Y_dvw = data.sec_log_price_dvw.fillna(0.0).to_numpy(dtype=np.float64)
    w_spy_proxy = data.sec_dvol_weights.to_numpy(dtype=np.float64)
    N = r_ew.shape[1]

    mf_ew = build_multivariate_features(r_ew, K=K, W=W, M=M)
    mf_dvw = build_multivariate_features(r_dvw, K=K, W=W, M=M)
    W_eval = generate_eval_portfolios(N, n_dirichlet=500, n_rand=500, seed=2026)

    # Extra deterministic weights included inside L_pv during training (SPY-proxy mean + sector basis)
    w_spy_mean = np.mean(w_spy_proxy, axis=0, keepdims=True)
    _MV_Y, _MV_R, _MV_MF, _MV_W_LIST = Y_ew, r_ew, mf_ew, w_spy_mean

    cfg_train = dict(cfg["training"])
    cfg_train["window_len"] = 160
    cfg_train["burn_in"] = 24
    cfg_train["stride"] = 128          # train.py uses stride//2 = 64 (matches kalman-net.md!)
    cfg_train["lr"] = 2.5e-3
    cfg_train["batch_size_multi"] = 64
    cfg_train["max_epochs"] = 14
    cfg_train["patience"] = 3

    n_workers = min(12, max(2, os.cpu_count() or 4))
    start_idx = int(np.searchsorted(dates, pd.Timestamp(cfg["walk_forward"]["multi_start_date"])))
    folds_ann_h21 = make_expanding_folds(T, start_idx=start_idx, val_bars=252, test_bars=252, h=primary_h)
    folds_sa_h21 = make_expanding_folds(T, start_idx=start_idx, val_bars=252, test_bars=126, h=primary_h)
    logger.info("Multivariate folds (h=%d): %d annual / %d semi-annual (%s to %s), workers=%d",
                primary_h, len(folds_ann_h21), len(folds_sa_h21), dates[folds_ann_h21[0]["test_start"]].strftime("%Y-%m-%d"), dates[folds_ann_h21[-1]["test_end"] - 1].strftime("%Y-%m-%d"), n_workers)

    # ---- 1. Compute causal covariance baselines once ----
    logger.info("Computing causal covariance baselines (EWMA94, EWMA97, Rolling PCA, Ledoit-Wolf)...")
    cov_ew94 = ewma_cov_seq(r_ew, lam=0.94)
    cov_ew97 = ewma_cov_seq(r_ew, lam=0.97)
    cov_pca = rolling_pca_cov_seq(r_ew, W=W, K=K)
    cov_lw = ledoit_wolf_cov_seq(r_ew, W=W, refit_every=5)

    # ---- 2. Ablation Ladder (h=21; annual 1-seed for M0-M3, semi-annual 3-seed for M4_Full_EW!) ----
    w_full = cfg["loss_weights"]["multi"]
    ablation_specs = [
        ("M0_EM_KF", folds_ann_h21, {}, [], True),
        ("M1_NLL_only", folds_ann_h21, {"w_nll": 1.0, "w_cov": 0.0, "w_pv": 0.0, "w_disp": 0.0, "w_trend": 0.0, "w_smooth": 0.0, "w_reg": 0.01}, [42], False),
        ("M2_plus_Cov_PV", folds_ann_h21, {"w_nll": 1.0, "w_cov": 0.5, "w_pv": 1.0, "w_disp": 0.0, "w_trend": 0.0, "w_smooth": 0.0, "w_reg": 0.01}, [42], False),
        ("M3_plus_Disp", folds_ann_h21, {"w_nll": 1.0, "w_cov": 0.5, "w_pv": 1.0, "w_disp": 0.5, "w_trend": 0.0, "w_smooth": 0.0, "w_reg": 0.01}, [42], False),
        ("M4_Full_EW", folds_sa_h21, dict(w_full), [42, 43, 44], False),
    ]

    ablation_rows = []
    ev_m21 = None
    m_res_map: dict[str, Any] = {}
    mv_eval_map: dict[str, Any] = {}
    em_cache_ew: dict[int, dict[str, np.ndarray]] | None = None

    for name, f_use, wts, seeds, frz in ablation_specs:
        # Use em_cache_ew for annual folds (M0-M3); M4_Full_EW fits/caches its own semi-annual EM params once across 3 seeds
        use_cache = em_cache_ew if len(f_use) == len(folds_ann_h21) else None
        res = _run_mv_suite(name, f_use, primary_h, L, wts, seeds, cfg_train, frz, T, N, K, n_workers, em_cache=use_cache)
        if name == "M0_EM_KF":
            em_cache_ew = res["em_cache"]
        m_res_map[name] = res
        if name == "M4_Full_EW":
            ev_m21 = res["eval_mask"]
        ev_out = _evaluate_mv_suite(dates, res["oof"], res["eval_mask"], r_ew, w_spy_proxy, W_eval, primary_h, L, name)
        mv_eval_map[name] = ev_out
        ablation_rows.append(ev_out["row"] | {"elapsed_s": res["elapsed_s"]})
        rw = ev_out["row"]
        logger.info("MV ABL %-15s | QL1000=%.4f | NIS=%.3f | DispR2=%.3f | IC_ptz=%.4f | MinV_vol=%.3f%% | MinV_SR=%.2f",
                    name, rw["qlike_1000p"], rw["mean_nis"], rw["disp_r2_log"], rw["ic_port_trend_z"], 100.0 * rw["minvar_lo_vol"], rw["minvar_lo_sharpe"])

    # ---- 3. M5: Robustness on causally lagged Dollar-Volume-Weighted (DVW) sectors ----
    _MV_Y, _MV_R, _MV_MF = Y_dvw, r_dvw, mf_dvw
    res_dvw = _run_mv_suite("M5_Full_DVW", folds_ann_h21, primary_h, L, dict(w_full), [42, 43], cfg_train, False, T, N, K, n_workers)
    ev_dvw = _evaluate_mv_suite(dates, res_dvw["oof"], res_dvw["eval_mask"], r_dvw, w_spy_proxy, W_eval, primary_h, L, "M5_Full_DVW")
    ablation_rows.append(ev_dvw["row"] | {"elapsed_s": res_dvw["elapsed_s"]})
    # Restore EW
    _MV_Y, _MV_R, _MV_MF = Y_ew, r_ew, mf_ew

    pd.DataFrame(ablation_rows).to_csv(RESULTS_DIR / "multi_ablation_h21.csv", index=False)

    # ---- 4. Multi-horizon covariance shootout (h = 5, 21, 63) vs baselines ----
    shoot_rows = []
    oof_by_h: dict[int, Any] = {primary_h: m_res_map["M4_Full_EW"]}
    eval_by_h: dict[int, Any] = {primary_h: mv_eval_map["M4_Full_EW"]}
    minvar_curves: dict[str, pd.Series] = {}
    minvar_curves["EqualWeight"] = pd.Series(np.expm1(np.mean(r_ew, axis=1)), index=dates).loc[ev_m21]

    for h in horizons:
        if h != primary_h:
            fh = make_expanding_folds(T, start_idx=start_idx, val_bars=252, test_bars=252, h=h)
            rk = _run_mv_suite(f"M4_Full_EW_h{h}", fh, h, L, dict(w_full), [42, 43], cfg_train, False, T, N, K, n_workers)
            oof_by_h[h] = rk
            eval_by_h[h] = _evaluate_mv_suite(dates, rk["oof"], rk["eval_mask"], r_ew, w_spy_proxy, W_eval, h, L, f"KalmanNet_Multi_h{h}")

        em_m = oof_by_h[h]["eval_mask"]
        kf_ev = eval_by_h[h]
        shoot_rows.append(kf_ev["row"] | {"model": "KalmanNet_Multi", "dm_kf_vs_model": 0.0, "dm_p_kf_better": 0.5})
        if h == primary_h:
            minvar_curves["KalmanNet_Multi"] = kf_ev["minvar_lo_rets"]

        # Compare every covariance baseline on exact same dates & 1,000 portfolios
        for bname, cov_seq in [("EWMA_Cov_94", cov_ew94), ("EWMA_Cov_97", cov_ew97), ("Rolling_PCA_3", cov_pca), ("Ledoit_Wolf", cov_lw)]:
            fake_oof = {
                "nu": np.full((T, N), np.nan),
                "S": np.full((T, N, N), np.nan),
                "Sigma_hat": cov_seq,
                "disp_hat": np.sqrt(np.maximum(np.mean(np.diagonal(cov_seq, axis1=1, axis2=2), axis=1), 1e-8)),
                "z_hat": np.zeros((T, K)),
                "trend_z": np.zeros((T, K)),
                "mu": np.zeros((T, K)),
                "slope": np.zeros((T, K)),
                "spread": np.zeros((T, N)),
                "lam": mf_ew["lam_seq"],
            }
            bev = _evaluate_mv_suite(dates, fake_oof, em_m, r_ew, w_spy_proxy, W_eval, h, L, bname)
            dm = diebold_mariano_test(kf_ev["ql_t"], bev["ql_t"], h=h)
            shoot_rows.append(bev["row"] | {"model": bname, "dm_kf_vs_model": dm["dm_stat"], "dm_p_kf_better": dm["p_better"]})
            if h == primary_h:
                minvar_curves[bname] = bev["minvar_lo_rets"]

        # Also add M0_EM_KF for h=21
        if h == primary_h:
            em_ev = mv_eval_map["M0_EM_KF"]
            dm_e = diebold_mariano_test(kf_ev["ql_t"], em_ev["ql_t"], h=h)
            shoot_rows.append(em_ev["row"] | {"model": "EM_KF_Static", "dm_kf_vs_model": dm_e["dm_stat"], "dm_p_kf_better": dm_e["p_better"]})
            minvar_curves["EM_KF_Static"] = em_ev["minvar_lo_rets"]

    shoot_df = pd.DataFrame(shoot_rows)
    shoot_df.to_csv(RESULTS_DIR / "multi_covariance_shootout.csv", index=False)

    # ---- 5. Cross-sectional sector mean-reversion audit (spread_z) ----
    spr = oof_by_h[primary_h]["oof"]["spread"]
    ev_idx = np.where(ev_m21)[0]
    spr_ics = []
    # Causal rolling z-score of idiosyncratic spread
    spr_df = pd.DataFrame(spr, index=dates, columns=data.sectors)
    spr_z = (spr_df - spr_df.rolling(252, min_periods=63).mean()) / spr_df.rolling(252, min_periods=63).std().replace(0, np.nan)
    fwd_21 = data.sec_log_ret_ew.rolling(21).sum().shift(-21)
    for t in ev_idx:
        if t + 21 >= T:
            continue
        x = spr_z.iloc[t].to_numpy()
        y = fwd_21.iloc[t].to_numpy()
        if np.all(np.isfinite(x)) and np.all(np.isfinite(y)):
            spr_ics.append(float(stats.spearmanr(x, y).statistic))
    spr_ic_mean = float(np.mean(spr_ics)) if spr_ics else np.nan
    spr_ic_se = float(np.std(spr_ics, ddof=1) / np.sqrt(len(spr_ics))) if len(spr_ics) > 10 else np.nan
    logger.info("Sector idiosyncratic spread_z -> 21d fwd return CS Rank IC: %.4f (naive SE=%.4f, n=%d days)",
                spr_ic_mean, spr_ic_se, len(spr_ics))

    # Save compact bundle for Options Edge Audit & figures
    spy_proxy_by_h = {}
    for h in horizons:
        spy_proxy_by_h[h] = {
            "spy_proxy_var_ew": eval_by_h[h]["spy_p_pv"],
            "ew_port_var": eval_by_h[h]["ew_pv"],
            "port_trend_z": eval_by_h[h]["port_tz"],
            "port_z_hat": eval_by_h[h]["port_zhat"],
            "disp_hat": oof_by_h[h]["oof"]["disp_hat"],
            "eval_mask": oof_by_h[h]["eval_mask"],
        }
    # Add DVW spy proxy variance for h=21
    spy_proxy_dvw_h21 = ev_dvw["spy_p_pv"]
    ew_disp_fwd_h21 = compute_multi_dispersion_targets(r_ew, primary_h)["disp_fwd"]

    # Align min-var return series into DataFrame
    mv_df = pd.DataFrame({k: v for k, v in minvar_curves.items() if v is not None}).dropna(how="all")
    mv_df.to_csv(RESULTS_DIR / "multi_minvar_daily_returns.csv")

    bundle = {
        "dates": dates,
        "sectors": data.sectors,
        "horizons": horizons,
        "primary_h": primary_h,
        "spy_proxy_by_h": spy_proxy_by_h,
        "spy_proxy_dvw_h21": spy_proxy_dvw_h21,
        "port_tz_dvw_h21": ev_dvw["port_tz"],
        "port_zhat_dvw_h21": ev_dvw["port_zhat"],
        "disp_fwd_h21": ew_disp_fwd_h21,
        "disp_hat_h21": oof_by_h[primary_h]["oof"]["disp_hat"],
        "spread_z_cs_ic_21d": spr_ic_mean,
        "spread_z_cs_ic_n": len(spr_ics),
        "ql_t_h21_kf": eval_by_h[primary_h]["ql_t"],
        "minvar_returns": mv_df,
        "eval_mask_h21": ev_m21,
        "cov_baselines_h21": {
            "ew94_spy_p_pv": np.array([float(primary_h * (w_spy_proxy[t] @ cov_ew94[t] @ w_spy_proxy[t])) for t in range(T)]),
            "lw_spy_p_pv": np.array([float(primary_h * (w_spy_proxy[t] @ cov_lw[t] @ w_spy_proxy[t])) for t in range(T)]),
        },
    }
    with (CACHE_DIR / "multivariate_oos_bundle.pkl").open("wb") as fh:
        pickle.dump(bundle, fh, protocol=pickle.HIGHEST_PROTOCOL)

    print("\n=== MULTIVARIATE ABLATION (11 GICS Sectors, h=21, 2008-2026) ===")
    print(pd.DataFrame(ablation_rows)[["label", "qlike_1000p", "mean_nis", "disp_r2_log", "ic_port_zhat", "ic_port_trend_z", "minvar_lo_vol", "minvar_lo_sharpe"]].to_string(index=False))
    print("\n=== MULTIVARIATE COVARIANCE SHOOTOUT (1000 Random Portfolios, 2008-2026) ===")
    print(shoot_df[["h", "model", "qlike_1000p", "dm_kf_vs_model", "dm_p_kf_better", "ew_port_qlike", "minvar_lo_vol", "minvar_lo_sharpe", "minvar_lo_mdd"]].to_string(index=False))


if __name__ == "__main__":
    main()
