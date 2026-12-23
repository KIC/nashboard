"""Step 0: D_t-rescaled correlation-PCA covariance fix + Setup 2A backtest on production sector rotation.

Strictly read-only against data/nashboard.db. Does NOT modify backend/, frontend/, or config/.
"""

from __future__ import annotations

import logging
import math
import multiprocessing as mp
import os
import pickle
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import stats

from kf_nn import CACHE_DIR, RESEARCH_DIR, RESULTS_DIR, load_config
from kf_nn.baselines import ewma_cov_seq, ledoit_wolf_cov_seq, rolling_pca_cov_seq
from kf_nn.data import compute_multi_dispersion_targets, load_research_data
from kf_nn.eval import (
    backtest_minvar_portfolio,
    diebold_mariano_test,
    eval_covariance_random_portfolios,
    eval_multi_filter_diagnostics,
    eval_variance_metrics,
    generate_eval_portfolios,
    stationary_bootstrap_sharpe_diff,
)
from kf_nn.features import build_multivariate_features
from kf_nn.kalman import fit_em_multi_params
from kf_nn.train import make_expanding_folds, predict_multivariate_slice, train_multivariate_fold

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("step0_cov_fix_and_2a")

_MV_Y: np.ndarray | None = None
_MV_R: np.ndarray | None = None
_MV_MF: dict[str, np.ndarray] | None = None
_MV_W_LIST: np.ndarray | None = None


def _init_worker():
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def _run_mv_dcc_fold(task: dict[str, Any]) -> dict[str, Any]:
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
            use_vol_rescaled_cov=True,
        )
        return {"fold": fold, "preds": p, "em_params": em_params}

    acc_nu = np.zeros((n_test, N), dtype=np.float64)
    acc_S = np.zeros((n_test, N, N), dtype=np.float64)
    acc_Sig = np.zeros((n_test, N, N), dtype=np.float64)
    acc_disp = np.zeros(n_test, dtype=np.float64)
    acc_zh = np.zeros((n_test, K), dtype=np.float64)
    acc_tz = np.zeros((n_test, K), dtype=np.float64)

    for sd in seeds:
        tr = train_multivariate_fold(
            _MV_Y, _MV_R, _MV_MF, fold, h=h, L=L, loss_weights=weights,
            cfg_train=cfg_train, w_list_np=_MV_W_LIST, seed=sd,
            freeze_scales=freeze_scales, em_params=em_params,
            use_vol_rescaled_cov=True,
        )
        p = predict_multivariate_slice(
            tr["net"], _MV_Y, _MV_MF, tr["scaler_mean"], tr["scaler_std"],
            em_params, ts, te, L=L, freeze_scales=freeze_scales,
            use_vol_rescaled_cov=True,
        )
        acc_nu += p["nu"]
        acc_S += p["S"]
        acc_Sig += p["Sigma_hat"]
        acc_disp += np.log(np.maximum(p["disp_hat"], 1e-8))
        acc_zh += p["z_hat"]
        acc_tz += p["trend_z"]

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
        },
    }


def _run_mv_dcc_suite(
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
        futs = [ex.submit(_run_mv_dcc_fold, tk) for tk in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            ts, te = res["fold"]["test_start"], res["fold"]["test_end"]
            eval_mask[ts:te] = True
            new_em_cache[ts] = res["em_params"]
            for k in oof:
                oof[k][ts:te] = res["preds"][k]
    dt = time.perf_counter() - t0
    logger.info("Finished %s (%d folds, %d seeds) in %.1fs", name, len(folds), len(seeds), dt)
    return {"name": name, "oof": oof, "eval_mask": eval_mask, "em_cache": new_em_cache, "elapsed_s": dt}


# ---------- Exact Read-Only Replication of Production sector_rotation.py ----------

_FEATURE_SPECS: list[tuple[str, str]] = [
    ("sec_dvol_share_21", "flow"), ("sec_dvol_share_63", "flow"), ("sec_dvol_share_126", "flow"),
    ("sec_dvol_share_chg_21", "flow"), ("sec_dvol_share_chg_63", "flow"), ("sec_dvol_share_chg_126", "flow"),
    ("sec_ntg_5", "flow"), ("sec_ntg_21", "flow"), ("sec_ntg_63", "flow"), ("sec_ntg_126", "flow"), ("sec_ntg_252", "flow"),
    ("sec_cmf_21", "flow"), ("sec_cmf_63", "flow"), ("sec_cmf_126", "flow"),
    ("sec_vwret_21", "flow"), ("sec_vwret_63", "flow"), ("sec_vwret_126", "flow"),
    ("sec_breadth_21", "flow"), ("sec_breadth_63", "flow"), ("sec_breadth_126", "flow"),
    ("sec_updn_asym_21", "flow"), ("sec_updn_asym_63", "flow"), ("sec_updn_asym_126", "flow"),
    ("sec_rel_vol_ratio_21", "flow"), ("sec_rel_vol_ratio_63", "flow"),
    ("sec_flow_div_21", "flow"), ("sec_flow_div_63", "flow"),
    ("sec_px_ret_5", "price"), ("sec_px_ret_21", "price"), ("sec_px_ret_63", "price"),
    ("sec_px_ret_126", "price"), ("sec_px_ret_252", "price"),
    ("sec_px_mom_12_1", "price"), ("sec_px_vol_21", "price"), ("sec_px_vol_63", "price"),
]


def _xsec_z(df: pd.DataFrame) -> pd.DataFrame:
    mu = df.mean(axis=1)
    sd = df.std(axis=1).replace(0.0, np.nan)
    return df.sub(mu, axis=0).div(sd, axis=0).clip(-3.0, 3.0)


def _fit_predict_ridge(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, alpha: float = 50.0) -> np.ndarray:
    mu_x = X_tr.mean(axis=0)
    mu_y = float(y_tr.mean())
    Xc = X_tr - mu_x
    yc = y_tr - mu_y
    beta = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X_tr.shape[1]), Xc.T @ yc)
    return (X_te - mu_x) @ beta + mu_y


def _fit_predict_pls2(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, n_components: int = 2) -> np.ndarray:
    mu_x = X_tr.mean(axis=0)
    mu_y = float(y_tr.mean())
    Xk = (X_tr - mu_x).copy()
    yk = (y_tr - mu_y).copy()
    n_f = X_tr.shape[1]
    k_eff = max(1, min(n_components, n_f, X_tr.shape[0] - 1))
    W = np.zeros((n_f, k_eff), dtype=np.float64)
    P = np.zeros((n_f, k_eff), dtype=np.float64)
    c_vec = np.zeros(k_eff, dtype=np.float64)
    actual_k = 0
    for k in range(k_eff):
        w = Xk.T @ yk
        wn = float(np.linalg.norm(w))
        if wn < 1e-12:
            break
        w /= wn
        t = Xk @ w
        td = float(t @ t)
        if td < 1e-12:
            break
        p = (Xk.T @ t) / td
        c = float(yk @ t) / td
        W[:, k], P[:, k], c_vec[k] = w, p, c
        Xk -= np.outer(t, p)
        yk -= c * t
        actual_k += 1
    if actual_k == 0:
        beta = np.zeros(n_f, dtype=np.float64)
    else:
        Wa, Pa, ca = W[:, :actual_k], P[:, :actual_k], c_vec[:actual_k]
        beta = Wa @ np.linalg.solve(Pa.T @ Wa + 1e-12 * np.eye(actual_k), ca)
    return (X_te - mu_x) @ beta + mu_y


def _load_prod_sector_features_ro(db_path: Path) -> tuple[pd.DatetimeIndex, list[str], pd.DataFrame, dict[str, pd.DataFrame], list[str]]:
    sql = """
        WITH ordered_bars AS (
            SELECT b.symbol, b.bar_date, b.high, b.low, b.close, b.volume,
                   LAG(b.close) OVER (PARTITION BY b.symbol ORDER BY b.bar_date) AS prev_close,
                   c.sector
            FROM sp500_daily_bars b
            JOIN sp500_constituents c ON c.symbol = b.symbol
            WHERE c.is_active = 1 AND b.close > 0
        ),
        per_stock AS (
            SELECT sector, bar_date,
                   CASE WHEN prev_close IS NOT NULL AND prev_close > 0
                        THEN (close - prev_close) / prev_close ELSE 0.0 END AS ret,
                   CASE WHEN prev_close IS NOT NULL AND prev_close > 0 AND close > prev_close THEN 1
                        WHEN prev_close IS NOT NULL AND prev_close > 0 AND close < prev_close THEN -1
                        ELSE 0 END AS sign,
                   close * MAX(0.0, volume) AS dvol,
                   CASE WHEN high > low THEN ((2.0 * close - high - low) / (high - low)) ELSE 0.0 END AS clv
            FROM ordered_bars
        )
        SELECT sector, bar_date, COUNT(*) AS n_stocks, AVG(ret) AS avg_ret,
               SUM(dvol) AS tot_dvol, SUM(sign * dvol) AS signed_dvol,
               SUM(dvol * ret) AS wret_dvol, SUM(clv * dvol) AS clv_dvol,
               SUM(CASE WHEN sign > 0 THEN 1 ELSE 0 END) AS up_cnt,
               SUM(CASE WHEN sign > 0 THEN dvol ELSE 0.0 END) AS up_dvol,
               SUM(CASE WHEN sign < 0 THEN dvol ELSE 0.0 END) AS dn_dvol
        FROM per_stock
        GROUP BY sector, bar_date
        ORDER BY bar_date ASC, sector ASC
    """
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(sql).fetchall()
    df = pd.DataFrame([dict(r) for r in rows])
    df["bar_date"] = pd.to_datetime(df["bar_date"])
    sectors = sorted(df["sector"].unique().tolist())

    def _piv(col: str) -> pd.DataFrame:
        return df.pivot(index="bar_date", columns="sector", values=col).reindex(columns=sectors).astype(np.float64).fillna(0.0)

    mats = {k: _piv(k) for k in ("n_stocks", "avg_ret", "tot_dvol", "signed_dvol", "wret_dvol", "clv_dvol", "up_cnt", "up_dvol", "dn_dvol")}
    tot_mkt_dvol = mats["tot_dvol"].sum(axis=1)
    while len(tot_mkt_dvol) > 25:
        if tot_mkt_dvol.iloc[-21:-1].median() > 0 and tot_mkt_dvol.iloc[-1] < 0.5 * tot_mkt_dvol.iloc[-21:-1].median():
            tot_mkt_dvol = tot_mkt_dvol.iloc[:-1]
            for k in mats:
                mats[k] = mats[k].iloc[:-1]
        else:
            break

    avg_ret, tot_dvol, signed_dvol = mats["avg_ret"], mats["tot_dvol"], mats["signed_dvol"]
    wret_dvol, clv_dvol, up_cnt, n_stocks = mats["wret_dvol"], mats["clv_dvol"], mats["up_cnt"], mats["n_stocks"]
    up_dvol, dn_dvol = mats["up_dvol"], mats["dn_dvol"]

    sec_close = (1.0 + avg_ret).cumprod()
    mkt_dvol = tot_dvol.sum(axis=1).replace(0.0, np.nan)
    dvol_share = tot_dvol.div(mkt_dvol, axis=0)
    dvol_share_252 = dvol_share.rolling(252, min_periods=100).mean()
    med_dvol_252 = tot_dvol.rolling(252, min_periods=100).median().replace(0.0, np.nan)
    daily_breadth = up_cnt / n_stocks.replace(0.0, np.nan)

    raw: dict[str, pd.DataFrame] = {}
    eps = 1e-9
    for w in (21, 63, 126):
        mp = max(10, w // 2)
        sh_w = dvol_share.rolling(w, min_periods=mp).mean()
        raw[f"sec_dvol_share_{w}"] = sh_w
        raw[f"sec_dvol_share_chg_{w}"] = sh_w - dvol_share_252
        dsum = tot_dvol.rolling(w, min_periods=mp).sum() + eps
        raw[f"sec_cmf_{w}"] = clv_dvol.rolling(w, min_periods=mp).sum() / dsum
        raw[f"sec_vwret_{w}"] = wret_dvol.rolling(w, min_periods=mp).sum() / dsum
        raw[f"sec_breadth_{w}"] = daily_breadth.rolling(w, min_periods=mp).mean()
        raw[f"sec_updn_asym_{w}"] = np.log((up_dvol.rolling(w, min_periods=mp).sum() + 1.0) / (dn_dvol.rolling(w, min_periods=mp).sum() + 1.0))
    for w in (5, 21, 63, 126, 252):
        mp = max(3, w // 2)
        dsum = tot_dvol.rolling(w, min_periods=mp).sum() + eps
        raw[f"sec_ntg_{w}"] = signed_dvol.rolling(w, min_periods=mp).sum() / dsum
        raw[f"sec_px_ret_{w}"] = sec_close / sec_close.shift(w) - 1.0
    for w in (21, 63):
        mp = max(10, w // 2)
        raw[f"sec_rel_vol_ratio_{w}"] = (tot_dvol / med_dvol_252).rolling(w, min_periods=mp).mean()
        raw[f"sec_px_vol_{w}"] = avg_ret.rolling(w, min_periods=mp).std() * math.sqrt(252.0)
    raw["sec_px_mom_12_1"] = sec_close.shift(21) / sec_close.shift(252) - 1.0
    for w in (21, 63):
        raw[f"sec_flow_div_{w}"] = _xsec_z(raw[f"sec_ntg_{w}"]) - _xsec_z(raw[f"sec_px_ret_{w}"])

    fnames = [fn for fn, _ in _FEATURE_SPECS if fn in raw]
    z_feats = {fn: _xsec_z(raw[fn]) for fn in fnames}
    return avg_ret.index, sectors, sec_close, z_feats, fnames


def _compute_prod_oos_scores(
    dates: pd.DatetimeIndex,
    sectors: list[str],
    sec_close: pd.DataFrame,
    z_feats: dict[str, pd.DataFrame],
    fnames: list[str],
    horizon_days: int,
) -> pd.DataFrame:
    sample_dates = dates[::5]
    n_s = len(sample_dates)
    n_sec = len(sectors)
    fwd = (sec_close.shift(-(1 + horizon_days)) / sec_close.shift(-1) - 1.0).reindex(sample_dates)
    fwd_ex = fwd.sub(fwd.mean(axis=1), axis=0)
    date_to_pos = {d: i for i, d in enumerate(dates)}
    sample_pos = np.array([date_to_pos[d] for d in sample_dates], dtype=np.int64)
    purge_days = horizon_days + 2
    X_comb = np.nan_to_num(np.stack([z_feats[c].reindex(sample_dates).values for c in fnames], axis=-1), nan=0.0)
    y_mat = fwd_ex.values
    pred = np.full((n_s, n_sec), np.nan, dtype=np.float64)
    for yr in sorted(set(sample_dates.year)):
        if yr < 2003:
            continue
        te_idx = np.where(sample_dates.year == yr)[0]
        if len(te_idx) == 0:
            continue
        first_te_pos = int(sample_pos[te_idx[0]])
        tr_idx = np.where(sample_pos <= first_te_pos - purge_days)[0]
        if len(tr_idx) < 120:
            continue
        y_tr_raw = y_mat[tr_idx].reshape(-1)
        ok_tr = np.isfinite(y_tr_raw)
        if ok_tr.sum() < 200:
            continue
        X_tr = X_comb[tr_idx].reshape(-1, X_comb.shape[-1])[ok_tr]
        X_te = X_comb[te_idx].reshape(-1, X_comb.shape[-1])
        p = 0.5 * _fit_predict_pls2(X_tr, y_tr_raw[ok_tr], X_te) + 0.5 * _fit_predict_ridge(X_tr, y_tr_raw[ok_tr], X_te, 50.0)
        pred[te_idx] = p.reshape(len(te_idx), n_sec)
    ok = np.isfinite(pred).all(axis=1)
    return pd.DataFrame(pred[ok], index=sample_dates[ok], columns=sectors)


def _compute_target_weights(
    score_row: np.ndarray,
    top_k: int,
    long_only: bool,
    sigma_mat: np.ndarray | None,
    disp_scale: float,
    inv_vol: bool,
    beta_neut: bool,
) -> np.ndarray:
    """Compute exact target sector weights for a tranche under Setup 2A rules."""
    n_sec = len(score_row)
    order = np.argsort(score_row)
    long_idx = order[-top_k:]
    short_idx = order[:top_k]

    w = np.zeros(n_sec, dtype=np.float64)
    if sigma_mat is not None and inv_vol:
        vols = np.sqrt(np.maximum(np.diag(sigma_mat), 1e-10))
        wl = 1.0 / vols[long_idx]
        wl /= float(np.sum(wl))
        w[long_idx] = wl
        if not long_only:
            ws = 1.0 / vols[short_idx]
            ws /= float(np.sum(ws))
            w[short_idx] = -ws
    else:
        w[long_idx] = 1.0 / float(top_k)
        if not long_only:
            w[short_idx] = -1.0 / float(top_k)

    # Beta neutralization via bounded long/short leg rescaling (keeps gross ~2.0 like sector_rotation.py)
    if (not long_only) and beta_neut and (sigma_mat is not None):
        w_mkt = np.full(n_sec, 1.0 / n_sec, dtype=np.float64)
        mkt_var = float(w_mkt @ sigma_mat @ w_mkt)
        if mkt_var > 1e-12:
            betas = (sigma_mat @ w_mkt) / mkt_var
            b_l = float(np.dot(w[long_idx], betas[long_idx]))
            b_s = float(np.dot(-w[short_idx], betas[short_idx]))
            if b_l > 0.1 and b_s > 0.1:
                # Target: c_l * b_l == c_s * b_s and c_l + c_s == 2.0
                ratio = float(np.clip(b_s / b_l, 0.75, 1.25))
                c_l = 2.0 * ratio / (1.0 + ratio)
                c_s = 2.0 - c_l
                w[long_idx] *= c_l
                w[short_idx] *= c_s

    return w * float(disp_scale)


def _simulate_tranches_custom(
    scores_df: pd.DataFrame,
    sec_close: pd.DataFrame,
    horizon_days: int,
    rebalance_step: int,
    top_k: int,
    long_only: bool,
    cov_by_date: dict[pd.Timestamp, np.ndarray] | None,
    disp_scale_by_date: dict[pd.Timestamp, float] | None,
    inv_vol: bool,
    beta_neut: bool,
    cost_bps: float = 5.0,
    lag_days: int = 1,
    eval_start: pd.Timestamp = pd.Timestamp("2008-01-02"),
) -> tuple[pd.Series, pd.Series, float]:
    all_dates = sec_close.index
    secs = list(sec_close.columns)
    close_mat = sec_close.values.astype(np.float64)
    ret_mat = np.zeros_like(close_mat)
    ret_mat[1:] = close_mat[1:] / close_mat[:-1] - 1.0
    ret_mat[~np.isfinite(ret_mat)] = 0.0
    bench_ret = ret_mat.mean(axis=1)

    date_to_pos = {d: i for i, d in enumerate(all_dates)}
    sig_dates = scores_df.index.intersection(all_dates)
    sig_dates = sig_dates[sig_dates >= eval_start]
    if len(sig_dates) < 10:
        return pd.Series(dtype=float), pd.Series(dtype=float), 0.0

    start_pos = date_to_pos[sig_dates[0]] + lag_days
    end_pos = min(len(all_dates) - 1, date_to_pos[sig_dates[-1]] + lag_days + horizon_days)

    exec_weights: dict[int, np.ndarray] = {}
    for dt in sig_dates:
        t_exec = date_to_pos[dt] + lag_days
        if t_exec >= len(all_dates) - 1:
            continue
        row = scores_df.loc[dt].values.astype(np.float64)
        if not np.all(np.isfinite(row)):
            continue
        sig_m = cov_by_date.get(dt) if cov_by_date is not None else None
        ds = disp_scale_by_date.get(dt, 1.0) if disp_scale_by_date is not None else 1.0
        exec_weights[t_exec] = _compute_target_weights(row, top_k, long_only, sig_m, ds, inv_vol, beta_neut)

    n_tranches = max(1, round(horizon_days / max(1, rebalance_step)))
    active: list[tuple[int, np.ndarray]] = []
    prev_w = np.zeros(len(secs), dtype=np.float64)

    out_dates: list[pd.Timestamp] = []
    net_rets: list[float] = []
    bench_out: list[float] = []
    turnovers: list[float] = []

    for t in range(start_pos, end_pos + 1):
        if t > start_pos and active:
            port_r = float(np.dot(prev_w, ret_mat[t]))
            new_act = []
            for exp_t, tw in active:
                tr_r = float(np.dot(tw, ret_mat[t]))
                scale = 1.0 + tr_r
                new_act.append((exp_t, (tw * (1.0 + ret_mat[t])) / (scale if scale > 0.05 else 1.0)))
            active = new_act
            pre_w = np.mean([tw for _, tw in active], axis=0)
        else:
            port_r = 0.0
            pre_w = prev_w

        active = [(exp_t, tw) for exp_t, tw in active if exp_t > t]
        if t in exec_weights:
            if len(active) >= n_tranches:
                active = active[-(n_tranches - 1) :] if n_tranches > 1 else []
            active.append((t + horizon_days, exec_weights[t]))

        cur_w = np.mean([tw for _, tw in active], axis=0) if active else np.zeros(len(secs))
        to = float(np.sum(np.abs(cur_w - pre_w)))
        cost = (cost_bps / 10000.0) * to
        prev_w = cur_w

        if t > start_pos and active:
            out_dates.append(all_dates[t])
            net_rets.append(port_r - cost)
            bench_out.append(float(bench_ret[t]))
            turnovers.append(to)

    idx = pd.DatetimeIndex(out_dates)
    return pd.Series(net_rets, index=idx), pd.Series(bench_out, index=idx), float(np.mean(turnovers))


def _causal_disp_scale_map(dates: pd.DatetimeIndex, disp_arr: np.ndarray, window: int = 756, min_periods: int = 126) -> dict[pd.Timestamp, float]:
    """Strictly causal rolling 3Y percentile of dispersion -> 0.50x / 1.00x / 1.35x gross scale."""
    s = pd.Series(disp_arr, index=dates)
    # Causal percentile rank within trailing window (strictly <= t!)
    pct = s.rolling(window, min_periods=min_periods).apply(
        lambda x: float(np.mean(x[:-1] <= x[-1])) if np.isfinite(x[-1]) and np.sum(np.isfinite(x[:-1])) > 10 else np.nan,
        raw=True,
    )
    out: dict[pd.Timestamp, float] = {}
    for dt, p in pct.items():
        if not np.isfinite(p):
            out[dt] = 1.0
        elif p < 0.333:
            out[dt] = 0.50
        elif p < 0.667:
            out[dt] = 1.00
        else:
            out[dt] = 1.35
    return out


def _metrics_row(r: pd.Series, bench: pd.Series, avg_to: float, r_base: pd.Series | None, r_ctrl: pd.Series | None) -> dict[str, float]:
    arr = r.to_numpy(dtype=np.float64)
    b_al = bench.reindex(r.index).fillna(0.0).to_numpy(dtype=np.float64)
    ann_ret = float(np.mean(arr) * 252.0) * 100.0
    ann_vol = float(np.std(arr, ddof=1) * np.sqrt(252.0)) * 100.0
    sharpe = ann_ret / ann_vol if ann_vol > 1e-8 else np.nan
    eq = np.cumprod(1.0 + np.clip(arr, -0.95, 5.0))
    mdd = float(np.min(eq / np.maximum.accumulate(eq) - 1.0)) * 100.0
    calmar = ann_ret / abs(mdd) if abs(mdd) > 1e-6 else np.nan
    b_var = float(np.var(b_al, ddof=1))
    expost_beta = float(np.cov(arr, b_al, ddof=1)[0, 1] / b_var) if b_var > 1e-12 else np.nan
    r20 = r[r.index.year >= 2020]
    sh20 = float(r20.mean() / r20.std(ddof=1) * np.sqrt(252.0)) if len(r20) > 60 and r20.std(ddof=1) > 1e-12 else np.nan
    p_base = np.nan
    if r_base is not None:
        al = pd.concat([r.rename("s"), r_base.rename("b")], axis=1).dropna()
        p_base = stationary_bootstrap_sharpe_diff(al["s"].to_numpy(), al["b"].to_numpy(), block_len=21, n_reps=2000, seed=42)["p_greater"]
    p_ctrl = np.nan
    if r_ctrl is not None:
        al2 = pd.concat([r.rename("s"), r_ctrl.rename("c")], axis=1).dropna()
        p_ctrl = stationary_bootstrap_sharpe_diff(al2["s"].to_numpy(), al2["c"].to_numpy(), block_len=21, n_reps=2000, seed=43)["p_greater"]
    ex = arr - b_al
    lo_ir = float(np.mean(ex) / np.std(ex, ddof=1) * np.sqrt(252.0)) if np.std(ex, ddof=1) > 1e-12 else np.nan
    return {
        "sharpe": sharpe, "ann_ret_pct": ann_ret, "ann_vol_pct": ann_vol, "max_dd_pct": mdd,
        "calmar": calmar, "sharpe_2020p": sh20, "avg_turnover": avg_to,
        "expost_beta": expost_beta, "lo_ir": lo_ir,
        "p_gt_base": p_base, "p_gt_ewma2a": p_ctrl,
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
    K, W, M, L = int(cfg["model"]["K"]), int(cfg["model"]["W"]), int(cfg["model"]["M"]), int(cfg["model"]["L"])
    h = 21

    r_ew = data.sec_log_ret_ew.fillna(0.0).to_numpy(dtype=np.float64)
    Y_ew = data.sec_log_price_ew.fillna(0.0).to_numpy(dtype=np.float64)
    w_spy_proxy = data.sec_dvol_weights.to_numpy(dtype=np.float64)
    N = r_ew.shape[1]

    mf_ew = build_multivariate_features(r_ew, K=K, W=W, M=M)
    W_eval = generate_eval_portfolios(N, n_dirichlet=500, n_rand=500, seed=2026)

    # ---- PART A: Train & Verify Fixed D_t-Rescaled Covariance Kalman-Net (h=21, 2008-2026) ----
    dcc_cache = CACHE_DIR / "multivariate_dcc_oos_bundle.pkl"
    cov_ew94 = ewma_cov_seq(r_ew, lam=0.94)
    cov_ew97 = ewma_cov_seq(r_ew, lam=0.97)
    cov_pca = rolling_pca_cov_seq(r_ew, W=W, K=K)
    cov_lw = ledoit_wolf_cov_seq(r_ew, W=W, refit_every=5)

    start_idx = int(np.searchsorted(dates, pd.Timestamp("2008-01-01")))
    folds_sa = make_expanding_folds(T, start_idx=start_idx, val_bars=252, test_bars=126, h=h)

    if dcc_cache.exists():
        logger.info("Loading cached DCC bundle from %s", dcc_cache)
        with dcc_cache.open("rb") as fh:
            dcc_b = pickle.load(fh)
        oof_dcc = dcc_b["oof_dcc"]
        oof_em_dcc = dcc_b["oof_em_dcc"]
        ev_mask = dcc_b["eval_mask"]
    else:
        _MV_Y, _MV_R, _MV_MF = Y_ew, r_ew, mf_ew
        _MV_W_LIST = np.mean(w_spy_proxy, axis=0, keepdims=True)
        cfg_train = dict(cfg["training"])
        cfg_train.update({"window_len": 160, "burn_in": 24, "stride": 128, "lr": 2.5e-3, "batch_size_multi": 64, "max_epochs": 14, "patience": 3})
        n_workers = min(12, max(2, os.cpu_count() or 4))

        res_em = _run_mv_dcc_suite("M0_EM_KF_DCC", folds_sa, h, L, {}, [], cfg_train, True, T, N, K, n_workers)
        res_dcc = _run_mv_dcc_suite("M4_Full_EW_DCC", folds_sa, h, L, dict(cfg["loss_weights"]["multi"]), [42, 43], cfg_train, False, T, N, K, n_workers, em_cache=res_em["em_cache"])
        oof_em_dcc = res_em["oof"]
        oof_dcc = res_dcc["oof"]
        ev_mask = res_dcc["eval_mask"]
        with dcc_cache.open("wb") as fh:
            pickle.dump({"dates": dates, "sectors": data.sectors, "oof_dcc": oof_dcc, "oof_em_dcc": oof_em_dcc, "eval_mask": ev_mask}, fh, protocol=pickle.HIGHEST_PROTOCOL)

    # Load old unscaled MV bundle for side-by-side DM comparison
    with (CACHE_DIR / "multivariate_oos_bundle.pkl").open("rb") as fh:
        old_mv = pickle.load(fh)
    disp_fwd = compute_multi_dispersion_targets(r_ew, h)["disp_fwd"]
    ew_w = np.full(N, 1.0 / N, dtype=np.float64)

    def _eval_cov(name: str, sig_seq: np.ndarray, disp_seq: np.ndarray | None = None, nu: np.ndarray | None = None, S: np.ndarray | None = None) -> tuple[dict[str, Any], np.ndarray]:
        sig_m = np.where(ev_mask[:, None, None], sig_seq, np.nan)
        ql_m, ql_t = eval_covariance_random_portfolios(sig_m, r_ew, W_eval, h=h)
        idx = np.where(ev_mask)[0]
        ew_rv = np.full(len(idx), np.nan)
        ew_pv = np.full(len(idx), np.nan)
        for j, t in enumerate(idx):
            if np.all(np.isfinite(sig_seq[t])) and t + h < T:
                ew_pv[j] = float(h * (ew_w @ sig_seq[t] @ ew_w))
                rw = r_ew[t + 1 : t + h + 1] @ ew_w
                ew_rv[j] = float(np.sum(rw * rw))
        vm_ew = eval_variance_metrics(ew_rv, ew_pv, h=h)
        mv_lo = backtest_minvar_portfolio(dates, sig_seq, r_ew, ev_mask, rebalance_every=5, cost_bps=5.0, long_only=True)
        disp_r2 = np.nan
        if disp_seq is not None:
            ok_d = ev_mask & np.isfinite(disp_fwd) & np.isfinite(disp_seq) & (disp_fwd > 1e-8) & (disp_seq > 1e-8)
            lt, lp = np.log(disp_fwd[ok_d]), np.log(disp_seq[ok_d])
            disp_r2 = 1.0 - float(np.sum((lt - lp) ** 2)) / max(float(np.sum((lt - np.mean(lt)) ** 2)), 1e-12)
        nis = np.nan
        if nu is not None and S is not None:
            nis = eval_multi_filter_diagnostics(nu[idx], S[idx])["mean_nis"]
        return {
            "model": name, "qlike_1000p": ql_m, "ew_port_qlike": vm_ew["qlike"], "ew_mz_r2_log": vm_ew["mz_r2_log"],
            "disp_r2_log": disp_r2, "mean_nis": nis,
            "minvar_lo_vol_pct": mv_lo["ann_vol"] * 100.0, "minvar_lo_ret_pct": mv_lo["ann_ret"] * 100.0,
            "minvar_lo_sharpe": mv_lo["sharpe"], "minvar_lo_mdd_pct": mv_lo["max_dd"] * 100.0,
        }, ql_t

    row_dcc, ql_dcc = _eval_cov("KalmanNet_Multi_DCC", oof_dcc["Sigma_hat"], oof_dcc["disp_hat"], oof_dcc["nu"], oof_dcc["S"])
    row_em_dcc, ql_em_dcc = _eval_cov("EM_KF_DCC", oof_em_dcc["Sigma_hat"], oof_em_dcc["disp_hat"], oof_em_dcc["nu"], oof_em_dcc["S"])
    row_ew94, ql_ew94 = _eval_cov("EWMA_Cov_94", cov_ew94)
    row_ew97, ql_ew97 = _eval_cov("EWMA_Cov_97", cov_ew97)
    row_pca, ql_pca = _eval_cov("Rolling_PCA_3", cov_pca)
    row_lw, ql_lw = _eval_cov("Ledoit_Wolf", cov_lw)

    # Insert old unscaled summary row directly from prior CSV for clear before/after
    old_df = pd.read_csv(RESULTS_DIR / "multi_covariance_shootout.csv")
    old_row_df = old_df[(old_df["h"] == 21) & (old_df["model"] == "KalmanNet_Multi")].iloc[0]
    row_old = {
        "model": "KalmanNet_Multi_OLD_Flat",
        "qlike_1000p": float(old_row_df["qlike_1000p"]),
        "ew_port_qlike": float(old_row_df["ew_port_qlike"]),
        "ew_mz_r2_log": float(old_row_df["ew_port_mz_r2_log"]),
        "disp_r2_log": float(old_row_df["disp_r2_log"]),
        "mean_nis": float(old_row_df["mean_nis"]),
        "minvar_lo_vol_pct": float(old_row_df["minvar_lo_vol"]) * 100.0,
        "minvar_lo_ret_pct": float(old_row_df["minvar_lo_ret"]) * 100.0,
        "minvar_lo_sharpe": float(old_row_df["minvar_lo_sharpe"]),
        "minvar_lo_mdd_pct": float(old_row_df["minvar_lo_mdd"]) * 100.0,
    }
    cov_rows = []
    for rw, qt in [
        (row_dcc, ql_dcc), (row_old, old_mv["ql_t_h21_kf"]), (row_em_dcc, ql_em_dcc),
        (row_ew94, ql_ew94), (row_ew97, ql_ew97), (row_pca, ql_pca), (row_lw, ql_lw),
    ]:
        dm = diebold_mariano_test(ql_dcc, qt, h=h) if rw["model"] != "KalmanNet_Multi_DCC" else {"dm_stat": 0.0, "p_better": 0.5}
        cov_rows.append(rw | {"dm_dcc_vs_model": dm["dm_stat"], "dm_p_dcc_better": dm["p_better"]})
    cov_cmp_df = pd.DataFrame(cov_rows)
    cov_cmp_df.to_csv(RESULTS_DIR / "step0_cov_fix_comparison.csv", index=False)

    # ---- PART B: Setup 2A Backtest on Exact Production PLS(2)+Ridge(alpha=50) Sector Rotation ----
    db_path = (RESEARCH_DIR / cfg["data"]["db_path"]).resolve()
    p_dates, p_secs, p_close, p_zfeats, p_fnames = _load_prod_sector_features_ro(db_path)
    assert p_secs == data.sectors, f"Sector mismatch: {p_secs} vs {data.sectors}"

    # Build lookup maps keyed by exact timestamp
    cov_kf_map = {dates[t]: oof_dcc["Sigma_hat"][t] for t in np.where(ev_mask)[0] if np.all(np.isfinite(oof_dcc["Sigma_hat"][t]))}
    cov_ew_map = {dates[t]: cov_ew94[t] for t in np.where(ev_mask)[0] if np.all(np.isfinite(cov_ew94[t]))}

    disp_kf_scale = _causal_disp_scale_map(dates, np.where(ev_mask, oof_dcc["disp_hat"], np.nan))
    # Plain causal EWMA cross-sectional dispersion control
    cs_std_raw = np.std(r_ew, axis=1, ddof=1)
    cs_disp_ewma = pd.Series(cs_std_raw, index=dates).ewm(halflife=20, adjust=False).mean().to_numpy(dtype=np.float64)
    disp_ew_scale = _causal_disp_scale_map(dates, np.where(ev_mask, cs_disp_ewma, np.nan))

    bt_rows = []
    lo_rows = []
    eval_start_dt = pd.Timestamp("2008-01-02")

    for h_lbl, h_days in [("1m", 21), ("3m", 63), ("6m", 126), ("1y", 252)]:
        scores_all = _compute_prod_oos_scores(p_dates, p_secs, p_close, p_zfeats, p_fnames, h_days)
        reb_step = 10 if h_days <= 21 else 20
        stride = 2 if reb_step == 10 else 4
        sc_sub = scores_all.iloc[::stride]

        # Run Baseline + 6 Setup 2A variants
        specs = [
            ("Baseline_EW_Top3_Bot3", None, None, False, False),
            ("2A_InvVol_KF", cov_kf_map, None, True, False),
            ("2A_InvVol_BetaNeut_KF", cov_kf_map, None, True, True),
            ("2A_DispScale_KF", None, disp_kf_scale, False, False),
            ("2A_Full_KF", cov_kf_map, disp_kf_scale, True, True),
            ("2A_InvVol_BetaNeut_EWMA94", cov_ew_map, None, True, True),
            ("2A_Full_EWMA94", cov_ew_map, disp_ew_scale, True, True),
        ]
        res_map: dict[str, tuple[pd.Series, pd.Series, float]] = {}
        for sname, cmap, dmap, iv, bn in specs:
            res_map[sname] = _simulate_tranches_custom(
                sc_sub, p_close, h_days, reb_step, 3, False, cmap, dmap, iv, bn, cost_bps=5.0, lag_days=1, eval_start=eval_start_dt
            )
        r_base = res_map["Baseline_EW_Top3_Bot3"][0]
        r_ctrl = res_map["2A_Full_EWMA94"][0]
        for sname, _, _, _, _ in specs:
            rs, bs, to = res_map[sname]
            m = _metrics_row(rs, bs, to, r_base if sname != "Baseline_EW_Top3_Bot3" else None, r_ctrl if sname == "2A_Full_KF" else None)
            bt_rows.append({"horizon": h_lbl, "h_days": h_days, "strategy": sname, **m})

        # Bonus: Long-Only Top-3 comparison
        lo_specs = [
            ("LO_EW_Top3", None, None, False),
            ("LO_InvVol_KF", cov_kf_map, None, True),
            ("LO_InvVol_EWMA94", cov_ew_map, None, True),
            ("LO_InvVol_DispScale_KF", cov_kf_map, disp_kf_scale, True),
        ]
        lo_base = None
        for lname, cmap, dmap, iv in lo_specs:
            rs, bs, to = _simulate_tranches_custom(
                sc_sub, p_close, h_days, reb_step, 3, True, cmap, dmap, iv, False, cost_bps=5.0, lag_days=1, eval_start=eval_start_dt
            )
            if lo_base is None:
                lo_base = rs
            m = _metrics_row(rs, bs, to, lo_base if lname != "LO_EW_Top3" else None, None)
            lo_rows.append({"horizon": h_lbl, "h_days": h_days, "strategy": lname, **m})

    bt_df = pd.DataFrame(bt_rows)
    lo_df = pd.DataFrame(lo_rows)
    bt_df.to_csv(RESULTS_DIR / "step0_2a_backtest.csv", index=False)
    lo_df.to_csv(RESULTS_DIR / "step0_2a_longonly.csv", index=False)

    # Quick diagnostic on diagonal vol calibration (Energy vs Tech vs EWMA)
    t_chk = 6000
    print("\n=== STEP 0 PART A: D_t-RESCALED COVARIANCE FIX (11 Sectors, h=21, 2008-2026) ===")
    print(cov_cmp_df.to_string(index=False))
    print("\nCheck sector ann vols at t=6000:")
    print("  EWMA_94:  ", np.round(np.sqrt(np.diag(cov_ew94[t_chk]) * 252) * 100, 1))
    print("  KF_DCC:   ", np.round(np.sqrt(np.diag(oof_dcc["Sigma_hat"][t_chk]) * 252) * 100, 1))

    print("\n=== STEP 0 PART B: SETUP 2A BACKTEST ON PRODUCTION PLS(2)+Ridge(50) (2008-2026, 5 bps) ===")
    for h_lbl in ("1m", "3m", "6m", "1y"):
        print(f"\n--- Horizon: {h_lbl} ---")
        sub = bt_df[bt_df["horizon"] == h_lbl]
        print(sub[["strategy", "sharpe", "ann_ret_pct", "ann_vol_pct", "max_dd_pct", "sharpe_2020p", "expost_beta", "avg_turnover", "p_gt_base", "p_gt_ewma2a"]].to_string(index=False))

    print("\n=== STEP 0 BONUS: LONG-ONLY TOP-3 COMPARISON (2008-2026, 5 bps) ===")
    print(lo_df[["horizon", "strategy", "lo_ir", "sharpe", "ann_ret_pct", "ann_vol_pct", "max_dd_pct", "p_gt_base"]].to_string(index=False))


if __name__ == "__main__":
    main()
