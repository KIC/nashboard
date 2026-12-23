"""Path B: Fast evaluation of untested covariance & dispersion overlays on production sector rotation.

Reuses cached KalmanNet_Multi_DCC OOS covariance/dispersion forecasts from Step 0
(cache/multivariate_dcc_oos_bundle.pkl) — zero CV fold retraining, read-only on DB.
"""

from __future__ import annotations

import logging
import math
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

# Ensure scripts/ and research package are importable
SCRIPT_DIR = Path(__file__).resolve().parent
RESEARCH_DIR = SCRIPT_DIR.parent
if str(RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(RESEARCH_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from kf_nn import CACHE_DIR, RESULTS_DIR, load_config  # noqa: E402
from kf_nn.baselines import ewma_cov_seq  # noqa: E402
from kf_nn.data import load_research_data  # noqa: E402
from run_step0_cov_fix_and_2a import (  # noqa: E402
    _causal_disp_scale_map,
    _compute_prod_oos_scores,
    _load_prod_sector_features_ro,
    _metrics_row,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("path_b_sector_rotation")


def _causal_disp_pct_map(
    dates: pd.DatetimeIndex,
    disp_arr: np.ndarray,
    window: int = 756,
    min_periods: int = 126,
) -> dict[pd.Timestamp, float]:
    """Strictly causal rolling 3Y percentile rank in [0, 1]."""
    s = pd.Series(disp_arr, index=dates)
    pct = s.rolling(window, min_periods=min_periods).apply(
        lambda x: float(np.mean(x[:-1] <= x[-1]))
        if np.isfinite(x[-1]) and np.sum(np.isfinite(x[:-1])) > 10
        else np.nan,
        raw=True,
    )
    return {dt: float(p) if np.isfinite(p) else np.nan for dt, p in pct.items()}


def _tier_scale_map(
    pct_map: dict[pd.Timestamp, float],
    lo: float,
    mid: float,
    hi: float,
) -> dict[pd.Timestamp, float]:
    out: dict[pd.Timestamp, float] = {}
    for dt, p in pct_map.items():
        if not np.isfinite(p):
            out[dt] = 1.0
        elif p < 0.333:
            out[dt] = lo
        elif p < 0.667:
            out[dt] = mid
        else:
            out[dt] = hi
    return out


def _cap_and_norm_ls(w_raw: np.ndarray, gross_target: float = 2.0, max_abs: float = 0.40) -> np.ndarray:
    """Demean to dollar-neutral, cap |w_i| <= max_abs, and scale to gross leverage = gross_target."""
    w = np.asarray(w_raw, dtype=np.float64).copy()
    w -= np.mean(w)
    gross = float(np.sum(np.abs(w)))
    if gross < 1e-12:
        return np.zeros_like(w)
    w *= gross_target / gross
    # Iterative clip + exact dollar-neutral recenter keeping total gross target close
    for _ in range(8):
        w = np.clip(w, -max_abs, max_abs)
        # Re-balance positive and negative legs independently to gross_target / 2
        pos = w > 0
        neg = w < 0
        sp = float(np.sum(w[pos]))
        sn = float(-np.sum(w[neg]))
        if sp < 1e-12 or sn < 1e-12:
            break
        half = gross_target / 2.0
        w[pos] *= half / sp
        w[neg] *= half / sn
        if np.max(np.abs(w)) <= max_abs + 1e-9:
            break
    return np.clip(w, -max_abs, max_abs)


def _solve_lo_soft_mv(
    s_z: np.ndarray,
    sigma_daily: np.ndarray,
    lam: float = 2.0,
    max_w: float = 0.40,
) -> np.ndarray:
    """Solve max w^T s_z - lam * w^T (Sigma_daily * 252) w s.t. sum(w)=1, 0<=w<=max_w."""
    n = len(s_z)
    sig_ann = 0.5 * (sigma_daily + sigma_daily.T) * 252.0 + 1e-4 * np.eye(n)

    def obj(w: np.ndarray) -> float:
        return float(lam * (w @ sig_ann @ w) - np.dot(w, s_z))

    def grad(w: np.ndarray) -> np.ndarray:
        return 2.0 * lam * (sig_ann @ w) - s_z

    w0 = np.full(n, 1.0 / n, dtype=np.float64)
    bounds = [(0.0, max_w)] * n
    cons = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda _: np.ones(n)}]
    res = minimize(obj, w0, jac=grad, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-10, "maxiter": 80})
    if res.success and np.all(np.isfinite(res.x)):
        w = np.clip(res.x, 0.0, max_w)
        s = float(np.sum(w))
        return w / s if s > 1e-12 else w0
    return w0


def _compute_path_b_weights(
    score_row: np.ndarray,
    mode: str,
    sigma_mat: np.ndarray | None,
    disp_scale: float,
    disp_tilt: float,
    top_k: int = 3,
) -> np.ndarray:
    n_sec = len(score_row)
    order = np.argsort(score_row)
    long_idx = order[-top_k:]
    short_idx = order[:top_k]

    def _ew_ls() -> np.ndarray:
        w = np.zeros(n_sec, dtype=np.float64)
        w[long_idx] = 1.0 / float(top_k)
        w[short_idx] = -1.0 / float(top_k)
        return w

    def _ew_lo() -> np.ndarray:
        w = np.zeros(n_sec, dtype=np.float64)
        w[long_idx] = 1.0 / float(top_k)
        return w

    if mode == "ls_ew":
        return _ew_ls()
    if mode == "ls_disp":
        return _ew_ls() * disp_scale
    if mode == "ls_voltarget":
        w = _ew_ls()
        if sigma_mat is not None:
            pv = math.sqrt(max(float(w @ sigma_mat @ w) * 252.0, 1e-8))
            sc = float(np.clip(0.12 / pv, 0.35, 1.50))
            return w * sc
        return w
    if mode == "ls_voltarget_disp":
        w = _ew_ls()
        if sigma_mat is not None:
            pv = math.sqrt(max(float(w @ sigma_mat @ w) * 252.0, 1e-8))
            sc = float(np.clip((0.12 / pv) * disp_tilt, 0.35, 1.50))
            return w * sc
        return w * disp_tilt
    if mode == "ls_softmv":
        if sigma_mat is None:
            return _ew_ls()
        sd = float(np.std(score_row))
        s_z = (score_row - float(np.mean(score_row))) / sd if sd > 1e-12 else np.zeros_like(score_row)
        sig_reg = 0.5 * (sigma_mat + sigma_mat.T) + 1e-6 * np.eye(n_sec)
        w_raw = np.linalg.solve(sig_reg, s_z)
        return _cap_and_norm_ls(w_raw, gross_target=2.0, max_abs=0.40)

    if mode == "lo_ew":
        return _ew_lo()
    if mode == "lo_disp":
        return _ew_lo() * disp_scale
    if mode == "lo_dispcash":
        return _ew_lo() * disp_scale
    if mode == "lo_voltarget":
        w = _ew_lo()
        if sigma_mat is not None:
            pv = math.sqrt(max(float(w @ sigma_mat @ w) * 252.0, 1e-8))
            sc = float(np.clip(0.18 / pv, 0.35, 1.00))
            return w * sc
        return w
    if mode == "lo_softmv":
        if sigma_mat is None:
            return _ew_lo()
        sd = float(np.std(score_row))
        s_z = (score_row - float(np.mean(score_row))) / sd if sd > 1e-12 else np.zeros_like(score_row)
        return _solve_lo_soft_mv(s_z, sigma_mat, lam=2.0, max_w=0.40)

    raise ValueError(f"Unknown mode: {mode}")


def _simulate_path_b(
    scores_df: pd.DataFrame,
    sec_close: pd.DataFrame,
    horizon_days: int,
    rebalance_step: int,
    mode: str,
    cov_by_date: dict[pd.Timestamp, np.ndarray] | None,
    disp_scale_by_date: dict[pd.Timestamp, float] | None,
    disp_tilt_by_date: dict[pd.Timestamp, float] | None,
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
        dtilt = disp_tilt_by_date.get(dt, 1.0) if disp_tilt_by_date is not None else 1.0
        exec_weights[t_exec] = _compute_path_b_weights(row, mode, sig_m, ds, dtilt, top_k=3)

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


def main() -> None:
    cfg = load_config()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    dcc_cache = CACHE_DIR / "multivariate_dcc_oos_bundle.pkl"
    if not dcc_cache.exists():
        raise FileNotFoundError(f"Missing cached DCC bundle: {dcc_cache}")

    logger.info("Loading cached DCC bundle: %s", dcc_cache)
    with dcc_cache.open("rb") as fh:
        dcc_b = pickle.load(fh)
    dates: pd.DatetimeIndex = dcc_b["dates"]
    oof_dcc: dict[str, np.ndarray] = dcc_b["oof_dcc"]
    ev_mask: np.ndarray = dcc_b["eval_mask"]

    data = load_research_data(use_cache=True, cfg=cfg)
    r_ew = data.sec_log_ret_ew.fillna(0.0).to_numpy(dtype=np.float64)
    cov_ew94 = ewma_cov_seq(r_ew, lam=0.94)

    db_path = (RESEARCH_DIR / cfg["data"]["db_path"]).resolve()
    p_dates, p_secs, p_close, p_zfeats, p_fnames = _load_prod_sector_features_ro(db_path)
    assert p_secs == data.sectors, f"Sector mismatch: {p_secs} vs {data.sectors}"

    # Build lookup maps keyed by exact timestamp
    cov_kf_map = {
        dates[t]: oof_dcc["Sigma_hat"][t]
        for t in np.where(ev_mask)[0]
        if np.all(np.isfinite(oof_dcc["Sigma_hat"][t]))
    }
    cov_ew_map = {
        dates[t]: cov_ew94[t]
        for t in np.where(ev_mask)[0]
        if np.all(np.isfinite(cov_ew94[t]))
    }

    disp_kf_scale = _causal_disp_scale_map(dates, np.where(ev_mask, oof_dcc["disp_hat"], np.nan))
    cs_std_raw = np.std(r_ew, axis=1, ddof=1)
    cs_disp_ewma = pd.Series(cs_std_raw, index=dates).ewm(halflife=20, adjust=False).mean().to_numpy(dtype=np.float64)
    disp_ew_scale = _causal_disp_scale_map(dates, np.where(ev_mask, cs_disp_ewma, np.nan))

    pct_kf = _causal_disp_pct_map(dates, np.where(ev_mask, oof_dcc["disp_hat"], np.nan))
    pct_ew = _causal_disp_pct_map(dates, np.where(ev_mask, cs_disp_ewma, np.nan))
    disp_kf_tilt = _tier_scale_map(pct_kf, 0.75, 1.00, 1.20)
    disp_ew_tilt = _tier_scale_map(pct_ew, 0.75, 1.00, 1.20)
    disp_kf_cash = _tier_scale_map(pct_kf, 0.50, 0.85, 1.00)
    disp_ew_cash = _tier_scale_map(pct_ew, 0.50, 0.85, 1.00)

    eval_start_dt = pd.Timestamp("2008-01-02")
    ls_rows: list[dict[str, Any]] = []
    lo_rows: list[dict[str, Any]] = []

    for h_lbl, h_days in [("1m", 21), ("3m", 63), ("6m", 126), ("1y", 252)]:
        logger.info("Running Path B horizon %s (%dd)...", h_lbl, h_days)
        scores_all = _compute_prod_oos_scores(p_dates, p_secs, p_close, p_zfeats, p_fnames, h_days)
        reb_step = 10 if h_days <= 21 else 20
        stride = 2 if reb_step == 10 else 4
        sc_sub = scores_all.iloc[::stride]

        # Long/Short (LS) strategies
        ls_specs = [
            ("Baseline_EW_Top3_Bot3", "ls_ew", None, None, None, None),
            ("LS_DispScale_KF", "ls_disp", None, disp_kf_scale, None, "LS_DispScale_EWMA"),
            ("LS_DispScale_EWMA", "ls_disp", None, disp_ew_scale, None, None),
            ("LS_VolTarget_KF", "ls_voltarget", cov_kf_map, None, None, "LS_VolTarget_EWMA94"),
            ("LS_VolTarget_EWMA94", "ls_voltarget", cov_ew_map, None, None, None),
            ("LS_VolTarget_Disp_KF", "ls_voltarget_disp", cov_kf_map, None, disp_kf_tilt, "LS_VolTarget_Disp_EWMA94"),
            ("LS_VolTarget_Disp_EWMA94", "ls_voltarget_disp", cov_ew_map, None, disp_ew_tilt, None),
            ("LS_SoftMV_KF", "ls_softmv", cov_kf_map, None, None, "LS_SoftMV_EWMA94"),
            ("LS_SoftMV_EWMA94", "ls_softmv", cov_ew_map, None, None, None),
        ]
        ls_res = {
            sname: _simulate_path_b(sc_sub, p_close, h_days, reb_step, mode, cmap, dmap, tmap, cost_bps=5.0, lag_days=1, eval_start=eval_start_dt)
            for sname, mode, cmap, dmap, tmap, _ in ls_specs
        }
        r_base = ls_res["Baseline_EW_Top3_Bot3"][0]
        for sname, _, _, _, _, ctrl_name in ls_specs:
            rs, bs, to = ls_res[sname]
            r_ctrl = ls_res[ctrl_name][0] if ctrl_name is not None else None
            m = _metrics_row(rs, bs, to, r_base if sname != "Baseline_EW_Top3_Bot3" else None, r_ctrl)
            m["p_gt_ewma"] = m.pop("p_gt_ewma2a")
            ls_rows.append({"horizon": h_lbl, "h_days": h_days, "strategy": sname, **m})

        # Long-Only (LO) strategies
        lo_specs = [
            ("LO_EW_Top3", "lo_ew", None, None, None, None),
            ("LO_DispScale_KF", "lo_disp", None, disp_kf_scale, None, "LO_DispScale_EWMA"),
            ("LO_DispScale_EWMA", "lo_disp", None, disp_ew_scale, None, None),
            ("LO_DispCash_KF", "lo_dispcash", None, disp_kf_cash, None, "LO_DispCash_EWMA"),
            ("LO_DispCash_EWMA", "lo_dispcash", None, disp_ew_cash, None, None),
            ("LO_VolTarget_KF", "lo_voltarget", cov_kf_map, None, None, "LO_VolTarget_EWMA94"),
            ("LO_VolTarget_EWMA94", "lo_voltarget", cov_ew_map, None, None, None),
            ("LO_SoftMV_KF", "lo_softmv", cov_kf_map, None, None, "LO_SoftMV_EWMA94"),
            ("LO_SoftMV_EWMA94", "lo_softmv", cov_ew_map, None, None, None),
        ]
        lo_res = {
            sname: _simulate_path_b(sc_sub, p_close, h_days, reb_step, mode, cmap, dmap, tmap, cost_bps=5.0, lag_days=1, eval_start=eval_start_dt)
            for sname, mode, cmap, dmap, tmap, _ in lo_specs
        }
        r_lo_base = lo_res["LO_EW_Top3"][0]
        for sname, _, _, _, _, ctrl_name in lo_specs:
            rs, bs, to = lo_res[sname]
            r_ctrl = lo_res[ctrl_name][0] if ctrl_name is not None else None
            m = _metrics_row(rs, bs, to, r_lo_base if sname != "LO_EW_Top3" else None, r_ctrl)
            m["p_gt_ewma"] = m.pop("p_gt_ewma2a")
            lo_rows.append({"horizon": h_lbl, "h_days": h_days, "strategy": sname, **m})

    ls_df = pd.DataFrame(ls_rows)
    lo_df = pd.DataFrame(lo_rows)
    ls_df.to_csv(RESULTS_DIR / "path_b_ls_backtest.csv", index=False)
    lo_df.to_csv(RESULTS_DIR / "path_b_lo_backtest.csv", index=False)

    cols = ["strategy", "sharpe", "ann_ret_pct", "ann_vol_pct", "max_dd_pct", "calmar", "sharpe_2020p", "expost_beta", "lo_ir", "p_gt_base", "p_gt_ewma"]
    print("\n=== PATH B: LONG/SHORT (LS) OVERLAYS ON PRODUCTION PLS(2)+Ridge(50) (2008-2026, 5 bps) ===")
    for h_lbl in ("1m", "3m", "6m", "1y"):
        print(f"\n--- LS Horizon: {h_lbl} ---")
        print(ls_df[ls_df["horizon"] == h_lbl][cols].to_string(index=False))

    print("\n=== PATH B: LONG-ONLY (LO) OVERLAYS ON PRODUCTION PLS(2)+Ridge(50) (2008-2026, 5 bps) ===")
    for h_lbl in ("1m", "3m", "6m", "1y"):
        print(f"\n--- LO Horizon: {h_lbl} ---")
        print(lo_df[lo_df["horizon"] == h_lbl][cols].to_string(index=False))


if __name__ == "__main__":
    main()
