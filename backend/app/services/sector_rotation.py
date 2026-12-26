"""Track B GICS Sector Rotation Predictor using drift-free flow & price signals."""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from app.config import Settings, load_sp500_config
from app.db import get_conn
from app.models import (
    SectorRotationBacktestPoint,
    SectorRotationDriver,
    SectorRotationItem,
    SectorRotationValidationStats,
    Sp500SectorRotationResponse,
    Sp500SyncStatus,
)
from app.services.http_cache import (
    BoundedPayloadCache,
    CachedJsonPayload,
    encode_json_payload,
)
from app.services.kalman_sector_risk import (
    clear_kalman_sector_risk_cache,
    compute_sector_kalman_risk,
    load_multi_dcc_oos_diag,
)
from app.services.market_store import load_recent_market_bars
from app.services.perm_entropy import (
    PE_RANK_MIN_PERIODS,
    PE_WINDOW,
    compute_pe50_regime,
)
from app.services.sp500 import _sync_data_version, get_sp500_sync_status

_PE50_MIN_BARS = PE_WINDOW + PE_RANK_MIN_PERIODS - 1

logger = logging.getLogger("nashboard.sector_rotation")

SECTOR_ROTATION_HORIZONS: dict[str, int] = {
    "1m": 21,
    "3m": 63,
    "6m": 126,
    "1y": 252,
}

_PANEL_CACHE_LOCK = threading.Lock()
_SECTOR_PANEL_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_SECTOR_PANEL_CACHE_MAX = 4
_SECTOR_ROTATION_HTTP_CACHE = BoundedPayloadCache(max_size=32)

_FEATURE_SPECS: dict[str, tuple[str, Literal["flow", "price"]]] = {
    "sec_dvol_share_21": ("21d $ Flow Share", "flow"),
    "sec_dvol_share_63": ("63d $ Flow Share", "flow"),
    "sec_dvol_share_126": ("126d $ Flow Share", "flow"),
    "sec_dvol_share_chg_21": ("21d $ Share Shift", "flow"),
    "sec_dvol_share_chg_63": ("63d $ Share Shift", "flow"),
    "sec_dvol_share_chg_126": ("126d $ Share Shift", "flow"),
    "sec_ntg_5": ("5d Net/Gross Flow", "flow"),
    "sec_ntg_21": ("21d Net/Gross Flow", "flow"),
    "sec_ntg_63": ("63d Net/Gross Flow", "flow"),
    "sec_ntg_126": ("126d Net/Gross Flow", "flow"),
    "sec_ntg_252": ("252d Net/Gross Flow", "flow"),
    "sec_cmf_21": ("21d Chaikin MF", "flow"),
    "sec_cmf_63": ("63d Chaikin MF", "flow"),
    "sec_cmf_126": ("126d Chaikin MF", "flow"),
    "sec_vwret_21": ("21d Vol-Wtd Ret", "flow"),
    "sec_vwret_63": ("63d Vol-Wtd Ret", "flow"),
    "sec_vwret_126": ("126d Vol-Wtd Ret", "flow"),
    "sec_breadth_21": ("21d Flow Breadth", "flow"),
    "sec_breadth_63": ("63d Flow Breadth", "flow"),
    "sec_breadth_126": ("126d Flow Breadth", "flow"),
    "sec_updn_asym_21": ("21d Up/Dn Vol Asym", "flow"),
    "sec_updn_asym_63": ("63d Up/Dn Vol Asym", "flow"),
    "sec_updn_asym_126": ("126d Up/Dn Vol Asym", "flow"),
    "sec_rel_vol_ratio_21": ("21d Vol Surge", "flow"),
    "sec_rel_vol_ratio_63": ("63d Vol Surge", "flow"),
    "sec_flow_div_21": ("21d Flow/Px Div", "flow"),
    "sec_flow_div_63": ("63d Flow/Px Div", "flow"),
    "sec_px_ret_5": ("5d Sector Return", "price"),
    "sec_px_ret_21": ("21d Sector Return", "price"),
    "sec_px_ret_63": ("63d Sector Return", "price"),
    "sec_px_ret_126": ("126d Sector Return", "price"),
    "sec_px_ret_252": ("252d Sector Return", "price"),
    "sec_px_mom_12_1": ("12-1M Momentum", "price"),
    "sec_px_vol_21": ("21d Realized Vol", "price"),
    "sec_px_vol_63": ("63d Realized Vol", "price"),
}


def clear_sector_rotation_caches() -> None:
    """Clear cached SQLite sector primitive panels and serialized HTTP payloads."""
    with _PANEL_CACHE_LOCK:
        _SECTOR_PANEL_CACHE.clear()
    _SECTOR_ROTATION_HTTP_CACHE.clear()
    clear_kalman_sector_risk_cache()


def normalize_rotation_horizon(horizon: str | None) -> tuple[str, int]:
    """Normalize sector rotation horizon string to canonical key and trading days."""
    norm = (horizon or "3m").strip().lower()
    aliases = {"3mo": "3m", "6mo": "6m", "1mo": "1m", "1yr": "1y"}
    norm = aliases.get(norm, norm)
    if norm in SECTOR_ROTATION_HORIZONS:
        return norm, SECTOR_ROTATION_HORIZONS[norm]
    return "3m", SECTOR_ROTATION_HORIZONS["3m"]


def _fit_predict_ridge(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    alpha: float = 50.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Pure-NumPy centered Ridge regression returning (preds, beta, mu_x, mu_y)."""
    X1 = np.asarray(X_tr, dtype=np.float64)
    y1 = np.asarray(y_tr, dtype=np.float64)
    mu_x = X1.mean(axis=0)
    mu_y = float(y1.mean())
    Xc = X1 - mu_x
    yc = y1 - mu_y
    n_f = X1.shape[1]
    beta = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(n_f, dtype=np.float64), Xc.T @ yc)
    preds = (np.asarray(X_te, dtype=np.float64) - mu_x) @ beta + mu_y
    return preds, beta, mu_x, mu_y


def _fit_predict_pls2(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    n_components: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Pure-NumPy NIPALS PLS regression returning (preds, beta, mu_x, mu_y)."""
    X1 = np.asarray(X_tr, dtype=np.float64)
    y1 = np.asarray(y_tr, dtype=np.float64)
    mu_x = X1.mean(axis=0)
    mu_y = float(y1.mean())
    Xk = (X1 - mu_x).copy()
    yk = (y1 - mu_y).copy()
    n_f = X1.shape[1]
    k_eff = max(1, min(n_components, n_f, X1.shape[0] - 1))

    W = np.zeros((n_f, k_eff), dtype=np.float64)
    P = np.zeros((n_f, k_eff), dtype=np.float64)
    c_vec = np.zeros(k_eff, dtype=np.float64)

    actual_k = 0
    for k in range(k_eff):
        w = Xk.T @ yk
        w_norm = float(np.linalg.norm(w))
        if w_norm < 1e-12:
            break
        w /= w_norm
        t = Xk @ w
        t_dot = float(t @ t)
        if t_dot < 1e-12:
            break
        p = (Xk.T @ t) / t_dot
        c = float(yk @ t) / t_dot

        W[:, k] = w
        P[:, k] = p
        c_vec[k] = c
        Xk -= np.outer(t, p)
        yk -= c * t
        actual_k += 1

    if actual_k == 0:
        beta = np.zeros(n_f, dtype=np.float64)
    else:
        W_a = W[:, :actual_k]
        P_a = P[:, :actual_k]
        c_a = c_vec[:actual_k]
        ptw = P_a.T @ W_a
        beta = W_a @ np.linalg.solve(ptw + 1e-12 * np.eye(actual_k), c_a)

    preds = (np.asarray(X_te, dtype=np.float64) - mu_x) @ beta + mu_y
    return preds, beta, mu_x, mu_y


def _fit_predict_ensemble(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """50/50 blend of PLS(2) and Ridge(alpha=50) returning (preds, beta_ens, mu_x, mu_y)."""
    p_pls, b_pls, mu_x, mu_y = _fit_predict_pls2(X_tr, y_tr, X_te, n_components=2)
    p_rdg, b_rdg, _, _ = _fit_predict_ridge(X_tr, y_tr, X_te, alpha=50.0)
    preds = 0.5 * p_pls + 0.5 * p_rdg
    beta_ens = 0.5 * b_pls + 0.5 * b_rdg
    return preds, beta_ens, mu_x, mu_y


def _load_daily_sector_primitives(db_path: Path) -> tuple[dict[str, Any], str | None]:
    """Aggregate per-(sector, day) primitives in SQLite and strip partial trailing bars."""
    sql = """
        WITH ordered_bars AS (
            SELECT
                b.symbol,
                b.bar_date,
                b.high,
                b.low,
                b.close,
                b.volume,
                LAG(b.close) OVER (PARTITION BY b.symbol ORDER BY b.bar_date) AS prev_close,
                c.sector
            FROM sp500_daily_bars b
            JOIN sp500_constituents c ON c.symbol = b.symbol
            WHERE c.is_active = 1 AND b.close > 0
        ),
        per_stock AS (
            SELECT
                sector,
                bar_date,
                CASE WHEN prev_close IS NOT NULL AND prev_close > 0
                     THEN (close - prev_close) / prev_close ELSE 0.0 END AS ret,
                CASE WHEN prev_close IS NOT NULL AND prev_close > 0 AND close > prev_close THEN 1
                     WHEN prev_close IS NOT NULL AND prev_close > 0 AND close < prev_close THEN -1
                     ELSE 0 END AS sign,
                close * MAX(0.0, volume) AS dvol,
                CASE WHEN high > low THEN ((2.0 * close - high - low) / (high - low)) ELSE 0.0 END AS clv
            FROM ordered_bars
        )
        SELECT
            sector,
            bar_date,
            COUNT(*) AS n_stocks,
            AVG(ret) AS avg_ret,
            SUM(dvol) AS tot_dvol,
            SUM(sign * dvol) AS signed_dvol,
            SUM(dvol * ret) AS wret_dvol,
            SUM(clv * dvol) AS clv_dvol,
            SUM(CASE WHEN sign > 0 THEN 1 ELSE 0 END) AS up_cnt,
            SUM(CASE WHEN sign > 0 THEN dvol ELSE 0.0 END) AS up_dvol,
            SUM(CASE WHEN sign < 0 THEN dvol ELSE 0.0 END) AS dn_dvol
        FROM per_stock
        GROUP BY sector, bar_date
        ORDER BY bar_date ASC, sector ASC
    """
    with get_conn(db_path) as conn:
        rows = conn.execute(sql).fetchall()

    if not rows:
        return {}, None

    df = pd.DataFrame([dict(r) for r in rows])
    df["bar_date"] = pd.to_datetime(df["bar_date"])
    sectors = sorted(df["sector"].unique().tolist())

    def _piv(col: str) -> pd.DataFrame:
        return df.pivot(index="bar_date", columns="sector", values=col).reindex(columns=sectors).astype(np.float64)

    mats = {
        "n_stocks": _piv("n_stocks").fillna(0.0),
        "avg_ret": _piv("avg_ret").fillna(0.0),
        "tot_dvol": _piv("tot_dvol").fillna(0.0),
        "signed_dvol": _piv("signed_dvol").fillna(0.0),
        "wret_dvol": _piv("wret_dvol").fillna(0.0),
        "clv_dvol": _piv("clv_dvol").fillna(0.0),
        "up_cnt": _piv("up_cnt").fillna(0.0),
        "up_dvol": _piv("up_dvol").fillna(0.0),
        "dn_dvol": _piv("dn_dvol").fillna(0.0),
    }

    # Drop partial trailing intraday bar(s) (< 50% of trailing 20d median total dollar volume)
    tot_mkt_dvol = mats["tot_dvol"].sum(axis=1)
    excluded_partial_date: str | None = None
    while len(tot_mkt_dvol) > 25:
        med20 = float(tot_mkt_dvol.iloc[-21:-1].median())
        last_val = float(tot_mkt_dvol.iloc[-1])
        if med20 > 0 and last_val < 0.5 * med20:
            bad_dt = tot_mkt_dvol.index[-1].strftime("%Y-%m-%d")
            if excluded_partial_date is None:
                excluded_partial_date = bad_dt
            logger.info(
                "Sector rotation excluding partial trailing bar %s (dvol=%.2e vs med20=%.2e)",
                bad_dt,
                last_val,
                med20,
            )
            tot_mkt_dvol = tot_mkt_dvol.iloc[:-1]
            for k in mats:
                mats[k] = mats[k].iloc[:-1]
        else:
            break

    mats["sectors"] = sectors
    mats["dates"] = mats["avg_ret"].index
    return mats, excluded_partial_date


@dataclass
class _SectorFeatureBundle:
    dates: pd.DatetimeIndex
    sectors: list[str]
    sec_close: pd.DataFrame
    raw_feats: dict[str, pd.DataFrame]
    z_feats: dict[str, pd.DataFrame]
    feature_names: list[str]
    flow_names: list[str]
    price_names: list[str]
    n_stocks_latest: dict[str, int]


def _xsec_z(df: pd.DataFrame) -> pd.DataFrame:
    mu = df.mean(axis=1)
    sd = df.std(axis=1).replace(0.0, np.nan)
    return df.sub(mu, axis=0).div(sd, axis=0).clip(-3.0, 3.0)


def _build_sector_feature_bundle(mats: dict[str, Any]) -> _SectorFeatureBundle:
    """Compute strictly S_T-free sector flow and price features across all dates."""
    avg_ret: pd.DataFrame = mats["avg_ret"]
    tot_dvol: pd.DataFrame = mats["tot_dvol"]
    signed_dvol: pd.DataFrame = mats["signed_dvol"]
    wret_dvol: pd.DataFrame = mats["wret_dvol"]
    clv_dvol: pd.DataFrame = mats["clv_dvol"]
    up_cnt: pd.DataFrame = mats["up_cnt"]
    n_stocks: pd.DataFrame = mats["n_stocks"]
    up_dvol: pd.DataFrame = mats["up_dvol"]
    dn_dvol: pd.DataFrame = mats["dn_dvol"]

    sec_close = (1.0 + avg_ret).cumprod()
    mkt_dvol = tot_dvol.sum(axis=1).replace(0.0, np.nan)
    dvol_share = tot_dvol.div(mkt_dvol, axis=0)
    dvol_share_252 = dvol_share.rolling(252, min_periods=100).mean()
    med_dvol_252 = tot_dvol.rolling(252, min_periods=100).median().replace(0.0, np.nan)
    daily_breadth = up_cnt / n_stocks.replace(0.0, np.nan)

    raw_feats: dict[str, pd.DataFrame] = {}
    eps = 1e-9

    for w in (21, 63, 126):
        mp = max(10, w // 2)
        sh_w = dvol_share.rolling(w, min_periods=mp).mean()
        raw_feats[f"sec_dvol_share_{w}"] = sh_w
        raw_feats[f"sec_dvol_share_chg_{w}"] = sh_w - dvol_share_252

        dvol_sum = tot_dvol.rolling(w, min_periods=mp).sum() + eps
        raw_feats[f"sec_cmf_{w}"] = clv_dvol.rolling(w, min_periods=mp).sum() / dvol_sum
        raw_feats[f"sec_vwret_{w}"] = wret_dvol.rolling(w, min_periods=mp).sum() / dvol_sum
        raw_feats[f"sec_breadth_{w}"] = daily_breadth.rolling(w, min_periods=mp).mean()

        up_s = up_dvol.rolling(w, min_periods=mp).sum()
        dn_s = dn_dvol.rolling(w, min_periods=mp).sum()
        raw_feats[f"sec_updn_asym_{w}"] = np.log((up_s + 1.0) / (dn_s + 1.0))

    for w in (5, 21, 63, 126, 252):
        mp = max(3, w // 2)
        dvol_sum = tot_dvol.rolling(w, min_periods=mp).sum() + eps
        raw_feats[f"sec_ntg_{w}"] = signed_dvol.rolling(w, min_periods=mp).sum() / dvol_sum
        raw_feats[f"sec_px_ret_{w}"] = sec_close / sec_close.shift(w) - 1.0

    for w in (21, 63):
        mp = max(10, w // 2)
        raw_feats[f"sec_rel_vol_ratio_{w}"] = (tot_dvol / med_dvol_252).rolling(w, min_periods=mp).mean()
        raw_feats[f"sec_px_vol_{w}"] = avg_ret.rolling(w, min_periods=mp).std() * math.sqrt(252.0)

    raw_feats["sec_px_mom_12_1"] = sec_close.shift(21) / sec_close.shift(252) - 1.0

    for w in (21, 63):
        raw_feats[f"sec_flow_div_{w}"] = _xsec_z(raw_feats[f"sec_ntg_{w}"]) - _xsec_z(raw_feats[f"sec_px_ret_{w}"])

    feature_names = [fn for fn in _FEATURE_SPECS if fn in raw_feats]
    flow_names = [fn for fn in feature_names if _FEATURE_SPECS[fn][1] == "flow"]
    price_names = [fn for fn in feature_names if _FEATURE_SPECS[fn][1] == "price"]
    z_feats = {fn: _xsec_z(raw_feats[fn]) for fn in feature_names}

    last_counts = n_stocks.iloc[-1].to_dict()
    return _SectorFeatureBundle(
        dates=mats["dates"],
        sectors=mats["sectors"],
        sec_close=sec_close,
        raw_feats=raw_feats,
        z_feats=z_feats,
        feature_names=feature_names,
        flow_names=flow_names,
        price_names=price_names,
        n_stocks_latest={str(k): int(v) for k, v in last_counts.items()},
    )


def _spearman_corr_1d(a: np.ndarray, b: np.ndarray) -> float:
    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 4:
        return np.nan
    ra = pd.Series(a[valid]).rank().values
    rb = pd.Series(b[valid]).rank().values
    rac = ra - ra.mean()
    rbc = rb - rb.mean()
    den = float(np.sqrt(np.dot(rac, rac) * np.dot(rbc, rbc)))
    return float(np.dot(rac, rbc) / den) if den > 1e-12 else np.nan


def _hac_tstat(vals: np.ndarray, max_lag: int) -> float:
    arr = vals[np.isfinite(vals)]
    n = len(arr)
    if n < 5:
        return 0.0
    mu = float(np.mean(arr))
    res = arr - mu
    lag = max(0, min(max_lag, n - 2))
    lrv = float(np.dot(res, res)) / n
    for k in range(1, lag + 1):
        w = 1.0 - k / (lag + 1.0)
        lrv += 2.0 * w * (float(np.dot(res[k:], res[:-k])) / n)
    se = math.sqrt(max(lrv, 1e-18) / n)
    return float(mu / se) if se > 1e-12 else 0.0


def _simulate_sector_tranches(
    scores_df: pd.DataFrame,
    sec_close: pd.DataFrame,
    horizon_days: int,
    rebalance_step: int,
    top_k: int,
    long_only: bool = False,
    cost_bps: float = 5.0,
    lag_days: int = 1,
    vol_by_date: dict[pd.Timestamp, np.ndarray] | None = None,
    vol_sectors: list[str] | None = None,
    disp_scale_by_date: dict[pd.Timestamp, float] | None = None,
    eval_start: pd.Timestamp | None = None,
) -> tuple[pd.Series, pd.Series]:
    """Simulate overlapping-tranche Top-K vs Bottom-K (or Long-Only) sector ETF returns."""
    secs = list(scores_df.columns)
    close_mat = sec_close[secs].values.astype(np.float64)
    all_dates = sec_close.index
    ret_mat = np.zeros_like(close_mat)
    ret_mat[1:] = close_mat[1:] / close_mat[:-1] - 1.0
    ret_mat[~np.isfinite(ret_mat)] = 0.0
    bench_ret = ret_mat.mean(axis=1)

    date_to_pos = {d: i for i, d in enumerate(all_dates)}
    sig_dates = scores_df.index.intersection(all_dates)
    if eval_start is not None:
        sig_dates = sig_dates[sig_dates >= eval_start]
    if len(sig_dates) < 2:
        return pd.Series(dtype=float), pd.Series(dtype=float)

    vol_col_idx: list[int] | None = None
    if vol_by_date is not None and vol_sectors is not None:
        vmap = {s: i for i, s in enumerate(vol_sectors)}
        if all(s in vmap for s in secs):
            vol_col_idx = [vmap[s] for s in secs]

    start_pos = date_to_pos[sig_dates[0]] + lag_days
    end_pos = min(len(all_dates) - 1, date_to_pos[sig_dates[-1]] + lag_days + horizon_days)
    k_eff = max(1, min(top_k, len(secs) // 2))

    exec_weights: dict[int, np.ndarray] = {}
    for dt in sig_dates:
        t_exec = date_to_pos[dt] + lag_days
        if t_exec >= len(all_dates) - 1:
            continue
        row = scores_df.loc[dt].values.astype(np.float64)
        valid = np.isfinite(row)
        if valid.sum() < 2 * k_eff:
            continue
        valid_order = [idx for idx in np.argsort(np.where(valid, row, np.nan)) if valid[idx]]
        long_idx = valid_order[-k_eff:]
        short_idx = valid_order[:k_eff]
        w = np.zeros(len(secs), dtype=np.float64)
        if vol_col_idx is not None and dt in vol_by_date:
            v_raw = vol_by_date[dt][vol_col_idx]
            inv_l = 1.0 / np.maximum(v_raw[long_idx], 1e-8)
            w[long_idx] = inv_l / float(np.sum(inv_l))
            if not long_only:
                inv_s = 1.0 / np.maximum(v_raw[short_idx], 1e-8)
                w[short_idx] = -(inv_s / float(np.sum(inv_s)))
        else:
            w[long_idx] = 1.0 / k_eff
            if not long_only:
                w[short_idx] = -1.0 / k_eff
        if disp_scale_by_date is not None:
            w *= disp_scale_by_date.get(dt, 1.0)
        exec_weights[t_exec] = w

    n_tranches = max(1, round(horizon_days / max(1, rebalance_step)))
    active: list[tuple[int, np.ndarray]] = []
    prev_w = np.zeros(len(secs), dtype=np.float64)

    out_dates: list[pd.Timestamp] = []
    net_rets: list[float] = []
    bench_out: list[float] = []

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
        turnover = float(np.sum(np.abs(cur_w - pre_w)))
        cost = (cost_bps / 10000.0) * turnover
        prev_w = cur_w

        if t > start_pos and active:
            out_dates.append(all_dates[t])
            net_rets.append(port_r - cost)
            bench_out.append(float(bench_ret[t]))

    idx = pd.DatetimeIndex(out_dates)
    return pd.Series(net_rets, index=idx), pd.Series(bench_out, index=idx)


def _compute_sharpe_ann_maxdd(r: pd.Series) -> tuple[float, float, float]:
    if len(r) < 20:
        return 0.0, 0.0, 0.0
    arr = r.values
    sd = float(np.std(arr, ddof=1))
    sharpe = float((np.mean(arr) / sd) * math.sqrt(252.0)) if sd > 1e-12 else 0.0
    ann_ret = float((np.prod(1.0 + np.clip(arr, -0.95, 5.0)) ** (252.0 / len(arr))) - 1.0) * 100.0
    eq = np.cumprod(1.0 + np.clip(arr, -0.95, 5.0))
    max_dd = float(np.min(eq / np.maximum.accumulate(eq) - 1.0)) * 100.0
    return sharpe, ann_ret, max_dd


def _compute_sortino(r: pd.Series) -> float:
    """Annualized Sortino ratio using MAR=0 semi-deviation."""
    if len(r) < 20:
        return 0.0
    arr = r.to_numpy(dtype=np.float64)
    downside = np.minimum(arr, 0.0)
    down_dev = math.sqrt(float(np.mean(downside * downside)))
    return float((np.mean(arr) / down_dev) * math.sqrt(252.0)) if down_dev > 1e-12 else 0.0


def _run_purged_oos_validation(
    bundle: _SectorFeatureBundle,
    horizon_days: int,
) -> tuple[
    SectorRotationValidationStats | None,
    list[SectorRotationBacktestPoint],
    SectorRotationValidationStats | None,
    list[SectorRotationBacktestPoint],
]:
    """Run purged expanding-window walk-forward OOS validation (EW + optional InvVol+DispScale)."""
    sample_dates = bundle.dates[::5]
    n_s = len(sample_dates)
    if n_s < 80 or len(bundle.sectors) < 6:
        return None, [], None, []

    fwd = (bundle.sec_close.shift(-(1 + horizon_days)) / bundle.sec_close.shift(-1) - 1.0).reindex(sample_dates)
    fwd_ex = fwd.sub(fwd.mean(axis=1), axis=0)

    # Determine first OOS year: 2003 on full 30y history, or after >=60 weekly dates on shorter DBs
    years = sorted(set(sample_dates.year))
    date_to_pos = {d: i for i, d in enumerate(bundle.dates)}
    sample_pos = np.array([date_to_pos[d] for d in sample_dates], dtype=np.int64)
    purge_days = horizon_days + 2

    def _build_stack(cols: list[str]) -> np.ndarray:
        return np.nan_to_num(
            np.stack([bundle.z_feats[c].reindex(sample_dates).values for c in cols], axis=-1),
            nan=0.0,
        )

    X_comb = _build_stack(bundle.feature_names)
    X_flow = _build_stack(bundle.flow_names)
    X_price = _build_stack(bundle.price_names)
    y_mat = fwd_ex.values

    # Require enough warmup rows for 252d features (~52 weekly points) before starting OOS
    min_train_weeks = 120 if n_s >= 400 else max(45, n_s // 2)
    n_sec = len(bundle.sectors)
    pred_comb = np.full((n_s, n_sec), np.nan, dtype=np.float64)
    pred_flow = np.full((n_s, n_sec), np.nan, dtype=np.float64)
    pred_price = np.full((n_s, n_sec), np.nan, dtype=np.float64)

    for yr in years:
        if n_s >= 400 and yr < 2003:
            continue
        te_idx = np.where(sample_dates.year == yr)[0]
        if len(te_idx) == 0:
            continue
        first_te_pos = int(sample_pos[te_idx[0]])
        tr_idx = np.where(sample_pos <= first_te_pos - purge_days)[0]
        if len(tr_idx) < min_train_weeks:
            continue

        y_tr_raw = y_mat[tr_idx].reshape(-1)
        ok_tr = np.isfinite(y_tr_raw)
        if ok_tr.sum() < 200:
            continue
        y_tr = y_tr_raw[ok_tr]

        for X_s, out_mat in [(X_comb, pred_comb), (X_flow, pred_flow), (X_price, pred_price)]:
            X_tr = X_s[tr_idx].reshape(-1, X_s.shape[-1])[ok_tr]
            X_te = X_s[te_idx].reshape(-1, X_s.shape[-1])
            p, _, _, _ = _fit_predict_ensemble(X_tr, y_tr, X_te)
            out_mat[te_idx] = p.reshape(len(te_idx), n_sec)

    valid_oos_mask = np.isfinite(pred_comb).all(axis=1)
    if valid_oos_mask.sum() < 20:
        return None, [], None, []

    oos_dates = sample_dates[valid_oos_mask]
    pdf_comb = pd.DataFrame(pred_comb[valid_oos_mask], index=oos_dates, columns=bundle.sectors)
    pdf_flow = pd.DataFrame(pred_flow[valid_oos_mask], index=oos_dates, columns=bundle.sectors)
    pdf_price = pd.DataFrame(pred_price[valid_oos_mask], index=oos_dates, columns=bundle.sectors)

    # Cross-sectional OOS Rank IC
    ics = []
    fwd_oos = fwd.loc[oos_dates]
    for dt in oos_dates:
        ic_val = _spearman_corr_1d(pdf_comb.loc[dt].values, fwd_oos.loc[dt].values)
        if np.isfinite(ic_val):
            ics.append(ic_val)
    ic_arr = np.array(ics, dtype=np.float64)
    mean_ic = float(np.mean(ic_arr)) if len(ic_arr) > 0 else 0.0
    ic_t = _hac_tstat(ic_arr, max_lag=max(1, math.ceil(horizon_days / 5)))

    # Tranche backtests (5 bps ETF cost, 1d lag, 20d step [10d for 1m])
    reb_step = 10 if horizon_days <= 21 else 20
    stride = 2 if reb_step == 10 else 4
    top_k = min(3, max(1, n_sec // 3))

    r_ls, r_bench = _simulate_sector_tranches(
        pdf_comb.iloc[::stride], bundle.sec_close, horizon_days, reb_step, top_k, long_only=False, cost_bps=5.0
    )
    r_lo, _ = _simulate_sector_tranches(
        pdf_comb.iloc[::stride], bundle.sec_close, horizon_days, reb_step, top_k, long_only=True, cost_bps=5.0
    )
    r_flow, _ = _simulate_sector_tranches(
        pdf_flow.iloc[::stride], bundle.sec_close, horizon_days, reb_step, top_k, long_only=False, cost_bps=5.0
    )
    r_price, _ = _simulate_sector_tranches(
        pdf_price.iloc[::stride], bundle.sec_close, horizon_days, reb_step, top_k, long_only=False, cost_bps=5.0
    )

    if len(r_ls) < 20:
        return None, [], None, []

    ls_sh, ls_ret, ls_dd = _compute_sharpe_ann_maxdd(r_ls)
    ls_so = _compute_sortino(r_ls)
    _, lo_ret, _ = _compute_sharpe_ann_maxdd(r_lo)
    lo_so = _compute_sortino(r_lo)
    _, bench_ret, _ = _compute_sharpe_ann_maxdd(r_bench)
    flow_sh, _, _ = _compute_sharpe_ann_maxdd(r_flow)
    price_sh, _, _ = _compute_sharpe_ann_maxdd(r_price)

    ex = r_lo - r_bench.reindex(r_lo.index).fillna(0.0)
    ex_sd = float(ex.std(ddof=1))
    lo_ir = float((ex.mean() / ex_sd) * math.sqrt(252.0)) if ex_sd > 1e-12 else 0.0

    r_recent = r_ls[r_ls.index.year >= 2020]
    recent_sh = _compute_sharpe_ann_maxdd(r_recent)[0] if len(r_recent) >= 60 else None
    recent_so = _compute_sortino(r_recent) if len(r_recent) >= 60 else None

    stats = SectorRotationValidationStats(
        oos_start_date=r_ls.index[0].strftime("%Y-%m-%d"),
        oos_end_date=r_ls.index[-1].strftime("%Y-%m-%d"),
        oos_years=round(len(r_ls) / 252.0, 1),
        mean_rank_ic=round(mean_ic, 4),
        ic_t_stat=round(ic_t, 2),
        ls_top3_net_sharpe=round(ls_sh, 2),
        ls_top3_net_sortino=round(ls_so, 2),
        ls_top3_ann_ret_pct=round(ls_ret, 2),
        ls_top3_max_dd_pct=round(ls_dd, 1),
        ls_sharpe_recent=round(recent_sh, 2) if recent_sh is not None else None,
        ls_sortino_recent=round(recent_so, 2) if recent_so is not None else None,
        lo_top3_info_ratio=round(lo_ir, 2),
        lo_top3_sortino=round(lo_so, 2),
        lo_top3_ann_ret_pct=round(lo_ret, 2),
        ew_bench_ann_ret_pct=round(bench_ret, 2),
        price_only_ls_sharpe=round(price_sh, 2),
        flow_only_ls_sharpe=round(flow_sh, 2),
    )

    # Weekly-sampled cumulative equity curves for lightweight UI plotting
    eq_ls = (1.0 + r_ls).cumprod()
    eq_lo = (1.0 + r_lo).cumprod().reindex(eq_ls.index).ffill().fillna(1.0)
    eq_bm = (1.0 + r_bench).cumprod().reindex(eq_ls.index).ffill().fillna(1.0)
    sample_idx = list(range(0, len(eq_ls), 5))
    if sample_idx and sample_idx[-1] != len(eq_ls) - 1:
        sample_idx.append(len(eq_ls) - 1)

    curve = [
        SectorRotationBacktestPoint(
            day=eq_ls.index[i].strftime("%Y-%m-%d"),
            ls_equity=round(float(eq_ls.iloc[i]), 4),
            lo_top3_equity=round(float(eq_lo.iloc[i]), 4),
            ew_bench_equity=round(float(eq_bm.iloc[i]), 4),
        )
        for i in sample_idx
    ]

    # Strictly purged expanding-window OOS InvVol + DispScale validation (2008-2026)
    validation_sized: SectorRotationValidationStats | None = None
    curve_sized: list[SectorRotationBacktestPoint] = []
    oos_diag = load_multi_dcc_oos_diag()
    if oos_diag is not None and all(s in oos_diag["sectors"] for s in bundle.sectors):
        eval_start_dt = min(oos_diag["vol_by_date"].keys())
        overlap_oos = oos_dates[oos_dates >= eval_start_dt]
        if len(overlap_oos) >= 60:
            v_map = oos_diag["vol_by_date"]
            v_secs = oos_diag["sectors"]
            d_map = oos_diag["scale_by_date"]
            r_ls_sz, r_bm_sz = _simulate_sector_tranches(
                pdf_comb.iloc[::stride], bundle.sec_close, horizon_days, reb_step, top_k,
                long_only=False, cost_bps=5.0,
                vol_by_date=v_map, vol_sectors=v_secs, disp_scale_by_date=d_map, eval_start=eval_start_dt,
            )
            r_lo_sz, _ = _simulate_sector_tranches(
                pdf_comb.iloc[::stride], bundle.sec_close, horizon_days, reb_step, top_k,
                long_only=True, cost_bps=5.0,
                vol_by_date=v_map, vol_sectors=v_secs, disp_scale_by_date=d_map, eval_start=eval_start_dt,
            )
            r_fl_sz, _ = _simulate_sector_tranches(
                pdf_flow.iloc[::stride], bundle.sec_close, horizon_days, reb_step, top_k,
                long_only=False, cost_bps=5.0,
                vol_by_date=v_map, vol_sectors=v_secs, disp_scale_by_date=d_map, eval_start=eval_start_dt,
            )
            r_px_sz, _ = _simulate_sector_tranches(
                pdf_price.iloc[::stride], bundle.sec_close, horizon_days, reb_step, top_k,
                long_only=False, cost_bps=5.0,
                vol_by_date=v_map, vol_sectors=v_secs, disp_scale_by_date=d_map, eval_start=eval_start_dt,
            )
            # Same-window EW reference for honest apples-to-apples comparison
            r_ls_ew_ref, _ = _simulate_sector_tranches(
                pdf_comb.iloc[::stride], bundle.sec_close, horizon_days, reb_step, top_k,
                long_only=False, cost_bps=5.0, eval_start=eval_start_dt,
            )
            r_lo_ew_ref, _ = _simulate_sector_tranches(
                pdf_comb.iloc[::stride], bundle.sec_close, horizon_days, reb_step, top_k,
                long_only=True, cost_bps=5.0, eval_start=eval_start_dt,
            )
            if len(r_ls_sz) >= 60 and len(r_ls_ew_ref) >= 60:
                sz_sh, sz_ret, sz_dd = _compute_sharpe_ann_maxdd(r_ls_sz)
                sz_so = _compute_sortino(r_ls_sz)
                _, sz_lo_ret, _ = _compute_sharpe_ann_maxdd(r_lo_sz)
                sz_lo_so = _compute_sortino(r_lo_sz)
                _, sz_bm_ret, _ = _compute_sharpe_ann_maxdd(r_bm_sz)
                sz_fl_sh, _, _ = _compute_sharpe_ann_maxdd(r_fl_sz)
                sz_px_sh, _, _ = _compute_sharpe_ann_maxdd(r_px_sz)
                ex_sz = r_lo_sz - r_bm_sz.reindex(r_lo_sz.index).fillna(0.0)
                ex_sz_sd = float(ex_sz.std(ddof=1))
                sz_lo_ir = float((ex_sz.mean() / ex_sz_sd) * math.sqrt(252.0)) if ex_sz_sd > 1e-12 else 0.0
                r_sz_rec = r_ls_sz[r_ls_sz.index.year >= 2020]
                sz_rec_sh = _compute_sharpe_ann_maxdd(r_sz_rec)[0] if len(r_sz_rec) >= 60 else None
                sz_rec_so = _compute_sortino(r_sz_rec) if len(r_sz_rec) >= 60 else None

                ref_sh, _, ref_dd = _compute_sharpe_ann_maxdd(r_ls_ew_ref)
                ref_so = _compute_sortino(r_ls_ew_ref)
                ref_lo_so = _compute_sortino(r_lo_ew_ref)
                r_ref_rec = r_ls_ew_ref[r_ls_ew_ref.index.year >= 2020]
                ref_rec_sh = _compute_sharpe_ann_maxdd(r_ref_rec)[0] if len(r_ref_rec) >= 60 else None
                ref_rec_so = _compute_sortino(r_ref_rec) if len(r_ref_rec) >= 60 else None

                validation_sized = SectorRotationValidationStats(
                    oos_start_date=r_ls_sz.index[0].strftime("%Y-%m-%d"),
                    oos_end_date=r_ls_sz.index[-1].strftime("%Y-%m-%d"),
                    oos_years=round(len(r_ls_sz) / 252.0, 1),
                    mean_rank_ic=round(mean_ic, 4),
                    ic_t_stat=round(ic_t, 2),
                    ls_top3_net_sharpe=round(sz_sh, 2),
                    ls_top3_net_sortino=round(sz_so, 2),
                    ls_top3_ann_ret_pct=round(sz_ret, 2),
                    ls_top3_max_dd_pct=round(sz_dd, 1),
                    ls_sharpe_recent=round(sz_rec_sh, 2) if sz_rec_sh is not None else None,
                    ls_sortino_recent=round(sz_rec_so, 2) if sz_rec_so is not None else None,
                    lo_top3_info_ratio=round(sz_lo_ir, 2),
                    lo_top3_sortino=round(sz_lo_so, 2),
                    lo_top3_ann_ret_pct=round(sz_lo_ret, 2),
                    ew_bench_ann_ret_pct=round(sz_bm_ret, 2),
                    price_only_ls_sharpe=round(sz_px_sh, 2),
                    flow_only_ls_sharpe=round(sz_fl_sh, 2),
                    compare_ls_sharpe=round(ref_sh, 2),
                    compare_ls_sortino=round(ref_so, 2),
                    compare_lo_sortino=round(ref_lo_so, 2),
                    compare_max_dd_pct=round(ref_dd, 1),
                    compare_ls_sharpe_recent=round(ref_rec_sh, 2) if ref_rec_sh is not None else None,
                    compare_ls_sortino_recent=round(ref_rec_so, 2) if ref_rec_so is not None else None,
                )

                eq_ls_s = (1.0 + r_ls_sz).cumprod()
                eq_lo_s = (1.0 + r_lo_sz).cumprod().reindex(eq_ls_s.index).ffill().fillna(1.0)
                eq_bm_s = (1.0 + r_bm_sz).cumprod().reindex(eq_ls_s.index).ffill().fillna(1.0)
                eq_ls_ew_ref = (1.0 + r_ls_ew_ref).cumprod().reindex(eq_ls_s.index).ffill().fillna(1.0)
                eq_lo_ew_ref = (1.0 + r_lo_ew_ref).cumprod().reindex(eq_ls_s.index).ffill().fillna(1.0)

                # Overlay Kalman-weighted curves onto the full EW backtest_curve,
                # anchored to the EW curve's equity level at the Kalman window start date.
                if len(eq_ls_s) > 0:
                    first_k_dt = eq_ls_s.index[0]
                    ls_anchor_raw = eq_ls.asof(first_k_dt) if first_k_dt >= eq_ls.index[0] else 1.0
                    lo_anchor_raw = eq_lo.asof(first_k_dt) if first_k_dt >= eq_lo.index[0] else 1.0
                    ls_anchor = float(ls_anchor_raw) if np.isfinite(ls_anchor_raw) else 1.0
                    lo_anchor = float(lo_anchor_raw) if np.isfinite(lo_anchor_raw) else 1.0
                    union_idx = eq_ls.index.union(eq_ls_s.index)
                    eq_ls_k_on_full = (eq_ls_s * ls_anchor).reindex(union_idx).ffill().reindex(eq_ls.index)
                    eq_lo_k_on_full = (eq_lo_s * lo_anchor).reindex(union_idx).ffill().reindex(eq_ls.index)
                    for pt, i in zip(curve, sample_idx, strict=True):
                        kv_ls = eq_ls_k_on_full.iloc[i]
                        kv_lo = eq_lo_k_on_full.iloc[i]
                        if np.isfinite(kv_ls):
                            pt.ls_equity_kalman = round(float(kv_ls), 4)
                        if np.isfinite(kv_lo):
                            pt.lo_top3_equity_kalman = round(float(kv_lo), 4)

                s_idx = list(range(0, len(eq_ls_s), 5))
                if s_idx and s_idx[-1] != len(eq_ls_s) - 1:
                    s_idx.append(len(eq_ls_s) - 1)
                curve_sized = [
                    SectorRotationBacktestPoint(
                        day=eq_ls_s.index[i].strftime("%Y-%m-%d"),
                        ls_equity=round(float(eq_ls_ew_ref.iloc[i]), 4),
                        lo_top3_equity=round(float(eq_lo_ew_ref.iloc[i]), 4),
                        ew_bench_equity=round(float(eq_bm_s.iloc[i]), 4),
                        ls_equity_kalman=round(float(eq_ls_s.iloc[i]), 4),
                        lo_top3_equity_kalman=round(float(eq_lo_s.iloc[i]), 4),
                    )
                    for i in s_idx
                ]

    return stats, curve, validation_sized, curve_sized


def _get_sector_panel_cached(db_path: Path, sync_status: Sp500SyncStatus) -> dict[str, Any]:
    key = (str(db_path), _sync_data_version(sync_status))
    with _PANEL_CACHE_LOCK:
        cached = _SECTOR_PANEL_CACHE.get(key)
        if cached is not None:
            return cached

    mats, excluded_partial_date = _load_daily_sector_primitives(db_path)
    if not mats:
        result: dict[str, Any] = {"bundle": None, "excluded_partial_date": None}
    else:
        result = {
            "bundle": _build_sector_feature_bundle(mats),
            "excluded_partial_date": excluded_partial_date,
        }

    with _PANEL_CACHE_LOCK:
        if len(_SECTOR_PANEL_CACHE) >= _SECTOR_PANEL_CACHE_MAX:
            _SECTOR_PANEL_CACHE.pop(next(iter(_SECTOR_PANEL_CACHE)))
        _SECTOR_PANEL_CACHE[key] = result
    return result


def _score_date_causally(
    bundle: _SectorFeatureBundle,
    target_pos: int,
    horizon_days: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, str, str, int] | None:
    """Train ensemble strictly before `target_pos - (horizon_days + 2)` and score `target_pos`."""
    purge_gap = horizon_days + 2
    max_train_pos = target_pos - purge_gap
    if max_train_pos < 60:
        return None

    # Sample weekly training dates up to max_train_pos so labels end <= target_pos - 1
    train_positions = np.arange(0, max_train_pos + 1, 5, dtype=np.int64)
    if len(train_positions) < 30:
        return None

    train_dates = bundle.dates[train_positions]
    fwd = (bundle.sec_close.shift(-(1 + horizon_days)) / bundle.sec_close.shift(-1) - 1.0).reindex(train_dates)
    fwd_ex = fwd.sub(fwd.mean(axis=1), axis=0)
    y_mat = fwd_ex.values

    X_stack = np.nan_to_num(
        np.stack([bundle.z_feats[c].reindex(train_dates).values for c in bundle.feature_names], axis=-1),
        nan=0.0,
    )
    y_flat = y_mat.reshape(-1)
    ok_tr = np.isfinite(y_flat)
    # Require >= 252d feature warmup before trusting rows (or shorter on small test DBs)
    if ok_tr.sum() < 150:
        return None

    X_tr = X_stack.reshape(-1, len(bundle.feature_names))[ok_tr]
    y_tr = y_flat[ok_tr]

    target_dt = bundle.dates[target_pos]
    X_te = np.nan_to_num(
        np.column_stack([bundle.z_feats[c].loc[target_dt].values for c in bundle.feature_names]),
        nan=0.0,
    )
    preds, beta_ens, mu_x, _ = _fit_predict_ensemble(X_tr, y_tr, X_te)
    return (
        preds,
        beta_ens,
        mu_x,
        float(X_te.shape[0]),
        train_dates[0].strftime("%Y-%m-%d"),
        train_dates[-1].strftime("%Y-%m-%d"),
        int(ok_tr.sum()),
    )


def compute_sp500_sector_rotation(
    settings: Settings,
    horizon: str = "3m",
) -> Sp500SectorRotationResponse:
    """Compute live causal Track B GICS Sector Rotation predictions & purged OOS validation."""
    db_path = settings.resolved_db_path
    cfg = load_sp500_config(settings)
    norm_h, h_days = normalize_rotation_horizon(horizon)
    sync_status = get_sp500_sync_status(db_path)

    cached_panel = _get_sector_panel_cached(db_path, sync_status)
    bundle: _SectorFeatureBundle | None = cached_panel["bundle"]
    excluded_partial_date: str | None = cached_panel["excluded_partial_date"]

    if bundle is None or len(bundle.dates) < max(120, h_days + 70) or len(bundle.sectors) < 6:
        return Sp500SectorRotationResponse(
            horizon=norm_h,
            horizon_days=h_days,
            model_name="PLS(2) + Ridge(α=50) · Price+Flow",
            as_of_date=bundle.dates[-1].strftime("%Y-%m-%d") if bundle and len(bundle.dates) else None,
            excluded_partial_date=excluded_partial_date,
            sectors=[],
            validation=None,
            backtest_curve=[],
            sync_status=sync_status,
        )

    as_of_pos = len(bundle.dates) - 1
    as_of_dt = bundle.dates[as_of_pos]
    scored = _score_date_causally(bundle, as_of_pos, h_days)
    if scored is None:
        return Sp500SectorRotationResponse(
            horizon=norm_h,
            horizon_days=h_days,
            model_name="PLS(2) + Ridge(α=50) · Price+Flow",
            as_of_date=as_of_dt.strftime("%Y-%m-%d"),
            excluded_partial_date=excluded_partial_date,
            sectors=[],
            validation=None,
            backtest_curve=[],
            sync_status=sync_status,
        )

    preds, beta_ens, mu_x, _, tr_start, tr_end, n_tr_samples = scored
    X_cur = np.nan_to_num(
        np.column_stack([bundle.z_feats[c].loc[as_of_dt].values for c in bundle.feature_names]),
        nan=0.0,
    )

    # Prior-month (21 trading days earlier) causal ranking for rank_change_1m
    prev_ranks: dict[str, int] = {}
    if as_of_pos >= 21:
        prev_scored = _score_date_causally(bundle, as_of_pos - 21, h_days)
        if prev_scored is not None:
            prev_preds = prev_scored[0]
            prev_order = np.argsort(-prev_preds)
            for r_idx, s_idx in enumerate(prev_order):
                prev_ranks[bundle.sectors[int(s_idx)]] = r_idx + 1

    # Composite, Flow, & Price sub-scores (standardized cross-sectionally across sectors)
    flow_idx = [i for i, fn in enumerate(bundle.feature_names) if _FEATURE_SPECS[fn][1] == "flow"]
    price_idx = [i for i, fn in enumerate(bundle.feature_names) if _FEATURE_SPECS[fn][1] == "price"]

    def _std_vec(v: np.ndarray) -> np.ndarray:
        sd = float(np.std(v))
        return (v - float(np.mean(v))) / sd if sd > 1e-12 else np.zeros_like(v)

    comp_z = _std_vec(preds)
    flow_raw = (X_cur[:, flow_idx] - mu_x[flow_idx]) @ beta_ens[flow_idx]
    price_raw = (X_cur[:, price_idx] - mu_x[price_idx]) @ beta_ens[price_idx]
    flow_z = _std_vec(flow_raw)
    price_z = _std_vec(price_raw)

    order = np.argsort(-preds)
    n_sec = len(bundle.sectors)
    top_k = min(3, max(1, n_sec // 3))

    # Extract raw diagnostic metrics cleanly for display
    def _raw_val(feat: str, sec: str, scale: float = 1.0) -> float:
        if feat not in bundle.raw_feats:
            return 0.0
        val = bundle.raw_feats[feat].loc[as_of_dt, sec]
        return float(val) * scale if np.isfinite(val) else 0.0

    ntg_key = f"sec_ntg_{h_days}" if f"sec_ntg_{h_days}" in bundle.raw_feats else "sec_ntg_63"
    ret_key = f"sec_px_ret_{h_days}" if f"sec_px_ret_{h_days}" in bundle.raw_feats else "sec_px_ret_63"

    # Compute current PE_50 regime per sector: prefer cached ETF daily bars (matching
    # the clickable sector ETF chart 1:1), falling back to the synthetic sector close index.
    def _sector_pe50(sec_name: str, etf_sym: str | None):
        if etf_sym:
            etf_daily = load_recent_market_bars(db_path, etf_sym, "1d", 600)
            if len(etf_daily) >= _PE50_MIN_BARS:
                res = compute_pe50_regime(etf_daily)
                if res is not None:
                    return res
        if sec_name in bundle.sec_close.columns:
            ser = bundle.sec_close[sec_name].dropna()
            if len(ser) >= _PE50_MIN_BARS:
                tail = ser.iloc[-600:]
                sec_bars = [
                    {"time": idx.strftime("%Y-%m-%d"), "close": float(val)}
                    for idx, val in tail.items()
                ]
                return compute_pe50_regime(sec_bars)
        return None

    items: list[SectorRotationItem] = []
    for r_i, s_idx_np in enumerate(order):
        s_idx = int(s_idx_np)
        sec_name = bundle.sectors[s_idx]
        etf_sym = cfg.sector_etfs.get(sec_name)
        rank_num = r_i + 1
        sig: Literal["overweight", "neutral", "underweight"]
        if rank_num <= top_k:
            sig = "overweight"
        elif rank_num > n_sec - top_k:
            sig = "underweight"
        else:
            sig = "neutral"

        # Per-feature % excess return contributions sorted by |contribution|
        contribs = (X_cur[s_idx] - mu_x) * beta_ens * 100.0
        top_feat_order = np.argsort(-np.abs(contribs))[:4]
        drivers = [
            SectorRotationDriver(
                name=bundle.feature_names[fi],
                label=_FEATURE_SPECS[bundle.feature_names[fi]][0],
                category=_FEATURE_SPECS[bundle.feature_names[fi]][1],
                z_score=round(float(X_cur[s_idx, fi]), 2),
                contribution=round(float(contribs[fi]), 2),
            )
            for fi in top_feat_order
        ]

        rank_chg = (prev_ranks[sec_name] - rank_num) if sec_name in prev_ranks else None
        items.append(
            SectorRotationItem(
                rank=rank_num,
                sector=sec_name,
                etf_symbol=etf_sym,
                stock_count=bundle.n_stocks_latest.get(sec_name, 0),
                signal=sig,
                composite_score=round(float(comp_z[s_idx]), 2),
                expected_excess_pct=round(float(preds[s_idx]) * 100.0, 2),
                flow_score=round(float(flow_z[s_idx]), 2),
                price_score=round(float(price_z[s_idx]), 2),
                dollar_flow_share_pct=round(_raw_val("sec_dvol_share_63", sec_name, 100.0), 2),
                dollar_flow_share_delta_pct=round(_raw_val("sec_dvol_share_chg_63", sec_name, 100.0), 2),
                net_to_gross_flow_pct=round(_raw_val(ntg_key, sec_name, 100.0), 2),
                flow_breadth_pct=round(_raw_val("sec_breadth_63", sec_name, 100.0), 1),
                cmf_63=round(_raw_val("sec_cmf_63", sec_name, 1.0), 3),
                trailing_return_pct=round(_raw_val(ret_key, sec_name, 100.0), 2),
                trailing_vol_pct=round(_raw_val("sec_px_vol_63", sec_name, 100.0), 1),
                rank_change_1m=rank_chg,
                pe50=_sector_pe50(sec_name, etf_sym),
                top_drivers=drivers,
            )
        )

    validation, backtest_curve, validation_sized, backtest_curve_sized = _run_purged_oos_validation(
        bundle, horizon_days=h_days
    )

    kalman_risk = compute_sector_kalman_risk(
        sec_close=bundle.sec_close,
        overweight_sectors=[it.sector for it in items if it.signal == "overweight"],
        underweight_sectors=[it.sector for it in items if it.signal == "underweight"],
        as_of_date=as_of_dt.strftime("%Y-%m-%d"),
    )
    if kalman_risk is not None:
        for it in items:
            it.pred_vol_21d_pct = kalman_risk.sector_pred_vol_ann_pct.get(it.sector)
            it.implied_beta = kalman_risk.sector_implied_beta.get(it.sector)
            it.target_weight_pct = kalman_risk.sector_target_weight_pct.get(it.sector)
            it.cash_weight_pct = kalman_risk.sector_cash_weight_pct.get(it.sector)

    return Sp500SectorRotationResponse(
        horizon=norm_h,
        horizon_days=h_days,
        model_name="PLS(2) + Ridge(α=50) · Price+Flow",
        as_of_date=as_of_dt.strftime("%Y-%m-%d"),
        excluded_partial_date=excluded_partial_date,
        train_start_date=tr_start,
        train_end_date=tr_end,
        train_samples=n_tr_samples,
        sectors=items,
        validation=validation,
        backtest_curve=backtest_curve,
        validation_sized=validation_sized,
        backtest_curve_sized=backtest_curve_sized,
        kalman_risk=kalman_risk,
        sync_status=sync_status,
    )


def _sector_etf_market_bars_version(
    db_path: Path,
    etf_symbols: list[str],
) -> tuple[tuple[str, str], ...]:
    if not etf_symbols or not db_path.exists():
        return ()
    placeholders = ",".join("?" for _ in etf_symbols)
    with get_conn(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT symbol, MAX(bar_date) AS max_date
            FROM market_bars
            WHERE interval = '1d' AND symbol IN ({placeholders})
            GROUP BY symbol
            ORDER BY symbol ASC
            """,
            tuple(etf_symbols),
        ).fetchall()
    return tuple((str(r["symbol"]), str(r["max_date"])) for r in rows if r["max_date"])


def get_sp500_sector_rotation_payload(
    settings: Settings,
    horizon: str = "3m",
) -> CachedJsonPayload:
    """Return pre-serialized/gzipped Track B Sector Rotation payload from cache or compute."""
    db_path = settings.resolved_db_path
    cfg = load_sp500_config(settings)
    norm_h, _ = normalize_rotation_horizon(horizon)
    sync_status = get_sp500_sync_status(db_path)
    etf_ver = _sector_etf_market_bars_version(db_path, sorted(set(cfg.sector_etfs.values())))
    key = (
        "sector_rotation",
        str(db_path),
        _sync_data_version(sync_status),
        tuple(sorted(cfg.sector_etfs.items())),
        etf_ver,
        norm_h,
    )
    cached = _SECTOR_ROTATION_HTTP_CACHE.get(key)
    if cached is not None:
        return cached
    payload = encode_json_payload(compute_sp500_sector_rotation(settings, horizon=norm_h))
    _SECTOR_ROTATION_HTTP_CACHE.set(key, payload)
    return payload
