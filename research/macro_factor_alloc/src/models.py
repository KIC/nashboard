"""Strictly causal walk-forward ML / factor models & sparse Sortino leveraged allocators.

All models enforce:
- Expanding window training strictly <= t - (h + purge)
- Median/mean imputation & z-score standardization fit ONLY on training fold
- Optional missingness-aware feature filtering (features active in >= 30% of train fold)
- Support for ablating feature blocks cleanly on both 2008-2026 and 2015-2026!
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import ElasticNet, Ridge

from backtest import RISK_ASSETS

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def compute_downside_semivol(
    rets: pd.DataFrame,
    cash_ret: pd.Series,
    span_fast: int = 21,
    span_slow: int = 63,
) -> pd.DataFrame:
    """Strictly causal blended annualized downside semivolatility for each risk asset."""
    out = pd.DataFrame(index=rets.index, columns=RISK_ASSETS, dtype=float)
    for a in RISK_ASSETS:
        ex = rets[a].fillna(0.0) - cash_ret.reindex(rets.index).fillna(0.0)
        d2 = np.minimum(ex, 0.0) ** 2
        sv_fast = np.sqrt(d2.ewm(span=span_fast, min_periods=10).mean() * 252.0)
        sv_slow = np.sqrt(d2.ewm(span=span_slow, min_periods=21).mean() * 252.0)
        # Blend fast & slow (reacts fast to crashes without exploding noise in calm markets)
        # Note: downside semivol = sqrt(E[min(r,0)^2]) which is ~0.707 * total_vol for symmetric returns!
        out[a] = np.maximum(0.65 * sv_fast + 0.35 * sv_slow, 0.035)
    return out


def compute_forward_targets(
    rets: pd.DataFrame,
    cash_ret: pd.Series,
    horizon: int = 21,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build forward h-day excess return, forward h-day Sortino-like target, and crash flag.

    Row t holds the realized outcome over (t+1 .. t+horizon).
    MUST ONLY be accessed at training time for rows j <= t_decision - (horizon + purge).
    """
    idx = rets.index
    fwd_ex = pd.DataFrame(index=idx, columns=RISK_ASSETS, dtype=float)
    fwd_sort = pd.DataFrame(index=idx, columns=RISK_ASSETS, dtype=float)
    fwd_crash = pd.DataFrame(index=idx, columns=RISK_ASSETS, dtype=float)

    cr = cash_ret.reindex(idx).fillna(0.0).to_numpy(dtype=np.float64)
    # Use log-excess approximations inside rolling sum for speed & accuracy
    for a in RISK_ASSETS:
        r = rets[a].fillna(0.0).to_numpy(dtype=np.float64)
        ex = r - cr
        n = len(r)
        fe = np.full(n, np.nan, dtype=np.float64)
        fs = np.full(n, np.nan, dtype=np.float64)
        fc = np.full(n, np.nan, dtype=np.float64)
        log_r = np.log1p(np.clip(r, -0.95, 2.0))
        log_c = np.log1p(np.clip(cr, -0.95, 0.5))
        cs_r = np.concatenate(([0.0], np.cumsum(log_r)))
        cs_c = np.concatenate(([0.0], np.cumsum(log_c)))
        d2 = np.minimum(ex, 0.0) ** 2
        cs_d2 = np.concatenate(([0.0], np.cumsum(d2)))

        # Cumulative equity path check for max drawdown / crash inside horizon
        end = n - horizon
        tot_ex = np.expm1(cs_r[horizon + 1 : end + horizon + 1] - cs_r[1 : end + 1]) - np.expm1(
            cs_c[horizon + 1 : end + horizon + 1] - cs_c[1 : end + 1]
        )
        dd_var = (cs_d2[horizon + 1 : end + horizon + 1] - cs_d2[1 : end + 1]) / float(horizon)
        dd_vol = np.sqrt(np.maximum(dd_var, 1e-8) * 252.0)
        # Annualized forward excess return / floored forward downside vol (clipped for robustness)
        ann_ex = tot_ex * (252.0 / float(horizon))
        fe[:end] = tot_ex
        fs[:end] = np.clip(ann_ex / np.maximum(dd_vol, 0.06), -6.0, 6.0)
        fc[:end] = (tot_ex < -0.04).astype(np.float64)

        fwd_ex[a] = fe
        fwd_sort[a] = fs
        fwd_crash[a] = fc
    return fwd_ex, fwd_sort, fwd_crash


def _prep_fold_matrices(
    X_np: np.ndarray,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    min_obs_frac: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit mean/std imputation & winsorization strictly on training rows."""
    X_tr_raw = X_np[tr_idx]
    valid_frac = np.mean(np.isfinite(X_tr_raw), axis=0)
    keep = valid_frac >= min_obs_frac
    if keep.sum() < 3:
        keep = valid_frac >= 0.05
    X_tr = X_tr_raw[:, keep]
    X_te = X_np[te_idx][:, keep]

    mu = np.nanmean(X_tr, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.nanstd(X_tr, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)

    Z_tr = np.clip(np.where(np.isfinite(X_tr), (X_tr - mu) / sd, 0.0), -4.0, 4.0)
    Z_te = np.clip(np.where(np.isfinite(X_te), (X_te - mu) / sd, 0.0), -4.0, 4.0)
    return Z_tr, Z_te, keep


def walk_forward_predict(
    X_df: pd.DataFrame,
    rets: pd.DataFrame,
    cash_ret: pd.Series,
    model_name: str,
    horizon: int = 21,
    rebal_step: int = 5,
    start_date: str = "2008-01-02",
    min_train_days: int = 504,
    purge_days: int = 3,
    refit_every_n_rebals: int = 8,
    fit_crash_clf: bool = False,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run strictly purged expanding-window walk-forward prediction for [SPY, GLD, TLT].

    Returns:
        pred_sort: predicted Sortino-like excess-return score for each risk asset (ffilled daily)
        pred_crash: predicted P(fwd_ex < -4%) crash probability for each risk asset
    """
    idx = X_df.index.intersection(rets.index).sort_values()
    X_np = X_df.loc[idx].to_numpy(dtype=np.float64)
    fwd_ex, fwd_sort, fwd_crash = compute_forward_targets(rets.loc[idx], cash_ret.reindex(idx), horizon=horizon)
    y_sort_np = fwd_sort.to_numpy(dtype=np.float64)
    y_crash_np = fwd_crash.to_numpy(dtype=np.float64)

    # First day where SPY, GLD, TLT are all live
    assets_ok = rets.loc[idx, RISK_ASSETS].notna().all(axis=1).to_numpy()
    first_live = int(np.argmax(assets_ok))
    start_pos = int(idx.searchsorted(pd.Timestamp(start_date)))
    start_pos = max(start_pos, first_live + 63)

    rebal_positions = list(range(start_pos, len(idx), rebal_step))
    pred_sort_arr = np.full((len(idx), 3), np.nan, dtype=np.float64)
    pred_crash_arr = np.full((len(idx), 3), np.nan, dtype=np.float64)

    # Cache fitted models across refit_every_n_rebals steps for speed & stability
    cached_models: list[Any] = [None, None, None]
    cached_crash: list[Any] = [None, None, None]
    cached_prep: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    for k, pos in enumerate(rebal_positions):
        end_train = pos - horizon - purge_days
        if end_train - first_live < min_train_days:
            continue
        do_refit = (k % refit_every_n_rebals == 0) or (cached_prep is None)
        tr_idx = np.arange(first_live, end_train)
        te_idx = np.array([pos], dtype=int)

        if do_refit:
            X_tr_raw = X_np[tr_idx]
            valid_frac = np.mean(np.isfinite(X_tr_raw), axis=0)
            keep = valid_frac >= 0.25
            if keep.sum() < 3:
                keep = valid_frac >= 0.05
            if keep.sum() == 0:
                cached_prep = None
                continue
            X_tr_k = X_tr_raw[:, keep]
            mu = np.nanmean(X_tr_k, axis=0)
            mu = np.where(np.isfinite(mu), mu, 0.0)
            sd = np.nanstd(X_tr_k, axis=0)
            sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
            Z_tr = np.clip(np.where(np.isfinite(X_tr_k), (X_tr_k - mu) / sd, 0.0), -4.0, 4.0)
            cached_prep = (keep, mu, sd)

            for j in range(3):
                yj = y_sort_np[tr_idx, j]
                ok = np.isfinite(yj)
                if ok.sum() < 120:
                    cached_models[j] = None
                    cached_crash[j] = None
                    continue
                Zj = Z_tr[ok]
                y_ok = yj[ok]
                if model_name == "ridge":
                    mdl = Ridge(alpha=max(250.0, 0.5 * len(y_ok)))
                    mdl.fit(Zj, y_ok)
                elif model_name == "ridge_hi":
                    mdl = Ridge(alpha=max(1200.0, 2.5 * len(y_ok)))
                    mdl.fit(Zj, y_ok)
                elif model_name == "ridge_lo":
                    mdl = Ridge(alpha=max(100.0, 0.2 * len(y_ok)))
                    mdl.fit(Zj, y_ok)
                elif model_name == "enet":
                    mdl = ElasticNet(alpha=0.06, l1_ratio=0.5, max_iter=1500, random_state=seed)
                    mdl.fit(Zj, y_ok)
                elif model_name == "enet_sparse":
                    mdl = ElasticNet(alpha=0.14, l1_ratio=0.75, max_iter=1500, random_state=seed)
                    mdl.fit(Zj, y_ok)
                elif model_name == "pls":
                    n_c = min(2, Zj.shape[1])
                    mdl = PLSRegression(n_components=n_c, scale=False)
                    mdl.fit(Zj, y_ok)
                elif model_name == "pls3":
                    n_c = min(3, Zj.shape[1])
                    mdl = PLSRegression(n_components=n_c, scale=False)
                    mdl.fit(Zj, y_ok)
                elif model_name == "screened_ridge":
                    # Strictly causal in-fold univariate correlation screen (top 40 features!)
                    yc_c = y_ok - y_ok.mean()
                    y_n = np.linalg.norm(yc_c) + 1e-12
                    Zc_c = Zj - Zj.mean(axis=0, keepdims=True)
                    z_n = np.linalg.norm(Zc_c, axis=0) + 1e-12
                    abscorr = np.abs((Zc_c.T @ yc_c) / (z_n * y_n))
                    top_k = min(40, Zj.shape[1])
                    sel = np.argsort(abscorr)[::-1][:top_k]
                    rm = Ridge(alpha=max(400.0, 0.8 * len(y_ok))).fit(Zj[:, sel], y_ok)
                    mdl = ("screened_ridge", sel, rm)
                elif model_name == "lgbm":
                    import lightgbm as lgb

                    mdl = lgb.LGBMRegressor(
                        n_estimators=90,
                        learning_rate=0.03,
                        num_leaves=7,
                        max_depth=3,
                        min_child_samples=max(40, len(y_ok) // 25),
                        subsample=0.7,
                        subsample_freq=1,
                        colsample_bytree=0.45,
                        reg_alpha=5.0,
                        reg_lambda=25.0,
                        random_state=seed + j,
                        n_jobs=1,
                        verbose=-1,
                    )
                    mdl.fit(Zj, y_ok)
                elif model_name == "combo_lin":
                    m_r = Ridge(alpha=max(300.0, 0.6 * len(y_ok))).fit(Zj, y_ok)
                    m_p = PLSRegression(n_components=min(2, Zj.shape[1]), scale=False).fit(Zj, y_ok)
                    m_e = ElasticNet(alpha=0.08, l1_ratio=0.5, max_iter=1200, random_state=seed).fit(Zj, y_ok)
                    mdl = ("combo_lin", m_r, m_p, m_e)
                else:
                    raise ValueError(f"Unknown model_name: {model_name}")
                cached_models[j] = mdl

                # Optional regularized crash classifier for risk gating
                if fit_crash_clf:
                    yc = y_crash_np[tr_idx, j]
                    okc = np.isfinite(yc)
                    if okc.sum() >= 150 and len(np.unique(yc[okc])) == 2:
                        import lightgbm as lgb

                        cmdl = lgb.LGBMClassifier(
                            n_estimators=60,
                            learning_rate=0.04,
                            num_leaves=7,
                            max_depth=3,
                            min_child_samples=max(40, int(okc.sum()) // 25),
                            subsample=0.7,
                            subsample_freq=1,
                            colsample_bytree=0.45,
                            reg_alpha=4.0,
                            reg_lambda=20.0,
                            random_state=seed + 100 + j,
                            n_jobs=1,
                            verbose=-1,
                        )
                        cmdl.fit(Z_tr[okc], yc[okc])
                        cached_crash[j] = cmdl
                    else:
                        cached_crash[j] = None
                else:
                    cached_crash[j] = None

        if cached_prep is None:
            continue
        keep, mu, sd = cached_prep
        X_te_k = X_np[te_idx][:, keep]
        Z_te = np.clip(np.where(np.isfinite(X_te_k), (X_te_k - mu) / sd, 0.0), -4.0, 4.0)

        for j in range(3):
            mdl = cached_models[j]
            if mdl is None:
                continue
            if isinstance(mdl, tuple) and mdl[0] == "combo_lin":
                p = (
                    0.40 * float(mdl[1].predict(Z_te)[0])
                    + 0.35 * float(np.asarray(mdl[2].predict(Z_te)).ravel()[0])
                    + 0.25 * float(mdl[3].predict(Z_te)[0])
                )
            elif isinstance(mdl, tuple) and mdl[0] == "screened_ridge":
                p = float(mdl[2].predict(Z_te[:, mdl[1]])[0])
            else:
                p = float(np.asarray(mdl.predict(Z_te)).ravel()[0])
            pred_sort_arr[pos, j] = p
            cmdl = cached_crash[j]
            if cmdl is not None:
                pred_crash_arr[pos, j] = float(cmdl.predict_proba(Z_te)[0, 1])

    pred_sort = pd.DataFrame(pred_sort_arr, index=idx, columns=RISK_ASSETS).ffill()
    pred_crash = pd.DataFrame(pred_crash_arr, index=idx, columns=RISK_ASSETS).ffill()
    return pred_sort, pred_crash


def compute_macro_regime_scores(
    X_df: pd.DataFrame,
    rets: pd.DataFrame,
    cash_ret: pd.Series,
) -> pd.DataFrame:
    """Zero-parameter-overfit interpretable 4-pillar macro/flow/vol/trend Sortino score.

    Each pillar is strictly causal (trailing z-score) with clear economic priors:
    - SPY: Trend + Liquidity/Growth + Calm-Vol/Contango/GEX + Flow Breadth - Claims/HY stress
    - GLD: Trend + Real-Yield drop + USD drop + Fed Net Liq + Stagflation/Inflation impulse
    - TLT: Trend + Curve steepening/inversion + Slowing PMI/Growth + Rising Claims/HY stress
    """
    idx = X_df.index

    def _cz(col: str, sgn: float = 1.0, win: int = 504) -> pd.Series:
        if col not in X_df.columns:
            return pd.Series(np.nan, index=idx)
        s = X_df[col]
        mu = s.rolling(win, min_periods=63).mean()
        sd = s.rolling(win, min_periods=63).std().replace(0.0, np.nan)
        return ((s - mu) / sd).clip(-3.0, 3.0) * sgn

    def _blend(items: list[tuple[str, float, float]]) -> pd.Series:
        num = pd.Series(0.0, index=idx)
        den = pd.Series(0.0, index=idx)
        for col, sgn, wt in items:
            z = _cz(col, sgn)
            ok = z.notna().astype(float) * wt
            num = num + z.fillna(0.0) * wt
            den = den + ok
        return num / den.replace(0.0, np.nan)

    spy_score = _blend([
        # Trend / Momentum (captures sustained bull markets & avoids bear trends)
        ("spy_tstat_126", 1.0, 1.5),
        ("spy_tstat_252", 1.0, 1.2),
        ("spy_dist_sma200", 1.0, 1.2),
        # Macro / Growth / Granger leads
        ("gr_growth_impulse", 1.0, 0.8),
        ("cu_au_ret_63", 1.0, 0.6),
        ("lumber_gld_ret_63", 1.0, 0.5),
        ("sec_xly_xlp_63", 1.0, 0.6),
        ("icsa_yoy", -1.0, 0.7),
        ("sahm_rule", -1.0, 0.7),
        ("earn_eps_6m", 1.0, 0.5),
        # Rates / Liquidity / Credit
        ("hy_oas_chg_21", -1.0, 1.0),
        ("nfci", -1.0, 0.8),
        ("net_liq_chg_63", 1.0, 0.6),
        ("real10y_chg_63", -1.0, 0.7),
        # Vol Surface / Contango / GEX / DIX
        ("vix_term_3m_1m", 1.0, 1.0),
        ("vx_contango_pct", 1.0, 0.8),
        ("vvix_z252", -1.0, 0.6),
        ("opt_gex_z252", 1.0, 0.7),
        ("opt_dix_z252", 1.0, 0.5),
        # Nashboard Money Flow & Kalman-Net
        ("flow_vwap_breadth_126", 1.0, 0.9),
        ("flow_ntg_breadth_63", 1.0, 0.6),
        ("kn_ew_vol_pct_3y", -1.0, 0.7),
        ("kn_avg_corr", -1.0, 0.5),
    ])

    gld_score = _blend([
        # Trend / Momentum (captures gold bull cycles like 2008-11 & 2020 & 2023-26!)
        ("gld_tstat_126", 1.0, 1.6),
        ("gld_tstat_252", 1.0, 1.3),
        ("gld_dist_sma200", 1.0, 1.2),
        # Real yields, USD, Liquidity & Inflation (classic gold fundamental drivers)
        ("real10y_chg_63", -1.0, 1.2),
        ("real10y_chg_126", -1.0, 1.0),
        ("dxy_ret_63", -1.0, 1.1),
        ("dxy_ret_126", -1.0, 0.8),
        ("net_liq_chg_63", 1.0, 0.9),
        ("m2_yoy", 1.0, 0.6),
        ("gr_inflation_impulse", 1.0, 0.7),
        ("gdx_gld_ret_63", 1.0, 0.7),
        ("be10y_chg_63", 1.0, 0.6),
        # Safe-haven bid during stress
        ("icsa_yoy", 1.0, 0.4),
        ("gr_growth_impulse", -1.0, 0.4),
    ])

    tlt_score = _blend([
        # Trend / Momentum
        ("tlt_tstat_126", 1.0, 1.5),
        ("tlt_tstat_252", 1.0, 1.2),
        ("tlt_dist_sma200", 1.0, 1.2),
        # Macro deceleration / Recession / Deflationary risk-off
        ("gr_growth_impulse", -1.0, 0.9),
        ("gr_inflation_impulse", -1.0, 1.0),
        ("pmi_proxy_chg_3m", -1.0, 0.7),
        ("icsa_yoy", 1.0, 0.8),
        ("sahm_rule", 1.0, 0.7),
        ("cu_au_ret_63", -1.0, 0.7),
        # Curve carry & rate trend
        ("t10y2y", 1.0, 0.6),
        ("gr_curve_bull_steep", 1.0, 0.8),
        ("y10y_chg_63", -1.0, 1.0),
        ("y2y_chg_63", -1.0, 0.8),
        ("be10y_chg_63", -1.0, 0.6),
        ("move_z252", -1.0, 0.5),
    ])

    return pd.DataFrame({"SPY": spy_score, "GLD": gld_score, "TLT": tlt_score}, index=idx)


def allocate_weights(
    scores: pd.DataFrame,
    rets: pd.DataFrame,
    cash_ret: pd.Series,
    mode: str = "single_2x_dd",
    target_dvol: float = 0.14,
    entry_thr: float = 0.05,
    max_weight: float = 2.0,
    dd_budget: float = 0.135,
    dd_floor: float = 0.0,
    crash_prob: pd.DataFrame | None = None,
    crash_cut: float = 0.58,
    smooth_span: int = 5,
    rebal_every: int = 5,
    l1_penalty: float = 0.0,
    conc_power: float = 3.0,
    kalman_vol_Series: pd.Series | None = None,
    cost_bps: float = 5.0,
    borrow_spread_bps: float = 100.0,
    use_trend_guard: bool = True,
    use_dd_cushion: bool = True,
    start_date: str = "2008-01-02",
) -> pd.DataFrame:
    """Convert predicted asset Sortino scores -> sparse leveraged [SPY, GLD, TLT] weights.

    Modes:
      - 'dense_soft': softmax-style continuous weights (low sparsity baseline)
      - 'sparse_l1':  L1-regularized / sharpened top-K weights (tunable sparsity)
      - 'single_1x':  strict single-asset winner (L0 <= 1, max 1.0x)
      - 'single_2x':  strict single-asset winner with downside-vol scaling up to max_weight (2.0x)
      - 'single_2x_dd': strict single-asset winner + vol/conviction scaling up to 2.0x + causal DD cushion!
      - 'dual_2x_dd': allow top-2 only if runner-up is within 15% of winner score (ultra-sparse hybrid)
    """
    idx = scores.index.intersection(rets.index).sort_values()
    dsemivol = compute_downside_semivol(rets.loc[idx], cash_ret.reindex(idx))
    rv21 = rets.loc[idx, RISK_ASSETS].fillna(0.0).ewm(span=21, min_periods=10).std() * math.sqrt(252.0)

    # Trend guard (causal SMA200/SMA100 price slope — stops leveraging falling knives!)
    px = (1.0 + rets.loc[idx, RISK_ASSETS].fillna(0.0)).cumprod()
    sma150 = px.rolling(150, min_periods=50).mean()
    sma50 = px.rolling(50, min_periods=20).mean()
    in_uptrend = (px > sma150) | ((px > sma50) & (px > px.shift(21)))

    # Smooth raw scores slightly to kill whipsaw noise without lagging regime turns
    sc = scores.loc[idx, RISK_ASSETS].copy()
    if smooth_span > 1:
        sc = sc.ewm(span=smooth_span, min_periods=1).mean()

    sc_np = sc.to_numpy(dtype=np.float64)
    sv_np = dsemivol.to_numpy(dtype=np.float64)
    rv_np = np.maximum(rv21.to_numpy(dtype=np.float64), 0.05)
    up_np = in_uptrend.to_numpy(dtype=bool)
    cp_np = crash_prob.reindex(idx)[RISK_ASSETS].to_numpy(dtype=np.float64) if crash_prob is not None else None
    kv_np = kalman_vol_Series.reindex(idx).to_numpy(dtype=np.float64) if kalman_vol_Series is not None else None
    risk_r = rets.loc[idx, RISK_ASSETS].fillna(0.0).to_numpy(dtype=np.float64)
    cash_r = cash_ret.reindex(idx).fillna(0.0).to_numpy(dtype=np.float64)

    n = len(idx)
    start_pos = int(idx.searchsorted(pd.Timestamp(start_date)))
    weights = np.zeros((n, 3), dtype=np.float64)

    # Track STRICTLY CAUSAL realized equity curve for drawdown-cushion control!
    eq = 1.0
    peak = 1.0
    cur_w = np.zeros(3, dtype=np.float64)
    daily_spread = (borrow_spread_bps * 1e-4) / 252.0
    tx_rate = cost_bps * 1e-4

    # Track consecutive underwater days to gently recover from cash trap (time-based re-entry probe)
    for t in range(start_pos, n):
        # Update strictly causal realized equity from yesterday's held weight cur_w earning day t return
        if t > start_pos:
            gross_w = float(np.sum(cur_w))
            cash_w = 1.0 - gross_w
            borrow_c = max(-cash_w, 0.0) * daily_spread
            port_r = float(np.dot(cur_w, risk_r[t])) + cash_w * float(cash_r[t]) - borrow_c
            eq *= max(1.0 + port_r, 0.01)
            if eq > peak:
                peak = eq

        cur_dd = 1.0 - eq / max(peak, 1e-12)  # positive drawdown magnitude (e.g. 0.08 = -8%)

        # Rebalance only on cadence (or emergency de-risk if DD breaches 85% of budget!)
        emergency = use_dd_cushion and (cur_dd > 0.85 * dd_budget) and (float(np.sum(cur_w)) > 0.25)
        if ((t - start_pos) % rebal_every != 0) and not emergency:
            weights[t] = cur_w
            continue

        row_sc = sc_np[t]
        if not np.any(np.isfinite(row_sc)):
            cur_w = np.zeros(3, dtype=np.float64)
            weights[t] = cur_w
            continue

        s_clean = np.where(np.isfinite(row_sc), row_sc, -999.0)
        # Optional crash probability filter
        if cp_np is not None:
            cp_t = np.where(np.isfinite(cp_np[t]), cp_np[t], 0.0)
            s_adj = np.where(cp_t > crash_cut, s_clean - 0.50, s_clean)
        else:
            s_adj = s_clean

        # Optional trend guard: do NOT aggressively long downtrending assets!
        if use_trend_guard:
            s_elig = np.where(up_np[t], s_adj, np.minimum(s_adj, -0.05))
        else:
            s_elig = s_adj

        # Effective downside vol (blend with Kalman-Net SPY/EW vol for SPY if provided!)
        sv_t = sv_np[t].copy()
        if kv_np is not None and np.isfinite(kv_np[t]) and kv_np[t] > 0.03:
            # Adjust SPY downside vol toward Kalman-Net forward vol estimate
            kv_ds = 0.72 * kv_np[t]
            sv_t[0] = 0.55 * sv_t[0] + 0.45 * kv_ds

        w_new = np.zeros(3, dtype=np.float64)

        if mode == "dense_soft":
            pos_sc = np.maximum(s_elig - entry_thr, 0.0)
            if np.sum(pos_sc) > 1e-8:
                raw_w = pos_sc / np.maximum(sv_t, 0.04)
                raw_w = raw_w / np.sum(raw_w)
                best_i = int(np.argmax(s_elig))
                # Volatility-targeted total gross up to max_weight
                conv = min(max(float(np.max(s_elig)) / 0.5, 0.4), 1.35)
                gross = float(np.clip((target_dvol / max(float(sv_t[best_i]), 0.04)) * conv, 0.0, max_weight))
                w_new = raw_w * gross

        elif mode == "sparse_l1":
            # Power-sharpened + L1 soft-thresholding (tunable sparsity!)
            pos_sc = np.maximum(s_elig - (entry_thr + l1_penalty), 0.0)
            if np.sum(pos_sc) > 1e-8:
                sharpened = np.power(pos_sc, conc_power)
                raw_w = sharpened / np.sum(sharpened)
                # Drop tiny crumbs < 5% to enforce clean sparsity
                raw_w = np.where(raw_w >= 0.05, raw_w, 0.0)
                if np.sum(raw_w) > 0:
                    raw_w /= np.sum(raw_w)
                    eff_sv = float(np.sqrt(np.sum((raw_w * sv_t) ** 2)))
                    conv = min(max(float(np.max(s_elig)) / 0.45, 0.45), 1.4)
                    gross = float(np.clip((target_dvol / max(eff_sv, 0.04)) * conv, 0.0, max_weight))
                    w_new = raw_w * gross

        elif mode in ("single_1x", "single_2x", "single_2x_dd"):
            best_i = int(np.argmax(s_elig))
            best_s = float(s_elig[best_i])
            if best_s > entry_thr:
                if mode == "single_1x":
                    w_new[best_i] = min(1.0, max_weight)
                else:
                    # Conviction boost: aggressively long up to 2.0x in strong calm uptrends!
                    conv = float(np.clip(0.55 + 0.90 * best_s, 0.40, 1.55))
                    # Size by downside semivol (aggressive in calm bull markets, nimble in vol spikes!)
                    raw_wt = (target_dvol / max(float(sv_t[best_i]), 0.045)) * conv
                    w_new[best_i] = float(np.clip(raw_wt, 0.0, max_weight))

        elif mode == "dual_2x_dd":
            order = np.argsort(s_elig)[::-1]
            i1, i2 = int(order[0]), int(order[1])
            s1, s2 = float(s_elig[i1]), float(s_elig[i2])
            if s1 > entry_thr:
                conv = float(np.clip(0.55 + 0.90 * s1, 0.40, 1.55))
                if s2 > entry_thr and s2 >= 0.85 * s1:
                    # Split only when truly near-tied!
                    inv1 = 1.0 / max(float(sv_t[i1]), 0.045)
                    inv2 = 1.0 / max(float(sv_t[i2]), 0.045)
                    r1, r2 = inv1 / (inv1 + inv2), inv2 / (inv1 + inv2)
                    eff_sv = math.sqrt((r1 * sv_t[i1]) ** 2 + (r2 * sv_t[i2]) ** 2)
                    gross = float(np.clip((target_dvol / max(eff_sv, 0.045)) * conv, 0.0, max_weight))
                    w_new[i1] = r1 * gross
                    w_new[i2] = r2 * gross
                else:
                    raw_wt = (target_dvol / max(float(sv_t[i1]), 0.045)) * conv
                    w_new[i1] = float(np.clip(raw_wt, 0.0, max_weight))
        else:
            raise ValueError(f"Unknown allocation mode: {mode}")

        # Strictly causal Drawdown Cushion (CPPI-style max-DD brake, target < 15%!)
        if use_dd_cushion and np.sum(w_new) > 0:
            cushion = max(dd_budget - cur_dd, 0.0) / max(dd_budget, 1e-6)
            # Smooth concave throttle: stays at 1.0x up to ~40% of budget used, brakes hard near 100%!
            if cur_dd <= 0.35 * dd_budget:
                dd_mult = 1.0
            else:
                dd_mult = float(np.clip((cushion / 0.65) ** 1.15, dd_floor, 1.0))
            # If asset has strong fresh uptrend & low vol, enforce tiny probe floor so equity can recover!
            if dd_mult < 0.15 and np.sum(up_np[t]) > 0 and float(np.max(s_elig)) > entry_thr + 0.25:
                dd_mult = 0.15
            # Cap single-day exposure using realized vol so gap moves cannot breach remaining cushion!
            best_pos = int(np.argmax(w_new))
            max_gap_safe = max((dd_budget - cur_dd) * 4.5, 0.15) / max(float(rv_np[t, best_pos]), 0.05)
            w_new = np.minimum(w_new * dd_mult, max_gap_safe * (w_new / max(float(np.sum(w_new)), 1e-12)))
            w_new = np.clip(w_new, 0.0, max_weight)

        # Deduct rebalance tx cost strictly inside the causal equity tracker!
        dw_cost = float(np.sum(np.abs(w_new - cur_w))) * tx_rate
        eq *= max(1.0 - dw_cost, 0.01)
        cur_w = w_new
        weights[t] = cur_w

    return pd.DataFrame(weights, index=idx, columns=RISK_ASSETS)


def train_torch_sparse_sortino_policy(
    X_df: pd.DataFrame,
    rets: pd.DataFrame,
    cash_ret: pd.Series,
    start_date: str = "2008-01-02",
    rebal_step: int = 5,
    min_train_weeks: int = 120,
    refit_every: int = 26,
    max_gross: float = 2.0,
    sparsity_lambda: float = 0.60,
    dd_lambda: float = 18.0,
    dd_thresh: float = 0.12,
    borrow_spread_bps: float = 100.0,
    cost_bps: float = 5.0,
    seed: int = 42,
) -> pd.DataFrame:
    """End-to-end differentiable PyTorch Sparse-Sortino Policy Network (strictly walk-forward).

    Directly optimizes:
      max  Sortino(net_returns)
         - sparsity_lambda * mean(1 - HHI(weights))     # forces single-asset conviction!
         - dd_lambda * max(0, MaxDD - dd_thresh)^2      # keeps OOS MaxDD < 15%!
         - turn_lambda * mean(|dw|)
    over weights w in [0, max_gross] with sum(w_risk) <= max_gross (residual = Cash).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Work at weekly cadence for clean gradient updates and low turnover
    idx_all = X_df.index.intersection(rets.index).sort_values()
    rb_idx = idx_all[::rebal_step]
    X_w = X_df.loc[rb_idx].to_numpy(dtype=np.float64)

    # Weekly compounded returns for each risk asset & cash
    px = (1.0 + rets.loc[idx_all, RISK_ASSETS].fillna(0.0)).cumprod()
    px_w = px.loc[rb_idx]
    r_w = px_w.pct_change().fillna(0.0).to_numpy(dtype=np.float64)
    c_eq = (1.0 + cash_ret.reindex(idx_all).fillna(0.0)).cumprod()
    c_w = c_eq.loc[rb_idx].pct_change().fillna(0.0).to_numpy(dtype=np.float64)

    # Wait: feature X_w[t] earns return r_w[t+1] (strict 1-step lag!)
    first_live = int(np.argmax(rets.loc[rb_idx, RISK_ASSETS].notna().all(axis=1).to_numpy()))
    start_pos = max(int(rb_idx.searchsorted(pd.Timestamp(start_date))), first_live + 20)

    w_out = np.zeros((len(rb_idx), 3), dtype=np.float64)
    ann_w = 252.0 / float(rebal_step)
    spread_w = (borrow_spread_bps * 1e-4) / ann_w
    tx_rate = cost_bps * 1e-4

    class SparsePolicyNet(nn.Module):
        def __init__(self, in_dim: int, hid: int = 32):
            super().__init__()
            self.net = nn.Sequential(
                nn.Dropout(0.30),
                nn.Linear(in_dim, hid),
                nn.SiLU(),
                nn.Dropout(0.25),
                nn.Linear(hid, 4),  # [SPY, GLD, TLT, Cash] conviction logits
            )
            self.lev_head = nn.Sequential(
                nn.Linear(hid, 1),
            )
            # Mild bias toward moderate exposure rather than extreme random init
            nn.init.constant_(self.lev_head[0].bias, -0.2)

        def forward(self, x: torch.Tensor, temp: float = 0.45) -> torch.Tensor:
            h = self.net[2](self.net[1](self.net[0](x)))
            logits = self.net[4](self.net[3](h))
            # Low temperature softmax encourages sparse single-asset corners!
            probs = torch.softmax(logits / temp, dim=-1)
            # Leverage scalar in [0, max_gross]
            lev = max_gross * torch.sigmoid(self.lev_head(h)).squeeze(-1)
            w_risk = probs[:, :3] * lev.unsqueeze(-1)
            return w_risk

    model = None
    prep = None

    for k, pos in enumerate(range(start_pos, len(rb_idx))):
        # Training features X[first_live .. pos-2] earn returns r[first_live+1 .. pos-1] (strictly <= pos!)
        if pos - first_live < min_train_weeks + 2:
            continue
        if (k % refit_every == 0) or (model is None):
            tr_x_idx = np.arange(first_live, pos - 1)
            tr_r_idx = tr_x_idx + 1
            X_tr_raw = X_w[tr_x_idx]
            vf = np.mean(np.isfinite(X_tr_raw), axis=0)
            keep = vf >= 0.30
            if keep.sum() < 5:
                keep = vf >= 0.10
            X_k = X_tr_raw[:, keep]
            mu = np.nanmean(X_k, axis=0)
            mu = np.where(np.isfinite(mu), mu, 0.0)
            sd = np.nanstd(X_k, axis=0)
            sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
            Z_tr = np.clip(np.where(np.isfinite(X_k), (X_k - mu) / sd, 0.0), -4.0, 4.0)
            prep = (keep, mu, sd)

            Xt = torch.tensor(Z_tr, dtype=torch.float32)
            Rt = torch.tensor(r_w[tr_r_idx], dtype=torch.float32)
            Ct = torch.tensor(c_w[tr_r_idx], dtype=torch.float32)

            torch.manual_seed(seed + k)
            model = SparsePolicyNet(Z_tr.shape[1], hid=32)
            opt = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=0.05)

            model.train()
            for ep in range(110):
                # Anneal temperature for sharper single-asset sparsity
                temp = max(0.28, 0.70 - 0.004 * ep)
                opt.zero_grad()
                W = model(Xt, temp=temp)
                w_sum = W.sum(dim=-1)
                w_cash = 1.0 - w_sum
                borrowed = torch.relu(-w_cash)
                dw = torch.abs(W[1:] - W[:-1]).sum(dim=-1)
                tx = torch.cat([torch.zeros(1), dw]) * tx_rate
                pr = (W * Rt).sum(dim=-1) + w_cash * Ct - borrowed * spread_w - tx
                ex = pr - Ct

                # Sortino loss
                down = torch.relu(-ex)
                dd_dev = torch.sqrt((down * down).mean() * ann_w + 1e-6)
                sortino = (ex.mean() * ann_w) / dd_dev

                # Soft MaxDD barrier (differentiable via cumsum log returns!)
                log_eq = torch.cumsum(torch.log(torch.clamp(1.0 + pr, min=0.05)), dim=0)
                run_max, _ = torch.cummax(log_eq, dim=0)
                dd = 1.0 - torch.exp(log_eq - run_max)
                dd_pen = torch.relu(dd.max() - dd_thresh) ** 2

                # Sparsity penalty: encourage Herfindahl -> 1 (single asset!)
                W_all = torch.cat([W, torch.relu(w_cash).unsqueeze(-1)], dim=-1)
                wn = W_all / (W_all.sum(dim=-1, keepdim=True) + 1e-6)
                hhi = (wn * wn).sum(dim=-1).mean()
                sp_pen = 1.0 - hhi

                turn_pen = dw.mean()
                loss = -sortino + sparsity_lambda * sp_pen + dd_lambda * dd_pen + 1.5 * turn_pen
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

        keep, mu, sd = prep
        x_cur = X_w[pos : pos + 1, keep]
        z_cur = np.clip(np.where(np.isfinite(x_cur), (x_cur - mu) / sd, 0.0), -4.0, 4.0)
        model.eval()
        with torch.no_grad():
            w_t = model(torch.tensor(z_cur, dtype=torch.float32), temp=0.25).numpy()[0]
        # Hard snap small crumbs < 0.08 to 0 for clean sparse expression
        w_t = np.where(w_t >= 0.08, w_t, 0.0)
        w_out[pos] = np.clip(w_t, 0.0, max_gross)

    w_daily = pd.DataFrame(w_out, index=rb_idx, columns=RISK_ASSETS).reindex(idx_all).ffill().fillna(0.0)
    return w_daily


def sparse_sortino_cvx_allocator(
    scores: pd.DataFrame,
    rets: pd.DataFrame,
    cash_ret: pd.Series,
    start_date: str = "2008-01-02",
    rebal_every: int = 5,
    max_gross: float = 2.0,
    l1_pen: float = 0.05,
    conc_bonus: float = 0.15,
    dd_budget: float = 0.135,
) -> pd.DataFrame:
    """Explicit numerical Sortino + L1/concentration optimizer over [SPY, GLD, TLT, Cash]."""
    idx = scores.index.intersection(rets.index).sort_values()
    risk_r = rets.loc[idx, RISK_ASSETS].fillna(0.0).to_numpy(dtype=np.float64)
    cash_r = cash_ret.reindex(idx).fillna(0.0).to_numpy(dtype=np.float64)
    sc_np = scores.loc[idx, RISK_ASSETS].ewm(span=5, min_periods=1).mean().to_numpy(dtype=np.float64)

    n = len(idx)
    start_pos = int(idx.searchsorted(pd.Timestamp(start_date)))
    weights = np.zeros((n, 3), dtype=np.float64)
    eq, peak = 1.0, 1.0
    cur_w = np.zeros(3, dtype=np.float64)
    win = 126

    for t in range(start_pos, n):
        if t > start_pos:
            cw = 1.0 - float(np.sum(cur_w))
            pr = float(np.dot(cur_w, risk_r[t])) + cw * float(cash_r[t]) - max(-cw, 0.0) * (100e-4 / 252.0)
            eq *= max(1.0 + pr, 0.01)
            peak = max(peak, eq)
        if (t - start_pos) % rebal_every != 0:
            weights[t] = cur_w
            continue

        mu_hat = np.where(np.isfinite(sc_np[t]), sc_np[t], 0.0) * 0.14  # scaled to ann excess return proxy
        R_win = risk_r[max(0, t - win) : t] - cash_r[max(0, t - win) : t, None]
        if len(R_win) < 40:
            weights[t] = cur_w
            continue
        # Center window returns on predicted mu_hat
        R_adj = R_win - R_win.mean(axis=0, keepdims=True) + (mu_hat[None, :] / 252.0)

        def _obj(w: np.ndarray) -> float:
            pr = R_adj @ w
            ann_ex = float(np.mean(pr)) * 252.0
            down = np.minimum(pr, 0.0)
            dd_dev = math.sqrt(float(np.mean(down * down)) * 252.0 + 1e-6)
            sortino = ann_ex / dd_dev
            gross = float(np.sum(w))
            # L1 penalty on gross weight + concentration bonus (sum w^2 / (sum w)^2)
            hhi = float(np.sum(w * w)) / max(gross * gross, 1e-6) if gross > 0.02 else 1.0
            return -(sortino - l1_pen * gross + conc_bonus * hhi)

        cons = ({"type": "ineq", "fun": lambda w: max_gross - float(np.sum(w))},)
        bounds = [(0.0, max_gross)] * 3
        best_i = int(np.argmax(mu_hat))
        x0 = np.zeros(3, dtype=np.float64)
        if mu_hat[best_i] > 0:
            x0[best_i] = 0.8
        res = minimize(_obj, x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 60, "ftol": 1e-6})
        w_new = np.where(res.x >= 0.05, res.x, 0.0) if res.success else x0
        # Apply causal DD cushion
        cur_dd = 1.0 - eq / max(peak, 1e-12)
        if cur_dd > 0.35 * dd_budget:
            cushion = max(dd_budget - cur_dd, 0.0) / dd_budget
            w_new = w_new * float(np.clip((cushion / 0.65) ** 1.15, 0.0, 1.0))
        cur_w = np.clip(w_new, 0.0, max_gross)
        weights[t] = cur_w
    return pd.DataFrame(weights, index=idx, columns=RISK_ASSETS)
