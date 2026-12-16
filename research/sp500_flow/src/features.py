"""Vectorized, strictly causal multi-scale feature engineering for S&P 500 flow."""

from __future__ import annotations

import logging
import pickle
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import ndtr

from .data import CACHE_DIR, MarketPanel

logger = logging.getLogger("sp500_flow.features")

FEATURE_GROUPS: dict[str, list[str]] = {}


def _xsec_zscore(df: pd.DataFrame) -> pd.DataFrame:
    mu = df.mean(axis=1)
    sd = df.std(axis=1).replace(0.0, np.nan)
    return df.sub(mu, axis=0).div(sd, axis=0).clip(-5.0, 5.0)


def _rolling_cov_var_corr(
    x: pd.DataFrame, y: pd.DataFrame, window: int, min_periods: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute rolling cov(x, y), var(y), and corr(x, y) across all columns."""
    xm = x.rolling(window, min_periods=min_periods).mean()
    ym = y.rolling(window, min_periods=min_periods).mean()
    xym = (x * y).rolling(window, min_periods=min_periods).mean()
    xxm = (x * x).rolling(window, min_periods=min_periods).mean()
    yym = (y * y).rolling(window, min_periods=min_periods).mean()

    cov = xym - xm * ym
    var_x = (xxm - xm * xm).clip(lower=0.0)
    var_y = (yym - ym * ym).clip(lower=0.0)
    denom = np.sqrt(var_x * var_y).replace(0.0, np.nan)
    corr = (cov / denom).clip(-1.0, 1.0)
    return cov, var_y, corr


def _leave_one_out_group_mean(df: pd.DataFrame, groups: pd.Series, min_peers: int = 3) -> pd.DataFrame:
    """Fast vectorized leave-one-out cross-sectional group mean."""
    g_vals = groups.reindex(df.columns)
    arr = df.values.astype(np.float64)
    out = np.full_like(arr, np.nan)
    valid = np.isfinite(arr)
    for grp in g_vals.dropna().unique():
        cols = np.where((g_vals == grp).values)[0]
        if len(cols) < min_peers:
            continue
        sub = arr[:, cols]
        sub_valid = valid[:, cols]
        cnt = sub_valid.sum(axis=1, keepdims=True)
        tot = np.nansum(sub, axis=1, keepdims=True)
        loo_cnt = cnt - sub_valid.astype(np.int64)
        loo_sum = tot - np.where(sub_valid, sub, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            loo_mean = np.where(loo_cnt >= (min_peers - 1), loo_sum / np.maximum(1, loo_cnt), np.nan)
        out[:, cols] = loo_mean
    return pd.DataFrame(out, index=df.index, columns=df.columns, dtype=np.float32)


def _compute_causal_spectral_pca_flow(
    bvc_day: pd.DataFrame,
    refit_step: int = 21,
    train_win: int = 252,
    n_components: int = 3,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Causal rolling PCA on daily BVC signed flow matrix.

    At each refit date t, fits SVD strictly on [t - train_win, t - 1] (zero lookahead)
    and projects days [t, t + refit_step - 1] to extract idiosyncratic flow residuals,
    PC1 flow beta, and market-wide Flow Absorption Ratio.
    """
    dates = bvc_day.index
    cols = bvc_day.columns
    n_days, n_stocks = bvc_day.shape

    # Cross-sectionally standardize each day's BVC flow so high-turnover names don't dominate SVD
    mat = bvc_day.values.astype(np.float64)
    row_mean = np.nanmean(mat, axis=1, keepdims=True)
    row_std = np.nanstd(mat, axis=1, keepdims=True)
    row_std = np.where(row_std < 1e-8, 1.0, row_std)
    z_mat = np.clip((mat - row_mean) / row_std, -5.0, 5.0)

    idio_mat = np.full((n_days, n_stocks), np.nan, dtype=np.float32)
    pc1_score = np.full(n_days, np.nan, dtype=np.float64)
    abs_ratio_1 = np.full(n_days, np.nan, dtype=np.float64)
    abs_ratio_3 = np.full(n_days, np.nan, dtype=np.float64)

    for t in range(train_win, n_days, refit_step):
        win = z_mat[t - train_win : t]
        # Keep stocks with >= 60% valid days in trailing window
        valid_counts = np.isfinite(win).sum(axis=0)
        active = valid_counts >= int(0.6 * train_win)
        if active.sum() < 50:
            continue
        w_sub = np.where(np.isfinite(win[:, active]), win[:, active], 0.0)
        # Demean columns in training window
        col_mu = w_sub.mean(axis=0, keepdims=True)
        w_c = w_sub - col_mu
        # Thin SVD: W_c (252 x N_active) -> Vh (k x N_active)
        try:
            _, s, vt = np.linalg.svd(w_c, full_matrices=False)
        except np.linalg.LinAlgError:
            continue
        tot_var = float(np.sum(s ** 2))
        if tot_var <= 1e-12:
            continue
        ar1 = float((s[0] ** 2) / tot_var)
        ar3 = float(np.sum(s[:n_components] ** 2) / tot_var)
        v_k = vt[:n_components].T  # (N_active, k)
        # Orient PC1 so average loading is positive
        if v_k[:, 0].mean() < 0:
            v_k[:, 0] = -v_k[:, 0]

        end_t = min(n_days, t + refit_step)
        for d in range(t, end_t):
            abs_ratio_1[d] = ar1
            abs_ratio_3[d] = ar3
            row = z_mat[d, active]
            ok = np.isfinite(row)
            if ok.sum() < 50:
                continue
            r_clean = np.where(ok, row, 0.0) - col_mu[0]
            factors = r_clean @ v_k  # (k,)
            recon = factors @ v_k.T
            resid = r_clean - recon
            resid[~ok] = np.nan
            idio_mat[d, active] = resid.astype(np.float32)
            pc1_score[d] = float(factors[0])

    idio_df = pd.DataFrame(idio_mat, index=dates, columns=cols, dtype=np.float32)
    pc1_ser = pd.Series(pc1_score, index=dates, dtype=np.float64)

    # Rolling sums of idiosyncratic flow + rolling beta to PC1
    out_stock: dict[str, pd.DataFrame] = {}
    for w in (21, 63, 126):
        out_stock[f"f3_idio_bvc_{w}"] = idio_df.rolling(w, min_periods=max(10, w // 2)).mean().astype(np.float32)

    # Flow beta to PC1 over 126d
    z_df = pd.DataFrame(z_mat, index=dates, columns=cols, dtype=np.float64)
    pc1_df = pd.DataFrame(np.repeat(pc1_ser.values[:, None], n_stocks, axis=1), index=dates, columns=cols)
    cov_p, var_p, _ = _rolling_cov_var_corr(z_df, pc1_df, 126, 60)
    out_stock["f3_flow_beta_pc1"] = (cov_p / var_p.replace(0.0, np.nan)).clip(-3.0, 3.0).astype(np.float32)

    mkt_spectral = pd.DataFrame(
        {
            "flow_absorption_pc1": abs_ratio_1,
            "flow_absorption_pc1_3": abs_ratio_3,
            "flow_pc1_factor": pc1_score,
        },
        index=dates,
    )
    return out_stock, mkt_spectral


@dataclass
class FeatureBundle:
    features: dict[str, pd.DataFrame]
    group_map: dict[str, str]
    mkt_spectral: pd.DataFrame


def build_feature_bundle(panel: MarketPanel, use_cache: bool = True) -> FeatureBundle:
    """Compute all 5 feature families across 8,041 x 503 panel and cache weekly/full bundle."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / "feature_bundle_weekly.pkl"
    if use_cache and cache_file.exists():
        logger.info("Loading cached weekly FeatureBundle from %s", cache_file)
        with cache_file.open("rb") as fh:
            return pickle.load(fh)

    t0 = time.time()
    logger.info("Building full vectorized feature matrices (8041 x 503)...")

    close = panel.close.astype(np.float64)
    open_p = panel.open.astype(np.float64)
    high = panel.high.astype(np.float64)
    low = panel.low.astype(np.float64)
    vol = panel.volume.astype(np.float64)  # NaN where volume <= 0
    shares = panel.constituents["shares_outstanding"].reindex(panel.symbols).astype(np.float64).values

    prev_close = close.shift(1)
    ret_1d = close / prev_close - 1.0
    sign_1d = np.sign(ret_1d)
    dollar_vol = close * vol
    typical_px = (high + low + close) / 3.0

    # --- F0: Raw Nashboard Definitions (uses static shares_outstanding S_T) ---
    rel_vol_pct = (vol / shares[None, :]) * 100.0
    signed_flow_pct = sign_1d * rel_vol_pct

    features: dict[str, pd.DataFrame] = {}
    group_map: dict[str, str] = {}

    def _add(name: str, df: pd.DataFrame, group: str) -> None:
        features[name] = df.astype(np.float32)
        group_map[name] = group

    for w in (3, 5, 10, 21, 63, 126, 252):
        mp = max(2, w // 2)
        net_f = signed_flow_pct.rolling(w, min_periods=mp).sum()
        gross_f = rel_vol_pct.rolling(w, min_periods=mp).sum()
        _add(f"f0_net_flow_{w}", net_f, "F0_raw_nashboard")
        _add(f"f0_abs_flow_{w}", net_f.abs(), "F0_raw_nashboard")
        _add(f"f0_gross_turn_{w}", gross_f, "F0_raw_nashboard")
        _add(f"f0_up_frac_{w}", (ret_1d > 0).astype(float).rolling(w, min_periods=mp).mean(), "F0_raw_nashboard")

    # --- F1: Drift-Free / S_T-Invariant Clean Flow ---
    eps = 1e-9
    med_vol_252 = vol.rolling(252, min_periods=100).median().replace(0.0, np.nan)
    vol_ratio_day = (vol / med_vol_252).clip(upper=20.0)
    log_vol = np.log(vol.clip(lower=1.0))
    log_vol_z_day = (log_vol - log_vol.rolling(252, min_periods=100).mean()) / (
        log_vol.rolling(252, min_periods=100).std().replace(0.0, np.nan)
    )
    signed_vol_ratio_day = sign_1d * vol_ratio_day
    up_vr = vol_ratio_day.where(ret_1d > 0, 0.0)
    dn_vr = vol_ratio_day.where(ret_1d < 0, 0.0)
    up_cnt = (ret_1d > 0).astype(float)
    dn_cnt = (ret_1d < 0).astype(float)

    for w in (5, 10, 21, 63, 126, 252):
        mp = max(3, w // 2)
        sum_signed = (sign_1d * vol).rolling(w, min_periods=mp).sum()
        sum_gross = vol.rolling(w, min_periods=mp).sum()
        ntg = sum_signed / (sum_gross + eps)
        _add(f"f1_net_to_gross_{w}", ntg, "F1_clean_flow")

        vw_ret = (vol * ret_1d).rolling(w, min_periods=mp).sum() / (sum_gross + eps)
        _add(f"f1_vol_wret_{w}", vw_ret, "F1_clean_flow")

        cum_ret_w = close / close.shift(w) - 1.0
        _add(f"f1_flow_price_div_{w}", _xsec_zscore(ntg) - _xsec_zscore(cum_ret_w), "F1_clean_flow")

    for w in (5, 21, 63, 126):
        mp = max(3, w // 2)
        _add(f"f1_rel_vol_ratio_{w}", vol_ratio_day.rolling(w, min_periods=mp).mean(), "F1_clean_flow")

    for w in (5, 21, 63):
        mp = max(3, w // 2)
        _add(f"f1_log_vol_z_{w}", log_vol_z_day.rolling(w, min_periods=mp).mean(), "F1_clean_flow")

    for w in (21, 63, 126, 252):
        mp = max(10, w // 2)
        mean_up_vr = up_vr.rolling(w, min_periods=mp).sum() / (up_cnt.rolling(w, min_periods=mp).sum() + 1.0)
        mean_dn_vr = dn_vr.rolling(w, min_periods=mp).sum() / (dn_cnt.rolling(w, min_periods=mp).sum() + 1.0)
        asym = np.log((mean_up_vr + 0.05) / (mean_dn_vr + 0.05))
        _add(f"f1_up_down_vol_asym_{w}", asym, "F1_clean_flow")

    _add("f1_flow_accel_21_126", features["f1_net_to_gross_21"] - features["f1_net_to_gross_126"], "F1_clean_flow")
    _add("f1_flow_accel_63_252", features["f1_net_to_gross_63"] - features["f1_net_to_gross_252"], "F1_clean_flow")
    _, _, persist_63 = _rolling_cov_var_corr(signed_vol_ratio_day, signed_vol_ratio_day.shift(1), 63, 30)
    _add("f1_flow_persist_63", persist_63, "F1_clean_flow")

    # --- F2: Microstructure & Order-Flow Proxies (S_T-free) ---
    hl_range = (high - low).replace(0.0, np.nan)
    clv = ((2.0 * close - high - low) / hl_range).clip(-1.0, 1.0).fillna(0.0)
    sigma_21 = ret_1d.rolling(21, min_periods=10).std().clip(lower=0.002)
    bvc_sign = 2.0 * pd.DataFrame(
        ndtr((ret_1d / sigma_21).fillna(0.0).values),
        index=close.index,
        columns=close.columns,
    ) - 1.0
    bvc_day = bvc_sign * vol_ratio_day

    # Cross-sectionally normalized dollar volume for stationary Amihud ratio
    xsec_med_dvol = dollar_vol.median(axis=1).replace(0.0, np.nan)
    rel_dvol = dollar_vol.div(xsec_med_dvol, axis=0).clip(lower=1e-4)
    amihud_day = np.log1p((ret_1d.abs() * 100.0) / rel_dvol)

    for w in (21, 63, 126, 252):
        mp = max(10, w // 2)
        cmf_w = (clv * vol).rolling(w, min_periods=mp).sum() / (vol.rolling(w, min_periods=mp).sum() + eps)
        _add(f"f2_cmf_{w}", cmf_w, "F2_microstructure_flow")

        vwap_w = (typical_px * vol).rolling(w, min_periods=mp).sum() / (vol.rolling(w, min_periods=mp).sum() + eps)
        _add(f"f2_vwap_dist_{w}", (close - vwap_w) / vwap_w.replace(0.0, np.nan), "F2_microstructure_flow")

    for w in (10, 21, 63, 126, 252):
        mp = max(5, w // 2)
        bvc_sum = bvc_day.rolling(w, min_periods=mp).sum()
        vr_sum = vol_ratio_day.rolling(w, min_periods=mp).sum()
        _add(f"f2_bvc_ntg_{w}", bvc_sum / (vr_sum + eps), "F2_microstructure_flow")
        _add(f"f2_bvc_sum_{w}", bvc_sum / w, "F2_microstructure_flow")

    for w in (21, 63, 126):
        _add(f"f2_amihud_{w}", amihud_day.rolling(w, min_periods=max(10, w // 2)).mean(), "F2_microstructure_flow")
    _add("f2_amihud_delta_21_126", features["f2_amihud_21"] - features["f2_amihud_126"], "F2_microstructure_flow")

    for w in (63, 126):
        cov_k, var_k, _ = _rolling_cov_var_corr(ret_1d * 100.0, bvc_day, w, w // 2)
        _add(f"f2_kyle_lambda_{w}", (cov_k / (var_k + 0.05)).clip(-5.0, 5.0), "F2_microstructure_flow")
        _, _, corr_vr = _rolling_cov_var_corr(log_vol_z_day, ret_1d, w, w // 2)
        _, _, corr_va = _rolling_cov_var_corr(log_vol_z_day, ret_1d.abs(), w, w // 2)
        _add(f"f2_vol_ret_corr_{w}", corr_vr, "F2_microstructure_flow")
        _add(f"f2_vol_absret_corr_{w}", corr_va, "F2_microstructure_flow")

    # Volume-weighted skewness proxy over 63d
    vw_mu63 = features["f1_vol_wret_63"].astype(np.float64)
    centered = ret_1d - vw_mu63
    v_sum63 = vol.rolling(63, min_periods=30).sum() + eps
    vw_var63 = (vol * (centered ** 2)).rolling(63, min_periods=30).sum() / v_sum63
    vw_m3_63 = (vol * (centered ** 3)).rolling(63, min_periods=30).sum() / v_sum63
    _add("f2_vol_wskew_63", (vw_m3_63 / (vw_var63.clip(lower=1e-10) ** 1.5)).clip(-5.0, 5.0), "F2_microstructure_flow")

    # --- F3: Network / Sector Spillover / Spectral PCA / Bandpass Flow ---
    sectors = panel.sector_series
    sub_ind = panel.constituents["sub_industry"].reindex(panel.symbols)

    for w in (21, 63, 126):
        ntg_df = features[f"f1_net_to_gross_{w}"]
        peer_ntg = _leave_one_out_group_mean(ntg_df, sectors, min_peers=5)
        _add(f"f3_peer_ntg_{w}", peer_ntg, "F3_network_spectral_flow")
        _add(f"f3_sec_rel_ntg_{w}", ntg_df - peer_ntg, "F3_network_spectral_flow")

    _add("f3_peer_bvc_63", _leave_one_out_group_mean(features["f2_bvc_ntg_63"], sectors, min_peers=5), "F3_network_spectral_flow")
    _add("f3_sec_rel_cmf_63", features["f2_cmf_63"] - _leave_one_out_group_mean(features["f2_cmf_63"], sectors, min_peers=5), "F3_network_spectral_flow")
    _add("f3_sec_rel_vwap_126", features["f2_vwap_dist_126"] - _leave_one_out_group_mean(features["f2_vwap_dist_126"], sectors, min_peers=5), "F3_network_spectral_flow")
    _add("f3_sec_rel_asym_63", features["f1_up_down_vol_asym_63"] - _leave_one_out_group_mean(features["f1_up_down_vol_asym_63"], sectors, min_peers=5), "F3_network_spectral_flow")
    _add("f3_subind_ntg_63", _leave_one_out_group_mean(features["f1_net_to_gross_63"], sub_ind, min_peers=3), "F3_network_spectral_flow")

    # Multi-resolution Bandpass (Wavelet-like Difference-of-EMAs) BVC flow
    ema5 = bvc_day.ewm(span=5, min_periods=3).mean()
    ema21 = bvc_day.ewm(span=21, min_periods=10).mean()
    ema63 = bvc_day.ewm(span=63, min_periods=30).mean()
    ema126 = bvc_day.ewm(span=126, min_periods=60).mean()
    ema252 = bvc_day.ewm(span=252, min_periods=120).mean()
    _add("f3_band_5_21", ema5 - ema21, "F3_network_spectral_flow")
    _add("f3_band_21_63", ema21 - ema63, "F3_network_spectral_flow")
    _add("f3_band_63_126", ema63 - ema126, "F3_network_spectral_flow")
    _add("f3_band_126_252", ema126 - ema252, "F3_network_spectral_flow")

    # Causal rolling Spectral PCA flow
    pca_feats, mkt_spectral = _compute_causal_spectral_pca_flow(bvc_day, refit_step=21, train_win=252, n_components=3)
    for k, df in pca_feats.items():
        _add(k, df, "F3_network_spectral_flow")

    # --- F4: Pure Price, Volatility, Size & Nashboard Ichimoku Controls ---
    for w in (5, 21, 63, 126, 252):
        _add(f"f4_ret_{w}", close / close.shift(w) - 1.0, "F4_price_controls")
    _add("f4_mom_12_1", close.shift(21) / close.shift(252) - 1.0, "F4_price_controls")
    _add("f4_mom_6_1", close.shift(21) / close.shift(126) - 1.0, "F4_price_controls")

    for w in (21, 63, 252):
        _add(f"f4_vol_{w}", ret_1d.rolling(w, min_periods=max(10, w // 2)).std() * np.sqrt(252.0), "F4_price_controls")
    _add("f4_vol_ratio_21_252", features["f4_vol_21"] / features["f4_vol_252"].replace(0.0, np.nan), "F4_price_controls")

    neg_ret = ret_1d.where(ret_1d < 0, 0.0)
    _add("f4_downvol_63", np.sqrt((neg_ret ** 2).rolling(63, min_periods=30).mean() * 252.0), "F4_price_controls")
    _add("f4_skew_63", ret_1d.rolling(63, min_periods=30).skew().clip(-5.0, 5.0), "F4_price_controls")

    roll_max_252 = close.rolling(252, min_periods=120).max()
    _add("f4_dist_52w_high", close / roll_max_252.replace(0.0, np.nan) - 1.0, "F4_price_controls")
    _add("f4_max_dd_252", (close / roll_max_252.replace(0.0, np.nan) - 1.0).rolling(252, min_periods=120).min(), "F4_price_controls")

    # Market beta (252d vs equal-weight universe)
    mkt_ew = ret_1d.mean(axis=1)
    mkt_df = pd.DataFrame(np.repeat(mkt_ew.values[:, None], len(panel.symbols), axis=1), index=close.index, columns=close.columns)
    cov_b, var_m, _ = _rolling_cov_var_corr(ret_1d, mkt_df, 252, 120)
    _add("f4_beta_252", (cov_b / var_m.replace(0.0, np.nan)).clip(-2.0, 5.0), "F4_price_controls")

    # Point-in-time dollar-volume size proxy (strictly causal)
    _add("f4_log_dvol_63", np.log1p(dollar_vol.rolling(63, min_periods=30).mean().clip(lower=0.0)), "F4_price_controls")

    # RSI-14
    delta = close - prev_close
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, min_periods=14).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, min_periods=14).mean()
    rs = gain / loss.replace(0.0, np.nan)
    _add("f4_rsi_14", 100.0 - (100.0 / (1.0 + rs)), "F4_price_controls")

    # Nashboard Tab 4 Ichimoku (9 / 26 / 52) & Up-bar 90th-percentile density
    tenkan = 0.5 * (high.rolling(9, min_periods=9).max() + low.rolling(9, min_periods=9).min())
    kijun = 0.5 * (high.rolling(26, min_periods=26).max() + low.rolling(26, min_periods=26).min())
    senkou_a = (0.5 * (tenkan + kijun)).shift(26)
    senkou_b = (0.5 * (high.rolling(52, min_periods=52).max() + low.rolling(52, min_periods=52).min())).shift(26)
    cloud_mid = 0.5 * (senkou_a + senkou_b)
    _add("f4_ichimoku_cloud_dist", (close - cloud_mid) / close.replace(0.0, np.nan), "F4_price_controls")
    _add("f4_ichimoku_tk_diff", (tenkan - kijun) / close.replace(0.0, np.nan), "F4_price_controls")

    p90_thresh = ret_1d.shift(1).rolling(252, min_periods=120).quantile(0.90)
    up_p90 = (ret_1d > p90_thresh).astype(float)
    _add("f4_upbar_p90_cnt_63", up_p90.rolling(63, min_periods=30).mean(), "F4_price_controls")

    # Sample weekly (every 5 trading days) for fast ML/audit caching while retaining exact values
    sample_idx = panel.dates[::5]
    weekly_features = {k: df.loc[sample_idx].copy() for k, df in features.items()}

    bundle = FeatureBundle(
        features=weekly_features,
        group_map=group_map,
        mkt_spectral=mkt_spectral,
    )
    with cache_file.open("wb") as fh:
        pickle.dump(bundle, fh, protocol=pickle.HIGHEST_PROTOCOL)

    logger.info("Built & cached %d features on %d weekly dates in %.1fs", len(weekly_features), len(sample_idx), time.time() - t0)
    return bundle


def get_feature_sets(group_map: dict[str, str]) -> dict[str, list[str]]:
    """Return canonical ablation feature subsets (C_all_flow_only excludes Amihud size proxy)."""
    f0 = sorted([k for k, g in group_map.items() if g == "F0_raw_nashboard"])
    f1 = sorted([k for k, g in group_map.items() if g == "F1_clean_flow"])
    f2 = sorted([k for k, g in group_map.items() if g == "F2_microstructure_flow"])
    f2_no_amihud = [k for k in f2 if not k.startswith("f2_amihud")]
    f3 = sorted([k for k, g in group_map.items() if g == "F3_network_spectral_flow"])
    f4 = sorted([k for k, g in group_map.items() if g == "F4_price_controls"])
    return {
        "F0_raw_nashboard": f0,
        "A_price_only": f4,
        "B_clean_flow_only": f1,
        "C_all_flow_only": f1 + f2_no_amihud + f3,
        "D_price_plus_clean_flow": f4 + f1,
        "E_full_engineered": f4 + f1 + f2 + f3,
    }
