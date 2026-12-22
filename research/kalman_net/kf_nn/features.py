"""Strictly causal feature engineering for single-asset and multivariate Kalman-Net.

Every value at index t depends strictly on data at indices <= t (Rule R1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .data import causal_ewma_var_1d, causal_ewma_var_2d

SINGLE_BASE_FEATURE_NAMES = [
    "r_scaled",
    "r_raw_clip",
    "abs_r_scaled",
    "log_vol_5",
    "log_vol_20",
    "log_vol_60",
    "vol_ratio_5_20",
    "vol_ratio_20_60",
    "mean_20_scaled",
    "skew_20",
    "parkinson_20_scaled",
]

SINGLE_FLOW_FEATURE_NAMES = [
    "ntg_21",
    "log_rel_vol_21",
    "cmf_21",
]


def _rolling_skew_1d(x: np.ndarray, window: int = 20) -> np.ndarray:
    s = pd.Series(x)
    sk = s.rolling(window, min_periods=max(6, window // 2)).skew()
    return np.clip(sk.fillna(0.0).to_numpy(dtype=np.float64), -5.0, 5.0)


def build_single_static_features(
    close: np.ndarray,
    high: np.ndarray | None = None,
    low: np.ndarray | None = None,
    volume: np.ndarray | None = None,
    ewma_hls: tuple[int, int, int] = (5, 20, 60),
    include_flow: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Build strictly causal single-asset static features (T, D_static).

    Returns:
        feats: (T, D_static) float64 array (NaN replaced with 0 only after warm-up; valid mask handles burn-in)
        ewma_var_20: (T,) float64 causal EWMA variance (hl=20)
        r: (T,) float64 log returns
        names: feature names list
    """
    n = len(close)
    c64 = np.asarray(close, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        y = np.where(c64 > 0, np.log(c64), np.nan)
    r = np.full(n, np.nan, dtype=np.float64)
    r[1:] = y[1:] - y[:-1]

    _v5 = causal_ewma_var_1d(r, ewma_hls[0])
    _v20 = causal_ewma_var_1d(r, ewma_hls[1])
    _v60 = causal_ewma_var_1d(r, ewma_hls[2])
    v5 = np.where(np.isfinite(_v5), _v5, 1e-4)
    v20 = np.where(np.isfinite(_v20), _v20, 1e-4)
    v60 = np.where(np.isfinite(_v60), _v60, 1e-4)

    s5 = np.sqrt(np.maximum(v5, 1e-10))
    s20 = np.sqrt(np.maximum(v20, 1e-10))
    s60 = np.sqrt(np.maximum(v60, 1e-10))

    r_clean = np.where(np.isfinite(r), r, 0.0)
    r_scaled = np.clip(r_clean / s20, -8.0, 8.0)
    r_raw_clip = np.clip(r_clean, -0.25, 0.25)
    abs_r_scaled = np.clip(np.abs(r_clean) / s20, 0.0, 8.0)

    log_vol_5 = np.log(s5)
    log_vol_20 = np.log(s20)
    log_vol_60 = np.log(s60)
    vol_ratio_5_20 = np.clip(log_vol_5 - log_vol_20, -2.5, 2.5)
    vol_ratio_20_60 = np.clip(log_vol_20 - log_vol_60, -2.5, 2.5)

    r_ser = pd.Series(r_clean)
    mean_20 = r_ser.rolling(20, min_periods=5).mean().to_numpy(dtype=np.float64)
    mean_20_scaled = np.clip(mean_20 / s20, -5.0, 5.0)
    skew_20 = _rolling_skew_1d(r_clean, 20)

    # Parkinson intraday range proxy (strictly causal)
    if high is not None and low is not None:
        h64 = np.asarray(high, dtype=np.float64)
        l64 = np.asarray(low, dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            ok_hl = (h64 > 0) & (l64 > 0) & (h64 >= l64)
            hl_rng = np.where(ok_hl, np.log(h64 / l64) / np.sqrt(4.0 * np.log(2.0)), np.abs(r_clean))
    else:
        hl_rng = np.abs(r_clean)
    park_20 = pd.Series(np.where(np.isfinite(hl_rng), hl_rng, 0.0)).rolling(20, min_periods=5).mean().to_numpy(dtype=np.float64)
    park_20_scaled = np.clip(park_20 / s20, 0.0, 6.0)

    cols = [
        r_scaled,
        r_raw_clip,
        abs_r_scaled,
        log_vol_5,
        log_vol_20,
        log_vol_60,
        vol_ratio_5_20,
        vol_ratio_20_60,
        mean_20_scaled,
        skew_20,
        park_20_scaled,
    ]
    names = list(SINGLE_BASE_FEATURE_NAMES)

    if include_flow and volume is not None:
        v64 = np.asarray(volume, dtype=np.float64)
        v_pos = np.where(np.isfinite(v64) & (v64 > 0), v64, np.nan)
        v_zero = np.where(np.isfinite(v_pos), v_pos, 0.0)
        # 1. Clean directional efficiency: sum_21(sign(r) * vol) / sum_21(vol)  (static-shares invariant!)
        signed_v = np.sign(r_clean) * v_zero
        num_ntg = pd.Series(signed_v).rolling(21, min_periods=5).sum().to_numpy(dtype=np.float64)
        den_ntg = pd.Series(v_zero).rolling(21, min_periods=5).sum().to_numpy(dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            ntg_21 = np.where(den_ntg > 0, num_ntg / den_ntg, 0.0)
        ntg_21 = np.clip(np.nan_to_num(ntg_21, nan=0.0), -1.0, 1.0)

        # 2. Abnormal turnover: log(mean_21(vol) / median_252(vol))  (static-shares invariant!)
        v_ser = pd.Series(v_pos)
        v_ma21 = v_ser.rolling(21, min_periods=5).mean().to_numpy(dtype=np.float64)
        v_med252 = v_ser.rolling(252, min_periods=21).median().to_numpy(dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            rel_vol = np.where((v_ma21 > 0) & (v_med252 > 0), np.log(v_ma21 / v_med252), 0.0)
        rel_vol = np.clip(np.nan_to_num(rel_vol, nan=0.0), -3.0, 3.0)

        # 3. Chaikin Money Flow (21d, static-shares invariant!)
        if high is not None and low is not None:
            h64 = np.asarray(high, dtype=np.float64)
            l64 = np.asarray(low, dtype=np.float64)
            spread = h64 - l64
            with np.errstate(invalid="ignore", divide="ignore"):
                mfm = np.where(spread > 0, ((c64 - l64) - (h64 - c64)) / spread, 0.0)
            mfm = np.clip(np.nan_to_num(mfm, nan=0.0), -1.0, 1.0)
            num_cmf = pd.Series(mfm * v_zero).rolling(21, min_periods=5).sum().to_numpy(dtype=np.float64)
            with np.errstate(invalid="ignore", divide="ignore"):
                cmf_21 = np.where(den_ntg > 0, num_cmf / den_ntg, 0.0)
            cmf_21 = np.clip(np.nan_to_num(cmf_21, nan=0.0), -1.0, 1.0)
        else:
            cmf_21 = np.zeros(n, dtype=np.float64)

        cols.extend([ntg_21, rel_vol, cmf_21])
        names.extend(SINGLE_FLOW_FEATURE_NAMES)

    feats = np.stack(cols, axis=1).astype(np.float64)
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return feats, v20, r, names


def compute_rolling_pca_loadings(
    r_mat: np.ndarray,
    K: int = 3,
    W: int = 126,
    M: int = 21,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal rolling PCA loadings Lam_t (T, N, K), refreshed every M bars.

    At time t, uses only r_mat[max(0, t-W+1) : t+1]. Sign- and order-aligned to previous Lam.
    Returns:
        lam_seq: (T, N, K) orthonormal loadings at each step t
        refresh_mask: (T,) bool indicating when Lam_t changed from Lam_{t-1}
        eigvals_seq: (T, K) top K eigenvalues of rolling correlation matrix at t
        expl_var_seq: (T,) fraction of correlation trace explained by top K eigenvalues
    """
    t_len, n_assets = r_mat.shape
    lam_seq = np.zeros((t_len, n_assets, K), dtype=np.float64)
    refresh_mask = np.zeros(t_len, dtype=bool)
    eigvals_seq = np.zeros((t_len, K), dtype=np.float64)
    expl_var_seq = np.zeros(t_len, dtype=np.float64)

    # Fallback orthonormal basis before W bars accumulate
    eye_k = np.eye(n_assets, K, dtype=np.float64)
    # Use deterministic equal-weighted first factor + orthogonalized vectors for warm-up
    u0 = np.ones((n_assets, 1), dtype=np.float64) / np.sqrt(n_assets)
    q_init, _ = np.linalg.qr(np.hstack([u0, eye_k]))
    prev_lam = q_init[:, :K].copy()
    prev_eigs = np.zeros(K, dtype=np.float64)
    prev_expl = 0.0

    for t in range(t_len):
        do_refresh = (t >= W - 1) and ((t == W - 1) or ((t - (W - 1)) % M == 0))
        if do_refresh:
            win = r_mat[t - W + 1 : t + 1]
            # Handle any residual NaNs cleanly with 0 only in PCA window
            if np.all(np.isfinite(win)):
                win_clean = win
            else:
                win_clean = np.nan_to_num(win, nan=0.0)
            # Standardize columns for correlation PCA (consistent with eigenvals of corr)
            std = np.std(win_clean, axis=0, ddof=1)
            std = np.where(std > 1e-8, std, 1.0)
            z = (win_clean - np.mean(win_clean, axis=0)) / std
            corr = (z.T @ z) / max(len(win_clean) - 1, 1)
            corr = 0.5 * (corr + corr.T) + 1e-8 * np.eye(n_assets)
            evals, evecs = np.linalg.eigh(corr)
            order = np.argsort(evals)[::-1]
            evals_sorted = np.maximum(evals[order], 0.0)
            lam_new = evecs[:, order[:K]].copy()

            # Order and sign alignment to prev_lam via Hungarian matching on |prev_lam.T @ lam_new|
            sim = prev_lam.T @ lam_new  # (K, K)
            _, col_ind = linear_sum_assignment(-np.abs(sim))
            lam_aligned = lam_new[:, col_ind].copy()
            for k in range(K):
                dot = float(prev_lam[:, k] @ lam_aligned[:, k])
                if dot < 0.0:
                    lam_aligned[:, k] *= -1.0
            # Ensure exact orthonormality
            prev_lam = lam_aligned
            prev_eigs = evals_sorted[:K]
            prev_expl = float(np.sum(evals_sorted[:K]) / max(np.sum(evals_sorted), 1e-8))
            refresh_mask[t] = True

        lam_seq[t] = prev_lam
        eigvals_seq[t] = prev_eigs
        expl_var_seq[t] = prev_expl

    return lam_seq, refresh_mask, eigvals_seq, expl_var_seq


def build_multivariate_features(
    r_mat: np.ndarray,
    K: int = 3,
    W: int = 126,
    M: int = 21,
) -> dict[str, np.ndarray]:
    """Build strictly causal pooled cross-sectional features and rolling PCA loadings.

    Returns dict with:
        pooled_feats: (T, D_pool) permutation-invariant features
        feature_names: list[str]
        lam_seq: (T, N, K)
        refresh_mask: (T,)
        ewma_var_assets: (T, N) hl=20 asset variances
        ewma_var_factors: (T, K) hl=20 factor return variances (using causal Lam_{t-1} or Lam_t)
        idio_var_base: (T, N) hl=20 idiosyncratic residual variances
    """
    t_len, n_assets = r_mat.shape
    r_clean = np.nan_to_num(r_mat, nan=0.0).astype(np.float64)

    lam_seq, refresh_mask, eigvals_seq, expl_var_seq = compute_rolling_pca_loadings(r_clean, K=K, W=W, M=M)

    # Cross-sectional stats at each t (permutation invariant!)
    cs_mean = np.mean(r_clean, axis=1)
    cs_std = np.std(r_clean, axis=1, ddof=1)
    cs_q10 = np.quantile(r_clean, 0.10, axis=1)
    cs_q50 = np.quantile(r_clean, 0.50, axis=1)
    cs_q90 = np.quantile(r_clean, 0.90, axis=1)
    mean_abs = np.mean(np.abs(r_clean), axis=1)

    ewma_cs_var_5 = causal_ewma_var_1d(cs_std, 5.0, floor=1e-10)
    ewma_cs_var_20 = causal_ewma_var_1d(cs_std, 20.0, floor=1e-10)
    ewma_cs_std_5 = np.sqrt(ewma_cs_var_5)
    ewma_cs_std_20 = np.sqrt(ewma_cs_var_20)
    log_cs_std_ratio = np.clip(np.log(ewma_cs_std_5 / ewma_cs_std_20), -2.5, 2.5)

    # EWMA mean absolute return (for mean(|r_t|) / ewma_mean_abs_20)
    ewma_mabs = np.full(t_len, np.nan, dtype=np.float64)
    lam_m = 0.5 ** (1.0 / 20.0)
    st = max(mean_abs[0], 1e-6)
    for t in range(t_len):
        st = lam_m * st + (1.0 - lam_m) * mean_abs[t]
        ewma_mabs[t] = max(st, 1e-6)
    mabs_ratio = np.clip(mean_abs / ewma_mabs, 0.0, 6.0)

    # Average pairwise correlation over trailing W bars (causal)
    avg_corr = np.zeros(t_len, dtype=np.float64)
    idx_triu = np.triu_indices(n_assets, k=1)
    for t in range(W - 1, t_len):
        win = r_clean[t - W + 1 : t + 1]
        sd = np.std(win, axis=0, ddof=1)
        sd = np.where(sd > 1e-8, sd, 1.0)
        z = (win - np.mean(win, axis=0)) / sd
        c = (z.T @ z) / max(W - 1, 1)
        avg_corr[t] = float(np.mean(np.clip(c[idx_triu], -1.0, 1.0)))

    # Asset, factor, and idiosyncratic causal EWMA variances (hl=20)
    ewma_var_assets = causal_ewma_var_2d(r_clean, 20.0, floor=1e-10)
    f_ret = np.zeros((t_len, K), dtype=np.float64)
    idio_ret = np.zeros((t_len, n_assets), dtype=np.float64)
    for t in range(t_len):
        lam_t = lam_seq[t]
        ft = lam_t.T @ r_clean[t]
        f_ret[t] = ft
        idio_ret[t] = r_clean[t] - lam_t @ ft
    ewma_var_factors = causal_ewma_var_2d(f_ret, 20.0, floor=1e-10)
    ewma_var_idio = causal_ewma_var_2d(idio_ret, 20.0, floor=1e-10)

    # Strictly causal standardized-return decomposition for D_t-rescaled correlation-PCA covariance
    asset_vol_base = np.sqrt(np.maximum(ewma_var_assets, 1e-10))
    sigma_prev = np.empty_like(asset_vol_base)
    sigma_prev[0] = asset_vol_base[0]
    sigma_prev[1:] = asset_vol_base[:-1]
    z_ret = np.clip(r_clean / np.maximum(sigma_prev, 1e-6), -8.0, 8.0)
    f_ret_corr = np.zeros((t_len, K), dtype=np.float64)
    idio_ret_corr = np.zeros((t_len, n_assets), dtype=np.float64)
    for t in range(t_len):
        lam_t = lam_seq[t]
        ft_c = lam_t.T @ z_ret[t]
        f_ret_corr[t] = ft_c
        idio_ret_corr[t] = z_ret[t] - lam_t @ ft_c
    ewma_var_f_corr = causal_ewma_var_2d(f_ret_corr, 20.0, floor=1e-6)
    idio_var_corr = causal_ewma_var_2d(idio_ret_corr, 20.0, floor=1e-6)

    # Also include log market-EWMA vol(5, 20, 60) so NetM can adapt variance responsiveness cleanly
    mv5 = np.sqrt(causal_ewma_var_1d(cs_mean, 5.0, floor=1e-10))
    mv20 = np.sqrt(causal_ewma_var_1d(cs_mean, 20.0, floor=1e-10))
    mv60 = np.sqrt(causal_ewma_var_1d(cs_mean, 60.0, floor=1e-10))

    cols = [
        np.clip(cs_mean / mv20, -6.0, 6.0),
        np.clip(cs_std / ewma_cs_std_20, 0.0, 6.0),
        np.clip(cs_q10 / mv20, -8.0, 8.0),
        np.clip(cs_q50 / mv20, -6.0, 6.0),
        np.clip(cs_q90 / mv20, -8.0, 8.0),
        avg_corr,
        np.log(ewma_cs_std_5),
        np.log(ewma_cs_std_20),
        log_cs_std_ratio,
        np.log(mv5),
        np.log(mv20),
        np.log(mv60),
        np.clip(np.log(mv5 / mv20), -2.5, 2.5),
        np.clip(np.log(mv20 / mv60), -2.5, 2.5),
        *[eigvals_seq[:, k] / float(n_assets) for k in range(K)],
        expl_var_seq,
        mabs_ratio,
    ]
    names = [
        "cs_mean_scaled",
        "cs_std_scaled",
        "cs_q10_scaled",
        "cs_q50_scaled",
        "cs_q90_scaled",
        "avg_pairwise_corr",
        "log_cs_std_5",
        "log_cs_std_20",
        "log_cs_std_ratio_5_20",
        "log_mkt_vol_5",
        "log_mkt_vol_20",
        "log_mkt_vol_60",
        "mkt_vol_ratio_5_20",
        "mkt_vol_ratio_20_60",
        *[f"eig_frac_{k}" for k in range(K)],
        "expl_var_ratio",
        "mean_abs_ratio",
    ]
    pooled = np.stack(cols, axis=1).astype(np.float64)
    pooled = np.nan_to_num(pooled, nan=0.0, posinf=0.0, neginf=0.0)

    return {
        "pooled_feats": pooled,
        "feature_names": names,
        "lam_seq": lam_seq,
        "refresh_mask": refresh_mask,
        "eigvals_seq": eigvals_seq,
        "expl_var_seq": expl_var_seq,
        "f_ret": f_ret,
        "ewma_var_assets": ewma_var_assets,
        "ewma_var_factors": ewma_var_factors,
        "idio_var_base": ewma_var_idio,
        "asset_vol_base": asset_vol_base,
        "ewma_var_f_corr": ewma_var_f_corr,
        "idio_var_corr": idio_var_corr,
        "mkt_ewma_var20": mv20 * mv20,
    }


def fit_causal_scaler(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute mean/std strictly on training slice (Rule R1)."""
    mean = np.nanmean(x_train, axis=0)
    std = np.nanstd(x_train, axis=0)
    std = np.where(np.isfinite(std) & (std > 1e-8), std, 1.0)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    return mean.astype(np.float64), std.astype(np.float64)


def apply_scaler(x: np.ndarray, mean: np.ndarray, std: np.ndarray, clip: float = 6.0) -> np.ndarray:
    z = (x - mean) / std
    return np.clip(np.nan_to_num(z, nan=0.0, posinf=clip, neginf=-clip), -clip, clip)
