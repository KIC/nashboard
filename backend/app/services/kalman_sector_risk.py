"""Pure-NumPy Multivariate Kalman-Net (D_t-rescaled DCC) sector risk & dispersion service.

Zero PyTorch and zero SciPy dependencies in production.
"""

from __future__ import annotations

import itertools
import math
import threading
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from app.models import SectorRotationKalmanRisk

_WEIGHTS_PATH = Path(__file__).resolve().parents[1] / "assets" / "kalman_multi_dcc_weights.npz"
_OOS_DIAG_PATH = Path(__file__).resolve().parents[1] / "assets" / "kalman_multi_dcc_oos_diag.npz"
_MIN_BARS = 160
_DISP_WINDOW = 756
_DISP_MIN_PERIODS = 126
_DISP_DAILY_TAIL = 1260  # Full daily resolution for the most recent 5Y; weekly before that
_EXTREME_DISP_ANN_PCT = 20.0

CYCLICAL_SECTORS: tuple[str, ...] = (
    "Information Technology",
    "Consumer Discretionary",
    "Industrials",
    "Financials",
)
DEFENSIVE_SECTORS: tuple[str, ...] = (
    "Consumer Staples",
    "Utilities",
    "Health Care",
)

_STATE_CACHE_LOCK = threading.Lock()
_MULTI_STATE_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_MULTI_STATE_CACHE_MAX = 4


def clear_kalman_sector_risk_cache() -> None:
    """Clear cached multivariate covariance/dispersion state."""
    with _STATE_CACHE_LOCK:
        _MULTI_STATE_CACHE.clear()


@lru_cache(maxsize=1)
def _load_multi_bundle() -> dict[str, Any] | None:
    if not _WEIGHTS_PATH.exists():
        return None
    raw = np.load(_WEIGHTS_PATH, allow_pickle=False)
    sectors = [str(s) for s in raw["sectors"].tolist()]
    n_seeds = int(raw["n_seeds"])
    K = int(raw["K"])
    hid_dim = int(raw["hid_dim"])
    em_params = {
        "q_lvl0": raw["em_q_lvl0"].astype(np.float64),
        "q_slp0": raw["em_q_slp0"].astype(np.float64),
        "Q_s0": raw["em_Q_s0"].astype(np.float64),
        "R0": raw["em_R0"].astype(np.float64),
        "Phi": raw["em_Phi"].astype(np.float64),
    }
    models: list[dict[str, np.ndarray]] = []
    for si in range(n_seeds):
        p = f"s{si}_"
        m: dict[str, np.ndarray] = {
            "scaler_mean": raw[p + "scaler_mean"].astype(np.float64),
            "scaler_std": raw[p + "scaler_std"].astype(np.float64),
            "w_ih": raw[p + "gru_weight_ih"].astype(np.float64),
            "w_hh": raw[p + "gru_weight_hh"].astype(np.float64),
            "b_ih": raw[p + "gru_bias_ih"].astype(np.float64),
            "b_hh": raw[p + "gru_bias_hh"].astype(np.float64),
            "hq_w": raw[p + "h_q_weight"].astype(np.float64),
            "hq_b": raw[p + "h_q_bias"].astype(np.float64),
            "hf_w": raw[p + "h_fvol_weight"].astype(np.float64),
            "hf_b": raw[p + "h_fvol_bias"].astype(np.float64),
            "hi_w": raw[p + "h_ivol_weight"].astype(np.float64),
            "hi_b": raw[p + "h_ivol_bias"].astype(np.float64),
            "hd_w": raw[p + "h_disp_weight"].astype(np.float64),
            "hd_b": raw[p + "h_disp_bias"].astype(np.float64),
            "htr_w": raw[p + "h_tr_weight"].astype(np.float64),
            "htr_b": raw[p + "h_tr_bias"].astype(np.float64),
        }
        if K > 1 and (p + "h_frho_weight") in raw.files:
            m["hr_w"] = raw[p + "h_frho_weight"].astype(np.float64)
            m["hr_b"] = raw[p + "h_frho_bias"].astype(np.float64)
        else:
            m["hr_w"] = np.zeros((0, hid_dim), dtype=np.float64)
            m["hr_b"] = np.zeros((0,), dtype=np.float64)
        models.append(m)
    return {
        "sectors": sectors,
        "h": int(raw["h"]),
        "L": int(raw["L"]),
        "K": K,
        "W": int(raw["W"]),
        "M": int(raw["M"]),
        "n_seeds": n_seeds,
        "in_dim": int(raw["in_dim"]),
        "hid_dim": hid_dim,
        "em_params": em_params,
        "models": models,
    }


@lru_cache(maxsize=1)
def load_multi_dcc_oos_diag() -> dict[str, Any] | None:
    """Load strictly purged expanding-window OOS (2008-2026) daily sector vols & causal disp scales."""
    if not _OOS_DIAG_PATH.exists():
        return None
    raw = np.load(_OOS_DIAG_PATH, allow_pickle=False)
    sectors = [str(s) for s in raw["sectors"].tolist()]
    dates_idx = pd.to_datetime([str(d) for d in raw["dates"].tolist()])
    diag_vol = raw["diag_vol"].astype(np.float64)
    disp_scale = raw["disp_scale"].astype(np.float64)
    vol_by_date: dict[pd.Timestamp, np.ndarray] = {}
    scale_by_date: dict[pd.Timestamp, float] = {}
    for i, dt in enumerate(dates_idx):
        vol_by_date[dt] = diag_vol[i]
        scale_by_date[dt] = float(disp_scale[i])
    return {
        "sectors": sectors,
        "vol_by_date": vol_by_date,
        "scale_by_date": scale_by_date,
    }


def _causal_ewma_var_1d(r: np.ndarray, halflife: float, floor: float = 1e-10) -> np.ndarray:
    n = len(r)
    out = np.full(n, np.nan, dtype=np.float64)
    lam = 0.5 ** (1.0 / halflife)
    alpha = 1.0 - lam
    state = math.nan
    for t in range(n):
        val = float(r[t])
        if math.isfinite(val):
            r2 = val * val
            state = max(r2, floor) if not math.isfinite(state) else (lam * state + alpha * r2)
        if math.isfinite(state):
            out[t] = max(state, floor)
    return out


def _causal_ewma_var_2d(r_mat: np.ndarray, halflife: float, floor: float = 1e-10) -> np.ndarray:
    t_len, n_cols = r_mat.shape
    out = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    lam = 0.5 ** (1.0 / halflife)
    alpha = 1.0 - lam
    state = np.full(n_cols, np.nan, dtype=np.float64)
    for t in range(t_len):
        row = r_mat[t]
        fin = np.isfinite(row)
        r2 = np.where(fin, row * row, 0.0)
        init_mask = fin & ~np.isfinite(state)
        upd_mask = fin & np.isfinite(state)
        state = np.where(init_mask, np.maximum(r2, floor), state)
        state = np.where(upd_mask, lam * state + alpha * r2, state)
        out[t] = np.where(np.isfinite(state), np.maximum(state, floor), np.nan)
    return out


def _align_pca_columns(prev_lam: np.ndarray, lam_new: np.ndarray) -> np.ndarray:
    """Exact permutation-based assignment matching scipy linear_sum_assignment(-|sim|) for small K."""
    K = prev_lam.shape[1]
    sim = prev_lam.T @ lam_new  # (K, K)
    abs_sim = np.abs(sim)
    best_score = -1.0
    best_perm = tuple(range(K))
    for perm in itertools.permutations(range(K)):
        sc = 0.0
        for row_i, col_i in enumerate(perm):
            sc += float(abs_sim[row_i, col_i])
        if sc > best_score:
            best_score = sc
            best_perm = perm
    aligned = lam_new[:, list(best_perm)].copy()
    for k in range(K):
        if float(prev_lam[:, k] @ aligned[:, k]) < 0.0:
            aligned[:, k] *= -1.0
    return aligned


def _compute_rolling_pca_loadings_np(
    r_clean: np.ndarray,
    K: int = 3,
    W: int = 126,
    M: int = 21,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal rolling correlation-PCA loadings matching research kf_nn/features.py."""
    t_len, n_assets = r_clean.shape
    lam_seq = np.zeros((t_len, n_assets, K), dtype=np.float64)
    refresh_mask = np.zeros(t_len, dtype=bool)
    eigvals_seq = np.zeros((t_len, K), dtype=np.float64)
    expl_var_seq = np.zeros(t_len, dtype=np.float64)

    eye_k = np.eye(n_assets, K, dtype=np.float64)
    u0 = np.ones((n_assets, 1), dtype=np.float64) / math.sqrt(n_assets)
    q_init, _ = np.linalg.qr(np.hstack([u0, eye_k]))
    prev_lam = q_init[:, :K].copy()
    prev_eigs = np.zeros(K, dtype=np.float64)
    prev_expl = 0.0

    for t in range(t_len):
        do_refresh = (t >= W - 1) and ((t == W - 1) or ((t - (W - 1)) % M == 0))
        if do_refresh:
            win = r_clean[t - W + 1 : t + 1]
            std = np.std(win, axis=0, ddof=1)
            std = np.where(std > 1e-8, std, 1.0)
            z = (win - np.mean(win, axis=0)) / std
            corr = (z.T @ z) / max(len(win) - 1, 1)
            corr = 0.5 * (corr + corr.T) + 1e-8 * np.eye(n_assets)
            evals, evecs = np.linalg.eigh(corr)
            order = np.argsort(evals)[::-1]
            evals_sorted = np.maximum(evals[order], 0.0)
            lam_new = evecs[:, order[:K]].copy()
            prev_lam = _align_pca_columns(prev_lam, lam_new)
            prev_eigs = evals_sorted[:K]
            prev_expl = float(np.sum(evals_sorted[:K]) / max(float(np.sum(evals_sorted)), 1e-8))
            refresh_mask[t] = True

        lam_seq[t] = prev_lam
        eigvals_seq[t] = prev_eigs
        expl_var_seq[t] = prev_expl

    return lam_seq, refresh_mask, eigvals_seq, expl_var_seq


def _build_multivariate_features_np(
    r_mat: np.ndarray,
    K: int = 3,
    W: int = 126,
    M: int = 21,
) -> dict[str, np.ndarray]:
    """Exact pure-NumPy causal pooled features matching research kf_nn/features.py."""
    t_len, n_assets = r_mat.shape
    r_clean = np.nan_to_num(r_mat, nan=0.0).astype(np.float64)

    lam_seq, refresh_mask, eigvals_seq, expl_var_seq = _compute_rolling_pca_loadings_np(r_clean, K=K, W=W, M=M)

    cs_mean = np.mean(r_clean, axis=1)
    cs_std = np.std(r_clean, axis=1, ddof=1)
    cs_q10 = np.quantile(r_clean, 0.10, axis=1)
    cs_q50 = np.quantile(r_clean, 0.50, axis=1)
    cs_q90 = np.quantile(r_clean, 0.90, axis=1)
    mean_abs = np.mean(np.abs(r_clean), axis=1)

    ewma_cs_std_5 = np.sqrt(_causal_ewma_var_1d(cs_std, 5.0, floor=1e-10))
    ewma_cs_std_20 = np.sqrt(_causal_ewma_var_1d(cs_std, 20.0, floor=1e-10))
    log_cs_std_ratio = np.clip(np.log(ewma_cs_std_5 / ewma_cs_std_20), -2.5, 2.5)

    ewma_mabs = np.full(t_len, np.nan, dtype=np.float64)
    lam_m = 0.5 ** (1.0 / 20.0)
    st = max(float(mean_abs[0]), 1e-6)
    for t in range(t_len):
        st = lam_m * st + (1.0 - lam_m) * float(mean_abs[t])
        ewma_mabs[t] = max(st, 1e-6)
    mabs_ratio = np.clip(mean_abs / ewma_mabs, 0.0, 6.0)

    avg_corr = np.zeros(t_len, dtype=np.float64)
    idx_triu = np.triu_indices(n_assets, k=1)
    denom_w = float(max(W - 1, 1))
    for t in range(W - 1, t_len):
        win = r_clean[t - W + 1 : t + 1]
        sd = np.std(win, axis=0, ddof=1)
        sd = np.where(sd > 1e-8, sd, 1.0)
        z = (win - np.mean(win, axis=0)) / sd
        c = (z.T @ z) / denom_w
        avg_corr[t] = float(np.mean(np.clip(c[idx_triu], -1.0, 1.0)))

    ewma_var_assets = _causal_ewma_var_2d(r_clean, 20.0, floor=1e-10)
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
    ewma_var_f_corr = _causal_ewma_var_2d(f_ret_corr, 20.0, floor=1e-6)
    idio_var_corr = _causal_ewma_var_2d(idio_ret_corr, 20.0, floor=1e-6)

    mv5 = np.sqrt(_causal_ewma_var_1d(cs_mean, 5.0, floor=1e-10))
    mv20 = np.sqrt(_causal_ewma_var_1d(cs_mean, 20.0, floor=1e-10))
    mv60 = np.sqrt(_causal_ewma_var_1d(cs_mean, 60.0, floor=1e-10))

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
    pooled = np.stack(cols, axis=1).astype(np.float64)
    pooled = np.nan_to_num(pooled, nan=0.0, posinf=0.0, neginf=0.0)
    return {
        "pooled_feats": pooled,
        "lam_seq": lam_seq,
        "refresh_mask": refresh_mask,
        "asset_vol_base": asset_vol_base,
        "ewma_var_f_corr": ewma_var_f_corr,
        "idio_var_corr": idio_var_corr,
    }


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.minimum(np.maximum(x, -40.0), 40.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _clamp(v: float, lo: float, hi: float) -> float:
    return min(max(v, lo), hi)


def _build_corr_from_raw_np(raw_rho: np.ndarray, K: int) -> np.ndarray:
    L_c = np.eye(K, dtype=np.float64)
    if K > 1:
        bounded = 0.90 * np.tanh(raw_rho)
        idx = 0
        for i in range(1, K):
            for j in range(i):
                L_c[i, j] = bounded[idx]
                idx += 1
        rn = np.maximum(np.linalg.norm(L_c, axis=-1, keepdims=True), 1e-12)
        L_c = L_c / rn
    corr = L_c @ L_c.T
    corr = 0.5 * (corr + corr.T) + 1e-6 * np.eye(K, dtype=np.float64)
    return corr


def _rotate_state_pca_np(
    x: np.ndarray,
    P: np.ndarray,
    lam_old: np.ndarray,
    lam_new: np.ndarray,
    K: int,
    N: int,
    jitter: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray]:
    d_state = 2 * K + N
    O_mat = lam_new.T @ lam_old
    E_mat = lam_old - lam_new @ O_mat
    J = np.zeros((d_state, d_state), dtype=np.float64)
    J[:K, :K] = O_mat
    J[K : 2 * K, K : 2 * K] = O_mat
    J[2 * K :, :K] = E_mat
    J[2 * K :, 2 * K :] = np.eye(N, dtype=np.float64)
    x_new = J @ x
    P_new = J @ P @ J.T
    P_new = 0.5 * (P_new + P_new.T) + jitter * np.eye(d_state, dtype=np.float64)
    return x_new, P_new


def _run_multi_kf_np(
    Y_rel: np.ndarray,
    feats_sc: np.ndarray,
    lam_seq: np.ndarray,
    refresh_mask: np.ndarray,
    evf: np.ndarray,
    ivb: np.ndarray,
    vol_base: np.ndarray,
    em_params: dict[str, np.ndarray],
    params: dict[str, np.ndarray],
    L: int = 21,
    scale_clip: tuple[float, float] = (-2.0, 2.0),
    jitter: float = 1e-9,
) -> dict[str, np.ndarray]:
    """Exact float64 pure-NumPy multivariate D_t-rescaled factor+spread Kalman-Net filter."""
    T, N = Y_rel.shape
    K = lam_seq.shape[2]
    d_state = 2 * K + N
    eye_n = np.eye(N, dtype=np.float64)
    eye_d = np.eye(d_state, dtype=np.float64)

    q_lvl0 = np.maximum(em_params["q_lvl0"], 1e-12)
    q_slp0 = np.maximum(em_params["q_slp0"], 1e-12)
    Q_s0 = em_params["Q_s0"]
    R0 = em_params["R0"]
    Phi = np.clip(em_params["Phi"], 0.90, 0.995)

    F = np.zeros((d_state, d_state), dtype=np.float64)
    for k_i in range(K):
        F[k_i, k_i] = 1.0
        F[k_i, K + k_i] = 1.0
        F[K + k_i, K + k_i] = 1.0
    for n_i in range(N):
        F[2 * K + n_i, 2 * K + n_i] = Phi[n_i]

    # Exact initial state matching H_0 @ x0 == Y_0
    x = np.zeros(d_state, dtype=np.float64)
    lam_init = lam_seq[0]
    mu0 = lam_init.T @ Y_rel[0]
    x[:K] = mu0
    x[2 * K :] = Y_rel[0] - lam_init @ mu0

    r_med = max(float(np.median(np.diag(R0))), 1e-6)
    P = np.zeros((d_state, d_state), dtype=np.float64)
    for k_i in range(K):
        P[k_i, k_i] = r_med * 50.0
        P[K + k_i, K + k_i] = r_med * 0.5
    for n_i in range(N):
        P[2 * K + n_i, 2 * K + n_i] = r_med * 10.0

    w_ih, w_hh = params["w_ih"], params["w_hh"]
    b_ih, b_hh = params["b_ih"], params["b_hh"]
    hq_w, hq_b = params["hq_w"], params["hq_b"]
    hf_w, hf_b = params["hf_w"], params["hf_b"]
    hi_w, hi_b = params["hi_w"][0], float(params["hi_b"][0])
    hr_w, hr_b = params["hr_w"], params["hr_b"]
    hd_w, hd_b = params["hd_w"][0], float(params["hd_b"][0])
    htr_w, htr_b = params["htr_w"][0:] if params["htr_w"].ndim == 2 else params["htr_w"], params["htr_b"]

    hid_dim = w_hh.shape[1]
    two_h = 2 * hid_dim
    hid = np.zeros(hid_dim, dtype=np.float64)
    s = np.ones(2 * K + 2, dtype=np.float64)
    prev_lam = lam_init

    d_static = feats_sc.shape[1]
    gi_static = feats_sc @ w_ih[:, :d_static].T + b_ih
    w_ih_dyn = w_ih[:, d_static:]
    f_dyn = np.empty(2 * K + 2, dtype=np.float64)

    lo_c, hi_c = scale_clip
    sqrt_L = math.sqrt(L)
    inv_N = 1.0 / float(N)
    jitter_eye_n = jitter * eye_n
    jitter_eye_d = jitter * eye_d

    evf_c = np.maximum(evf, 1e-10)
    ivb_c = np.maximum(ivb, 1e-10)
    vol_c = np.maximum(vol_base, 1e-6)

    sigma_out = np.empty((T, N, N), dtype=np.float64)
    disp_out = np.empty(T, dtype=np.float64)
    zhat_out = np.empty((T, K), dtype=np.float64)
    tz_out = np.empty((T, K), dtype=np.float64)

    H_t = np.zeros((N, d_state), dtype=np.float64)
    H_t[:, 2 * K :] = eye_n
    Q = np.zeros((d_state, d_state), dtype=np.float64)

    for t in range(T):
        lam_t = lam_seq[t]
        if t > 0 and refresh_mask[t]:
            x, P = _rotate_state_pca_np(x, P, prev_lam, lam_t, K=K, N=N, jitter=jitter)
        prev_lam = lam_t

        H_t[:, :K] = lam_t

        Proj = eye_n - lam_t @ lam_t.T
        Q_s_proj = Proj @ Q_s0 @ Proj.T
        Q_s_proj = 0.5 * (Q_s_proj + Q_s_proj.T)

        for k_i in range(K):
            Q[k_i, k_i] = s[k_i] * q_lvl0[k_i]
            Q[K + k_i, K + k_i] = s[K + k_i] * q_slp0[k_i]
        Q[2 * K :, 2 * K :] = s[2 * K] * Q_s_proj
        R = s[2 * K + 1] * R0 + jitter_eye_n

        # Predict
        x_p = F @ x
        P_p = F @ P @ F.T + Q
        P_p = 0.5 * (P_p + P_p.T)

        # Update via Cholesky solve on S (N x N)
        nu = Y_rel[t] - H_t @ x_p
        HP = H_t @ P_p
        S = HP @ H_t.T + R
        S = 0.5 * (S + S.T) + jitter_eye_n

        L_S = np.linalg.cholesky(S)
        # Solve S @ K_T = HP  =>  L_S @ Z = HP, L_S^T @ K_T = Z
        z_hp = np.linalg.solve(L_S, HP)
        K_T = np.linalg.solve(L_S.T, z_hp)
        K_gain = K_T.T

        x = x_p + K_gain @ nu
        i_kh = eye_d - K_gain @ H_t
        P = i_kh @ P_p @ i_kh.T + K_gain @ R @ K_gain.T
        P = 0.5 * (P + P.T) + jitter_eye_d

        # Filtered quantities
        slp_t = x[K : 2 * K]
        sigma_f = np.sqrt(evf_c[t])
        trend_z = slp_t * sqrt_L / sigma_f

        diag_S = np.maximum(np.diag(S), 1e-10)
        mean_diag_nis = _clamp(float(np.mean((nu * nu) / diag_S)), 0.0, 20.0)
        z_nu = np.linalg.solve(L_S, nu)
        nis_full = _clamp(float(np.dot(z_nu, z_nu)) * inv_N, 0.0, 20.0)
        p_b_diag = np.maximum(np.diag(P[K : 2 * K, K : 2 * K]), 1e-12)
        slope_tstat = np.minimum(np.maximum(slp_t / np.sqrt(p_b_diag), -6.0), 6.0)

        f_dyn[:K] = np.minimum(np.maximum(trend_z, -6.0), 6.0)
        f_dyn[K] = mean_diag_nis - 1.0
        f_dyn[K + 1] = nis_full - 1.0
        f_dyn[K + 2 :] = slope_tstat

        gi = gi_static[t] + w_ih_dyn @ f_dyn
        gh = w_hh @ hid + b_hh
        r_g = _sigmoid(gi[:hid_dim] + gh[:hid_dim])
        z_g = _sigmoid(gi[hid_dim:two_h] + gh[hid_dim:two_h])
        n_g = np.tanh(gi[two_h:] + r_g * gh[two_h:])
        hid = (1.0 - z_g) * n_g + z_g * hid

        s = np.exp(np.minimum(np.maximum(hq_w @ hid + hq_b, lo_c), hi_c))

        raw_fvol = np.minimum(np.maximum(hf_w @ hid + hf_b, -3.0), 3.0)
        d_f = sigma_f * np.exp(0.5 * raw_fvol)
        raw_frho = (hr_w @ hid + hr_b) if hr_w.shape[0] > 0 else np.zeros((0,), dtype=np.float64)
        corr_f = _build_corr_from_raw_np(raw_frho, K)
        Sigma_f = (d_f[:, None] * corr_f) * d_f[None, :]
        Sf = lam_t @ Sigma_f @ lam_t.T

        ivol_mult = math.exp(_clamp(float(hi_w @ hid) + hi_b, -3.0, 3.0))
        idio_diag = ivb_c[t] * ivol_mult
        Sigma_raw = Sf + np.diag(idio_diag)

        d_t = vol_c[t]
        Sigma_hat = (d_t[:, None] * Sigma_raw) * d_t[None, :]
        Sigma_hat = 0.5 * (Sigma_hat + Sigma_hat.T) + jitter_eye_n
        base_disp = max(math.sqrt(float(np.mean((d_t * d_t) * ivb_c[t]))), 1e-6)
        disp_hat = base_disp * math.exp(_clamp(float(hd_w @ hid) + hd_b, -3.0, 3.0))
        zhat_t = np.minimum(np.maximum(htr_w @ hid + htr_b, -5.0), 5.0)

        sigma_out[t] = Sigma_hat
        disp_out[t] = disp_hat
        zhat_out[t] = zhat_t
        tz_out[t] = trend_z

    return {
        "Sigma_hat": sigma_out,
        "disp_hat": disp_out,
        "z_hat": zhat_out,
        "trend_z": tz_out,
    }


def _run_multi_ensemble_np(
    Y_rel: np.ndarray,
    r_mat: np.ndarray,
    bundle: dict[str, Any],
    *,
    full_outputs: bool = False,
) -> dict[str, np.ndarray]:
    """Run multi-seed pure-NumPy Multivariate DCC Kalman-Net ensemble."""
    K, W, M, L = bundle["K"], bundle["W"], bundle["M"], bundle["L"]
    mf = _build_multivariate_features_np(r_mat, K=K, W=W, M=M)
    T, N = Y_rel.shape
    n_s = float(len(bundle["models"]))
    acc_sig = np.zeros((T, N, N) if full_outputs else (N, N), dtype=np.float64)
    acc_log_disp = np.zeros(T, dtype=np.float64)
    acc_zh = np.zeros((T, K), dtype=np.float64) if full_outputs else None
    acc_tz = np.zeros((T, K), dtype=np.float64) if full_outputs else None

    for m in bundle["models"]:
        f_sc = np.clip((mf["pooled_feats"] - m["scaler_mean"]) / m["scaler_std"], -6.0, 6.0)
        out = _run_multi_kf_np(
            Y_rel=Y_rel,
            feats_sc=f_sc,
            lam_seq=mf["lam_seq"],
            refresh_mask=mf["refresh_mask"],
            evf=mf["ewma_var_f_corr"],
            ivb=mf["idio_var_corr"],
            vol_base=mf["asset_vol_base"],
            em_params=bundle["em_params"],
            params=m,
            L=L,
        )
        acc_sig += out["Sigma_hat"] if full_outputs else out["Sigma_hat"][-1]
        acc_log_disp += np.log(np.maximum(out["disp_hat"], 1e-8))
        if acc_zh is not None and acc_tz is not None:
            acc_zh += out["z_hat"]
            acc_tz += out["trend_z"]

    disp_series = np.exp(acc_log_disp / n_s)
    if not full_outputs:
        sig_last = 0.5 * (acc_sig / n_s + (acc_sig / n_s).T)
        return {"sigma_last": sig_last, "disp_series": disp_series}
    assert acc_zh is not None and acc_tz is not None
    return {
        "Sigma_hat": acc_sig / n_s,
        "disp_series": disp_series,
        "z_hat": acc_zh / n_s,
        "trend_z": acc_tz / n_s,
    }


def _compute_cached_ensemble_state(sec_close: pd.DataFrame, bundle: dict[str, Any], as_of_date: str) -> dict[str, Any] | None:
    sectors = bundle["sectors"]
    if any(s not in sec_close.columns for s in sectors):
        return None
    df = sec_close[sectors]
    if len(df) < _MIN_BARS:
        return None

    close_mat = df.to_numpy(dtype=np.float64)
    tail_chk = float(np.nansum(close_mat[-5:]))
    cache_key = (as_of_date, len(df), tuple(sectors), round(tail_chk, 8))

    with _STATE_CACHE_LOCK:
        cached = _MULTI_STATE_CACHE.get(cache_key)
        if cached is not None:
            return cached

    # Zero-anchored log prices & log returns (matching research data.py)
    with np.errstate(invalid="ignore", divide="ignore"):
        log_px = np.where(close_mat > 0.0, np.log(close_mat), np.nan)
    for c_i in range(log_px.shape[1]):
        col = log_px[:, c_i]
        fin = np.where(np.isfinite(col))[0]
        if len(fin) == 0:
            return None
        if fin[0] > 0:
            col[: fin[0]] = col[fin[0]]
        last = col[0]
        for r_i in range(1, len(col)):
            if math.isfinite(col[r_i]):
                last = col[r_i]
            else:
                col[r_i] = last
    Y_rel = log_px - log_px[0:1, :]
    r_mat = np.zeros_like(log_px)
    r_mat[1:] = log_px[1:] - log_px[:-1]

    ens = _run_multi_ensemble_np(Y_rel, r_mat, bundle, full_outputs=False)
    state = {
        "sectors": sectors,
        "dates": [pd.Timestamp(dt).strftime("%Y-%m-%d") for dt in df.index],
        "sigma_last": ens["sigma_last"],
        "disp_series": ens["disp_series"],
    }
    with _STATE_CACHE_LOCK:
        if len(_MULTI_STATE_CACHE) >= _MULTI_STATE_CACHE_MAX:
            oldest_key = next(iter(_MULTI_STATE_CACHE))
            _MULTI_STATE_CACHE.pop(oldest_key, None)
        _MULTI_STATE_CACHE[cache_key] = state
    return state


def compute_sector_kalman_risk(
    sec_close: pd.DataFrame,
    overweight_sectors: list[str],
    underweight_sectors: list[str],
    as_of_date: str,
) -> SectorRotationKalmanRisk | None:
    """Compute Path A risk & dispersion telemetry overlay using pure-NumPy KalmanNet_Multi_DCC."""
    from app.models import SectorRotationDispersionPoint, SectorRotationKalmanRisk

    bundle = _load_multi_bundle()
    if bundle is None or sec_close.empty:
        return None
    state = _compute_cached_ensemble_state(sec_close, bundle, as_of_date)
    if state is None:
        return None

    sectors: list[str] = state["sectors"]
    sig: np.ndarray = state["sigma_last"]
    disp_series: np.ndarray = state["disp_series"]
    n_sec = len(sectors)
    sec_to_idx = {s: i for i, s in enumerate(sectors)}

    # Causal 3Y dispersion percentile rank (exclude initial PCA warm-up bars)
    warm = min(bundle["W"], max(0, len(disp_series) - 20))
    disp_hist = disp_series[warm:-1]
    disp_cur = float(disp_series[-1])
    if len(disp_hist) > _DISP_WINDOW:
        disp_hist = disp_hist[-_DISP_WINDOW:]
    valid_hist = disp_hist[np.isfinite(disp_hist)]
    if len(valid_hist) >= min(_DISP_MIN_PERIODS, 10):
        pct = float(np.mean(valid_hist <= disp_cur)) * 100.0
    else:
        pct = 50.0
    if len(valid_hist) > 0:
        disp_min = min(float(np.min(valid_hist)), disp_cur)
        disp_max = max(float(np.max(valid_hist)), disp_cur)
        disp_p33 = float(np.percentile(valid_hist, 33.3))
        disp_p67 = float(np.percentile(valid_hist, 66.7))
    else:
        disp_min = disp_cur
        disp_max = disp_cur
        disp_p33 = None
        disp_p67 = None
    ann_scale = math.sqrt(252.0) * 100.0
    pred_disp_pct = round(disp_cur * ann_scale, 2)
    regime: Literal["compressed", "normal", "wide", "extreme"]
    if pred_disp_pct > _EXTREME_DISP_ANN_PCT:
        regime = "extreme"
    elif pct < 33.3:
        regime = "compressed"
    elif pct < 66.7:
        regime = "normal"
    else:
        regime = "wide"

    dates_iso: list[str] = state["dates"]
    n_total = len(disp_series)
    daily_start = max(warm, n_total - _DISP_DAILY_TAIL)
    disp_indices: list[int] = list(range(warm, daily_start, 5))
    disp_indices.extend(range(daily_start, n_total))
    dispersion_history: list[SectorRotationDispersionPoint] = []
    for idx in disp_indices:
        val = float(disp_series[idx])
        if math.isfinite(val):
            dispersion_history.append(
                SectorRotationDispersionPoint(
                    day=dates_iso[idx],
                    value=round(val * ann_scale, 2),
                )
            )
    diag_var = np.maximum(np.diag(sig), 1e-12)
    sec_vol_ann = np.sqrt(diag_var) * ann_scale

    # Implied correlation matrix & average pairwise correlation
    d_inv = 1.0 / np.sqrt(diag_var)
    corr_mat = (d_inv[:, None] * sig) * d_inv[None, :]
    triu = np.triu_indices(n_sec, k=1)
    avg_corr = float(np.mean(np.clip(corr_mat[triu], -1.0, 1.0)))

    # EW market portfolio & implied betas
    w_ew = np.full(n_sec, 1.0 / n_sec, dtype=np.float64)
    mkt_var = max(float(w_ew @ sig @ w_ew), 1e-12)
    ew_vol_ann = math.sqrt(mkt_var) * ann_scale
    betas = (sig @ w_ew) / mkt_var

    # Top-K LO and L/S book weights (matching exact production equal-weight rule)
    ow_idx = [sec_to_idx[s] for s in overweight_sectors if s in sec_to_idx]
    uw_idx = [sec_to_idx[s] for s in underweight_sectors if s in sec_to_idx]
    w_lo = np.zeros(n_sec, dtype=np.float64)
    w_ls = np.zeros(n_sec, dtype=np.float64)
    if ow_idx:
        w_lo[ow_idx] = 1.0 / float(len(ow_idx))
        w_ls[ow_idx] = 1.0 / float(len(ow_idx))
    if uw_idx:
        w_ls[uw_idx] = -1.0 / float(len(uw_idx))

    lo_vol_ann = math.sqrt(max(float(w_lo @ sig @ w_lo), 0.0)) * ann_scale
    ls_vol_ann = math.sqrt(max(float(w_ls @ sig @ w_ls), 0.0)) * ann_scale
    lo_beta = float(np.dot(w_lo, betas))
    ls_beta = float(np.dot(w_ls, betas))

    disp_scale = 0.50 if regime == "compressed" else (1.00 if regime == "normal" else 1.35)
    disp_cash = 0.50 if regime == "compressed" else (0.85 if regime == "normal" else 1.00)
    base_leg_pct = 100.0 / float(max(len(ow_idx), 1))

    # Individual inverse-volatility weights (1 / sigma_21d) scaled by dispersion regime
    sec_vols = np.sqrt(diag_var)
    w_lo_scaled = np.zeros(n_sec, dtype=np.float64)
    w_lo_cash = np.zeros(n_sec, dtype=np.float64)
    w_ls_scaled = np.zeros(n_sec, dtype=np.float64)
    if ow_idx:
        inv_l = 1.0 / np.maximum(sec_vols[ow_idx], 1e-8)
        wl = inv_l / float(np.sum(inv_l))
        w_lo_scaled[ow_idx] = wl * disp_scale
        w_lo_cash[ow_idx] = wl * disp_cash
        w_ls_scaled[ow_idx] = wl * disp_scale
    if uw_idx:
        inv_s = 1.0 / np.maximum(sec_vols[uw_idx], 1e-8)
        ws = inv_s / float(np.sum(inv_s))
        w_ls_scaled[uw_idx] = -ws * disp_scale

    scaled_lo_vol_ann = math.sqrt(max(float(w_lo_scaled @ sig @ w_lo_scaled), 0.0)) * ann_scale
    scaled_ls_vol_ann = math.sqrt(max(float(w_ls_scaled @ sig @ w_ls_scaled), 0.0)) * ann_scale
    scaled_lo_beta = float(np.dot(w_lo_scaled, betas))
    scaled_ls_beta = float(np.dot(w_ls_scaled, betas))

    return SectorRotationKalmanRisk(
        model_name="Kalman-Net Multi DCC (K=3, 3-seed) · NumPy",
        horizon_days=int(bundle["h"]),
        as_of_date=as_of_date,
        pred_dispersion_ann_pct=pred_disp_pct,
        dispersion_percentile_3y=round(pct, 1),
        dispersion_min_3y_pct=round(disp_min * ann_scale, 2),
        dispersion_max_3y_pct=round(disp_max * ann_scale, 2),
        dispersion_p33_3y_pct=round(disp_p33 * ann_scale, 2) if disp_p33 is not None else None,
        dispersion_p67_3y_pct=round(disp_p67 * ann_scale, 2) if disp_p67 is not None else None,
        dispersion_regime=regime,
        dispersion_history=dispersion_history,
        avg_pairwise_corr=round(avg_corr, 3),
        lo_top3_pred_vol_ann_pct=round(lo_vol_ann, 2),
        ls_top3_pred_vol_ann_pct=round(ls_vol_ann, 2),
        ew_market_pred_vol_ann_pct=round(ew_vol_ann, 2),
        lo_top3_implied_beta=round(lo_beta, 2),
        ls_top3_implied_beta=round(ls_beta, 2),
        disp_scale_multiplier=disp_scale,
        disp_cash_multiplier=disp_cash,
        scaled_lo_top3_pred_vol_ann_pct=round(scaled_lo_vol_ann, 2),
        scaled_ls_top3_pred_vol_ann_pct=round(scaled_ls_vol_ann, 2),
        scaled_lo_top3_implied_beta=round(scaled_lo_beta, 2),
        scaled_ls_top3_implied_beta=round(scaled_ls_beta, 2),
        base_leg_weight_pct=round(base_leg_pct, 1),
        scaled_leg_weight_pct=round(base_leg_pct * disp_scale, 1),
        cash_leg_weight_pct=round(base_leg_pct * disp_cash, 1),
        sector_pred_vol_ann_pct={s: round(float(sec_vol_ann[i]), 1) for i, s in enumerate(sectors)},
        sector_implied_beta={s: round(float(betas[i]), 2) for i, s in enumerate(sectors)},
        sector_target_weight_pct={s: round(float(w_ls_scaled[i]) * 100.0, 1) for i, s in enumerate(sectors)},
        sector_cash_weight_pct={s: round(float(w_lo_cash[i]) * 100.0, 1) for i, s in enumerate(sectors)},
    )


def compute_multi_dcc_kalman_features(
    sec_ret: pd.DataFrame,
    *,
    multi_eval_start: str = "2008-01-02",
) -> pd.DataFrame | None:
    """Compute the 13 Multi-DCC `kn_*` feature columns via the shared pure-NumPy ensemble."""
    bundle = _load_multi_bundle()
    if bundle is None or sec_ret.empty:
        return None
    sectors: list[str] = bundle["sectors"]
    if any(s not in sec_ret.columns for s in sectors):
        return None
    sr = sec_ret[sectors].sort_index().fillna(0.0).clip(-0.95, 2.0)
    if len(sr) < _MIN_BARS:
        return None

    dates = pd.to_datetime(sr.index)
    r_mat = np.log1p(sr.to_numpy(dtype=np.float64))
    log_px = np.cumsum(r_mat, axis=0)
    Y_rel = log_px - log_px[0:1, :]
    ens = _run_multi_ensemble_np(Y_rel, r_mat, bundle, full_outputs=True)
    sig_ens, disp_ens, zh_ens, tz_ens = ens["Sigma_hat"], ens["disp_series"], ens["z_hat"], ens["trend_z"]

    T, N = Y_rel.shape
    mask = np.asarray(dates >= pd.Timestamp(multi_eval_start), dtype=bool)
    w_ew = np.full(N, 1.0 / N, dtype=np.float64)
    cyc_idx = [i for i, s in enumerate(sectors) if s in CYCLICAL_SECTORS]
    def_idx = [i for i, s in enumerate(sectors) if s in DEFENSIVE_SECTORS]
    triu = np.triu_indices(N, k=1)
    ann = math.sqrt(252.0)

    ew_vol = np.full(T, np.nan, dtype=np.float64)
    avg_corr = np.full(T, np.nan, dtype=np.float64)
    cyc_def_vol_ratio = np.full(T, np.nan, dtype=np.float64)
    for t in np.where(mask)[0]:
        S = 0.5 * (sig_ens[t] + sig_ens[t].T)
        if not np.all(np.isfinite(S)):
            continue
        ew_vol[t] = math.sqrt(max(float(w_ew @ S @ w_ew), 1e-12)) * ann
        dv = np.maximum(np.diag(S), 1e-12)
        d_inv = 1.0 / np.sqrt(dv)
        C = (d_inv[:, None] * S) * d_inv[None, :]
        avg_corr[t] = float(np.mean(np.clip(C[triu], -1.0, 1.0)))
        if cyc_idx and def_idx:
            cyc_def_vol_ratio[t] = float(
                np.mean(np.sqrt(dv[cyc_idx])) / max(np.mean(np.sqrt(dv[def_idx])), 1e-8)
            )

    df_m = pd.DataFrame(
        {
            "kn_disp_hat": np.where(mask, disp_ens * ann, np.nan),
            "kn_ew_vol_hat": ew_vol,
            "kn_avg_corr": avg_corr,
            "kn_cyc_def_vol_ratio": cyc_def_vol_ratio,
            "kn_z_hat_pc1": np.where(mask, zh_ens[:, 0], np.nan),
            "kn_trend_z_pc1": np.where(mask, tz_ens[:, 0], np.nan),
            "kn_z_hat_pc2": np.where(mask, zh_ens[:, 1], np.nan),
            "kn_trend_z_pc2": np.where(mask, tz_ens[:, 1], np.nan),
        },
        index=dates,
    )
    df_m["kn_disp_pct_3y"] = df_m["kn_disp_hat"].rolling(756, min_periods=63).rank(pct=True)
    df_m["kn_ew_vol_pct_3y"] = df_m["kn_ew_vol_hat"].rolling(756, min_periods=63).rank(pct=True)
    df_m["kn_disp_chg_21d"] = df_m["kn_disp_hat"].pct_change(21, fill_method=None)
    df_m["kn_ew_vol_chg_5d"] = df_m["kn_ew_vol_hat"].pct_change(5, fill_method=None)
    df_m["kn_corr_chg_21d"] = df_m["kn_avg_corr"].diff(21)
    return df_m


def compute_kalman_features_df(
    sec_ret: pd.DataFrame,
    spy_close: pd.Series | None = None,
    spy_high: pd.Series | None = None,
    spy_low: pd.Series | None = None,
    *,
    multi_eval_start: str = "2008-01-02",
    single_eval_start: str = "2021-01-04",
) -> pd.DataFrame | None:
    """Compute the full 19-column `kalman.pkl` feature table using the shared pure-NumPy engines.

    Used by both `backend/app/services/model_portfolio_daily.py` and
    `research/macro_factor_alloc/src/kalman_np.py` (single source of truth).
    """
    from app.services.kalman_cone import compute_single_kalman_h21_features

    df_m = compute_multi_dcc_kalman_features(sec_ret, multi_eval_start=multi_eval_start)
    if df_m is None:
        return None
    bundle = _load_multi_bundle()
    assert bundle is not None

    dates = df_m.index
    ann = math.sqrt(252.0)
    eval_s = np.asarray(dates >= pd.Timestamp(single_eval_start), dtype=bool)
    s_cols: dict[str, Any] = {}

    if spy_close is not None and not spy_close.empty:
        sp_c = pd.to_numeric(spy_close, errors="coerce").reindex(dates).ffill().bfill()
        sp_h = (
            pd.to_numeric(spy_high, errors="coerce").reindex(dates).fillna(sp_c)
            if spy_high is not None and not spy_high.empty
            else sp_c
        )
        sp_l = (
            pd.to_numeric(spy_low, errors="coerce").reindex(dates).fillna(sp_c)
            if spy_low is not None and not spy_low.empty
            else sp_c
        )
        spy_out = compute_single_kalman_h21_features(
            sp_c.to_numpy(dtype=np.float64),
            sp_h.to_numpy(dtype=np.float64),
            sp_l.to_numpy(dtype=np.float64),
        )
        if spy_out is not None:
            # Matches load_db.py / kalman_oos_history.csv.gz convention: sqrt(s2_hat) * sqrt(252)
            s_cols["kn_spy_vol_hat"] = np.where(
                eval_s, np.sqrt(np.maximum(spy_out["s2_hat"], 1e-12)) * ann, np.nan
            )
            s_cols["kn_spy_trend_z"] = np.where(eval_s, spy_out["trend_z"], np.nan)
            s_cols["kn_spy_z_hat"] = np.where(eval_s, spy_out["z_hat"], np.nan)

    r_mat = np.log1p(sec_ret[bundle["sectors"]].reindex(dates).fillna(0.0).clip(-0.95, 2.0).to_numpy(dtype=np.float64))
    ew_close = np.exp(np.cumsum(np.mean(r_mat, axis=1)))
    ew_out = compute_single_kalman_h21_features(ew_close, ew_close, ew_close)
    if ew_out is not None:
        s_cols["kn_mkt_ew_vol_hat"] = np.where(
            eval_s, np.sqrt(np.maximum(ew_out["s2_hat"], 1e-12)) * ann, np.nan
        )
        s_cols["kn_mkt_ew_trend_z"] = np.where(eval_s, ew_out["trend_z"], np.nan)
        s_cols["kn_mkt_ew_z_hat"] = np.where(eval_s, ew_out["z_hat"], np.nan)

    return pd.concat([df_m, pd.DataFrame(s_cols, index=dates)], axis=1) if s_cols else df_m
