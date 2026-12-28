"""Self-contained pure-NumPy Kalman-Net inference for macro_factor_alloc.

Computes the exact 19 `kalman.pkl` features from the committed production weights:
  - backend/app/assets/kalman_multi_dcc_weights.npz
  - backend/app/assets/kalman_single_weights.npz

Zero PyTorch, SciPy, or FastAPI/Pydantic dependencies. Used by `load_db.py` whenever
`research/kalman_net/cache/` is absent (e.g. GitHub Actions quarterly retrain runner).
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
ASSETS_DIR = REPO_ROOT / "backend" / "app" / "assets"
MULTI_WEIGHTS_PATH = ASSETS_DIR / "kalman_multi_dcc_weights.npz"
SINGLE_WEIGHTS_PATH = ASSETS_DIR / "kalman_single_weights.npz"

CYCLICAL_SECTORS = ["Information Technology", "Consumer Discretionary", "Industrials", "Financials"]
DEFENSIVE_SECTORS = ["Consumer Staples", "Utilities", "Health Care"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.minimum(np.maximum(x, -40.0), 40.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _clamp(v: float, lo: float, hi: float) -> float:
    return min(max(v, lo), hi)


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


def _rolling_mean_np(x: np.ndarray, window: int, min_periods: int) -> np.ndarray:
    n = len(x)
    out = np.full(n, np.nan, dtype=np.float64)
    cs = np.concatenate([[0.0], np.cumsum(x)])
    for i in range(n):
        s0 = max(0, i - window + 1)
        cnt = i - s0 + 1
        if cnt >= min_periods:
            out[i] = (cs[i + 1] - cs[s0]) / float(cnt)
    return out


def _rolling_skew_np(x: np.ndarray, window: int = 20, min_periods: int = 10) -> np.ndarray:
    n = len(x)
    out = np.zeros(n, dtype=np.float64)
    for i in range(min_periods - 1, n):
        s0 = max(0, i - window + 1)
        seg = x[s0 : i + 1]
        m = len(seg)
        if m < min_periods:
            continue
        mu = float(np.mean(seg))
        d = seg - mu
        m2 = float(np.mean(d * d))
        if m2 <= 1e-24:
            out[i] = 0.0
            continue
        m3 = float(np.mean(d * d * d))
        sk = (math.sqrt(m * (m - 1.0)) / (m - 2.0)) * (m3 / (m2**1.5))
        if math.isfinite(sk):
            out[i] = float(np.clip(sk, -5.0, 5.0))
    return out


# ---------------------------------------------------------------------------
# Multivariate DCC Kalman-Net (11 GICS sectors)
# ---------------------------------------------------------------------------
def _load_multi_bundle(weights_path: Path = MULTI_WEIGHTS_PATH) -> dict[str, Any]:
    raw = np.load(weights_path, allow_pickle=False)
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
        "em_params": em_params,
        "models": models,
    }


def _align_pca_columns(prev_lam: np.ndarray, lam_new: np.ndarray) -> np.ndarray:
    K = prev_lam.shape[1]
    abs_sim = np.abs(prev_lam.T @ lam_new)
    best_score = -1.0
    best_perm = tuple(range(K))
    for perm in itertools.permutations(range(K)):
        sc = sum(float(abs_sim[ri, ci]) for ri, ci in enumerate(perm))
        if sc > best_score:
            best_score = sc
            best_perm = perm
    aligned = lam_new[:, list(best_perm)].copy()
    for k in range(K):
        if float(prev_lam[:, k] @ aligned[:, k]) < 0.0:
            aligned[:, k] *= -1.0
    return aligned


def _compute_rolling_pca_loadings_np(r_clean: np.ndarray, K: int, W: int, M: int):
    t_len, n_assets = r_clean.shape
    lam_seq = np.zeros((t_len, n_assets, K), dtype=np.float64)
    refresh_mask = np.zeros(t_len, dtype=bool)
    eigvals_seq = np.zeros((t_len, K), dtype=np.float64)
    expl_var_seq = np.zeros(t_len, dtype=np.float64)

    u0 = np.ones((n_assets, 1), dtype=np.float64) / math.sqrt(n_assets)
    q_init, _ = np.linalg.qr(np.hstack([u0, np.eye(n_assets, K, dtype=np.float64)]))
    prev_lam = q_init[:, :K].copy()
    prev_eigs = np.zeros(K, dtype=np.float64)
    prev_expl = 0.0

    for t in range(t_len):
        if (t >= W - 1) and ((t == W - 1) or ((t - (W - 1)) % M == 0)):
            win = r_clean[t - W + 1 : t + 1]
            std = np.std(win, axis=0, ddof=1)
            std = np.where(std > 1e-8, std, 1.0)
            z = (win - np.mean(win, axis=0)) / std
            corr = (z.T @ z) / max(len(win) - 1, 1)
            corr = 0.5 * (corr + corr.T) + 1e-8 * np.eye(n_assets)
            evals, evecs = np.linalg.eigh(corr)
            order = np.argsort(evals)[::-1]
            evals_sorted = np.maximum(evals[order], 0.0)
            prev_lam = _align_pca_columns(prev_lam, evecs[:, order[:K]].copy())
            prev_eigs = evals_sorted[:K]
            prev_expl = float(np.sum(evals_sorted[:K]) / max(float(np.sum(evals_sorted)), 1e-8))
            refresh_mask[t] = True
        lam_seq[t] = prev_lam
        eigvals_seq[t] = prev_eigs
        expl_var_seq[t] = prev_expl
    return lam_seq, refresh_mask, eigvals_seq, expl_var_seq


def _build_multi_features_np(r_mat: np.ndarray, K: int, W: int, M: int) -> dict[str, np.ndarray]:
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

    ewma_mabs = np.empty(t_len, dtype=np.float64)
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
    pooled = np.nan_to_num(np.stack(cols, axis=1).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return {
        "pooled_feats": pooled,
        "lam_seq": lam_seq,
        "refresh_mask": refresh_mask,
        "asset_vol_base": asset_vol_base,
        "ewma_var_f_corr": ewma_var_f_corr,
        "idio_var_corr": idio_var_corr,
    }


def _build_corr_from_raw_np(raw_rho: np.ndarray, K: int) -> np.ndarray:
    L_c = np.eye(K, dtype=np.float64)
    if K > 1:
        bounded = 0.90 * np.tanh(raw_rho)
        idx = 0
        for i in range(1, K):
            for j in range(i):
                L_c[i, j] = bounded[idx]
                idx += 1
        L_c = L_c / np.maximum(np.linalg.norm(L_c, axis=-1, keepdims=True), 1e-12)
    corr = L_c @ L_c.T
    return 0.5 * (corr + corr.T) + 1e-6 * np.eye(K, dtype=np.float64)


def _rotate_state_pca_np(
    x: np.ndarray, P: np.ndarray, lam_old: np.ndarray, lam_new: np.ndarray, K: int, N: int, jitter: float = 1e-9
):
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
    htr_w, htr_b = params["htr_w"], params["htr_b"]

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

        x_p = F @ x
        P_p = F @ P @ F.T + Q
        P_p = 0.5 * (P_p + P_p.T)

        nu = Y_rel[t] - H_t @ x_p
        HP = H_t @ P_p
        S = 0.5 * (HP @ H_t.T + R + (HP @ H_t.T + R).T) + jitter_eye_n

        L_S = np.linalg.cholesky(S)
        z_hp = np.linalg.solve(L_S, HP)
        K_gain = np.linalg.solve(L_S.T, z_hp).T

        x = x_p + K_gain @ nu
        i_kh = eye_d - K_gain @ H_t
        P = i_kh @ P_p @ i_kh.T + K_gain @ R @ K_gain.T
        P = 0.5 * (P + P.T) + jitter_eye_d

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
        Sigma_raw = Sf + np.diag(ivb_c[t] * ivol_mult)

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

    return {"Sigma_hat": sigma_out, "disp_hat": disp_out, "z_hat": zhat_out, "trend_z": tz_out}


# ---------------------------------------------------------------------------
# Single-asset Kalman-Net (SPY & EW-market)
# ---------------------------------------------------------------------------
def _load_single_h21_bundle(weights_path: Path = SINGLE_WEIGHTS_PATH) -> dict[str, Any]:
    raw = np.load(weights_path, allow_pickle=False)
    n_seeds = int(raw["n_seeds"])
    L = int(raw["L"])
    h = 21
    er = raw[f"h{h}_em_ratios"]
    em_ratios = (float(er[0]), float(er[1]), float(er[2]))
    models: list[dict[str, np.ndarray]] = []
    for si in range(n_seeds):
        p = f"h{h}_s{si}_"
        models.append({
            "scaler_mean": raw[p + "scaler_mean"].astype(np.float64),
            "scaler_std": raw[p + "scaler_std"].astype(np.float64),
            "w_ih": raw[p + "gru_weight_ih"].astype(np.float64),
            "w_hh": raw[p + "gru_weight_hh"].astype(np.float64),
            "b_ih": raw[p + "gru_bias_ih"].astype(np.float64),
            "b_hh": raw[p + "gru_bias_hh"].astype(np.float64),
            "hq_w": raw[p + "h_q_weight"].astype(np.float64),
            "hq_b": raw[p + "h_q_bias"].astype(np.float64),
            "hv_w": raw[p + "h_var_weight"].astype(np.float64),
            "hv_b": raw[p + "h_var_bias"].astype(np.float64),
            "htr_w": raw[p + "h_tr_weight"].astype(np.float64),
            "htr_b": raw[p + "h_tr_bias"].astype(np.float64),
        })
    return {"h": h, "L": L, "em_ratios": em_ratios, "models": models}


def _build_single_static_features_np(close: np.ndarray, high: np.ndarray, low: np.ndarray):
    n = len(close)
    with np.errstate(invalid="ignore", divide="ignore"):
        y = np.where(close > 0.0, np.log(close), np.nan)
    r = np.full(n, np.nan, dtype=np.float64)
    r[1:] = y[1:] - y[:-1]

    v5 = np.where(np.isfinite(_v := _causal_ewma_var_1d(r, 5.0)), _v, 1e-4)
    v20 = np.where(np.isfinite(_v := _causal_ewma_var_1d(r, 20.0)), _v, 1e-4)
    v60 = np.where(np.isfinite(_v := _causal_ewma_var_1d(r, 60.0)), _v, 1e-4)
    s5 = np.sqrt(np.maximum(v5, 1e-10))
    s20 = np.sqrt(np.maximum(v20, 1e-10))
    s60 = np.sqrt(np.maximum(v60, 1e-10))

    r_clean = np.where(np.isfinite(r), r, 0.0)
    log_vol_5, log_vol_20, log_vol_60 = np.log(s5), np.log(s20), np.log(s60)
    mean_20 = _rolling_mean_np(r_clean, 20, 5)
    skew_20 = _rolling_skew_np(r_clean, 20, 10)
    with np.errstate(invalid="ignore", divide="ignore"):
        ok_hl = (high > 0.0) & (low > 0.0) & (high >= low)
        hl_rng = np.where(
            ok_hl,
            np.log(np.where(ok_hl, high / low, 1.0)) / math.sqrt(4.0 * math.log(2.0)),
            np.abs(r_clean),
        )
    park_20 = _rolling_mean_np(np.where(np.isfinite(hl_rng), hl_rng, 0.0), 20, 5)

    feats = np.stack([
        np.clip(r_clean / s20, -8.0, 8.0),
        np.clip(r_clean, -0.25, 0.25),
        np.clip(np.abs(r_clean) / s20, 0.0, 8.0),
        log_vol_5,
        log_vol_20,
        log_vol_60,
        np.clip(log_vol_5 - log_vol_20, -2.5, 2.5),
        np.clip(log_vol_20 - log_vol_60, -2.5, 2.5),
        np.clip(np.nan_to_num(mean_20, nan=0.0) / s20, -5.0, 5.0),
        skew_20,
        np.clip(np.nan_to_num(park_20, nan=0.0) / s20, 0.0, 6.0),
    ], axis=1).astype(np.float64)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0), v20, r


def _run_single_kf_np(
    y_rel: np.ndarray,
    feats_sc: np.ndarray,
    ewma_var: np.ndarray,
    Q0: np.ndarray,
    R0: float,
    params: dict[str, np.ndarray],
    L: int,
    h: int,
    jitter: float = 1e-9,
) -> dict[str, np.ndarray]:
    T = len(y_rel)
    hid_dim = params["w_hh"].shape[1]
    w_ih, w_hh = params["w_ih"], params["w_hh"]
    b_ih, b_hh = params["b_ih"], params["b_hh"]
    hq_w, hq_b = params["hq_w"], params["hq_b"]
    hv_w, hv_b = params["hv_w"][0], float(params["hv_b"][0])
    htr_w, htr_b = params["htr_w"][0], float(params["htr_b"][0])

    x0_v, x1_v = float(y_rel[0]), 0.0
    p00, p01, p11 = max(R0 * 100.0, 1e-4), 0.0, max(R0, 1e-6)
    hid = np.zeros(hid_dim, dtype=np.float64)
    s0, s1, s2 = 1.0, 1.0, 1.0
    q00_b, q11_b = float(Q0[0, 0]), float(Q0[1, 1])

    sqrt_L = math.sqrt(L)
    log_h = math.log(h)
    two_h = 2 * hid_dim

    d_static = feats_sc.shape[1]
    gi_static = feats_sc @ w_ih[:, :d_static].T + b_ih
    w_ih_dyn = w_ih[:, d_static:]
    f_dyn = np.empty(4, dtype=np.float64)
    y_list = y_rel.tolist()
    v_list = ewma_var.tolist()

    trend_z_out = np.empty(T, dtype=np.float64)
    s2_out = np.empty(T, dtype=np.float64)
    zhat_out = np.empty(T, dtype=np.float64)

    for t in range(T):
        xp0 = x0_v + x1_v
        xp1 = x1_v
        pp00 = p00 + 2.0 * p01 + p11 + s0 * q00_b
        pp01 = p01 + p11
        pp11 = p11 + s1 * q11_b
        R = max(s2 * R0, 1e-10)

        nu = y_list[t] - xp0
        S = max(pp00 + R + jitter, 1e-10)
        k0 = pp00 / S
        k1 = pp01 / S
        x0_v = xp0 + k0 * nu
        x1_v = xp1 + k1 * nu

        a, c = 1.0 - k0, -k1
        m00, m01 = a * pp00, a * pp01
        m10, m11 = c * pp00 + pp01, c * pp01 + pp11
        p00 = m00 * a + k0 * k0 * R + jitter
        p01 = 0.5 * ((m00 * c + m01 + k0 * k1 * R) + (m10 * a + k1 * k0 * R))
        p11 = m10 * c + m11 + k1 * k1 * R + jitter

        v_t = max(v_list[t], 1e-10)
        trend_z = x1_v * sqrt_L / math.sqrt(v_t)
        slope_tstat = x1_v / math.sqrt(max(1e-12, p11))

        f_dyn[0] = _clamp(nu / math.sqrt(S), -8.0, 8.0)
        f_dyn[1] = _clamp((nu * nu) / S - 1.0, -1.0, 15.0)
        f_dyn[2] = _clamp(trend_z, -6.0, 6.0)
        f_dyn[3] = _clamp(slope_tstat, -6.0, 6.0)

        gi = gi_static[t] + w_ih_dyn @ f_dyn
        gh = w_hh @ hid + b_hh
        r_g = _sigmoid(gi[:hid_dim] + gh[:hid_dim])
        z_g = _sigmoid(gi[hid_dim:two_h] + gh[hid_dim:two_h])
        n_g = np.tanh(gi[two_h:] + r_g * gh[two_h:])
        hid = (1.0 - z_g) * n_g + z_g * hid

        raw_q = hq_w @ hid + hq_b
        s0 = math.exp(_clamp(float(raw_q[0]), -2.0, 2.0))
        s1 = math.exp(_clamp(float(raw_q[1]), -2.0, 2.0))
        s2 = math.exp(_clamp(float(raw_q[2]), -2.0, 2.0))

        logvar_t = log_h + math.log(v_t) + _clamp(float(hv_w @ hid) + hv_b, -3.0, 3.0)
        s2_out[t] = math.exp(min(max(logvar_t, -25.0), 5.0))
        zhat_out[t] = _clamp(float(htr_w @ hid) + htr_b, -5.0, 5.0)
        trend_z_out[t] = trend_z

    return {"s2_hat": s2_out, "trend_z": trend_z_out, "z_hat": zhat_out}


def _run_single_ensemble_on_series(
    close: np.ndarray, high: np.ndarray, low: np.ndarray, bundle: dict[str, Any]
) -> dict[str, np.ndarray]:
    feats, v20, r = _build_single_static_features_np(close, high, low)
    y = np.log(np.maximum(close, 1e-12))
    y_rel = y - y[0]
    r_fin = r[np.isfinite(r)]
    # Match expanding-style scale anchored on historical sample variance
    var0 = max(float(np.var(r_fin[: min(len(r_fin), 1260)])) if len(r_fin) >= 20 else 2e-4, 1e-7)
    er = bundle["em_ratios"]
    Q0 = np.diag([max(var0 * er[0], 1e-9), max(var0 * er[1], 1e-11)])
    R0 = max(var0 * er[2], 1e-9)
    n_s = float(len(bundle["models"]))
    acc_s2 = np.zeros(len(close), dtype=np.float64)
    acc_tz = np.zeros(len(close), dtype=np.float64)
    acc_zh = np.zeros(len(close), dtype=np.float64)
    for m in bundle["models"]:
        f_sc = np.clip((feats - m["scaler_mean"]) / m["scaler_std"], -6.0, 6.0)
        out = _run_single_kf_np(y_rel, f_sc, v20, Q0, R0, m, L=bundle["L"], h=bundle["h"])
        acc_s2 += np.log(np.maximum(out["s2_hat"], 1e-12))
        acc_tz += out["trend_z"]
        acc_zh += out["z_hat"]
    return {
        "s2_hat": np.exp(acc_s2 / n_s),
        "trend_z": acc_tz / n_s,
        "z_hat": acc_zh / n_s,
    }


def compute_kalman_features_from_weights(
    sec_ret: pd.DataFrame,
    spy_ohlc: pd.DataFrame | None = None,
    *,
    multi_weights_path: Path = MULTI_WEIGHTS_PATH,
    single_weights_path: Path = SINGLE_WEIGHTS_PATH,
    multi_eval_start: str = "2008-01-02",
    single_eval_start: str = "2021-01-04",
) -> pd.DataFrame:
    """Compute the full 19-column `kalman.pkl` feature table using pure-NumPy inference."""
    if not multi_weights_path.exists():
        raise FileNotFoundError(f"Missing Kalman Multi-DCC weights: {multi_weights_path}")

    mb = _load_multi_bundle(multi_weights_path)
    sectors = mb["sectors"]
    missing = [s for s in sectors if s not in sec_ret.columns]
    if missing:
        raise ValueError(f"Sector returns missing columns required by Multi-DCC weights: {missing}")

    sr = sec_ret[sectors].sort_index().fillna(0.0).clip(-0.95, 2.0)
    dates = pd.to_datetime(sr.index)
    r_mat = np.log1p(sr.to_numpy(dtype=np.float64))
    log_px = np.cumsum(r_mat, axis=0)
    Y_rel = log_px - log_px[0:1, :]

    mf = _build_multi_features_np(r_mat, K=mb["K"], W=mb["W"], M=mb["M"])
    T, N = Y_rel.shape
    K = mb["K"]
    acc_sig = np.zeros((T, N, N), dtype=np.float64)
    acc_log_disp = np.zeros(T, dtype=np.float64)
    acc_zh = np.zeros((T, K), dtype=np.float64)
    acc_tz = np.zeros((T, K), dtype=np.float64)
    n_s = float(len(mb["models"]))
    for m in mb["models"]:
        f_sc = np.clip((mf["pooled_feats"] - m["scaler_mean"]) / m["scaler_std"], -6.0, 6.0)
        out = _run_multi_kf_np(
            Y_rel=Y_rel,
            feats_sc=f_sc,
            lam_seq=mf["lam_seq"],
            refresh_mask=mf["refresh_mask"],
            evf=mf["ewma_var_f_corr"],
            ivb=mf["idio_var_corr"],
            vol_base=mf["asset_vol_base"],
            em_params=mb["em_params"],
            params=m,
            L=mb["L"],
        )
        acc_sig += out["Sigma_hat"]
        acc_log_disp += np.log(np.maximum(out["disp_hat"], 1e-8))
        acc_zh += out["z_hat"]
        acc_tz += out["trend_z"]

    sig_ens = acc_sig / n_s
    disp_ens = np.exp(acc_log_disp / n_s)
    zh_ens = acc_zh / n_s
    tz_ens = acc_tz / n_s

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
            cyc_def_vol_ratio[t] = float(np.mean(np.sqrt(dv[cyc_idx])) / max(np.mean(np.sqrt(dv[def_idx])), 1e-8))

    df_m = pd.DataFrame({
        "kn_disp_hat": np.where(mask, disp_ens * ann, np.nan),
        "kn_ew_vol_hat": ew_vol,
        "kn_avg_corr": avg_corr,
        "kn_cyc_def_vol_ratio": cyc_def_vol_ratio,
        "kn_z_hat_pc1": np.where(mask, zh_ens[:, 0], np.nan),
        "kn_trend_z_pc1": np.where(mask, tz_ens[:, 0], np.nan),
        "kn_z_hat_pc2": np.where(mask, zh_ens[:, 1], np.nan),
        "kn_trend_z_pc2": np.where(mask, tz_ens[:, 1], np.nan),
    }, index=dates)
    df_m["kn_disp_pct_3y"] = df_m["kn_disp_hat"].rolling(756, min_periods=63).rank(pct=True)
    df_m["kn_ew_vol_pct_3y"] = df_m["kn_ew_vol_hat"].rolling(756, min_periods=63).rank(pct=True)
    df_m["kn_disp_chg_21d"] = df_m["kn_disp_hat"].pct_change(21, fill_method=None)
    df_m["kn_ew_vol_chg_5d"] = df_m["kn_ew_vol_hat"].pct_change(5, fill_method=None)
    df_m["kn_corr_chg_21d"] = df_m["kn_avg_corr"].diff(21)
    parts = [df_m]

    if single_weights_path.exists():
        sb = _load_single_h21_bundle(single_weights_path)
        s_cols: dict[str, Any] = {}
        # 1. SPY single-asset Kalman-Net
        if spy_ohlc is not None and not spy_ohlc.empty and "Close" in spy_ohlc.columns:
            sp = spy_ohlc.copy()
            sp.index = pd.to_datetime(sp.index)
            sp = sp[~sp.index.duplicated(keep="last")].sort_index()
            sp_c = pd.to_numeric(sp["Close"], errors="coerce").reindex(dates).ffill().bfill()
            sp_h = pd.to_numeric(sp.get("High", sp["Close"]), errors="coerce").reindex(dates).ffill().bfill()
            sp_l = pd.to_numeric(sp.get("Low", sp["Close"]), errors="coerce").reindex(dates).ffill().bfill()
            eval_s = np.asarray(dates >= pd.Timestamp(single_eval_start), dtype=bool)
            spy_out = _run_single_ensemble_on_series(
                sp_c.to_numpy(dtype=np.float64),
                sp_h.to_numpy(dtype=np.float64),
                sp_l.to_numpy(dtype=np.float64),
                sb,
            )
            # Matches load_db.py's exact convention: sqrt(s2_hat) * sqrt(252)
            s_cols["kn_spy_vol_hat"] = np.where(eval_s, np.sqrt(np.maximum(spy_out["s2_hat"], 1e-12)) * ann, np.nan)
            s_cols["kn_spy_trend_z"] = np.where(eval_s, spy_out["trend_z"], np.nan)
            s_cols["kn_spy_z_hat"] = np.where(eval_s, spy_out["z_hat"], np.nan)

        # 2. Equal-weight 11-sector market index single-asset Kalman-Net
        ew_r = np.mean(r_mat, axis=1)
        ew_close = np.exp(np.cumsum(ew_r))
        eval_s = np.asarray(dates >= pd.Timestamp(single_eval_start), dtype=bool)
        ew_out = _run_single_ensemble_on_series(ew_close, ew_close, ew_close, sb)
        s_cols["kn_mkt_ew_vol_hat"] = np.where(eval_s, np.sqrt(np.maximum(ew_out["s2_hat"], 1e-12)) * ann, np.nan)
        s_cols["kn_mkt_ew_trend_z"] = np.where(eval_s, ew_out["trend_z"], np.nan)
        s_cols["kn_mkt_ew_z_hat"] = np.where(eval_s, ew_out["z_hat"], np.nan)
        parts.append(pd.DataFrame(s_cols, index=dates))

    return pd.concat(parts, axis=1)
