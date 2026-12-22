"""Differentiable float64 Kalman filters (single-asset and multivariate) + EM/MLE baselines."""

from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import minimize

from .models import MultivariateNet, SingleAssetNet


def joseph_update(
    P_p: torch.Tensor,
    K_gain: torch.Tensor,
    H: torch.Tensor,
    R: torch.Tensor,
    jitter: float = 1e-9,
) -> torch.Tensor:
    """Exact Joseph-form covariance update for numerical PSD stability (Rule R5).

    Supports batched tensors:
        P_p:    (..., D, D)
        K_gain: (..., D, M)
        H:      (..., M, D)
        R:      (..., M, M)
    """
    d_state = P_p.shape[-1]
    eye_d = torch.eye(d_state, dtype=P_p.dtype, device=P_p.device)
    i_kh = eye_d - K_gain @ H
    term1 = i_kh @ P_p @ i_kh.transpose(-1, -2)
    term2 = K_gain @ R @ K_gain.transpose(-1, -2)
    P_upd = term1 + term2
    P_upd = 0.5 * (P_upd + P_upd.transpose(-1, -2))
    return P_upd + jitter * eye_d


def build_corr_from_raw(raw_rho: torch.Tensor, k_factors: int) -> torch.Tensor:
    """Construct strictly PD unit-diagonal correlation matrix (..., K, K) via Cholesky rows."""
    batch_shape = raw_rho.shape[:-1]
    L_c = torch.eye(k_factors, dtype=raw_rho.dtype, device=raw_rho.device).expand(*batch_shape, k_factors, k_factors).clone()
    if k_factors > 1:
        bounded = 0.90 * torch.tanh(raw_rho)
        idx = 0
        for i in range(1, k_factors):
            for j in range(i):
                L_c[..., i, j] = bounded[..., idx]
                idx += 1
        row_norm = torch.linalg.norm(L_c, dim=-1, keepdim=True).clamp(min=1e-12)
        L_c = L_c / row_norm
    corr = L_c @ L_c.transpose(-1, -2)
    corr = 0.5 * (corr + corr.transpose(-1, -2))
    # Guarantee exact 1.0 diagonal numerically
    diag_eye = torch.eye(k_factors, dtype=raw_rho.dtype, device=raw_rho.device)
    return corr + 1e-6 * diag_eye


def rotate_state_for_pca_refresh(
    x: torch.Tensor,
    P: torch.Tensor,
    lam_old: torch.Tensor,
    lam_new: torch.Tensor,
    K: int,
    N: int,
    jitter: float = 1e-9,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate Kalman state [mu, b, s] and covariance P smoothly when Lam updates.

    Exact projection guarantees H_new @ x_new == H_old @ x_old identically (zero innovation jump):
        O = Lam_new^T @ Lam_old   (K, K)
        E = Lam_old - Lam_new @ O (N, K)
        mu_new = O @ mu_old
        b_new  = O @ b_old
        s_new  = s_old + E @ mu_old
    """
    d_state = 2 * K + N
    dtype, device = x.dtype, x.device
    O = lam_new.transpose(-1, -2) @ lam_old  # (..., K, K)
    E = lam_old - lam_new @ O  # (..., N, K)

    J = torch.zeros((*x.shape[:-1], d_state, d_state), dtype=dtype, device=device)
    J[..., :K, :K] = O
    J[..., K : 2 * K, K : 2 * K] = O
    J[..., 2 * K :, :K] = E
    eye_n = torch.eye(N, dtype=dtype, device=device)
    J[..., 2 * K :, 2 * K :] = eye_n

    x_new = torch.matmul(J, x.unsqueeze(-1)).squeeze(-1)
    P_new = J @ P @ J.transpose(-1, -2)
    P_new = 0.5 * (P_new + P_new.transpose(-1, -2))
    eye_d = torch.eye(d_state, dtype=dtype, device=device)
    P_new = P_new + jitter * eye_d
    return x_new, P_new


def run_single_asset_kf(
    y: torch.Tensor,
    static_feats: torch.Tensor,
    ewma_var: torch.Tensor,
    Q0: torch.Tensor,
    R0: torch.Tensor,
    net: SingleAssetNet | None,
    L: int = 21,
    h: int = 21,
    scale_clip: tuple[float, float] = (-2.0, 2.0),
    jitter: float = 1e-9,
    x0: torch.Tensor | None = None,
    P0: torch.Tensor | None = None,
    hid0: torch.Tensor | None = None,
    s0: torch.Tensor | None = None,
    freeze_scales: bool = False,
) -> dict[str, torch.Tensor]:
    """Run differentiable batched single-asset local linear trend Kalman filter (float64).

    Args:
        y:            (B, T) zero-anchored log-prices
        static_feats: (B, T, D_static) strictly causal scaled features
        ewma_var:     (B, T) causal EWMA variance (hl=20)
        Q0:           (B, 2, 2) baseline process noise covariance
        R0:           (B,) baseline observation noise variance
        net:          SingleAssetNet or None (if None, scales fixed at 1.0)
        freeze_scales: if True, keep Q_t=Q0, R_t=R0 even when net runs heads (for ablations)
    """
    y = y.to(torch.float64)
    static_feats = static_feats.to(torch.float64)
    ewma_var = torch.nan_to_num(ewma_var.to(torch.float64), nan=1e-4, posinf=1.0, neginf=1e-10).clamp(min=1e-10)
    Q0 = Q0.to(torch.float64)
    R0 = R0.to(torch.float64).clamp(min=1e-10)

    B, T = y.shape
    dtype, device = y.dtype, y.device

    F = torch.tensor([[1.0, 1.0], [0.0, 1.0]], dtype=dtype, device=device)
    H = torch.tensor([[1.0, 0.0]], dtype=dtype, device=device)
    eye2 = torch.eye(2, dtype=dtype, device=device)

    if x0 is None:
        x = torch.zeros((B, 2), dtype=dtype, device=device)
        x[:, 0] = y[:, 0]
    else:
        x = x0.to(dtype=dtype, device=device).clone()

    if P0 is None:
        P = torch.zeros((B, 2, 2), dtype=dtype, device=device)
        # Scale initial covariance sensibly to asset variance
        P[:, 0, 0] = torch.maximum(R0 * 100.0, torch.tensor(1e-4, dtype=dtype, device=device))
        P[:, 1, 1] = torch.maximum(R0 * 1.0, torch.tensor(1e-6, dtype=dtype, device=device))
    else:
        P = P0.to(dtype=dtype, device=device).clone()

    hid_dim = net.hid_dim if net is not None else 32
    hid = torch.zeros((B, hid_dim), dtype=dtype, device=device) if hid0 is None else hid0.to(dtype=dtype, device=device)
    s = torch.ones((B, 3), dtype=dtype, device=device) if s0 is None else s0.to(dtype=dtype, device=device)

    lo_c, hi_c = scale_clip
    sqrt_L = float(np.sqrt(L))
    log_h = float(np.log(h))

    nu_list, S_list, lvl_list, slp_list, pslp_list = [], [], [], [], []
    tz_list, logvar_list, zhat_list, tp_list, logscale_list = [], [], [], [], []

    q00_base = Q0[:, 0, 0]
    q11_base = Q0[:, 1, 1]

    for t in range(T):
        a_lvl = s[:, 0]
        a_slp = s[:, 1]
        beta = s[:, 2]

        Q = torch.zeros((B, 2, 2), dtype=dtype, device=device)
        Q[:, 0, 0] = a_lvl * q00_base
        Q[:, 1, 1] = a_slp * q11_base
        R = (beta * R0).clamp(min=1e-10)

        # Predict
        x_p = torch.matmul(x, F.T)
        P_p = F @ P @ F.T + Q

        # Update (scalar S)
        nu = y[:, t] - x_p[:, 0]
        S = (P_p[:, 0, 0] + R + jitter).clamp(min=1e-10)
        K_gain = P_p[:, :, 0] / S.unsqueeze(-1)  # (B, 2)
        x = x_p + K_gain * nu.unsqueeze(-1)
        P = joseph_update(
            P_p,
            K_gain.unsqueeze(-1),
            H.expand(B, 1, 2),
            R.view(B, 1, 1),
            jitter=jitter,
        )

        # Filtered outputs at t
        sigma_hat = torch.sqrt(ewma_var[:, t])
        trend_z = x[:, 1] * sqrt_L / sigma_hat
        p_slp = P[:, 1, 1].clamp(min=1e-12)
        slope_tstat = x[:, 1] / torch.sqrt(p_slp)

        # Log scales actually applied at step t (before computing t+1 scales)
        log_s_applied = torch.log(s)

        if net is not None:
            sqrt_S = torch.sqrt(S)
            innov_z = (nu / sqrt_S).clamp(-8.0, 8.0)
            nis_c = ((nu * nu) / S - 1.0).clamp(-1.0, 15.0)
            tz_in = trend_z.clamp(-6.0, 6.0)
            st_in = slope_tstat.clamp(-6.0, 6.0)
            f_t = torch.cat(
                [static_feats[:, t, :], innov_z.unsqueeze(-1), nis_c.unsqueeze(-1), tz_in.unsqueeze(-1), st_in.unsqueeze(-1)],
                dim=-1,
            )
            out_step = net.step(f_t, hid)
            hid = out_step["hid"]
            raw_s = out_step["raw_q"]
            if freeze_scales:
                s = torch.ones((B, 3), dtype=dtype, device=device)
            else:
                s = torch.exp(raw_s.clamp(lo_c, hi_c))
            # Scale-invariant variance forecast anchored at h * ewma_var[t]
            logvar_t = log_h + torch.log(ewma_var[:, t]) + out_step["raw_var"].squeeze(-1).clamp(-3.0, 3.0)
            zhat_t = out_step["z_hat"].squeeze(-1).clamp(-5.0, 5.0)
            tp_t = out_step["tp_logit"].squeeze(-1).clamp(-10.0, 10.0)
        else:
            logvar_t = log_h + torch.log(ewma_var[:, t])
            zhat_t = trend_z.clamp(-5.0, 5.0)
            tp_t = torch.zeros((B,), dtype=dtype, device=device)

        nu_list.append(nu)
        S_list.append(S)
        lvl_list.append(x[:, 0])
        slp_list.append(x[:, 1])
        pslp_list.append(p_slp)
        tz_list.append(trend_z)
        logvar_list.append(logvar_t)
        zhat_list.append(zhat_t)
        tp_list.append(tp_t)
        logscale_list.append(log_s_applied)

    return {
        "nu": torch.stack(nu_list, dim=1),
        "S": torch.stack(S_list, dim=1),
        "level": torch.stack(lvl_list, dim=1),
        "slope": torch.stack(slp_list, dim=1),
        "P_slope": torch.stack(pslp_list, dim=1),
        "trend_z": torch.stack(tz_list, dim=1),
        "logvar": torch.stack(logvar_list, dim=1),
        "z_hat": torch.stack(zhat_list, dim=1),
        "tp_logit": torch.stack(tp_list, dim=1),
        "log_scale": torch.stack(logscale_list, dim=1),
        "last_x": x,
        "last_P": P,
        "last_hid": hid,
        "last_s": s,
    }


def run_multivariate_kf(
    Y: torch.Tensor,
    pooled_feats: torch.Tensor,
    lam_seq: torch.Tensor,
    refresh_mask: torch.Tensor,
    ewma_var_f: torch.Tensor,
    idio_var_base: torch.Tensor,
    q_lvl0: torch.Tensor,
    q_slp0: torch.Tensor,
    Q_s0: torch.Tensor,
    R0: torch.Tensor,
    Phi: torch.Tensor,
    net: MultivariateNet | None,
    L: int = 21,
    scale_clip: tuple[float, float] = (-2.0, 2.0),
    jitter: float = 1e-9,
    x0: torch.Tensor | None = None,
    P0: torch.Tensor | None = None,
    hid0: torch.Tensor | None = None,
    s0: torch.Tensor | None = None,
    lam0: torch.Tensor | None = None,
    freeze_scales: bool = False,
    asset_vol_base: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Run differentiable batched multivariate factor+spread Kalman filter (float64).

    Args:
        Y:             (B, T, N) zero-anchored log-prices
        pooled_feats:  (B, T, D_pool) strictly causal permutation-invariant features
        lam_seq:       (B, T, N, K) rolling PCA loadings (aligned across refreshes)
        refresh_mask:  (B, T) bool tensor where Lam_t changes
        ewma_var_f:    (B, T, K) causal factor variances (hl=20)
        idio_var_base: (B, T, N) causal idiosyncratic variances (hl=20)
        q_lvl0:        (K,) baseline factor level process variance
        q_slp0:        (K,) baseline factor slope process variance
        Q_s0:          (N, N) baseline idiosyncratic spread process covariance
        R0:            (N, N) baseline observation noise covariance (diagonal)
        Phi:           (N,) AR(1) persistence in [0.90, 0.995]
    """
    Y = Y.to(torch.float64)
    pooled_feats = pooled_feats.to(torch.float64)
    lam_seq = lam_seq.to(torch.float64)
    ewma_var_f = ewma_var_f.to(torch.float64).clamp(min=1e-10)
    idio_var_base = idio_var_base.to(torch.float64).clamp(min=1e-10)
    q_lvl0 = q_lvl0.to(torch.float64).clamp(min=1e-12)
    q_slp0 = q_slp0.to(torch.float64).clamp(min=1e-12)
    Q_s0 = Q_s0.to(torch.float64)
    R0 = R0.to(torch.float64)
    Phi = Phi.to(torch.float64).clamp(0.90, 0.995)
    vol_base = asset_vol_base.to(torch.float64).clamp(min=1e-6) if asset_vol_base is not None else None

    B, T, N = Y.shape
    K = lam_seq.shape[-1]
    d_state = 2 * K + N
    dtype, device = Y.dtype, Y.device

    eye_k = torch.eye(K, dtype=dtype, device=device)
    eye_n = torch.eye(N, dtype=dtype, device=device)
    eye_d = torch.eye(d_state, dtype=dtype, device=device)

    # Constant block-diagonal transition matrix F
    F = torch.zeros((d_state, d_state), dtype=dtype, device=device)
    F[:K, :K] = eye_k
    F[:K, K : 2 * K] = eye_k
    F[K : 2 * K, K : 2 * K] = eye_k
    F[2 * K :, 2 * K :] = torch.diag(Phi)

    if x0 is None:
        x = torch.zeros((B, d_state), dtype=dtype, device=device)
        lam_init = lam_seq[:, 0]
        # Initialize mu = Lam^T @ Y_0, s = (I - Lam Lam^T) @ Y_0 so H @ x0 == Y_0 exactly
        mu0 = torch.matmul(lam_init.transpose(-1, -2), Y[:, 0].unsqueeze(-1)).squeeze(-1)
        x[:, :K] = mu0
        x[:, 2 * K :] = Y[:, 0] - torch.matmul(lam_init, mu0.unsqueeze(-1)).squeeze(-1)
    else:
        x = x0.to(dtype=dtype, device=device).clone()

    if P0 is None:
        P = torch.zeros((B, d_state, d_state), dtype=dtype, device=device)
        r_med = torch.diag(R0).median().clamp(min=1e-6)
        P[:, :K, :K] = eye_k * (r_med * 50.0)
        P[:, K : 2 * K, K : 2 * K] = eye_k * (r_med * 0.5)
        P[:, 2 * K :, 2 * K :] = eye_n * (r_med * 10.0)
    else:
        P = P0.to(dtype=dtype, device=device).clone()

    prev_lam = lam_seq[:, 0] if lam0 is None else lam0.to(dtype=dtype, device=device)
    hid_dim = net.hid_dim if net is not None else 64
    hid = torch.zeros((B, hid_dim), dtype=dtype, device=device) if hid0 is None else hid0.to(dtype=dtype, device=device)
    s = torch.ones((B, 2 * K + 2), dtype=dtype, device=device) if s0 is None else s0.to(dtype=dtype, device=device)

    lo_c, hi_c = scale_clip
    sqrt_L = float(np.sqrt(L))

    nu_list, S_list, Sigma_list, disp_list, zhat_list = [], [], [], [], []
    tz_list, mu_list, slp_list, spread_list, logscale_list = [], [], [], [], []

    for t in range(T):
        lam_t = lam_seq[:, t]  # (B, N, K)
        # Rotate state smoothly if PCA basis refreshed at step t
        do_rot = refresh_mask[:, t]
        if bool(torch.any(do_rot)):
            x_rot, P_rot = rotate_state_for_pca_refresh(x, P, prev_lam, lam_t, K=K, N=N, jitter=jitter)
            x = torch.where(do_rot.unsqueeze(-1), x_rot, x)
            P = torch.where(do_rot.view(B, 1, 1), P_rot, P)
        prev_lam = lam_t

        # Build H_t = [Lam_t, 0_{N,K}, I_N]  (B, N, d_state)
        H_t = torch.zeros((B, N, d_state), dtype=dtype, device=device)
        H_t[:, :, :K] = lam_t
        H_t[:, :, 2 * K :] = eye_n

        # Build Q_t and R_t from previous-step scales (R1, R2)
        a_lvl = s[:, :K]
        a_slp = s[:, K : 2 * K]
        a_idio = s[:, 2 * K]
        beta = s[:, 2 * K + 1]

        Proj = eye_n - lam_t @ lam_t.transpose(-1, -2)  # (B, N, N)
        Q_s_proj = Proj @ Q_s0 @ Proj.transpose(-1, -2)
        Q_s_proj = 0.5 * (Q_s_proj + Q_s_proj.transpose(-1, -2))

        Q = torch.zeros((B, d_state, d_state), dtype=dtype, device=device)
        for k_i in range(K):
            Q[:, k_i, k_i] = a_lvl[:, k_i] * q_lvl0[k_i]
            Q[:, K + k_i, K + k_i] = a_slp[:, k_i] * q_slp0[k_i]
        Q[:, 2 * K :, 2 * K :] = a_idio.view(B, 1, 1) * Q_s_proj
        R = (beta.view(B, 1, 1) * R0) + jitter * eye_n

        # Predict
        x_p = torch.matmul(x, F.T)
        P_p = F @ P @ F.transpose(-1, -2) + Q
        P_p = 0.5 * (P_p + P_p.transpose(-1, -2))

        # Update via Cholesky solve on S (B, N, N)
        y_hat = torch.matmul(H_t, x_p.unsqueeze(-1)).squeeze(-1)
        nu = Y[:, t] - y_hat  # (B, N)
        S = H_t @ P_p @ H_t.transpose(-1, -2) + R
        S = 0.5 * (S + S.transpose(-1, -2)) + jitter * eye_n

        L_S = torch.linalg.cholesky(S)
        # Solve S @ K_T = H_t @ P_p  =>  K_gain = (S^{-1} H_t P_p)^T
        HP = H_t @ P_p  # (B, N, d_state)
        K_T = torch.cholesky_solve(HP, L_S)
        K_gain = K_T.transpose(-1, -2)  # (B, d_state, N)

        x = x_p + torch.matmul(K_gain, nu.unsqueeze(-1)).squeeze(-1)
        P = joseph_update(P_p, K_gain, H_t, R, jitter=jitter)

        # Filtered quantities at t
        mu_t = x[:, :K]
        slp_t = x[:, K : 2 * K]
        spr_t = x[:, 2 * K :]
        sigma_f = torch.sqrt(ewma_var_f[:, t])  # (B, K)
        trend_z = slp_t * sqrt_L / sigma_f  # (B, K)

        diag_S = torch.diagonal(S, dim1=-2, dim2=-1).clamp(min=1e-10)
        mean_diag_nis = torch.mean((nu * nu) / diag_S, dim=-1, keepdim=True).clamp(0.0, 20.0)
        z_nu = torch.linalg.solve_triangular(L_S, nu.unsqueeze(-1), upper=False)
        nis_full = (torch.sum(z_nu * z_nu, dim=1) / float(N)).clamp(0.0, 20.0)
        p_b_diag = torch.diagonal(P[:, K : 2 * K, K : 2 * K], dim1=-2, dim2=-1).clamp(min=1e-12)
        slope_tstat = (slp_t / torch.sqrt(p_b_diag)).clamp(-6.0, 6.0)

        log_s_applied = torch.log(s)

        if net is not None:
            f_t = torch.cat(
                [pooled_feats[:, t, :], trend_z.clamp(-6.0, 6.0), mean_diag_nis - 1.0, nis_full - 1.0, slope_tstat],
                dim=-1,
            )
            out_step = net.step(f_t, hid)
            hid = out_step["hid"]
            if freeze_scales:
                s = torch.ones((B, 2 * K + 2), dtype=dtype, device=device)
            else:
                s = torch.exp(out_step["raw_q"].clamp(lo_c, hi_c))

            # Construct Sigma_hat (per-bar covariance forecast for t+1..t+h)
            fvol_mult = torch.exp(0.5 * out_step["raw_fvol"].clamp(-3.0, 3.0))  # (B, K)
            d_f = sigma_f * fvol_mult
            corr_f = build_corr_from_raw(out_step["raw_frho"], K)  # (B, K, K)
            Sigma_f = (d_f.unsqueeze(-1) * corr_f) * d_f.unsqueeze(-2)
            Sf = lam_t @ Sigma_f @ lam_t.transpose(-1, -2)

            ivol_mult = torch.exp(out_step["raw_ivol"].squeeze(-1).clamp(-3.0, 3.0)).unsqueeze(-1)
            idio_diag = idio_var_base[:, t] * ivol_mult
            Sigma_raw = Sf + torch.diag_embed(idio_diag)
            if vol_base is not None:
                # D_t-rescaled correlation-PCA covariance preserves marginal cross-sector volatilities
                d_t = vol_base[:, t]
                Sigma_hat = (d_t.unsqueeze(-1) * Sigma_raw) * d_t.unsqueeze(-2)
                base_disp = torch.sqrt(torch.mean((d_t * d_t) * idio_var_base[:, t], dim=-1)).clamp(min=1e-6)
            else:
                Sigma_hat = Sigma_raw
                base_disp = torch.sqrt(torch.mean(idio_var_base[:, t], dim=-1)).clamp(min=1e-6)
            Sigma_hat = 0.5 * (Sigma_hat + Sigma_hat.transpose(-1, -2)) + jitter * eye_n

            disp_hat = base_disp * torch.exp(out_step["raw_disp"].squeeze(-1).clamp(-3.0, 3.0))
            zhat_t = out_step["z_hat"].clamp(-5.0, 5.0)
        else:
            Sigma_f = torch.diag_embed(ewma_var_f[:, t])
            Sf = lam_t @ Sigma_f @ lam_t.transpose(-1, -2)
            Sigma_raw = Sf + torch.diag_embed(idio_var_base[:, t])
            if vol_base is not None:
                d_t = vol_base[:, t]
                Sigma_hat = (d_t.unsqueeze(-1) * Sigma_raw) * d_t.unsqueeze(-2)
                disp_hat = torch.sqrt(torch.mean((d_t * d_t) * idio_var_base[:, t], dim=-1)).clamp(min=1e-6)
            else:
                Sigma_hat = Sigma_raw
                disp_hat = torch.sqrt(torch.mean(idio_var_base[:, t], dim=-1)).clamp(min=1e-6)
            Sigma_hat = 0.5 * (Sigma_hat + Sigma_hat.transpose(-1, -2)) + jitter * eye_n
            zhat_t = trend_z.clamp(-5.0, 5.0)

        nu_list.append(nu)
        S_list.append(S)
        Sigma_list.append(Sigma_hat)
        disp_list.append(disp_hat)
        zhat_list.append(zhat_t)
        tz_list.append(trend_z)
        mu_list.append(mu_t)
        slp_list.append(slp_t)
        spread_list.append(spr_t)
        logscale_list.append(log_s_applied)

    return {
        "nu": torch.stack(nu_list, dim=1),
        "S": torch.stack(S_list, dim=1),
        "Sigma_hat": torch.stack(Sigma_list, dim=1),
        "disp_hat": torch.stack(disp_list, dim=1),
        "z_hat": torch.stack(zhat_list, dim=1),
        "trend_z": torch.stack(tz_list, dim=1),
        "mu": torch.stack(mu_list, dim=1),
        "slope": torch.stack(slp_list, dim=1),
        "spread": torch.stack(spread_list, dim=1),
        "log_scale": torch.stack(logscale_list, dim=1),
        "last_x": x,
        "last_P": P,
        "last_hid": hid,
        "last_s": s,
        "last_lam": prev_lam,
    }


def numpy_reference_single_kf(
    y: np.ndarray,
    Q0: np.ndarray,
    R0: float,
    x0: np.ndarray | None = None,
    P0: np.ndarray | None = None,
    jitter: float = 1e-9,
) -> dict[str, np.ndarray]:
    """Independent textbook NumPy local linear trend Kalman filter (for unit test a)."""
    T = len(y)
    F = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    H = np.array([[1.0, 0.0]], dtype=np.float64)
    I2 = np.eye(2, dtype=np.float64)
    x = np.array([y[0], 0.0], dtype=np.float64) if x0 is None else np.asarray(x0, dtype=np.float64).copy()
    if P0 is None:
        P = np.diag([max(R0 * 100.0, 1e-4), max(R0 * 1.0, 1e-6)]).astype(np.float64)
    else:
        P = np.asarray(P0, dtype=np.float64).copy()

    nu_out = np.zeros(T, dtype=np.float64)
    S_out = np.zeros(T, dtype=np.float64)
    lvl_out = np.zeros(T, dtype=np.float64)
    slp_out = np.zeros(T, dtype=np.float64)
    P_out = np.zeros((T, 2, 2), dtype=np.float64)

    for t in range(T):
        x_p = F @ x
        P_p = F @ P @ F.T + Q0
        nu = y[t] - float((H @ x_p)[0])
        S = float((H @ P_p @ H.T)[0, 0]) + max(R0, 1e-10) + jitter
        K = (P_p @ H.T) / S
        x = x_p + K[:, 0] * nu
        IKH = I2 - K @ H
        P = IKH @ P_p @ IKH.T + (K @ K.T) * max(R0, 1e-10)
        P = 0.5 * (P + P.T) + jitter * I2
        nu_out[t] = nu
        S_out[t] = S
        lvl_out[t] = x[0]
        slp_out[t] = x[1]
        P_out[t] = P

    return {"nu": nu_out, "S": S_out, "level": lvl_out, "slope": slp_out, "P": P_out}


def numpy_reference_multi_kf(
    Y: np.ndarray,
    lam_seq: np.ndarray,
    refresh_mask: np.ndarray,
    q_lvl0: np.ndarray,
    q_slp0: np.ndarray,
    Q_s0: np.ndarray,
    R0: np.ndarray,
    Phi: np.ndarray,
    x0: np.ndarray | None = None,
    P0: np.ndarray | None = None,
    jitter: float = 1e-9,
) -> dict[str, np.ndarray]:
    """Independent textbook NumPy multivariate factor+spread Kalman filter (for unit test a)."""
    T, N = Y.shape
    K = lam_seq.shape[2]
    d_state = 2 * K + N
    Ik, In, Id = np.eye(K), np.eye(N), np.eye(d_state)

    F = np.zeros((d_state, d_state), dtype=np.float64)
    F[:K, :K] = Ik
    F[:K, K : 2 * K] = Ik
    F[K : 2 * K, K : 2 * K] = Ik
    F[2 * K :, 2 * K :] = np.diag(np.clip(Phi, 0.90, 0.995))

    if x0 is None:
        x = np.zeros(d_state, dtype=np.float64)
        mu0 = lam_seq[0].T @ Y[0]
        x[:K] = mu0
        x[2 * K :] = Y[0] - lam_seq[0] @ mu0
    else:
        x = x0.copy()

    if P0 is None:
        r_med = max(float(np.median(np.diag(R0))), 1e-6)
        P = np.zeros((d_state, d_state), dtype=np.float64)
        P[:K, :K] = Ik * (r_med * 50.0)
        P[K : 2 * K, K : 2 * K] = Ik * (r_med * 0.5)
        P[2 * K :, 2 * K :] = In * (r_med * 10.0)
    else:
        P = P0.copy()

    prev_lam = lam_seq[0].copy()
    nu_out = np.zeros((T, N), dtype=np.float64)
    S_out = np.zeros((T, N, N), dtype=np.float64)
    x_out = np.zeros((T, d_state), dtype=np.float64)
    P_out = np.zeros((T, d_state, d_state), dtype=np.float64)

    for t in range(T):
        lam_t = lam_seq[t]
        if refresh_mask[t]:
            O = lam_t.T @ prev_lam
            E = prev_lam - lam_t @ O
            J = np.zeros((d_state, d_state), dtype=np.float64)
            J[:K, :K] = O
            J[K : 2 * K, K : 2 * K] = O
            J[2 * K :, :K] = E
            J[2 * K :, 2 * K :] = In
            x = J @ x
            P = 0.5 * (J @ P @ J.T + (J @ P @ J.T).T) + jitter * Id
        prev_lam = lam_t

        H_t = np.zeros((N, d_state), dtype=np.float64)
        H_t[:, :K] = lam_t
        H_t[:, 2 * K :] = In

        Proj = In - lam_t @ lam_t.T
        Qs = 0.5 * (Proj @ Q_s0 @ Proj.T + (Proj @ Q_s0 @ Proj.T).T)
        Q = np.zeros((d_state, d_state), dtype=np.float64)
        Q[:K, :K] = np.diag(q_lvl0)
        Q[K : 2 * K, K : 2 * K] = np.diag(q_slp0)
        Q[2 * K :, 2 * K :] = Qs
        R = R0 + jitter * In

        x_p = F @ x
        P_p = 0.5 * (F @ P @ F.T + (F @ P @ F.T).T) + Q
        nu = Y[t] - H_t @ x_p
        S = 0.5 * (H_t @ P_p @ H_t.T + (H_t @ P_p @ H_t.T).T) + R + jitter * In
        K_g = P_p @ H_t.T @ np.linalg.inv(S)
        x = x_p + K_g @ nu
        IKH = Id - K_g @ H_t
        P = IKH @ P_p @ IKH.T + K_g @ R @ K_g.T
        P = 0.5 * (P + P.T) + jitter * Id

        nu_out[t] = nu
        S_out[t] = S
        x_out[t] = x
        P_out[t] = P

    return {"nu": nu_out, "S": S_out, "x": x_out, "P": P_out}


def fit_em_single_ratios(
    y_samples: list[np.ndarray],
    max_iter: int = 40,
) -> tuple[float, float, float]:
    """Fit dimensionless (q_lvl_ratio, q_slp_ratio, r_ratio) relative to each series' var(r) via MLE.

    Strictly called on training slice only (Rule R1).
    """
    # Normalize each sample by its own return std so ratios are completely scale-invariant
    norm_samples = []
    for y in y_samples:
        r = np.diff(y)
        r = r[np.isfinite(r)]
        if len(r) < 60:
            continue
        sd = float(np.std(r))
        if sd > 1e-6:
            norm_samples.append((y - y[0]) / sd)
    if not norm_samples:
        return 0.5, 1e-3, 0.5

    # Cap to at most 40 series of length <= 500 for fast, exact MLE
    sub = [s[-500:] for s in norm_samples[:40]]

    def nll(theta: np.ndarray) -> float:
        q_lvl = float(np.exp(np.clip(theta[0], -10.0, 2.0)))
        q_slp = float(np.exp(np.clip(theta[1], -14.0, -1.0)))
        r_var = float(np.exp(np.clip(theta[2], -10.0, 2.0)))
        Q0 = np.diag([q_lvl, q_slp])
        total = 0.0
        cnt = 0
        for ys in sub:
            res = numpy_reference_single_kf(ys, Q0, r_var, jitter=1e-8)
            nu = res["nu"][20:]
            S = res["S"][20:]
            total += float(np.sum(0.5 * (np.log(S) + (nu * nu) / S)))
            cnt += len(nu)
        return total / max(cnt, 1)

    res = minimize(
        nll,
        x0=np.array([np.log(0.5), np.log(1e-3), np.log(0.5)]),
        method="L-BFGS-B",
        bounds=[(-8.0, 1.5), (-12.0, -1.0), (-8.0, 1.5)],
        options={"maxiter": max_iter},
    )
    q_lvl_r = float(np.exp(res.x[0]))
    q_slp_r = float(np.exp(res.x[1]))
    r_r = float(np.exp(res.x[2]))
    return q_lvl_r, q_slp_r, r_r


def fit_em_multi_params(
    Y_train: np.ndarray,
    r_train: np.ndarray,
    lam_seq: np.ndarray,
    refresh_mask: np.ndarray,
    max_iter: int = 35,
) -> dict[str, np.ndarray]:
    """Fit baseline multivariate Kalman parameters on training slice via MLE (L-BFGS-B)."""
    T, N = Y_train.shape
    K = lam_seq.shape[2]
    # Empirical factor & idiosyncratic variances from training slice only
    f_r = np.zeros((T, K), dtype=np.float64)
    id_r = np.zeros((T, N), dtype=np.float64)
    for t in range(T):
        ft = lam_seq[t].T @ r_train[t]
        f_r[t] = ft
        id_r[t] = r_train[t] - lam_seq[t] @ ft

    f_var = np.maximum(np.var(f_r, axis=0), 1e-8)
    id_var = np.maximum(np.var(id_r, axis=0), 1e-8)
    asset_var = np.maximum(np.var(r_train, axis=0), 1e-8)

    # Use last 600 bars of train slice for crisp, fast calibration
    s0 = max(0, T - 600)
    Ys = Y_train[s0:] - Y_train[s0 : s0 + 1]
    ls = lam_seq[s0:]
    rm = refresh_mask[s0:]
    rm[0] = False

    def nll(theta: np.ndarray) -> float:
        ql_s = float(np.exp(np.clip(theta[0], -6.0, 1.5)))
        qs_s = float(np.exp(np.clip(theta[1], -12.0, -1.0)))
        qid_s = float(np.exp(np.clip(theta[2], -6.0, 1.5)))
        r_s = float(np.exp(np.clip(theta[3], -6.0, 1.5)))
        phi_v = float(0.90 + 0.095 / (1.0 + np.exp(-theta[4])))
        res = numpy_reference_multi_kf(
            Ys,
            ls,
            rm,
            q_lvl0=f_var * ql_s,
            q_slp0=f_var * qs_s,
            Q_s0=np.diag(id_var * qid_s),
            R0=np.diag(asset_var * r_s),
            Phi=np.full(N, phi_v, dtype=np.float64),
            jitter=1e-8,
        )
        # Per-asset Gaussian NLL after 30-bar burn-in
        total = 0.0
        nu_b = res["nu"][30:]
        S_b = res["S"][30:]
        for t_i in range(len(nu_b)):
            try:
                L_c = np.linalg.cholesky(S_b[t_i])
                logdet = 2.0 * float(np.sum(np.log(np.diag(L_c))))
                z = np.linalg.solve(L_c, nu_b[t_i])
                total += 0.5 * (logdet + float(z @ z)) / float(N)
            except np.linalg.LinAlgError:
                return 1e6
        return total / max(len(nu_b), 1)

    opt = minimize(
        nll,
        x0=np.array([np.log(0.6), np.log(1e-3), np.log(0.5), np.log(0.3), 1.0]),
        method="L-BFGS-B",
        bounds=[(-6.0, 1.5), (-12.0, -1.0), (-6.0, 1.5), (-6.0, 1.5), (-4.0, 4.0)],
        options={"maxiter": max_iter},
    )
    ql_s = float(np.exp(opt.x[0]))
    qs_s = float(np.exp(opt.x[1]))
    qid_s = float(np.exp(opt.x[2]))
    r_s = float(np.exp(opt.x[3]))
    phi_v = float(0.90 + 0.095 / (1.0 + np.exp(-opt.x[4])))

    return {
        "q_lvl0": f_var * ql_s,
        "q_slp0": f_var * qs_s,
        "Q_s0": np.diag(id_var * qid_s),
        "R0": np.diag(asset_var * r_s),
        "Phi": np.full(N, phi_v, dtype=np.float64),
        "multipliers": np.array([ql_s, qs_s, qid_s, r_s, phi_v], dtype=np.float64),
        "train_nll": float(opt.fun),
    }
