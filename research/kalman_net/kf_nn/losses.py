"""Loss functions for single-asset and multivariate Kalman-Net (exact match to kalman-net.md)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def qlike_loss(rv: torch.Tensor, s2: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    """QLIKE(rv, s2) = rv/s2 - log(rv/s2) - 1, strictly >= 0 and minimized at E[rv]."""
    rv_c = rv.clamp(min=eps)
    s2_c = s2.clamp(min=eps)
    ratio = rv_c / s2_c
    return ratio - torch.log(ratio) - 1.0


def _batch_corr_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if pred.numel() < 4:
        return torch.zeros((), dtype=pred.dtype, device=pred.device)
    p = pred - pred.mean()
    t = target - target.mean()
    p_std = torch.sqrt(torch.mean(p * p) + eps)
    t_std = torch.sqrt(torch.mean(t * t) + eps)
    if float(t_std.detach()) < 1e-6:
        return torch.zeros((), dtype=pred.dtype, device=pred.device)
    corr = torch.mean(p * t) / (p_std * t_std)
    return 1.0 - corr


def single_asset_loss(
    out: dict[str, torch.Tensor],
    rv_fwd: torch.Tensor,
    z_fwd: torch.Tensor,
    flip_label: torch.Tensor,
    var_r: torch.Tensor,
    valid_mask: torch.Tensor,
    weights: dict[str, float],
    burn_in: int = 32,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute composite single-asset loss with burn-in exclusion and NaN-safe masking."""
    device = out["nu"].device
    dtype = out["nu"].dtype
    B, T = out["nu"].shape

    eval_mask = torch.zeros((B, T), dtype=torch.bool, device=device)
    eval_mask[:, burn_in:] = True

    # Filter likelihood over all post-burn-in steps
    nu = out["nu"][eval_mask]
    S = out["S"][eval_mask].clamp(min=1e-10)
    L_nll = torch.mean(0.5 * (torch.log(S) + (nu * nu) / S))

    # Forward targets mask (post-burn-in AND valid future horizon)
    t_mask = eval_mask & valid_mask
    if bool(torch.any(t_mask)):
        rv_m = rv_fwd[t_mask]
        s2_m = torch.exp(out["logvar"][t_mask].clamp(-25.0, 5.0))
        L_var = torch.mean(qlike_loss(rv_m, s2_m))

        z_hat_m = out["z_hat"][t_mask]
        z_fwd_m = z_fwd[t_mask]
        L_trend = _batch_corr_loss(z_hat_m, z_fwd_m) + 0.1 * F.huber_loss(z_hat_m, z_fwd_m, delta=1.0)

        fl_valid = t_mask & torch.isfinite(flip_label)
        if bool(torch.any(fl_valid)):
            L_tp = F.binary_cross_entropy_with_logits(out["tp_logit"][fl_valid], flip_label[fl_valid])
        else:
            L_tp = torch.zeros((), dtype=dtype, device=device)
    else:
        L_var = torch.zeros((), dtype=dtype, device=device)
        L_trend = torch.zeros((), dtype=dtype, device=device)
        L_tp = torch.zeros((), dtype=dtype, device=device)

    # Smoothness on filtered slope
    d_slope = out["slope"][:, burn_in + 1 :] - out["slope"][:, burn_in:-1]
    vr = var_r.to(dtype=dtype, device=device).clamp(min=1e-8).unsqueeze(-1)
    L_smooth = torch.mean((d_slope * d_slope) / vr)

    # Regularization keeping scales near baseline EM-KF (log_scale ~ 0)
    L_reg = torch.mean(out["log_scale"][eval_mask] ** 2)

    w_nll = float(weights.get("w_nll", 1.0))
    w_var = float(weights.get("w_var", 1.0))
    w_trend = float(weights.get("w_trend", 0.5))
    w_tp = float(weights.get("w_tp", 0.3))
    w_smooth = float(weights.get("w_smooth", 0.1))
    w_reg = float(weights.get("w_reg", 0.01))

    total = (
        w_nll * L_nll
        + w_var * L_var
        + w_trend * L_trend
        + w_tp * L_tp
        + w_smooth * L_smooth
        + w_reg * L_reg
    )
    parts = {
        "total": float(total.detach()),
        "nll": float(L_nll.detach()),
        "var": float(L_var.detach()),
        "trend": float(L_trend.detach()),
        "tp": float(L_tp.detach()),
        "smooth": float(L_smooth.detach()),
        "reg": float(L_reg.detach()),
    }
    return total, parts


def multivariate_loss(
    out: dict[str, torch.Tensor],
    r_fwd_stack: torch.Tensor,
    disp_fwd: torch.Tensor,
    zf_fwd: torch.Tensor,
    var_f: torch.Tensor,
    valid_mask: torch.Tensor,
    weights: dict[str, float],
    h: int = 21,
    burn_in: int = 32,
    w_list: torch.Tensor | None = None,
    rng: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute composite multivariate loss matching kalman-net.md.

    Args:
        r_fwd_stack: (B, T, h, N) strictly future daily return vectors r[t+1..t+h]
        disp_fwd:    (B, T) cross-sectional dispersion target
        zf_fwd:      (B, T, K) forward factor z-score target (using Lam_t fixed at t)
        var_f:       (B, K) training factor variance scale for smoothness normalization
        valid_mask:  (B, T) bool valid forward horizon mask
        w_list:      optional (M, N) deterministic benchmark portfolio weights
    """
    device = out["nu"].device
    dtype = out["nu"].dtype
    B, T, N = out["nu"].shape
    K = out["z_hat"].shape[-1]

    eval_mask = torch.zeros((B, T), dtype=torch.bool, device=device)
    eval_mask[:, burn_in:] = True

    # 1. Per-asset filter Gaussian NLL
    S_e = out["S"][eval_mask]  # (E, N, N)
    nu_e = out["nu"][eval_mask]  # (E, N)
    L_S = torch.linalg.cholesky(S_e)
    logdet_S = 2.0 * torch.sum(torch.log(torch.diagonal(L_S, dim1=-2, dim2=-1).clamp(min=1e-12)), dim=-1)
    z_nu = torch.linalg.solve_triangular(L_S, nu_e.unsqueeze(-1), upper=False).squeeze(-1)
    L_nll = torch.mean(0.5 * (logdet_S + torch.sum(z_nu * z_nu, dim=-1)) / float(N))

    t_mask = eval_mask & valid_mask
    if bool(torch.any(t_mask)):
        Sigma_m = out["Sigma_hat"][t_mask]  # (M, N, N)
        r_m = r_fwd_stack[t_mask]  # (M, h, N)

        # 2. Covariance calibration NLL (per-asset normalized for balanced gradients)
        L_Sig = torch.linalg.cholesky(Sigma_m)
        logdet_Sig = 2.0 * torch.sum(torch.log(torch.diagonal(L_Sig, dim1=-2, dim2=-1).clamp(min=1e-12)), dim=-1)
        # Solve L_Sig @ U = r_m^T  => (M, N, h)
        U = torch.linalg.solve_triangular(L_Sig, r_m.transpose(-1, -2), upper=False)
        quad_mean = torch.mean(torch.sum(U * U, dim=1), dim=-1)  # mean over k=1..h
        L_cov = torch.mean(0.5 * (logdet_Sig + quad_mean) / float(N))

        # 3. Random + benchmark portfolio variance QLIKE (forces full matrix accuracy)
        # Build 32 Dirichlet(1, N) + 32 unit-norm random + w_list (EW + single-asset units)
        n_dir, n_rand = 32, 32
        alpha = torch.ones((n_dir, N), dtype=dtype, device=device)
        exp_samples = torch.empty((n_dir, N), dtype=dtype, device=device).exponential_(1.0, generator=rng)
        w_dir = exp_samples / exp_samples.sum(dim=-1, keepdim=True)
        g_raw = torch.empty((n_rand, N), dtype=dtype, device=device).normal_(0.0, 1.0, generator=rng)
        w_rand = g_raw / torch.linalg.norm(g_raw, dim=-1, keepdim=True).clamp(min=1e-12)
        w_parts = [w_dir, w_rand, torch.full((1, N), 1.0 / N, dtype=dtype, device=device), torch.eye(N, dtype=dtype, device=device)]
        if w_list is not None:
            w_parts.append(w_list.to(dtype=dtype, device=device))
        W = torch.cat(w_parts, dim=0)  # (P, N)

        # Realized portfolio variance: sum_{k=1..h} (w' r_{t+k})^2
        pr = torch.einsum("mkn,pn->mpk", r_m, W)  # (M, P, h)
        rv_port = torch.sum(pr * pr, dim=-1)  # (M, P)
        # Forecast portfolio variance: h * w' Sigma_hat w
        pv_hat = float(h) * torch.einsum("pn,mni,pi->mp", W, Sigma_m, W)  # (M, P)
        L_pv = torch.mean(qlike_loss(rv_port, pv_hat))

        # 4. Cross-sectional dispersion log-MSE
        disp_m = out["disp_hat"][t_mask].clamp(min=1e-8)
        disp_t = disp_fwd[t_mask].clamp(min=1e-8)
        L_disp = torch.mean((torch.log(disp_m) - torch.log(disp_t)) ** 2)

        # 5. Per-factor trend correlation loss
        z_hat_m = out["z_hat"][t_mask]  # (M, K)
        zf_m = zf_fwd[t_mask]  # (M, K)
        tr_terms = [_batch_corr_loss(z_hat_m[:, k], zf_m[:, k]) for k in range(K)]
        L_trend = torch.stack(tr_terms).mean()
    else:
        L_cov = torch.zeros((), dtype=dtype, device=device)
        L_pv = torch.zeros((), dtype=dtype, device=device)
        L_disp = torch.zeros((), dtype=dtype, device=device)
        L_trend = torch.zeros((), dtype=dtype, device=device)

    # 6. Smoothness on factor slopes
    d_slp = out["slope"][:, burn_in + 1 :, :] - out["slope"][:, burn_in:-1, :]
    vf = var_f.to(dtype=dtype, device=device).clamp(min=1e-8).unsqueeze(1)
    L_smooth = torch.mean((d_slp * d_slp) / vf)

    # 7. Scale regularization
    L_reg = torch.mean(out["log_scale"][eval_mask] ** 2)

    w_nll = float(weights.get("w_nll", 1.0))
    w_cov = float(weights.get("w_cov", 0.5))
    w_pv = float(weights.get("w_pv", 1.0))
    w_disp = float(weights.get("w_disp", 0.5))
    w_trend = float(weights.get("w_trend", 0.5))
    w_smooth = float(weights.get("w_smooth", 0.1))
    w_reg = float(weights.get("w_reg", 0.01))

    total = (
        w_nll * L_nll
        + w_cov * L_cov
        + w_pv * L_pv
        + w_disp * L_disp
        + w_trend * L_trend
        + w_smooth * L_smooth
        + w_reg * L_reg
    )
    parts = {
        "total": float(total.detach()),
        "nll": float(L_nll.detach()),
        "cov": float(L_cov.detach()),
        "pv": float(L_pv.detach()),
        "disp": float(L_disp.detach()),
        "trend": float(L_trend.detach()),
        "smooth": float(L_smooth.detach()),
        "reg": float(L_reg.detach()),
    }
    return total, parts
