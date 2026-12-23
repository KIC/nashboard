"""Small float64 GRU-based neural networks for single-asset and multivariate Kalman-Net."""

from __future__ import annotations

import torch
import torch.nn as nn


class SingleAssetNet(nn.Module):
    """Single-asset adaptive Kalman-Net controller (exact match to kalman-net.md).

    Outputs multiplicative log-scale adjustments for [Q_lvl, Q_slp, R],
    next-h variance log-multiplier, forward trend strength z_hat, and turning-point logit.
    """

    def __init__(self, in_dim: int, hid_dim: int = 32) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hid_dim = hid_dim
        self.gru = nn.GRUCell(in_dim, hid_dim, dtype=torch.float64)
        self.h_q = nn.Linear(hid_dim, 3, dtype=torch.float64)
        self.h_var = nn.Linear(hid_dim, 1, dtype=torch.float64)
        self.h_tr = nn.Linear(hid_dim, 1, dtype=torch.float64)
        self.h_tp = nn.Linear(hid_dim, 1, dtype=torch.float64)

        # Zero-init scale & variance residual heads so epoch 0 reproduces baseline EM-KF exactly
        nn.init.zeros_(self.h_q.weight)
        nn.init.zeros_(self.h_q.bias)
        nn.init.zeros_(self.h_var.weight)
        nn.init.zeros_(self.h_var.bias)
        nn.init.normal_(self.h_tr.weight, std=1e-2)
        nn.init.zeros_(self.h_tr.bias)
        nn.init.normal_(self.h_tp.weight, std=1e-2)
        nn.init.zeros_(self.h_tp.bias)

    def step(self, f_t: torch.Tensor, hid: torch.Tensor) -> dict[str, torch.Tensor]:
        new_hid = self.gru(f_t, hid)
        return {
            "hid": new_hid,
            "raw_q": self.h_q(new_hid),
            "raw_var": self.h_var(new_hid),
            "z_hat": self.h_tr(new_hid),
            "tp_logit": self.h_tp(new_hid),
        }


class MultivariateNet(nn.Module):
    """Multivariate factor+spread adaptive Kalman-Net controller (exact match to kalman-net.md).

    Outputs:
        raw_q:    (B, 2K+2) -> [a_lvl[K], a_slp[K], a_idio, beta]
        raw_fvol: (B, K)    -> log factor variance multipliers
        raw_ivol: (B, 1)    -> log idiosyncratic variance multiplier
        raw_frho: (B, K*(K-1)//2) -> Cholesky factor correlation params
        raw_disp: (B, 1)    -> log cross-sectional dispersion multiplier
        z_hat:    (B, K)    -> forecast of per-factor z_fwd
    """

    def __init__(self, in_dim: int, k_factors: int = 3, hid_dim: int = 64) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.k_factors = k_factors
        self.hid_dim = hid_dim
        n_rho = k_factors * (k_factors - 1) // 2

        self.gru = nn.GRUCell(in_dim, hid_dim, dtype=torch.float64)
        self.h_q = nn.Linear(hid_dim, 2 * k_factors + 2, dtype=torch.float64)
        self.h_fvol = nn.Linear(hid_dim, k_factors, dtype=torch.float64)
        self.h_ivol = nn.Linear(hid_dim, 1, dtype=torch.float64)
        self.h_frho = nn.Linear(hid_dim, n_rho, dtype=torch.float64) if n_rho > 0 else None
        self.h_disp = nn.Linear(hid_dim, 1, dtype=torch.float64)
        self.h_tr = nn.Linear(hid_dim, k_factors, dtype=torch.float64)

        for head in (self.h_q, self.h_fvol, self.h_ivol, self.h_disp):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        if self.h_frho is not None:
            nn.init.zeros_(self.h_frho.weight)
            nn.init.zeros_(self.h_frho.bias)
        nn.init.normal_(self.h_tr.weight, std=1e-2)
        nn.init.zeros_(self.h_tr.bias)

    def step(self, f_t: torch.Tensor, hid: torch.Tensor) -> dict[str, torch.Tensor]:
        new_hid = self.gru(f_t, hid)
        raw_frho = (
            self.h_frho(new_hid)
            if self.h_frho is not None
            else torch.zeros((new_hid.shape[0], 0), dtype=new_hid.dtype, device=new_hid.device)
        )
        return {
            "hid": new_hid,
            "raw_q": self.h_q(new_hid),
            "raw_fvol": self.h_fvol(new_hid),
            "raw_ivol": self.h_ivol(new_hid),
            "raw_frho": raw_frho,
            "raw_disp": self.h_disp(new_hid),
            "z_hat": self.h_tr(new_hid),
        }
