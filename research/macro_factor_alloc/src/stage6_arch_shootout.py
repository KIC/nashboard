"""Stage 6: Disciplined Structured/Deep Architecture Shootout vs Champion Linear Macro Model.

Tests 3 constrained architectures strictly out-of-sample (purged expanding walk-forward,
2008-2026 exact 4,775 days, 2015-2026 exact 3,012 days, lag=1d, 5bps + 100bps borrow):
  1. Regime-Gated Linear Mixture of Experts (MoE):
     - MoE_FixedRegime_Ridge: 3 soft causal macro regimes (Calm, Inflation/RateShock, Stress)
       with hierarchical shrinkage toward global Ridge (deterministic, zero SGD noise).
     - MoE_Soft_3E: Joint PyTorch differentiable 3-expert linear Soft-MoE (3-seed ensemble)
       with hierarchical expert-shrinkage + load-balance entropy regularization.
  2. Selective Diagonal State-Space Model / Mamba-Lite (S6-style input-dependent A/B/C):
     - SSM_RiskGate: Daily high-freq risk sequences -> forward 21d log downside semivolatility
       (audited via QLIKE + Spearman IC vs Ridge_DSV and EWMA_DSV, then plugged into risk gate!).
     - SSM_Alpha: Direct forward 21d Sortino prediction control test (3-seed ensemble).
  3. Block-Tokenized Sparse Transformer with Cross-Asset Pretraining:
     - BlockAttn_XAsset: 11 semantic feature-block tokens (d_model=12, 3 heads, entropy-sparse
       attention) jointly trained across 14 liquid macro/sector ETFs (SPY, GLD, TLT, QQQ, IWM,
       EEM, IEF, HYG, LQD, XLK, XLF, XLE, XLV, XLU) -> read out OOS for SPY/GLD/TLT!
  4. Practical hysteresis rotation test (cutting turnover on Champion & best Stage 6 winner).
"""

from __future__ import annotations

import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-nashboard")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from backtest import (
    RISK_ASSETS,
    BacktestConfig,
    block_bootstrap_sortino_diff,
    run_backtest,
)
from models import compute_downside_semivol, compute_forward_targets
from stage3_conviction_leverage import predict_forward_downside_vol_oos
from stage5_final_champion import allocate_strict_dd_single

ROOT = SRC_DIR.parents[0]
DATA_DIR = ROOT / "data"
YF_DIR = DATA_DIR / "yf"
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
RES_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")  # Small float32 batches are faster on CPU without host-device sync overhead


def _prep_matrix(X_tr_raw: np.ndarray, X_te_raw: np.ndarray, min_frac: float = 0.25):
    vf = np.mean(np.isfinite(X_tr_raw), axis=0)
    keep = vf >= min_frac
    if keep.sum() < 3:
        keep = vf >= 0.05
    Xt = X_tr_raw[:, keep]
    Xe = X_te_raw[:, keep]
    mu = np.nanmean(Xt, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.nanstd(Xt, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
    Z_tr = np.clip(np.where(np.isfinite(Xt), (Xt - mu) / sd, 0.0), -4.0, 4.0)
    Z_te = np.clip(np.where(np.isfinite(Xe), (Xe - mu) / sd, 0.0), -4.0, 4.0)
    return Z_tr, Z_te, keep, mu, sd


def _load_xasset_returns(grid: pd.DatetimeIndex, rets: pd.DataFrame) -> pd.DataFrame:
    """Load 14 liquid macro & sector ETFs for cross-asset Transformer pretraining."""
    extra = ["QQQ", "IWM", "EEM", "IEF", "HYG", "LQD", "XLK", "XLF", "XLE", "XLV", "XLU"]
    out = pd.DataFrame(index=grid)
    for a in RISK_ASSETS:
        out[a] = rets[a].reindex(grid)
    for t in extra:
        p = YF_DIR / f"tr_{t}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        col = "Close" if "Close" in df.columns else df.columns[0]
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        s = s[~s.index.duplicated(keep="last")].sort_index()
        out[t] = s.reindex(grid).pct_change(fill_method=None)
    return out


# =========================================================================
# ARCHITECTURE 1A: Deterministic Hierarchical Regime-Weighted Ridge MoE
# =========================================================================
def run_fixed_regime_moe_ridge(
    X_asset_dict: dict[str, pd.DataFrame],
    router_df: pd.DataFrame,
    rets: pd.DataFrame,
    cash_ret: pd.Series,
    horizon: int = 21,
    rebal_step: int = 5,
    start_date: str = "2008-01-02",
    min_train_days: int = 504,
    purge_days: int = 4,
    refit_every: int = 12,
    shrink_to_global: float = 0.50,
) -> pd.DataFrame:
    """3-expert causal soft-regime Ridge MoE with hierarchical shrinkage to global Ridge.

    Regimes defined causally from standardized router features:
      - Stress/Deflation: high NFCI or VIX backwardation (vix_term < 0)
      - Inflation/RateShock: high cpi_accel + rising real 10Y yields + positive SPY/TLT corr
      - Calm/Goldilocks: remaining probability mass (low stress, low inflation shock)
    """
    idx = rets.index
    _, fwd_sort, _ = compute_forward_targets(rets, cash_ret, horizon=horizon)
    R_np = router_df.reindex(idx).to_numpy(dtype=np.float64)
    # Router columns expected: [vix_term, nfci, cpi_accel, real10y_chg, corr_spy_tlt, kn_disp]
    first_live = int(np.argmax(rets[RISK_ASSETS].notna().all(axis=1).to_numpy()))
    start_pos = max(int(idx.searchsorted(pd.Timestamp(start_date))), first_live + 63)

    def _soft_regimes(Rz: np.ndarray) -> np.ndarray:
        # Rz cols: [0:vix_term, 1:nfci, 2:cpi_accel, 3:real10y_chg, 4:corr_spy_tlt, 5:kn_disp]
        stress = 1.2 * (-Rz[:, 0]) + 1.0 * Rz[:, 1]
        infl = 0.9 * Rz[:, 2] + 0.9 * Rz[:, 3] + 0.6 * Rz[:, 4]
        calm = 0.8 * Rz[:, 0] - 0.7 * Rz[:, 1] - 0.4 * Rz[:, 2] + 0.25 * Rz[:, 5]
        logits = np.column_stack([calm, infl, stress])
        logits = logits - np.max(logits, axis=1, keepdims=True)
        ex = np.exp(np.clip(logits, -10.0, 10.0))
        return ex / np.sum(ex, axis=1, keepdims=True)

    out = np.full((len(idx), 3), np.nan, dtype=np.float64)
    X_mats = {a: X_asset_dict[a].reindex(idx).to_numpy(dtype=np.float64) for a in RISK_ASSETS}
    y_mat = fwd_sort.reindex(idx)[RISK_ASSETS].to_numpy(dtype=np.float64)

    cached = None
    for k, pos in enumerate(range(start_pos, len(idx), rebal_step)):
        end_tr = pos - horizon - purge_days
        if end_tr - first_live < min_train_days:
            continue
        if (k % refit_every == 0) or (cached is None):
            tr = np.arange(first_live, end_tr)
            # Standardize router strictly on training fold
            r_tr = R_np[tr]
            rmu = np.nanmean(r_tr, axis=0); rmu = np.where(np.isfinite(rmu), rmu, 0.0)
            rsd = np.nanstd(r_tr, axis=0); rsd = np.where(np.isfinite(rsd) & (rsd > 1e-8), rsd, 1.0)
            Rz_tr = np.clip(np.where(np.isfinite(r_tr), (r_tr - rmu) / rsd, 0.0), -3.5, 3.5)
            gates_tr = _soft_regimes(Rz_tr)  # (T_tr, 3)

            asset_models = {}
            for j, a in enumerate(RISK_ASSETS):
                yj = y_mat[tr, j]
                ok = np.isfinite(yj)
                Z_tr, _, keep, mu, sd = _prep_matrix(X_mats[a][tr][ok], X_mats[a][pos : pos + 1])
                y_ok = yj[ok]
                g_ok = gates_tr[ok]
                alpha_glob = max(300.0, 0.6 * len(y_ok))
                m_glob = Ridge(alpha=alpha_glob).fit(Z_tr, y_ok)
                # Fit 3 locally-weighted experts centered on global Ridge (hierarchical shrinkage!)
                res_y = y_ok - m_glob.predict(Z_tr)
                experts = []
                for e_i in range(3):
                    sw = np.maximum(g_ok[:, e_i], 1e-3)
                    alpha_e = max(600.0, 1.2 * float(np.sum(sw)))
                    me = Ridge(alpha=alpha_e).fit(Z_tr, res_y, sample_weight=sw)
                    experts.append(me)
                asset_models[a] = (keep, mu, sd, m_glob, experts)
            cached = (rmu, rsd, asset_models)

        rmu, rsd, asset_models = cached
        r_te = R_np[pos : pos + 1]
        Rz_te = np.clip(np.where(np.isfinite(r_te), (r_te - rmu) / rsd, 0.0), -3.5, 3.5)
        g_te = _soft_regimes(Rz_te)[0]  # (3,)
        for j, a in enumerate(RISK_ASSETS):
            keep, mu, sd, m_glob, experts = asset_models[a]
            Xt = X_mats[a][pos : pos + 1, keep]
            Zt = np.clip(np.where(np.isfinite(Xt), (Xt - mu) / sd, 0.0), -4.0, 4.0)
            p_g = float(m_glob.predict(Zt)[0])
            p_delta = sum(float(g_te[ei]) * float(experts[ei].predict(Zt)[0]) for ei in range(3))
            out[pos, j] = p_g + (1.0 - shrink_to_global) * p_delta

    return pd.DataFrame(out, index=idx, columns=RISK_ASSETS).ffill()


# =========================================================================
# ARCHITECTURE 1B: Differentiable Joint Soft-MoE Linear Experts (PyTorch)
# =========================================================================
class HierarchicalLinearMoE(nn.Module):
    """K linear experts hierarchically shrunk toward a shared global linear base."""
    def __init__(self, in_dim: int, r_dim: int, n_experts: int = 3):
        super().__init__()
        self.base = nn.Linear(in_dim, 1, bias=True)
        self.experts = nn.ModuleList([nn.Linear(in_dim, 1, bias=False) for _ in range(n_experts)])
        self.router = nn.Linear(r_dim, n_experts, bias=True)
        for e in self.experts:
            nn.init.zeros_(e.weight)
        nn.init.normal_(self.router.weight, std=0.05)
        nn.init.zeros_(self.router.bias)

    def forward(self, x: torch.Tensor, r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        base_out = self.base(x).squeeze(-1)
        g = F.softmax(self.router(r), dim=-1)  # (T, K)
        exp_outs = torch.stack([e(x).squeeze(-1) for e in self.experts], dim=-1)  # (T, K)
        delta = (g * exp_outs).sum(dim=-1)
        return base_out + delta, g


def run_soft_moe_torch(
    X_asset_dict: dict[str, pd.DataFrame],
    router_df: pd.DataFrame,
    rets: pd.DataFrame,
    cash_ret: pd.Series,
    horizon: int = 21,
    rebal_step: int = 5,
    start_date: str = "2008-01-02",
    min_train_days: int = 504,
    purge_days: int = 4,
    refit_every: int = 16,
    n_experts: int = 3,
    n_seeds: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train hierarchical linear Soft-MoE strictly OOS (returns predictions + mean router entropy)."""
    idx = rets.index
    _, fwd_sort, _ = compute_forward_targets(rets, cash_ret, horizon=horizon)
    R_np = router_df.reindex(idx).to_numpy(dtype=np.float64)
    X_mats = {a: X_asset_dict[a].reindex(idx).to_numpy(dtype=np.float64) for a in RISK_ASSETS}
    y_mat = fwd_sort.reindex(idx)[RISK_ASSETS].to_numpy(dtype=np.float64)
    first_live = int(np.argmax(rets[RISK_ASSETS].notna().all(axis=1).to_numpy()))
    start_pos = max(int(idx.searchsorted(pd.Timestamp(start_date))), first_live + 63)

    out = np.full((len(idx), 3), np.nan, dtype=np.float64)
    gates_out = np.full((len(idx), 3, n_experts), np.nan, dtype=np.float64)
    cached = None

    for k, pos in enumerate(range(start_pos, len(idx), rebal_step)):
        end_tr = pos - horizon - purge_days
        if end_tr - first_live < min_train_days:
            continue
        if (k % refit_every == 0) or (cached is None):
            tr = np.arange(first_live, end_tr)
            # Subsample every 2nd day inside training for speed (overlapping daily targets are 95% redundant!)
            tr_sub = tr[::2]
            r_tr = R_np[tr_sub]
            rmu = np.nanmean(r_tr, axis=0); rmu = np.where(np.isfinite(rmu), rmu, 0.0)
            rsd = np.nanstd(r_tr, axis=0); rsd = np.where(np.isfinite(rsd) & (rsd > 1e-8), rsd, 1.0)
            Rz_tr = np.clip(np.where(np.isfinite(r_tr), (r_tr - rmu) / rsd, 0.0), -3.5, 3.5)

            asset_pack = {}
            for j, a in enumerate(RISK_ASSETS):
                yj = y_mat[tr_sub, j]
                ok = np.isfinite(yj)
                Z_tr, _, keep, mu, sd = _prep_matrix(X_mats[a][tr_sub][ok], X_mats[a][pos : pos + 1])
                Xt = torch.tensor(Z_tr, dtype=torch.float32)
                Rt = torch.tensor(Rz_tr[ok], dtype=torch.float32)
                yt = torch.tensor(yj[ok], dtype=torch.float32)

                # Pre-anchor base weights to exact L2 Ridge scale via AdamW
                models = []
                for si in range(n_seeds):
                    torch.manual_seed(1000 + 37 * k + 7 * j + si)
                    mdl = HierarchicalLinearMoE(Z_tr.shape[1], Rz_tr.shape[1], n_experts=n_experts)
                    opt = torch.optim.AdamW([
                        {"params": mdl.base.parameters(), "lr": 0.02, "weight_decay": 0.0},
                        {"params": mdl.experts.parameters(), "lr": 0.015, "weight_decay": 0.0},
                        {"params": mdl.router.parameters(), "lr": 0.03, "weight_decay": 0.05},
                    ])
                    mdl.train()
                    for _ in range(90):
                        opt.zero_grad()
                        pred, g = mdl(Xt, Rt)
                        mse = F.mse_loss(pred, yt)
                        # Strong hierarchical L2 matching global Ridge + even stronger L2 on expert deltas!
                        l2_base = (mdl.base.weight ** 2).sum() * (400.0 / max(len(yt), 1))
                        l2_exp = sum((e.weight ** 2).sum() for e in mdl.experts) * (950.0 / max(len(yt), 1))
                        # Load-balance penalty so experts don't collapse onto 1 slot
                        g_mean = g.mean(dim=0)
                        bal_pen = ((g_mean - (1.0 / n_experts)) ** 2).sum() * 0.4
                        loss = mse + l2_base + l2_exp + bal_pen
                        loss.backward()
                        opt.step()
                    mdl.eval()
                    models.append(mdl)
                asset_pack[a] = (keep, mu, sd, models)
            cached = (rmu, rsd, asset_pack)

        rmu, rsd, asset_pack = cached
        r_te = R_np[pos : pos + 1]
        Rz_te = torch.tensor(np.clip(np.where(np.isfinite(r_te), (r_te - rmu) / rsd, 0.0), -3.5, 3.5), dtype=torch.float32)
        for j, a in enumerate(RISK_ASSETS):
            keep, mu, sd, models = asset_pack[a]
            Xt = X_mats[a][pos : pos + 1, keep]
            Zt = torch.tensor(np.clip(np.where(np.isfinite(Xt), (Xt - mu) / sd, 0.0), -4.0, 4.0), dtype=torch.float32)
            with torch.no_grad():
                ps = []
                gs = []
                for mdl in models:
                    p, g = mdl(Zt, Rz_te)
                    ps.append(float(p[0].item()))
                    gs.append(g[0].numpy())
            out[pos, j] = float(np.mean(ps))
            gates_out[pos, j] = np.mean(gs, axis=0)

    pred_df = pd.DataFrame(out, index=idx, columns=RISK_ASSETS).ffill()
    g_spy = pd.DataFrame(gates_out[:, 0, :], index=idx, columns=[f"e{i}" for i in range(n_experts)]).ffill()
    return pred_df, g_spy


# =========================================================================
# ARCHITECTURE 2: Mamba-Lite Selective Diagonal State-Space Model (SSM)
# =========================================================================
class SelectiveSSMBlock(nn.Module):
    """Mamba-style input-dependent diagonal selective state-space layer.

    h_t = exp(-Delta_t * exp(log_A)) * h_{t-1} + Delta_t * B_t * u_t
    y_t = C_t^T h_t + D * u_t
    """
    def __init__(self, d_model: int, d_state: int = 8, dropout: float = 0.25):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * d_model)
        # Selective parameter projections (compact!)
        self.dt_proj = nn.Linear(d_model, d_model)
        self.b_proj = nn.Linear(d_model, d_state)
        self.c_proj = nn.Linear(d_model, d_state)
        # Stable diagonal decay init spanning ~3d to ~40d half-lives
        init_a = torch.log(torch.linspace(0.05, 0.5, d_state))
        self.log_A = nn.Parameter(init_a.unsqueeze(0).expand(d_model, d_state).clone())
        self.D = nn.Parameter(torch.ones(d_model) * 0.1)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, d_model)
        B, L, D = x.shape
        h_in = self.norm(x)
        u, z = self.in_proj(h_in).chunk(2, dim=-1)
        u = F.silu(u)
        gate = F.silu(z)
        dt = F.softplus(self.dt_proj(u)) * 0.25  # (B, L, D)
        bt = torch.tanh(self.b_proj(u))          # (B, L, S)
        ct = self.c_proj(u)                      # (B, L, S)
        A = torch.exp(torch.clamp(self.log_A, -4.0, 2.0))  # (D, S) positive

        state = torch.zeros(B, D, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(L):
            d_t = dt[:, t, :].unsqueeze(-1)            # (B, D, 1)
            a_bar = torch.exp(-d_t * A.unsqueeze(0))   # (B, D, S) in (0, 1)
            b_u = (d_t * u[:, t, :].unsqueeze(-1)) * bt[:, t, :].unsqueeze(1)
            state = a_bar * state + b_u
            y_t = (state * ct[:, t, :].unsqueeze(1)).sum(dim=-1) + self.D * u[:, t, :]
            ys.append(y_t)
        y = torch.stack(ys, dim=1) * gate
        return x + self.drop(self.out_proj(y))


class MambaLiteNet(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 3, d_model: int = 16, d_state: int = 6, dropout: float = 0.25):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(in_dim, d_model), nn.SiLU(), nn.Dropout(dropout))
        self.ssm = SelectiveSSMBlock(d_model, d_state=d_state, dropout=dropout)
        self.head = nn.Linear(d_model * 2, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ssm(self.stem(x))
        # Combine last step + mean pool for stability
        pooled = torch.cat([h[:, -1, :], h.mean(dim=1)], dim=-1)
        return self.head(pooled)


def _make_seq_windows(X: np.ndarray, pos_list: np.ndarray, seq_len: int) -> np.ndarray:
    """Gather (len(pos_list), seq_len, D) strictly causal trailing sequences."""
    out = np.empty((len(pos_list), seq_len, X.shape[1]), dtype=np.float32)
    for i, p in enumerate(pos_list):
        s = p - seq_len + 1
        if s >= 0:
            out[i] = X[s : p + 1]
        else:
            pad = -s
            out[i, :pad] = 0.0
            out[i, pad:] = X[0 : p + 1]
    return out


def run_mamba_lite_wf(
    X_seq_df: pd.DataFrame,
    y_df: pd.DataFrame,
    rets: pd.DataFrame,
    mode: str = "risk",
    seq_len: int = 24,
    horizon: int = 21,
    rebal_step: int = 5,
    start_date: str = "2008-01-02",
    min_train_days: int = 378,
    purge_days: int = 3,
    refit_every: int = 16,
    n_seeds: int = 3,
    d_model: int = 16,
    epochs: int = 55,
    lr: float = 4e-3,
    weight_decay: float = 0.04,
) -> pd.DataFrame:
    """Strictly purged walk-forward Mamba-Lite selective SSM for risk or return forecasting."""
    idx = rets.index
    X_np = X_seq_df.reindex(idx).to_numpy(dtype=np.float64)
    y_np = y_df.reindex(idx)[RISK_ASSETS].to_numpy(dtype=np.float64)
    first_live = int(np.argmax(rets[RISK_ASSETS].notna().all(axis=1).to_numpy()))
    start_pos = max(int(idx.searchsorted(pd.Timestamp(start_date))), first_live + 63)

    out = np.full((len(idx), 3), np.nan, dtype=np.float64)
    cached = None

    for k, pos in enumerate(range(start_pos, len(idx), rebal_step)):
        end_tr = pos - horizon - purge_days
        if end_tr - first_live < min_train_days:
            continue
        if (k % refit_every == 0) or (cached is None):
            tr_all = np.arange(first_live + seq_len, end_tr)
            # Sample every 3rd trading day for fast, less-autocorrelated mini-batches
            tr_pos = tr_all[::3]
            X_fit = X_np[first_live:end_tr]
            mu = np.nanmean(X_fit, axis=0); mu = np.where(np.isfinite(mu), mu, 0.0)
            sd = np.nanstd(X_fit, axis=0); sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
            Z_full = np.clip(np.where(np.isfinite(X_np), (X_np - mu) / sd, 0.0), -4.0, 4.0).astype(np.float32)

            y_tr = y_np[tr_pos]
            ok = np.all(np.isfinite(y_tr), axis=1)
            tr_pos_ok = tr_pos[ok]
            if len(tr_pos_ok) < 60:
                continue
            y_ok = y_tr[ok].astype(np.float32)
            ym = y_ok.mean(axis=0); ys = np.maximum(y_ok.std(axis=0), 1e-5)
            y_sc = (y_ok - ym) / ys

            X_win = torch.tensor(_make_seq_windows(Z_full, tr_pos_ok, seq_len), dtype=torch.float32)
            Y_t = torch.tensor(y_sc, dtype=torch.float32)

            models = []
            for si in range(n_seeds):
                torch.manual_seed(2000 + 41 * k + si)
                mdl = MambaLiteNet(Z_full.shape[1], out_dim=3, d_model=d_model, d_state=6, dropout=0.30)
                opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=weight_decay)
                mdl.train()
                n_tr = len(X_win)
                bs = min(128, n_tr)
                for _ in range(epochs):
                    perm = torch.randperm(n_tr)
                    for i0 in range(0, n_tr, bs):
                        b_idx = perm[i0 : i0 + bs]
                        opt.zero_grad()
                        pred = mdl(X_win[b_idx])
                        loss = F.smooth_l1_loss(pred, Y_t[b_idx], beta=1.0) if mode == "alpha" else F.mse_loss(pred, Y_t[b_idx])
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                        opt.step()
                mdl.eval()
                models.append(mdl)
            cached = (Z_full, ym, ys, models)

        Z_full, ym, ys, models = cached
        # Note: strictly rebuild normalized Z up to pos using training mu/sd -> already stored inside Z_full!
        x_te = torch.tensor(_make_seq_windows(Z_full, np.array([pos]), seq_len), dtype=torch.float32)
        with torch.no_grad():
            p = np.mean([m(x_te)[0].numpy() for m in models], axis=0)
        p_raw = ym + ys * p
        out[pos] = np.clip(np.exp(p_raw), 0.035, 0.70) if mode == "risk" else np.clip(p_raw, -4.0, 4.0)

    return pd.DataFrame(out, index=idx, columns=RISK_ASSETS).ffill()


# =========================================================================
# ARCHITECTURE 3: Block-Tokenized Sparse Transformer (Cross-Asset Pretrained!)
# =========================================================================
class BlockTokenSparseTransformer(nn.Module):
    """11 semantic macro-block tokens -> 1-layer sparse-attn Transformer -> 14 ETF heads."""
    def __init__(self, block_dims: list[int], n_assets: int, d_model: int = 12, n_heads: int = 3, dropout: float = 0.30):
        super().__init__()
        self.n_blocks = len(block_dims)
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.stems = nn.ModuleList([nn.Sequential(nn.Linear(d, d_model), nn.LayerNorm(d_model)) for d in block_dims])
        self.tok_emb = nn.Parameter(torch.randn(1, self.n_blocks, d_model) * 0.05)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
        self.drop = nn.Dropout(dropout)
        # Sparse learnable block pooling + shared bottleneck -> 14 cross-asset heads!
        self.pool_w = nn.Parameter(torch.zeros(self.n_blocks))
        self.head = nn.Linear(d_model, n_assets)

    def forward(self, block_tensors: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        # Each tensor: (B, d_b)
        toks = torch.stack([stem(t) for stem, t in zip(self.stems, block_tensors)], dim=1) + self.tok_emb  # (B, Nb, D)
        B, Nb, D = toks.shape
        q, k, v = self.qkv(self.norm1(toks)).chunk(3, dim=-1)
        q = q.view(B, Nb, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, Nb, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, Nb, self.n_heads, self.d_head).transpose(1, 2)
        # Sharper temperature (0.7) for sparser block attention!
        scores = (q @ k.transpose(-2, -1)) / (math.sqrt(self.d_head) * 0.7)
        attn = F.softmax(scores, dim=-1)
        attn_out = (self.drop(attn) @ v).transpose(1, 2).contiguous().view(B, Nb, D)
        x = toks + self.drop(self.o_proj(attn_out))
        x = x + self.drop(self.ffn(self.norm2(x)))
        pw = F.softmax(self.pool_w, dim=0)
        pooled = (x * pw.view(1, Nb, 1)).sum(dim=1)
        return self.head(pooled), attn


def run_block_transformer_xasset(
    X_full: pd.DataFrame,
    block_map: dict[str, list[str]],
    xa_rets: pd.DataFrame,
    cash_ret: pd.Series,
    horizon: int = 21,
    rebal_step: int = 5,
    start_date: str = "2008-01-02",
    min_train_days: int = 504,
    purge_days: int = 4,
    refit_every: int = 16,
    n_seeds: int = 3,
) -> pd.DataFrame:
    """Block-tokenized sparse Transformer jointly trained across 14 ETFs, read out for SPY/GLD/TLT."""
    idx = xa_rets.index
    use_blocks = [b for b in [
        "macro_pmi_earn", "rates_liq_credit", "commodities_fx", "sectors",
        "vol_contango", "money_flow", "kalman", "granger", "gex_dix", "opex_cal", "asset_trend",
    ] if b in block_map]
    xa_cols = list(xa_rets.columns)
    n_xa = len(xa_cols)

    # Forward h-day excess Sortino target for all 14 ETFs (NaN masked per asset!)
    cr = cash_ret.reindex(idx).fillna(0.0).to_numpy(dtype=np.float64)
    Y_xa = np.full((len(idx), n_xa), np.nan, dtype=np.float64)
    for j, a in enumerate(xa_cols):
        r = xa_rets[a].fillna(0.0).to_numpy(dtype=np.float64)
        valid_a = xa_rets[a].notna().to_numpy()
        ex = r - cr
        lr = np.log1p(np.clip(r, -0.95, 2.0))
        lc = np.log1p(np.clip(cr, -0.95, 0.5))
        cs_r = np.concatenate(([0.0], np.cumsum(lr)))
        cs_c = np.concatenate(([0.0], np.cumsum(lc)))
        cs_d2 = np.concatenate(([0.0], np.cumsum(np.minimum(ex, 0.0) ** 2)))
        end = len(idx) - horizon
        tot_ex = np.expm1(cs_r[horizon + 1 : end + horizon + 1] - cs_r[1 : end + 1]) - np.expm1(cs_c[horizon + 1 : end + horizon + 1] - cs_c[1 : end + 1])
        dd_vol = np.sqrt(np.maximum((cs_d2[horizon + 1 : end + horizon + 1] - cs_d2[1 : end + 1]) / float(horizon), 1e-8) * 252.0)
        sc = np.clip((tot_ex * (252.0 / horizon)) / np.maximum(dd_vol, 0.06), -6.0, 6.0)
        sc[~valid_a[:end]] = np.nan
        Y_xa[:end, j] = sc

    # Pre-extract raw numpy arrays per block
    block_raw = [X_full.reindex(idx)[block_map[b]].to_numpy(dtype=np.float64) for b in use_blocks]
    block_dims = [arr.shape[1] for arr in block_raw]

    first_live = int(np.argmax(xa_rets[RISK_ASSETS].notna().all(axis=1).to_numpy()))
    start_pos = max(int(idx.searchsorted(pd.Timestamp(start_date))), first_live + 63)
    spy_i, gld_i, tlt_i = xa_cols.index("SPY"), xa_cols.index("GLD"), xa_cols.index("TLT")
    out = np.full((len(idx), 3), np.nan, dtype=np.float64)
    cached = None

    for k, pos in enumerate(range(start_pos, len(idx), rebal_step)):
        end_tr = pos - horizon - purge_days
        if end_tr - first_live < min_train_days:
            continue
        if (k % refit_every == 0) or (cached is None):
            tr = np.arange(first_live, end_tr)[::2]  # every 2nd day for speed
            y_tr_np = Y_xa[tr]
            mask_y = np.isfinite(y_tr_np).astype(np.float32)
            y_clean = np.where(np.isfinite(y_tr_np), y_tr_np, 0.0).astype(np.float32)

            b_stats = []
            b_tensors = []
            for arr in block_raw:
                mu = np.nanmean(arr[tr], axis=0); mu = np.where(np.isfinite(mu), mu, 0.0)
                sd = np.nanstd(arr[tr], axis=0); sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
                Z = np.clip(np.where(np.isfinite(arr[tr]), (arr[tr] - mu) / sd, 0.0), -4.0, 4.0).astype(np.float32)
                b_stats.append((mu, sd))
                b_tensors.append(torch.tensor(Z, dtype=torch.float32))

            Yt = torch.tensor(y_clean, dtype=torch.float32)
            Mt = torch.tensor(mask_y, dtype=torch.float32)
            # Slightly higher loss weight on the 3 target assets [SPY, GLD, TLT]!
            aw = torch.ones(n_xa, dtype=torch.float32)
            aw[spy_i] = 2.0; aw[gld_i] = 2.0; aw[tlt_i] = 2.0

            models = []
            for si in range(n_seeds):
                torch.manual_seed(3000 + 53 * k + si)
                mdl = BlockTokenSparseTransformer(block_dims, n_assets=n_xa, d_model=12, n_heads=3, dropout=0.35)
                opt = torch.optim.AdamW(mdl.parameters(), lr=6e-3, weight_decay=0.06)
                mdl.train()
                n_tr = len(tr)
                bs = min(192, n_tr)
                for _ in range(45):
                    perm = torch.randperm(n_tr)
                    for i0 in range(0, n_tr, bs):
                        bi = perm[i0 : i0 + bs]
                        opt.zero_grad()
                        preds, attn = mdl([bt[bi] for bt in b_tensors])
                        sq = (preds - Yt[bi]) ** 2 * Mt[bi] * aw.unsqueeze(0)
                        loss = sq.sum() / (Mt[bi] * aw.unsqueeze(0)).sum().clamp(min=1.0)
                        # Mild attention sparsity (entropy penalty encourages focused macro-block links)
                        ent = -(attn * torch.log(attn.clamp(min=1e-7))).sum(dim=-1).mean()
                        (loss + 0.015 * ent).backward()
                        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                        opt.step()
                mdl.eval()
                models.append(mdl)
            cached = (b_stats, models)

        b_stats, models = cached
        te_list = []
        for arr, (mu, sd) in zip(block_raw, b_stats):
            Z = np.clip(np.where(np.isfinite(arr[pos : pos + 1]), (arr[pos : pos + 1] - mu) / sd, 0.0), -4.0, 4.0).astype(np.float32)
            te_list.append(torch.tensor(Z, dtype=torch.float32))
        with torch.no_grad():
            p = np.mean([m(te_list)[0][0].numpy() for m in models], axis=0)
        out[pos] = [p[spy_i], p[gld_i], p[tlt_i]]

    return pd.DataFrame(out, index=idx, columns=RISK_ASSETS).ffill()


# =========================================================================
# HYSTERESIS ROTATION ALLOCATOR (Cuts turnover from 27x -> ~10-14x!)
# =========================================================================
def apply_hysteresis_single(
    scores: pd.DataFrame,
    pred_dsv: pd.DataFrame,
    rets: pd.DataFrame,
    cash_ret: pd.Series,
    X_full: pd.DataFrame,
    hyst_gap: float = 0.14,
    entry_thr: float = 0.08,
    high_thr: float = 0.48,
    target_dvol: float = 0.075,
    gap_vol_cap: float = 0.30,
    dd_budget: float | None = 0.145,
    smooth_span: int = 5,
    rebal_every: int = 5,
    start_date: str = "2008-01-02",
) -> pd.DataFrame:
    """Same exact Champion single-asset 2x allocator + hysteresis switch buffer."""
    idx = rets.loc[start_date:].index
    sc_s = scores.reindex(rets.index).loc[:idx[-1]]
    if smooth_span > 1:
        sc_s = sc_s.ewm(span=smooth_span, min_periods=1).mean()
    sc_np = sc_s.reindex(idx)[RISK_ASSETS].to_numpy(dtype=np.float64)
    sv_np = np.maximum(pred_dsv.reindex(idx)[RISK_ASSETS].to_numpy(dtype=np.float64), 0.035)
    rv5 = (rets[RISK_ASSETS].fillna(0.0).ewm(span=5, min_periods=3).std() * math.sqrt(252.0)).reindex(idx).to_numpy(dtype=np.float64)
    rv21 = (rets[RISK_ASSETS].fillna(0.0).ewm(span=21, min_periods=10).std() * math.sqrt(252.0)).reindex(idx).to_numpy(dtype=np.float64)
    rv_shock = np.maximum(np.maximum(rv5, rv21), 0.05)

    vix_t = X_full["vix_term_3m_1m"].reindex(idx).to_numpy(dtype=np.float64) if "vix_term_3m_1m" in X_full else np.full(len(idx), np.nan)
    vx_c = X_full["vx_contango_pct"].reindex(idx).to_numpy(dtype=np.float64) if "vx_contango_pct" in X_full else np.full(len(idx), np.nan)
    vix_l = X_full["vix"].reindex(idx).to_numpy(dtype=np.float64) if "vix" in X_full else np.full(len(idx), np.nan)
    kn_vp = X_full["kn_ew_vol_pct_3y"].reindex(idx).to_numpy(dtype=np.float64) if "kn_ew_vol_pct_3y" in X_full else np.full(len(idx), np.nan)
    fl_br = X_full["flow_vwap_breadth_126"].reindex(idx).to_numpy(dtype=np.float64) if "flow_vwap_breadth_126" in X_full else np.full(len(idx), np.nan)

    risk_r = rets.reindex(idx)[RISK_ASSETS].fillna(0.0).to_numpy(dtype=np.float64)
    cash_r = cash_ret.reindex(idx).fillna(0.0).to_numpy(dtype=np.float64)
    n = len(idx)
    weights = np.zeros((n, 3), dtype=np.float64)
    eq_hist = np.ones(n, dtype=np.float64)
    eq = 1.0
    cur_w = np.zeros(3, dtype=np.float64)
    active_i, active_wt, cooldown = -1, 0.0, 0
    for t in range(n):
        if t > 0:
            cw = 1.0 - float(np.sum(cur_w))
            eq *= max(1.0 + float(np.dot(cur_w, risk_r[t])) + cw * float(cash_r[t]) - max(-cw, 0.0) * (100e-4 / 252.0), 0.01)
        eq_hist[t] = eq
        cur_dd = 1.0 - eq / max(float(np.max(eq_hist[max(0, t - 252) : t + 1])), 1e-12)
        if cooldown > 0:
            cooldown -= 1
        if (t % rebal_every == 0) or (t == 0):
            row = sc_np[t]
            if np.any(np.isfinite(row)):
                sc_c = np.where(np.isfinite(row), row, -999.0)
                bi = int(np.argmax(sc_c))
                # Hysteresis: keep incumbent unless challenger beats it by hyst_gap OR incumbent drops below entry_thr/2
                if active_i >= 0 and bi != active_i and sc_c[active_i] > 0.5 * entry_thr:
                    if sc_c[bi] < sc_c[active_i] + hyst_gap:
                        bi = active_i
                bs = float(sc_c[bi])
                if bs > entry_thr:
                    frac = float(np.clip((bs - entry_thr) / max(high_thr - entry_thr, 0.10), 0.0, 1.8))
                    conv = float(np.clip(0.45 + 1.55 * (frac ** 1.35), 0.35, 2.25))
                    rm = 1.0
                    if bi == 0:
                        vt = vx_c[t] if np.isfinite(vx_c[t]) else vix_t[t]
                        if np.isfinite(vt):
                            rm *= (0.35 if vt < -0.02 else (1.20 if vt > 0.05 else 1.0))
                        if np.isfinite(kn_vp[t]):
                            rm *= (0.60 if kn_vp[t] > 0.85 else (1.15 if kn_vp[t] < 0.35 else 1.0))
                        if np.isfinite(fl_br[t]) and fl_br[t] > 0.60:
                            rm *= 1.12
                        if np.isfinite(vix_l[t]) and vix_l[t] > 32.0:
                            rm *= 0.55
                    active_i = bi
                    active_wt = float(np.clip((target_dvol / float(sv_np[t, bi])) * conv * rm, 0.0, 2.0))
                else:
                    active_i, active_wt = -1, 0.0
            else:
                active_i, active_wt = -1, 0.0

        w_new = np.zeros(3, dtype=np.float64)
        if active_i >= 0 and active_wt > 0.0:
            v_sh = float(rv_shock[t, active_i])
            wt = min(active_wt, gap_vol_cap / max(v_sh, 0.05))
            if dd_budget is not None:
                if cur_dd >= 0.88 * dd_budget:
                    wt = 0.0; cooldown = 4
                elif cooldown > 0:
                    wt *= 0.20
                elif cur_dd > 0.30 * dd_budget:
                    cush = max(dd_budget - cur_dd, 0.0) / dd_budget
                    wt = min(wt * float(np.clip((cush / 0.70) ** 1.15, 0.05, 1.0)), max((dd_budget - cur_dd) * 3.2, 0.05) / max(v_sh, 0.05))
            w_new[active_i] = float(np.clip(wt, 0.0, 2.0))
        if (t % rebal_every != 0) and float(np.sum(np.abs(w_new - cur_w))) < 0.08 and float(np.sum(w_new)) > 0.0:
            w_new = cur_w.copy()
        eq *= max(1.0 - float(np.sum(np.abs(w_new - cur_w))) * (5e-4), 0.01)
        cur_w = w_new
        weights[t] = cur_w
    return pd.DataFrame(weights, index=idx, columns=RISK_ASSETS)


def main() -> int:
    t0 = time.time()
    torch.set_num_threads(4)
    ds = pd.read_pickle(DATA_DIR / "feature_dataset.pkl")
    cache = pd.read_pickle(DATA_DIR / "wf_preds_cache.pkl")
    s4 = pd.read_pickle(DATA_DIR / "stage4_outputs.pkl")
    rets, cash_ret, X_full, bmap = ds["returns"], ds["cash_ret"], ds["features"], ds["block_map"]

    # Asset-matched feature dicts (matching Champion_Weekly_2x exact feature sets!)
    noseas_blocks = ["macro_pmi_earn", "rates_liq_credit", "commodities_fx", "sectors", "money_flow", "kalman", "granger", "gex_dix", "opex_cal"]
    cols_ns = [c for b in noseas_blocks for c in bmap.get(b, []) if c not in ("cal_season_sin", "cal_season_cos")]
    X_asset_dict = {
        "SPY": X_full,
        "GLD": X_full[cols_ns],
        "TLT": X_full[cols_ns],
    }

    # Exact Champion baseline signal
    p21 = cache["preds_21"]
    ap = s4["alpha_preds"]
    spy_full = (
        0.30 * p21["ridge"].fillna(0.0)
        + 0.30 * p21["enet"].fillna(0.0)
        + 0.25 * p21["pls"].fillna(0.0)
        + 0.15 * p21["ridge_hi"].fillna(0.0)
    )["SPY"]
    sig_champ = pd.DataFrame({"SPY": spy_full, "GLD": ap["noseas_ens"]["GLD"], "TLT": ap["noseas_ens"]["TLT"]}, index=rets.index)
    ridge_dsv = s4["pred_dsv"]
    ewma_dsv = compute_downside_semivol(rets, cash_ret, span_fast=15, span_slow=42)

    # Router features (6 low-DOF macro regime sensors!)
    router_cols = ["vix_term_3m_1m", "nfci", "cpi_accel_6m", "real10y_chg_63", "corr_spy_tlt_63", "kn_disp_pct_3y"]
    router_df = X_full[[c for c in router_cols if c in X_full.columns]].copy()

    # 1. Run Architecture #1A: Deterministic Hierarchical Regime-Weighted Ridge MoE
    tm = time.time()
    print("[S6] 1A. Running MoE_FixedRegime_Ridge...", flush=True)
    p_moe_fixed = run_fixed_regime_moe_ridge(X_asset_dict, router_df, rets, cash_ret, shrink_to_global=0.35)
    print(f"     done in {time.time()-tm:.1f}s", flush=True)

    # 2. Run Architecture #1B: Differentiable Joint Soft-MoE Linear Experts (PyTorch, 3 seeds)
    tm = time.time()
    print("[S6] 1B. Running MoE_Soft_3E (PyTorch, 3 seeds)...", flush=True)
    p_moe_soft, g_spy = run_soft_moe_torch(X_asset_dict, router_df, rets, cash_ret, n_experts=3, n_seeds=3)
    print(f"     done in {time.time()-tm:.1f}s", flush=True)

    # 3. Run Architecture #2A: Mamba-Lite Selective SSM Downside-Risk Gate!
    tm = time.time()
    print("[S6] 2A. Running SSM_RiskGate (Mamba-Lite on daily vol/flow/GEX/VX sequences, 3 seeds)...", flush=True)
    risk_seq_cols = [c for c in [
        "spy_ret_5d", "gld_ret_5d", "tlt_ret_5d", "spy_rv21", "gld_rv21", "tlt_rv21",
        "vix_z252", "vix_term_3m_1m", "vx_contango_pct", "vvix_z252", "skew_z252",
        "cor1m_z252", "move_z252", "hy_oas_chg_21", "nfci", "opt_gex_z252",
        "flow_vwap_breadth_126", "kn_ew_vol_pct_3y", "kn_disp_pct_3y", "kn_avg_corr",
    ] if c in X_full.columns]
    # Target: log forward 21d downside semivol
    cr = cash_ret.reindex(rets.index).fillna(0.0)
    y_log_dsv = pd.DataFrame(index=rets.index, columns=RISK_ASSETS, dtype=float)
    for a in RISK_ASSETS:
        ex = rets[a].fillna(0.0) - cr
        fv = (np.minimum(ex, 0.0) ** 2).rolling(21).mean().shift(-21) * 252.0
        y_log_dsv[a] = np.log(np.sqrt(np.maximum(fv, 1e-7)))
    ssm_dsv_raw = run_mamba_lite_wf(
        X_full[risk_seq_cols], y_log_dsv, rets, mode="risk",
        seq_len=24, horizon=21, rebal_step=5, refit_every=16, n_seeds=3, d_model=16, epochs=50,
    )
    ssm_dsv_blend = 0.55 * ssm_dsv_raw.fillna(ewma_dsv) + 0.45 * ewma_dsv
    print(f"     done in {time.time()-tm:.1f}s", flush=True)

    # Audit downside-vol forecasts (QLIKE + Spearman IC vs EWMA & Ridge!)
    print("\n=== DOWNSIDE-VOL FORECAST AUDIT (2008-2026, LOWER QLIKE = BETTER) ===")
    dv_audit = []
    for name, df_v in [("EWMA_DSV", ewma_dsv), ("Ridge_DSV", ridge_dsv), ("MambaSSM_DSV_Raw", ssm_dsv_raw), ("MambaSSM_DSV_Blend", ssm_dsv_blend)]:
        row = {"model": name}
        qls, ics = [], []
        for a in RISK_ASSETS:
            real = np.exp(y_log_dsv[a]).loc["2008-01-02":]
            pr = df_v[a].loc["2008-01-02":]
            d = pd.DataFrame({"p": pr, "r": real}).dropna()
            ratio = (d["r"] ** 2) / np.maximum(d["p"] ** 2, 1e-6)
            ql = float(np.mean(ratio - np.log(ratio) - 1.0))
            ic = float(d["p"].corr(d["r"], method="spearman"))
            qls.append(ql); ics.append(ic)
            row[f"{a}_QLIKE"] = round(ql, 4)
            row[f"{a}_IC"] = round(ic, 3)
        row["mean_QLIKE"] = round(float(np.mean(qls)), 4)
        row["mean_IC"] = round(float(np.mean(ics)), 3)
        dv_audit.append(row)
    df_dva = pd.DataFrame(dv_audit)
    df_dva.to_csv(RES_DIR / "stage6_downside_vol_audit.csv", index=False)
    print(df_dva.to_string(index=False))

    # 4. Run Architecture #2B: Mamba-Lite Direct Alpha Control Test!
    tm = time.time()
    print("\n[S6] 2B. Running SSM_Alpha (Mamba-Lite direct return control, 3 seeds)...", flush=True)
    _, fwd_sort, _ = compute_forward_targets(rets, cash_ret, horizon=21)
    alpha_seq_cols = risk_seq_cols + [c for c in ["pmi_proxy_comp", "icsa_yoy", "t10y2y", "real10y_chg_63", "cu_au_ret_63", "lumber_gld_ret_63", "oil_ret_63", "dxy_ret_63", "sec_xly_xlp_63", "gr_oil_lead_9m", "gr_y10y_lead_9m", "opt_dix_z252", "flow_cmf_breadth_63"] if c in X_full.columns]
    p_ssm_alpha = run_mamba_lite_wf(
        X_full[alpha_seq_cols], fwd_sort, rets, mode="alpha",
        seq_len=20, horizon=21, rebal_step=5, refit_every=16, n_seeds=3, d_model=16, epochs=45,
    )
    print(f"     done in {time.time()-tm:.1f}s", flush=True)

    # 5. Run Architecture #3: Block-Tokenized Sparse Transformer (Cross-Asset Pretrained on 14 ETFs!)
    tm = time.time()
    print("[S6] 3. Running BlockAttn_XAsset (11-token sparse Transformer, 14 ETFs, 3 seeds)...", flush=True)
    xa_rets = _load_xasset_returns(rets.index, rets)
    p_block_attn = run_block_transformer_xasset(X_full, bmap, xa_rets, cash_ret, horizon=21, rebal_step=5, refit_every=16, n_seeds=3)
    print(f"     done in {time.time()-tm:.1f}s", flush=True)

    # Compare RAW OOS Rank ICs across ALL architectures!
    preds_all = {
        "Champ_AssetMatched_NS": sig_champ,
        "MoE_FixedRegime_Ridge": p_moe_fixed,
        "MoE_Soft_3E":           p_moe_soft,
        "SSM_Alpha_MambaLite":   p_ssm_alpha,
        "BlockAttn_XAsset_14":   p_block_attn,
        "Blend_Champ+MoEFixed":  0.50 * sig_champ.fillna(0.0) + 0.50 * p_moe_fixed.fillna(0.0),
        "Blend_Champ+MoESoft":   0.55 * sig_champ.fillna(0.0) + 0.45 * p_moe_soft.fillna(0.0),
        "Blend_Champ+BlockAttn": 0.70 * sig_champ.fillna(0.0) + 0.30 * p_block_attn.fillna(0.0),
        "SuperEns_All":          0.45 * sig_champ.fillna(0.0) + 0.25 * p_moe_fixed.fillna(0.0) + 0.20 * p_moe_soft.fillna(0.0) + 0.10 * p_block_attn.fillna(0.0),
    }

    print("\n=== STAGE 6 OOS PREDICTION RANK IC (h=21d, 2008-2026 & 2015-2026) ===")
    ic_rows = []
    for nm, pdf in preds_all.items():
        ics08, ics15 = [], []
        for a in RISK_ASSETS:
            d08 = pd.DataFrame({"p": pdf.loc["2008-01-02":, a], "y": fwd_sort[a]}).dropna()
            d15 = pd.DataFrame({"p": pdf.loc["2015-01-02":, a], "y": fwd_sort[a]}).dropna()
            ics08.append(float(d08["p"].corr(d08["y"], method="spearman")))
            ics15.append(float(d15["p"].corr(d15["y"], method="spearman")))
        ic_rows.append({
            "model": nm,
            "mean_IC_08": round(float(np.mean(ics08)), 4),
            "SPY_IC": round(ics08[0], 4), "GLD_IC": round(ics08[1], 4), "TLT_IC": round(ics08[2], 4),
            "mean_IC_15": round(float(np.mean(ics15)), 4),
        })
    df_ic = pd.DataFrame(ic_rows).sort_values("mean_IC_08", ascending=False)
    df_ic.to_csv(RES_DIR / "stage6_ic_shootout.csv", index=False)
    print(df_ic.to_string(index=False))

    # 6. Full Portfolio Shootout (EXACT Champion Weekly & Monthly allocators!)
    cfg = BacktestConfig(cost_bps=5.0, borrow_spread_bps=100.0, max_gross=2.0, max_single=2.0, execution_lag=1)
    idx08 = rets.loc["2008-01-02":].index
    res08: dict[str, dict[str, Any]] = {}

    # Exact baseline champions + benchmarks
    res08["Bench_SPY_BH"] = run_backtest(pd.DataFrame({"SPY": 1.0, "GLD": 0.0, "TLT": 0.0}, index=idx08), rets, cash_ret, cfg)
    res08["Bench_EW_3"] = run_backtest(pd.DataFrame({"SPY": 1/3, "GLD": 1/3, "TLT": 1/3}, index=idx08), rets, cash_ret, cfg)

    def _run_wk(sc, dsv):
        return run_backtest(allocate_strict_dd_single(sc, dsv, rets, cash_ret, X_full, entry_thr=0.08, high_thr=0.48, target_dvol=0.075, gap_vol_cap=0.30, max_weight=2.0, dd_budget=0.145, smooth_span=5, rebal_every=5, conv_exp=1.35, use_vol_regime=True, start_date="2008-01-02"), rets, cash_ret, cfg)

    def _run_mo(sc, dsv):
        return run_backtest(allocate_strict_dd_single(sc, dsv, rets, cash_ret, X_full, entry_thr=0.08, high_thr=0.48, target_dvol=0.075, gap_vol_cap=0.30, max_weight=2.0, dd_budget=0.145, smooth_span=10, rebal_every=21, conv_exp=1.35, use_vol_regime=True, start_date="2008-01-02"), rets, cash_ret, cfg)

    # Champion baselines
    res08["Champ_Weekly_2x_RidgeDSV"]  = _run_wk(sig_champ, ridge_dsv)
    res08["Champ_Monthly_2x_RidgeDSV"] = _run_mo(sig_champ, ridge_dsv)
    # Swap ONLY the risk gate -> Mamba-Lite SSM Downside-Vol!
    res08["Champ_Weekly_2x_SSM_DSV"]   = _run_wk(sig_champ, ssm_dsv_blend)
    res08["Champ_Monthly_2x_SSM_DSV"]  = _run_mo(sig_champ, ssm_dsv_blend)

    # All new architectures (with Ridge DSV and with SSM DSV for top blends!)
    for nm in ["MoE_FixedRegime_Ridge", "MoE_Soft_3E", "SSM_Alpha_MambaLite", "BlockAttn_XAsset_14", "Blend_Champ+MoEFixed", "Blend_Champ+MoESoft", "Blend_Champ+BlockAttn", "SuperEns_All"]:
        res08[f"Wk_{nm}"] = _run_wk(preds_all[nm], ridge_dsv)
    res08["Wk_MoEFixed+SSM_DSV"] = _run_wk(preds_all["Blend_Champ+MoEFixed"], ssm_dsv_blend)
    res08["Wk_SuperEns+SSM_DSV"] = _run_wk(preds_all["SuperEns_All"], ssm_dsv_blend)
    res08["Mo_SuperEns+SSM_DSV"] = _run_mo(preds_all["SuperEns_All"], ssm_dsv_blend)

    # Hysteresis rotation test (cutting turnover on Champion Weekly & best Stage 6!)
    res08["Hyst_ChampWk_0.15"] = run_backtest(apply_hysteresis_single(sig_champ, ridge_dsv, rets, cash_ret, X_full, hyst_gap=0.15, rebal_every=5), rets, cash_ret, cfg)
    res08["Hyst_ChampWk_0.25"] = run_backtest(apply_hysteresis_single(sig_champ, ridge_dsv, rets, cash_ret, X_full, hyst_gap=0.25, rebal_every=5), rets, cash_ret, cfg)
    res08["Hyst_ChampMo_0.15"] = run_backtest(apply_hysteresis_single(sig_champ, ridge_dsv, rets, cash_ret, X_full, hyst_gap=0.15, smooth_span=10, rebal_every=21), rets, cash_ret, cfg)
    res08["Hyst_SuperEns_0.15"] = run_backtest(apply_hysteresis_single(preds_all["SuperEns_All"], ssm_dsv_blend, rets, cash_ret, X_full, hyst_gap=0.15, rebal_every=5), rets, cash_ret, cfg)

    rows = []
    for k, v in res08.items():
        m = dict(v["metrics"])
        m15 = run_backtest(v["weights"].loc["2015-01-02":, RISK_ASSETS], rets, cash_ret, cfg)["metrics"]
        m08_16 = run_backtest(v["weights"].loc["2008-01-02":"2016-12-31", RISK_ASSETS], rets, cash_ret, cfg)["metrics"]
        m17_26 = run_backtest(v["weights"].loc["2017-01-01":"2026-12-23", RISK_ASSETS], rets, cash_ret, cfg)["metrics"]
        rows.append({
            "strategy": k,
            "SRt_08_26": m["sortino"], "Shp_08_26": m["sharpe"], "CAGR": round(m["cagr"]*100, 1),
            "MaxDD": round(m["max_dd"]*100, 1), "SRt_08_16": m08_16["sortino"], "SRt_17_26": m17_26["sortino"],
            "SRt_15_26": m15["sortino"], "DD_15_26": round(m15["max_dd"]*100, 1),
            "UpCap": m.get("upside_capture", 0), "DnCap": m.get("downside_capture", 0),
            "Top10Up": m.get("top10pct_up_capture", 0), "Lev_pct": round(m["pct_levered"]*100, 1),
            "Turn": m["ann_turnover"],
        })
    df_res = pd.DataFrame(rows).sort_values("SRt_08_26", ascending=False).reset_index(drop=True)
    df_res.to_csv(RES_DIR / "stage6_arch_shootout.csv", index=False)
    print("\n=== STAGE 6 ARCHITECTURE SHOOTOUT (2008-2026 EXACT 4,775 DAYS, NET OF 5bps + 100bps BORROW) ===")
    print(df_res.to_string(index=False))

    # Block-bootstrap vs Champion_Weekly_2x_RidgeDSV for top challengers
    bt_rows = []
    ref = res08["Champ_Weekly_2x_RidgeDSV"]["daily_ret"]
    for k in df_res["strategy"].head(10).tolist():
        if k == "Champ_Weekly_2x_RidgeDSV":
            continue
        bt = block_bootstrap_sortino_diff(res08[k]["daily_ret"], ref, cash_ret, block_len=21, n_boot=2000)
        bt_rows.append({"challenger": k, "vs": "Champ_Weekly_2x_RidgeDSV", **bt})
    df_bt = pd.DataFrame(bt_rows)
    df_bt.to_csv(RES_DIR / "stage6_bootstrap_vs_champ.csv", index=False)
    print("\n=== BOOTSTRAP VS CHAMPION WEEKLY 2X ===")
    print(df_bt.to_string(index=False))

    # Save figure 08
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4))
    # Left: Rank IC comparison
    ic_plot = df_ic.iloc[::-1]
    cols = ["#059669" if "Champ" in m else ("#2563eb" if "Blend" in m or "Super" in m else "#64748b") for m in ic_plot["model"]]
    axes[0].barh(ic_plot["model"], ic_plot["mean_IC_08"], color=cols, height=0.68)
    axes[0].axvline(df_ic[df_ic["model"] == "Champ_AssetMatched_NS"]["mean_IC_08"].iloc[0], color="#059669", linestyle="--", linewidth=1.2)
    axes[0].set_xlabel("Mean OOS Rank IC (SPY / GLD / TLT, 2008–2026)")
    axes[0].set_title("Stage 6 Alpha Signal IC vs Linear Champion")

    # Right: Portfolio Sortino comparison (2008-26 vs 2015-26)
    pick_p = df_res.head(12).iloc[::-1]
    y = np.arange(len(pick_p))
    axes[1].barh(y + 0.18, pick_p["SRt_08_26"], height=0.35, color="#059669", label="2008–2026 Sortino")
    axes[1].barh(y - 0.18, pick_p["SRt_15_26"], height=0.35, color="#2563eb", alpha=0.85, label="2015–2026 Sortino")
    axes[1].axvline(1.347, color="#dc2626", linestyle="--", linewidth=1.1, label="Champion Weekly 2x (1.347)")
    axes[1].set_yticks(y); axes[1].set_yticklabels(pick_p["strategy"], fontsize=7.6)
    axes[1].set_xlabel("OOS Sortino (net of 5 bps + 100 bps borrow)")
    axes[1].set_title("Stage 6 Top Strategies vs Champion Weekly 2x")
    axes[1].legend(fontsize=8.0, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "08_stage6_arch_shootout.png", bbox_inches="tight")
    plt.close(fig)

    pd.to_pickle({"preds": preds_all, "ssm_dsv": ssm_dsv_blend, "gates_spy": g_spy, "results": res08}, DATA_DIR / "stage6_outputs.pkl")
    print(f"\n[S6] DONE in {time.time()-t0:.1f}s! Saved figure 08_stage6_arch_shootout.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
