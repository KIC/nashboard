"""Model zoo for cross-sectional & macro return forecasting (vectorized & fast)."""

from __future__ import annotations

import logging
from typing import Any

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
from sklearn.cross_decomposition import PLSRegression

logger = logging.getLogger("sp500_flow.models")


def _split_inner_purged(
    date_codes: np.ndarray,
    purge_steps: int,
    val_frac: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Split training indices chronologically with a strict purge gap before inner val."""
    unique_dates = np.unique(date_codes)
    n_dates = len(unique_dates)
    n_val = max(12, int(n_dates * val_frac))
    val_start_pos = max(20, n_dates - n_val)
    tr_end_pos = max(15, val_start_pos - purge_steps)

    tr_dates = unique_dates[:tr_end_pos]
    val_dates = unique_dates[val_start_pos:]
    tr_mask = np.isin(date_codes, tr_dates)
    val_mask = np.isin(date_codes, val_dates)
    return tr_mask, val_mask


def _mean_date_ic(y_pred: np.ndarray, y_true: np.ndarray, date_codes: np.ndarray) -> float:
    """Fast Pearson IC averaged across unique dates."""
    order = np.argsort(date_codes, kind="mergesort")
    dc_s = date_codes[order]
    yp_s = y_pred[order]
    yt_s = y_true[order]
    splits = np.flatnonzero(np.diff(dc_s)) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(dc_s)]))
    ics: list[float] = []
    for a, b in zip(starts, ends):
        if b - a < 30:
            continue
        p = yp_s[a:b]
        t = yt_s[a:b]
        pc = p - p.mean()
        tc = t - t.mean()
        den = np.sqrt(np.dot(pc, pc) * np.dot(tc, tc))
        if den > 1e-12:
            ics.append(float(np.dot(pc, tc) / den))
    return float(np.mean(ics)) if ics else 0.0


def fit_predict_ridge(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    d_tr: np.ndarray,
    X_te: np.ndarray,
    purge_steps: int,
) -> tuple[np.ndarray, float]:
    """Closed-form normal-equations Ridge with purged inner validation."""
    tr_m, val_m = _split_inner_purged(d_tr, purge_steps=purge_steps)
    X1 = X_tr[tr_m].astype(np.float64)
    y1 = y_tr[tr_m].astype(np.float64)
    Xv = X_tr[val_m].astype(np.float64)
    yv = y_tr[val_m]
    dv = d_tr[val_m]

    mu_x = X1.mean(axis=0)
    mu_y = float(y1.mean())
    X1c = X1 - mu_x
    y1c = y1 - mu_y
    XtX = X1c.T @ X1c
    Xty = X1c.T @ y1c
    n_f = X1.shape[1]
    eye = np.eye(n_f, dtype=np.float64)

    best_alpha = 5e4
    best_ic = -np.inf
    for alpha in (500.0, 2500.0, 1e4, 5e4, 2e5, 1e6):
        w = np.linalg.solve(XtX + alpha * eye, Xty)
        pred_v = (Xv - mu_x) @ w + mu_y
        ic = _mean_date_ic(pred_v, yv, dv)
        if ic > best_ic:
            best_ic = ic
            best_alpha = alpha

    Xf = X_tr.astype(np.float64)
    yf = y_tr.astype(np.float64)
    muf_x = Xf.mean(axis=0)
    muf_y = float(yf.mean())
    Xfc = Xf - muf_x
    w_fin = np.linalg.solve(Xfc.T @ Xfc + best_alpha * eye, Xfc.T @ (yf - muf_y))
    preds = (X_te.astype(np.float64) - muf_x) @ w_fin + muf_y
    return preds.astype(np.float32), float(best_alpha)


def fit_predict_pls(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    d_tr: np.ndarray,
    X_te: np.ndarray,
    purge_steps: int,
) -> tuple[np.ndarray, int]:
    tr_m, val_m = _split_inner_purged(d_tr, purge_steps=purge_steps)
    max_k = min(3, X_tr.shape[1])
    best_k = 1
    best_ic = -np.inf
    for k in range(1, max_k + 1):
        m = PLSRegression(n_components=k, scale=False)
        m.fit(X_tr[tr_m], y_tr[tr_m])
        pred_v = m.predict(X_tr[val_m]).ravel()
        ic = _mean_date_ic(pred_v, y_tr[val_m], d_tr[val_m])
        if ic > best_ic:
            best_ic = ic
            best_k = k

    final_m = PLSRegression(n_components=best_k, scale=False)
    final_m.fit(X_tr, y_tr)
    return final_m.predict(X_te).ravel().astype(np.float32), int(best_k)


def fit_predict_lgb_reg(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    d_tr: np.ndarray,
    X_te: np.ndarray,
    purge_steps: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    tr_m, val_m = _split_inner_purged(d_tr, purge_steps=purge_steps)
    model = lgb.LGBMRegressor(
        objective="huber",
        alpha=1.5,
        n_estimators=260,
        learning_rate=0.04,
        max_depth=4,
        num_leaves=15,
        min_child_samples=300,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.5,
        reg_alpha=5.0,
        reg_lambda=25.0,
        n_jobs=8,
        random_state=seed,
        verbose=-1,
    )
    model.fit(
        X_tr[tr_m],
        y_tr[tr_m],
        eval_set=[(X_tr[val_m], y_tr[val_m])],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    gain_imp = model.booster_.feature_importance(importance_type="gain")
    return model.predict(X_te).astype(np.float32), gain_imp


def _make_rank_labels_and_groups(
    y: np.ndarray,
    d: np.ndarray,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(d, kind="mergesort")
    d_s = d[order]
    y_s = y[order]
    splits = np.flatnonzero(np.diff(d_s)) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(d_s)]))

    labels = np.zeros(len(y_s), dtype=np.int32)
    groups: list[int] = []
    for a, b in zip(starts, ends):
        cnt = b - a
        groups.append(cnt)
        if cnt < n_bins:
            continue
        ranks = np.argsort(np.argsort(y_s[a:b]))
        labels[a:b] = np.floor(ranks * n_bins / cnt).astype(np.int32)
    return order, labels, np.array(groups, dtype=np.int32)


def fit_predict_lgb_rank(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    d_tr: np.ndarray,
    X_te: np.ndarray,
    purge_steps: int,
    seed: int = 42,
) -> np.ndarray:
    tr_m, val_m = _split_inner_purged(d_tr, purge_steps=purge_steps)
    ord_t, lbl_t, grp_t = _make_rank_labels_and_groups(y_tr[tr_m], d_tr[tr_m], n_bins=10)
    ord_v, lbl_v, grp_v = _make_rank_labels_and_groups(y_tr[val_m], d_tr[val_m], n_bins=10)
    label_gain = list(range(10))

    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        label_gain=label_gain,
        n_estimators=220,
        learning_rate=0.04,
        max_depth=4,
        num_leaves=15,
        min_child_samples=300,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.5,
        reg_alpha=5.0,
        reg_lambda=25.0,
        n_jobs=8,
        random_state=seed,
        verbose=-1,
    )
    ranker.fit(
        X_tr[tr_m][ord_t],
        lbl_t,
        group=grp_t,
        eval_set=[(X_tr[val_m][ord_v], lbl_v)],
        eval_group=[grp_v],
        eval_at=[20],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    return ranker.predict(X_te).astype(np.float32)


class GatedResidualICNet(nn.Module):
    """Variable-selection gated residual network trained directly on Cross-Sectional IC."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.35) -> None:
        super().__init__()
        self.feat_gate = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.Sigmoid(),
        )
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.block1 = self._make_grn(hidden_dim, dropout)
        self.block2 = self._make_grn(hidden_dim, dropout)
        self.head = nn.Linear(hidden_dim, 1)

    @staticmethod
    def _make_grn(dim: int, dropout: float) -> nn.ModuleDict:
        return nn.ModuleDict(
            {
                "fc1": nn.Linear(dim, dim),
                "act": nn.SiLU(),
                "drop": nn.Dropout(dropout),
                "fc2": nn.Linear(dim, dim * 2),
                "norm": nn.LayerNorm(dim),
            }
        )

    def _run_grn(self, blk: nn.ModuleDict, h: torch.Tensor) -> torch.Tensor:
        z = blk["drop"](blk["act"](blk["fc1"](h)))
        a, b = blk["fc2"](z).chunk(2, dim=-1)
        return blk["norm"](h + a * torch.sigmoid(b))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = x * self.feat_gate(x)
        h = self.in_proj(gated)
        h = self._run_grn(self.block1, h)
        h = self._run_grn(self.block2, h)
        return self.head(h).squeeze(-1)


def fit_predict_grn_icnet(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    d_tr: np.ndarray,
    X_te: np.ndarray,
    purge_steps: int,
    seed: int = 42,
    max_epochs: int = 10,
) -> np.ndarray:
    """Batched GatedResidualICNet with masked Cosine-IC loss across date tensors."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cpu")

    tr_m, val_m = _split_inner_purged(d_tr, purge_steps=purge_steps)

    # Pack training dates into dense padded tensor (N_dates, N_max, F) for single-GEMM batching
    order = np.argsort(d_tr[tr_m], kind="mergesort")
    d_s = d_tr[tr_m][order]
    X_s = X_tr[tr_m][order]
    y_s = y_tr[tr_m][order]
    splits = np.flatnonzero(np.diff(d_s)) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(d_s)]))

    valid_slices = [(a, b) for a, b in zip(starts, ends) if (b - a) >= 30 and y_s[a:b].std() > 1e-8]
    if not valid_slices:
        return np.zeros(len(X_te), dtype=np.float32)

    n_dates = len(valid_slices)
    n_max = max(b - a for a, b in valid_slices)
    n_feats = X_tr.shape[1]

    X_pad = np.zeros((n_dates, n_max, n_feats), dtype=np.float32)
    y_pad = np.zeros((n_dates, n_max), dtype=np.float32)
    m_pad = np.zeros((n_dates, n_max), dtype=np.float32)

    for i, (a, b) in enumerate(valid_slices):
        cnt = b - a
        yt = y_s[a:b]
        yt_z = (yt - yt.mean()) / yt.std()
        X_pad[i, :cnt] = X_s[a:b]
        y_pad[i, :cnt] = yt_z
        m_pad[i, :cnt] = 1.0

    X_t = torch.from_numpy(X_pad)
    y_t = torch.from_numpy(y_pad)
    m_t = torch.from_numpy(m_pad)

    X_val_t = torch.from_numpy(X_tr[val_m].astype(np.float32))
    y_val_np = y_tr[val_m]
    d_val_np = d_tr[val_m]

    model = GatedResidualICNet(in_dim=n_feats, hidden_dim=32, dropout=0.35).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    best_val_ic = -np.inf
    best_state: dict[str, Any] | None = None
    patience = 3
    no_improve = 0
    rng = np.random.default_rng(seed)
    batch_dates = 64

    for _epoch in range(max_epochs):
        model.train()
        perm = rng.permutation(n_dates)
        for start in range(0, n_dates, batch_dates):
            sel = perm[start : start + batch_dates]
            xb = X_t[sel]  # (B, N_max, F)
            yb = y_t[sel]  # (B, N_max)
            mb = m_t[sel]  # (B, N_max)
            optimizer.zero_grad()
            pred = model(xb) * mb  # (B, N_max)
            cnt_b = mb.sum(dim=1, keepdim=True).clamp(min=1.0)
            p_mean = pred.sum(dim=1, keepdim=True) / cnt_b
            pc = (pred - p_mean) * mb
            p_norm = torch.sqrt((pc ** 2).sum(dim=1) + 1e-8)
            y_norm = torch.sqrt((yb ** 2).sum(dim=1) + 1e-8)
            cos_ic = (pc * yb).sum(dim=1) / (p_norm * y_norm)
            p_std = p_norm / torch.sqrt(cnt_b.squeeze(-1))
            mse_aux = (((pc / (p_std.unsqueeze(-1) + 1e-5)) - yb) ** 2 * mb).sum(dim=1) / cnt_b.squeeze(-1)
            loss = (-cos_ic + 0.05 * mse_aux).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t).numpy()
        val_ic = _mean_date_ic(val_pred, y_val_np, d_val_np)
        if val_ic > best_val_ic:
            best_val_ic = val_ic
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        preds = model(torch.from_numpy(X_te.astype(np.float32))).numpy()
    return preds.astype(np.float32)
