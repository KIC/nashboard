"""Walk-forward truncated-BPTT training & continuous-filter inference engines."""

from __future__ import annotations

import copy
import math
import numpy as np
import torch

from .data import compute_flip_labels, compute_multi_dispersion_targets, compute_single_targets
from .features import apply_scaler, fit_causal_scaler
from .kalman import (
    fit_em_multi_params,
    fit_em_single_ratios,
    numpy_reference_single_kf,
    run_multivariate_kf,
    run_single_asset_kf,
)
from .losses import multivariate_loss, single_asset_loss
from .models import MultivariateNet, SingleAssetNet


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_expanding_folds(
    n_dates: int,
    start_idx: int,
    val_bars: int,
    test_bars: int,
    h: int,
) -> list[dict[str, int]]:
    """Build strictly purged expanding-window folds (purge gap >= h + 2 bars, Rule R4).

    Layout for each fold:
        train: [0, train_end)
        purge: [train_end, val_start)         gap >= h + 2
        val:   [val_start, val_end)
        purge: [val_end, test_start)          gap >= h + 2
        test:  [test_start, test_end)
    """
    purge = h + 2
    folds = []
    test_start = start_idx
    while test_start < n_dates - 1:
        test_end = min(test_start + test_bars, n_dates)
        val_end = test_start - purge
        val_start = val_end - val_bars
        train_end = val_start - purge
        if train_end >= 256:
            folds.append(
                {
                    "train_start": 0,
                    "train_end": int(train_end),
                    "val_start": int(val_start),
                    "val_end": int(val_end),
                    "test_start": int(test_start),
                    "test_end": int(test_end),
                }
            )
        test_start += test_bars
    return folds


class SingleAssetStockCache:
    """Precomputed per-stock causal arrays (fast slicing for cross-stock BPTT training)."""

    def __init__(
        self,
        symbol: str,
        y: np.ndarray,
        r: np.ndarray,
        feats: np.ndarray,
        ewma_var20: np.ndarray,
        targets_by_h: dict[int, dict[str, np.ndarray]],
        flip_by_h: dict[int, np.ndarray],
        valid_price_mask: np.ndarray,
    ) -> None:
        self.symbol = symbol
        self.y = y
        self.r = r
        self.feats = feats
        self.ewma_var20 = ewma_var20
        self.targets_by_h = targets_by_h
        self.flip_by_h = flip_by_h
        self.valid_price_mask = valid_price_mask


def _collect_single_windows(
    stocks: list[SingleAssetStockCache],
    start: int,
    end: int,
    win_len: int,
    stride: int,
    h: int,
) -> list[tuple[int, int]]:
    """List (stock_idx, t_start) windows strictly inside [start, end) with valid targets."""
    wins: list[tuple[int, int]] = []
    # Only include windows where the entire target horizon fits before `end`!
    max_t = end - h
    for s_idx, st in enumerate(stocks):
        t_first = start
        while t_first + win_len <= max_t:
            t_last = t_first + win_len
            # Require contiguous valid prices & enough valid target bars in post-burn-in
            if np.all(st.valid_price_mask[t_first:t_last]):
                val_cnt = int(np.sum(st.targets_by_h[h]["valid"][t_first + 32 : t_last]))
                if val_cnt >= 32:
                    wins.append((s_idx, t_first))
            t_first += stride
    return wins


def _assemble_single_batch(
    stocks: list[SingleAssetStockCache],
    batch_keys: list[tuple[int, int]],
    win_len: int,
    h: int,
    scaler_mean: np.ndarray,
    scaler_std: np.ndarray,
    em_ratios: tuple[float, float, float],
    train_end: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    B = len(batch_keys)
    D = stocks[0].feats.shape[1]
    y_b = np.empty((B, win_len), dtype=np.float64)
    f_b = np.empty((B, win_len, D), dtype=np.float64)
    v_b = np.empty((B, win_len), dtype=np.float64)
    rv_b = np.empty((B, win_len), dtype=np.float64)
    zf_b = np.empty((B, win_len), dtype=np.float64)
    fl_b = np.empty((B, win_len), dtype=np.float64)
    mk_b = np.empty((B, win_len), dtype=bool)
    Q0_b = np.zeros((B, 2, 2), dtype=np.float64)
    R0_b = np.empty((B,), dtype=np.float64)
    vr_b = np.empty((B,), dtype=np.float64)

    ql_r, qs_r, r_r = em_ratios
    for i, (s_idx, t0) in enumerate(batch_keys):
        t1 = t0 + win_len
        st = stocks[s_idx]
        y_slice = st.y[t0:t1]
        y_b[i] = y_slice - y_slice[0]
        f_b[i] = apply_scaler(st.feats[t0:t1], scaler_mean, scaler_std)
        v_b[i] = np.maximum(st.ewma_var20[t0:t1], 1e-10)
        tgt = st.targets_by_h[h]
        rv_b[i] = np.nan_to_num(tgt["rv_fwd"][t0:t1], nan=1e-4)
        zf_b[i] = np.nan_to_num(tgt["z_fwd"][t0:t1], nan=0.0)
        fl_b[i] = st.flip_by_h[h][t0:t1]
        # Mask out any t where target horizon exceeds the split boundary (t + h >= train_end for train!)
        m_i = tgt["valid"][t0:t1].copy()
        m_i[t0 + np.arange(win_len) + h >= max(train_end, t1 + h)] = False
        mk_b[i] = m_i
        # Causal baseline return variance from the window's first 60 bars or pre-window history (fallback to window var)
        r_hist = st.r[max(0, t0 - 252) : t0]
        r_hist = r_hist[np.isfinite(r_hist)]
        if len(r_hist) < 30:
            r_hist = st.r[t0 : t0 + 60]
            r_hist = r_hist[np.isfinite(r_hist)]
        var_i = max(float(np.var(r_hist)) if len(r_hist) > 10 else 2e-4, 1e-7)
        vr_b[i] = var_i
        Q0_b[i, 0, 0] = max(var_i * ql_r, 1e-9)
        Q0_b[i, 1, 1] = max(var_i * qs_r, 1e-11)
        R0_b[i] = max(var_i * r_r, 1e-9)

    return {
        "y": torch.tensor(y_b, dtype=torch.float64, device=device),
        "feats": torch.tensor(f_b, dtype=torch.float64, device=device),
        "ewma_var": torch.tensor(v_b, dtype=torch.float64, device=device),
        "rv_fwd": torch.tensor(rv_b, dtype=torch.float64, device=device),
        "z_fwd": torch.tensor(zf_b, dtype=torch.float64, device=device),
        "flip_label": torch.tensor(fl_b, dtype=torch.float64, device=device),
        "valid_mask": torch.tensor(mk_b, dtype=torch.bool, device=device),
        "Q0": torch.tensor(Q0_b, dtype=torch.float64, device=device),
        "R0": torch.tensor(R0_b, dtype=torch.float64, device=device),
        "var_r": torch.tensor(vr_b, dtype=torch.float64, device=device),
    }


def train_single_asset_fold(
    stocks: list[SingleAssetStockCache],
    fold: dict[str, int],
    h: int,
    L: int,
    loss_weights: dict[str, float],
    cfg_train: dict,
    seed: int = 42,
    device: torch.device | None = None,
    freeze_scales: bool = False,
    em_ratios: tuple[float, float, float] | None = None,
    scaler_pair: tuple[np.ndarray, np.ndarray] | None = None,
    early_stop_metric: str = "qlike",
) -> dict:
    """Train SingleAssetNet on pooled S&P 500 stock windows for one purged walk-forward fold."""
    set_seed(seed)
    if device is None:
        device = torch.device("cpu")

    win_len = int(cfg_train["window_len"])
    burn_in = int(cfg_train["burn_in"])
    stride = int(cfg_train["stride"])
    batch_size = int(cfg_train["batch_size_single"])
    batches_per_epoch = int(cfg_train["batches_per_epoch_single"])
    max_epochs = int(cfg_train["max_epochs"])
    patience = int(cfg_train["patience"])
    lr = float(cfg_train["lr"])
    wd = float(cfg_train["weight_decay"])
    grad_clip = float(cfg_train["grad_clip"])

    tr_s, tr_e = fold["train_start"], fold["train_end"]
    va_s, va_e = fold["val_start"], fold["val_end"]

    # Fit causal feature scaler on train slice only
    if scaler_pair is None:
        sample_chunks = []
        rng_sc = np.random.default_rng(seed)
        idxs = rng_sc.choice(len(stocks), size=min(80, len(stocks)), replace=False)
        for s_idx in idxs:
            st = stocks[s_idx]
            ok = st.valid_price_mask[tr_s:tr_e]
            if int(np.sum(ok)) > 30:
                sample_chunks.append(st.feats[tr_s:tr_e][ok])
        x_sc = np.vstack(sample_chunks)
        scaler_mean, scaler_std = fit_causal_scaler(x_sc)
    else:
        scaler_mean, scaler_std = scaler_pair

    # Fit causal dimensionless EM ratios on train slice only
    if em_ratios is None:
        rng_em = np.random.default_rng(seed + 100)
        y_em = []
        for s_idx in rng_em.permutation(len(stocks)):
            st = stocks[s_idx]
            ys = st.y[tr_s:tr_e]
            if np.all(np.isfinite(ys[-400:])) and len(ys) >= 400:
                y_em.append(ys[-400:])
            if len(y_em) >= 30:
                break
        em_ratios = fit_em_single_ratios(y_em, max_iter=35)

    train_wins = _collect_single_windows(stocks, tr_s, tr_e, win_len, stride, h)
    # For validation, allow slightly denser stride so val QLIKE is low-variance
    val_wins = _collect_single_windows(stocks, max(0, va_s - burn_in), va_e, min(win_len, max(va_e - va_s, 128)), 64, h)
    if len(val_wins) > 256:
        rng_v = np.random.default_rng(seed)
        sel = rng_v.choice(len(val_wins), size=256, replace=False)
        val_wins = [val_wins[i] for i in sel]

    in_dim = stocks[0].feats.shape[1] + 4
    net = SingleAssetNet(in_dim=in_dim, hid_dim=32).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)

    rng = np.random.default_rng(seed)
    best_val = float("inf")
    best_state = copy.deepcopy(net.state_dict())
    no_imp = 0
    history = []

    val_batches = []
    if val_wins:
        v_win_len = min(win_len, max(va_e - va_s, 128))
        for b0 in range(0, len(val_wins), 128):
            val_batches.append(
                _assemble_single_batch(
                    stocks, val_wins[b0 : b0 + 128], v_win_len, h, scaler_mean, scaler_std, em_ratios, va_e, device
                )
            )

    def _eval_val() -> float:
        if not val_batches:
            return 0.0
        net.eval()
        tot_loss = 0.0
        tot_n = 0
        with torch.no_grad():
            for vb in val_batches:
                out = run_single_asset_kf(
                    vb["y"], vb["feats"], vb["ewma_var"], vb["Q0"], vb["R0"], net,
                    L=L, h=h, freeze_scales=freeze_scales,
                )
                l_val, parts = single_asset_loss(
                    out, vb["rv_fwd"], vb["z_fwd"], vb["flip_label"], vb["var_r"], vb["valid_mask"],
                    loss_weights, burn_in=burn_in,
                )
                bs = vb["y"].shape[0]
                score = parts["var"] if early_stop_metric == "qlike" and loss_weights.get("w_var", 0.0) > 0 else parts["total"]
                tot_loss += score * bs
                tot_n += bs
        return tot_loss / max(tot_n, 1)

    # Record epoch 0 baseline (exact EM-KF!)
    val0 = _eval_val()
    best_val = val0
    history.append({"epoch": 0, "val": val0, "train": val0})

    for epoch in range(1, max_epochs + 1):
        net.train()
        ep_loss = 0.0
        n_b = min(batches_per_epoch, max(1, len(train_wins) // batch_size))
        for _ in range(n_b):
            sel = rng.choice(len(train_wins), size=min(batch_size, len(train_wins)), replace=False)
            bkeys = [train_wins[i] for i in sel]
            tb = _assemble_single_batch(
                stocks, bkeys, win_len, h, scaler_mean, scaler_std, em_ratios, tr_e, device
            )
            opt.zero_grad(set_to_none=True)
            out = run_single_asset_kf(
                tb["y"], tb["feats"], tb["ewma_var"], tb["Q0"], tb["R0"], net,
                L=L, h=h, freeze_scales=freeze_scales,
            )
            loss, _ = single_asset_loss(
                out, tb["rv_fwd"], tb["z_fwd"], tb["flip_label"], tb["var_r"], tb["valid_mask"],
                loss_weights, burn_in=burn_in,
            )
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
                opt.step()
                ep_loss += float(loss.detach())

        val_sc = _eval_val()
        history.append({"epoch": epoch, "val": val_sc, "train": ep_loss / max(n_b, 1)})
        if val_sc < best_val - 1e-5:
            best_val = val_sc
            best_state = copy.deepcopy(net.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    net.load_state_dict(best_state)
    net.eval()
    return {
        "net": net,
        "scaler_mean": scaler_mean,
        "scaler_std": scaler_std,
        "em_ratios": em_ratios,
        "best_val": float(best_val),
        "best_epoch": int(min(history, key=lambda d: d["val"])["epoch"]),
        "history": history,
    }


def predict_single_asset_series(
    net: SingleAssetNet | None,
    y: np.ndarray,
    r: np.ndarray,
    feats: np.ndarray,
    ewma_var20: np.ndarray,
    scaler_mean: np.ndarray,
    scaler_std: np.ndarray,
    em_ratios: tuple[float, float, float],
    test_start: int,
    test_end: int,
    L: int,
    h: int,
    burn_in_hist: int = 252,
    freeze_scales: bool = False,
    device: torch.device | None = None,
) -> dict[str, np.ndarray]:
    """Run continuous forward inference from causal burn-in through [test_start, test_end)."""
    if device is None:
        device = torch.device("cpu")
    s0 = max(0, test_start - burn_in_hist)
    # Find first finite price in [s0, test_start) so we anchor cleanly
    seg_y = y[s0:test_end]
    if not np.all(np.isfinite(seg_y)):
        # Use strictly forward-filled log-price only for missing gaps if any occur
        fin = np.where(np.isfinite(seg_y))[0]
        if len(fin) < 20:
            n_out = test_end - test_start
            return {k: np.full(n_out, np.nan) for k in ("nu", "S", "level", "slope", "trend_z", "s2_hat", "z_hat", "tp_logit")}
        s0 = s0 + int(fin[0])
        if s0 >= test_start:
            n_out = test_end - test_start
            return {k: np.full(n_out, np.nan) for k in ("nu", "S", "level", "slope", "trend_z", "s2_hat", "z_hat", "tp_logit")}
        seg_y = pd_ffill_np(y[s0:test_end])

    # Baseline return variance computed strictly from history <= test_start
    r_hist = r[max(0, test_start - 504) : test_start]
    r_hist = r_hist[np.isfinite(r_hist)]
    var0 = max(float(np.var(r_hist)) if len(r_hist) > 20 else 2e-4, 1e-7)
    ql_r, qs_r, r_r = em_ratios
    Q0 = torch.tensor([[[max(var0 * ql_r, 1e-9), 0.0], [0.0, max(var0 * qs_r, 1e-11)]]], dtype=torch.float64, device=device)
    R0 = torch.tensor([max(var0 * r_r, 1e-9)], dtype=torch.float64, device=device)

    y_rel = seg_y - seg_y[0]
    f_sc = apply_scaler(feats[s0:test_end], scaler_mean, scaler_std)
    v_seg = np.maximum(np.nan_to_num(ewma_var20[s0:test_end], nan=var0), 1e-10)

    with torch.no_grad():
        out = run_single_asset_kf(
            torch.tensor(y_rel[None, :], dtype=torch.float64, device=device),
            torch.tensor(f_sc[None, :, :], dtype=torch.float64, device=device),
            torch.tensor(v_seg[None, :], dtype=torch.float64, device=device),
            Q0, R0, net, L=L, h=h, freeze_scales=freeze_scales,
        )
    off = test_start - s0
    return {
        "nu": out["nu"][0, off:].cpu().numpy(),
        "S": out["S"][0, off:].cpu().numpy(),
        "level": (out["level"][0, off:].cpu().numpy() + seg_y[0]),
        "slope": out["slope"][0, off:].cpu().numpy(),
        "trend_z": out["trend_z"][0, off:].cpu().numpy(),
        "s2_hat": np.exp(np.clip(out["logvar"][0, off:].cpu().numpy(), -25.0, 5.0)),
        "z_hat": out["z_hat"][0, off:].cpu().numpy(),
        "tp_logit": out["tp_logit"][0, off:].cpu().numpy(),
    }


def pd_ffill_np(arr: np.ndarray) -> np.ndarray:
    out = arr.copy()
    last = out[0]
    for i in range(1, len(out)):
        if np.isfinite(out[i]):
            last = out[i]
        else:
            out[i] = last
    return out


# ---------- Multivariate Training & Inference ----------


def _build_multi_targets_for_slice(
    r_mat: np.ndarray,
    lam_seq: np.ndarray,
    ewma_var_f: np.ndarray,
    h: int,
) -> dict[str, np.ndarray]:
    """Compute strictly future multivariate targets aligned at each index t."""
    T, N = r_mat.shape
    K = lam_seq.shape[2]
    r_stack = np.zeros((T, h, N), dtype=np.float64)
    disp_d = compute_multi_dispersion_targets(r_mat, h)
    disp_fwd = np.nan_to_num(disp_d["disp_fwd"], nan=0.01)
    zf_fwd = np.zeros((T, K), dtype=np.float64)
    valid = np.zeros(T, dtype=bool)
    rc = np.nan_to_num(r_mat, nan=0.0)
    for t in range(T - h):
        win = r_mat[t + 1 : t + h + 1]
        if not np.all(np.isfinite(win)):
            continue
        r_stack[t] = win
        # Cumulative factor return over t+1..t+h using Lam_t fixed at t (strictly causal basis!)
        cum_r = np.sum(rc[t + 1 : t + h + 1], axis=0)
        f_cum = lam_seq[t].T @ cum_r
        denom = np.sqrt(h * np.maximum(ewma_var_f[t], 1e-10))
        zf_fwd[t] = np.clip(f_cum / denom, -5.0, 5.0)
        valid[t] = True
    return {"r_fwd_stack": r_stack, "disp_fwd": disp_fwd, "zf_fwd": zf_fwd, "valid": valid}


def train_multivariate_fold(
    Y: np.ndarray,
    r_mat: np.ndarray,
    mf: dict[str, np.ndarray],
    fold: dict[str, int],
    h: int,
    L: int,
    loss_weights: dict[str, float],
    cfg_train: dict,
    w_list_np: np.ndarray | None = None,
    seed: int = 42,
    device: torch.device | None = None,
    freeze_scales: bool = False,
    em_params: dict[str, np.ndarray] | None = None,
    early_stop_metric: str = "pv",
    use_vol_rescaled_cov: bool = False,
) -> dict:
    """Train MultivariateNet on 11 GICS sector indices for one purged walk-forward fold."""
    set_seed(seed)
    if device is None:
        device = torch.device("cpu")

    win_len = int(cfg_train["window_len"])
    burn_in = int(cfg_train["burn_in"])
    stride = int(cfg_train["stride"])
    batch_size = int(cfg_train["batch_size_multi"])
    max_epochs = int(cfg_train["max_epochs"])
    patience = int(cfg_train["patience"])
    lr = float(cfg_train["lr"])
    wd = float(cfg_train["weight_decay"])
    grad_clip = float(cfg_train["grad_clip"])

    tr_s, tr_e = fold["train_start"], fold["train_end"]
    va_s, va_e = fold["val_start"], fold["val_end"]
    N = Y.shape[1]
    K = mf["lam_seq"].shape[2]

    # Causal warm-up start (skip initial 126 bars before rolling PCA stabilizes if possible)
    pca_warm = min(126, tr_e // 4)
    sc_mean, sc_std = fit_causal_scaler(mf["pooled_feats"][pca_warm:tr_e])
    feats_sc = apply_scaler(mf["pooled_feats"], sc_mean, sc_std)

    if em_params is None:
        em_params = fit_em_multi_params(
            Y[pca_warm:tr_e], r_mat[pca_warm:tr_e], mf["lam_seq"][pca_warm:tr_e], mf["refresh_mask"][pca_warm:tr_e], max_iter=30
        )

    tgt = _build_multi_targets_for_slice(r_mat, mf["lam_seq"], mf["ewma_var_factors"], h=h)
    var_f_train = np.maximum(np.var(mf["f_ret"][pca_warm:tr_e], axis=0), 1e-8)

    # Collect training windows strictly inside [pca_warm, tr_e - h)
    tr_starts = list(range(pca_warm, max(pca_warm + 1, tr_e - h - win_len + 1), max(stride // 2, 16)))
    if not tr_starts:
        tr_starts = [max(0, tr_e - h - win_len)]

    evf_key = "ewma_var_f_corr" if use_vol_rescaled_cov else "ewma_var_factors"
    ivb_key = "idio_var_corr" if use_vol_rescaled_cov else "idio_var_base"

    def _pack(starts: list[int], wl: int, limit_end: int) -> dict[str, torch.Tensor]:
        B = len(starts)
        Yb = np.empty((B, wl, N), dtype=np.float64)
        fb = np.empty((B, wl, feats_sc.shape[1]), dtype=np.float64)
        lb = np.empty((B, wl, N, K), dtype=np.float64)
        rmb = np.empty((B, wl), dtype=bool)
        evfb = np.empty((B, wl, K), dtype=np.float64)
        ivb = np.empty((B, wl, N), dtype=np.float64)
        avb = np.empty((B, wl, N), dtype=np.float64) if use_vol_rescaled_cov else None
        rsb = np.empty((B, wl, h, N), dtype=np.float64)
        db = np.empty((B, wl), dtype=np.float64)
        zfb = np.empty((B, wl, K), dtype=np.float64)
        mkb = np.empty((B, wl), dtype=bool)
        for i, s0 in enumerate(starts):
            s1 = s0 + wl
            Yb[i] = Y[s0:s1] - Y[s0 : s0 + 1]
            fb[i] = feats_sc[s0:s1]
            lb[i] = mf["lam_seq"][s0:s1]
            rm_i = mf["refresh_mask"][s0:s1].copy()
            rm_i[0] = False
            rmb[i] = rm_i
            evfb[i] = mf[evf_key][s0:s1]
            ivb[i] = mf[ivb_key][s0:s1]
            if avb is not None:
                avb[i] = mf["asset_vol_base"][s0:s1]
            rsb[i] = tgt["r_fwd_stack"][s0:s1]
            db[i] = tgt["disp_fwd"][s0:s1]
            zfb[i] = tgt["zf_fwd"][s0:s1]
            m_i = tgt["valid"][s0:s1].copy()
            m_i[s0 + np.arange(wl) + h >= limit_end] = False
            mkb[i] = m_i
        out_p = {
            "Y": torch.tensor(Yb, dtype=torch.float64, device=device),
            "feats": torch.tensor(fb, dtype=torch.float64, device=device),
            "lam": torch.tensor(lb, dtype=torch.float64, device=device),
            "rm": torch.tensor(rmb, dtype=torch.bool, device=device),
            "evf": torch.tensor(evfb, dtype=torch.float64, device=device),
            "ivb": torch.tensor(ivb, dtype=torch.float64, device=device),
            "avb": torch.tensor(avb, dtype=torch.float64, device=device) if avb is not None else None,
            "r_stack": torch.tensor(rsb, dtype=torch.float64, device=device),
            "disp_fwd": torch.tensor(db, dtype=torch.float64, device=device),
            "zf_fwd": torch.tensor(zfb, dtype=torch.float64, device=device),
            "valid": torch.tensor(mkb, dtype=torch.bool, device=device),
            "var_f": torch.tensor(np.tile(var_f_train, (B, 1)), dtype=torch.float64, device=device),
        }
        return out_p

    q_lvl0 = torch.tensor(em_params["q_lvl0"], dtype=torch.float64, device=device)
    q_slp0 = torch.tensor(em_params["q_slp0"], dtype=torch.float64, device=device)
    Q_s0 = torch.tensor(em_params["Q_s0"], dtype=torch.float64, device=device)
    R0 = torch.tensor(em_params["R0"], dtype=torch.float64, device=device)
    Phi = torch.tensor(em_params["Phi"], dtype=torch.float64, device=device)
    w_list_t = torch.tensor(w_list_np, dtype=torch.float64, device=device) if w_list_np is not None else None

    val_s0 = max(0, va_s - burn_in)
    val_wl = va_e - val_s0
    val_batch = _pack([val_s0], val_wl, va_e)

    in_dim = feats_sc.shape[1] + 2 * K + 2
    net = MultivariateNet(in_dim=in_dim, k_factors=K, hid_dim=64).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)

    eval_rng = torch.Generator(device=device)
    eval_rng.manual_seed(999)
    train_rng = torch.Generator(device=device)
    train_rng.manual_seed(seed)

    def _eval_val() -> float:
        net.eval()
        eval_rng.manual_seed(999)
        with torch.no_grad():
            out = run_multivariate_kf(
                val_batch["Y"], val_batch["feats"], val_batch["lam"], val_batch["rm"],
                val_batch["evf"], val_batch["ivb"], q_lvl0, q_slp0, Q_s0, R0, Phi,
                net, L=L, freeze_scales=freeze_scales, asset_vol_base=val_batch["avb"],
            )
            _, parts = multivariate_loss(
                out, val_batch["r_stack"], val_batch["disp_fwd"], val_batch["zf_fwd"],
                val_batch["var_f"], val_batch["valid"], loss_weights, h=h, burn_in=burn_in,
                w_list=w_list_t, rng=eval_rng,
            )
        if early_stop_metric == "pv" and loss_weights.get("w_pv", 0.0) > 0:
            return parts["pv"]
        return parts["total"]

    best_val = _eval_val()
    best_state = copy.deepcopy(net.state_dict())
    no_imp = 0
    best_epoch = 0
    rng_np = np.random.default_rng(seed)

    for epoch in range(1, max_epochs + 1):
        net.train()
        order = rng_np.permutation(tr_starts)
        for b0 in range(0, len(order), batch_size):
            b_starts = order[b0 : b0 + batch_size].tolist()
            tb = _pack(b_starts, win_len, tr_e)
            opt.zero_grad(set_to_none=True)
            out = run_multivariate_kf(
                tb["Y"], tb["feats"], tb["lam"], tb["rm"],
                tb["evf"], tb["ivb"], q_lvl0, q_slp0, Q_s0, R0, Phi,
                net, L=L, freeze_scales=freeze_scales, asset_vol_base=tb["avb"],
            )
            loss, _ = multivariate_loss(
                out, tb["r_stack"], tb["disp_fwd"], tb["zf_fwd"],
                tb["var_f"], tb["valid"], loss_weights, h=h, burn_in=burn_in,
                w_list=w_list_t, rng=train_rng,
            )
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
                opt.step()

        v_sc = _eval_val()
        if v_sc < best_val - 1e-5:
            best_val = v_sc
            best_state = copy.deepcopy(net.state_dict())
            best_epoch = epoch
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    net.load_state_dict(best_state)
    net.eval()
    return {
        "net": net,
        "scaler_mean": sc_mean,
        "scaler_std": sc_std,
        "em_params": em_params,
        "best_val": float(best_val),
        "best_epoch": best_epoch,
    }


def predict_multivariate_slice(
    net: MultivariateNet | None,
    Y: np.ndarray,
    mf: dict[str, np.ndarray],
    sc_mean: np.ndarray,
    sc_std: np.ndarray,
    em_params: dict[str, np.ndarray],
    test_start: int,
    test_end: int,
    L: int,
    burn_in_hist: int = 252,
    freeze_scales: bool = False,
    device: torch.device | None = None,
    use_vol_rescaled_cov: bool = False,
) -> dict[str, np.ndarray]:
    """Run continuous forward inference for multivariate KF from causal burn-in."""
    if device is None:
        device = torch.device("cpu")
    s0 = max(0, test_start - burn_in_hist)
    Y_rel = Y[s0:test_end] - Y[s0 : s0 + 1]
    feats_sc = apply_scaler(mf["pooled_feats"][s0:test_end], sc_mean, sc_std)
    rm = mf["refresh_mask"][s0:test_end].copy()
    rm[0] = False
    evf_key = "ewma_var_f_corr" if use_vol_rescaled_cov else "ewma_var_factors"
    ivb_key = "idio_var_corr" if use_vol_rescaled_cov else "idio_var_base"
    avb_t = (
        torch.tensor(mf["asset_vol_base"][s0:test_end][None, :, :], dtype=torch.float64, device=device)
        if use_vol_rescaled_cov
        else None
    )

    with torch.no_grad():
        out = run_multivariate_kf(
            torch.tensor(Y_rel[None, :, :], dtype=torch.float64, device=device),
            torch.tensor(feats_sc[None, :, :], dtype=torch.float64, device=device),
            torch.tensor(mf["lam_seq"][s0:test_end][None, :, :, :], dtype=torch.float64, device=device),
            torch.tensor(rm[None, :], dtype=torch.bool, device=device),
            torch.tensor(mf[evf_key][s0:test_end][None, :, :], dtype=torch.float64, device=device),
            torch.tensor(mf[ivb_key][s0:test_end][None, :, :], dtype=torch.float64, device=device),
            torch.tensor(em_params["q_lvl0"], dtype=torch.float64, device=device),
            torch.tensor(em_params["q_slp0"], dtype=torch.float64, device=device),
            torch.tensor(em_params["Q_s0"], dtype=torch.float64, device=device),
            torch.tensor(em_params["R0"], dtype=torch.float64, device=device),
            torch.tensor(em_params["Phi"], dtype=torch.float64, device=device),
            net,
            L=L,
            freeze_scales=freeze_scales,
            asset_vol_base=avb_t,
        )
    off = test_start - s0
    return {
        "nu": out["nu"][0, off:].cpu().numpy(),
        "S": out["S"][0, off:].cpu().numpy(),
        "Sigma_hat": out["Sigma_hat"][0, off:].cpu().numpy(),
        "disp_hat": out["disp_hat"][0, off:].cpu().numpy(),
        "z_hat": out["z_hat"][0, off:].cpu().numpy(),
        "trend_z": out["trend_z"][0, off:].cpu().numpy(),
        "mu": out["mu"][0, off:].cpu().numpy(),
        "slope": out["slope"][0, off:].cpu().numpy(),
        "spread": out["spread"][0, off:].cpu().numpy(),
        "lam": mf["lam_seq"][test_start:test_end],
    }
