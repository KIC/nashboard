"""Pure-NumPy runtime inference engine for the Stage 13 Model Portfolio.

Zero PyTorch, zero SciPy, zero scikit-learn dependencies at runtime.
Executes the quarterly frozen weights exported to `backend/app/assets/model_portfolio_weights.npz`
matching `retrain_production.py` + `stage6_arch_shootout.py` + `stage10_stagflation_sleeves.py`
to floating-point precision.
"""

from __future__ import annotations

import itertools
import json
import math
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_WEIGHTS_PATH = (
    Path(__file__).resolve().parent.parent / "assets" / "model_portfolio_weights.npz"
)

_WEIGHTS_LOCK = threading.Lock()
_WEIGHTS_CACHE: dict[Path, tuple[int, dict[str, Any]]] = {}


def load_model_weights(weights_path: Path = DEFAULT_WEIGHTS_PATH) -> dict[str, Any]:
    """Load frozen quarterly Stage 13 weights from `.npz`, cached by mtime_ns."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Model portfolio weights not found at {weights_path}")
    mtime_ns = weights_path.stat().st_mtime_ns
    with _WEIGHTS_LOCK:
        cached = _WEIGHTS_CACHE.get(weights_path)
        if cached is not None and cached[0] == mtime_ns:
            return cached[1]
    with np.load(weights_path, allow_pickle=False) as npz:
        meta = json.loads(str(npz["meta_json"].item()))
        arrays = {k: np.asarray(npz[k]) for k in npz.files if k != "meta_json"}
    pack = {"meta": meta, "arrays": arrays}
    with _WEIGHTS_LOCK:
        _WEIGHTS_CACHE[weights_path] = (mtime_ns, pack)
    return pack


def clear_weights_cache() -> None:
    """Clear the cached `.npz` weights."""
    with _WEIGHTS_LOCK:
        _WEIGHTS_CACHE.clear()


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _softplus(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return np.log1p(np.exp(-np.abs(xc))) + np.maximum(xc, 0.0)


def _softmax(x: np.ndarray) -> np.ndarray:
    xm = x - np.max(x)
    ex = np.exp(np.clip(xm, -40.0, 40.0))
    return ex / np.sum(ex)


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mu) ** 2, axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * weight + bias


def _standardize_row(x_row: np.ndarray, keep: np.ndarray, mu: np.ndarray, sd: np.ndarray, clip: float = 4.0) -> np.ndarray:
    xk = x_row[keep]
    z = np.where(np.isfinite(xk), (xk - mu) / sd, 0.0)
    return np.clip(z, -clip, clip)


def predict_linear_ensemble(
    x_row: np.ndarray,
    prefix: str,
    arrays: dict[str, np.ndarray],
    models: list[dict[str, Any]],
) -> float:
    """Evaluate a weighted linear ensemble (Ridge / ElasticNet / PLS)."""
    keep = arrays[f"{prefix}_keep"].astype(bool)
    mu = arrays[f"{prefix}_mu"].astype(np.float64)
    sd = arrays[f"{prefix}_sd"].astype(np.float64)
    z = _standardize_row(x_row.astype(np.float64), keep, mu, sd, clip=4.0)
    total = 0.0
    for m in models:
        name = m["name"]
        wt = float(m["weight"])
        coef = arrays[f"{prefix}_{name}_coef"].astype(np.float64)
        intercept = float(arrays[f"{prefix}_{name}_intercept"].item())
        total += wt * (float(z @ coef) + intercept)
    return total


def predict_soft_moe(
    x_row: np.ndarray,
    r_row: np.ndarray,
    asset: str,
    arrays: dict[str, np.ndarray],
    n_seeds: int,
    n_experts: int,
) -> float:
    """Evaluate the 3-seed hierarchical linear Soft-MoE for a single asset."""
    rmu = arrays["moe_rmu"].astype(np.float64)
    rsd = arrays["moe_rsd"].astype(np.float64)
    rz = np.clip(np.where(np.isfinite(r_row), (r_row - rmu) / rsd, 0.0), -3.5, 3.5)

    keep = arrays[f"moe_{asset}_keep"].astype(bool)
    mu = arrays[f"moe_{asset}_mu"].astype(np.float64)
    sd = arrays[f"moe_{asset}_sd"].astype(np.float64)
    z = _standardize_row(x_row.astype(np.float64), keep, mu, sd, clip=4.0)

    preds: list[float] = []
    for si in range(n_seeds):
        p = f"moe_{asset}_s{si}"
        base_w = arrays[f"{p}_base_w"].astype(np.float64)
        base_b = float(arrays[f"{p}_base_b"].item())
        exp_w = arrays[f"{p}_exp_w"].astype(np.float64)  # (n_experts, in_dim)
        rtr_w = arrays[f"{p}_router_w"].astype(np.float64)  # (n_experts, r_dim)
        rtr_b = arrays[f"{p}_router_b"].astype(np.float64)  # (n_experts,)

        base_out = float(z @ base_w) + base_b
        g = _softmax(rtr_w @ rz + rtr_b)
        exp_outs = exp_w @ z
        preds.append(base_out + float(np.sum(g * exp_outs)))
    return float(np.mean(preds))


def predict_mamba_lite_dsv(
    x_seq: np.ndarray,
    arrays: dict[str, np.ndarray],
    n_seeds: int,
) -> np.ndarray:
    """Evaluate 3-seed Mamba-Lite selective diagonal SSM -> annualized [SPY, GLD, TLT] DSV."""
    mu = arrays["ssm_mu"].astype(np.float64)
    sd = arrays["ssm_sd"].astype(np.float64)
    ym = arrays["ssm_ym"].astype(np.float64)
    ys = arrays["ssm_ys"].astype(np.float64)

    z_seq = np.clip(np.where(np.isfinite(x_seq), (x_seq - mu) / sd, 0.0), -4.0, 4.0)
    seq_len = z_seq.shape[0]

    preds: list[np.ndarray] = []
    for si in range(n_seeds):
        p = f"ssm_s{si}"
        stem_w = arrays[f"{p}_stem_w"].astype(np.float64)
        stem_b = arrays[f"{p}_stem_b"].astype(np.float64)
        norm_w = arrays[f"{p}_norm_w"].astype(np.float64)
        norm_b = arrays[f"{p}_norm_b"].astype(np.float64)
        in_w = arrays[f"{p}_in_proj_w"].astype(np.float64)
        in_b = arrays[f"{p}_in_proj_b"].astype(np.float64)
        dt_w = arrays[f"{p}_dt_proj_w"].astype(np.float64)
        dt_b = arrays[f"{p}_dt_proj_b"].astype(np.float64)
        b_w = arrays[f"{p}_b_proj_w"].astype(np.float64)
        b_b = arrays[f"{p}_b_proj_b"].astype(np.float64)
        c_w = arrays[f"{p}_c_proj_w"].astype(np.float64)
        c_b = arrays[f"{p}_c_proj_b"].astype(np.float64)
        log_A = arrays[f"{p}_log_A"].astype(np.float64)  # (D, S)
        D_vec = arrays[f"{p}_D"].astype(np.float64)      # (D,)
        out_w = arrays[f"{p}_out_proj_w"].astype(np.float64)
        out_b = arrays[f"{p}_out_proj_b"].astype(np.float64)
        head_w = arrays[f"{p}_head_w"].astype(np.float64)
        head_b = arrays[f"{p}_head_b"].astype(np.float64)

        x = _silu(z_seq @ stem_w.T + stem_b)  # (L, D)
        h_in = _layer_norm(x, norm_w, norm_b)
        uz = h_in @ in_w.T + in_b
        d_model = x.shape[1]
        u = _silu(uz[:, :d_model])
        gate = _silu(uz[:, d_model:])
        dt = _softplus(u @ dt_w.T + dt_b) * 0.25
        bt = np.tanh(u @ b_w.T + b_b)
        ct = u @ c_w.T + c_b
        A = np.exp(np.clip(log_A, -4.0, 2.0))
        d_state = A.shape[1]

        state = np.zeros((d_model, d_state), dtype=np.float64)
        ys_list = np.empty((seq_len, d_model), dtype=np.float64)
        for t in range(seq_len):
            d_t = dt[t, :, None]
            a_bar = np.exp(-d_t * A)
            b_u = (d_t * u[t, :, None]) * bt[t, None, :]
            state = a_bar * state + b_u
            ys_list[t] = np.sum(state * ct[t, None, :], axis=-1) + D_vec * u[t]
        y = ys_list * gate
        h = x + (y @ out_w.T + out_b)
        pooled = np.concatenate([h[-1], np.mean(h, axis=0)], axis=0)
        log_dsv_sc = pooled @ head_w.T + head_b
        log_dsv = log_dsv_sc * ys + ym
        preds.append(np.exp(np.clip(log_dsv, -6.0, 2.0)))

    return np.maximum(np.mean(preds, axis=0), 0.035)


def predict_xle_macro_ridge(
    x_row: np.ndarray,
    arrays: dict[str, np.ndarray],
) -> float:
    """Evaluate the XLE MacroRidge cash-only fallback model."""
    good_c = arrays["xle_good_c"].astype(bool)
    med = arrays["xle_med"].astype(np.float64)
    mu = arrays["xle_mu"].astype(np.float64)
    sd = arrays["xle_sd"].astype(np.float64)
    coef = arrays["xle_coef"].astype(np.float64)
    intercept = float(arrays["xle_intercept"].item())

    xg = x_row[good_c].astype(np.float64)
    xg = np.where(np.isfinite(xg), xg, med)
    xz = np.clip((xg - mu) / sd, -4.0, 4.0)
    return float(xz @ coef) + intercept


def infer_stage13_day(
    *,
    x_full_row: np.ndarray,
    x_ns_row: np.ndarray,
    router_row: np.ndarray,
    risk_seq: np.ndarray,
    xle_row: np.ndarray,
    ewma_dsv_row: np.ndarray,
    weights_pack: dict[str, Any],
) -> dict[str, float]:
    """Run full pure-NumPy Stage 13 inference for a single trading day."""
    meta = weights_pack["meta"]
    arrays = weights_pack["arrays"]

    # 1. Linear champion signals
    spy_lin = predict_linear_ensemble(x_full_row, "lin_spy", arrays, meta["lin_spy_models"])
    gld_lin = predict_linear_ensemble(x_ns_row, "lin_gld", arrays, meta["lin_ns_models"])
    tlt_lin = predict_linear_ensemble(x_ns_row, "lin_tlt", arrays, meta["lin_ns_models"])

    # 2. Hierarchical Soft-MoE (3 experts, 3 seeds)
    n_seeds_moe = int(meta["moe_n_seeds"])
    n_experts = int(meta["moe_n_experts"])
    spy_moe = predict_soft_moe(x_full_row, router_row, "SPY", arrays, n_seeds_moe, n_experts)
    gld_moe = predict_soft_moe(x_ns_row, router_row, "GLD", arrays, n_seeds_moe, n_experts)
    tlt_moe = predict_soft_moe(x_ns_row, router_row, "TLT", arrays, n_seeds_moe, n_experts)

    spy_score = 0.55 * spy_lin + 0.45 * spy_moe
    gld_score = 0.55 * gld_lin + 0.45 * gld_moe
    tlt_score = 0.55 * tlt_lin + 0.45 * tlt_moe

    # 3. Mamba-Lite SSM DSV blended with EWMA DSV
    ssm_raw = predict_mamba_lite_dsv(risk_seq, arrays, int(meta["ssm_n_seeds"]))
    ewma_safe = np.maximum(ewma_dsv_row.astype(np.float64), 0.035)
    dsv_blend = 0.55 * ssm_raw + 0.45 * ewma_safe

    # 4. XLE MacroRidge cash-only fallback
    xle_score = predict_xle_macro_ridge(xle_row, arrays)

    return {
        "spy_score": float(spy_score),
        "gld_score": float(gld_score),
        "tlt_score": float(tlt_score),
        "xle_score": float(xle_score),
        "spy_dsv": float(dsv_blend[0]),
        "gld_dsv": float(dsv_blend[1]),
        "tlt_dsv": float(dsv_blend[2]),
    }


def rolling_price_perm_entropy_np(
    close_prices: pd.Series,
    window: int = 50,
    order: int = 3,
) -> pd.Series:
    """Exact Bandt-Pompe rolling normalized Permutation Entropy on closing prices."""
    arr = close_prices.to_numpy(dtype=np.float64)
    n = len(arr)
    perms = list(itertools.permutations(range(order)))
    p_map = {p: i for i, p in enumerate(perms)}
    log_f = math.log(len(perms))

    pat = np.full(n, -1, dtype=int)
    for t in range(order - 1, n):
        seg = arr[t - order + 1 : t + 1]
        if np.all(np.isfinite(seg)):
            pat[t] = p_map[tuple(np.argsort(seg).tolist())]

    n_pat = window - order + 1
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(window - 1, n):
        sub = pat[t - n_pat + 1 : t + 1]
        sub = sub[sub >= 0]
        if len(sub) < n_pat // 2:
            continue
        cnt = np.bincount(sub, minlength=len(perms))
        p = cnt[cnt > 0].astype(np.float64) / float(len(sub))
        out[t] = -float(np.sum(p * np.log(p))) / log_f
    return pd.Series(out, index=close_prices.index)


def compute_downside_semivol_np(
    rets: pd.DataFrame,
    cash_ret: pd.Series,
    assets: tuple[str, ...] = ("SPY", "GLD", "TLT"),
    span_fast: int = 15,
    span_slow: int = 42,
) -> pd.DataFrame:
    """Strictly causal blended annualized downside semivolatility."""
    out = pd.DataFrame(index=rets.index, columns=list(assets), dtype=float)
    cr = cash_ret.reindex(rets.index).fillna(0.0)
    for a in assets:
        ex = rets[a].fillna(0.0) - cr
        d2 = np.minimum(ex, 0.0) ** 2
        sv_fast = np.sqrt(d2.ewm(span=span_fast, min_periods=10).mean() * 252.0)
        sv_slow = np.sqrt(d2.ewm(span=span_slow, min_periods=21).mean() * 252.0)
        out[a] = np.maximum(0.65 * sv_fast + 0.35 * sv_slow, 0.035)
    return out
