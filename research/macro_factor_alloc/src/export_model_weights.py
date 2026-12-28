"""Export frozen quarterly Stage 13 model weights to `backend/app/assets/model_portfolio_weights.npz`.

Also supports `--seed-db <nashboard.db>` to populate SQLite tables (`model_portfolio_state`,
`model_portfolio_history`, `model_portfolio_events`, `model_portfolio_daily_preds`,
`model_portfolio_feeds`, `model_portfolio_raw_series`) so the runtime backend serves 100%
from SQLite with zero `.json.gz` bundle dependency.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sqlite3
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-nashboard")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import ElasticNet, Ridge

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.db import init_db
from app.services.model_portfolio_np import infer_stage13_day, load_model_weights
from backtest import RISK_ASSETS
from models import compute_downside_semivol, compute_forward_targets
from retrain_production import NOSEAS_BLOCKS, RISK_SEQ_COLS, ROUTER_COLS
from stage6_arch_shootout import (
    HierarchicalLinearMoE,
    MambaLiteNet,
    _make_seq_windows,
    _prep_matrix,
)
from stage7_entropy_sectors_rsp import _read_tr_ret
from stage10_stagflation_sleeves import _build_candidate_signals, _read_tr_px

DATA_DIR = SRC_DIR.parents[0] / "data"
DEFAULT_WEIGHTS_OUT = BACKEND_DIR / "app" / "assets" / "model_portfolio_weights.npz"
DEFAULT_BUNDLE_PATH = BACKEND_DIR / "app" / "assets" / "model_portfolio_bundle.json.gz"
MODEL_VERSION = "stage13-rsp-pe50-trail10-hyst60-xle-pair126-cpi3acc-dsv75-v1"

SPY_LINEAR_SPECS = [
    {"name": "ridge", "weight": 0.30},
    {"name": "enet", "weight": 0.30},
    {"name": "pls", "weight": 0.25},
    {"name": "ridge_hi", "weight": 0.15},
]
NS_LINEAR_SPECS = [
    {"name": "ridge_lo", "weight": 0.25},
    {"name": "ridge", "weight": 0.25},
    {"name": "ridge_hi", "weight": 0.15},
    {"name": "enet", "weight": 0.20},
    {"name": "pls", "weight": 0.15},
]


def _fit_linear_model(name: str, Z: np.ndarray, y: np.ndarray, seed: int = 42) -> tuple[np.ndarray, float]:
    """Fit a single linear model and return (coef_1d, intercept_scalar)."""
    if name == "ridge":
        mdl = Ridge(alpha=max(250.0, 0.5 * len(y))).fit(Z, y)
    elif name == "ridge_hi":
        mdl = Ridge(alpha=max(1200.0, 2.5 * len(y))).fit(Z, y)
    elif name == "ridge_lo":
        mdl = Ridge(alpha=max(100.0, 0.2 * len(y))).fit(Z, y)
    elif name == "enet":
        mdl = ElasticNet(alpha=0.06, l1_ratio=0.5, max_iter=1500, random_state=seed).fit(Z, y)
    elif name == "pls":
        n_c = min(2, Z.shape[1])
        mdl = PLSRegression(n_components=n_c, scale=False).fit(Z, y)
    else:
        raise ValueError(f"Unknown linear model: {name}")
    coef = np.asarray(mdl.coef_, dtype=np.float64).ravel()
    intercept = float(np.asarray(mdl.intercept_, dtype=np.float64).ravel()[0])
    # PLSRegression predicts as (Z - x_mean_) @ coef_.T + intercept_ when scale=False
    if name == "pls":
        x_mean = np.asarray(mdl._x_mean, dtype=np.float64).ravel()
        intercept = intercept - float(x_mean @ coef)
    return coef, intercept


def export_weights(out_path: Path = DEFAULT_WEIGHTS_OUT) -> dict[str, Any]:
    t0 = time.time()
    torch.set_num_threads(min(4, os.cpu_count() or 2))

    ds = pd.read_pickle(DATA_DIR / "feature_dataset.pkl")
    rets: pd.DataFrame = ds["returns"]
    cash_ret: pd.Series = ds["cash_ret"]
    X_full: pd.DataFrame = ds["features"]
    bmap: dict[str, list[str]] = ds["block_map"]
    grid = rets.index
    as_of_date = grid[-1].strftime("%Y-%m-%d")

    full_cols = list(X_full.columns)
    cols_ns = [
        c
        for b in NOSEAS_BLOCKS
        for c in bmap.get(b, [])
        if c not in ("cal_season_sin", "cal_season_cos")
    ]
    router_cols = [c for c in ROUTER_COLS if c in X_full.columns]
    risk_cols = [c for c in RISK_SEQ_COLS if c in X_full.columns]

    macro_blocks = ["macro_pmi_earn", "rates_liq_credit", "commodities_fx", "vol_contango", "granger"]
    macro_cols: list[str] = []
    for bk in macro_blocks:
        macro_cols.extend(list(ds["blocks"][bk].columns))
    macro_cols = [c for c in dict.fromkeys(macro_cols) if c in X_full.columns]

    horizon = 21
    purge_days = 4
    first_live = int(np.argmax(rets[RISK_ASSETS].notna().all(axis=1).to_numpy()))
    pos = len(grid) - 1
    end_tr = pos - horizon - purge_days
    tr = np.arange(first_live, end_tr)

    _, fwd_sort, _ = compute_forward_targets(rets, cash_ret, horizon=horizon)
    y_sort_np = fwd_sort.to_numpy(dtype=np.float64)

    X_full_np = X_full[full_cols].to_numpy(dtype=np.float64)
    X_ns_np = X_full[cols_ns].to_numpy(dtype=np.float64)
    R_np = X_full[router_cols].to_numpy(dtype=np.float64)

    arrays: dict[str, np.ndarray] = {}

    def _fit_lin_pack(prefix: str, X_mat: np.ndarray, asset_idx: int, specs: list[dict[str, Any]]) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        X_tr_raw = X_mat[tr]
        valid_frac = np.mean(np.isfinite(X_tr_raw), axis=0)
        keep = valid_frac >= 0.25
        if keep.sum() < 3:
            keep = valid_frac >= 0.05
        X_k = X_tr_raw[:, keep]
        mu = np.nanmean(X_k, axis=0)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        sd = np.nanstd(X_k, axis=0)
        sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
        Z_tr = np.clip(np.where(np.isfinite(X_k), (X_k - mu) / sd, 0.0), -4.0, 4.0)
        Z_te = np.clip(np.where(np.isfinite(X_mat[pos : pos + 1, keep]), (X_mat[pos : pos + 1, keep] - mu) / sd, 0.0), -4.0, 4.0)

        yj = y_sort_np[tr, asset_idx]
        ok = np.isfinite(yj)
        Z_ok, y_ok = Z_tr[ok], yj[ok]

        arrays[f"{prefix}_keep"] = keep.astype(np.uint8)
        arrays[f"{prefix}_mu"] = mu.astype(np.float64)
        arrays[f"{prefix}_sd"] = sd.astype(np.float64)

        ref_pred = 0.0
        for spec in specs:
            name = spec["name"]
            coef, intercept = _fit_linear_model(name, Z_ok, y_ok)
            arrays[f"{prefix}_{name}_coef"] = coef.astype(np.float64)
            arrays[f"{prefix}_{name}_intercept"] = np.array([intercept], dtype=np.float64)
            ref_pred += float(spec["weight"]) * (float(Z_te[0] @ coef) + intercept)
        return ref_pred, keep, mu, sd

    print("[WEIGHTS] Fitting latest linear ensembles (SPY, GLD, TLT)...", flush=True)
    ref_lin_spy, _, _, _ = _fit_lin_pack("lin_spy", X_full_np, 0, SPY_LINEAR_SPECS)
    ref_lin_gld, _, _, _ = _fit_lin_pack("lin_gld", X_ns_np, 1, NS_LINEAR_SPECS)
    ref_lin_tlt, _, _, _ = _fit_lin_pack("lin_tlt", X_ns_np, 2, NS_LINEAR_SPECS)

    # 2. Hierarchical Linear Soft-MoE (3 experts, 3 seeds)
    print("[WEIGHTS] Fitting latest Soft-MoE (3 experts x 3 seeds)...", flush=True)
    n_experts = 3
    n_seeds_moe = 3
    tr_sub = tr[::2]
    r_tr = R_np[tr_sub]
    rmu = np.nanmean(r_tr, axis=0)
    rmu = np.where(np.isfinite(rmu), rmu, 0.0)
    rsd = np.nanstd(r_tr, axis=0)
    rsd = np.where(np.isfinite(rsd) & (rsd > 1e-8), rsd, 1.0)
    Rz_tr = np.clip(np.where(np.isfinite(r_tr), (r_tr - rmu) / rsd, 0.0), -3.5, 3.5)
    Rz_te = torch.tensor(
        np.clip(np.where(np.isfinite(R_np[pos : pos + 1]), (R_np[pos : pos + 1] - rmu) / rsd, 0.0), -3.5, 3.5),
        dtype=torch.float32,
    )
    arrays["moe_rmu"] = rmu.astype(np.float64)
    arrays["moe_rsd"] = rsd.astype(np.float64)

    X_mats = {"SPY": X_full_np, "GLD": X_ns_np, "TLT": X_ns_np}
    ref_moe: dict[str, float] = {}
    for j, a in enumerate(RISK_ASSETS):
        yj = y_sort_np[tr_sub, j]
        ok = np.isfinite(yj)
        Z_tr, Z_te_np, keep, mu, sd = _prep_matrix(X_mats[a][tr_sub][ok], X_mats[a][pos : pos + 1])
        arrays[f"moe_{a}_keep"] = keep.astype(np.uint8)
        arrays[f"moe_{a}_mu"] = mu.astype(np.float64)
        arrays[f"moe_{a}_sd"] = sd.astype(np.float64)

        Xt = torch.tensor(Z_tr, dtype=torch.float32)
        Rt = torch.tensor(Rz_tr[ok], dtype=torch.float32)
        yt = torch.tensor(yj[ok], dtype=torch.float32)
        Zt = torch.tensor(Z_te_np, dtype=torch.float32)

        ps = []
        for si in range(n_seeds_moe):
            torch.manual_seed(9000 + 7 * j + si)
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
                l2_base = (mdl.base.weight ** 2).sum() * (400.0 / max(len(yt), 1))
                l2_exp = sum((e.weight ** 2).sum() for e in mdl.experts) * (950.0 / max(len(yt), 1))
                g_mean = g.mean(dim=0)
                bal_pen = ((g_mean - (1.0 / n_experts)) ** 2).sum() * 0.4
                (mse + l2_base + l2_exp + bal_pen).backward()
                opt.step()
            mdl.eval()
            with torch.no_grad():
                p_t, _ = mdl(Zt, Rz_te)
                ps.append(float(p_t[0].item()))

            px = f"moe_{a}_s{si}"
            arrays[f"{px}_base_w"] = mdl.base.weight.detach().numpy()[0].astype(np.float64)
            arrays[f"{px}_base_b"] = mdl.base.bias.detach().numpy().astype(np.float64)
            arrays[f"{px}_exp_w"] = np.stack([e.weight.detach().numpy()[0] for e in mdl.experts], axis=0).astype(np.float64)
            arrays[f"{px}_router_w"] = mdl.router.weight.detach().numpy().astype(np.float64)
            arrays[f"{px}_router_b"] = mdl.router.bias.detach().numpy().astype(np.float64)
        ref_moe[a] = float(np.mean(ps))

    # 3. Mamba-Lite Selective SSM DSV (3 seeds, seq_len=24, d_model=16, d_state=6)
    print("[WEIGHTS] Fitting latest Mamba-Lite SSM DSV (3 seeds)...", flush=True)
    seq_len = 24
    d_model = 16
    n_seeds_ssm = 3
    cr = cash_ret.reindex(grid).fillna(0.0)
    y_log_dsv = pd.DataFrame(index=grid, columns=RISK_ASSETS, dtype=float)
    for a in RISK_ASSETS:
        ex = rets[a].fillna(0.0) - cr
        fv = (np.minimum(ex, 0.0) ** 2).rolling(21).mean().shift(-21) * 252.0
        y_log_dsv[a] = np.log(np.sqrt(np.maximum(fv, 1e-7)))

    X_risk_np = X_full[risk_cols].to_numpy(dtype=np.float64)
    y_dsv_np = y_log_dsv[RISK_ASSETS].to_numpy(dtype=np.float64)
    end_tr_ssm = pos - horizon - 3
    tr_pos = np.arange(first_live + seq_len, end_tr_ssm)[::3]
    X_fit = X_risk_np[first_live:end_tr_ssm]
    smu = np.nanmean(X_fit, axis=0)
    smu = np.where(np.isfinite(smu), smu, 0.0)
    ssd = np.nanstd(X_fit, axis=0)
    ssd = np.where(np.isfinite(ssd) & (ssd > 1e-8), ssd, 1.0)
    Z_full_ssm = np.clip(np.where(np.isfinite(X_risk_np), (X_risk_np - smu) / ssd, 0.0), -4.0, 4.0).astype(np.float32)

    y_tr_ssm = y_dsv_np[tr_pos]
    ok_ssm = np.all(np.isfinite(y_tr_ssm), axis=1)
    tr_pos_ok = tr_pos[ok_ssm]
    y_ok_ssm = y_tr_ssm[ok_ssm].astype(np.float32)
    ym = y_ok_ssm.mean(axis=0)
    ys = np.maximum(y_ok_ssm.std(axis=0), 1e-5)
    y_sc = (y_ok_ssm - ym) / ys

    arrays["ssm_mu"] = smu.astype(np.float64)
    arrays["ssm_sd"] = ssd.astype(np.float64)
    arrays["ssm_ym"] = ym.astype(np.float64)
    arrays["ssm_ys"] = ys.astype(np.float64)

    X_win = torch.tensor(_make_seq_windows(Z_full_ssm, tr_pos_ok, seq_len), dtype=torch.float32)
    Y_t = torch.tensor(y_sc, dtype=torch.float32)
    X_te_win = torch.tensor(_make_seq_windows(Z_full_ssm, np.array([pos]), seq_len), dtype=torch.float32)

    ssm_preds = []
    for si in range(n_seeds_ssm):
        torch.manual_seed(12000 + si)
        mdl = MambaLiteNet(Z_full_ssm.shape[1], out_dim=3, d_model=d_model, d_state=6, dropout=0.30)
        opt = torch.optim.AdamW(mdl.parameters(), lr=4e-3, weight_decay=0.04)
        mdl.train()
        n_tr = len(X_win)
        bs = min(128, n_tr)
        for _ in range(50):
            perm = torch.randperm(n_tr)
            for i0 in range(0, n_tr, bs):
                b_idx = perm[i0 : i0 + bs]
                opt.zero_grad()
                loss = F.mse_loss(mdl(X_win[b_idx]), Y_t[b_idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                opt.step()
        mdl.eval()
        with torch.no_grad():
            p_sc = mdl(X_te_win).numpy()[0]
            ssm_preds.append(np.exp(np.clip(p_sc * ys + ym, -6.0, 2.0)))

        px = f"ssm_s{si}"
        arrays[f"{px}_stem_w"] = mdl.stem[0].weight.detach().numpy().astype(np.float64)
        arrays[f"{px}_stem_b"] = mdl.stem[0].bias.detach().numpy().astype(np.float64)
        arrays[f"{px}_norm_w"] = mdl.ssm.norm.weight.detach().numpy().astype(np.float64)
        arrays[f"{px}_norm_b"] = mdl.ssm.norm.bias.detach().numpy().astype(np.float64)
        arrays[f"{px}_in_proj_w"] = mdl.ssm.in_proj.weight.detach().numpy().astype(np.float64)
        arrays[f"{px}_in_proj_b"] = mdl.ssm.in_proj.bias.detach().numpy().astype(np.float64)
        arrays[f"{px}_dt_proj_w"] = mdl.ssm.dt_proj.weight.detach().numpy().astype(np.float64)
        arrays[f"{px}_dt_proj_b"] = mdl.ssm.dt_proj.bias.detach().numpy().astype(np.float64)
        arrays[f"{px}_b_proj_w"] = mdl.ssm.b_proj.weight.detach().numpy().astype(np.float64)
        arrays[f"{px}_b_proj_b"] = mdl.ssm.b_proj.bias.detach().numpy().astype(np.float64)
        arrays[f"{px}_c_proj_w"] = mdl.ssm.c_proj.weight.detach().numpy().astype(np.float64)
        arrays[f"{px}_c_proj_b"] = mdl.ssm.c_proj.bias.detach().numpy().astype(np.float64)
        arrays[f"{px}_log_A"] = mdl.ssm.log_A.detach().numpy().astype(np.float64)
        arrays[f"{px}_D"] = mdl.ssm.D.detach().numpy().astype(np.float64)
        arrays[f"{px}_out_proj_w"] = mdl.ssm.out_proj.weight.detach().numpy().astype(np.float64)
        arrays[f"{px}_out_proj_b"] = mdl.ssm.out_proj.bias.detach().numpy().astype(np.float64)
        arrays[f"{px}_head_w"] = mdl.head.weight.detach().numpy().astype(np.float64)
        arrays[f"{px}_head_b"] = mdl.head.bias.detach().numpy().astype(np.float64)
    ref_ssm_raw = np.maximum(np.mean(ssm_preds, axis=0), 0.035)

    # 4. XLE MacroRidge cash-only fallback
    print("[WEIGHTS] Fitting latest XLE MacroRidge...", flush=True)
    xle_ret = _read_tr_ret("XLE", grid)
    ex_xle = xle_ret.fillna(0.0) - cr
    fwd_xle = (1.0 + ex_xle).rolling(horizon).apply(np.prod, raw=True).shift(-horizon) - 1.0
    r63 = (1.0 + ex_xle).rolling(63, min_periods=21).apply(np.prod, raw=True) - 1.0
    r126 = (1.0 + ex_xle).rolling(126, min_periods=42).apply(np.prod, raw=True) - 1.0
    rv21 = ex_xle.ewm(span=21, min_periods=10).std() * math.sqrt(252.0)
    X_xle = pd.concat(
        [
            X_full[macro_cols].apply(pd.to_numeric, errors="coerce"),
            pd.DataFrame({"XLE_r63": r63, "XLE_r126": r126, "XLE_rv21": rv21}, index=grid),
        ],
        axis=1,
    ).reindex(grid)
    xle_cols = list(X_xle.columns)
    X_xle_np = X_xle.to_numpy(dtype=np.float64)
    y_xle_np = fwd_xle.to_numpy(dtype=np.float64)
    valid_mask = X_xle.notna().sum(axis=1) > 10
    first_xle = int(np.argmax(valid_mask.to_numpy() & np.isfinite(xle_ret.to_numpy())))
    tr_xle_end = pos - horizon
    X_tr_x = X_xle_np[first_xle:tr_xle_end]
    y_tr_x = y_xle_np[first_xle:tr_xle_end]
    ok_x = np.isfinite(y_tr_x)
    X_tr_x, y_tr_x = X_tr_x[ok_x], y_tr_x[ok_x]
    good_c = np.sum(np.isfinite(X_tr_x), axis=0) >= 60
    X_tr_g = X_tr_x[:, good_c]
    med = np.nanmedian(X_tr_g, axis=0)
    X_tr_g = np.where(np.isfinite(X_tr_g), X_tr_g, med)
    xmu = X_tr_g.mean(axis=0)
    xsd = np.where(X_tr_g.std(axis=0) < 1e-8, 1.0, X_tr_g.std(axis=0))
    X_tr_z = np.clip((X_tr_g - xmu) / xsd, -4.0, 4.0)
    y_sd = max(float(np.std(y_tr_x)), 1e-6)
    mdl_xle = Ridge(alpha=200.0).fit(X_tr_z, y_tr_x / y_sd)
    x_te_g = np.where(np.isfinite(X_xle_np[pos, good_c]), X_xle_np[pos, good_c], med)
    x_te_z = np.clip((x_te_g - xmu) / xsd, -4.0, 4.0)
    ref_xle = float(mdl_xle.predict(x_te_z.reshape(1, -1))[0])

    arrays["xle_good_c"] = good_c.astype(np.uint8)
    arrays["xle_med"] = med.astype(np.float64)
    arrays["xle_mu"] = xmu.astype(np.float64)
    arrays["xle_sd"] = xsd.astype(np.float64)
    arrays["xle_coef"] = np.asarray(mdl_xle.coef_, dtype=np.float64).ravel()
    arrays["xle_intercept"] = np.array([float(mdl_xle.intercept_)], dtype=np.float64)

    meta = {
        "model_version": MODEL_VERSION,
        "trained_as_of_date": as_of_date,
        "exported_at": datetime.now(UTC).isoformat(),
        "full_cols": full_cols,
        "ns_cols": cols_ns,
        "router_cols": router_cols,
        "risk_cols": risk_cols,
        "xle_cols": xle_cols,
        "lin_spy_models": SPY_LINEAR_SPECS,
        "lin_ns_models": NS_LINEAR_SPECS,
        "moe_n_experts": n_experts,
        "moe_n_seeds": n_seeds_moe,
        "ssm_n_seeds": n_seeds_ssm,
        "ssm_seq_len": seq_len,
        "ssm_d_model": d_model,
        "ssm_d_state": 6,
        "dsv_floor_mult": 0.75,
        "entry_thr": 0.08,
        "pair_corr_win": 126,
        "pair_corr_thr": 0.10,
        "cpi_yoy_thr": 0.03,
        "score_power": 2.0,
    }
    arrays["meta_json"] = np.array(json.dumps(meta))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    size_kb = out_path.stat().st_size / 1024.0
    print(f"[WEIGHTS] Saved {out_path} ({size_kb:.1f} KB) in {time.time() - t0:.1f}s", flush=True)

    # Also export compact expanding-OOS predictions seed for zero-touch VPS DB bootstrap
    s6_path = DATA_DIR / "stage6_outputs.pkl"
    if s6_path.exists():
        import csv as _csv
        import io as _io

        s6_local = pd.read_pickle(s6_path)
        p_s6_loc = s6_local["preds"]["Blend_Champ+MoESoft"].reindex(grid)
        dsv_loc = s6_local["ssm_dsv"].reindex(grid)
        xle_ret_loc = _read_tr_ret("XLE", grid)
        xle_px_loc = _read_tr_px("XLE", grid)
        X_macro_loc = X_full[macro_cols].apply(pd.to_numeric, errors="coerce")
        xle_sc_loc, _ = _build_candidate_signals("XLE", xle_ret_loc, xle_px_loc, cash_ret, X_macro_loc, grid)
        oos_out = out_path.parent / "model_portfolio_oos_preds.csv.gz"
        buf = _io.StringIO()
        writer = _csv.writer(buf)
        writer.writerow(["day", "spy_score", "gld_score", "tlt_score", "xle_score", "spy_dsv", "gld_dsv", "tlt_dsv", "weights_version"])
        n_oos = 0
        for dt_i in grid:
            if dt_i < pd.Timestamp("2008-01-02"):
                continue
            def _sv(v: Any) -> str:
                try:
                    f = float(v)
                    return repr(f) if math.isfinite(f) else ""
                except (TypeError, ValueError):
                    return ""

            writer.writerow([
                dt_i.strftime("%Y-%m-%d"),
                _sv(p_s6_loc.loc[dt_i, "SPY"]),
                _sv(p_s6_loc.loc[dt_i, "GLD"]),
                _sv(p_s6_loc.loc[dt_i, "TLT"]),
                _sv(xle_sc_loc.loc[dt_i]),
                _sv(dsv_loc.loc[dt_i, "SPY"]),
                _sv(dsv_loc.loc[dt_i, "GLD"]),
                _sv(dsv_loc.loc[dt_i, "TLT"]),
                MODEL_VERSION,
            ])
            n_oos += 1
        with gzip.open(oos_out, "wb") as fh:
            fh.write(buf.getvalue().encode("utf-8"))
        print(f"[WEIGHTS] Saved {oos_out} ({n_oos} rows, {oos_out.stat().st_size / 1024:.1f} KB)", flush=True)

    # Verify exact parity against backend/app/services/model_portfolio_np.py
    ewma_dsv = compute_downside_semivol(rets, cash_ret, span_fast=15, span_slow=42)
    ewma_row = ewma_dsv.iloc[pos].to_numpy(dtype=np.float64)
    ref_dsv = 0.55 * ref_ssm_raw + 0.45 * np.maximum(ewma_row, 0.035)
    ref_out = {
        "spy_score": 0.55 * ref_lin_spy + 0.45 * ref_moe["SPY"],
        "gld_score": 0.55 * ref_lin_gld + 0.45 * ref_moe["GLD"],
        "tlt_score": 0.55 * ref_lin_tlt + 0.45 * ref_moe["TLT"],
        "xle_score": ref_xle,
        "spy_dsv": float(ref_dsv[0]),
        "gld_dsv": float(ref_dsv[1]),
        "tlt_dsv": float(ref_dsv[2]),
    }

    pack = load_model_weights(out_path)
    np_out = infer_stage13_day(
        x_full_row=X_full_np[pos],
        x_ns_row=X_ns_np[pos],
        router_row=R_np[pos],
        risk_seq=X_risk_np[pos - seq_len + 1 : pos + 1],
        xle_row=X_xle_np[pos],
        ewma_dsv_row=ewma_row,
        weights_pack=pack,
    )
    max_diff = max(abs(ref_out[k] - np_out[k]) for k in ref_out)
    print(f"[PARITY] PyTorch/sklearn vs pure-NumPy max |diff| = {max_diff:.2e}", flush=True)
    for k in ref_out:
        print(f"   {k:10s}: ref={ref_out[k]:+.6f} | np={np_out[k]:+.6f} | diff={abs(ref_out[k]-np_out[k]):.2e}")
    assert max_diff < 1e-4, f"Parity check failed: max_diff={max_diff}"
    return meta


def seed_sqlite_from_research(db_path: Path, bundle_path: Path = DEFAULT_BUNDLE_PATH) -> None:
    """Seed SQLite model_portfolio_* tables cleanly from research data & exported Stage 13 OOS history."""
    init_db(db_path)
    ds = pd.read_pickle(DATA_DIR / "feature_dataset.pkl")
    s6 = pd.read_pickle(DATA_DIR / "stage6_outputs.pkl")
    rets: pd.DataFrame = ds["returns"]
    cash_ret: pd.Series = ds["cash_ret"]
    X_full: pd.DataFrame = ds["features"]
    grid = rets.index
    xle_ret = _read_tr_ret("XLE", grid)
    xle_px = _read_tr_px("XLE", grid)
    macro_blocks = ["macro_pmi_earn", "rates_liq_credit", "commodities_fx", "vol_contango", "granger"]
    macro_cols: list[str] = []
    for bk in macro_blocks:
        macro_cols.extend(list(ds["blocks"][bk].columns))
    macro_cols = [c for c in dict.fromkeys(macro_cols) if c in X_full.columns]
    X_macro = X_full[macro_cols].apply(pd.to_numeric, errors="coerce")
    xle_macro_score, _ = _build_candidate_signals("XLE", xle_ret, xle_px, cash_ret, X_macro, grid)

    with gzip.open(bundle_path, "rb") as fh:
        raw = json.loads(fh.read().decode("utf-8"))

    now_iso = datetime.now(UTC).isoformat()
    overview = {
        k: v
        for k, v in raw.items()
        if k not in ("history", "events", "data_sources")
    }

    p_s6 = s6["preds"]["Blend_Champ+MoESoft"].reindex(grid)
    ssm_dsv = s6["ssm_dsv"].reindex(grid)

    pred_rows = []
    for dt in grid:
        if dt < pd.Timestamp("2008-01-02"):
            continue
        def _fv(val: Any) -> float | None:
            try:
                f = float(val)
                return f if math.isfinite(f) else None
            except (TypeError, ValueError):
                return None

        pred_rows.append((
            dt.strftime("%Y-%m-%d"),
            _fv(p_s6.loc[dt, "SPY"]),
            _fv(p_s6.loc[dt, "GLD"]),
            _fv(p_s6.loc[dt, "TLT"]),
            _fv(xle_macro_score.loc[dt]),
            _fv(ssm_dsv.loc[dt, "SPY"]),
            _fv(ssm_dsv.loc[dt, "GLD"]),
            _fv(ssm_dsv.loc[dt, "TLT"]),
            raw["model_version"],
            "oos_history",
            now_iso,
        ))

    hist_rows = [
        (r["day"], float(r["equity"]), float(r["drawdown_pct"]), json.dumps(r))
        for r in raw["history"]
    ]
    evt_rows = [
        (e["date"], str(e.get("category", "scheduled")), json.dumps(e))
        for e in raw["events"]
    ]
    feed_rows = [
        (
            str(s["source_id"]),
            str(s["label"]),
            str(s.get("group", "Other")),
            str(s["last_date"])[:10],
            int(s.get("max_age_days", 7)),
            s.get("live_db_symbol"),
            now_iso,
        )
        for s in raw["data_sources"]
    ]

    # Cache raw FRED, CBOE, YF, and SqueezeMetrics series directly into SQLite
    raw_series_rows: list[tuple[str, str, float]] = []

    def _add_csv_series(source_id: str, path: Path, col_hint: str | None = None) -> None:
        if not path.exists():
            return
        df = pd.read_csv(path)
        if df.shape[1] < 2:
            return
        dt_col = df.columns[0]
        val_col = df.columns[1]
        if col_hint:
            matches = [c for c in df.columns if col_hint.lower() in c.lower()]
            if matches:
                val_col = matches[0]
        dates = pd.to_datetime(df[dt_col], errors="coerce")
        vals = pd.to_numeric(df[val_col], errors="coerce")
        for d, v in zip(dates, vals, strict=True):
            if pd.notna(d) and pd.notna(v) and math.isfinite(float(v)):
                raw_series_rows.append((source_id, d.strftime("%Y-%m-%d"), float(v)))

    for p in sorted((DATA_DIR / "fred").glob("*.csv")):
        _add_csv_series(f"fred:{p.stem}", p)
    for p in sorted((DATA_DIR / "cboe").glob("*_History.csv")):
        sym = p.stem.replace("_History", "")
        _add_csv_series(f"cboe:{sym}", p, col_hint="close")
    for p in sorted((DATA_DIR / "yf").glob("*.csv")):
        _add_csv_series(f"yf:{p.stem}", p, col_hint="close")
    dix_p = DATA_DIR / "misc" / "DIX.csv"
    if dix_p.exists():
        _add_csv_series("misc:DIX", dix_p, col_hint="dix")
        _add_csv_series("misc:GEX", dix_p, col_hint="gex")
    shiller_p = DATA_DIR / "misc" / "shiller_sp500.csv"
    if shiller_p.exists():
        sdf = pd.read_csv(shiller_p)
        sdates = pd.to_datetime(sdf["Date"], errors="coerce")
        for col, sid in [
            ("Earnings", "misc:shiller_earnings"),
            ("Dividend", "misc:shiller_dividend"),
            ("PE10", "misc:shiller_pe10"),
            ("Real Earnings", "misc:shiller_real_earnings"),
        ]:
            if col in sdf.columns:
                vals = pd.to_numeric(sdf[col], errors="coerce")
                for d, v in zip(sdates, vals, strict=True):
                    if pd.notna(d) and pd.notna(v) and math.isfinite(float(v)):
                        raw_series_rows.append((sid, d.strftime("%Y-%m-%d"), float(v)))

    with sqlite3.connect(db_path, timeout=30.0) as conn:
        conn.execute("DELETE FROM model_portfolio_history")
        conn.execute("DELETE FROM model_portfolio_events")
        conn.execute("DELETE FROM model_portfolio_daily_preds")
        conn.execute("DELETE FROM model_portfolio_feeds")
        conn.execute("DELETE FROM model_portfolio_raw_series")
        conn.executemany(
            "INSERT OR REPLACE INTO model_portfolio_history (day, equity, drawdown_pct, row_json) VALUES (?, ?, ?, ?)",
            hist_rows,
        )
        conn.executemany(
            "INSERT INTO model_portfolio_events (event_date, category, event_json) VALUES (?, ?, ?)",
            evt_rows,
        )
        conn.executemany(
            """
            INSERT OR REPLACE INTO model_portfolio_daily_preds
                (day, spy_score, gld_score, tlt_score, xle_score, spy_dsv, gld_dsv, tlt_dsv, weights_version, source, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            pred_rows,
        )
        conn.executemany(
            """
            INSERT OR REPLACE INTO model_portfolio_feeds
                (source_id, label, group_name, last_date, max_age_days, live_db_symbol, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            feed_rows,
        )
        for i in range(0, len(raw_series_rows), 50000):
            conn.executemany(
                "INSERT OR REPLACE INTO model_portfolio_raw_series (source_id, obs_date, value) VALUES (?, ?, ?)",
                raw_series_rows[i : i + 50000],
            )
        conn.execute(
            """
            INSERT OR REPLACE INTO model_portfolio_state
                (id, model_version, weights_trained_at, as_of_date, last_updated_at, last_error, overview_json)
            VALUES (1, ?, ?, ?, ?, NULL, ?)
            """,
            (
                raw["model_version"],
                raw["as_of_date"],
                raw["as_of_date"],
                now_iso,
                json.dumps(overview),
            ),
        )
        conn.commit()
    print(
        f"[SEED-DB] Seeded {db_path}: {len(hist_rows)} history, {len(evt_rows)} events, "
        f"{len(pred_rows)} preds, {len(feed_rows)} feeds, {len(raw_series_rows)} raw series points",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_WEIGHTS_OUT)
    parser.add_argument("--seed-db", type=Path, default=None)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE_PATH)
    args = parser.parse_args()
    export_weights(args.out)
    if args.seed_db is not None:
        seed_sqlite_from_research(args.seed_db, bundle_path=args.bundle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
