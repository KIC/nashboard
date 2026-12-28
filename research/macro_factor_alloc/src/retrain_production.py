"""Fast production-only refit entrypoint for the Stage 13 Model Portfolio.

Replaces running the full exploratory Stage 1 -> Stage 4 -> Stage 6 scripts by refitting
ONLY the exact signals consumed by `export_model_portfolio.py`:
  1. `Blend_Champ+MoESoft` = 0.55 * sig_champ + 0.45 * MoE_Soft_3E (3 seeds)
  2. `ssm_dsv` = 0.55 * MambaLite_DSV (3 seeds) + 0.45 * EWMA_DSV

Writes `research/macro_factor_alloc/data/stage6_outputs.pkl` in the exact schema expected
by `export_model_portfolio.py` (with zero unused ablations, extra architectures, or plots).
"""

from __future__ import annotations

import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-nashboard")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
import pandas as pd
import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from backtest import RISK_ASSETS
from models import compute_downside_semivol, walk_forward_predict
from stage6_arch_shootout import run_mamba_lite_wf, run_soft_moe_torch

ROOT = SRC_DIR.parents[0]
DATA_DIR = ROOT / "data"

NOSEAS_BLOCKS = [
    "macro_pmi_earn",
    "rates_liq_credit",
    "commodities_fx",
    "sectors",
    "money_flow",
    "kalman",
    "granger",
    "gex_dix",
    "opex_cal",
]
ROUTER_COLS = [
    "vix_term_3m_1m",
    "nfci",
    "cpi_accel_6m",
    "real10y_chg_63",
    "corr_spy_tlt_63",
    "kn_disp_pct_3y",
]
RISK_SEQ_COLS = [
    "spy_ret_5d",
    "gld_ret_5d",
    "tlt_ret_5d",
    "spy_rv21",
    "gld_rv21",
    "tlt_rv21",
    "vix_z252",
    "vix_term_3m_1m",
    "vx_contango_pct",
    "vvix_z252",
    "skew_z252",
    "cor1m_z252",
    "move_z252",
    "hy_oas_chg_21",
    "nfci",
    "opt_gex_z252",
    "flow_vwap_breadth_126",
    "kn_ew_vol_pct_3y",
    "kn_disp_pct_3y",
    "kn_avg_corr",
]


def main() -> int:
    t0 = time.time()
    torch.set_num_threads(min(4, os.cpu_count() or 2))

    ds = pd.read_pickle(DATA_DIR / "feature_dataset.pkl")
    rets: pd.DataFrame = ds["returns"]
    cash_ret: pd.Series = ds["cash_ret"]
    X_full: pd.DataFrame = ds["features"]
    bmap: dict[str, list[str]] = ds["block_map"]

    cols_ns = [
        c
        for b in NOSEAS_BLOCKS
        for c in bmap.get(b, [])
        if c not in ("cal_season_sin", "cal_season_cos")
    ]
    X_asset_dict = {
        "SPY": X_full,
        "GLD": X_full[cols_ns],
        "TLT": X_full[cols_ns],
    }

    print(
        f"[RETRAIN] Loaded {X_full.shape[1]} features (noseas={len(cols_ns)}), "
        f"grid {rets.index[0].date()}..{rets.index[-1].date()} ({len(rets)} rows)",
        flush=True,
    )

    # 1. Full-feature linear family for SPY leg (exact Stage 1 params)
    p_full: dict[str, pd.DataFrame] = {}
    for mname in ["ridge", "enet", "pls", "ridge_hi"]:
        tm = time.time()
        ps, _ = walk_forward_predict(
            X_full,
            rets,
            cash_ret,
            model_name=mname,
            horizon=21,
            rebal_step=5,
            start_date="2008-01-02",
            min_train_days=504,
            purge_days=4,
            refit_every_n_rebals=8,
            fit_crash_clf=False,
        )
        p_full[mname] = ps
        print(f"  [SPY full]   {mname:10s} {time.time() - tm:5.1f}s", flush=True)

    spy_full = (
        0.30 * p_full["ridge"].fillna(0.0)
        + 0.30 * p_full["enet"].fillna(0.0)
        + 0.25 * p_full["pls"].fillna(0.0)
        + 0.15 * p_full["ridge_hi"].fillna(0.0)
    )["SPY"]

    # 2. Pure-alpha no-season linear family for GLD/TLT legs (exact Stage 4 params)
    p_ns: dict[str, pd.DataFrame] = {}
    for mname in ["ridge_lo", "ridge", "ridge_hi", "enet", "pls"]:
        tm = time.time()
        ps, _ = walk_forward_predict(
            X_full[cols_ns],
            rets,
            cash_ret,
            model_name=mname,
            horizon=21,
            rebal_step=5,
            start_date="2008-01-02",
            min_train_days=504,
            purge_days=4,
            refit_every_n_rebals=8,
            fit_crash_clf=False,
        )
        p_ns[mname] = ps
        print(f"  [GLD/TLT ns] {mname:10s} {time.time() - tm:5.1f}s", flush=True)

    ns_ens = (
        0.25 * p_ns["ridge_lo"].fillna(0.0)
        + 0.25 * p_ns["ridge"].fillna(0.0)
        + 0.15 * p_ns["ridge_hi"].fillna(0.0)
        + 0.20 * p_ns["enet"].fillna(0.0)
        + 0.15 * p_ns["pls"].fillna(0.0)
    )
    sig_champ = pd.DataFrame(
        {"SPY": spy_full, "GLD": ns_ens["GLD"], "TLT": ns_ens["TLT"]},
        index=rets.index,
    )

    # 3. Differentiable 3-expert linear Soft-MoE (exact Stage 6 params)
    router_df = X_full[[c for c in ROUTER_COLS if c in X_full.columns]].copy()
    tm = time.time()
    print("[RETRAIN] Running MoE_Soft_3E (3 seeds)...", flush=True)
    p_moe_soft, g_spy = run_soft_moe_torch(
        X_asset_dict, router_df, rets, cash_ret, n_experts=3, n_seeds=3
    )
    print(f"  [MoE_Soft_3E] done in {time.time() - tm:5.1f}s", flush=True)

    blend_champ_moe = 0.55 * sig_champ.fillna(0.0) + 0.45 * p_moe_soft.fillna(0.0)

    # 4. Mamba-Lite selective SSM downside-volatility gate (exact Stage 6 params)
    ewma_dsv = compute_downside_semivol(rets, cash_ret, span_fast=15, span_slow=42)
    risk_cols_avail = [c for c in RISK_SEQ_COLS if c in X_full.columns]
    cr = cash_ret.reindex(rets.index).fillna(0.0)
    y_log_dsv = pd.DataFrame(index=rets.index, columns=RISK_ASSETS, dtype=float)
    for a in RISK_ASSETS:
        ex = rets[a].fillna(0.0) - cr
        fv = (np.minimum(ex, 0.0) ** 2).rolling(21).mean().shift(-21) * 252.0
        y_log_dsv[a] = np.log(np.sqrt(np.maximum(fv, 1e-7)))

    tm = time.time()
    print(
        f"[RETRAIN] Running Mamba-Lite SSM DSV ({len(risk_cols_avail)} seq cols, 3 seeds)...",
        flush=True,
    )
    ssm_dsv_raw = run_mamba_lite_wf(
        X_full[risk_cols_avail],
        y_log_dsv,
        rets,
        mode="risk",
        seq_len=24,
        horizon=21,
        rebal_step=5,
        refit_every=16,
        n_seeds=3,
        d_model=16,
        epochs=50,
    )
    ssm_dsv_blend = 0.55 * ssm_dsv_raw.fillna(ewma_dsv) + 0.45 * ewma_dsv
    print(f"  [SSM_DSV]     done in {time.time() - tm:5.1f}s", flush=True)

    out_path = DATA_DIR / "stage6_outputs.pkl"
    pd.to_pickle(
        {
            "preds": {
                "Champ_AssetMatched_NS": sig_champ,
                "MoE_Soft_3E": p_moe_soft,
                "Blend_Champ+MoESoft": blend_champ_moe,
            },
            "ssm_dsv": ssm_dsv_blend,
            "gates_spy": g_spy,
        },
        out_path,
    )
    print(f"[RETRAIN] DONE in {time.time() - t0:.1f}s -> saved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
