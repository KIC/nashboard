"""Stage 1: Compute and cache all strictly purged expanding-window OOS predictions.

Runs fast linear/sparse models across horizons (21d, 63d, 126d), plus feature-block
ablation (cumulative + standalone + leave-one-out), saving everything to
data/wf_preds_cache.pkl so Stage 2 allocation/sparsity/leverage/DD research runs in seconds!
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models import compute_macro_regime_scores, walk_forward_predict

ROOT = SRC_DIR.parents[0]
DATA_DIR = ROOT / "data"


def main() -> int:
    t0 = time.time()
    ds = pd.read_pickle(DATA_DIR / "feature_dataset.pkl")
    rets = ds["returns"]
    cash_ret = ds["cash_ret"]
    X_full = ds["features"]
    block_map = ds["block_map"]

    print(f"[S1] Loaded {X_full.shape[1]} features across {len(block_map)} blocks", flush=True)

    # 1. Diverse linear/sparse model family sweep at h=21d (fast, zero-leakage!)
    preds_21: dict[str, pd.DataFrame] = {}
    for mname in ["ridge_lo", "ridge", "ridge_hi", "screened_ridge", "enet", "enet_sparse", "pls", "pls3"]:
        tm = time.time()
        ps, _ = walk_forward_predict(
            X_full, rets, cash_ret, model_name=mname,
            horizon=21, rebal_step=5, start_date="2008-01-02",
            min_train_days=504, purge_days=4, refit_every_n_rebals=8,
            fit_crash_clf=False,
        )
        preds_21[mname] = ps
        print(f"  h=21 {mname:16s} {time.time()-tm:5.1f}s", flush=True)

    # 2. Multi-horizon h=63d & h=126d for slower macro/Granger/earnings dynamics!
    preds_63: dict[str, pd.DataFrame] = {}
    for mname in ["ridge", "ridge_hi", "screened_ridge", "pls", "enet"]:
        tm = time.time()
        ps, _ = walk_forward_predict(
            X_full, rets, cash_ret, model_name=mname,
            horizon=63, rebal_step=10, start_date="2008-01-02",
            min_train_days=504, purge_days=5, refit_every_n_rebals=6,
            fit_crash_clf=False,
        )
        preds_63[mname] = ps
        print(f"  h=63 {mname:16s} {time.time()-tm:5.1f}s", flush=True)

    preds_126: dict[str, pd.DataFrame] = {}
    for mname in ["ridge_hi", "pls"]:
        tm = time.time()
        ps, _ = walk_forward_predict(
            X_full, rets, cash_ret, model_name=mname,
            horizon=126, rebal_step=10, start_date="2008-01-02",
            min_train_days=504, purge_days=5, refit_every_n_rebals=6,
            fit_crash_clf=False,
        )
        preds_126[mname] = ps
        print(f"  h=126 {mname:15s} {time.time()-tm:5.1f}s", flush=True)

    # 3. Single fast LightGBM (h=21d, refit quarterly ~ every 12 weekly rebals!)
    tm = time.time()
    ps_lgb, pc_lgb = walk_forward_predict(
        X_full, rets, cash_ret, model_name="lgbm",
        horizon=21, rebal_step=5, start_date="2008-01-02",
        min_train_days=504, purge_days=4, refit_every_n_rebals=12,
        fit_crash_clf=False,
    )
    preds_21["lgbm"] = ps_lgb
    print(f"  h=21 lgbm             {time.time()-tm:5.1f}s", flush=True)

    # 4. Interpretable 4-Pillar Macro Regime score
    preds_21["macro_regime"] = compute_macro_regime_scores(X_full, rets, cash_ret)

    # 5. Feature-Block Ablation using our #1 OOS predictor (`ridge` & `pls`, h=21d!)
    block_order = [
        "asset_trend", "macro_pmi_earn", "rates_liq_credit", "commodities_fx",
        "sectors", "vol_contango", "money_flow", "kalman", "granger", "gex_dix", "opex_cal", "bitcoin",
    ]
    abl_cum: dict[str, pd.DataFrame] = {}
    abl_solo: dict[str, pd.DataFrame] = {}
    abl_lobo: dict[str, pd.DataFrame] = {}

    print("[S1] Running cumulative, standalone & leave-one-block-out ablations (Ridge)...", flush=True)
    active: list[str] = []
    for blk in block_order:
        if blk not in block_map:
            continue
        active = active + block_map[blk]
        ps_c, _ = walk_forward_predict(
            X_full[active], rets, cash_ret, model_name="ridge",
            horizon=21, rebal_step=10, start_date="2008-01-02",
            min_train_days=504, purge_days=4, refit_every_n_rebals=6,
        )
        abl_cum[blk] = ps_c

        # Standalone (start 2015 for late-starting bitcoin & gex_dix!)
        cols_b = block_map[blk]
        sd = "2015-01-02" if blk in ("bitcoin", "gex_dix") else "2008-01-02"
        mt = 252 if sd == "2015-01-02" else 504
        ps_s, _ = walk_forward_predict(
            X_full[cols_b], rets, cash_ret, model_name="ridge",
            horizon=21, rebal_step=10, start_date=sd,
            min_train_days=mt, purge_days=4, refit_every_n_rebals=6,
        )
        abl_solo[blk] = ps_s

        # Leave-One-Block-Out
        keep_cols = [c for c in X_full.columns if c not in set(cols_b)]
        ps_l, _ = walk_forward_predict(
            X_full[keep_cols], rets, cash_ret, model_name="ridge",
            horizon=21, rebal_step=10, start_date="2008-01-02",
            min_train_days=504, purge_days=4, refit_every_n_rebals=6,
        )
        abl_lobo[blk] = ps_l
        print(f"  ablation block: {blk:18s} done", flush=True)

    # Also test a fast-cadence 5d/10d Ridge prediction for tactical GEX/VX/OPEX signals!
    ps_10, _ = walk_forward_predict(
        X_full, rets, cash_ret, model_name="ridge_hi",
        horizon=10, rebal_step=5, start_date="2008-01-02",
        min_train_days=504, purge_days=2, refit_every_n_rebals=8,
    )
    print(f"  h=10 ridge_hi done", flush=True)

    cache = {
        "preds_21": preds_21,
        "preds_63": preds_63,
        "preds_126": preds_126,
        "preds_10_ridge_hi": ps_10,
        "abl_cum": abl_cum,
        "abl_solo": abl_solo,
        "abl_lobo": abl_lobo,
        "block_order": block_order,
    }
    out = DATA_DIR / "wf_preds_cache.pkl"
    pd.to_pickle(cache, out)
    print(f"[S1] DONE in {time.time()-t0:.1f}s -> saved {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
