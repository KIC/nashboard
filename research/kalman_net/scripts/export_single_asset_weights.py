"""Train final Single-Asset Kalman-Net (h=5, 21; 3 seeds each) and export pure-NumPy .npz weights.

Exports ONLY lightweight float64 numpy arrays (~70 KB) to backend/app/assets/kalman_single_weights.npz
so production never ships PyTorch.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

from kf_nn import RESEARCH_DIR, load_config
from kf_nn.data import compute_flip_labels, compute_single_targets, load_research_data
from kf_nn.features import build_single_static_features
from kf_nn.kalman import fit_em_single_ratios, run_single_asset_kf
from kf_nn.train import SingleAssetStockCache, train_single_asset_fold

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("export_single_asset_weights")

PROJECT_ROOT = RESEARCH_DIR.parents[1]
OUT_PATH = PROJECT_ROOT / "backend" / "app" / "assets" / "kalman_single_weights.npz"


def _build_caches(data, horizons: list[int]) -> list[SingleAssetStockCache]:
    caches: list[SingleAssetStockCache] = []
    for sym in data.symbols:
        close = data.close[sym].to_numpy(dtype=np.float64)
        high = data.high[sym].to_numpy(dtype=np.float64)
        low = data.low[sym].to_numpy(dtype=np.float64)
        vol = data.volume[sym].to_numpy(dtype=np.float64)
        feats, v20, r, _ = build_single_static_features(close, high, low, vol, include_flow=False)
        y = np.where(close > 0, np.log(close), np.nan)
        valid_px = np.isfinite(y)
        import pandas as pd

        ema_f = pd.Series(np.nan_to_num(y, nan=0.0)).ewm(span=8, adjust=False).mean().to_numpy()
        ema_s = pd.Series(np.nan_to_num(y, nan=0.0)).ewm(span=32, adjust=False).mean().to_numpy()
        slope_proxy = np.where(valid_px, ema_f - ema_s, np.nan)
        targets_by_h = {}
        flip_by_h = {}
        for h in horizons:
            tgt = compute_single_targets(y, r, v20, h)
            targets_by_h[h] = tgt
            flip_by_h[h] = compute_flip_labels(slope_proxy, tgt["z_fwd"], h)
        caches.append(
            SingleAssetStockCache(
                symbol=sym,
                y=y,
                r=r,
                feats=feats,
                ewma_var20=v20,
                targets_by_h=targets_by_h,
                flip_by_h=flip_by_h,
                valid_price_mask=valid_px,
            )
        )
    return caches


def main() -> None:
    torch.set_num_threads(4)
    cfg = load_config()
    data = load_research_data(use_cache=True, cfg=cfg)
    horizons = [5, 21]
    seeds = [42, 43, 44]
    L = int(cfg["model"]["L"])
    weights = dict(cfg["loss_weights"]["single"])

    cfg_train = dict(cfg["training"])
    cfg_train.update(
        {
            "window_len": 160,
            "burn_in": 24,
            "lr": 2.5e-3,
            "batch_size_single": 128,
            "batches_per_epoch_single": 8,
            "max_epochs": 18,
            "patience": 4,
        }
    )

    t0 = time.perf_counter()
    stocks = _build_caches(data, horizons)
    T = len(data.dates)
    logger.info("Built %d stock caches in %.1fs", len(stocks), time.perf_counter() - t0)

    arrays: dict[str, np.ndarray] = {
        "horizons": np.array(horizons, dtype=np.int64),
        "n_seeds": np.array(len(seeds), dtype=np.int64),
        "L": np.array(L, dtype=np.int64),
        "hid_dim": np.array(32, dtype=np.int64),
        "in_dim": np.array(15, dtype=np.int64),
        "train_end_date": np.array(data.dates[-1].strftime("%Y-%m-%d")),
        "n_stocks": np.array(len(stocks), dtype=np.int64),
    }

    trained_models: dict[tuple[int, int], tuple[torch.nn.Module, np.ndarray, np.ndarray, tuple[float, float, float]]] = {}

    for h in horizons:
        purge = h + 2
        val_bars = 252
        val_end = T - purge
        val_start = val_end - val_bars
        train_end = val_start - purge
        fold = {
            "train_start": 0,
            "train_end": int(train_end),
            "val_start": int(val_start),
            "val_end": int(val_end),
            "test_start": int(T - 1),
            "test_end": int(T),
        }

        rng_em = np.random.default_rng(2026 + h)
        y_em = []
        for s_idx in rng_em.permutation(len(stocks)):
            ys = stocks[s_idx].y[:train_end]
            if len(ys) >= 400 and np.all(np.isfinite(ys[-400:])):
                y_em.append(ys[-400:])
            if len(y_em) >= 35:
                break
        em_ratios = fit_em_single_ratios(y_em, max_iter=35)
        arrays[f"h{h}_em_ratios"] = np.array(em_ratios, dtype=np.float64)
        logger.info("h=%d EM ratios: %s (train_end=%s)", h, em_ratios, data.dates[train_end - 1].strftime("%Y-%m-%d"))

        for si, sd in enumerate(seeds):
            t_s = time.perf_counter()
            res = train_single_asset_fold(
                stocks, fold, h=h, L=L, loss_weights=weights, cfg_train=cfg_train,
                seed=sd, freeze_scales=False, em_ratios=em_ratios,
            )
            net = res["net"]
            logger.info("Trained h=%d seed=%d (best_ep=%d, best_val=%.5f) in %.1fs",
                        h, sd, res["best_epoch"], res["best_val"], time.perf_counter() - t_s)
            prefix = f"h{h}_s{si}_"
            arrays[prefix + "scaler_mean"] = np.asarray(res["scaler_mean"], dtype=np.float64)
            arrays[prefix + "scaler_std"] = np.asarray(res["scaler_std"], dtype=np.float64)
            for name, param in net.state_dict().items():
                arrays[prefix + name.replace(".", "_")] = param.detach().cpu().numpy().astype(np.float64)
            trained_models[(h, si)] = (net, res["scaler_mean"], res["scaler_std"], em_ratios)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_PATH, **arrays)
    size_kb = OUT_PATH.stat().st_size / 1024.0
    logger.info("Saved %s (%.1f KB)", OUT_PATH, size_kb)

    # Verify strict PyTorch <-> pure-NumPy equivalence on AAPL (real series)
    import types

    sys.path.insert(0, str(PROJECT_ROOT / "backend"))
    if "app.models" not in sys.modules:
        _stub_models = types.ModuleType("app.models")

        class _StubModel:
            def __init__(self, **kw):
                self.__dict__.update(kw)

        _stub_models.KalmanConePayload = _StubModel
        _stub_models.KalmanConePoint = _StubModel
        _stub_models.TimeValuePoint = _StubModel
        sys.modules["app.models"] = _stub_models

    from app.services.kalman_cone import _build_static_features_np, _load_bundle, _run_single_kf_np

    _load_bundle.cache_clear()
    bundle = _load_bundle()

    sym = "AAPL" if "AAPL" in data.symbols else data.symbols[0]
    close = data.close[sym].dropna().to_numpy(dtype=np.float64)[-350:]
    idx_tail = data.close[sym].dropna().index[-350:]
    high = data.high[sym].reindex(idx_tail).to_numpy(dtype=np.float64)
    low = data.low[sym].reindex(idx_tail).to_numpy(dtype=np.float64)
    feats_np, v20_np, _v60_np, r_np = _build_static_features_np(close, high, low)
    y_np = np.log(close)
    y_rel = y_np - y_np[0]
    var0 = max(float(np.var(r_np[np.isfinite(r_np)])), 1e-7)

    for h in horizons:
        net, sm, ss, em_r = trained_models[(h, 0)]
        feats_sc = np.clip((feats_np - sm) / ss, -6.0, 6.0)
        Q0 = np.diag([max(var0 * em_r[0], 1e-9), max(var0 * em_r[1], 1e-11)])
        R0 = max(var0 * em_r[2], 1e-9)
        with torch.no_grad():
            o_pt = run_single_asset_kf(
                torch.tensor(y_rel[None, :], dtype=torch.float64),
                torch.tensor(feats_sc[None, :, :], dtype=torch.float64),
                torch.tensor(v20_np[None, :], dtype=torch.float64),
                torch.tensor(Q0[None, :, :], dtype=torch.float64),
                torch.tensor([R0], dtype=torch.float64),
                net, L=L, h=h,
            )
        o_np = _run_single_kf_np(y_rel, feats_sc, v20_np, Q0, R0, bundle["models"][h][0], L=L, h=h)
        for k_pt, k_np in [("level", "level"), ("slope", "slope"), ("logvar", "logvar"), ("z_hat", "z_hat"), ("tp_logit", "tp_logit")]:
            diff = float(np.max(np.abs(o_pt[k_pt][0].numpy() - o_np[k_np])))
            logger.info("Equivalence %s h=%d %-8s max_abs_diff = %.3e", sym, h, k_pt, diff)
            assert diff < 1e-10, f"Mismatch on {k_pt}: {diff}"

    logger.info("ALL PyTorch <-> Pure-NumPy equivalence checks PASSED (< 1e-10)!")


if __name__ == "__main__":
    main()
