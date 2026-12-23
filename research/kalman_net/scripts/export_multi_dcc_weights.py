"""Train final Multivariate D_t-rescaled Kalman-Net (K=3, h=21, 3 seeds) and export pure-NumPy .npz weights.

Exports lightweight float64 numpy arrays to backend/app/assets/kalman_multi_dcc_weights.npz
so production never ships PyTorch or SciPy.
"""

from __future__ import annotations

import logging
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

_RESEARCH_ROOT = Path(__file__).resolve().parents[1]
if str(_RESEARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_RESEARCH_ROOT))

from kf_nn import RESEARCH_DIR, load_config  # noqa: E402
from kf_nn.data import load_research_data  # noqa: E402
from kf_nn.features import build_multivariate_features  # noqa: E402
from kf_nn.kalman import fit_em_multi_params, run_multivariate_kf  # noqa: E402
from kf_nn.train import apply_scaler, train_multivariate_fold  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("export_multi_dcc_weights")

PROJECT_ROOT = RESEARCH_DIR.parents[1]
OUT_PATH = PROJECT_ROOT / "backend" / "app" / "assets" / "kalman_multi_dcc_weights.npz"


def main() -> None:
    torch.set_num_threads(4)
    cfg = load_config()
    data = load_research_data(use_cache=True, cfg=cfg)

    K = int(cfg["model"]["K"])
    W = int(cfg["model"]["W"])
    M = int(cfg["model"]["M"])
    L = int(cfg["model"]["L"])
    h = 21
    seeds = [42, 43, 44]
    weights = dict(cfg["loss_weights"]["multi"])

    cfg_train = dict(cfg["training"])
    cfg_train.update(
        {
            "window_len": 160,
            "burn_in": 24,
            "stride": 128,
            "lr": 2.5e-3,
            "batch_size_multi": 64,
            "max_epochs": 14,
            "patience": 3,
        }
    )

    r_ew = data.sec_log_ret_ew.fillna(0.0).to_numpy(dtype=np.float64)
    Y_ew = data.sec_log_price_ew.fillna(0.0).to_numpy(dtype=np.float64)
    w_spy_proxy = data.sec_dvol_weights.to_numpy(dtype=np.float64)
    w_list_np = np.mean(w_spy_proxy, axis=0, keepdims=True)
    mf_ew = build_multivariate_features(r_ew, K=K, W=W, M=M)

    T = len(data.dates)
    purge = h + 2
    val_bars = 252
    val_end = T - purge
    val_start = val_end - val_bars
    train_end = val_start - purge
    pca_warm = min(126, train_end // 4)

    fold = {
        "train_start": 0,
        "train_end": int(train_end),
        "val_start": int(val_start),
        "val_end": int(val_end),
        "test_start": int(T - 1),
        "test_end": int(T),
    }

    t_em = time.perf_counter()
    em_params = fit_em_multi_params(
        Y_ew[pca_warm:train_end],
        r_ew[pca_warm:train_end],
        mf_ew["lam_seq"][pca_warm:train_end],
        mf_ew["refresh_mask"][pca_warm:train_end],
        max_iter=30,
    )
    logger.info(
        "Fitted EM multi params in %.1fs (train_end=%s, val=%s..%s)",
        time.perf_counter() - t_em,
        data.dates[train_end - 1].strftime("%Y-%m-%d"),
        data.dates[val_start].strftime("%Y-%m-%d"),
        data.dates[val_end - 1].strftime("%Y-%m-%d"),
    )

    in_dim = mf_ew["pooled_feats"].shape[1] + 2 * K + 2
    arrays: dict[str, np.ndarray] = {
        "sectors": np.array(data.sectors, dtype="U64"),
        "h": np.array(h, dtype=np.int64),
        "L": np.array(L, dtype=np.int64),
        "K": np.array(K, dtype=np.int64),
        "W": np.array(W, dtype=np.int64),
        "M": np.array(M, dtype=np.int64),
        "n_seeds": np.array(len(seeds), dtype=np.int64),
        "in_dim": np.array(in_dim, dtype=np.int64),
        "hid_dim": np.array(64, dtype=np.int64),
        "train_end_date": np.array(data.dates[-1].strftime("%Y-%m-%d")),
        "em_q_lvl0": em_params["q_lvl0"].astype(np.float64),
        "em_q_slp0": em_params["q_slp0"].astype(np.float64),
        "em_Q_s0": em_params["Q_s0"].astype(np.float64),
        "em_R0": em_params["R0"].astype(np.float64),
        "em_Phi": em_params["Phi"].astype(np.float64),
    }

    trained: list[tuple[torch.nn.Module, np.ndarray, np.ndarray]] = []
    for si, sd in enumerate(seeds):
        t_s = time.perf_counter()
        res = train_multivariate_fold(
            Y_ew,
            r_ew,
            mf_ew,
            fold,
            h=h,
            L=L,
            loss_weights=weights,
            cfg_train=cfg_train,
            w_list_np=w_list_np,
            seed=sd,
            freeze_scales=False,
            em_params=em_params,
            use_vol_rescaled_cov=True,
        )
        net = res["net"]
        logger.info(
            "Trained multi DCC seed=%d (best_ep=%d, best_val=%.5f) in %.1fs",
            sd,
            res["best_epoch"],
            res["best_val"],
            time.perf_counter() - t_s,
        )
        prefix = f"s{si}_"
        arrays[prefix + "scaler_mean"] = np.asarray(res["scaler_mean"], dtype=np.float64)
        arrays[prefix + "scaler_std"] = np.asarray(res["scaler_std"], dtype=np.float64)
        for name, param in net.state_dict().items():
            arrays[prefix + name.replace(".", "_")] = param.detach().cpu().numpy().astype(np.float64)
        trained.append((net, res["scaler_mean"], res["scaler_std"]))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_PATH, **arrays)
    logger.info("Saved %s (%.1f KB)", OUT_PATH, OUT_PATH.stat().st_size / 1024.0)

    # Verify strict PyTorch <-> pure-NumPy equivalence on last 400 bars across all 3 seeds
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))
    if "app.models" not in sys.modules:
        stub = types.ModuleType("app.models")

        class _StubModel:
            def __init__(self, **kw):
                self.__dict__.update(kw)

        stub.SectorRotationKalmanRisk = _StubModel
        sys.modules["app.models"] = stub

    from app.services.kalman_sector_risk import (
        _build_multivariate_features_np,
        _load_multi_bundle,
        _run_multi_kf_np,
    )

    _load_multi_bundle.cache_clear()
    bundle = _load_multi_bundle()
    assert bundle is not None

    s0 = max(0, T - 400)
    r_seg = r_ew[s0:T]
    Y_seg = Y_ew[s0:T] - Y_ew[s0 : s0 + 1]
    mf_pt = build_multivariate_features(r_seg, K=K, W=W, M=M)
    mf_np = _build_multivariate_features_np(r_seg, K=K, W=W, M=M)

    for key in ("pooled_feats", "lam_seq", "asset_vol_base", "ewma_var_f_corr", "idio_var_corr"):
        d_f = float(np.max(np.abs(mf_pt[key] - mf_np[key])))
        logger.info("Feature parity %-16s max_abs_diff = %.3e", key, d_f)
        assert d_f < 1e-10, f"Feature mismatch {key}: {d_f}"
    assert np.array_equal(mf_pt["refresh_mask"], mf_np["refresh_mask"]), "refresh_mask mismatch"

    for si, (net, sm, ss) in enumerate(trained):
        f_sc = apply_scaler(mf_np["pooled_feats"], sm, ss)
        rm = mf_np["refresh_mask"].copy()
        rm[0] = False
        with torch.no_grad():
            o_pt = run_multivariate_kf(
                torch.tensor(Y_seg[None, :, :], dtype=torch.float64),
                torch.tensor(f_sc[None, :, :], dtype=torch.float64),
                torch.tensor(mf_np["lam_seq"][None, :, :, :], dtype=torch.float64),
                torch.tensor(rm[None, :], dtype=torch.bool),
                torch.tensor(mf_np["ewma_var_f_corr"][None, :, :], dtype=torch.float64),
                torch.tensor(mf_np["idio_var_corr"][None, :, :], dtype=torch.float64),
                torch.tensor(em_params["q_lvl0"], dtype=torch.float64),
                torch.tensor(em_params["q_slp0"], dtype=torch.float64),
                torch.tensor(em_params["Q_s0"], dtype=torch.float64),
                torch.tensor(em_params["R0"], dtype=torch.float64),
                torch.tensor(em_params["Phi"], dtype=torch.float64),
                net,
                L=L,
                freeze_scales=False,
                asset_vol_base=torch.tensor(mf_np["asset_vol_base"][None, :, :], dtype=torch.float64),
            )
        t_inf = time.perf_counter()
        o_np = _run_multi_kf_np(
            Y_rel=Y_seg,
            feats_sc=f_sc,
            lam_seq=mf_np["lam_seq"],
            refresh_mask=rm,
            evf=mf_np["ewma_var_f_corr"],
            ivb=mf_np["idio_var_corr"],
            vol_base=mf_np["asset_vol_base"],
            em_params=bundle["em_params"],
            params=bundle["models"][si],
            L=L,
        )
        ms = (time.perf_counter() - t_inf) * 1000.0
        for k in ("Sigma_hat", "disp_hat", "z_hat", "trend_z"):
            diff = float(np.max(np.abs(o_pt[k][0].numpy() - o_np[k])))
            logger.info("Equivalence seed=%d %-10s max_abs_diff = %.3e (%.1f ms)", si, k, diff, ms)
            assert diff < 1e-10, f"Mismatch seed={si} {k}: {diff}"

    logger.info("ALL Multivariate DCC PyTorch <-> Pure-NumPy equivalence checks PASSED (< 1e-10)!")


if __name__ == "__main__":
    main()
