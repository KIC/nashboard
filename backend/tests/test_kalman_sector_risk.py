"""Unit tests for pure-NumPy Multivariate Kalman-Net DCC sector risk service."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from app.services.kalman_sector_risk import (
    _build_multivariate_features_np,
    _load_multi_bundle,
    _run_multi_kf_np,
    clear_kalman_sector_risk_cache,
    compute_sector_kalman_risk,
)

GICS_11 = [
    "Communication Services",
    "Consumer Discretionary",
    "Consumer Staples",
    "Energy",
    "Financials",
    "Health Care",
    "Industrials",
    "Information Technology",
    "Materials",
    "Real Estate",
    "Utilities",
]


def _make_sector_close(n_days: int = 320, seed: int = 19, sectors: list[str] | None = None) -> pd.DataFrame:
    secs = sectors if sectors is not None else GICS_11
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start="2024-01-02", periods=n_days)
    mkt = rng.normal(0.0004, 0.01, size=n_days)
    betas = np.linspace(0.6, 1.4, len(secs))
    rets = mkt[:, None] * betas[None, :] + rng.normal(0.0, 0.006, size=(n_days, len(secs)))
    px = np.cumprod(1.0 + rets, axis=0) * 100.0
    return pd.DataFrame(px, index=dates, columns=secs)


def test_kalman_sector_risk_valid_output_and_cache():
    clear_kalman_sector_risk_cache()
    sec_close = _make_sector_close(n_days=360, seed=42)
    ow = ["Information Technology", "Consumer Discretionary", "Industrials"]
    uw = ["Utilities", "Consumer Staples", "Real Estate"]
    as_of = sec_close.index[-1].strftime("%Y-%m-%d")

    res = compute_sector_kalman_risk(sec_close, ow, uw, as_of_date=as_of)
    assert res is not None
    assert res.as_of_date == as_of
    assert res.horizon_days == 21
    assert res.pred_dispersion_ann_pct > 0.0
    assert 0.0 <= res.dispersion_percentile_3y <= 100.0
    assert 0.0 < res.dispersion_min_3y_pct <= res.pred_dispersion_ann_pct <= res.dispersion_max_3y_pct
    assert res.dispersion_p33_3y_pct is not None
    assert res.dispersion_p67_3y_pct is not None
    assert res.dispersion_p33_3y_pct <= res.dispersion_p67_3y_pct
    assert len(res.dispersion_history) > 50
    assert res.dispersion_history[-1].day == as_of
    assert res.dispersion_history[-1].value == res.pred_dispersion_ann_pct
    assert res.dispersion_history == sorted(res.dispersion_history, key=lambda p: p.day)
    assert res.dispersion_regime in ("compressed", "normal", "wide", "extreme")
    assert -1.0 <= res.avg_pairwise_corr <= 1.0
    assert res.lo_top3_pred_vol_ann_pct > 0.0
    assert res.ls_top3_pred_vol_ann_pct > 0.0
    assert res.ew_market_pred_vol_ann_pct > 0.0
    assert set(res.sector_pred_vol_ann_pct.keys()) == set(GICS_11)
    assert set(res.sector_implied_beta.keys()) == set(GICS_11)
    assert all(v > 0.0 for v in res.sector_pred_vol_ann_pct.values())

    expected_scale = {"compressed": 0.5, "normal": 1.0, "wide": 1.35, "extreme": 1.35}[res.dispersion_regime]
    expected_cash = {"compressed": 0.5, "normal": 0.85, "wide": 1.0, "extreme": 1.0}[res.dispersion_regime]
    assert res.disp_scale_multiplier == expected_scale
    assert res.disp_cash_multiplier == expected_cash
    assert res.scaled_lo_top3_pred_vol_ann_pct > 0.0
    assert res.scaled_ls_top3_pred_vol_ann_pct > 0.0
    assert abs(res.scaled_leg_weight_pct - res.base_leg_weight_pct * expected_scale) <= 0.15
    assert abs(res.cash_leg_weight_pct - res.base_leg_weight_pct * expected_cash) <= 0.15

    # Individual InvVol weights must cover all 11 sectors and sum to +/- disp_scale per leg
    assert set(res.sector_target_weight_pct.keys()) == set(GICS_11)
    assert set(res.sector_cash_weight_pct.keys()) == set(GICS_11)
    ow_sum = sum(res.sector_target_weight_pct[s] for s in ow)
    uw_sum = sum(res.sector_target_weight_pct[s] for s in uw)
    cash_sum = sum(res.sector_cash_weight_pct[s] for s in ow)
    assert abs(ow_sum - expected_scale * 100.0) <= 0.3
    assert abs(uw_sum + expected_scale * 100.0) <= 0.3
    assert abs(cash_sum - expected_cash * 100.0) <= 0.3
    # Neutral sectors stay at 0.0%
    neutral_secs = set(GICS_11) - set(ow) - set(uw)
    assert all(res.sector_target_weight_pct[s] == 0.0 for s in neutral_secs)
    assert all(res.sector_cash_weight_pct[s] == 0.0 for s in uw)
    # Weights reflect distinct sector volatilities (not equal-weight)
    assert len({res.sector_target_weight_pct[s] for s in ow}) > 1
    assert len({res.sector_target_weight_pct[s] for s in uw}) > 1

    # Second call with same panel hits cache cleanly and returns identical numbers
    res2 = compute_sector_kalman_risk(sec_close, ow, uw, as_of_date=as_of)
    assert res2 == res


def test_kalman_sector_risk_extreme_regime_threshold(monkeypatch):
    import app.services.kalman_sector_risk as mod

    clear_kalman_sector_risk_cache()
    sec_close = _make_sector_close(n_days=220, seed=11)
    ow = GICS_11[:3]
    uw = GICS_11[-3:]
    as_of = sec_close.index[-1].strftime("%Y-%m-%d")

    orig_fn = mod._compute_cached_ensemble_state

    def _high_disp_state(df, bundle, dt):
        st = dict(orig_fn(df, bundle, dt))
        disp = st["disp_series"].copy()
        disp[-1] = 0.25 / (252.0**0.5)  # 25.0% annualized -> extreme (> 20%)
        st["disp_series"] = disp
        return st

    monkeypatch.setattr(mod, "_compute_cached_ensemble_state", _high_disp_state)
    res = compute_sector_kalman_risk(sec_close, ow, uw, as_of_date=as_of)
    assert res is not None
    assert res.pred_dispersion_ann_pct > 20.0
    assert res.dispersion_regime == "extreme"
    assert res.disp_scale_multiplier == 1.35
    assert res.disp_cash_multiplier == 1.0


def test_kalman_sector_risk_graceful_fallbacks():
    clear_kalman_sector_risk_cache()
    short_df = _make_sector_close(n_days=120, seed=7)
    assert compute_sector_kalman_risk(short_df, GICS_11[:3], GICS_11[-3:], "2024-06-01") is None

    subset_df = _make_sector_close(n_days=260, seed=7, sectors=GICS_11[:8])
    assert compute_sector_kalman_risk(subset_df, GICS_11[:3], GICS_11[5:8], "2025-01-01") is None


def test_kalman_sector_risk_strict_causality_and_spd():
    bundle = _load_multi_bundle()
    assert bundle is not None

    df1 = _make_sector_close(n_days=260, seed=101)
    df2 = df1.copy()
    t0 = 200
    df2.iloc[t0 + 1 :] *= np.linspace(1.0, 2.8, len(df2) - (t0 + 1))[:, None]

    def _run_raw(df: pd.DataFrame) -> dict[str, np.ndarray]:
        log_px = np.log(df[bundle["sectors"]].to_numpy(dtype=np.float64))
        Y_rel = log_px - log_px[0:1, :]
        r_mat = np.zeros_like(log_px)
        r_mat[1:] = log_px[1:] - log_px[:-1]
        mf = _build_multivariate_features_np(r_mat, K=bundle["K"], W=bundle["W"], M=bundle["M"])
        m = bundle["models"][0]
        f_sc = np.clip((mf["pooled_feats"] - m["scaler_mean"]) / m["scaler_std"], -6.0, 6.0)
        return _run_multi_kf_np(
            Y_rel=Y_rel,
            feats_sc=f_sc,
            lam_seq=mf["lam_seq"],
            refresh_mask=mf["refresh_mask"],
            evf=mf["ewma_var_f_corr"],
            ivb=mf["idio_var_corr"],
            vol_base=mf["asset_vol_base"],
            em_params=bundle["em_params"],
            params=m,
            L=bundle["L"],
        )

    o1 = _run_raw(df1)
    o2 = _run_raw(df2)
    for k in ("Sigma_hat", "disp_hat", "z_hat", "trend_z"):
        np.testing.assert_allclose(o1[k][: t0 + 1], o2[k][: t0 + 1], atol=1e-12)

    # Check symmetry and strict PD on final Sigma_hat
    sig_last = o1["Sigma_hat"][-1]
    np.testing.assert_allclose(sig_last, sig_last.T, atol=1e-12)
    eigs = np.linalg.eigvalsh(sig_last)
    assert float(np.min(eigs)) > 0.0


def test_compute_multi_dcc_kalman_features():
    from app.services.kalman_sector_risk import compute_multi_dcc_kalman_features

    sec_close = _make_sector_close(n_days=240, seed=31)
    sec_ret = sec_close.pct_change().fillna(0.0)
    df_feat = compute_multi_dcc_kalman_features(sec_ret, multi_eval_start="2024-07-01")
    assert df_feat is not None
    expected_cols = {
        "kn_disp_hat",
        "kn_ew_vol_hat",
        "kn_avg_corr",
        "kn_cyc_def_vol_ratio",
        "kn_z_hat_pc1",
        "kn_trend_z_pc1",
        "kn_z_hat_pc2",
        "kn_trend_z_pc2",
        "kn_disp_pct_3y",
        "kn_ew_vol_pct_3y",
        "kn_disp_chg_21d",
        "kn_ew_vol_chg_5d",
        "kn_corr_chg_21d",
    }
    assert set(df_feat.columns) == expected_cols
    tail = df_feat.tail(5)
    assert tail["kn_disp_hat"].notna().all()
    assert (tail["kn_disp_hat"] > 0.0).all()
    assert (tail["kn_ew_vol_hat"] > 0.0).all()
    assert ((tail["kn_avg_corr"] >= -1.0) & (tail["kn_avg_corr"] <= 1.0)).all()
    assert compute_multi_dcc_kalman_features(sec_ret.iloc[:50]) is None


def test_no_pytorch_or_scipy_in_production_backend():
    assert "torch" not in sys.modules
    assert "scipy" not in sys.modules
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8").lower()
    assert "torch" not in pyproject
    assert "scipy" not in pyproject
