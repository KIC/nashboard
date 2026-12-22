"""Mandatory unit tests for kf_nn: reference match, strict causality, gradients, and PSD/rotation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from kf_nn.features import build_multivariate_features, build_single_static_features
from kf_nn.kalman import (
    numpy_reference_multi_kf,
    numpy_reference_single_kf,
    rotate_state_for_pca_refresh,
    run_multivariate_kf,
    run_single_asset_kf,
)
from kf_nn.losses import multivariate_loss, single_asset_loss
from kf_nn.models import MultivariateNet, SingleAssetNet


def _make_synthetic_single(seed: int = 0, T: int = 180):
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0003, 0.015, size=T)
    y = np.cumsum(r)
    close = 100.0 * np.exp(y)
    high = close * np.exp(np.abs(rng.normal(0.0, 0.008, size=T)))
    low = close * np.exp(-np.abs(rng.normal(0.0, 0.008, size=T)))
    vol = rng.uniform(1e6, 5e6, size=T)
    return close, high, low, vol, y, r


def _make_synthetic_multi(seed: int = 1, T: int = 240, N: int = 11, K: int = 3):
    rng = np.random.default_rng(seed)
    loadings = rng.normal(size=(N, K))
    loadings, _ = np.linalg.qr(loadings)
    f_ret = rng.normal(0.0, 0.012, size=(T, K))
    idio = rng.normal(0.0, 0.008, size=(T, N))
    r = f_ret @ loadings.T + idio
    Y = np.cumsum(r, axis=0)
    return Y, r


def test_kf_matches_reference_when_scales_one():
    """(a) Both SingleAssetKF and MultivariateKF match independent NumPy references when scales=1."""
    # --- Single asset ---
    close, high, low, vol, y, _ = _make_synthetic_single(seed=7, T=150)
    y_rel = y - y[0]
    feats, v20, _, _ = build_single_static_features(close, high, low, vol)
    Q0 = np.diag([2e-4, 1e-6])
    R0 = 1.5e-4

    ref = numpy_reference_single_kf(y_rel, Q0, R0, jitter=1e-9)
    out = run_single_asset_kf(
        y=torch.tensor(y_rel[None, :], dtype=torch.float64),
        static_feats=torch.tensor(feats[None, :, :], dtype=torch.float64),
        ewma_var=torch.tensor(v20[None, :], dtype=torch.float64),
        Q0=torch.tensor(Q0[None, :, :], dtype=torch.float64),
        R0=torch.tensor([R0], dtype=torch.float64),
        net=None,
        jitter=1e-9,
    )
    np.testing.assert_allclose(out["nu"][0].numpy(), ref["nu"], atol=1e-11, rtol=1e-10)
    np.testing.assert_allclose(out["S"][0].numpy(), ref["S"], atol=1e-11, rtol=1e-10)
    np.testing.assert_allclose(out["level"][0].numpy(), ref["level"], atol=1e-11, rtol=1e-10)
    np.testing.assert_allclose(out["slope"][0].numpy(), ref["slope"], atol=1e-11, rtol=1e-10)
    np.testing.assert_allclose(out["P_slope"][0].numpy(), ref["P"][:, 1, 1], atol=1e-11, rtol=1e-10)

    # Also verify zero-init SingleAssetNet produces exact same filter trajectory
    net_s = SingleAssetNet(in_dim=feats.shape[1] + 4, hid_dim=32)
    out_n = run_single_asset_kf(
        y=torch.tensor(y_rel[None, :], dtype=torch.float64),
        static_feats=torch.tensor(feats[None, :, :], dtype=torch.float64),
        ewma_var=torch.tensor(v20[None, :], dtype=torch.float64),
        Q0=torch.tensor(Q0[None, :, :], dtype=torch.float64),
        R0=torch.tensor([R0], dtype=torch.float64),
        net=net_s,
        jitter=1e-9,
    )
    np.testing.assert_allclose(out_n["nu"][0].detach().numpy(), ref["nu"], atol=1e-11)
    np.testing.assert_allclose(out_n["slope"][0].detach().numpy(), ref["slope"], atol=1e-11)

    # --- Multivariate ---
    Y, r = _make_synthetic_multi(seed=11, T=190, N=6, K=2)
    Y_rel = Y - Y[0:1]
    mf = build_multivariate_features(r, K=2, W=60, M=20)
    q_lvl0 = np.array([1e-4, 5e-5], dtype=np.float64)
    q_slp0 = np.array([1e-7, 5e-8], dtype=np.float64)
    Q_s0 = np.eye(6, dtype=np.float64) * 5e-5
    R0_m = np.eye(6, dtype=np.float64) * 3e-5
    Phi = np.full(6, 0.95, dtype=np.float64)

    ref_m = numpy_reference_multi_kf(
        Y_rel, mf["lam_seq"], mf["refresh_mask"], q_lvl0, q_slp0, Q_s0, R0_m, Phi, jitter=1e-9
    )
    out_m = run_multivariate_kf(
        Y=torch.tensor(Y_rel[None, :, :], dtype=torch.float64),
        pooled_feats=torch.tensor(mf["pooled_feats"][None, :, :], dtype=torch.float64),
        lam_seq=torch.tensor(mf["lam_seq"][None, :, :, :], dtype=torch.float64),
        refresh_mask=torch.tensor(mf["refresh_mask"][None, :], dtype=torch.bool),
        ewma_var_f=torch.tensor(mf["ewma_var_factors"][None, :, :], dtype=torch.float64),
        idio_var_base=torch.tensor(mf["idio_var_base"][None, :, :], dtype=torch.float64),
        q_lvl0=torch.tensor(q_lvl0, dtype=torch.float64),
        q_slp0=torch.tensor(q_slp0, dtype=torch.float64),
        Q_s0=torch.tensor(Q_s0, dtype=torch.float64),
        R0=torch.tensor(R0_m, dtype=torch.float64),
        Phi=torch.tensor(Phi, dtype=torch.float64),
        net=None,
        jitter=1e-9,
    )
    np.testing.assert_allclose(out_m["nu"][0].numpy(), ref_m["nu"], atol=1e-10, rtol=1e-9)
    np.testing.assert_allclose(out_m["S"][0].numpy(), ref_m["S"], atol=1e-10, rtol=1e-9)
    np.testing.assert_allclose(out_m["mu"][0].numpy(), ref_m["x"][:, :2], atol=1e-10, rtol=1e-9)
    np.testing.assert_allclose(out_m["slope"][0].numpy(), ref_m["x"][:, 2:4], atol=1e-10, rtol=1e-9)
    np.testing.assert_allclose(out_m["spread"][0].numpy(), ref_m["x"][:, 4:], atol=1e-10, rtol=1e-9)


def test_strict_causality():
    """(b) Corrupting/shuffling the future (> t0) leaves every feature and output at <= t0 unchanged."""
    rng = np.random.default_rng(123)
    t0 = 110

    # --- Single asset ---
    c1, h1, l1, v1, y1, _ = _make_synthetic_single(seed=5, T=180)
    c2, h2, l2, v2 = c1.copy(), h1.copy(), l1.copy(), v1.copy()
    perm = rng.permutation(len(c2) - (t0 + 1)) + (t0 + 1)
    c2[t0 + 1 :] = c1[perm] * 3.0
    h2[t0 + 1 :] = h1[perm] * 3.5
    l2[t0 + 1 :] = l1[perm] * 2.5
    v2[t0 + 1 :] = v1[perm] * 10.0

    f1, var1, r1, _ = build_single_static_features(c1, h1, l1, v1, include_flow=True)
    f2, var2, r2, _ = build_single_static_features(c2, h2, l2, v2, include_flow=True)
    np.testing.assert_allclose(f1[: t0 + 1], f2[: t0 + 1], atol=1e-12)
    np.testing.assert_allclose(var1[: t0 + 1], var2[: t0 + 1], atol=1e-12)

    torch.manual_seed(99)
    net_s = SingleAssetNet(in_dim=f1.shape[1] + 4, hid_dim=32)
    # Randomize weights so adaptive scales are genuinely active
    with torch.no_grad():
        net_s.h_q.weight.normal_(0.0, 0.2)
        net_s.h_var.weight.normal_(0.0, 0.2)

    Q0 = torch.tensor([[[1e-4, 0.0], [0.0, 1e-6]]], dtype=torch.float64)
    R0 = torch.tensor([1e-4], dtype=torch.float64)
    y1_r = np.log(c1) - np.log(c1[0])
    y2_r = np.log(c2) - np.log(c2[0])

    with torch.no_grad():
        o1 = run_single_asset_kf(
            torch.tensor(y1_r[None, :]), torch.tensor(f1[None, :, :]), torch.tensor(var1[None, :]), Q0, R0, net_s
        )
        o2 = run_single_asset_kf(
            torch.tensor(y2_r[None, :]), torch.tensor(f2[None, :, :]), torch.tensor(var2[None, :]), Q0, R0, net_s
        )
    for key in ("nu", "S", "level", "slope", "trend_z", "logvar", "z_hat", "tp_logit", "log_scale"):
        np.testing.assert_allclose(o1[key][0, : t0 + 1].numpy(), o2[key][0, : t0 + 1].numpy(), atol=1e-12)

    # --- Multivariate ---
    Y1, r1m = _make_synthetic_multi(seed=9, T=220, N=7, K=3)
    r2m = r1m.copy()
    r2m[t0 + 1 :] = rng.normal(0.05, 0.15, size=r2m[t0 + 1 :].shape)
    Y2 = np.cumsum(r2m, axis=0)

    mf1 = build_multivariate_features(r1m, K=3, W=60, M=15)
    mf2 = build_multivariate_features(r2m, K=3, W=60, M=15)
    np.testing.assert_allclose(mf1["pooled_feats"][: t0 + 1], mf2["pooled_feats"][: t0 + 1], atol=1e-12)
    np.testing.assert_allclose(mf1["lam_seq"][: t0 + 1], mf2["lam_seq"][: t0 + 1], atol=1e-12)
    np.testing.assert_array_equal(mf1["refresh_mask"][: t0 + 1], mf2["refresh_mask"][: t0 + 1])

    net_m = MultivariateNet(in_dim=mf1["pooled_feats"].shape[1] + 2 * 3 + 2, k_factors=3, hid_dim=64)
    with torch.no_grad():
        net_m.h_q.weight.normal_(0.0, 0.15)
        net_m.h_fvol.weight.normal_(0.0, 0.15)
        net_m.h_frho.weight.normal_(0.0, 0.15)
        net_m.h_ivol.weight.normal_(0.0, 0.15)

    q_l = torch.full((3,), 1e-4, dtype=torch.float64)
    q_s = torch.full((3,), 1e-7, dtype=torch.float64)
    Q_s0 = torch.eye(7, dtype=torch.float64) * 5e-5
    R0_m = torch.eye(7, dtype=torch.float64) * 3e-5
    Phi = torch.full((7,), 0.95, dtype=torch.float64)

    with torch.no_grad():
        om1 = run_multivariate_kf(
            torch.tensor(Y1[None, :, :]),
            torch.tensor(mf1["pooled_feats"][None, :, :]),
            torch.tensor(mf1["lam_seq"][None, :, :, :]),
            torch.tensor(mf1["refresh_mask"][None, :], dtype=torch.bool),
            torch.tensor(mf1["ewma_var_factors"][None, :, :]),
            torch.tensor(mf1["idio_var_base"][None, :, :]),
            q_l,
            q_s,
            Q_s0,
            R0_m,
            Phi,
            net_m,
        )
        om2 = run_multivariate_kf(
            torch.tensor(Y2[None, :, :]),
            torch.tensor(mf2["pooled_feats"][None, :, :]),
            torch.tensor(mf2["lam_seq"][None, :, :, :]),
            torch.tensor(mf2["refresh_mask"][None, :], dtype=torch.bool),
            torch.tensor(mf2["ewma_var_factors"][None, :, :]),
            torch.tensor(mf2["idio_var_base"][None, :, :]),
            q_l,
            q_s,
            Q_s0,
            R0_m,
            Phi,
            net_m,
        )
    for key in ("nu", "S", "Sigma_hat", "disp_hat", "z_hat", "trend_z", "mu", "slope", "spread"):
        np.testing.assert_allclose(om1[key][0, : t0 + 1].numpy(), om2[key][0, : t0 + 1].numpy(), atol=1e-12)


def test_gradient_flow_through_filter():
    """(c) Non-zero finite gradients flow through the filter into GRU, h_q, and all forecast heads."""
    # --- Single asset ---
    close, high, low, vol, y, r = _make_synthetic_single(seed=3, T=120)
    feats, v20, _, _ = build_single_static_features(close, high, low, vol)
    net_s = SingleAssetNet(in_dim=feats.shape[1] + 4, hid_dim=32)
    Q0 = torch.tensor([[[1e-4, 0.0], [0.0, 1e-6]]], dtype=torch.float64)
    R0 = torch.tensor([1e-4], dtype=torch.float64)

    out_s = run_single_asset_kf(
        torch.tensor((y - y[0])[None, :]),
        torch.tensor(feats[None, :, :]),
        torch.tensor(v20[None, :]),
        Q0,
        R0,
        net_s,
        L=10,
        h=10,
    )
    rv_fwd = torch.full((1, 120), 2e-3, dtype=torch.float64)
    z_fwd = torch.randn((1, 120), dtype=torch.float64)
    fl = torch.randint(0, 2, (1, 120)).to(torch.float64)
    valid = torch.ones((1, 120), dtype=torch.bool)
    valid[:, -10:] = False

    loss_s, _ = single_asset_loss(
        out_s, rv_fwd, z_fwd, fl, torch.tensor([np.var(r)], dtype=torch.float64), valid,
        weights={"w_nll": 1.0, "w_var": 1.0, "w_trend": 0.5, "w_tp": 0.3, "w_smooth": 0.1, "w_reg": 0.01},
        burn_in=16,
    )
    loss_s.backward()
    for name, p in net_s.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.all(torch.isfinite(p.grad)), f"Non-finite grad for {name}"
        assert float(p.grad.abs().sum()) > 0.0, f"Zero grad for {name}"

    # --- Multivariate ---
    Y, r_m = _make_synthetic_multi(seed=13, T=130, N=6, K=3)
    mf = build_multivariate_features(r_m, K=3, W=40, M=15)
    net_m = MultivariateNet(in_dim=mf["pooled_feats"].shape[1] + 2 * 3 + 2, k_factors=3, hid_dim=64)
    q_l = torch.full((3,), 1e-4, dtype=torch.float64)
    q_s = torch.full((3,), 1e-7, dtype=torch.float64)
    Q_s0 = torch.eye(6, dtype=torch.float64) * 5e-5
    R0_m = torch.eye(6, dtype=torch.float64) * 3e-5
    Phi = torch.full((6,), 0.95, dtype=torch.float64)

    out_m = run_multivariate_kf(
        torch.tensor(Y[None, :, :]),
        torch.tensor(mf["pooled_feats"][None, :, :]),
        torch.tensor(mf["lam_seq"][None, :, :, :]),
        torch.tensor(mf["refresh_mask"][None, :], dtype=torch.bool),
        torch.tensor(mf["ewma_var_factors"][None, :, :]),
        torch.tensor(mf["idio_var_base"][None, :, :]),
        q_l,
        q_s,
        Q_s0,
        R0_m,
        Phi,
        net_m,
        L=10,
    )
    h = 5
    r_stack = torch.zeros((1, 130, h, 6), dtype=torch.float64)
    for t in range(130 - h):
        r_stack[0, t] = torch.tensor(r_m[t + 1 : t + h + 1])
    disp_fwd = torch.full((1, 130), 0.01, dtype=torch.float64)
    zf_fwd = torch.randn((1, 130, 3), dtype=torch.float64)
    var_f = torch.full((1, 3), 1e-4, dtype=torch.float64)
    valid_m = torch.ones((1, 130), dtype=torch.bool)
    valid_m[:, -h:] = False

    loss_m, _ = multivariate_loss(
        out_m, r_stack, disp_fwd, zf_fwd, var_f, valid_m,
        weights={"w_nll": 1.0, "w_cov": 0.5, "w_pv": 1.0, "w_disp": 0.5, "w_trend": 0.5, "w_smooth": 0.1, "w_reg": 0.01},
        h=h,
        burn_in=16,
    )
    loss_m.backward()
    for name, p in net_m.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.all(torch.isfinite(p.grad)), f"Non-finite grad for {name}"
        assert float(p.grad.abs().sum()) > 0.0, f"Zero grad for {name}"


def test_covariance_psd_and_pca_refresh_continuity():
    """(d) Sigma_hat stays symmetric PD under extreme inputs; PCA basis rotation preserves H @ x."""
    N, K = 8, 3
    rng = np.random.default_rng(42)
    L_old, _ = np.linalg.qr(rng.normal(size=(N, K)))
    L_new, _ = np.linalg.qr(rng.normal(size=(N, K)))

    mu = rng.normal(size=(K,))
    b = rng.normal(size=(K,))
    s = rng.normal(size=(N,))
    x = np.concatenate([mu, b, s])
    P = np.eye(2 * K + N, dtype=np.float64) * 0.1

    y_old = L_old @ mu + s
    x_rot, P_rot = rotate_state_for_pca_refresh(
        torch.tensor(x[None, :]),
        torch.tensor(P[None, :, :]),
        torch.tensor(L_old[None, :, :]),
        torch.tensor(L_new[None, :, :]),
        K=K,
        N=N,
        jitter=1e-9,
    )
    mu_n = x_rot[0, :K].numpy()
    s_n = x_rot[0, 2 * K :].numpy()
    y_new = L_new @ mu_n + s_n
    np.testing.assert_allclose(y_new, y_old, atol=1e-12)
    eigs_p = np.linalg.eigvalsh(P_rot[0].numpy())
    assert eigs_p.min() > 0.0

    # Extreme network outputs still yield strictly symmetric PD Sigma_hat
    Y, r_m = _make_synthetic_multi(seed=77, T=100, N=N, K=K)
    mf = build_multivariate_features(r_m, K=K, W=30, M=10)
    net_m = MultivariateNet(in_dim=mf["pooled_feats"].shape[1] + 2 * K + 2, k_factors=K, hid_dim=64)
    with torch.no_grad():
        net_m.h_q.bias.fill_(5.0)
        net_m.h_fvol.bias.fill_(-5.0)
        net_m.h_frho.bias.fill_(10.0)
        net_m.h_ivol.bias.fill_(-5.0)
    out_m = run_multivariate_kf(
        torch.tensor(Y[None, :, :]),
        torch.tensor(mf["pooled_feats"][None, :, :]),
        torch.tensor(mf["lam_seq"][None, :, :, :]),
        torch.tensor(mf["refresh_mask"][None, :], dtype=torch.bool),
        torch.tensor(mf["ewma_var_factors"][None, :, :]),
        torch.tensor(mf["idio_var_base"][None, :, :]),
        torch.full((K,), 1e-4, dtype=torch.float64),
        torch.full((K,), 1e-7, dtype=torch.float64),
        torch.eye(N, dtype=torch.float64) * 5e-5,
        torch.eye(N, dtype=torch.float64) * 3e-5,
        torch.full((N,), 0.99, dtype=torch.float64),
        net_m,
    )
    sigs = out_m["Sigma_hat"][0].detach().numpy()
    for t in range(sigs.shape[0]):
        s_t = sigs[t]
        np.testing.assert_allclose(s_t, s_t.T, atol=1e-12)
        assert np.linalg.eigvalsh(s_t).min() > 0.0


def test_vol_rescaled_cov_causality_psd_and_marginal_vols():
    """(e) D_t-rescaled correlation-PCA covariance is causal, strictly PD, and preserves marginal vol ratios."""
    rng = np.random.default_rng(2026)
    T, N, K = 200, 6, 2
    t0 = 120
    # Construct correlated returns where assets [3,4,5] have 2x volatility of assets [0,1,2]
    scales = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0], dtype=np.float64)
    common = rng.normal(0.0, 0.01, size=(T, 1))
    idio = rng.normal(0.0, 0.008, size=(T, N))
    r1 = (common + idio) * scales[None, :]
    Y1 = np.cumsum(r1, axis=0)

    r2 = r1.copy()
    r2[t0 + 1 :] = rng.normal(0.05, 0.12, size=r2[t0 + 1 :].shape)
    Y2 = np.cumsum(r2, axis=0)

    mf1 = build_multivariate_features(r1, K=K, W=50, M=15)
    mf2 = build_multivariate_features(r2, K=K, W=50, M=15)
    for k in ("asset_vol_base", "ewma_var_f_corr", "idio_var_corr"):
        np.testing.assert_allclose(mf1[k][: t0 + 1], mf2[k][: t0 + 1], atol=1e-12)

    net = MultivariateNet(in_dim=mf1["pooled_feats"].shape[1] + 2 * K + 2, k_factors=K, hid_dim=64)
    with torch.no_grad():
        net.h_q.weight.normal_(0.0, 0.15)
        net.h_fvol.weight.normal_(0.0, 0.15)
        net.h_frho.weight.normal_(0.0, 0.15)
        net.h_ivol.weight.normal_(0.0, 0.15)

    q_l = torch.full((K,), 1e-4, dtype=torch.float64)
    q_s = torch.full((K,), 1e-7, dtype=torch.float64)
    Q_s0 = torch.eye(N, dtype=torch.float64) * 5e-5
    R0_m = torch.eye(N, dtype=torch.float64) * 3e-5
    Phi = torch.full((N,), 0.95, dtype=torch.float64)

    with torch.no_grad():
        o1 = run_multivariate_kf(
            torch.tensor(Y1[None, :, :]),
            torch.tensor(mf1["pooled_feats"][None, :, :]),
            torch.tensor(mf1["lam_seq"][None, :, :, :]),
            torch.tensor(mf1["refresh_mask"][None, :], dtype=torch.bool),
            torch.tensor(mf1["ewma_var_f_corr"][None, :, :]),
            torch.tensor(mf1["idio_var_corr"][None, :, :]),
            q_l, q_s, Q_s0, R0_m, Phi, net,
            asset_vol_base=torch.tensor(mf1["asset_vol_base"][None, :, :]),
        )
        o2 = run_multivariate_kf(
            torch.tensor(Y2[None, :, :]),
            torch.tensor(mf2["pooled_feats"][None, :, :]),
            torch.tensor(mf2["lam_seq"][None, :, :, :]),
            torch.tensor(mf2["refresh_mask"][None, :], dtype=torch.bool),
            torch.tensor(mf2["ewma_var_f_corr"][None, :, :]),
            torch.tensor(mf2["idio_var_corr"][None, :, :]),
            q_l, q_s, Q_s0, R0_m, Phi, net,
            asset_vol_base=torch.tensor(mf2["asset_vol_base"][None, :, :]),
        )
    np.testing.assert_allclose(o1["Sigma_hat"][0, : t0 + 1].numpy(), o2["Sigma_hat"][0, : t0 + 1].numpy(), atol=1e-12)
    np.testing.assert_allclose(o1["disp_hat"][0, : t0 + 1].numpy(), o2["disp_hat"][0, : t0 + 1].numpy(), atol=1e-12)

    # Check PD and marginal vol preservation (~4x variance ratio for 2x vol assets!)
    sigs = o1["Sigma_hat"][0].numpy()
    for t in range(sigs.shape[0]):
        s_t = sigs[t]
        np.testing.assert_allclose(s_t, s_t.T, atol=1e-12)
        assert np.linalg.eigvalsh(s_t).min() > 0.0
    diag_mean = np.mean(np.diagonal(sigs[60:], axis1=1, axis2=2), axis=0)
    var_ratio = float(np.mean(diag_mean[3:]) / np.mean(diag_mean[:3]))
    assert 3.0 < var_ratio < 5.2, f"Expected ~4x marginal variance ratio, got {var_ratio:.2f}"

