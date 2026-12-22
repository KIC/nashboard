"""Strictly causal econometric baselines for variance, covariance, and trend strength."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf


# ---------- Univariate Variance Baselines ----------


def ewma_variance_forecast(r: np.ndarray, lam: float, h: int, floor: float = 1e-10) -> np.ndarray:
    """RiskMetrics EWMA(lambda) multi-step h-bar variance forecast (strictly causal <= t)."""
    n = len(r)
    v = np.full(n, np.nan, dtype=np.float64)
    state = np.nan
    for t in range(n):
        val = r[t]
        if np.isfinite(val):
            r2 = val * val
            state = max(r2, floor) if not np.isfinite(state) else (lam * state + (1.0 - lam) * r2)
        if np.isfinite(state):
            v[t] = max(state, floor)
    return h * v


def fit_garch11(r_train: np.ndarray) -> tuple[float, float, float]:
    """Fit GARCH(1,1) via Gaussian MLE on training returns only (Rule R1)."""
    rc = r_train[np.isfinite(r_train)]
    var0 = max(float(np.var(rc)), 1e-8)
    # Work in scaled units (variance ~ 1) for crisp optimizer conditioning
    rs = rc / np.sqrt(var0)
    r2 = rs * rs

    def nll(params: np.ndarray) -> float:
        alpha = float(params[0])
        beta = float(params[1])
        if alpha <= 1e-5 or beta <= 1e-5 or alpha + beta >= 0.999:
            return 1e9
        omega = max(1.0 - alpha - beta, 1e-6)
        s2 = 1.0
        loss = 0.0
        for t in range(1, len(r2)):
            s2 = omega + alpha * r2[t - 1] + beta * s2
            loss += np.log(s2) + r2[t] / s2
        return 0.5 * loss / max(len(r2) - 1, 1)

    res = minimize(
        nll,
        x0=np.array([0.07, 0.90]),
        method="Nelder-Mead",
        options={"maxiter": 140, "xatol": 5e-4, "fatol": 5e-5},
    )
    a, b = float(res.x[0]), float(res.x[1])
    if a <= 1e-5 or b <= 1e-5 or a + b >= 0.999:
        a, b = 0.07, 0.90
    omega_real = max(var0 * (1.0 - a - b), 1e-10)
    return omega_real, a, b


def garch11_forecast(
    r: np.ndarray,
    omega: float,
    alpha: float,
    beta: float,
    h: int,
    floor: float = 1e-10,
) -> np.ndarray:
    """Exact analytic h-step cumulative variance forecast sum_{k=1..h} sigma^2_{t+k|t}."""
    n = len(r)
    persist = alpha + beta
    v_lr = omega / max(1.0 - persist, 1e-6)
    s2 = v_lr
    out = np.full(n, np.nan, dtype=np.float64)
    # Multi-step sum factor: sum_{k=1..h} persist^{k-1}
    if abs(1.0 - persist) < 1e-6:
        sum_p = float(h)
    else:
        sum_p = (1.0 - persist**h) / (1.0 - persist)

    for t in range(n):
        val = r[t]
        r_prev = val if np.isfinite(val) else 0.0
        # 1-step ahead forecast sigma^2_{t+1|t}
        s2_next = max(omega + alpha * (r_prev * r_prev) + beta * s2, floor)
        s2 = s2_next
        out[t] = max(h * v_lr + (s2_next - v_lr) * sum_p, floor)
    return out


def fit_gjr_garch11(r_train: np.ndarray) -> tuple[float, float, float, float]:
    """Fit asymmetric GJR-GARCH(1,1) via Gaussian MLE on training returns only."""
    rc = r_train[np.isfinite(r_train)]
    var0 = max(float(np.var(rc)), 1e-8)
    rs = rc / np.sqrt(var0)
    r2 = rs * rs
    neg = (rs < 0.0).astype(np.float64)

    def nll(params: np.ndarray) -> float:
        alpha, gamma, beta = float(params[0]), float(params[1]), float(params[2])
        persist = alpha + 0.5 * gamma + beta
        if alpha < 1e-5 or gamma < 0.0 or beta < 1e-5 or persist >= 0.999:
            return 1e9
        omega = max(1.0 - persist, 1e-6)
        s2 = 1.0
        loss = 0.0
        for t in range(1, len(r2)):
            s2 = omega + (alpha + gamma * neg[t - 1]) * r2[t - 1] + beta * s2
            loss += np.log(s2) + r2[t] / s2
        return 0.5 * loss / max(len(r2) - 1, 1)

    res = minimize(
        nll,
        x0=np.array([0.02, 0.10, 0.90]),
        method="Nelder-Mead",
        options={"maxiter": 180, "xatol": 5e-4, "fatol": 5e-5},
    )
    a, g, b = float(res.x[0]), float(res.x[1]), float(res.x[2])
    persist = a + 0.5 * g + b
    if a < 1e-5 or g < 0.0 or b < 1e-5 or persist >= 0.999:
        a, g, b = 0.02, 0.10, 0.90
        persist = a + 0.5 * g + b
    omega_real = max(var0 * (1.0 - persist), 1e-10)
    return omega_real, a, g, b


def gjr_garch11_forecast(
    r: np.ndarray,
    omega: float,
    alpha: float,
    gamma: float,
    beta: float,
    h: int,
    floor: float = 1e-10,
) -> np.ndarray:
    """Exact analytic h-step cumulative variance forecast for GJR-GARCH(1,1)."""
    n = len(r)
    persist = alpha + 0.5 * gamma + beta
    v_lr = omega / max(1.0 - persist, 1e-6)
    s2 = v_lr
    out = np.full(n, np.nan, dtype=np.float64)
    sum_p = float(h) if abs(1.0 - persist) < 1e-6 else (1.0 - persist**h) / (1.0 - persist)

    for t in range(n):
        val = r[t]
        if np.isfinite(val):
            ind = 1.0 if val < 0.0 else 0.0
            s2_next = max(omega + (alpha + gamma * ind) * (val * val) + beta * s2, floor)
        else:
            s2_next = max(omega + persist * s2, floor)
        s2 = s2_next
        out[t] = max(h * v_lr + (s2_next - v_lr) * sum_p, floor)
    return out


def _har_design(r: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    r_c = np.where(np.isfinite(r), r, 0.0)
    r2 = r_c * r_c
    s = pd.Series(r2)
    rv_d = r2
    rv_w = s.rolling(5, min_periods=1).mean().to_numpy(dtype=np.float64)
    rv_m = s.rolling(22, min_periods=1).mean().to_numpy(dtype=np.float64)
    X = np.stack([np.log(np.maximum(rv_d, eps)), np.log(np.maximum(rv_w, eps)), np.log(np.maximum(rv_m, eps))], axis=1)
    return X


def fit_har_rv(
    r_train: np.ndarray,
    rv_fwd_train: np.ndarray,
    eps: float = 1e-10,
) -> tuple[np.ndarray, float]:
    """Fit log-HAR-RV(1, 5, 22) by OLS with Jensen bias correction exp(pred + 0.5*resid_var)."""
    X = _har_design(r_train, eps=eps)
    valid = np.isfinite(rv_fwd_train) & (rv_fwd_train > eps) & np.all(np.isfinite(X), axis=1)
    valid[:25] = False
    if int(np.sum(valid)) < 30:
        return np.array([np.log(1e-4), 0.1, 0.3, 0.5], dtype=np.float64), 0.0
    Xd = np.column_stack([np.ones(int(np.sum(valid))), X[valid]])
    y = np.log(rv_fwd_train[valid])
    # Tiny ridge for numerical safety
    reg = np.diag([0.0, 1e-3, 1e-3, 1e-3])
    coef = np.linalg.solve(Xd.T @ Xd + reg, Xd.T @ y)
    resid = y - Xd @ coef
    resid_var = float(np.var(resid))
    return coef, min(resid_var, 2.0)


def har_rv_forecast(r: np.ndarray, coef: np.ndarray, resid_var: float, eps: float = 1e-10) -> np.ndarray:
    """Predict h-bar variance from fitted log-HAR-RV model."""
    X = _har_design(r, eps=eps)
    Xd = np.column_stack([np.ones(len(r)), X])
    log_pred = np.clip(Xd @ coef + 0.5 * resid_var, -22.0, 2.0)
    return np.exp(log_pred)


# ---------- Trend Baselines ----------


def ema_slope_z(y: np.ndarray, ewma_var20: np.ndarray, fast: int = 10, slow: int = 40, L: int = 21) -> np.ndarray:
    """Normalized EMA spread trend-strength baseline (strictly causal)."""
    s = pd.Series(y)
    ema_f = s.ewm(span=fast, adjust=False).mean().to_numpy(dtype=np.float64)
    ema_s = s.ewm(span=slow, adjust=False).mean().to_numpy(dtype=np.float64)
    denom = np.sqrt(np.maximum(ewma_var20, 1e-10)) * np.sqrt(L)
    return np.clip((ema_f - ema_s) / denom, -5.0, 5.0)


def momentum_20_60_z(y: np.ndarray, ewma_var20: np.ndarray) -> np.ndarray:
    """Combined 20d/60d volatility-scaled momentum baseline (strictly causal)."""
    s = pd.Series(y)
    sig = np.sqrt(np.maximum(ewma_var20, 1e-10))
    m20 = (s - s.shift(20)).to_numpy(dtype=np.float64) / (np.sqrt(20.0) * sig)
    m60 = (s - s.shift(60)).to_numpy(dtype=np.float64) / (np.sqrt(60.0) * sig)
    return np.clip(np.nan_to_num(0.5 * (m20 + m60), nan=0.0), -5.0, 5.0)


# ---------- Multivariate Covariance Baselines ----------


def ewma_cov_seq(r_mat: np.ndarray, lam: float = 0.94, jitter: float = 1e-9) -> np.ndarray:
    """Strictly causal RiskMetrics EWMA covariance matrix sequence (T, N, N)."""
    T, N = r_mat.shape
    rc = np.nan_to_num(r_mat, nan=0.0).astype(np.float64)
    out = np.zeros((T, N, N), dtype=np.float64)
    cov = np.cov(rc[: min(T, 30)], rowvar=False) if T >= 5 else np.eye(N) * 1e-4
    if cov.ndim == 0:
        cov = np.eye(N) * 1e-4
    eye_n = np.eye(N, dtype=np.float64)
    for t in range(T):
        rt = rc[t : t + 1]
        if t == 0:
            cov = rt.T @ rt + eye_n * 1e-6
        else:
            cov = lam * cov + (1.0 - lam) * (rt.T @ rt)
        cov_s = 0.5 * (cov + cov.T) + jitter * eye_n
        out[t] = cov_s
    return out


def rolling_pca_cov_seq(
    r_mat: np.ndarray,
    W: int = 126,
    K: int = 3,
    jitter: float = 1e-9,
) -> np.ndarray:
    """Strictly causal rolling K-factor PCA covariance sequence (T, N, N)."""
    T, N = r_mat.shape
    rc = np.nan_to_num(r_mat, nan=0.0).astype(np.float64)
    out = np.zeros((T, N, N), dtype=np.float64)
    eye_n = np.eye(N, dtype=np.float64)
    last_cov = np.eye(N, dtype=np.float64) * 1e-4
    for t in range(T):
        if t >= max(W - 1, 20):
            win = rc[t - W + 1 : t + 1]
            mu = np.mean(win, axis=0, keepdims=True)
            xc = win - mu
            samp = (xc.T @ xc) / max(len(win) - 1, 1)
            samp = 0.5 * (samp + samp.T)
            evals, evecs = np.linalg.eigh(samp)
            order = np.argsort(evals)[::-1]
            ev_top = np.maximum(evals[order[:K]], 1e-10)
            U_top = evecs[:, order[:K]]
            fac_cov = U_top @ np.diag(ev_top) @ U_top.T
            idio_diag = np.maximum(np.diag(samp) - np.diag(fac_cov), 1e-10)
            last_cov = 0.5 * (fac_cov + fac_cov.T) + np.diag(idio_diag) + jitter * eye_n
        elif t >= 10:
            win = rc[: t + 1]
            samp = np.cov(win, rowvar=False)
            last_cov = 0.5 * (samp + samp.T) + jitter * eye_n
        out[t] = last_cov
    return out


def ledoit_wolf_cov_seq(
    r_mat: np.ndarray,
    W: int = 126,
    refit_every: int = 5,
    jitter: float = 1e-9,
) -> np.ndarray:
    """Strictly causal rolling Ledoit-Wolf shrinkage covariance sequence (T, N, N)."""
    T, N = r_mat.shape
    rc = np.nan_to_num(r_mat, nan=0.0).astype(np.float64)
    out = np.zeros((T, N, N), dtype=np.float64)
    eye_n = np.eye(N, dtype=np.float64)
    last_cov = np.eye(N, dtype=np.float64) * 1e-4
    lw = LedoitWolf(assume_centered=True)
    for t in range(T):
        if t >= max(W - 1, 20) and (t == W - 1 or t % refit_every == 0):
            win = rc[t - W + 1 : t + 1]
            try:
                lw.fit(win)
                c = lw.covariance_
                last_cov = 0.5 * (c + c.T) + jitter * eye_n
            except Exception:
                pass
        elif t >= 10 and t < W - 1:
            samp = np.cov(rc[: t + 1], rowvar=False)
            last_cov = 0.5 * (samp + samp.T) + jitter * eye_n
        out[t] = last_cov
    return out
