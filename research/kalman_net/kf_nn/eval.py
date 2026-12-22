"""Statistical evaluation harness: HAC tests, DM, MZ R2, QLIKE, NIS, Ljung-Box, ROC AUC, min-var."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score


def newey_west_tstat(x: np.ndarray, max_lag: int = 20) -> tuple[float, float, float]:
    """Compute sample mean, Newey-West HAC standard error, and t-statistic."""
    xc = np.asarray(x, dtype=np.float64)
    xc = xc[np.isfinite(xc)]
    n = len(xc)
    if n < 10:
        return np.nan, np.nan, np.nan
    mu = float(np.mean(xc))
    e = xc - mu
    lag = min(max_lag, max(1, n // 5))
    gamma0 = float(np.dot(e, e) / n)
    var_lr = gamma0
    for l_i in range(1, lag + 1):
        w = 1.0 - l_i / (lag + 1.0)
        cov = float(np.dot(e[l_i:], e[:-l_i]) / n)
        var_lr += 2.0 * w * cov
    se = float(np.sqrt(max(var_lr, 1e-18) / n))
    tstat = mu / se if se > 0 else np.nan
    return mu, se, tstat


def diebold_mariano_test(loss_model: np.ndarray, loss_base: np.ndarray, h: int = 21) -> dict[str, float]:
    """Diebold-Mariano test comparing loss_model vs loss_base (negative diff => model better)."""
    m = np.asarray(loss_model, dtype=np.float64)
    b = np.asarray(loss_base, dtype=np.float64)
    ok = np.isfinite(m) & np.isfinite(b)
    if int(np.sum(ok)) < 20:
        return {"dm_stat": np.nan, "p_two": np.nan, "p_better": np.nan, "mean_diff": np.nan, "n": int(np.sum(ok))}
    d = m[ok] - b[ok]
    mu, _se, tstat = newey_west_tstat(d, max_lag=max(1, h - 1))
    if not np.isfinite(tstat):
        return {"dm_stat": np.nan, "p_two": np.nan, "p_better": np.nan, "mean_diff": mu, "n": int(len(d))}
    p_two = float(2.0 * stats.norm.sf(abs(tstat)))
    p_better = float(stats.norm.cdf(tstat))  # P(model loss < base loss)
    return {"dm_stat": float(tstat), "p_two": p_two, "p_better": p_better, "mean_diff": float(mu), "n": int(len(d))}


def qlike_np(rv: np.ndarray, s2: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    rv_c = np.maximum(np.asarray(rv, dtype=np.float64), eps)
    s2_c = np.maximum(np.asarray(s2, dtype=np.float64), eps)
    r = rv_c / s2_c
    return r - np.log(r) - 1.0


def mincer_zarnowitz_r2(rv: np.ndarray, s2_hat: np.ndarray) -> dict[str, float]:
    """Mincer-Zarnowitz R^2 in both level space and log space."""
    ok = np.isfinite(rv) & np.isfinite(s2_hat) & (rv > 1e-10) & (s2_hat > 1e-10)
    if int(np.sum(ok)) < 20:
        return {"mz_r2_lvl": np.nan, "mz_r2_log": np.nan, "mz_slope_log": np.nan, "mz_intercept_log": np.nan}
    y = rv[ok]
    x = s2_hat[ok]
    # Level regression y ~ a + b*x
    r_lvl = np.corrcoef(y, x)[0, 1]
    r2_lvl = float(r_lvl * r_lvl) if np.isfinite(r_lvl) else np.nan
    # Log regression log(y) ~ a + b*log(x)
    ly, lx = np.log(y), np.log(x)
    vx = float(np.var(lx))
    if vx < 1e-12:
        return {"mz_r2_lvl": r2_lvl, "mz_r2_log": np.nan, "mz_slope_log": np.nan, "mz_intercept_log": np.nan}
    slope = float(np.cov(lx, ly, ddof=0)[0, 1] / vx)
    intercept = float(np.mean(ly) - slope * np.mean(lx))
    r_log = np.corrcoef(ly, lx)[0, 1]
    r2_log = float(r_log * r_log) if np.isfinite(r_log) else np.nan
    return {
        "mz_r2_lvl": r2_lvl,
        "mz_r2_log": r2_log,
        "mz_slope_log": slope,
        "mz_intercept_log": intercept,
    }


def ljung_box_stat(z: np.ndarray, lags: int = 10) -> tuple[float, float]:
    """Ljung-Box Q statistic and p-value testing autocorrelation of standardized innovations."""
    zc = np.asarray(z, dtype=np.float64)
    zc = zc[np.isfinite(zc)]
    n = len(zc)
    if n <= lags + 5:
        return np.nan, np.nan
    zc = zc - np.mean(zc)
    denom = float(np.dot(zc, zc))
    if denom < 1e-15:
        return np.nan, np.nan
    q = 0.0
    for k in range(1, lags + 1):
        rk = float(np.dot(zc[k:], zc[:-k]) / denom)
        q += (rk * rk) / float(n - k)
    q *= float(n * (n + 2))
    pval = float(stats.chi2.sf(q, df=lags))
    return float(q), pval


def eval_filter_diagnostics(nu: np.ndarray, S: np.ndarray) -> dict[str, float]:
    """Single-asset filter calibration metrics: NIS, Ljung-Box, 1-step Gaussian NLL."""
    ok = np.isfinite(nu) & np.isfinite(S) & (S > 1e-12)
    if int(np.sum(ok)) < 20:
        return {"mean_nis": np.nan, "nis_in_05_15": np.nan, "lb_q": np.nan, "lb_p": np.nan, "nll_1step": np.nan}
    n_c = nu[ok]
    s_c = S[ok]
    z = n_c / np.sqrt(s_c)
    nis = z * z
    q, p = ljung_box_stat(z, lags=10)
    nll = float(np.mean(0.5 * (np.log(s_c) + nis)))
    return {
        "mean_nis": float(np.mean(nis)),
        "median_nis": float(np.median(nis)),
        "nis_in_05_15": float(np.mean((nis >= 0.5) & (nis <= 1.5))),
        "lb_q": q,
        "lb_p": p,
        "nll_1step": nll,
    }


def eval_multi_filter_diagnostics(nu: np.ndarray, S: np.ndarray) -> dict[str, float]:
    """Multivariate filter diagnostics: mean NIS/N, 1-step Gaussian NLL/N, Ljung-Box on mean z."""
    T, N = nu.shape
    nis_list = []
    nll_list = []
    z_mean_list = []
    for t in range(T):
        if not np.all(np.isfinite(nu[t])) or not np.all(np.isfinite(S[t])):
            continue
        try:
            L = np.linalg.cholesky(S[t])
            logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
            z = np.linalg.solve(L, nu[t])
            nis_list.append(float(np.dot(z, z)) / float(N))
            nll_list.append(0.5 * (logdet + float(np.dot(z, z))) / float(N))
            z_mean_list.append(float(np.mean(z)))
        except np.linalg.LinAlgError:
            continue
    if len(nis_list) < 20:
        return {"mean_nis": np.nan, "nll_1step": np.nan, "lb_q": np.nan, "lb_p": np.nan}
    q, p = ljung_box_stat(np.array(z_mean_list), lags=10)
    return {
        "mean_nis": float(np.mean(nis_list)),
        "median_nis": float(np.median(nis_list)),
        "nll_1step": float(np.mean(nll_list)),
        "lb_q": q,
        "lb_p": p,
    }


def eval_variance_metrics(rv_fwd: np.ndarray, s2_hat: np.ndarray, base_s2: np.ndarray | None = None, h: int = 21) -> dict[str, float]:
    ok = np.isfinite(rv_fwd) & np.isfinite(s2_hat) & (rv_fwd > 1e-10) & (s2_hat > 1e-10)
    if int(np.sum(ok)) < 20:
        return {"qlike": np.nan, "log_mse": np.nan, "mz_r2_lvl": np.nan, "mz_r2_log": np.nan, "n": int(np.sum(ok))}
    ql = qlike_np(rv_fwd[ok], s2_hat[ok])
    lmse = float(np.mean((np.log(rv_fwd[ok]) - np.log(s2_hat[ok])) ** 2))
    mz = mincer_zarnowitz_r2(rv_fwd[ok], s2_hat[ok])
    out = {
        "qlike": float(np.mean(ql)),
        "log_mse": lmse,
        "corr_log": float(np.corrcoef(np.log(rv_fwd[ok]), np.log(s2_hat[ok]))[0, 1]),
        "n": int(np.sum(ok)),
        **mz,
    }
    if base_s2 is not None:
        ok2 = ok & np.isfinite(base_s2) & (base_s2 > 1e-10)
        if int(np.sum(ok2)) >= 20:
            dm = diebold_mariano_test(qlike_np(rv_fwd[ok2], s2_hat[ok2]), qlike_np(rv_fwd[ok2], base_s2[ok2]), h=h)
            out["dm_stat"] = dm["dm_stat"]
            out["dm_p_better"] = dm["p_better"]
            out["dm_mean_diff"] = dm["mean_diff"]
    return out


def eval_trend_metrics(
    pred_z: np.ndarray,
    z_fwd: np.ndarray,
    slope: np.ndarray | None = None,
    r: np.ndarray | None = None,
    y: np.ndarray | None = None,
    level: np.ndarray | None = None,
    h: int = 21,
) -> dict[str, float]:
    ok = np.isfinite(pred_z) & np.isfinite(z_fwd)
    if int(np.sum(ok)) < 30:
        return {"rank_ic": np.nan, "pearson_ic": np.nan, "hit_rate": np.nan, "n": int(np.sum(ok))}
    pz = pred_z[ok]
    zf = z_fwd[ok]
    sp_r = float(stats.spearmanr(pz, zf).statistic)
    pe_r = float(np.corrcoef(pz, zf)[0, 1]) if np.std(pz) > 1e-12 else 0.0
    hit = float(np.mean(np.sign(pz) == np.sign(zf)))
    # Top/bottom |z| decile hit rate
    abs_p = np.abs(pz)
    q90 = float(np.quantile(abs_p, 0.90))
    hi_mask = abs_p >= q90
    hit_top_dec = float(np.mean(np.sign(pz[hi_mask]) == np.sign(zf[hi_mask]))) if np.any(hi_mask) else np.nan
    out = {
        "rank_ic": sp_r,
        "pearson_ic": pe_r,
        "hit_rate": hit,
        "hit_rate_top_decile": hit_top_dec,
        "n": int(np.sum(ok)),
    }
    if slope is not None and r is not None:
        slp_ok = np.isfinite(slope)
        if int(np.sum(slp_ok)) > 20:
            sc = slope[slp_ok]
            sgn = np.sign(sc)
            flips = np.sum((sgn[1:] != sgn[:-1]) & (sgn[1:] != 0) & (sgn[:-1] != 0))
            out["turnover_per_100"] = float(100.0 * flips / max(len(sc) - 1, 1))
            r_sd = max(float(np.nanstd(r)), 1e-8)
            out["smoothness"] = float(np.std(np.diff(sc)) / r_sd)
    if y is not None and level is not None:
        yk = np.isfinite(y) & np.isfinite(level)
        if int(np.sum(yk)) > 20:
            out["tracking_rmse"] = float(np.sqrt(np.mean((y[yk] - level[yk]) ** 2)))
    return out


def eval_turning_point_metrics(tp_logit: np.ndarray, flip_label: np.ndarray) -> dict[str, float]:
    ok = np.isfinite(tp_logit) & np.isfinite(flip_label)
    if int(np.sum(ok)) < 50:
        return {"auc": np.nan, "pos_rate": np.nan, "n": int(np.sum(ok))}
    y = flip_label[ok].astype(int)
    p = tp_logit[ok]
    if len(np.unique(y)) < 2:
        return {"auc": np.nan, "pos_rate": float(np.mean(y)), "n": int(len(y))}
    auc = float(roc_auc_score(y, p))
    prob = 1.0 / (1.0 + np.exp(-np.clip(p, -20.0, 20.0)))
    pred = (prob >= float(np.quantile(prob, 1.0 - max(np.mean(y), 0.05)))).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {
        "auc": auc,
        "pos_rate": float(np.mean(y)),
        "precision": float(prec),
        "recall": float(rec),
        "n": int(len(y)),
    }


def generate_eval_portfolios(N: int, n_dirichlet: int = 500, n_rand: int = 500, seed: int = 2026) -> np.ndarray:
    """Fixed-seed 1,000 random portfolios (500 Dirichlet long-only + 500 unit-norm long-short)."""
    rng = np.random.default_rng(seed)
    w_dir = rng.dirichlet(np.ones(N), size=n_dirichlet)
    g = rng.normal(0.0, 1.0, size=(n_rand, N))
    w_rand = g / np.linalg.norm(g, axis=1, keepdims=True)
    return np.vstack([w_dir, w_rand]).astype(np.float64)


def eval_covariance_random_portfolios(
    Sigma_seq: np.ndarray,
    r_mat: np.ndarray,
    W_eval: np.ndarray,
    h: int = 21,
) -> tuple[float, np.ndarray]:
    """Compute average QLIKE across 1,000 fixed random portfolios over time."""
    T, N = r_mat.shape
    ql_t = np.full(T, np.nan, dtype=np.float64)
    for t in range(T - h):
        r_win = r_mat[t + 1 : t + h + 1]
        if not np.all(np.isfinite(r_win)) or not np.all(np.isfinite(Sigma_seq[t])):
            continue
        pr = r_win @ W_eval.T  # (h, P)
        rv_p = np.sum(pr * pr, axis=0)  # (P,)
        pv_hat = float(h) * np.einsum("pn,ni,pi->p", W_eval, Sigma_seq[t], W_eval)
        ql_t[t] = float(np.mean(qlike_np(rv_p, pv_hat)))
    return float(np.nanmean(ql_t)), ql_t


def solve_minvar_weights(Sigma: np.ndarray, long_only: bool = True) -> np.ndarray:
    """Compute minimum-variance portfolio weights (unconstrained closed-form or long-only QP)."""
    N = Sigma.shape[0]
    S = 0.5 * (Sigma + Sigma.T) + 1e-9 * np.eye(N)
    if not long_only:
        ones = np.ones(N, dtype=np.float64)
        inv_s_1 = np.linalg.solve(S, ones)
        return inv_s_1 / float(np.dot(ones, inv_s_1))

    w0 = np.full(N, 1.0 / N, dtype=np.float64)
    res = minimize(
        lambda w: float(w @ S @ w),
        w0,
        jac=lambda w: 2.0 * (S @ w),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * N,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(N)}],
        options={"ftol": 1e-10, "maxiter": 200},
    )
    if res.success and np.all(np.isfinite(res.x)):
        w = np.maximum(res.x, 0.0)
        return w / max(float(np.sum(w)), 1e-12)
    return w0


def backtest_minvar_portfolio(
    dates: pd.DatetimeIndex,
    Sigma_seq: np.ndarray,
    r_mat: np.ndarray,
    valid_mask: np.ndarray,
    rebalance_every: int = 5,
    cost_bps: float = 5.0,
    long_only: bool = True,
) -> dict[str, float | pd.Series]:
    """Causal 1-day-lagged min-var portfolio backtest with transaction costs."""
    T, N = r_mat.shape
    simple_r = np.expm1(np.clip(np.nan_to_num(r_mat, nan=0.0), -0.95, 3.0))
    w_curr = np.full(N, 1.0 / N, dtype=np.float64)
    port_rets = []
    port_dates = []
    turnovers = []

    eval_idx = np.where(valid_mask)[0]
    if len(eval_idx) < 20:
        return {"ann_ret": np.nan, "ann_vol": np.nan, "sharpe": np.nan, "max_dd": np.nan}

    for k_i, t in enumerate(eval_idx):
        if t + 1 >= T:
            break
        # Signal observed at close[t], executed at close[t+1]? We hold w(t) over return t+1 (1-bar lag from t).
        if k_i % rebalance_every == 0 and np.all(np.isfinite(Sigma_seq[t])):
            w_new = solve_minvar_weights(Sigma_seq[t], long_only=long_only)
            to = 0.5 * float(np.sum(np.abs(w_new - w_curr)))
            w_curr = w_new
        else:
            to = 0.0
        turnovers.append(to)
        gross_r = float(np.dot(w_curr, simple_r[t + 1]))
        net_r = gross_r - to * (2.0 * cost_bps / 10000.0)
        port_rets.append(net_r)
        port_dates.append(dates[t + 1])

    ser = pd.Series(port_rets, index=port_dates, dtype=np.float64)
    ann_ret = float(ser.mean() * 252.0)
    ann_vol = float(ser.std(ddof=1) * np.sqrt(252.0))
    sharpe = ann_ret / ann_vol if ann_vol > 1e-8 else np.nan
    eq = (1.0 + ser).cumprod()
    dd = eq / eq.cummax() - 1.0
    return {
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": float(sharpe),
        "max_dd": float(dd.min()),
        "avg_turnover_daily": float(np.mean(turnovers)),
        "returns": ser,
    }


def stationary_bootstrap_sharpe_diff(
    r_strat: np.ndarray,
    r_bench: np.ndarray,
    block_len: int = 21,
    n_reps: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Stationary block bootstrap test for H0: Sharpe(strat) <= Sharpe(bench)."""
    rs = np.asarray(r_strat, dtype=np.float64)
    rb = np.asarray(r_bench, dtype=np.float64)
    ok = np.isfinite(rs) & np.isfinite(rb)
    rs, rb = rs[ok], rb[ok]
    n = len(rs)
    if n < 30:
        return {"diff_sharpe": np.nan, "p_greater": np.nan, "p_two": np.nan, "ci_lo": np.nan, "ci_hi": np.nan}

    def _sr(x: np.ndarray) -> float:
        sd = float(np.std(x, ddof=1))
        return float(np.mean(x) / sd * np.sqrt(252.0)) if sd > 1e-12 else 0.0

    obs_diff = _sr(rs) - _sr(rb)
    rng = np.random.default_rng(seed)
    p_geom = 1.0 / max(float(block_len), 1.0)
    diffs = np.empty(n_reps, dtype=np.float64)
    for b in range(n_reps):
        idx = np.empty(n, dtype=np.int64)
        cur = int(rng.integers(0, n))
        for i in range(n):
            idx[i] = cur
            if rng.random() < p_geom:
                cur = int(rng.integers(0, n))
            else:
                cur = (cur + 1) % n
        diffs[b] = _sr(rs[idx]) - _sr(rb[idx])

    # Center under H0 (studentized/shifted bootstrap)
    centered = diffs - np.mean(diffs)
    p_greater = float(np.mean(centered >= obs_diff))
    p_two = float(np.mean(np.abs(centered) >= abs(obs_diff)))
    ci_lo, ci_hi = np.quantile(diffs, [0.025, 0.975])
    return {
        "diff_sharpe": float(obs_diff),
        "p_greater": p_greater,
        "p_two": p_two,
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
    }
