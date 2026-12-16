"""Statistical validation, purged walk-forward splits, and tranche backtester."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def newey_west_tstat(series: pd.Series | np.ndarray, max_lag: int = 0) -> dict[str, float]:
    """Compute Newey-West HAC mean, SE, t-stat, and two-sided p-value."""
    arr = np.asarray(series, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 5:
        return {"n": float(n), "mean": np.nan, "hac_se": np.nan, "t_stat": np.nan, "p_value": np.nan}

    mean = float(np.mean(arr))
    resid = arr - mean
    lag = max(0, min(int(max_lag), n - 2))

    gamma0 = float(np.dot(resid, resid)) / n
    lrv = gamma0
    for k in range(1, lag + 1):
        weight = 1.0 - k / (lag + 1.0)
        gamma_k = float(np.dot(resid[k:], resid[:-k])) / n
        lrv += 2.0 * weight * gamma_k

    lrv = max(lrv, 1e-18)
    hac_se = float(np.sqrt(lrv / n))
    t_stat = mean / hac_se if hac_se > 1e-15 else 0.0
    p_value = float(2.0 * stats.t.sf(abs(t_stat), df=max(1, n - 1)))
    return {
        "n": float(n),
        "mean": mean,
        "hac_se": hac_se,
        "t_stat": float(t_stat),
        "p_value": p_value,
    }


def benjamini_hochberg(pvals: np.ndarray | list[float]) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR q-values preserving NaNs."""
    p = np.asarray(pvals, dtype=np.float64)
    q = np.full_like(p, np.nan)
    valid_mask = np.isfinite(p)
    pv = p[valid_mask]
    m = len(pv)
    if m == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order]
    raw_q = ranked * m / np.arange(1, m + 1)
    # Enforce monotonicity from largest p-value down
    cum_min = np.minimum.accumulate(raw_q[::-1])[::-1]
    cum_min = np.clip(cum_min, 0.0, 1.0)
    out_valid = np.empty_like(pv)
    out_valid[order] = cum_min
    q[valid_mask] = out_valid
    return q


def deflated_sharpe_ratio(
    daily_returns: pd.Series | np.ndarray,
    n_trials: int = 1,
    periods_per_year: int = 252,
) -> float:
    """Bailey & Lopez de Prado Deflated Sharpe Ratio (probability true SR > 0)."""
    r = np.asarray(daily_returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    t_len = len(r)
    if t_len < 30:
        return np.nan
    std = float(np.std(r, ddof=1))
    if std <= 1e-15:
        return 0.0
    sr_daily = float(np.mean(r)) / std
    skew = float(stats.skew(r))
    kurt = float(stats.kurtosis(r, fisher=False))  # Pearson kurtosis (normal = 3)

    if n_trials <= 1:
        sr0_daily = 0.0
    else:
        euler_gamma = 0.5772156649
        z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
        z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
        # Expected maximum SR across N independent null trials
        sr_trials_std = 1.0 / np.sqrt(t_len)
        sr0_daily = sr_trials_std * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)

    denom_inner = 1.0 - skew * sr_daily + ((kurt - 1.0) / 4.0) * (sr_daily ** 2)
    denom = float(np.sqrt(max(1e-12, denom_inner) / (t_len - 1.0)))
    z_stat = (sr_daily - sr0_daily) / denom
    return float(stats.norm.cdf(z_stat))


@dataclass
class PurgedFold:
    fold_id: int
    test_year: int
    train_indices: np.ndarray
    test_indices: np.ndarray
    max_train_date: pd.Timestamp
    first_test_date: pd.Timestamp


def purged_expanding_splits(
    sample_dates: pd.DatetimeIndex,
    all_trading_dates: pd.DatetimeIndex,
    horizon_days: int,
    lag_days: int = 1,
    first_test_year: int = 2003,
    last_test_year: int = 2026,
    fold_years: int = 1,
) -> list[PurgedFold]:
    """Generate expanding-window test folds (1y or 2y blocks) with strict horizon purge gap.

    Guarantees: every training row's forward return label [t + lag_days + horizon_days]
    is strictly before the first test fold's feature date.
    """
    date_to_pos = {d: i for i, d in enumerate(all_trading_dates)}
    sample_pos = np.array([date_to_pos[d] for d in sample_dates], dtype=np.int64)
    purge_trading_days = horizon_days + lag_days + 1

    folds: list[PurgedFold] = []
    years = [y for y in sorted(set(sample_dates.year)) if first_test_year <= y <= last_test_year]
    step = max(1, int(fold_years))
    fold_id = 0
    for i in range(0, len(years), step):
        yr_block = years[i : i + step]
        test_mask = np.isin(sample_dates.year, yr_block)
        test_indices = np.where(test_mask)[0]
        if len(test_indices) == 0:
            continue
        first_test_pos = int(sample_pos[test_indices[0]])
        max_allowed_train_pos = first_test_pos - purge_trading_days
        train_indices = np.where(sample_pos <= max_allowed_train_pos)[0]
        if len(train_indices) < 100:
            continue

        # Explicit zero-leakage assertion
        max_train_pos = int(sample_pos[train_indices[-1]])
        assert max_train_pos + horizon_days + lag_days < first_test_pos, (
            f"Purge violation at fold {yr_block}: train_label_pos={max_train_pos + horizon_days + lag_days} >= test_pos={first_test_pos}"
        )
        folds.append(
            PurgedFold(
                fold_id=fold_id,
                test_year=int(yr_block[0]),
                train_indices=train_indices,
                test_indices=test_indices,
                max_train_date=sample_dates[train_indices[-1]],
                first_test_date=sample_dates[test_indices[0]],
            )
        )
        fold_id += 1
    return folds


def compute_rank_ic_series(
    signal_df: pd.DataFrame,
    target_df: pd.DataFrame,
    min_obs: int = 100,
) -> pd.Series:
    """Fast vectorized cross-sectional Spearman Rank IC time series."""
    common_idx = signal_df.index.intersection(target_df.index)
    s = signal_df.loc[common_idx]
    t = target_df.loc[common_idx]

    # Mask jointly valid entries before ranking
    valid = s.notna() & t.notna()
    counts = valid.sum(axis=1)
    s_rank = s.where(valid).rank(axis=1, method="average")
    t_rank = t.where(valid).rank(axis=1, method="average")

    # Demean across rows
    s_c = s_rank.sub(s_rank.mean(axis=1), axis=0)
    t_c = t_rank.sub(t_rank.mean(axis=1), axis=0)

    num = (s_c * t_c).sum(axis=1)
    den = np.sqrt((s_c ** 2).sum(axis=1) * (t_c ** 2).sum(axis=1))
    ic = num / den.replace(0.0, np.nan)
    ic = ic.where(counts >= min_obs, np.nan)
    return ic.dropna()


def summarize_ic_series(ic_series: pd.Series, horizon_days: int, step_days: int = 5) -> dict[str, float]:
    """Summarize Rank IC with Newey-West HAC t-stat adjusted for overlapping windows."""
    if len(ic_series) < 10:
        return {
            "n_dates": float(len(ic_series)),
            "ic_mean": np.nan,
            "ic_std": np.nan,
            "icir_ann": np.nan,
            "hac_t": np.nan,
            "p_value": np.nan,
            "pct_pos_dates": np.nan,
            "pct_pos_years": np.nan,
        }
    max_lag = max(1, int(np.ceil(horizon_days / max(1, step_days))))
    nw = newey_west_tstat(ic_series.values, max_lag=max_lag)
    ic_mean = float(ic_series.mean())
    ic_std = float(ic_series.std(ddof=1))
    icir_ann = (ic_mean / ic_std) * np.sqrt(252.0 / max(1, step_days)) if ic_std > 1e-12 else 0.0
    yr_means = ic_series.groupby(ic_series.index.year).mean()
    return {
        "n_dates": float(len(ic_series)),
        "ic_mean": ic_mean,
        "ic_std": ic_std,
        "icir_ann": float(icir_ann),
        "hac_t": nw["t_stat"],
        "p_value": nw["p_value"],
        "pct_pos_dates": float((ic_series > 0).mean() * 100.0),
        "pct_pos_years": float((yr_means > 0).mean() * 100.0),
    }


def _build_tranche_target_weights(
    scores_row: np.ndarray,
    sector_ids: np.ndarray,
    top_q: float,
    bottom_q: float,
    sector_neutral: bool,
    long_only: bool,
) -> np.ndarray:
    n = len(scores_row)
    w = np.zeros(n, dtype=np.float64)
    valid = np.isfinite(scores_row)
    if valid.sum() < 20:
        return w

    if not sector_neutral:
        idx = np.where(valid)[0]
        vals = scores_row[idx]
        order = np.argsort(vals)
        k_top = max(1, int(np.floor(len(idx) * top_q)))
        long_idx = idx[order[-k_top:]]
        w[long_idx] = 1.0 / len(long_idx)
        if not long_only:
            k_bot = max(1, int(np.floor(len(idx) * bottom_q)))
            short_idx = idx[order[:k_bot]]
            w[short_idx] -= 1.0 / len(short_idx)
        return w

    # Sector-neutral: equal quantile within each GICS sector, weighted by valid sector count
    unique_secs = np.unique(sector_ids[valid])
    long_parts = np.zeros(n, dtype=np.float64)
    short_parts = np.zeros(n, dtype=np.float64)
    for sec in unique_secs:
        sec_idx = np.where(valid & (sector_ids == sec))[0]
        if len(sec_idx) < 4:
            continue
        order = np.argsort(scores_row[sec_idx])
        k_top = max(1, int(np.round(len(sec_idx) * top_q)))
        k_bot = max(1, int(np.round(len(sec_idx) * bottom_q)))
        # Weight sector proportionally to its universe size so mega sectors stay balanced
        sec_weight = len(sec_idx)
        long_parts[sec_idx[order[-k_top:]]] += sec_weight / k_top
        if not long_only:
            short_parts[sec_idx[order[:k_bot]]] += sec_weight / k_bot

    if long_parts.sum() > 0:
        w += long_parts / long_parts.sum()
    if not long_only and short_parts.sum() > 0:
        w -= short_parts / short_parts.sum()
    return w


def simulate_tranche_portfolio(
    scores_df: pd.DataFrame,
    close_df: pd.DataFrame,
    sector_series: pd.Series,
    horizon_days: int,
    rebalance_step: int = 5,
    top_q: float = 0.10,
    bottom_q: float = 0.10,
    sector_neutral: bool = False,
    long_only: bool = False,
    cost_bps: float = 10.0,
    lag_days: int = 1,
    n_trials_dsr: int = 1,
) -> dict[str, Any]:
    """Simulate realistic overlapping-tranche daily-MTM portfolio with execution lag & costs.

    Signal observed at close[t] enters at close[t + lag_days] and is held for `horizon_days`.
    Tranches drift with daily returns; turnover & costs are charged only when tranches turn over.
    """
    common_syms = [s for s in scores_df.columns if s in close_df.columns]
    close_mat = close_df[common_syms].astype(np.float64).values
    all_dates = close_df.index
    ret_mat = np.zeros_like(close_mat)
    ret_mat[1:] = close_mat[1:] / close_mat[:-1] - 1.0
    ret_mat[~np.isfinite(ret_mat)] = 0.0

    # Equal-weight benchmark daily return across available stocks
    valid_px = np.isfinite(close_mat) & (close_mat > 0)
    bench_ret = np.zeros(len(all_dates), dtype=np.float64)
    for t in range(1, len(all_dates)):
        m = valid_px[t - 1] & valid_px[t]
        if m.any():
            bench_ret[t] = float(np.mean(ret_mat[t, m]))

    sec_codes = pd.Categorical(sector_series.reindex(common_syms).fillna("Unknown")).codes

    date_to_pos = {d: i for i, d in enumerate(all_dates)}
    sig_dates = scores_df.index.intersection(all_dates)
    if len(sig_dates) == 0:
        raise ValueError("No overlapping signal dates with close_df")

    start_pos = date_to_pos[sig_dates[0]] + lag_days
    end_pos = min(len(all_dates) - 1, date_to_pos[sig_dates[-1]] + lag_days + horizon_days)

    # Map execution day pos -> new tranche target weights
    exec_weights: dict[int, np.ndarray] = {}
    scores_aligned = scores_df[common_syms].reindex(sig_dates).values
    for idx_s, sig_dt in enumerate(sig_dates):
        t_sig = date_to_pos[sig_dt]
        t_exec = t_sig + lag_days
        if t_exec >= len(all_dates) - 1:
            continue
        # Ensure we only form a tranche when signal row has enough valid entries
        w_tranche = _build_tranche_target_weights(
            scores_aligned[idx_s],
            sec_codes,
            top_q=top_q,
            bottom_q=bottom_q,
            sector_neutral=sector_neutral,
            long_only=long_only,
        )
        if np.abs(w_tranche).sum() > 0:
            exec_weights[t_exec] = w_tranche

    # Number of staggered tranches concurrently active
    n_tranches = max(1, int(round(horizon_days / max(1, rebalance_step))))
    # Store active tranches as list of (expire_pos, weight_vec)
    active_tranches: list[tuple[int, np.ndarray]] = []

    n_syms = len(common_syms)
    prev_total_w = np.zeros(n_syms, dtype=np.float64)

    out_dates: list[pd.Timestamp] = []
    gross_rets: list[float] = []
    net_rets: list[float] = []
    turnovers: list[float] = []
    bench_rets_out: list[float] = []

    for t in range(start_pos, end_pos + 1):
        # 1. Mark-to-market return from day t-1 to t using previous day's portfolio weights
        if t > start_pos and active_tranches:
            port_ret = float(np.dot(prev_total_w, ret_mat[t]))
            new_active: list[tuple[int, np.ndarray]] = []
            for exp_t, tw in active_tranches:
                drifted = tw * (1.0 + ret_mat[t])
                tr_ret = float(np.dot(tw, ret_mat[t]))
                scale = 1.0 + tr_ret
                if scale > 0.05:
                    drifted = drifted / scale
                new_active.append((exp_t, drifted))
            active_tranches = new_active
            pre_trade_w = np.mean([tw for _, tw in active_tranches], axis=0)
        else:
            port_ret = 0.0
            pre_trade_w = prev_total_w

        # 2. Drop expired tranches at close[t]
        active_tranches = [(exp_t, tw) for exp_t, tw in active_tranches if exp_t > t]

        # 3. Add newly triggered tranche at close[t]
        if t in exec_weights:
            if len(active_tranches) >= n_tranches:
                active_tranches = active_tranches[-(n_tranches - 1) :] if n_tranches > 1 else []
            active_tranches.append((t + horizon_days, exec_weights[t]))

        # 4. Compute post-rebalance total weights and exact turnover relative to pre-trade drifted weights
        if active_tranches:
            cur_total_w = np.mean([tw for _, tw in active_tranches], axis=0)
        else:
            cur_total_w = np.zeros(n_syms, dtype=np.float64)

        turnover = float(np.sum(np.abs(cur_total_w - pre_trade_w)))
        cost = (cost_bps / 10000.0) * turnover
        prev_total_w = cur_total_w

        if t > start_pos and active_tranches:
            out_dates.append(all_dates[t])
            gross_rets.append(port_ret)
            net_rets.append(port_ret - cost)
            turnovers.append(turnover)
            bench_rets_out.append(bench_ret[t])

    if len(gross_rets) < 30:
        return {"error": "insufficient_days"}

    idx = pd.DatetimeIndex(out_dates)
    g_ser = pd.Series(gross_rets, index=idx, name="gross_ret")
    n_ser = pd.Series(net_rets, index=idx, name="net_ret")
    b_ser = pd.Series(bench_rets_out, index=idx, name="bench_ret")
    to_ser = pd.Series(turnovers, index=idx, name="turnover")

    def _perf_stats(r_ser: pd.Series) -> dict[str, float]:
        r = r_ser.values
        ann_ret = float((np.prod(1.0 + np.clip(r, -0.95, 5.0)) ** (252.0 / len(r))) - 1.0)
        ann_vol = float(np.std(r, ddof=1) * np.sqrt(252.0))
        sharpe = float((np.mean(r) / np.std(r, ddof=1)) * np.sqrt(252.0)) if np.std(r, ddof=1) > 1e-12 else 0.0
        down = r[r < 0]
        down_std = float(np.sqrt(np.mean(down ** 2)) * np.sqrt(252.0)) if len(down) > 0 else 1e-12
        sortino = float((np.mean(r) * 252.0) / down_std) if down_std > 1e-12 else 0.0
        eq = np.cumprod(1.0 + np.clip(r, -0.95, 5.0))
        peak = np.maximum.accumulate(eq)
        dd = eq / peak - 1.0
        max_dd = float(np.min(dd))
        calmar = ann_ret / abs(max_dd) if max_dd < -1e-6 else 0.0
        nw = newey_west_tstat(r, max_lag=5)
        return {
            "ann_ret_pct": ann_ret * 100.0,
            "ann_vol_pct": ann_vol * 100.0,
            "sharpe": sharpe,
            "sortino": sortino,
            "max_dd_pct": max_dd * 100.0,
            "calmar": calmar,
            "hac_t": nw["t_stat"],
        }

    gross_stats = _perf_stats(g_ser)
    net_stats = _perf_stats(n_ser)
    bench_stats = _perf_stats(b_ser)

    # Active / Alpha vs benchmark
    if long_only:
        excess = n_ser - b_ser
        ir = float((excess.mean() / excess.std(ddof=1)) * np.sqrt(252.0)) if excess.std(ddof=1) > 1e-12 else 0.0
    else:
        ir = net_stats["sharpe"]

    # Beta & CAPM alpha
    cov = np.cov(n_ser.values, b_ser.values)
    beta = float(cov[0, 1] / cov[1, 1]) if cov[1, 1] > 1e-12 else 0.0
    alpha_ann = float((n_ser.mean() - beta * b_ser.mean()) * 252.0 * 100.0)

    # Era breakdown (net Sharpe)
    eras = {}
    for label, y0, y1 in [("2003_2009", 2003, 2009), ("2010_2019", 2010, 2019), ("2020_2026", 2020, 2026)]:
        sub = n_ser[(n_ser.index.year >= y0) & (n_ser.index.year <= y1)]
        if len(sub) > 60 and sub.std(ddof=1) > 1e-12:
            eras[f"sharpe_{label}"] = float((sub.mean() / sub.std(ddof=1)) * np.sqrt(252.0))
        else:
            eras[f"sharpe_{label}"] = np.nan

    # Annual turnover (sum of abs weight changes per year, divided by 2 for one-way if L/S, or exact traded notional)
    ann_turnover_notional = float(to_ser.mean() * 252.0)

    return {
        "daily_gross": g_ser,
        "daily_net": n_ser,
        "daily_bench": b_ser,
        "gross_sharpe": gross_stats["sharpe"],
        "net_sharpe": net_stats["sharpe"],
        "net_ann_ret_pct": net_stats["ann_ret_pct"],
        "net_ann_vol_pct": net_stats["ann_vol_pct"],
        "net_sortino": net_stats["sortino"],
        "net_max_dd_pct": net_stats["max_dd_pct"],
        "net_calmar": net_stats["calmar"],
        "net_hac_t": net_stats["hac_t"],
        "info_ratio": ir,
        "beta_ew": beta,
        "alpha_ann_pct": alpha_ann,
        "ann_turnover": ann_turnover_notional,
        "dsr": deflated_sharpe_ratio(n_ser.values, n_trials=n_trials_dsr),
        "bench_sharpe": bench_stats["sharpe"],
        "bench_ann_ret_pct": bench_stats["ann_ret_pct"],
        **eras,
    }
