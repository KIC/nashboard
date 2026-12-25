"""Realistic leveraged multi-asset backtest engine for SPY / GLD / TLT / Cash.

Enforces:
- Strict 1-day execution lag (weights computed at close t-1 earn returns from close t-1 to close t).
- Real causal T-bill cash yield earned on positive cash balance.
- Realistic margin borrowing cost on leverage above 1.0x: (gross_risk_wt - 1.0)_+ * (cash_rate + borrow_spread).
- Realistic one-way ETF transaction cost on traded notional (bps * sum(|dw_risk|)).
- Sortino Ratio as primary metric, MaxDD, Calmar, Sharpe, CAGR, upside/downside capture,
  top-decile best-period capture, and block-bootstrap significance tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

RISK_ASSETS = ["SPY", "GLD", "TLT"]
ALL_ASSETS = ["SPY", "GLD", "TLT", "Cash"]


@dataclass
class BacktestConfig:
    cost_bps: float = 5.0          # one-way ETF cost in bps per dollar traded
    borrow_spread_bps: float = 100.0  # annual spread over T-bill cash rate when gross risky weight > 1.0
    max_gross: float = 2.0         # max sum of risky weights (up to 2.0x aggressively long)
    max_single: float = 2.0        # max single asset weight (up to 2.0x)
    execution_lag: int = 1         # days between signal close and earning return (1 = next close-to-close)
    ann_factor: int = 252
    dd_target: float = -0.15       # -15% MaxDD threshold


def compute_metrics(
    daily_ret: pd.Series,
    weights: pd.DataFrame | None = None,
    cash_ret: pd.Series | None = None,
    bench_ret: pd.Series | None = None,
    turnover_series: pd.Series | None = None,
    ann_factor: int = 252,
) -> dict[str, float]:
    """Compute Sortino-first performance, tail-risk, sparsity, and upside-capture metrics."""
    r = daily_ret.dropna().astype(float)
    n = len(r)
    if n < 20:
        return {}
    rv = r.to_numpy(dtype=np.float64)
    eq = np.cumprod(1.0 + rv)
    total_ret = float(eq[-1] - 1.0)
    years = n / float(ann_factor)
    cagr = float(eq[-1] ** (1.0 / max(years, 1e-6)) - 1.0) if eq[-1] > 0 else -1.0

    # Excess return over cash if provided
    if cash_ret is not None:
        cr = cash_ret.reindex(r.index).fillna(0.0).to_numpy(dtype=np.float64)
        ex = rv - cr
    else:
        cr = np.zeros_like(rv)
        ex = rv

    ann_mean = float(np.mean(rv)) * ann_factor
    ann_ex = float(np.mean(ex)) * ann_factor
    ann_vol = float(np.std(rv, ddof=1)) * math.sqrt(ann_factor)

    # Standard Sortino: annualized excess return / annualized downside deviation (target = 0 excess)
    down = np.minimum(ex, 0.0)
    dd_dev = math.sqrt(float(np.mean(down * down)) * ann_factor)
    sortino = float(ann_ex / dd_dev) if dd_dev > 1e-12 else 0.0

    # Raw Sortino (target = 0 total return) for reference
    down_raw = np.minimum(rv, 0.0)
    dd_dev_raw = math.sqrt(float(np.mean(down_raw * down_raw)) * ann_factor)
    sortino_raw = float(ann_mean / dd_dev_raw) if dd_dev_raw > 1e-12 else 0.0

    sharpe = float(ann_ex / ann_vol) if ann_vol > 1e-12 else 0.0
    sharpe_raw = float(ann_mean / ann_vol) if ann_vol > 1e-12 else 0.0

    peaks = np.maximum.accumulate(np.concatenate(([1.0], eq)))[1:]
    dd = eq / peaks - 1.0
    max_dd = float(np.min(dd))
    calmar = float(cagr / abs(max_dd)) if max_dd < -1e-6 else 0.0

    # Worst 1d / 5% CVaR (daily)
    q05 = float(np.quantile(rv, 0.05))
    cvar95 = float(np.mean(rv[rv <= q05])) if np.any(rv <= q05) else q05

    # Monthly return stats & capture vs benchmark (SPY)
    s_eq = pd.Series(eq, index=r.index)
    m_ret = s_eq.resample("ME").last().pct_change().dropna()
    m_hit = float((m_ret > 0).mean()) if len(m_ret) else np.nan
    worst_month = float(m_ret.min()) if len(m_ret) else np.nan
    best_month = float(m_ret.max()) if len(m_ret) else np.nan

    out: dict[str, float] = {
        "n_days": float(n),
        "years": round(years, 2),
        "total_ret": round(total_ret, 4),
        "cagr": round(cagr, 4),
        "ann_vol": round(ann_vol, 4),
        "sortino": round(sortino, 3),
        "sortino_raw": round(sortino_raw, 3),
        "sharpe": round(sharpe, 3),
        "sharpe_raw": round(sharpe_raw, 3),
        "max_dd": round(max_dd, 4),
        "calmar": round(calmar, 3),
        "daily_cvar95": round(cvar95, 4),
        "monthly_win_rate": round(m_hit, 3),
        "best_month": round(best_month, 4),
        "worst_month": round(worst_month, 4),
    }

    if turnover_series is not None:
        ts = turnover_series.reindex(r.index).fillna(0.0)
        out["ann_turnover"] = round(float(ts.mean()) * ann_factor, 2)
    else:
        out["ann_turnover"] = 0.0

    # Upside / downside capture & top-10% best-month capture vs SPY
    if bench_ret is not None:
        b = bench_ret.reindex(r.index).fillna(0.0)
        b_eq = (1.0 + b).cumprod()
        mb = b_eq.resample("ME").last().pct_change().dropna()
        idx_m = m_ret.index.intersection(mb.index)
        if len(idx_m) >= 6:
            mr_i = m_ret.loc[idx_m]
            mb_i = mb.loc[idx_m]
            up_mask = mb_i > 0
            dn_mask = mb_i < 0
            out["upside_capture"] = round(float(mr_i[up_mask].mean() / mb_i[up_mask].mean()), 3) if up_mask.any() else np.nan
            out["downside_capture"] = round(float(mr_i[dn_mask].mean() / mb_i[dn_mask].mean()), 3) if dn_mask.any() else np.nan
            top10_thr = float(mb_i.quantile(0.90))
            top10_mask = mb_i >= top10_thr
            out["top10pct_up_capture"] = round(float(mr_i[top10_mask].mean() / mb_i[top10_mask].mean()), 3) if top10_mask.any() else np.nan
            bot10_thr = float(mb_i.quantile(0.10))
            bot10_mask = mb_i <= bot10_thr
            out["bot10pct_dn_capture"] = round(float(mr_i[bot10_mask].mean() / mb_i[bot10_mask].mean()), 3) if bot10_mask.any() else np.nan
        # Daily top-10% best SPY days capture
        d_top_thr = float(b.quantile(0.95))
        d_top = b >= d_top_thr
        out["top5pct_day_capture"] = round(float(r[d_top].mean() / b[d_top].mean()), 3) if d_top.any() else np.nan

    # Sparsity / concentration diagnostics
    if weights is not None:
        w = weights.reindex(r.index).fillna(0.0)
        risk_cols = [c for c in RISK_ASSETS if c in w.columns]
        wr = w[risk_cols].to_numpy(dtype=np.float64)
        gross_risk = np.sum(np.maximum(wr, 0.0), axis=1)
        cash_w = 1.0 - np.sum(wr, axis=1)
        # Count active positions (> 1% weight) across [SPY, GLD, TLT, Cash]
        all_w = np.column_stack([wr, cash_w])
        n_active = np.sum(np.abs(all_w) > 0.01, axis=1)
        is_single = (n_active == 1).astype(float)
        # Effective number of bets (Herfindahl on normalized abs weights)
        abs_sum = np.sum(np.abs(all_w), axis=1, keepdims=True)
        norm_w = np.where(abs_sum > 1e-12, np.abs(all_w) / abs_sum, 0.0)
        hhi = np.sum(norm_w * norm_w, axis=1)
        enb = np.where(hhi > 1e-12, 1.0 / hhi, 0.0)
        out["avg_gross_risk"] = round(float(np.mean(gross_risk)), 3)
        out["pct_levered"] = round(float(np.mean(gross_risk > 1.01)), 3)
        out["pct_in_cash_only"] = round(float(np.mean(gross_risk < 0.01)), 3)
        out["pct_single_asset"] = round(float(np.mean(is_single)), 3)
        out["avg_n_active"] = round(float(np.mean(n_active)), 3)
        out["avg_enb"] = round(float(np.mean(enb)), 3)
        for j, col in enumerate(risk_cols):
            out[f"avg_w_{col}"] = round(float(np.mean(wr[:, j])), 3)
        out["avg_w_Cash"] = round(float(np.mean(cash_w)), 3)
    return out


def run_backtest(
    target_weights: pd.DataFrame,
    asset_returns: pd.DataFrame,
    cash_returns: pd.Series,
    cfg: BacktestConfig | None = None,
) -> dict[str, Any]:
    """Run vectorized realistic leveraged long-only backtest with execution lag, borrow spread & costs."""
    if cfg is None:
        cfg = BacktestConfig()

    idx = target_weights.index.intersection(asset_returns.index).sort_values()
    risk_rets = asset_returns.loc[idx, RISK_ASSETS].fillna(0.0).astype(float)
    cash_r = cash_returns.reindex(idx).ffill().fillna(0.0).astype(float)

    # Clip risky weights strictly to [0, max_single] and cap gross <= max_gross
    w_sig = target_weights.loc[idx, RISK_ASSETS].fillna(0.0).astype(float).clip(lower=0.0, upper=cfg.max_single)
    gross = w_sig.sum(axis=1)
    scale = np.where(gross > cfg.max_gross, cfg.max_gross / np.maximum(gross, 1e-12), 1.0)
    w_sig = w_sig.mul(scale, axis=0)

    # Apply strict execution lag (weight chosen at close t-lag earns return at close t)
    w_held = w_sig.shift(cfg.execution_lag).fillna(0.0)
    w_held_cash = 1.0 - w_held.sum(axis=1)  # negative means borrowed cash!

    # One-way turnover on risky assets traded at close t-lag (charged on day t)
    dw = w_held.diff().abs().fillna(w_held.abs())
    turnover = dw.sum(axis=1)
    tx_cost = turnover * (cfg.cost_bps * 1e-4)

    # Borrow cost: positive cash earns cash_r; negative cash pays cash_r + borrow_spread
    borrowed = (-w_held_cash).clip(lower=0.0)
    daily_spread = (cfg.borrow_spread_bps * 1e-4) / float(cfg.ann_factor)
    borrow_cost = borrowed * daily_spread

    # Portfolio return: sum(w_i * r_i) + (1 - sum(w_i)) * r_cash - borrowed * spread - tx_cost
    port_gross = (w_held * risk_rets).sum(axis=1) + w_held_cash * cash_r
    port_net = port_gross - borrow_cost - tx_cost

    w_full = w_held.copy()
    w_full["Cash"] = w_held_cash

    spy_r = risk_rets["SPY"]
    metrics = compute_metrics(
        port_net,
        weights=w_full,
        cash_ret=cash_r,
        bench_ret=spy_r,
        turnover_series=turnover,
        ann_factor=cfg.ann_factor,
    )
    metrics["total_cost_ann_bps"] = round(float((tx_cost + borrow_cost).mean()) * cfg.ann_factor * 1e4, 1)
    metrics["tx_cost_ann_bps"] = round(float(tx_cost.mean()) * cfg.ann_factor * 1e4, 1)
    metrics["borrow_cost_ann_bps"] = round(float(borrow_cost.mean()) * cfg.ann_factor * 1e4, 1)

    return {
        "daily_ret": port_net,
        "daily_gross": port_gross,
        "weights": w_full,
        "turnover": turnover,
        "tx_cost": tx_cost,
        "borrow_cost": borrow_cost,
        "equity": (1.0 + port_net).cumprod(),
        "metrics": metrics,
    }


def block_bootstrap_sortino_diff(
    ret_a: pd.Series,
    ret_b: pd.Series,
    cash_ret: pd.Series,
    block_len: int = 21,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Stationary/moving-block bootstrap test for H0: Sortino(A) <= Sortino(B)."""
    idx = ret_a.index.intersection(ret_b.index)
    ea = (ret_a.loc[idx] - cash_ret.reindex(idx).fillna(0.0)).to_numpy(dtype=np.float64)
    eb = (ret_b.loc[idx] - cash_ret.reindex(idx).fillna(0.0)).to_numpy(dtype=np.float64)
    n = len(ea)
    if n < block_len * 3:
        return {"diff": np.nan, "p_value": np.nan, "ci_lo": np.nan, "ci_hi": np.nan}

    def _sort(x: np.ndarray) -> float:
        d = np.minimum(x, 0.0)
        dd = math.sqrt(float(np.mean(d * d)) * 252.0)
        return (float(np.mean(x)) * 252.0) / dd if dd > 1e-12 else 0.0

    obs = _sort(ea) - _sort(eb)
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / block_len))
    diffs = np.empty(n_boot, dtype=np.float64)
    max_start = n - block_len
    for b in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        idx_b = np.concatenate([np.arange(s, s + block_len) for s in starts])[:n]
        diffs[b] = _sort(ea[idx_b]) - _sort(eb[idx_b])
    return {
        "diff": round(obs, 3),
        "p_value": round(float(np.mean(diffs <= 0.0)), 4),
        "ci_lo": round(float(np.quantile(diffs, 0.05)), 3),
        "ci_hi": round(float(np.quantile(diffs, 0.95)), 3),
    }


def subperiod_metrics(
    daily_ret: pd.Series,
    cash_ret: pd.Series,
    bench_ret: pd.Series,
    weights: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute key metrics across macro regimes / subperiods."""
    regimes = [
        ("2008_GFC", "2008-01-01", "2009-06-30"),
        ("2009_2014_QE", "2009-07-01", "2014-12-31"),
        ("2015_2019_Late", "2015-01-01", "2019-12-31"),
        ("2020_COVID", "2020-01-01", "2020-12-31"),
        ("2021_2022_Tight", "2021-01-01", "2022-12-31"),
        ("2023_2026_AI", "2023-01-01", "2026-12-31"),
    ]
    rows = []
    for name, s, e in regimes:
        sub = daily_ret.loc[s:e]
        if len(sub) < 60:
            continue
        m = compute_metrics(
            sub,
            weights=weights.loc[s:e] if weights is not None else None,
            cash_ret=cash_ret.loc[s:e],
            bench_ret=bench_ret.loc[s:e],
        )
        m["regime"] = name
        rows.append(m)
    return pd.DataFrame(rows)
