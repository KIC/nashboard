"""Stage 2: Fast allocation, sparsity, leverage, DD-control, ablation & stress-test suite.

Reads cached strictly OOS predictions from data/wf_preds_cache.pkl and produces all
verified CSV tables + data/experiment_outputs.pkl for plotting in ~30 seconds.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from backtest import (
    RISK_ASSETS,
    BacktestConfig,
    block_bootstrap_sortino_diff,
    run_backtest,
    subperiod_metrics,
)
from models import (
    compute_downside_semivol,
    compute_forward_targets,
    sparse_sortino_cvx_allocator,
)

ROOT = SRC_DIR.parents[0]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def newey_west_tstat(x: np.ndarray, lags: int = 21) -> float:
    v = x[np.isfinite(x)]
    n = len(v)
    if n < 20:
        return np.nan
    m = float(np.mean(v))
    d = v - m
    var = float(np.dot(d, d)) / n
    for k in range(1, min(lags, n // 4) + 1):
        w = 1.0 - k / (lags + 1.0)
        var += 2.0 * w * float(np.dot(d[k:], d[:-k])) / n
    se = math.sqrt(max(var / n, 1e-16))
    return float(m / se)


def causal_zscore(df: pd.DataFrame, win: int = 504, min_p: int = 63) -> pd.DataFrame:
    mu = df.rolling(win, min_periods=min_p).mean()
    sd = df.rolling(win, min_periods=min_p).std().replace(0.0, np.nan)
    return ((df - mu) / sd).clip(-3.5, 3.5)


def allocate_sparse_v2(
    scores: pd.DataFrame,
    rets: pd.DataFrame,
    cash_ret: pd.Series,
    X_full: pd.DataFrame | None = None,
    mode: str = "single_2x",
    risk_control: str = "rolling_252",
    target_dvol: float = 0.125,
    entry_thr: float = 0.0,
    max_weight: float = 2.0,
    dd_budget: float = 0.145,
    dd_window: int = 252,
    smooth_span: int = 5,
    rebal_every: int = 5,
    l1_penalty: float = 0.0,
    conc_power: float = 3.0,
    use_trend_guard: bool = False,
    use_vol_regime: bool = True,
    cost_bps: float = 5.0,
    borrow_spread_bps: float = 100.0,
    start_date: str = "2008-01-02",
) -> pd.DataFrame:
    """Upgraded sparse leveraged allocator with NO all-time cash-trap!

    risk_control options:
      - 'none':          No drawdown brake (pure vol/conviction scaling up to max_weight).
      - 'alltime_cppi':  Classic all-time-peak CPPI (kept only to prove the cash-trap!).
      - 'rolling_252':   Rolling 252d high-water mark cushion (recovers cleanly after dips!).
      - 'hybrid_regime': Rolling 252d cushion + VIX/VX term & Kalman-Net risk scaling +
                         V-bottom rebound re-entry floor so biggest up-moves aren't missed!
    """
    idx = rets.loc[start_date:].index
    sc_all = scores.reindex(rets.index).loc[:idx[-1]]
    if smooth_span > 1:
        sc_all = sc_all.ewm(span=smooth_span, min_periods=1).mean()
    sc_np = sc_all.reindex(idx)[RISK_ASSETS].to_numpy(dtype=np.float64)

    dsv_full = compute_downside_semivol(rets, cash_ret, span_fast=21, span_slow=63)
    sv_np = dsv_full.reindex(idx)[RISK_ASSETS].to_numpy(dtype=np.float64)

    rv_full = rets[RISK_ASSETS].fillna(0.0).ewm(span=21, min_periods=10).std() * math.sqrt(252.0)
    rv_np = np.maximum(rv_full.reindex(idx).to_numpy(dtype=np.float64), 0.05)

    # Trend indicators (SMA150 & fast rebound SMA30>SMA60 / 21d return > +4%)
    px = (1.0 + rets[RISK_ASSETS].fillna(0.0)).cumprod()
    sma150 = px.rolling(150, min_periods=50).mean()
    sma50 = px.rolling(50, min_periods=20).mean()
    up_np = ((px > sma150) | ((px > sma50) & (px > px.shift(15)))).reindex(idx).to_numpy(dtype=bool)

    # Optional forward risk sensors from X_full (VIX term structure, VX contango, Kalman vol, Flow breadth)
    if use_vol_regime and X_full is not None:
        vix_term = X_full["vix_term_3m_1m"].reindex(idx).to_numpy(dtype=np.float64) if "vix_term_3m_1m" in X_full else np.full(len(idx), np.nan)
        vx_cont = X_full["vx_contango_pct"].reindex(idx).to_numpy(dtype=np.float64) if "vx_contango_pct" in X_full else np.full(len(idx), np.nan)
        kn_vol = X_full["kn_ew_vol_hat"].reindex(idx).to_numpy(dtype=np.float64) if "kn_ew_vol_hat" in X_full else np.full(len(idx), np.nan)
        fl_br = X_full["flow_vwap_breadth_126"].reindex(idx).to_numpy(dtype=np.float64) if "flow_vwap_breadth_126" in X_full else np.full(len(idx), np.nan)
        vix_lvl = X_full["vix"].reindex(idx).to_numpy(dtype=np.float64) if "vix" in X_full else np.full(len(idx), np.nan)
    else:
        vix_term = vx_cont = kn_vol = fl_br = vix_lvl = np.full(len(idx), np.nan)

    risk_r = rets.reindex(idx)[RISK_ASSETS].fillna(0.0).to_numpy(dtype=np.float64)
    cash_r = cash_ret.reindex(idx).fillna(0.0).to_numpy(dtype=np.float64)

    n = len(idx)
    weights = np.zeros((n, 3), dtype=np.float64)
    eq_hist = np.ones(n, dtype=np.float64)
    eq = 1.0
    all_peak = 1.0
    cur_w = np.zeros(3, dtype=np.float64)
    daily_spread = (borrow_spread_bps * 1e-4) / 252.0
    tx_rate = cost_bps * 1e-4

    for t in range(n):
        if t > 0:
            cw = 1.0 - float(np.sum(cur_w))
            pr = float(np.dot(cur_w, risk_r[t])) + cw * float(cash_r[t]) - max(-cw, 0.0) * daily_spread
            eq *= max(1.0 + pr, 0.01)
        eq_hist[t] = eq
        if eq > all_peak:
            all_peak = eq

        if risk_control == "alltime_cppi":
            ref_peak = all_peak
        elif risk_control in ("rolling_252", "hybrid_regime"):
            ref_peak = float(np.max(eq_hist[max(0, t - dd_window) : t + 1]))
        else:
            ref_peak = eq
        cur_dd = 1.0 - eq / max(ref_peak, 1e-12)

        emergency = (
            risk_control in ("alltime_cppi", "rolling_252", "hybrid_regime")
            and cur_dd > 0.88 * dd_budget
            and float(np.sum(cur_w)) > 0.35
        )
        if (t % rebal_every != 0) and not emergency:
            weights[t] = cur_w
            continue

        row_sc = sc_np[t]
        if not np.any(np.isfinite(row_sc)):
            cur_w = np.zeros(3, dtype=np.float64)
            weights[t] = cur_w
            continue

        s_clean = np.where(np.isfinite(row_sc), row_sc, -999.0)
        if use_trend_guard:
            s_elig = np.where(up_np[t], s_clean, np.minimum(s_clean, -0.10))
        else:
            s_elig = s_clean

        sv_t = sv_np[t].copy()
        # Blend SPY downside vol with Kalman-Net forward vol when available
        if np.isfinite(kn_vol[t]) and kn_vol[t] > 0.03:
            sv_t[0] = 0.65 * sv_t[0] + 0.35 * (0.72 * kn_vol[t])

        # Forward-looking risk/leverage scalar for SPY (aggressive in calm contango, nimble in backwardation!)
        spy_risk_mult = 1.0
        if use_vol_regime and risk_control == "hybrid_regime":
            vt = vx_cont[t] if np.isfinite(vx_cont[t]) else vix_term[t]
            if np.isfinite(vt):
                if vt < -0.02:        # VIX backwardation (stress!)
                    spy_risk_mult *= 0.45
                elif vt > 0.06:       # Steep contango (calm carry!)
                    spy_risk_mult *= 1.15
            if np.isfinite(vix_lvl[t]) and vix_lvl[t] > 32.0:
                spy_risk_mult *= 0.65
            if np.isfinite(fl_br[t]) and fl_br[t] > 0.62:
                spy_risk_mult *= 1.10

        w_new = np.zeros(3, dtype=np.float64)

        def _conv_mult(s_val: float) -> float:
            # Smoothly scales from ~0.65x at marginal positive conviction to 1.65x at high conviction!
            return float(np.clip(0.65 + 0.85 * max(s_val - entry_thr, 0.0), 0.55, 1.65))

        if mode == "dense_soft":
            pos = np.maximum(s_elig - entry_thr, 0.0)
            if pos.sum() > 1e-8:
                raw = pos / np.maximum(sv_t, 0.04)
                raw /= raw.sum()
                eff_sv = float(np.sqrt(np.sum((raw * sv_t) ** 2)))
                gross = float(np.clip((target_dvol / max(eff_sv, 0.04)) * _conv_mult(float(np.max(s_elig))), 0.0, max_weight))
                w_new = raw * gross

        elif mode == "sparse_l1":
            pos = np.maximum(s_elig - (entry_thr + l1_penalty), 0.0)
            if pos.sum() > 1e-8:
                sh = np.power(pos, conc_power)
                raw = sh / sh.sum()
                raw = np.where(raw >= 0.08, raw, 0.0)
                if raw.sum() > 0:
                    raw /= raw.sum()
                    eff_sv = float(np.sqrt(np.sum((raw * sv_t) ** 2)))
                    gross = float(np.clip((target_dvol / max(eff_sv, 0.04)) * _conv_mult(float(np.max(s_elig))), 0.0, max_weight))
                    w_new = raw * gross

        elif mode in ("single_1x", "single_2x"):
            best_i = int(np.argmax(s_elig))
            best_s = float(s_elig[best_i])
            if best_s > entry_thr:
                if mode == "single_1x":
                    w_new[best_i] = min(1.0, max_weight)
                else:
                    rm = spy_risk_mult if best_i == 0 else 1.0
                    raw_wt = (target_dvol / max(float(sv_t[best_i]), 0.045)) * _conv_mult(best_s) * rm
                    w_new[best_i] = float(np.clip(raw_wt, 0.0, max_weight))

        elif mode == "dual_2x":
            order = np.argsort(s_elig)[::-1]
            i1, i2 = int(order[0]), int(order[1])
            s1, s2 = float(s_elig[i1]), float(s_elig[i2])
            if s1 > entry_thr:
                cm = _conv_mult(s1)
                if s2 > entry_thr and s2 >= 0.80 * s1:
                    inv1 = 1.0 / max(float(sv_t[i1]), 0.045)
                    inv2 = 1.0 / max(float(sv_t[i2]), 0.045)
                    r1, r2 = inv1 / (inv1 + inv2), inv2 / (inv1 + inv2)
                    eff_sv = math.sqrt((r1 * sv_t[i1]) ** 2 + (r2 * sv_t[i2]) ** 2)
                    gross = float(np.clip((target_dvol / max(eff_sv, 0.045)) * cm, 0.0, max_weight))
                    w_new[i1], w_new[i2] = r1 * gross, r2 * gross
                else:
                    rm = spy_risk_mult if i1 == 0 else 1.0
                    w_new[i1] = float(np.clip((target_dvol / max(float(sv_t[i1]), 0.045)) * cm * rm, 0.0, max_weight))
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # Apply drawdown control (NO all-time cash trap in rolling_252 / hybrid_regime!)
        if risk_control in ("alltime_cppi", "rolling_252", "hybrid_regime") and np.sum(w_new) > 0:
            if cur_dd > 0.40 * dd_budget:
                cushion = max(dd_budget - cur_dd, 0.0) / max(dd_budget, 1e-6)
                mult = float(np.clip((cushion / 0.60) ** 1.05, 0.0, 1.0))
                if risk_control == "hybrid_regime":
                    # Fresh uptrend rebound floor so we NEVER sleep through a V-bottom rally!
                    best_pos = int(np.argmax(w_new))
                    if up_np[t, best_pos] and float(np.max(s_elig)) > entry_thr + 0.15:
                        mult = max(mult, 0.35)
                w_new = w_new * mult
            # Keep total volatility reasonable when close to rolling DD limit
            if risk_control in ("rolling_252", "hybrid_regime") and cur_dd > 0.65 * dd_budget:
                best_pos = int(np.argmax(w_new))
                cap_vol = 0.10 / max(float(rv_np[t, best_pos]), 0.05)
                gross = float(np.sum(w_new))
                if gross > cap_vol:
                    w_new = w_new * (cap_vol / gross)
            w_new = np.clip(w_new, 0.0, max_weight)

        dw_cost = float(np.sum(np.abs(w_new - cur_w))) * tx_rate
        eq *= max(1.0 - dw_cost, 0.01)
        cur_w = w_new
        weights[t] = cur_w

    return pd.DataFrame(weights, index=idx, columns=RISK_ASSETS)


def train_meta_torch_policy(
    sig_dict: dict[str, pd.DataFrame],
    X_full: pd.DataFrame,
    rets: pd.DataFrame,
    cash_ret: pd.Series,
    start_date: str = "2008-01-02",
    rebal_step: int = 5,
    max_gross: float = 2.0,
    sparsity_lambda: float = 0.45,
    dd_lambda: float = 22.0,
    dd_thresh: float = 0.135,
    borrow_spread_bps: float = 100.0,
    cost_bps: float = 5.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Clean, low-dimensional differentiable PyTorch Sparse-Sortino Policy over OOS meta-signals!

    Instead of 59 noisy raw features, uses ~12 orthogonal strictly-causal inputs per asset:
      [ridge_21, enet_21, pls_21, ridge_63, macro_regime, dsemivol, vix_term, vx_cont, gex_z, flow_br, kn_vol, trend_flag]
    Trained end-to-end with Sortino - sparsity*(1-HHI) - DD_barrier - turnover loss.
    """
    idx_all = rets.index
    rb_idx = idx_all[::rebal_step]
    px = (1.0 + rets[RISK_ASSETS].fillna(0.0)).cumprod()
    r_w = px.reindex(rb_idx).pct_change().fillna(0.0).to_numpy(dtype=np.float64)
    c_eq = (1.0 + cash_ret.fillna(0.0)).cumprod()
    c_w = c_eq.reindex(rb_idx).pct_change().fillna(0.0).to_numpy(dtype=np.float64)
    dsv = compute_downside_semivol(rets, cash_ret)

    # Shared macro regime features (standardized causally)
    reg_cols = [c for c in ["vix_term_3m_1m", "vx_contango_pct", "opt_gex_z252", "flow_vwap_breadth_126", "kn_ew_vol_pct_3y", "hy_oas_z252"] if c in X_full.columns]
    reg_z = causal_zscore(X_full[reg_cols].reindex(rb_idx)).fillna(0.0).to_numpy(dtype=np.float64)

    # Per-asset signal tensor: (T, 3, F_asset)
    asset_feats = []
    for a in RISK_ASSETS:
        cols_a = [
            causal_zscore(sig_dict[k][[a]].reindex(rb_idx))[a].fillna(0.0)
            for k in ["ridge", "enet", "pls", "ridge_63", "macro_regime"]
            if k in sig_dict
        ]
        cols_a.append(causal_zscore(dsv[[a]].reindex(rb_idx))[a].fillna(0.0))
        cols_a.append(((px[a] > px[a].rolling(150, min_periods=50).mean()).astype(float) - 0.5).reindex(rb_idx).fillna(0.0))
        asset_feats.append(np.column_stack([s.to_numpy(dtype=np.float64) for s in cols_a]))
    A_np = np.stack(asset_feats, axis=1)  # (T, 3, Fa)

    # Start training only once OOS predictions exist (2008-01-02 -> warmup 2Y -> trade from 2010 or start_date with fallback!)
    first_sig = int(rb_idx.searchsorted(pd.Timestamp("2008-01-02")))
    start_pos = int(rb_idx.searchsorted(pd.Timestamp(start_date)))
    min_tr = 78  # 1.5 years weekly minimum before PyTorch refits

    w_out = np.zeros((len(rb_idx), 3), dtype=np.float64)
    ann_w = 252.0 / float(rebal_step)
    spread_w = (borrow_spread_bps * 1e-4) / ann_w
    tx_rate = cost_bps * 1e-4

    Fa, Fr = A_np.shape[2], reg_z.shape[1]

    class SharedLinearSparsePolicy(nn.Module):
        def __init__(self, fa: int, fr: int):
            super().__init__()
            # Shared scoring weights across all 3 assets (drastically cuts overfitting!)
            self.score_w = nn.Linear(fa, 1, bias=True)
            self.cash_b = nn.Parameter(torch.tensor(0.15))
            # Leverage head driven by max asset score + macro risk regime
            self.lev_w = nn.Linear(1 + fr, 1, bias=True)
            nn.init.constant_(self.lev_w.bias, -0.3)

        def forward(self, A: torch.Tensor, R: torch.Tensor, temp: float = 0.35) -> torch.Tensor:
            # A: (T, 3, Fa), R: (T, Fr)
            sc = self.score_w(A).squeeze(-1)  # (T, 3)
            cash_logit = self.cash_b.expand(sc.shape[0], 1)
            logits = torch.cat([sc, cash_logit], dim=-1)
            probs = torch.softmax(logits / temp, dim=-1)  # (T, 4)
            best_sc, _ = sc.max(dim=-1, keepdim=True)
            lev_in = torch.cat([best_sc, R], dim=-1)
            lev = max_gross * torch.sigmoid(self.lev_w(lev_in)).squeeze(-1)
            return probs[:, :3] * lev.unsqueeze(-1)

    model = None
    for k, pos in enumerate(range(start_pos, len(rb_idx))):
        avail_tr = pos - 1 - first_sig
        if avail_tr < min_tr:
            # Equal-sign warm fallback using Ridge+ENet+PLS average before 1.5Y OOS meta history accrues
            s_fb = np.mean(A_np[pos, :, :3], axis=1)
            bi = int(np.argmax(s_fb))
            if s_fb[bi] > 0.1:
                sv_i = max(float(dsv.loc[rb_idx[pos], RISK_ASSETS[bi]]), 0.05)
                w_out[pos, bi] = min(max_gross, 0.11 / sv_i)
            continue

        if (k % 26 == 0) or (model is None):
            tr_idx = np.arange(first_sig, pos - 1)
            At = torch.tensor(A_np[tr_idx], dtype=torch.float32)
            Rt_reg = torch.tensor(reg_z[tr_idx], dtype=torch.float32)
            R_fut = torch.tensor(r_w[tr_idx + 1], dtype=torch.float32)
            C_fut = torch.tensor(c_w[tr_idx + 1], dtype=torch.float32)

            torch.manual_seed(seed + k)
            model = SharedLinearSparsePolicy(Fa, Fr)
            opt = torch.optim.AdamW(model.parameters(), lr=0.025, weight_decay=0.10)
            model.train()
            for ep in range(140):
                temp = max(0.20, 0.65 - 0.004 * ep)
                opt.zero_grad()
                W = model(At, Rt_reg, temp=temp)
                w_sum = W.sum(dim=-1)
                w_cash = 1.0 - w_sum
                borrowed = torch.relu(-w_cash)
                dw = torch.abs(W[1:] - W[:-1]).sum(dim=-1)
                tx = torch.cat([torch.zeros(1), dw]) * tx_rate
                pr = (W * R_fut).sum(dim=-1) + w_cash * C_fut - borrowed * spread_w - tx
                ex = pr - C_fut

                down = torch.relu(-ex)
                dd_dev = torch.sqrt((down * down).mean() * ann_w + 1e-6)
                sortino = (ex.mean() * ann_w) / dd_dev

                log_eq = torch.cumsum(torch.log(torch.clamp(1.0 + pr, min=0.05)), dim=0)
                rm, _ = torch.cummax(log_eq, dim=0)
                dd = 1.0 - torch.exp(log_eq - rm)
                dd_pen = torch.relu(dd.max() - dd_thresh) ** 2

                W_all = torch.cat([W, torch.relu(w_cash).unsqueeze(-1)], dim=-1)
                wn = W_all / (W_all.sum(dim=-1, keepdim=True) + 1e-6)
                sp_pen = 1.0 - (wn * wn).sum(dim=-1).mean()
                loss = -sortino + sparsity_lambda * sp_pen + dd_lambda * dd_pen + 1.0 * dw.mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

        model.eval()
        with torch.no_grad():
            wt = model(
                torch.tensor(A_np[pos : pos + 1], dtype=torch.float32),
                torch.tensor(reg_z[pos : pos + 1], dtype=torch.float32),
                temp=0.18,
            ).numpy()[0]
        # Clean single-asset snap if dominant leg > 65% of gross
        g = float(wt.sum())
        if g > 0.05:
            bi = int(np.argmax(wt))
            if wt[bi] / g > 0.60:
                w_snap = np.zeros(3)
                w_snap[bi] = min(max_gross, g)
                wt = w_snap
        wt = np.where(wt >= 0.08, wt, 0.0)
        w_out[pos] = np.clip(wt, 0.0, max_gross)

    w_daily = pd.DataFrame(w_out, index=rb_idx, columns=RISK_ASSETS).reindex(idx_all).ffill().fillna(0.0)
    return w_daily.loc[start_date:]


def eval_benchmarks(rets: pd.DataFrame, cash_ret: pd.Series, start_date: str, cfg: BacktestConfig) -> dict[str, dict[str, Any]]:
    idx = rets.loc[start_date:].index
    res: dict[str, dict[str, Any]] = {}
    for a in RISK_ASSETS:
        w = pd.DataFrame(0.0, index=idx, columns=RISK_ASSETS)
        w[a] = 1.0
        res[f"Bench_{a}_BH"] = run_backtest(w, rets, cash_ret, cfg)

    w6040 = pd.DataFrame(np.nan, index=idx, columns=RISK_ASSETS)
    w6040.loc[idx[::21], RISK_ASSETS] = [0.60, 0.0, 0.40]
    res["Bench_60_40"] = run_backtest(w6040.ffill().fillna(0.0), rets, cash_ret, cfg)

    wew = pd.DataFrame(1.0 / 3.0, index=idx, columns=RISK_ASSETS)
    res["Bench_EW_3"] = run_backtest(wew, rets, cash_ret, cfg)

    rv21_spy = rets["SPY"].fillna(0.0).ewm(span=21, min_periods=10).std() * math.sqrt(252.0)
    wvt = pd.DataFrame(0.0, index=idx, columns=RISK_ASSETS)
    wvt["SPY"] = (0.12 / rv21_spy.reindex(idx).clip(lower=0.05)).clip(0.0, cfg.max_single)
    wvt_rb = pd.DataFrame(np.nan, index=idx, columns=RISK_ASSETS)
    wvt_rb.loc[idx[::5]] = wvt.loc[idx[::5]]
    res["Bench_VolTgt_SPY_12"] = run_backtest(wvt_rb.ffill().fillna(0.0), rets, cash_ret, cfg)

    px = (1.0 + rets[RISK_ASSETS].fillna(0.0)).cumprod()
    rv63 = rets[RISK_ASSETS].fillna(0.0).rolling(63, min_periods=21).std() * math.sqrt(252.0)
    tsmom_sc = (px.shift(21) / px.shift(252) - 1.0) / rv63.replace(0.0, np.nan)
    w_ts1 = allocate_sparse_v2(tsmom_sc, rets, cash_ret, mode="single_1x", risk_control="none", entry_thr=0.0, max_weight=1.0, use_trend_guard=False, use_vol_regime=False, start_date=start_date)
    w_ts2 = allocate_sparse_v2(tsmom_sc, rets, cash_ret, mode="single_2x", risk_control="rolling_252", target_dvol=0.11, entry_thr=0.0, max_weight=2.0, dd_budget=0.145, use_trend_guard=True, use_vol_regime=False, start_date=start_date)
    res["Bench_TSMOM_Single_1x"] = run_backtest(w_ts1, rets, cash_ret, cfg)
    res["Bench_TSMOM_Single_2xR"] = run_backtest(w_ts2, rets, cash_ret, cfg)
    return res


def summarize(res_map: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for k, v in res_map.items():
        m = dict(v["metrics"])
        m["strategy"] = k
        rows.append(m)
    cols_front = [
        "strategy", "sortino", "sharpe", "cagr", "ann_vol", "max_dd", "calmar",
        "pct_single_asset", "avg_n_active", "avg_gross_risk", "pct_levered",
        "upside_capture", "downside_capture", "top10pct_up_capture", "top5pct_day_capture",
        "ann_turnover", "total_cost_ann_bps", "borrow_cost_ann_bps",
        "avg_w_SPY", "avg_w_GLD", "avg_w_TLT", "avg_w_Cash", "n_days",
    ]
    df = pd.DataFrame(rows)
    cols = [c for c in cols_front if c in df.columns] + [c for c in df.columns if c not in cols_front]
    return df[cols].sort_values("sortino", ascending=False).reset_index(drop=True)


def compute_ic_table(preds: dict[str, pd.DataFrame], rets: pd.DataFrame, cash_ret: pd.Series, horizon: int, start_date: str = "2008-01-02") -> pd.DataFrame:
    fe, fs, _ = compute_forward_targets(rets, cash_ret, horizon=horizon)
    rows = []
    for name, pdf in preds.items():
        sub = pdf.loc[start_date:]
        for a in RISK_ASSETS:
            d = pd.DataFrame({"p": sub[a], "fe": fe[a].reindex(sub.index), "fs": fs[a].reindex(sub.index)}).dropna()
            if len(d) < 100:
                continue
            pz = (d["p"] - d["p"].mean()) / max(d["p"].std(), 1e-8)
            fz = (d["fe"] - d["fe"].mean()) / max(d["fe"].std(), 1e-8)
            rows.append({
                "model": name, "asset": a, "horizon_d": horizon, "n_days": len(d),
                "ic_ex": round(float(d["p"].corr(d["fe"], method="spearman")), 4),
                "ic_sort": round(float(d["p"].corr(d["fs"], method="spearman")), 4),
                "hac_t": round(newey_west_tstat((pz * fz).to_numpy(dtype=np.float64), lags=horizon), 2),
                "hit_rate": round(float((np.sign(d["p"]) == np.sign(d["fe"])).mean()), 3),
            })
    return pd.DataFrame(rows)


def compute_ridge_coefficients(ds: dict[str, Any], X_full: pd.DataFrame) -> pd.DataFrame:
    """Interpret the top standardized Ridge drivers for SPY, GLD, TLT (2015-2026 full feature era)."""
    rets, cash_ret = ds["returns"], ds["cash_ret"]
    _, fs, _ = compute_forward_targets(rets, cash_ret, horizon=21)
    idx = X_full.loc["2015-01-01":].index
    feat_blk = {c: b for b, cols in ds["block_map"].items() for c in cols}
    rows = []
    for a in RISK_ASSETS:
        y = fs.loc[idx, a].dropna()
        X = X_full.loc[y.index].apply(pd.to_numeric, errors="coerce").astype(np.float64)
        mu = X.mean()
        sd = X.std().replace(0.0, np.nan)
        Z = ((X - mu) / sd).fillna(0.0).clip(-4, 4)
        mdl = Ridge(alpha=max(800.0, 0.8 * len(y))).fit(Z, y)
        for col, coef in zip(Z.columns, mdl.coef_):
            rows.append({"asset": a, "feature": col, "block": feat_blk.get(col, "other"), "coef": round(float(coef), 5), "abs_coef": abs(float(coef))})
    return pd.DataFrame(rows).sort_values(["asset", "abs_coef"], ascending=[True, False])


def compute_lgbm_importance(ds: dict[str, Any], X_full: pd.DataFrame) -> pd.DataFrame:
    rets, cash_ret = ds["returns"], ds["cash_ret"]
    _, fs, _ = compute_forward_targets(rets, cash_ret, horizon=21)
    idx = X_full.loc["2015-01-01":].index
    feat_blk = {c: b for b, cols in ds["block_map"].items() for c in cols}
    rows = []
    for a in RISK_ASSETS:
        y = fs.loc[idx, a].dropna()
        X = X_full.loc[y.index].apply(pd.to_numeric, errors="coerce").astype(np.float64)
        mdl = lgb.LGBMRegressor(
            n_estimators=120, learning_rate=0.03, num_leaves=7, max_depth=3,
            min_child_samples=50, subsample=0.7, subsample_freq=1, colsample_bytree=0.5,
            reg_alpha=3.0, reg_lambda=20.0, random_state=42, n_jobs=1, verbose=-1,
        ).fit(X, y)
        gains = mdl.booster_.feature_importance(importance_type="gain")
        tot = max(float(np.sum(gains)), 1e-12)
        for col, g in zip(X.columns, gains):
            if g > 0:
                rows.append({"asset": a, "feature": col, "block": feat_blk.get(col, "other"), "gain_pct": round(100.0 * float(g) / tot, 3)})
    return pd.DataFrame(rows).sort_values(["asset", "gain_pct"], ascending=[True, False])


def main() -> int:
    t0 = time.time()
    ds = pd.read_pickle(DATA_DIR / "feature_dataset.pkl")
    cache = pd.read_pickle(DATA_DIR / "wf_preds_cache.pkl")
    rets = ds["returns"]
    cash_ret = ds["cash_ret"]
    X_full = ds["features"]
    p21 = cache["preds_21"]
    p63 = cache["preds_63"]
    p126 = cache["preds_126"]

    # Build clean ensembles strictly from OOS cached signals!
    ens_lin_21 = (
        0.30 * p21["ridge"].fillna(0.0)
        + 0.25 * p21["enet"].fillna(0.0)
        + 0.25 * p21["pls"].fillna(0.0)
        + 0.20 * p21["screened_ridge"].fillna(0.0)
    )
    ens_lin_sparse = (
        0.35 * p21["ridge_hi"].fillna(0.0)
        + 0.35 * p21["enet_sparse"].fillna(0.0)
        + 0.30 * p21["pls"].fillna(0.0)
    )
    ens_mh_lin = (
        0.55 * causal_zscore(ens_lin_21).fillna(0.0)
        + 0.30 * causal_zscore(0.5 * p63["ridge"].fillna(0.0) + 0.5 * p63["pls"].fillna(0.0)).fillna(0.0)
        + 0.15 * causal_zscore(p126["ridge_hi"].fillna(0.0)).fillna(0.0)
    ) * 0.55
    ens_meta = (
        0.65 * causal_zscore(ens_lin_21).fillna(0.0)
        + 0.20 * causal_zscore(p63["ridge"].fillna(0.0)).fillna(0.0)
        + 0.15 * p21["macro_regime"].fillna(0.0)
    ) * 0.55

    all_sigs = dict(p21)
    all_sigs["ens_lin_21"] = ens_lin_21
    all_sigs["ens_lin_sparse"] = ens_lin_sparse
    all_sigs["ens_mh_lin"] = ens_mh_lin
    all_sigs["ens_meta"] = ens_meta

    # 1. Prediction IC Audit
    ic_df = pd.concat([
        compute_ic_table(all_sigs, rets, cash_ret, horizon=21, start_date="2008-01-02"),
        compute_ic_table(p63, rets, cash_ret, horizon=63, start_date="2008-01-02"),
        compute_ic_table(p126, rets, cash_ret, horizon=126, start_date="2008-01-02"),
    ], ignore_index=True)
    ic_df.to_csv(RES_DIR / "prediction_ic_audit.csv", index=False)
    print("\n=== OOS PREDICTION RANK IC (h=21d, 2008-2026) ===")
    ic21_sum = ic_df[ic_df["horizon_d"] == 21].groupby("model")[["ic_ex", "ic_sort", "hit_rate"]].mean().sort_values("ic_sort", ascending=False)
    print(ic21_sum.to_string())

    # 2. Core Tournament 2008-2026 (EXACT 4,775 days!)
    cfg = BacktestConfig(cost_bps=5.0, borrow_spread_bps=100.0, max_gross=2.0, max_single=2.0, execution_lag=1)
    t08 = eval_benchmarks(rets, cash_ret, "2008-01-02", cfg)

    # Evaluate every signal family under Single-Asset 2.0x + Rolling-252 / Hybrid-Regime!
    for mname in ["ridge", "ridge_hi", "ridge_lo", "screened_ridge", "enet", "enet_sparse", "pls", "lgbm", "macro_regime", "ens_lin_21", "ens_lin_sparse", "ens_mh_lin", "ens_meta"]:
        sc = all_sigs[mname]
        thr = 0.04 if mname in ("enet_sparse", "ridge_hi", "macro_regime", "ens_mh_lin", "ens_meta") else 0.06
        w_hr = allocate_sparse_v2(
            sc, rets, cash_ret, X_full=X_full, mode="single_2x",
            risk_control="hybrid_regime", target_dvol=0.115, entry_thr=thr,
            max_weight=2.0, dd_budget=0.145, smooth_span=5, rebal_every=5,
            use_trend_guard=False, use_vol_regime=True, start_date="2008-01-02",
        )
        t08[f"S1_2xHR_{mname}"] = run_backtest(w_hr, rets, cash_ret, cfg)

    # Key architectural comparisons on our best linear ensemble (`ens_lin_21`) and `enet` and `ridge`!
    for label, sc, thr in [
        ("ridge", p21["ridge"], 0.06),
        ("enet", p21["enet"], 0.05),
        ("ens_lin_21", ens_lin_21, 0.06),
    ]:
        # No DD brake (pure risk scaling)
        w_nb = allocate_sparse_v2(sc, rets, cash_ret, X_full=X_full, mode="single_2x", risk_control="none", target_dvol=0.10, entry_thr=thr, max_weight=2.0, start_date="2008-01-02")
        t08[f"S1_2xNoBrake_{label}"] = run_backtest(w_nb, rets, cash_ret, cfg)
        # All-time CPPI (demonstrate cash trap)
        w_cp = allocate_sparse_v2(sc, rets, cash_ret, X_full=X_full, mode="single_2x", risk_control="alltime_cppi", target_dvol=0.115, entry_thr=thr, max_weight=2.0, dd_budget=0.145, start_date="2008-01-02")
        t08[f"S1_2xAllTimeCPPI_{label}"] = run_backtest(w_cp, rets, cash_ret, cfg)
        # Pure unlevered 1.0x single-asset winner
        w_1x = allocate_sparse_v2(sc, rets, cash_ret, X_full=X_full, mode="single_1x", risk_control="none", entry_thr=thr, max_weight=1.0, use_vol_regime=False, start_date="2008-01-02")
        t08[f"S1_1xNoBrake_{label}"] = run_backtest(w_1x, rets, cash_ret, cfg)
        # Pure dense softmax (no sparsity)
        w_dn = allocate_sparse_v2(sc, rets, cash_ret, X_full=X_full, mode="dense_soft", risk_control="hybrid_regime", target_dvol=0.115, entry_thr=thr, max_weight=2.0, dd_budget=0.145, start_date="2008-01-02")
        t08[f"Dense_2xHR_{label}"] = run_backtest(w_dn, rets, cash_ret, cfg)
        # Rolling-252 ONLY (no vol regime tweak)
        w_r2 = allocate_sparse_v2(sc, rets, cash_ret, X_full=X_full, mode="single_2x", risk_control="rolling_252", target_dvol=0.115, entry_thr=thr, max_weight=2.0, dd_budget=0.145, use_vol_regime=False, start_date="2008-01-02")
        t08[f"S1_2xRoll252_{label}"] = run_backtest(w_r2, rets, cash_ret, cfg)

    # CVX numerical sparse Sortino + PyTorch Meta Sparse-Sortino Policy
    w_cvx = sparse_sortino_cvx_allocator(ens_lin_21, rets, cash_ret, start_date="2008-01-02", rebal_every=5, max_gross=2.0, l1_pen=0.05, conc_bonus=0.25, dd_budget=0.145).loc["2008-01-02":]
    t08["CVX_SparseSortino_ens_lin"] = run_backtest(w_cvx, rets, cash_ret, cfg)

    meta_sig_dict = {"ridge": p21["ridge"], "enet": p21["enet"], "pls": p21["pls"], "ridge_63": p63["ridge"], "macro_regime": p21["macro_regime"]}
    w_pt = train_meta_torch_policy(meta_sig_dict, X_full, rets, cash_ret, start_date="2008-01-02", max_gross=2.0, sparsity_lambda=0.45, dd_lambda=20.0, dd_thresh=0.135)
    t08["PyTorch_MetaSparseSortino"] = run_backtest(w_pt, rets, cash_ret, cfg)

    # Save exact 2008-2026 tournament
    df_08 = summarize(t08)
    df_08.to_csv(RES_DIR / "tournament_2008_2026.csv", index=False)
    print("\n=== TOURNAMENT 2008-2026 (EXACT 4,775 DAYS, NET OF 5bps + 100bps BORROW) ===")
    scols = ["strategy", "sortino", "sharpe", "cagr", "ann_vol", "max_dd", "pct_single_asset", "avg_gross_risk", "pct_levered", "top10pct_up_capture", "upside_capture", "downside_capture", "ann_turnover"]
    print(df_08[scols].head(22).to_string(index=False))

    # 3. Full-Feature Era Tournament 2015-2026 (EXACT 3,012 days!)
    t15 = eval_benchmarks(rets, cash_ret, "2015-01-02", cfg)
    for k, obj in t08.items():
        if k.startswith("Bench_"):
            continue
        t15[k] = run_backtest(obj["weights"].loc["2015-01-02":, RISK_ASSETS], rets, cash_ret, cfg)
    df_15 = summarize(t15)
    df_15.to_csv(RES_DIR / "tournament_2015_2026.csv", index=False)
    print("\n=== FULL-FEATURE ERA 2015-2026 (EXACT 3,012 DAYS, ALL FEATURES LIVE) ===")
    print(df_15[scols].head(18).to_string(index=False))

    # 4. Sparsity x Leverage Frontier (ens_lin_21 & enet, 2008-2026)
    f_rows = []
    for sname, sc, thr in [("ens_lin_21", ens_lin_21, 0.06), ("ridge", p21["ridge"], 0.06), ("enet", p21["enet"], 0.05)]:
        for mode, max_w, dvol, l1p, rc in [
            ("dense_soft", 1.0, 0.11, 0.0, "hybrid_regime"),
            ("dense_soft", 2.0, 0.12, 0.0, "hybrid_regime"),
            ("sparse_l1", 2.0, 0.12, 0.05, "hybrid_regime"),
            ("sparse_l1", 2.0, 0.12, 0.12, "hybrid_regime"),
            ("dual_2x", 2.0, 0.12, 0.0, "hybrid_regime"),
            ("single_1x", 1.0, 0.12, 0.0, "hybrid_regime"),
            ("single_1x", 1.0, 0.12, 0.0, "none"),
            ("single_2x", 1.5, 0.115, 0.0, "hybrid_regime"),
            ("single_2x", 2.0, 0.09, 0.0, "hybrid_regime"),
            ("single_2x", 2.0, 0.115, 0.0, "hybrid_regime"),
            ("single_2x", 2.0, 0.14, 0.0, "hybrid_regime"),
            ("single_2x", 2.0, 0.115, 0.0, "none"),
            ("single_2x", 2.0, 0.115, 0.0, "alltime_cppi"),
            ("single_2x", 2.0, 0.115, 0.0, "rolling_252"),
        ]:
            wf = allocate_sparse_v2(sc, rets, cash_ret, X_full=X_full, mode=mode, risk_control=rc, target_dvol=dvol, entry_thr=thr, max_weight=max_w, dd_budget=0.145, l1_penalty=l1p, use_trend_guard=False, use_vol_regime=(rc == "hybrid_regime"), start_date="2008-01-02")
            rf = run_backtest(wf, rets, cash_ret, cfg)
            m = dict(rf["metrics"])
            m.update({"score_model": sname, "mode": mode, "max_w": max_w, "target_dvol": dvol, "l1_pen": l1p, "risk_control": rc})
            f_rows.append(m)
    df_front = pd.DataFrame(f_rows)
    df_front.to_csv(RES_DIR / "sparsity_leverage_frontier.csv", index=False)
    print("\n=== SPARSITY x LEVERAGE x RISK-CONTROL FRONTIER (ens_lin_21, 2008-2026) ===")
    fcols = ["mode", "risk_control", "max_w", "target_dvol", "sortino", "cagr", "max_dd", "pct_single_asset", "avg_enb", "pct_levered", "top10pct_up_capture"]
    print(df_front[df_front["score_model"] == "ens_lin_21"][fcols].to_string(index=False))

    # 5. Feature-Block Ablation (Cumulative, Standalone, Leave-One-Block-Out — Ridge h=21d!)
    fe21, fs21, _ = compute_forward_targets(rets, cash_ret, horizon=21)
    def _mean_ic(ps: pd.DataFrame, sd: str) -> float:
        vals = []
        for a in RISK_ASSETS:
            d = pd.DataFrame({"p": ps.loc[sd:, a], "y": fs21[a]}).dropna()
            if len(d) > 100:
                vals.append(float(d["p"].corr(d["y"], method="spearman")))
        return round(float(np.mean(vals)), 4) if vals else np.nan

    abl_rows = []
    for stype, dct in [("cumulative", cache["abl_cum"]), ("leave_one_out", cache["abl_lobo"]), ("standalone", cache["abl_solo"])]:
        for blk in cache["block_order"]:
            if blk not in dct:
                continue
            ps = dct[blk]
            if stype == "standalone" and blk in ("bitcoin", "gex_dix"):
                w15 = allocate_sparse_v2(ps, rets, cash_ret, X_full=X_full, mode="single_2x", risk_control="rolling_252", target_dvol=0.11, entry_thr=0.04, max_weight=2.0, use_vol_regime=False, start_date="2015-01-02")
                r15 = run_backtest(w15, rets, cash_ret, cfg)
                abl_rows.append({"step_type": stype, "block": blk, "ic_2008": np.nan, "sortino_2008": np.nan, "cagr_2008": np.nan, "max_dd_2008": np.nan, "ic_2015": _mean_ic(ps, "2015-01-02"), "sortino_2015": r15["metrics"]["sortino"], "cagr_2015": r15["metrics"]["cagr"], "max_dd_2015": r15["metrics"]["max_dd"]})
            else:
                w08 = allocate_sparse_v2(ps, rets, cash_ret, X_full=X_full, mode="single_2x", risk_control="rolling_252", target_dvol=0.11, entry_thr=0.05, max_weight=2.0, use_vol_regime=False, start_date="2008-01-02")
                r08 = run_backtest(w08, rets, cash_ret, cfg)
                r15 = run_backtest(w08.loc["2015-01-02":], rets, cash_ret, cfg)
                abl_rows.append({"step_type": stype, "block": blk, "ic_2008": _mean_ic(ps, "2008-01-02"), "sortino_2008": r08["metrics"]["sortino"], "cagr_2008": r08["metrics"]["cagr"], "max_dd_2008": r08["metrics"]["max_dd"], "ic_2015": _mean_ic(ps, "2015-01-02"), "sortino_2015": r15["metrics"]["sortino"], "cagr_2015": r15["metrics"]["cagr"], "max_dd_2015": r15["metrics"]["max_dd"]})
    df_abl = pd.DataFrame(abl_rows)
    df_abl.to_csv(RES_DIR / "feature_block_ablation.csv", index=False)
    print("\n=== FEATURE-BLOCK ABLATION (STANDALONE RANK IC & SORTINO) ===")
    print(df_abl[df_abl["step_type"] == "standalone"].sort_values("ic_2015", ascending=False).to_string(index=False))
    print("\n=== FEATURE-BLOCK ABLATION (LEAVE-ONE-OUT vs FULL) ===")
    print(df_abl[df_abl["step_type"] == "leave_one_out"].sort_values("sortino_2008").to_string(index=False))

    # 6. Stress tests on top 3 strategies
    champs = ["S1_2xHR_ens_lin_21", "S1_2xHR_ridge", "S1_2xHR_enet", "S1_2xNoBrake_ridge", "PyTorch_MetaSparseSortino"]
    st_rows = []
    for ch in champs:
        if ch not in t08:
            continue
        w_sig = t08[ch]["weights"][RISK_ASSETS].shift(-1).fillna(0.0)
        for cost_bps, spread_bps, lag in [
            (0, 100, 1), (5, 100, 1), (10, 100, 1), (25, 100, 1),
            (5, 0, 1), (5, 150, 1), (5, 200, 1), (5, 300, 1),
            (5, 100, 2), (5, 100, 3), (5, 100, 5),
        ]:
            cs = BacktestConfig(cost_bps=cost_bps, borrow_spread_bps=spread_bps, max_gross=2.0, max_single=2.0, execution_lag=lag)
            rb = run_backtest(w_sig, rets, cash_ret, cs)
            st_rows.append({"strategy": ch, "cost_bps": cost_bps, "borrow_spread_bps": spread_bps, "lag_d": lag, "sortino": rb["metrics"]["sortino"], "sharpe": rb["metrics"]["sharpe"], "cagr": rb["metrics"]["cagr"], "max_dd": rb["metrics"]["max_dd"], "total_cost_ann_bps": rb["metrics"]["total_cost_ann_bps"]})
    pd.DataFrame(st_rows).to_csv(RES_DIR / "stress_tests.csv", index=False)

    # 7. Bootstrap Sortino tests vs benchmarks
    benches = ["Bench_SPY_BH", "Bench_60_40", "Bench_EW_3", "Bench_VolTgt_SPY_12", "Bench_TSMOM_Single_1x"]
    bt_rows = []
    for ch in champs:
        if ch not in t08:
            continue
        for bn in benches:
            bt = block_bootstrap_sortino_diff(t08[ch]["daily_ret"], t08[bn]["daily_ret"], cash_ret, block_len=21, n_boot=2000)
            bt_rows.append({"strategy": ch, "benchmark": bn, **bt})
    df_bt = pd.DataFrame(bt_rows)
    df_bt.to_csv(RES_DIR / "bootstrap_tests.csv", index=False)
    print("\n=== BOOTSTRAP SORTINO TESTS (2008-2026) ===")
    print(df_bt[df_bt["strategy"].isin(["S1_2xHR_ens_lin_21", "S1_2xHR_ridge", "S1_2xHR_enet"])].to_string(index=False))

    # 8. Macro Regime Breakdown
    reg_frames = []
    for k in ["S1_2xHR_ens_lin_21", "S1_2xHR_ridge", "S1_2xHR_enet", "S1_2xNoBrake_ridge", "PyTorch_MetaSparseSortino", "Bench_SPY_BH", "Bench_60_40", "Bench_EW_3", "Bench_VolTgt_SPY_12"]:
        if k in t08:
            sr = subperiod_metrics(t08[k]["daily_ret"], cash_ret, rets["SPY"], t08[k]["weights"])
            sr["strategy"] = k
            reg_frames.append(sr)
    pd.concat(reg_frames, ignore_index=True).to_csv(RES_DIR / "regime_breakdown.csv", index=False)

    # 9. Feature Importance (LightGBM gain + Ridge standardized coefficients)
    df_fi = compute_lgbm_importance(ds, X_full)
    df_fi.to_csv(RES_DIR / "lgbm_feature_importance.csv", index=False)
    df_rc = compute_ridge_coefficients(ds, X_full)
    df_rc.to_csv(RES_DIR / "ridge_top_coefficients.csv", index=False)
    print("\n=== TOP 10 RIDGE DRIVERS PER ASSET (2015-2026) ===")
    for a in RISK_ASSETS:
        print(f"  -- {a} --")
        print(df_rc[df_rc["asset"] == a].head(8)[["feature", "block", "coef"]].to_string(index=False))

    # Save curves for plots
    keep = list(t08.keys())
    pd.to_pickle({"results": {k: t08[k] for k in keep}, "cash_ret": cash_ret.loc["2008-01-02":], "spy_ret": rets["SPY"].loc["2008-01-02":]}, DATA_DIR / "experiment_outputs.pkl")
    print(f"\n[S2] DONE in {time.time()-t0:.1f}s!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
