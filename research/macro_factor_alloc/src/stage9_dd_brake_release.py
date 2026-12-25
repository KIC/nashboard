"""Stage 9: Research DD-Brake Cash-Lock Release Mechanisms on RSP + PE_50 + Trail10% Stop.

Diagnoses the 2026 rolling-252d DD-brake cash lock (224/246 trading days in 100% Cash after
the 2026-01-30 GLD -10.3% leveraged drop -> -15.46% equity DD vs -12.76% brake trigger) and
tests principled, strictly causal release rules:
1. Shorter rolling DD lookback windows (252d -> 189d/126d/84d/63d/42d)
2. Max cash-lock duration with fresh-start peak reset (21d/42d/63d/126d at 0.35x-0.50x)
3. Minimum risk floor instead of binary 0% cliff (floor = 10%/20%/25% of target)
4. Hysteresis re-entry band (stop at 88% of budget, wait until <75%/80% or calm vol)
5. Regime-gated early release (VIX calm + contango / high conviction)
6. DD budget sensitivity reference (16%/18%/20%)

Every variant is evaluated strictly causally (lag=1d, 5 bps + 100 bps borrow, identical RSP+PE_50
signals and -10% trailing stop cd=10d) with:
- Full period 2008-2026 Sortino, Sharpe, CAGR, MaxDD, Calmar
- Split stability: 2008-16, 2017-26, 2015-26, 10 bps cost stress
- Max consecutive Cash-lock streak (trading days), % days in Cash, 2026 YTD return & Cash %
- Block bootstrap p-value (B=2000, block=21d) vs BASE_252d_Hard88
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stage7_entropy_sectors_rsp import _read_tr_ret, run_custom_backtest
from stage7b_perm_entropy_exact import rolling_price_perm_entropy

ROOT = SRC_DIR.parents[0]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"


def simulate_dd_release(
    scores: pd.DataFrame,
    pred_dsv: pd.DataFrame,
    rets_rsp_core: pd.DataFrame,
    cash_ret: pd.Series,
    X_full: pd.DataFrame,
    pe50_map: pd.DataFrame,
    *,
    dd_window: int = 252,
    dd_budget: float = 0.145,
    dd_stop_frac: float = 0.88,
    dd_release_frac: float | None = None,  # hysteresis: stay out until cur_dd < release_frac*budget
    dd_cooldown: int = 4,
    dd_floor_mult: float = 0.0,            # 0.0 = hard Cash cliff; >0 = min fraction of target wt
    max_lock_days: int | None = None,      # cap consecutive days in DD brake before releasing
    lock_release_scale: float = 0.50,      # max starter scale during recovery after forced release
    lock_reset_peak: bool = True,          # re-anchor DD reference peak to equity on forced release
    regime_release_days: int | None = None,# allow early release after K days if VIX calm & contango
    regime_release_scale: float = 0.50,
    no_dd_brake: bool = False,             # pure TrailStop(-10%) ablation
    base_interval: int = 21,
    stop_loss_pct: float = 0.10,
    stop_cooldown: int = 10,
    pe_span: float = 0.30,
    entry_thr: float = 0.08,
    high_thr: float = 0.48,
    target_dvol: float = 0.075,
    gap_vol_cap: float = 0.30,
    smooth_span: int = 10,
    max_weight: float = 2.0,
    cost_bps: float = 5.0,
    borrow_spread_bps: float = 100.0,
    start_date: str = "2008-01-02",
    return_events: bool = False,
) -> dict[str, Any]:
    cols = ["RSP", "GLD", "TLT"]
    idx = rets_rsp_core.loc[start_date:].index
    sc_s = scores.reindex(rets_rsp_core.index).loc[: idx[-1]].rename(columns={"SPY": "RSP"})
    if smooth_span > 1:
        sc_s = sc_s.ewm(span=smooth_span, min_periods=1).mean()
    sc_np = sc_s.reindex(idx)[cols].to_numpy(dtype=np.float64)

    sv_s = pred_dsv.reindex(rets_rsp_core.index).rename(columns={"SPY": "RSP"})
    sv_np = np.maximum(sv_s.reindex(idx)[cols].to_numpy(dtype=np.float64), 0.035)

    r_full = rets_rsp_core[cols].fillna(0.0)
    rv5 = (r_full.ewm(span=5, min_periods=3).std() * math.sqrt(252.0)).reindex(idx).to_numpy(dtype=np.float64)
    rv21 = (r_full.ewm(span=21, min_periods=10).std() * math.sqrt(252.0)).reindex(idx).to_numpy(dtype=np.float64)
    rv_shock = np.maximum(np.maximum(rv5, rv21), 0.05)

    pe_mult = np.ones((len(idx), 3), dtype=np.float64)
    for j, c in enumerate(cols):
        pr = pe50_map[c].reindex(rets_rsp_core.index).rolling(504, min_periods=63).rank(pct=True).fillna(0.5)
        pe_mult[:, j] = np.clip((1.0 + pe_span) - (2.0 * pe_span) * pr.reindex(idx).to_numpy(dtype=np.float64), 1.0 - pe_span, 1.0 + pe_span)

    vix_t = X_full["vix_term_3m_1m"].reindex(idx).to_numpy(dtype=np.float64)
    vx_c = X_full["vx_contango_pct"].reindex(idx).to_numpy(dtype=np.float64)
    vix_l = X_full["vix"].reindex(idx).to_numpy(dtype=np.float64)
    kn_vp = X_full["kn_ew_vol_pct_3y"].reindex(idx).to_numpy(dtype=np.float64)
    fl_br = X_full["flow_vwap_breadth_126"].reindex(idx).to_numpy(dtype=np.float64)

    risk_r = r_full.reindex(idx).to_numpy(dtype=np.float64)
    cash_r = cash_ret.reindex(idx).fillna(0.0).to_numpy(dtype=np.float64)

    n = len(idx)
    weights = np.zeros((n, 3), dtype=np.float64)
    eq_hist = np.ones(n, dtype=np.float64)
    eq = 1.0
    cur_w = np.zeros(3, dtype=np.float64)
    cur_asset = -1
    entry_peak_px = 1.0
    asset_px = np.ones(3, dtype=np.float64)
    stop_cd = 0
    dd_cd = 0
    active_i = -1
    active_wt = 0.0
    d_spread = (borrow_spread_bps * 1e-4) / 252.0
    tx_rate = cost_bps * 1e-4

    # DD brake state
    in_dd_brake = False
    brake_days = 0
    peak_reset_idx = 0  # fresh-start anchor after forced release
    recovery_cap_mult = 1.0
    recovery_days_left = 0
    n_dd_stops = 0
    n_forced_releases = 0
    n_regime_releases = 0
    n_trail_stops = 0
    events: list[dict[str, Any]] = []

    def _compute_desired_alpha(t: int) -> tuple[int, float]:
        row = sc_np[t]
        if not np.any(np.isfinite(row)):
            return -1, 0.0
        sc_c = np.where(np.isfinite(row), row, -999.0)
        bi = int(np.argmax(sc_c))
        bs = float(sc_c[bi])
        if bs <= entry_thr:
            return -1, 0.0
        frac = float(np.clip((bs - entry_thr) / max(high_thr - entry_thr, 0.10), 0.0, 1.8))
        conv = float(np.clip(0.45 + 1.55 * (frac ** 1.35), 0.35, 2.25))
        rm = 1.0
        if bi == 0:
            vt = vx_c[t] if np.isfinite(vx_c[t]) else vix_t[t]
            if np.isfinite(vt):
                rm *= (0.35 if vt < -0.02 else (1.20 if vt > 0.05 else 1.0))
            if np.isfinite(kn_vp[t]):
                rm *= (0.60 if kn_vp[t] > 0.85 else (1.15 if kn_vp[t] < 0.35 else 1.0))
            if np.isfinite(fl_br[t]) and fl_br[t] > 0.60:
                rm *= 1.12
            if np.isfinite(vix_l[t]) and vix_l[t] > 32.0:
                rm *= 0.55
        raw_wt = float(np.clip((target_dvol / float(sv_np[t, bi])) * conv * rm, 0.0, max_weight))
        return bi, raw_wt

    for t in range(n):
        asset_px *= np.maximum(1.0 + risk_r[t], 0.1)
        if t > 0:
            cw = 1.0 - float(np.sum(cur_w))
            pr = float(np.dot(cur_w, risk_r[t])) + cw * float(cash_r[t]) - max(-cw, 0.0) * d_spread
            eq *= max(1.0 + pr, 0.01)
        eq_hist[t] = eq

        win_start = max(peak_reset_idx, t - dd_window)
        ref_peak = max(float(np.max(eq_hist[win_start : t + 1])), 1e-12)
        cur_dd = 1.0 - eq / ref_peak

        if stop_cd > 0:
            stop_cd -= 1
        if dd_cd > 0:
            dd_cd -= 1
        if recovery_days_left > 0:
            recovery_days_left -= 1
            if recovery_days_left == 0:
                recovery_cap_mult = 1.0

        if cur_asset >= 0 and cur_w[cur_asset] > 0.05:
            if asset_px[cur_asset] > entry_peak_px:
                entry_peak_px = float(asset_px[cur_asset])

        des_i, des_raw_wt = _compute_desired_alpha(t)
        trigger: str | None = None
        if t == 0:
            trigger = "Initial"
        elif t % base_interval == 0:
            trigger = "Scheduled"

        stop_hit = False
        if cur_asset >= 0 and cur_w[cur_asset] > 0.05 and stop_cd == 0:
            pos_dd = 1.0 - float(asset_px[cur_asset]) / max(entry_peak_px, 1e-12)
            if pos_dd >= stop_loss_pct:
                stop_hit = True
                n_trail_stops += 1
                trigger = f"TrailStop(-{pos_dd*100:.1f}%)"

        if stop_hit:
            active_i, active_wt = -1, 0.0
            stop_cd = max(1, stop_cooldown)
        elif trigger is not None and stop_cd == 0:
            active_i, active_wt = des_i, des_raw_wt

        # Daily risk cap + configurable DD-brake release rules
        w_new = np.zeros(3, dtype=np.float64)
        if stop_cd == 0 and active_i >= 0 and active_wt > 0.0:
            v_sh = float(rv_shock[t, active_i])
            wt = min(active_wt, gap_vol_cap / max(v_sh, 0.05))

            if not no_dd_brake:
                stop_thr = dd_stop_frac * dd_budget
                if cur_dd >= stop_thr:
                    if not in_dd_brake:
                        in_dd_brake = True
                        brake_days = 0
                        n_dd_stops += 1
                    brake_days += 1

                    # Check forced time-based release
                    forced = max_lock_days is not None and brake_days >= max_lock_days
                    # Check calm-regime early release
                    vt_now = vx_c[t] if np.isfinite(vx_c[t]) else vix_t[t]
                    calm_ok = (
                        np.isfinite(vix_l[t]) and vix_l[t] < 22.0
                        and np.isfinite(vt_now) and vt_now > 0.02
                        and des_i >= 0
                    )
                    reg_rel = (
                        regime_release_days is not None
                        and brake_days >= regime_release_days
                        and calm_ok
                    )

                    if forced or reg_rel:
                        in_dd_brake = False
                        brake_days = 0
                        if lock_reset_peak:
                            peak_reset_idx = t
                        recovery_cap_mult = lock_release_scale if forced else regime_release_scale
                        recovery_days_left = 42
                        active_i, active_wt = des_i, des_raw_wt
                        wt = min(active_wt, gap_vol_cap / max(v_sh, 0.05)) * recovery_cap_mult
                        if forced:
                            n_forced_releases += 1
                        else:
                            n_regime_releases += 1
                        trigger = "DDRelease"
                    elif dd_floor_mult > 0.0:
                        wt = wt * dd_floor_mult
                    else:
                        wt = 0.0
                        dd_cd = dd_cooldown
                        if trigger is None:
                            trigger = "DDBrakeStop"
                elif in_dd_brake:
                    # Hysteresis check
                    if dd_release_frac is not None and cur_dd >= dd_release_frac * dd_budget:
                        brake_days += 1
                        wt = wt * dd_floor_mult if dd_floor_mult > 0.0 else 0.0
                    else:
                        in_dd_brake = False
                        brake_days = 0
                        if dd_cd > 0:
                            wt *= 0.20
                        elif cur_dd > 0.30 * dd_budget:
                            cush = max(dd_budget - cur_dd, 0.0) / dd_budget
                            wt = min(
                                wt * float(np.clip((cush / 0.70) ** 1.15, 0.05, 1.0)),
                                max((dd_budget - cur_dd) * 3.2, 0.05) / max(v_sh, 0.05),
                            )
                elif dd_cd > 0:
                    wt *= 0.20
                elif cur_dd > 0.30 * dd_budget:
                    cush = max(dd_budget - cur_dd, 0.0) / dd_budget
                    wt = min(
                        wt * float(np.clip((cush / 0.70) ** 1.15, 0.05, 1.0)),
                        max((dd_budget - cur_dd) * 3.2, 0.05) / max(v_sh, 0.05),
                    )
                wt *= recovery_cap_mult

            wt = float(np.clip(wt * pe_mult[t, active_i], 0.0, max_weight))
            w_new[active_i] = wt
        elif in_dd_brake:
            # Track brake duration even when signal says cash or cooling down
            brake_days += 1
            if max_lock_days is not None and brake_days >= max_lock_days and stop_cd == 0:
                in_dd_brake = False
                brake_days = 0
                if lock_reset_peak:
                    peak_reset_idx = t
                recovery_cap_mult = lock_release_scale
                recovery_days_left = 42
                n_forced_releases += 1
                if des_i >= 0:
                    active_i, active_wt = des_i, des_raw_wt
                    v_sh = float(rv_shock[t, active_i])
                    wt = float(np.clip(min(active_wt, gap_vol_cap / max(v_sh, 0.05)) * recovery_cap_mult * pe_mult[t, active_i], 0.0, max_weight))
                    w_new[active_i] = wt
                    trigger = "DDRelease"

        if (trigger is None) and float(np.sum(np.abs(w_new - cur_w))) < 0.08 and float(np.sum(w_new)) > 0.0:
            w_new = cur_w.copy()

        trade_l1 = float(np.sum(np.abs(w_new - cur_w)))
        if return_events and trade_l1 >= 0.04:
            events.append({
                "date": idx[t].strftime("%Y-%m-%d"),
                "trigger": trigger or "RiskAdj",
                "prev_asset": cols[cur_asset] if cur_asset >= 0 else "Cash",
                "next_asset": cols[int(np.argmax(w_new))] if float(np.sum(w_new)) > 0.01 else "Cash",
                "prev_w": {cols[j]: round(float(cur_w[j]), 3) for j in range(3)} | {"Cash": round(float(1.0 - np.sum(cur_w)), 3)},
                "next_w": {cols[j]: round(float(w_new[j]), 3) for j in range(3)} | {"Cash": round(float(1.0 - np.sum(w_new)), 3)},
                "turnover": round(trade_l1, 3),
            })

        new_asset = int(np.argmax(w_new)) if float(np.sum(w_new)) > 0.05 else -1
        if new_asset != cur_asset:
            cur_asset = new_asset
            entry_peak_px = float(asset_px[cur_asset]) if cur_asset >= 0 else 1.0

        eq *= max(1.0 - trade_l1 * tx_rate, 0.01)
        cur_w = w_new
        weights[t] = cur_w

    w_df = pd.DataFrame(weights, index=idx, columns=cols)
    rb = run_custom_backtest(w_df, rets_rsp_core[cols], cash_ret, rets_rsp_core["SPY_ORIG"], cost_bps, borrow_spread_bps, max_gross=max_weight)

    # Cash-lock streak statistics
    is_cash = (w_df.sum(axis=1) < 0.05).to_numpy()
    max_streak = 0
    cur_s = 0
    for c in is_cash:
        if c:
            cur_s += 1
            if cur_s > max_streak:
                max_streak = cur_s
        else:
            cur_s = 0
    cash_pct = round(float(is_cash.mean() * 100.0), 1)
    h26_mask = idx >= pd.Timestamp("2026-01-01")
    cash_2026 = round(float(is_cash[h26_mask].mean() * 100.0), 1) if h26_mask.any() else 0.0
    eq_s = rb["equity"]
    eq_26 = eq_s.loc["2026-01-01":]
    ytd_2026 = round(float((eq_26.iloc[-1] / eq_26.iloc[0] - 1.0) * 100.0), 1) if len(eq_26) >= 2 else 0.0

    # Daily net returns for block bootstrap
    rb["daily_net"] = eq_s.pct_change().fillna(0.0).to_numpy()
    rb["cash_pct"] = cash_pct
    rb["max_cash_streak"] = int(max_streak)
    rb["cash_2026_pct"] = cash_2026
    rb["ytd_2026_pct"] = ytd_2026
    rb["n_dd_stops"] = n_dd_stops
    rb["n_forced_releases"] = n_forced_releases
    rb["n_regime_releases"] = n_regime_releases
    rb["n_trail_stops"] = n_trail_stops
    rb["weights_df"] = w_df
    if return_events:
        rb["events"] = events
    return rb


def _sortino_from_arr(r: np.ndarray, rf: np.ndarray) -> float:
    ex = r - rf
    dn = np.minimum(ex, 0.0)
    dd_std = float(np.sqrt(np.mean(dn * dn))) * math.sqrt(252.0)
    if dd_std < 1e-12:
        return 0.0
    return float(np.mean(ex) * 252.0 / dd_std)


def _block_bootstrap_diff(r_a: np.ndarray, r_base: np.ndarray, rf: np.ndarray, B: int = 2000, block: int = 21, seed: int = 42) -> tuple[float, float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(r_a)
    n_blocks = math.ceil(n / block)
    diffs = np.empty(B, dtype=np.float64)
    for b in range(B):
        starts = rng.integers(0, n - block + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        diffs[b] = _sortino_from_arr(r_a[idx], rf[idx]) - _sortino_from_arr(r_base[idx], rf[idx])
    mean_d = float(np.mean(diffs))
    p_gt = float(np.mean(diffs <= 0.0))  # one-sided p(new <= base)
    lo, hi = float(np.percentile(diffs, 5)), float(np.percentile(diffs, 95))
    return mean_d, p_gt, lo, hi


def main() -> int:
    t0 = time.time()
    ds = pd.read_pickle(DATA_DIR / "feature_dataset.pkl")
    s6 = pd.read_pickle(DATA_DIR / "stage6_outputs.pkl")
    rets, cash_ret, X_full = ds["returns"], ds["cash_ret"], ds["features"]
    grid = rets.index
    rsp_ret = _read_tr_ret("RSP", grid)
    rets_rsp_core = pd.DataFrame({
        "RSP": rsp_ret, "GLD": rets["GLD"], "TLT": rets["TLT"], "SPY_ORIG": rets["SPY"],
    }, index=grid)
    pe50_map = pd.DataFrame({
        "RSP": rolling_price_perm_entropy((1.0 + rsp_ret.fillna(0.0)).cumprod(), 50, 3),
        "GLD": rolling_price_perm_entropy(ds["prices"]["GLD"], 50, 3),
        "TLT": rolling_price_perm_entropy(ds["prices"]["TLT"], 50, 3),
    }, index=grid)
    p_s6 = s6["preds"]["Blend_Champ+MoESoft"]
    ssm_dsv = s6["ssm_dsv"]

    configs: list[tuple[str, dict[str, Any]]] = [
        # Baseline (exact current production model)
        ("BASE_252d_Hard88",        dict(dd_window=252, dd_budget=0.145)),
        # 1. Shorter rolling DD lookback windows
        ("WIN_189d",                dict(dd_window=189, dd_budget=0.145)),
        ("WIN_126d",                dict(dd_window=126, dd_budget=0.145)),
        ("WIN_84d",                 dict(dd_window=84,  dd_budget=0.145)),
        ("WIN_63d",                 dict(dd_window=63,  dd_budget=0.145)),
        ("WIN_42d",                 dict(dd_window=42,  dd_budget=0.145)),
        # 2. Max cash-lock duration + fresh-start peak reset
        ("LOCK_21d_Reset_s0.35",    dict(max_lock_days=21,  lock_release_scale=0.35, lock_reset_peak=True)),
        ("LOCK_21d_Reset_s0.50",    dict(max_lock_days=21,  lock_release_scale=0.50, lock_reset_peak=True)),
        ("LOCK_42d_Reset_s0.35",    dict(max_lock_days=42,  lock_release_scale=0.35, lock_reset_peak=True)),
        ("LOCK_42d_Reset_s0.50",    dict(max_lock_days=42,  lock_release_scale=0.50, lock_reset_peak=True)),
        ("LOCK_63d_Reset_s0.35",    dict(max_lock_days=63,  lock_release_scale=0.35, lock_reset_peak=True)),
        ("LOCK_63d_Reset_s0.50",    dict(max_lock_days=63,  lock_release_scale=0.50, lock_reset_peak=True)),
        ("LOCK_63d_Reset_s0.75",    dict(max_lock_days=63,  lock_release_scale=0.75, lock_reset_peak=True)),
        ("LOCK_126d_Reset_s0.50",   dict(max_lock_days=126, lock_release_scale=0.50, lock_reset_peak=True)),
        # 3. Minimum risk floor instead of hard 0% Cash cliff
        ("FLOOR_10pct",             dict(dd_floor_mult=0.10)),
        ("FLOOR_20pct",             dict(dd_floor_mult=0.20)),
        ("FLOOR_25pct",             dict(dd_floor_mult=0.25)),
        # 4. Hysteresis re-entry band (check smoothness across 50%-75%!)
        ("HYST_88_to_75",           dict(dd_stop_frac=0.88, dd_release_frac=0.75)),
        ("HYST_88_to_70",           dict(dd_stop_frac=0.88, dd_release_frac=0.70)),
        ("HYST_88_to_65",           dict(dd_stop_frac=0.88, dd_release_frac=0.65)),
        ("HYST_88_to_60",           dict(dd_stop_frac=0.88, dd_release_frac=0.60)),
        ("HYST_88_to_50",           dict(dd_stop_frac=0.88, dd_release_frac=0.50)),
        # 5. Calm-regime early release (VIX < 22 & contango > +2% after K days)
        ("REGIME_21d_s0.50",        dict(regime_release_days=21, regime_release_scale=0.50, lock_reset_peak=True)),
        ("REGIME_42d_s0.50",        dict(regime_release_days=42, regime_release_scale=0.50, lock_reset_peak=True)),
        # 6. Higher DD budget references
        ("BUDGET_16pct",            dict(dd_budget=0.160)),
        ("BUDGET_18pct",            dict(dd_budget=0.180)),
        ("BUDGET_20pct",            dict(dd_budget=0.200)),
        # 7. Pure Trailing -10% Stop (NO DD brake at all — critical ablation!)
        ("NO_DD_BRAKE_PureTrail10", dict(no_dd_brake=True)),
    ]

    rf_arr = cash_ret.reindex(rets_rsp_core.loc["2008-01-02":].index).fillna(0.0).to_numpy(dtype=np.float64)
    rows: list[dict[str, Any]] = []
    base_ret = None
    base_sortino = None

    for name, kw in configs:
        rb = simulate_dd_release(p_s6, ssm_dsv, rets_rsp_core, cash_ret, X_full, pe50_map, **kw)
        m = rb["metrics"]
        w_sig = rb["weights_df"]
        m_0816 = run_custom_backtest(w_sig.loc["2008-01-02":"2016-12-31"], rets_rsp_core[["RSP", "GLD", "TLT"]], cash_ret, rets_rsp_core["SPY_ORIG"], 5.0, 100.0)["metrics"]
        m_1726 = run_custom_backtest(w_sig.loc["2017-01-01":"2026-12-23"], rets_rsp_core[["RSP", "GLD", "TLT"]], cash_ret, rets_rsp_core["SPY_ORIG"], 5.0, 100.0)["metrics"]
        m_1526 = run_custom_backtest(w_sig.loc["2015-01-02":], rets_rsp_core[["RSP", "GLD", "TLT"]], cash_ret, rets_rsp_core["SPY_ORIG"], 5.0, 100.0)["metrics"]
        m_10b = run_custom_backtest(w_sig, rets_rsp_core[["RSP", "GLD", "TLT"]], cash_ret, rets_rsp_core["SPY_ORIG"], 10.0, 100.0)["metrics"]

        if name == "BASE_252d_Hard88":
            base_ret = rb["daily_net"]
            base_sortino = m["sortino"]
            d_srt, p_val, ci_lo, ci_hi = 0.0, 1.0, 0.0, 0.0
        else:
            _, p_val, ci_lo, ci_hi = _block_bootstrap_diff(rb["daily_net"], base_ret, rf_arr, B=2000, block=21, seed=42)
            d_srt = round(m["sortino"] - base_sortino, 3)

        rows.append({
            "variant": name,
            "SRt_08_26": m["sortino"],
            "d_SRt": d_srt,
            "p_vs_base": round(p_val, 4),
            "CI90_lo": round(ci_lo, 3),
            "CI90_hi": round(ci_hi, 3),
            "Shp": m["sharpe"],
            "CAGR": round(m["cagr"] * 100.0, 2),
            "MaxDD": round(m["max_dd"] * 100.0, 2),
            "Calmar": m["calmar"],
            "SRt_08_16": m_0816["sortino"],
            "SRt_17_26": m_1726["sortino"],
            "SRt_15_26": m_1526["sortino"],
            "SRt_10bps": m_10b["sortino"],
            "Turn": m["ann_turnover"],
            "Cash_%": rb["cash_pct"],
            "MaxCashD": rb["max_cash_streak"],
            "Cash26_%": rb["cash_2026_pct"],
            "YTD26_%": rb["ytd_2026_pct"],
            "DDStops": rb["n_dd_stops"],
            "FrcRel": rb["n_forced_releases"],
            "RegRel": rb["n_regime_releases"],
        })

    df = pd.DataFrame(rows).sort_values("SRt_08_26", ascending=False)
    out_csv = RES_DIR / "stage9_dd_brake_release.csv"
    df.to_csv(out_csv, index=False)
    print(f"[STAGE 9] Completed {len(rows)} variants in {time.time() - t0:.1f}s -> {out_csv}\n")
    cols_show = ["variant", "SRt_08_26", "d_SRt", "p_vs_base", "Shp", "CAGR", "MaxDD", "SRt_08_16", "SRt_17_26", "SRt_15_26", "SRt_10bps", "Turn", "Cash_%", "MaxCashD", "Cash26_%", "YTD26_%"]
    print(df[cols_show].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
