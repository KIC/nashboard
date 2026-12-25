"""Stage 8: Event-Driven Rebalancing & Stop-Loss Study on the RSP + PE_50 Model Portfolio.

Baseline: `S7B_RSP + PE50` (Mo_Blend+MoESoft alpha, SSM_DSV_Blend risk, PE_50 on RSP close prices,
strict monthly rebalance reb=21d, 2008-2026 exact 4,775 days, 5 bps + 100 bps borrow, lag=1d):
  Sortino = 1.471, Sharpe = 0.997, CAGR = 17.6%, MaxDD = -22.3%, Turn = 22.1x.

Tests:
  A. Event-Driven Rebalancing Triggers (instead of or augmenting strict monthly interval):
     1. Single-asset sigma-move trigger: |r_t| >= k * sigma_21 (k = 1.2, 1.5, 2.0, 2.5)
     2. Weight-drift threshold trigger: |w_desired - w_current| >= tau (tau = 0.15, 0.25, 0.35, 0.50)
     3. Asset-flip / Cash-exit trigger: only rebalance when winning asset changes or exits to Cash
     4. Hybrid: Monthly baseline + sigma shock OR weight drift threshold
     5. Bi-weekly & Weekly baselines for context
  B. Stop-Loss Limits (honestly checking whether they help or whipsaw!):
     1. Trailing stop-loss from position entry peak: -5%, -7%, -10%, -12%, -15% (with cooldowns 0d, 5d, 10d, 20d)
     2. Hard 1-day shock stop (-2.5σ or -3.0σ down day -> cut to Cash for cooldown)
     3. Hard 5-day plunge stop (-6% or -8% in 5d)
  C. Cost sensitivity (0 / 5 / 10 bps) & 2008-16 / 2017-26 / 2015-26 split consistency!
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

from backtest import BacktestConfig, RISK_ASSETS, block_bootstrap_sortino_diff, compute_metrics
from stage7_entropy_sectors_rsp import _read_tr_ret, run_custom_backtest
from stage7b_perm_entropy_exact import rolling_price_perm_entropy

ROOT = SRC_DIR.parents[0]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def simulate_event_rebal(
    scores: pd.DataFrame,
    pred_dsv: pd.DataFrame,
    rets_rsp_core: pd.DataFrame,  # columns: ['RSP', 'GLD', 'TLT']
    cash_ret: pd.Series,
    X_full: pd.DataFrame,
    pe50_map: pd.DataFrame,       # columns: ['RSP', 'GLD', 'TLT']
    *,
    base_interval: int | None = 21,       # None = pure event-driven (no calendar trigger)
    sigma_trigger: float | None = None,   # e.g. 1.2 -> rebalance if any asset |r_t| >= 1.2 * rv21_daily
    drift_trigger: float | None = None,   # e.g. 0.25 -> rebalance if sum(|w_des - w_cur|) >= 0.25
    flip_trigger: bool = False,           # rebalance if winning asset changes or Cash exit flips
    stop_loss_pct: float | None = None,   # trailing stop from entry peak, e.g. 0.08 = -8%
    stop_cooldown: int = 10,              # trading days to stay out after stop-loss
    day_plunge_sigma: float | None = None,# single-day down shock stop, e.g. -2.5
    plunge_5d_pct: float | None = None,   # 5-day plunge stop, e.g. 0.07 = -7%
    pe_span: float = 0.30,
    entry_thr: float = 0.08,
    high_thr: float = 0.48,
    target_dvol: float = 0.075,
    gap_vol_cap: float = 0.30,
    dd_budget: float = 0.145,
    smooth_span: int = 10,
    max_weight: float = 2.0,
    cost_bps: float = 5.0,
    borrow_spread_bps: float = 100.0,
    start_date: str = "2008-01-02",
    return_events: bool = False,
) -> dict[str, Any]:
    """Strictly causal simulator supporting calendar, sigma, drift, flip triggers & stop-losses."""
    cols = ["RSP", "GLD", "TLT"]
    idx = rets_rsp_core.loc[start_date:].index
    sc_s = scores.reindex(rets_rsp_core.index).loc[:idx[-1]].rename(columns={"SPY": "RSP"})
    if smooth_span > 1:
        sc_s = sc_s.ewm(span=smooth_span, min_periods=1).mean()
    sc_np = sc_s.reindex(idx)[cols].to_numpy(dtype=np.float64)

    sv_s = pred_dsv.reindex(rets_rsp_core.index).rename(columns={"SPY": "RSP"})
    sv_np = np.maximum(sv_s.reindex(idx)[cols].to_numpy(dtype=np.float64), 0.035)

    r_full = rets_rsp_core[cols].fillna(0.0)
    rv5 = (r_full.ewm(span=5, min_periods=3).std() * math.sqrt(252.0)).reindex(idx).to_numpy(dtype=np.float64)
    rv21 = (r_full.ewm(span=21, min_periods=10).std() * math.sqrt(252.0)).reindex(idx).to_numpy(dtype=np.float64)
    rv21_daily = np.maximum((r_full.ewm(span=21, min_periods=10).std().shift(1)).reindex(idx).to_numpy(dtype=np.float64), 0.004)
    rv_shock = np.maximum(np.maximum(rv5, rv21), 0.05)

    # 5-day trailing cumulative return per asset (for plunge stop)
    ret5_np = ((1.0 + r_full).rolling(5).apply(np.prod, raw=True) - 1.0).reindex(idx).to_numpy(dtype=np.float64)

    # Exact causal PE_50 rolling 2Y percentile multiplier (exact match to S7B_RSP + PE50!)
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
    events: list[dict[str, Any]] = []
    n_rebal_days = 0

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
        # Update synthetic prices & portfolio equity from yesterday's held weight
        asset_px *= np.maximum(1.0 + risk_r[t], 0.1)
        if t > 0:
            cw = 1.0 - float(np.sum(cur_w))
            pr = float(np.dot(cur_w, risk_r[t])) + cw * float(cash_r[t]) - max(-cw, 0.0) * d_spread
            eq *= max(1.0 + pr, 0.01)
        eq_hist[t] = eq
        cur_dd = 1.0 - eq / max(float(np.max(eq_hist[max(0, t - 252) : t + 1])), 1e-12)
        if stop_cd > 0:
            stop_cd -= 1
        if dd_cd > 0:
            dd_cd -= 1

        # Update trailing entry peak for currently held asset
        if cur_asset >= 0 and cur_w[cur_asset] > 0.05:
            if asset_px[cur_asset] > entry_peak_px:
                entry_peak_px = float(asset_px[cur_asset])

        # Compute candidate desired weight today
        des_i, des_raw_wt = _compute_desired_alpha(t)
        des_w = np.zeros(3, dtype=np.float64)
        if des_i >= 0 and des_raw_wt > 0.0:
            des_w[des_i] = float(np.clip(des_raw_wt * pe_mult[t, des_i], 0.0, max_weight))

        # Determine whether a rebalance trigger fires today!
        trigger: str | None = None
        if t == 0:
            trigger = "Initial"
        elif base_interval is not None and (t % base_interval == 0):
            trigger = "Scheduled"
        if trigger is None and flip_trigger:
            if des_i != active_i:
                trigger = "AssetFlip"
        if trigger is None and sigma_trigger is not None:
            # Check if any asset (or held asset) had >= k * sigma daily move!
            z_moves = np.abs(risk_r[t]) / rv21_daily[t]
            max_z = float(np.max(z_moves))
            if max_z >= sigma_trigger:
                trigger = f"SigmaMove({max_z:.1f}s)"
        if trigger is None and drift_trigger is not None:
            # Estimate target weight post-risk-cap for clean drift measurement
            diff_l1 = float(np.sum(np.abs(des_w - cur_w)))
            if diff_l1 >= drift_trigger:
                trigger = f"Drift({diff_l1:.2f})"

        # Check Stop-Loss / Shock-Plunge triggers on currently held asset!
        stop_hit: str | None = None
        if cur_asset >= 0 and cur_w[cur_asset] > 0.05 and stop_cd == 0:
            if stop_loss_pct is not None:
                pos_dd = 1.0 - float(asset_px[cur_asset]) / max(entry_peak_px, 1e-12)
                if pos_dd >= stop_loss_pct:
                    stop_hit = f"TrailStop(-{pos_dd*100:.1f}%)"
            if stop_hit is None and day_plunge_sigma is not None:
                z_cur = float(risk_r[t, cur_asset]) / float(rv21_daily[t, cur_asset])
                if z_cur <= day_plunge_sigma:
                    stop_hit = f"DayPlunge({z_cur:.1f}s)"
            if stop_hit is None and plunge_5d_pct is not None:
                r5_cur = float(ret5_np[t, cur_asset])
                if np.isfinite(r5_cur) and r5_cur <= -plunge_5d_pct:
                    stop_hit = f"5dPlunge({r5_cur*100:.1f}%)"

        if stop_hit is not None:
            active_i, active_wt = -1, 0.0
            stop_cd = max(1, stop_cooldown)
            trigger = stop_hit
        elif trigger is not None and stop_cd == 0:
            active_i, active_wt = des_i, des_raw_wt

        # Daily risk cap + rolling-252d DD brake (exact match to Stage 5/7B!)
        w_new = np.zeros(3, dtype=np.float64)
        if stop_cd == 0 and active_i >= 0 and active_wt > 0.0:
            v_sh = float(rv_shock[t, active_i])
            wt = min(active_wt, gap_vol_cap / max(v_sh, 0.05))
            if cur_dd >= 0.88 * dd_budget:
                wt = 0.0
                dd_cd = 4
                if trigger is None:
                    trigger = "DDBrakeStop"
            elif dd_cd > 0:
                wt *= 0.20
            elif cur_dd > 0.30 * dd_budget:
                cush = max(dd_budget - cur_dd, 0.0) / dd_budget
                wt = min(wt * float(np.clip((cush / 0.70) ** 1.15, 0.05, 1.0)), max((dd_budget - cur_dd) * 3.2, 0.05) / max(v_sh, 0.05))
            # Apply PE_50 predictability multiplier (EXACT match to S7B_RSP + PE50!)
            wt = float(np.clip(wt * pe_mult[t, active_i], 0.0, max_weight))
            w_new[active_i] = wt

        # Suppress tiny non-event daily micro-adjustments (< 0.08)
        if (trigger is None) and float(np.sum(np.abs(w_new - cur_w))) < 0.08 and float(np.sum(w_new)) > 0.0:
            w_new = cur_w.copy()

        trade_l1 = float(np.sum(np.abs(w_new - cur_w)))
        if trade_l1 >= 0.04 or trigger is not None:
            if trade_l1 >= 0.04:
                n_rebal_days += 1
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

        # Update entry peak when entering/switching asset
        new_asset = int(np.argmax(w_new)) if float(np.sum(w_new)) > 0.05 else -1
        if new_asset != cur_asset:
            cur_asset = new_asset
            entry_peak_px = float(asset_px[cur_asset]) if cur_asset >= 0 else 1.0

        eq *= max(1.0 - trade_l1 * tx_rate, 0.01)
        cur_w = w_new
        weights[t] = cur_w

    w_df = pd.DataFrame(weights, index=idx, columns=cols)
    rb = run_custom_backtest(w_df, rets_rsp_core[cols], cash_ret, rets_rsp_core["SPY_ORIG"], cost_bps, borrow_spread_bps, max_gross=max_weight)
    rb["metrics"]["rebal_days_per_yr"] = round(n_rebal_days / (len(idx) / 252.0), 1)
    if return_events:
        rb["events"] = events
    return rb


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
        # Baselines (calendar)
        ("BASE_Monthly_21d",         dict(base_interval=21)),
        ("CAL_Biweekly_10d",         dict(base_interval=10)),
        ("CAL_Weekly_5d",            dict(base_interval=5)),
        # Sigma-move event triggers (pure + hybrid with monthly!)
        ("EVT_Sigma1.2_Pure",        dict(base_interval=None, sigma_trigger=1.2)),
        ("EVT_Sigma1.5_Pure",        dict(base_interval=None, sigma_trigger=1.5)),
        ("EVT_Sigma2.0_Pure",        dict(base_interval=None, sigma_trigger=2.0)),
        ("EVT_Sigma2.5_Pure",        dict(base_interval=None, sigma_trigger=2.5)),
        ("HYB_Mo+Sigma1.2",          dict(base_interval=21, sigma_trigger=1.2)),
        ("HYB_Mo+Sigma1.5",          dict(base_interval=21, sigma_trigger=1.5)),
        ("HYB_Mo+Sigma2.0",          dict(base_interval=21, sigma_trigger=2.0)),
        # Weight-drift threshold triggers
        ("EVT_Drift0.20_Pure",       dict(base_interval=None, drift_trigger=0.20)),
        ("EVT_Drift0.35_Pure",       dict(base_interval=None, drift_trigger=0.35)),
        ("EVT_Drift0.50_Pure",       dict(base_interval=None, drift_trigger=0.50)),
        ("EVT_Drift0.70_Pure",       dict(base_interval=None, drift_trigger=0.70)),
        ("HYB_Mo+Drift0.35",         dict(base_interval=21, drift_trigger=0.35)),
        ("HYB_Mo+Drift0.50",         dict(base_interval=21, drift_trigger=0.50)),
        # Asset-flip triggers
        ("EVT_Flip_Pure",            dict(base_interval=None, flip_trigger=True)),
        ("HYB_Mo+Flip",              dict(base_interval=21, flip_trigger=True)),
        ("EVT_Flip+Sigma1.5",        dict(base_interval=None, flip_trigger=True, sigma_trigger=1.5)),
        ("EVT_Flip+Drift0.40",       dict(base_interval=None, flip_trigger=True, drift_trigger=0.40)),
        # Stop-loss limits on Monthly baseline!
        ("STOP_Trail5%_cd10",        dict(base_interval=21, stop_loss_pct=0.05, stop_cooldown=10)),
        ("STOP_Trail7%_cd10",        dict(base_interval=21, stop_loss_pct=0.07, stop_cooldown=10)),
        ("STOP_Trail10%_cd10",       dict(base_interval=21, stop_loss_pct=0.10, stop_cooldown=10)),
        ("STOP_Trail12%_cd10",       dict(base_interval=21, stop_loss_pct=0.12, stop_cooldown=10)),
        ("STOP_Trail10%_cd0",        dict(base_interval=21, stop_loss_pct=0.10, stop_cooldown=0)),
        ("STOP_Trail10%_cd20",       dict(base_interval=21, stop_loss_pct=0.10, stop_cooldown=20)),
        ("STOP_DayPlunge-2.5s_cd5",  dict(base_interval=21, day_plunge_sigma=-2.5, stop_cooldown=5)),
        ("STOP_DayPlunge-3.0s_cd5",  dict(base_interval=21, day_plunge_sigma=-3.0, stop_cooldown=5)),
        ("STOP_5dPlunge-6%_cd5",     dict(base_interval=21, plunge_5d_pct=0.06, stop_cooldown=5)),
        ("STOP_5dPlunge-8%_cd5",     dict(base_interval=21, plunge_5d_pct=0.08, stop_cooldown=5)),
    ]

    rows = []
    res_map = {}
    for name, kw in configs:
        rb = simulate_event_rebal(p_s6, ssm_dsv, rets_rsp_core, cash_ret, X_full, pe50_map, **kw)
        res_map[name] = rb
        m = rb["metrics"]
        w_sig = rb["weights"].shift(-1).fillna(0.0)
        m15 = run_custom_backtest(w_sig.loc["2015-01-02":], rets_rsp_core[["RSP","GLD","TLT"]], cash_ret, rets_rsp_core["SPY_ORIG"], 5.0, 100.0)["metrics"]
        m08_16 = run_custom_backtest(w_sig.loc["2008-01-02":"2016-12-31"], rets_rsp_core[["RSP","GLD","TLT"]], cash_ret, rets_rsp_core["SPY_ORIG"], 5.0, 100.0)["metrics"]
        m17_26 = run_custom_backtest(w_sig.loc["2017-01-01":"2026-12-23"], rets_rsp_core[["RSP","GLD","TLT"]], cash_ret, rets_rsp_core["SPY_ORIG"], 5.0, 100.0)["metrics"]
        m10bps = run_custom_backtest(w_sig, rets_rsp_core[["RSP","GLD","TLT"]], cash_ret, rets_rsp_core["SPY_ORIG"], 10.0, 100.0)["metrics"]
        rows.append({
            "variant": name,
            "SRt_08_26": m["sortino"], "Shp": m["sharpe"],
            "CAGR": round(m["cagr"]*100, 1), "MaxDD": round(m["max_dd"]*100, 1),
            "SRt_08_16": m08_16["sortino"], "SRt_17_26": m17_26["sortino"],
            "SRt_15_26": m15["sortino"], "SRt_10bps": m10bps["sortino"],
            "Turn": m["ann_turnover"], "Reb_yr": m["rebal_days_per_yr"],
            "DnCap": m.get("downside_capture", 0),
        })

    df = pd.DataFrame(rows).sort_values("SRt_08_26", ascending=False).reset_index(drop=True)
    df.to_csv(RES_DIR / "stage8_event_rebal_stoploss.csv", index=False)
    print("\n=== STAGE 8: EVENT-DRIVEN REBALANCING & STOP-LOSS STUDY (RSP + PE_50, 2008-2026) ===")
    print(df.to_string(index=False))

    # Bootstrap top 5 vs BASE_Monthly_21d
    ref = res_map["BASE_Monthly_21d"]["daily_ret"]
    print("\n=== BOOTSTRAP VS BASE_Monthly_21d ===")
    for nm in df["variant"].head(6).tolist():
        if nm == "BASE_Monthly_21d":
            continue
        bt = block_bootstrap_sortino_diff(res_map[nm]["daily_ret"], ref, cash_ret, block_len=21, n_boot=2000)
        print(f"  {nm:26s}: diff={bt['diff']:+.3f}  p={bt['p_value']:.4f}  90%CI=[{bt['ci_lo']:+.3f}, {bt['ci_hi']:+.3f}]")

    print(f"\n[S8] DONE in {time.time()-t0:.1f}s!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
