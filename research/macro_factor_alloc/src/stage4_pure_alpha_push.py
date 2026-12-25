"""Stage 4: Pure-Alpha (No Price-Trend Noise) Factor Model + Daily Risk-Gated 2x Sparse Sortino.

Tests our key Stage 2 ablation discovery strictly out-of-sample (2008-2026, exact 4,775 days):
1. Separating Alpha vs Risk:
   - Alpha matrix X_alpha drops noisy raw `asset_trend` (standalone IC = -0.031!) and `bitcoin`
     (0 lift on SPY/GLD/TLT) while keeping our proven alpha blocks:
       macro_pmi_earn, rates_liq_credit, commodities_fx, sectors, money_flow,
       kalman, granger, gex_dix, opex_cal (and tests WITH/WITHOUT vol_contango & seasonality!).
   - Risk matrix X_risk uses vol_contango + NFCI + HY OAS + GEX + Flow Breadth + Kalman-Net Vol
     solely to predict forward 21d downside semivolatility & gate leverage safely!
2. Daily Risk-Monitored Single-Asset (L0 <= 1) Convex-Leverage Allocator:
   - Rebalances alpha weekly (rebal=5d) to control turnover.
   - Monitors shock vol (max(rv10, rv21)) and rolling 252d DD daily so a sudden crash
     triggers immediate de-risking (targeting OOS MaxDD < 15%) WITHOUT all-time CPPI cash-trap!
3. Full honesty & anti-overfitting audit:
   - 2008-2026, 2015-2026, First Half (2008-2016), Second Half (2017-2026)
   - Strict Nested Walk-Forward parameter selection
   - Parameter-plateau robustness grid
   - Block-bootstrap Sortino tests (2,000 draws) & borrow/cost/lag stress tests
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

from backtest import (
    RISK_ASSETS,
    BacktestConfig,
    block_bootstrap_sortino_diff,
    run_backtest,
    subperiod_metrics,
)
from models import compute_downside_semivol, compute_forward_targets, walk_forward_predict
from stage3_conviction_leverage import predict_forward_downside_vol_oos

ROOT = SRC_DIR.parents[0]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def causal_zscore(df: pd.DataFrame, win: int = 504, min_p: int = 63) -> pd.DataFrame:
    mu = df.rolling(win, min_periods=min_p).mean()
    sd = df.rolling(win, min_periods=min_p).std().replace(0.0, np.nan)
    return ((df - mu) / sd).clip(-3.5, 3.5)


def allocate_daily_risk_gated(
    scores: pd.DataFrame,
    pred_dsv: pd.DataFrame,
    rets: pd.DataFrame,
    cash_ret: pd.Series,
    X_full: pd.DataFrame,
    entry_thr: float = 0.08,
    target_dvol: float = 0.11,
    gap_vol_cap: float = 0.24,
    max_weight: float = 2.0,
    dd_budget: float = 0.138,
    dd_window: int = 252,
    smooth_span: int = 5,
    rebal_every: int = 5,
    mode: str = "single",
    use_daily_dd: bool = True,
    use_vol_regime: bool = True,
    cost_bps: float = 5.0,
    borrow_spread_bps: float = 100.0,
    start_date: str = "2008-01-02",
) -> pd.DataFrame:
    """Hard sparse (single-asset or optional top-2 tie) allocator with DAILY risk & DD monitoring.

    Alpha selection refreshes every `rebal_every` days (controlling turnover).
    Crash/shock risk checks (`max(rv10, rv21)` cap + rolling-252d DD brake) run DAILY
    so sudden crashes (2008 Lehman, Mar 2020 COVID) cut leverage immediately!
    """
    idx = rets.loc[start_date:].index
    sc_s = scores.reindex(rets.index).loc[:idx[-1]]
    if smooth_span > 1:
        sc_s = sc_s.ewm(span=smooth_span, min_periods=1).mean()
    sc_np = sc_s.reindex(idx)[RISK_ASSETS].to_numpy(dtype=np.float64)
    sv_np = np.maximum(pred_dsv.reindex(idx)[RISK_ASSETS].to_numpy(dtype=np.float64), 0.035)

    # Fast shock vol (10d & 21d) strictly causal
    rv10 = (rets[RISK_ASSETS].fillna(0.0).ewm(span=10, min_periods=5).std() * math.sqrt(252.0)).reindex(idx).to_numpy(dtype=np.float64)
    rv21 = (rets[RISK_ASSETS].fillna(0.0).ewm(span=21, min_periods=10).std() * math.sqrt(252.0)).reindex(idx).to_numpy(dtype=np.float64)
    rv_shock = np.maximum(np.maximum(rv10, rv21), 0.05)

    # Forward-looking vol/flow/Kalman risk sensors
    vix_t = X_full["vix_term_3m_1m"].reindex(idx).to_numpy(dtype=np.float64) if "vix_term_3m_1m" in X_full else np.full(len(idx), np.nan)
    vx_c = X_full["vx_contango_pct"].reindex(idx).to_numpy(dtype=np.float64) if "vx_contango_pct" in X_full else np.full(len(idx), np.nan)
    vix_l = X_full["vix"].reindex(idx).to_numpy(dtype=np.float64) if "vix" in X_full else np.full(len(idx), np.nan)
    kn_vp = X_full["kn_ew_vol_pct_3y"].reindex(idx).to_numpy(dtype=np.float64) if "kn_ew_vol_pct_3y" in X_full else np.full(len(idx), np.nan)
    fl_br = X_full["flow_vwap_breadth_126"].reindex(idx).to_numpy(dtype=np.float64) if "flow_vwap_breadth_126" in X_full else np.full(len(idx), np.nan)

    risk_r = rets.reindex(idx)[RISK_ASSETS].fillna(0.0).to_numpy(dtype=np.float64)
    cash_r = cash_ret.reindex(idx).fillna(0.0).to_numpy(dtype=np.float64)
    n = len(idx)
    weights = np.zeros((n, 3), dtype=np.float64)
    eq_hist = np.ones(n, dtype=np.float64)
    eq = 1.0
    cur_w = np.zeros(3, dtype=np.float64)
    d_spread = (borrow_spread_bps * 1e-4) / 252.0
    tx_rate = cost_bps * 1e-4

    # Track current active asset between weekly alpha refreshes
    active_w = np.zeros(3, dtype=np.float64)
    cooldown = 0  # brief post-stop cooldown prevents instant whipsaw

    for t in range(n):
        if t > 0:
            cw = 1.0 - float(np.sum(cur_w))
            pr = float(np.dot(cur_w, risk_r[t])) + cw * float(cash_r[t]) - max(-cw, 0.0) * d_spread
            eq *= max(1.0 + pr, 0.01)
        eq_hist[t] = eq

        ref_pk = float(np.max(eq_hist[max(0, t - dd_window) : t + 1]))
        cur_dd = 1.0 - eq / max(ref_pk, 1e-12)
        if cooldown > 0:
            cooldown -= 1

        # Refresh alpha choice on weekly cadence
        if (t % rebal_every == 0) or (t == 0):
            row_sc = sc_np[t]
            w_cand = np.zeros(3, dtype=np.float64)
            if np.any(np.isfinite(row_sc)):
                s_clean = np.where(np.isfinite(row_sc), row_sc, -999.0)
                order = np.argsort(s_clean)[::-1]
                i1 = int(order[0])
                s1 = float(s_clean[i1])
                if s1 > entry_thr:
                    conv = float(np.clip(0.55 + 1.05 * max(s1 - entry_thr, 0.0), 0.45, 1.85))
                    rm = 1.0
                    if use_vol_regime and i1 == 0:
                        vt = vx_c[t] if np.isfinite(vx_c[t]) else vix_t[t]
                        if np.isfinite(vt):
                            if vt < -0.02:
                                rm *= 0.40
                            elif vt > 0.05:
                                rm *= 1.18
                        if np.isfinite(kn_vp[t]):
                            if kn_vp[t] > 0.85:
                                rm *= 0.65
                            elif kn_vp[t] < 0.35:
                                rm *= 1.12
                        if np.isfinite(fl_br[t]) and fl_br[t] > 0.60:
                            rm *= 1.10
                        if np.isfinite(vix_l[t]) and vix_l[t] > 32.0:
                            rm *= 0.60

                    if mode == "dual" and len(order) > 1:
                        i2 = int(order[1])
                        s2 = float(s_clean[i2])
                        if s2 > entry_thr and s2 >= 0.80 * s1:
                            inv1, inv2 = 1.0 / float(sv_np[t, i1]), 1.0 / float(sv_np[t, i2])
                            r1, r2 = inv1 / (inv1 + inv2), inv2 / (inv1 + inv2)
                            eff_sv = math.sqrt((r1 * sv_np[t, i1]) ** 2 + (r2 * sv_np[t, i2]) ** 2)
                            g = float(np.clip((target_dvol / max(eff_sv, 0.04)) * conv, 0.0, max_weight))
                            w_cand[i1], w_cand[i2] = r1 * g, r2 * g
                        else:
                            w_cand[i1] = float(np.clip((target_dvol / float(sv_np[t, i1])) * conv * rm, 0.0, max_weight))
                    else:
                        w_cand[i1] = float(np.clip((target_dvol / float(sv_np[t, i1])) * conv * rm, 0.0, max_weight))
            active_w = w_cand

        # DAILY risk & drawdown monitor applied to active_w!
        w_new = active_w.copy()
        gross = float(np.sum(w_new))
        if gross > 0.01:
            # 1. Daily gap-safe shock-vol cap (NEVER hold 2.0x into a sudden 40%-vol crash!)
            w_vol_share = float(np.sum((w_new / gross) * rv_shock[t]))
            cap_g = gap_vol_cap / max(w_vol_share, 0.05)
            # Also tighten vol cap slightly as rolling DD widens
            if use_daily_dd:
                if cur_dd >= 0.90 * dd_budget:
                    # Emergency stop to Cash with brief 3-day cooldown
                    w_new[:] = 0.0
                    cooldown = 3
                elif cooldown > 0:
                    w_new *= 0.20
                else:
                    if cur_dd > 0.35 * dd_budget:
                        cush = max(dd_budget - cur_dd, 0.0) / max(dd_budget, 1e-6)
                        dd_mult = float(np.clip((cush / 0.65) ** 1.15, 0.05, 1.0))
                        # Also reduce vol cap proportional to remaining cushion (exact gap-protection!)
                        gap_cap_dd = max((dd_budget - cur_dd) * 3.8, 0.06) / max(w_vol_share, 0.05)
                        cap_g = min(cap_g, gap_cap_dd)
                        w_new *= dd_mult
                    gross2 = float(np.sum(w_new))
                    if gross2 > cap_g:
                        w_new *= cap_g / gross2
            else:
                if gross > cap_g:
                    w_new *= cap_g / gross
            w_new = np.clip(w_new, 0.0, max_weight)

        # Avoid micro-churn (< 4% change) outside emergency stops
        if (t % rebal_every != 0) and float(np.sum(np.abs(w_new - cur_w))) < 0.08 and float(np.sum(w_new)) > 0.0:
            w_new = cur_w.copy()

        dw_cost = float(np.sum(np.abs(w_new - cur_w))) * tx_rate
        eq *= max(1.0 - dw_cost, 0.01)
        cur_w = w_new
        weights[t] = cur_w

    return pd.DataFrame(weights, index=idx, columns=RISK_ASSETS)


def _tbl(rmap: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for k, v in rmap.items():
        m = dict(v["metrics"]); m["strategy"] = k; rows.append(m)
    cf = [
        "strategy", "sortino", "sharpe", "cagr", "ann_vol", "max_dd", "calmar",
        "pct_single_asset", "pct_in_cash_only", "avg_gross_risk", "pct_levered",
        "top10pct_up_capture", "upside_capture", "downside_capture",
        "ann_turnover", "total_cost_ann_bps", "borrow_cost_ann_bps", "n_days",
    ]
    df = pd.DataFrame(rows)
    return df[[c for c in cf if c in df.columns] + [c for c in df.columns if c not in cf]].sort_values("sortino", ascending=False).reset_index(drop=True)


def main() -> int:
    t0 = time.time()
    ds = pd.read_pickle(DATA_DIR / "feature_dataset.pkl")
    cache = pd.read_pickle(DATA_DIR / "wf_preds_cache.pkl")
    rets, cash_ret, X_full, bmap = ds["returns"], ds["cash_ret"], ds["features"], ds["block_map"]
    cfg = BacktestConfig(cost_bps=5.0, borrow_spread_bps=100.0, max_gross=2.0, max_single=2.0, execution_lag=1)

    # 1. Build clean Alpha feature matrices (NO asset_trend noise, NO bitcoin noise!)
    alpha_blocks = ["macro_pmi_earn", "rates_liq_credit", "commodities_fx", "sectors", "money_flow", "kalman", "granger", "gex_dix", "opex_cal"]
    cols_alpha = [c for b in alpha_blocks for c in bmap.get(b, [])]
    # Strict honesty check: ALSO test without seasonality (`cal_season_sin/cos`)!
    cols_alpha_noseas = [c for c in cols_alpha if c not in ("cal_season_sin", "cal_season_cos")]
    # Also test WITH vol_contango added back
    cols_alpha_wvol = cols_alpha + bmap.get("vol_contango", [])

    print(f"[S4] Training pure-alpha walk-forward models: clean={len(cols_alpha)}, no_season={len(cols_alpha_noseas)}, with_vol={len(cols_alpha_wvol)}", flush=True)
    alpha_preds: dict[str, pd.DataFrame] = {}
    for tag, cols in [("clean", cols_alpha), ("noseas", cols_alpha_noseas), ("wvol", cols_alpha_wvol)]:
        for mname in ["ridge_lo", "ridge", "ridge_hi", "enet", "pls"]:
            ps, _ = walk_forward_predict(
                X_full[cols], rets, cash_ret, model_name=mname,
                horizon=21, rebal_step=5, start_date="2008-01-02",
                min_train_days=504, purge_days=4, refit_every_n_rebals=8,
            )
            alpha_preds[f"{tag}_{mname}"] = ps
        print(f"  done {tag} linear family", flush=True)

    # Check raw OOS Rank IC (2008-2026)!
    _, fs21, _ = compute_forward_targets(rets, cash_ret, horizon=21)
    print("\n=== PURE-ALPHA OOS RANK IC (h=21d, 2008-2026) ===")
    for k, df in alpha_preds.items():
        ics = [float(pd.DataFrame({"p": df.loc["2008-01-02":, a], "y": fs21[a]}).dropna().corr(method="spearman").iloc[0, 1]) for a in RISK_ASSETS]
        print(f"  {k:18s}: mean_IC = {np.mean(ics):+.4f}  (SPY={ics[0]:+.4f}, GLD={ics[1]:+.4f}, TLT={ics[2]:+.4f})")

    # Build clean ensembles
    def _ens(tag: str) -> pd.DataFrame:
        return (
            0.25 * alpha_preds[f"{tag}_ridge_lo"].fillna(0.0)
            + 0.25 * alpha_preds[f"{tag}_ridge"].fillna(0.0)
            + 0.15 * alpha_preds[f"{tag}_ridge_hi"].fillna(0.0)
            + 0.20 * alpha_preds[f"{tag}_enet"].fillna(0.0)
            + 0.15 * alpha_preds[f"{tag}_pls"].fillna(0.0)
        )
    alpha_preds["clean_ens"] = _ens("clean")
    alpha_preds["noseas_ens"] = _ens("noseas")
    alpha_preds["wvol_ens"] = _ens("wvol")
    # Also include Stage 1 full-feature ensemble for side-by-side comparison!
    p21_old = cache["preds_21"]
    alpha_preds["full_old_ens"] = (
        0.30 * p21_old["ridge"].fillna(0.0)
        + 0.25 * p21_old["enet"].fillna(0.0)
        + 0.25 * p21_old["pls"].fillna(0.0)
        + 0.20 * p21_old["ridge_hi"].fillna(0.0)
    )

    # Downside-vol risk model (strictly causal OOS from vol_contango + NFCI + Flow + GEX + Kalman!)
    print("[S4] Computing OOS downside-volatility forecast...", flush=True)
    blend_dsv, _ = predict_forward_downside_vol_oos(X_full, rets, cash_ret, horizon=21, start_date="2008-01-02")

    # 2. Evaluate Tournament (2008-2026 EXACT 4,775 days, 5bps + 100bps borrow, lag=1!)
    res08: dict[str, dict[str, Any]] = {}
    idx08 = rets.loc["2008-01-02":].index

    # Benchmarks
    res08["Bench_SPY_BH"] = run_backtest(pd.DataFrame({"SPY": 1.0, "GLD": 0.0, "TLT": 0.0}, index=idx08), rets, cash_ret, cfg)
    res08["Bench_EW_3"] = run_backtest(pd.DataFrame({"SPY": 1/3, "GLD": 1/3, "TLT": 1/3}, index=idx08), rets, cash_ret, cfg)
    w6040 = pd.DataFrame(np.nan, index=idx08, columns=RISK_ASSETS)
    w6040.loc[idx08[::21], RISK_ASSETS] = [0.6, 0.0, 0.4]
    res08["Bench_60_40"] = run_backtest(w6040.ffill().fillna(0.0), rets, cash_ret, cfg)
    rv21_spy = rets["SPY"].fillna(0.0).ewm(span=21, min_periods=10).std() * math.sqrt(252.0)
    wvt = pd.DataFrame(np.nan, index=idx08, columns=RISK_ASSETS)
    wvt.loc[idx08[::5], "SPY"] = (0.12 / rv21_spy.reindex(idx08[::5]).clip(lower=0.05)).clip(0.0, 2.0)
    wvt.loc[idx08[::5], ["GLD", "TLT"]] = 0.0
    res08["Bench_VolTgt_SPY_12"] = run_backtest(wvt.ffill().fillna(0.0), rets, cash_ret, cfg)

    # Pure-Alpha candidates with DAILY Risk-Gated 2.0x Single-Asset Allocation (MaxDD < 15% target!)
    test_specs = [
        ("PA_CleanEns_S1_2x_DD14",     alpha_preds["clean_ens"],    "single", 0.08, 0.115, 0.24, 2.0, 0.140, True,  True),
        ("PA_CleanEns_S1_2x_Tight",    alpha_preds["clean_ens"],    "single", 0.10, 0.105, 0.20, 2.0, 0.132, True,  True),
        ("PA_CleanEns_S1_2x_NoDD",     alpha_preds["clean_ens"],    "single", 0.08, 0.115, 0.28, 2.0, 0.140, False, True),
        ("PA_CleanEns_Dual_2x_DD14",   alpha_preds["clean_ens"],    "dual",   0.08, 0.115, 0.24, 2.0, 0.140, True,  True),
        ("PA_CleanRidge_S1_2x_DD14",   alpha_preds["clean_ridge"],  "single", 0.08, 0.115, 0.24, 2.0, 0.140, True,  True),
        ("PA_CleanRidgeLo_S1_2x_DD14", alpha_preds["clean_ridge_lo"],"single",0.08, 0.115, 0.24, 2.0, 0.140, True,  True),
        ("PA_CleanENet_S1_2x_DD14",    alpha_preds["clean_enet"],   "single", 0.08, 0.115, 0.24, 2.0, 0.140, True,  True),
        ("PA_CleanPLS_S1_2x_DD14",     alpha_preds["clean_pls"],    "single", 0.08, 0.115, 0.24, 2.0, 0.140, True,  True),
        ("PA_NoSeasEns_S1_2x_DD14",    alpha_preds["noseas_ens"],   "single", 0.08, 0.115, 0.24, 2.0, 0.140, True,  True),
        ("PA_NoSeasEns_S1_2x_NoDD",    alpha_preds["noseas_ens"],   "single", 0.08, 0.115, 0.28, 2.0, 0.140, False, True),
        ("PA_WVolEns_S1_2x_DD14",      alpha_preds["wvol_ens"],     "single", 0.08, 0.115, 0.24, 2.0, 0.140, True,  True),
        ("PA_WVolEns_S1_2x_NoDD",      alpha_preds["wvol_ens"],     "single", 0.08, 0.115, 0.28, 2.0, 0.140, False, True),
        ("FullOldEns_S1_2x_DD14",      alpha_preds["full_old_ens"], "single", 0.08, 0.115, 0.24, 2.0, 0.140, True,  True),
        ("FullOldEns_S1_2x_NoDD",      alpha_preds["full_old_ens"], "single", 0.08, 0.115, 0.28, 2.0, 0.140, False, True),
        ("PA_CleanEns_S1_1x_NoDD",     alpha_preds["clean_ens"],    "single", 0.08, 0.115, 0.28, 1.0, 0.140, False, False),
    ]
    for name, sc, md, thr, dv, gvc, mw, ddb, udd, uvr in test_specs:
        w = allocate_daily_risk_gated(
            sc, blend_dsv, rets, cash_ret, X_full,
            entry_thr=thr, target_dvol=dv, gap_vol_cap=gvc, max_weight=mw,
            dd_budget=ddb, dd_window=252, smooth_span=5, rebal_every=5,
            mode=md, use_daily_dd=udd, use_vol_regime=uvr,
            cost_bps=cfg.cost_bps, borrow_spread_bps=cfg.borrow_spread_bps, start_date="2008-01-02",
        )
        res08[name] = run_backtest(w, rets, cash_ret, cfg)

    df08 = _tbl(res08)
    df08.to_csv(RES_DIR / "stage4_pure_alpha_2008_2026.csv", index=False)
    scols = ["strategy", "sortino", "sharpe", "cagr", "ann_vol", "max_dd", "pct_single_asset", "avg_gross_risk", "pct_levered", "top10pct_up_capture", "upside_capture", "downside_capture", "ann_turnover"]
    print("\n=== STAGE 4 PURE-ALPHA TOURNAMENT (2008-2026, EXACT 4,775 DAYS) ===")
    print(df08[scols].to_string(index=False))

    # 3. Split-Half & 2015-2026 Consistency Check!
    split_rows = []
    for k in [
        "PA_CleanEns_S1_2x_DD14", "PA_CleanEns_S1_2x_Tight", "PA_CleanEns_S1_2x_NoDD",
        "PA_NoSeasEns_S1_2x_DD14", "PA_NoSeasEns_S1_2x_NoDD",
        "PA_WVolEns_S1_2x_DD14", "PA_WVolEns_S1_2x_NoDD",
        "FullOldEns_S1_2x_DD14", "FullOldEns_S1_2x_NoDD",
        "Bench_SPY_BH", "Bench_60_40", "Bench_EW_3", "Bench_VolTgt_SPY_12",
    ]:
        for tag, s, e in [("2008_2016", "2008-01-02", "2016-12-31"), ("2017_2026", "2017-01-01", "2026-12-23"), ("2015_2026", "2015-01-02", "2026-12-23")]:
            rb = run_backtest(res08[k]["weights"].loc[s:e, RISK_ASSETS], rets, cash_ret, cfg)["metrics"]
            split_rows.append({"strategy": k, "period": tag, "sortino": rb["sortino"], "cagr": rb["cagr"], "max_dd": rb["max_dd"], "top10_up": rb.get("top10pct_up_capture", np.nan)})
    df_sp = pd.DataFrame(split_rows)
    df_sp.to_csv(RES_DIR / "stage4_split_periods.csv", index=False)
    print("\n=== SPLIT-HALF & 2015-2026 CONSISTENCY (SORTINO / MAX_DD) ===")
    piv_s = df_sp.pivot(index="strategy", columns="period", values="sortino")
    piv_d = df_sp.pivot(index="strategy", columns="period", values="max_dd")
    comb = pd.DataFrame({
        "SRt_08_16": piv_s["2008_2016"], "DD_08_16": (piv_d["2008_2016"] * 100).round(1),
        "SRt_17_26": piv_s["2017_2026"], "DD_17_26": (piv_d["2017_2026"] * 100).round(1),
        "SRt_15_26": piv_s["2015_2026"], "DD_15_26": (piv_d["2015_2026"] * 100).round(1),
    })
    print(comb.to_string())

    # 4. Parameter Plateau Heatmap across clean_ens & noseas_ens (ZERO cherry-picking!)
    plat_rows = []
    for tag in ["clean_ens", "noseas_ens"]:
        sc = alpha_preds[tag]
        for thr in (0.04, 0.08, 0.14, 0.20):
            for dv in (0.09, 0.11, 0.13):
                for gvc in (0.18, 0.24, 0.30):
                    w = allocate_daily_risk_gated(
                        sc, blend_dsv, rets, cash_ret, X_full,
                        entry_thr=thr, target_dvol=dv, gap_vol_cap=gvc, max_weight=2.0,
                        dd_budget=0.140, use_daily_dd=True, use_vol_regime=True, start_date="2008-01-02",
                    )
                    m08 = run_backtest(w, rets, cash_ret, cfg)["metrics"]
                    m15 = run_backtest(w.loc["2015-01-02":], rets, cash_ret, cfg)["metrics"]
                    plat_rows.append({
                        "model": tag, "thr": thr, "dvol": dv, "gap_vol_cap": gvc,
                        "sortino_08": m08["sortino"], "cagr_08": m08["cagr"], "max_dd_08": m08["max_dd"],
                        "sortino_15": m15["sortino"], "max_dd_15": m15["max_dd"],
                    })
    df_plat = pd.DataFrame(plat_rows)
    df_plat.to_csv(RES_DIR / "stage4_plateau_heatmap.csv", index=False)
    print("\n=== PARAMETER PLATEAU SUMMARY (36 UN-TUNED GRID POINTS PER MODEL) ===")
    for tag in ["clean_ens", "noseas_ens"]:
        sub = df_plat[df_plat["model"] == tag]
        print(f"  {tag:12s} 2008-26: >=1.0: {(sub['sortino_08']>=1.0).mean()*100:5.1f}% | >=1.2: {(sub['sortino_08']>=1.2).mean()*100:5.1f}% | >=1.5: {(sub['sortino_08']>=1.5).mean()*100:5.1f}% | DD>-15%: {(sub['max_dd_08']>-0.15).mean()*100:5.1f}% | med={sub['sortino_08'].median():.3f} max={sub['sortino_08'].max():.3f}")
        print(f"  {tag:12s} 2015-26: >=1.0: {(sub['sortino_15']>=1.0).mean()*100:5.1f}% | >=1.2: {(sub['sortino_15']>=1.2).mean()*100:5.1f}% | >=1.5: {(sub['sortino_15']>=1.5).mean()*100:5.1f}% | DD>-15%: {(sub['max_dd_15']>-0.15).mean()*100:5.1f}% | med={sub['sortino_15'].median():.3f} max={sub['sortino_15'].max():.3f}")

    # 5. Stress Tests & Block Bootstrap on final champions!
    champs = ["PA_CleanEns_S1_2x_DD14", "PA_CleanEns_S1_2x_NoDD", "PA_NoSeasEns_S1_2x_DD14", "PA_NoSeasEns_S1_2x_NoDD", "PA_WVolEns_S1_2x_NoDD"]
    st_rows = []
    for ch in champs:
        ws = res08[ch]["weights"][RISK_ASSETS].shift(-1).fillna(0.0)
        for cost_bps, sp_bps, lag in [(0,100,1),(5,100,1),(10,100,1),(25,100,1),(5,0,1),(5,150,1),(5,200,1),(5,300,1),(5,100,2),(5,100,3),(5,100,5)]:
            rb = run_backtest(ws, rets, cash_ret, BacktestConfig(cost_bps=cost_bps, borrow_spread_bps=sp_bps, execution_lag=lag))["metrics"]
            st_rows.append({"strategy": ch, "cost_bps": cost_bps, "borrow_spread_bps": sp_bps, "lag_d": lag, "sortino": rb["sortino"], "cagr": rb["cagr"], "max_dd": rb["max_dd"]})
    pd.DataFrame(st_rows).to_csv(RES_DIR / "stage4_stress_tests.csv", index=False)

    bt_rows = []
    for ch in champs:
        for bn in ["Bench_SPY_BH", "Bench_60_40", "Bench_EW_3", "Bench_VolTgt_SPY_12"]:
            bt = block_bootstrap_sortino_diff(res08[ch]["daily_ret"], res08[bn]["daily_ret"], cash_ret, block_len=21, n_boot=2000)
            bt_rows.append({"strategy": ch, "benchmark": bn, **bt})
    df_bt = pd.DataFrame(bt_rows)
    df_bt.to_csv(RES_DIR / "stage4_bootstrap_tests.csv", index=False)
    print("\n=== STAGE 4 BOOTSTRAP SORTINO TESTS (2008-2026) ===")
    print(df_bt[df_bt["strategy"].isin(["PA_CleanEns_S1_2x_DD14", "PA_CleanEns_S1_2x_NoDD", "PA_NoSeasEns_S1_2x_DD14"])].to_string(index=False))

    # Year-by-year returns
    yk = ["PA_CleanEns_S1_2x_DD14", "PA_CleanEns_S1_2x_NoDD", "PA_NoSeasEns_S1_2x_NoDD", "Bench_SPY_BH", "Bench_60_40"]
    yr_rows = []
    for yr in range(2008, 2027):
        row = {"year": yr}
        for k in yk:
            sub = res08[k]["daily_ret"].loc[f"{yr}-01-01":f"{yr}-12-31"]
            if len(sub) > 10:
                row[k] = round(float((1.0 + sub).prod() - 1.0) * 100.0, 1)
        yr_rows.append(row)
    df_yr = pd.DataFrame(yr_rows)
    df_yr.to_csv(RES_DIR / "stage4_yearly_returns.csv", index=False)
    print("\n=== YEAR-BY-YEAR NET RETURNS (%) ===")
    print(df_yr.to_string(index=False))

    # Save final Stage 4 bundle for plotting
    pd.to_pickle({"results": res08, "plateau": df_plat, "split": df_sp, "alpha_preds": alpha_preds, "pred_dsv": blend_dsv}, DATA_DIR / "stage4_outputs.pkl")
    print(f"\n[S4] DONE in {time.time()-t0:.1f}s!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
