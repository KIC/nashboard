"""Execute the complete Sparse Sortino Macro-Factor Allocation Research Study."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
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
from models import (
    allocate_weights,
    compute_downside_semivol,
    compute_forward_targets,
    compute_macro_regime_scores,
    sparse_sortino_cvx_allocator,
    train_torch_sparse_sortino_policy,
    walk_forward_predict,
)

ROOT = SRC_DIR.parents[0]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def newey_west_tstat(x: np.ndarray, lags: int = 21) -> float:
    """Newey-West HAC t-statistic for mean(x) == 0."""
    v = x[np.isfinite(x)]
    n = len(v)
    if n < 20:
        return np.nan
    m = float(np.mean(v))
    d = v - m
    var = float(np.dot(d, d)) / n
    for k in range(1, min(lags, n // 4) + 1):
        w = 1.0 - k / (lags + 1.0)
        cov = float(np.dot(d[k:], d[:-k])) / n
        var += 2.0 * w * cov
    se = math.sqrt(max(var / n, 1e-16))
    return float(m / se)


def run_opex_audit(ds: dict[str, Any]) -> pd.DataFrame:
    """Audit real historical SPY return & volatility around OPEX / VIX-ex / Month-End windows."""
    rets = ds["returns"]["SPY"]
    opex = ds["blocks"]["opex_cal"]
    idx = rets.loc["2008-01-02":].index
    r = rets.loc[idx]
    rows = []
    # Next-day return conditioned on day t flag (strictly causal!)
    r_next = r.shift(-1)
    for col in ["opex_week", "opex_post_week", "opex_quad_week", "opex_vix_week", "cal_month_end_3d", "cal_month_start_3d", "cal_quarter_end"]:
        f = opex.loc[idx, col] == 1.0
        on = r_next[f].dropna()
        off = r_next[~f].dropna()
        ann_on = float(on.mean()) * 252.0
        ann_off = float(off.mean()) * 252.0
        vol_on = float(on.std()) * math.sqrt(252.0)
        vol_off = float(off.std()) * math.sqrt(252.0)
        diff = float(on.mean() - off.mean())
        se = math.sqrt(float(on.var()) / max(len(on), 1) + float(off.var()) / max(len(off), 1))
        rows.append({
            "window": col,
            "n_days_on": int(len(on)),
            "ann_ret_on": round(ann_on, 4),
            "ann_ret_off": round(ann_off, 4),
            "diff_ann_ret": round(ann_on - ann_off, 4),
            "t_stat_ret": round(diff / max(se, 1e-10), 2),
            "ann_vol_on": round(vol_on, 4),
            "ann_vol_off": round(vol_off, 4),
            "vol_ratio_on_off": round(vol_on / max(vol_off, 1e-6), 3),
        })
    return pd.DataFrame(rows)


def compute_prediction_ic_table(
    preds_map: dict[str, pd.DataFrame],
    rets: pd.DataFrame,
    cash_ret: pd.Series,
    start_date: str = "2008-01-02",
    horizon: int = 21,
) -> pd.DataFrame:
    """Evaluate strictly OOS predictive correlation (Pearson & Spearman) vs realized forward Sortino & return."""
    fwd_ex, fwd_sort, _ = compute_forward_targets(rets, cash_ret, horizon=horizon)
    rows = []
    for name, pdf in preds_map.items():
        sub = pdf.loc[start_date:]
        for a in RISK_ASSETS:
            df_t = pd.DataFrame({
                "p": sub[a],
                "fe": fwd_ex[a].reindex(sub.index),
                "fs": fwd_sort[a].reindex(sub.index),
            }).dropna()
            if len(df_t) < 100:
                continue
            ic_ex = float(df_t["p"].corr(df_t["fe"], method="spearman"))
            ic_sr = float(df_t["p"].corr(df_t["fs"], method="spearman"))
            # Rolling non-overlapping / HAC sign-product series proxy
            pz = (df_t["p"] - df_t["p"].mean()) / max(df_t["p"].std(), 1e-8)
            fz = (df_t["fe"] - df_t["fe"].mean()) / max(df_t["fe"].std(), 1e-8)
            t_hac = newey_west_tstat((pz * fz).to_numpy(dtype=np.float64), lags=horizon)
            hit = float((np.sign(df_t["p"]) == np.sign(df_t["fe"])).mean())
            rows.append({
                "model": name,
                "asset": a,
                "horizon_d": horizon,
                "n_days": len(df_t),
                "rank_ic_fwd_ex": round(ic_ex, 4),
                "rank_ic_fwd_sort": round(ic_sr, 4),
                "hac_t_ex": round(t_hac, 2),
                "sign_hit_rate": round(hit, 3),
            })
    return pd.DataFrame(rows)


def compute_lgbm_feature_importance(ds: dict[str, Any], X_full: pd.DataFrame, horizon: int = 21) -> pd.DataFrame:
    """Fit diagnostic LightGBM on 2015-2026 (full feature coverage) to reveal top feature families."""
    rets = ds["returns"]
    cash_ret = ds["cash_ret"]
    _, fwd_sort, _ = compute_forward_targets(rets, cash_ret, horizon=horizon)
    sub_idx = X_full.loc["2015-01-01":].index
    # Map feature -> block
    feat_to_block: dict[str, str] = {}
    for blk, cols in ds["block_map"].items():
        for c in cols:
            feat_to_block[c] = blk

    rows = []
    for a in RISK_ASSETS:
        y = fwd_sort.loc[sub_idx, a].dropna()
        X = X_full.loc[y.index]
        mdl = lgb.LGBMRegressor(
            n_estimators=120, learning_rate=0.03, num_leaves=7, max_depth=3,
            min_child_samples=50, subsample=0.7, subsample_freq=1, colsample_bytree=0.5,
            reg_alpha=3.0, reg_lambda=20.0, random_state=42, n_jobs=1, verbose=-1,
        )
        mdl.fit(X, y)
        gains = mdl.booster_.feature_importance(importance_type="gain")
        tot = max(float(np.sum(gains)), 1e-12)
        for col, g in zip(X.columns, gains):
            if g > 0:
                rows.append({
                    "asset": a,
                    "feature": col,
                    "block": feat_to_block.get(col, "other"),
                    "gain_pct": round(100.0 * float(g) / tot, 3),
                })
    return pd.DataFrame(rows).sort_values(["asset", "gain_pct"], ascending=[True, False])


def eval_benchmarks(rets: pd.DataFrame, cash_ret: pd.Series, start_date: str, cfg: BacktestConfig) -> dict[str, dict[str, Any]]:
    idx = rets.loc[start_date:].index
    res: dict[str, dict[str, Any]] = {}

    # Single-asset buy & hold
    for a in RISK_ASSETS:
        w = pd.DataFrame(0.0, index=idx, columns=RISK_ASSETS)
        w[a] = 1.0
        res[f"Bench_{a}_BH"] = run_backtest(w, rets, cash_ret, cfg)

    # 60/40 SPY/TLT (monthly rebal)
    w6040 = pd.DataFrame(np.nan, index=idx, columns=RISK_ASSETS)
    rb = idx[::21]
    w6040.loc[rb, ["SPY", "GLD", "TLT"]] = [0.60, 0.0, 0.40]
    w6040 = w6040.ffill().fillna(0.0)
    res["Bench_60_40"] = run_backtest(w6040, rets, cash_ret, cfg)

    # Equal-weight 1/3 SPY, GLD, TLT
    wew = pd.DataFrame(1.0 / 3.0, index=idx, columns=RISK_ASSETS)
    res["Bench_EW_3"] = run_backtest(wew, rets, cash_ret, cfg)

    # Causal 12% Vol-Target SPY (up to 2.0x)
    rv21_spy = rets["SPY"].fillna(0.0).ewm(span=21, min_periods=10).std() * math.sqrt(252.0)
    wvt = pd.DataFrame(0.0, index=idx, columns=RISK_ASSETS)
    wvt["SPY"] = (0.12 / rv21_spy.reindex(idx).clip(lower=0.05)).clip(0.0, cfg.max_single)
    # Rebalance weekly for realistic turnover
    wvt_rb = pd.DataFrame(np.nan, index=idx, columns=RISK_ASSETS)
    wvt_rb.loc[idx[::5]] = wvt.loc[idx[::5]]
    res["Bench_VolTgt_SPY_12"] = run_backtest(wvt_rb.ffill().fillna(0.0), rets, cash_ret, cfg)

    # Classic TSMOM Single-Asset Winner (12m-1m risk-adj momentum, up to 2.0x, no DD brake vs DD brake)
    px = (1.0 + rets[RISK_ASSETS].fillna(0.0)).cumprod()
    rv63 = rets[RISK_ASSETS].fillna(0.0).rolling(63, min_periods=21).std() * math.sqrt(252.0)
    tsmom_sc = (px.shift(21) / px.shift(252) - 1.0) / rv63.replace(0.0, np.nan)
    w_ts1 = allocate_weights(tsmom_sc, rets, cash_ret, mode="single_1x", entry_thr=0.0, max_weight=1.0, use_dd_cushion=False, use_trend_guard=False, start_date=start_date)
    w_ts2 = allocate_weights(tsmom_sc, rets, cash_ret, mode="single_2x_dd", target_dvol=0.12, entry_thr=0.0, max_weight=2.0, dd_budget=0.14, use_trend_guard=True, use_dd_cushion=True, start_date=start_date)
    res["Bench_TSMOM_Single_1x"] = run_backtest(w_ts1, rets, cash_ret, cfg)
    res["Bench_TSMOM_Single_2xDD"] = run_backtest(w_ts2, rets, cash_ret, cfg)
    return res


def summarize_results(res_map: dict[str, dict[str, Any]], label_extra: dict[str, str] | None = None) -> pd.DataFrame:
    rows = []
    for name, obj in res_map.items():
        m = dict(obj["metrics"])
        m["strategy"] = name
        if label_extra and name in label_extra:
            m["note"] = label_extra[name]
        rows.append(m)
    cols_front = [
        "strategy", "sortino", "sharpe", "cagr", "ann_vol", "max_dd", "calmar",
        "pct_single_asset", "avg_n_active", "avg_gross_risk", "pct_levered",
        "upside_capture", "downside_capture", "top10pct_up_capture", "top5pct_day_capture",
        "ann_turnover", "total_cost_ann_bps", "borrow_cost_ann_bps",
        "avg_w_SPY", "avg_w_GLD", "avg_w_TLT", "avg_w_Cash",
    ]
    df = pd.DataFrame(rows)
    cols = [c for c in cols_front if c in df.columns] + [c for c in df.columns if c not in cols_front]
    return df[cols].sort_values("sortino", ascending=False).reset_index(drop=True)


def main() -> int:
    t0 = time.time()
    ds = pd.read_pickle(DATA_DIR / "feature_dataset.pkl")
    rets = ds["returns"]
    cash_ret = ds["cash_ret"]
    X_full = ds["features"]
    kalman_vol = X_full["kn_ew_vol_hat"] if "kn_ew_vol_hat" in X_full else None

    print(f"Loaded dataset: {X_full.shape[1]} features, grid {ds['grid'][0].date()}..{ds['grid'][-1].date()}")

    # 1. OPEX Calendar Anomaly Audit
    opex_df = run_opex_audit(ds)
    opex_df.to_csv(RES_DIR / "opex_anomaly_audit.csv", index=False)
    print("\n=== OPEX & CALENDAR ANOMALY AUDIT (2008-2026) ===")
    print(opex_df.to_string(index=False))

    # 2. Walk-forward prediction across diverse model families (2008-2026)
    print("\n[STEP] Running purged expanding walk-forward predictions (h=21d, 2008-2026)...")
    preds_21: dict[str, pd.DataFrame] = {}
    crash_21: dict[str, pd.DataFrame] = {}
    for mname in ["ridge", "enet", "pls", "lgbm", "combo_lin"]:
        tm = time.time()
        ps, pc = walk_forward_predict(
            X_full, rets, cash_ret, model_name=mname,
            horizon=21, rebal_step=5, start_date="2008-01-02",
            min_train_days=504, purge_days=4, refit_every_n_rebals=8,
            fit_crash_clf=(mname == "lgbm"),
        )
        preds_21[mname] = ps
        if mname == "lgbm":
            shared_crash = pc
        print(f"  {mname:12s} done in {time.time()-tm:.1f}s", flush=True)
    for mname in ["ridge", "enet", "pls", "lgbm", "combo_lin"]:
        crash_21[mname] = shared_crash

    # Zero-overfit interpretable 4-pillar Macro Regime model
    macro_sc = compute_macro_regime_scores(X_full, rets, cash_ret)
    preds_21["macro_regime"] = macro_sc
    crash_21["macro_regime"] = shared_crash

    # Also test h=63d quarterly horizon for macro-driven slower signals!
    print("[STEP] Running quarterly-horizon predictions (h=63d, 2008-2026)...", flush=True)
    preds_63: dict[str, pd.DataFrame] = {}
    for mname in ["ridge", "pls", "lgbm"]:
        ps, _ = walk_forward_predict(
            X_full, rets, cash_ret, model_name=mname,
            horizon=63, rebal_step=10, start_date="2008-01-02",
            min_train_days=504, purge_days=5, refit_every_n_rebals=6,
            fit_crash_clf=False,
        )
        preds_63[mname] = ps

    # Standardize each model's raw scores causally (trailing 2Y z-score) for fair ensembling!
    def _cz_df(df: pd.DataFrame, win: int = 504) -> pd.DataFrame:
        mu = df.rolling(win, min_periods=63).mean()
        sd = df.rolling(win, min_periods=63).std().replace(0.0, np.nan)
        return ((df - mu) / sd).clip(-3.0, 3.0)

    ens_ml_21 = (
        0.25 * preds_21["ridge"].fillna(0.0)
        + 0.20 * preds_21["enet"].fillna(0.0)
        + 0.25 * preds_21["pls"].fillna(0.0)
        + 0.30 * preds_21["lgbm"].fillna(0.0)
    )
    preds_21["ens_ml"] = ens_ml_21
    crash_21["ens_ml"] = crash_21["lgbm"]

    # Meta-Ensemble: Blend ML (data-driven across 376 features) + Interpretable 4-Pillar Macro Regime!
    # Also test ML + h63 macro-slow + MacroRegime!
    ens_meta = (
        0.55 * macro_sc.fillna(0.0)
        + 0.25 * _cz_df(ens_ml_21).fillna(0.0) * 0.6
        + 0.20 * _cz_df(preds_63["pls"]).fillna(0.0) * 0.6
    )
    preds_21["ens_meta"] = ens_meta
    crash_21["ens_meta"] = crash_21["lgbm"]

    # Pure ML + 63d multi-horizon blend (no hand-crafted signs!)
    ens_pure_ml = (
        0.50 * _cz_df(ens_ml_21).fillna(0.0)
        + 0.50 * _cz_df(
            0.35 * preds_63["ridge"].fillna(0.0)
            + 0.35 * preds_63["pls"].fillna(0.0)
            + 0.30 * preds_63["lgbm"].fillna(0.0)
        ).fillna(0.0)
    ) * 0.55
    preds_21["ens_pure_ml_mh"] = ens_pure_ml
    crash_21["ens_pure_ml_mh"] = crash_21["lgbm"]

    # Save prediction IC audit table
    ic_21 = compute_prediction_ic_table(preds_21, rets, cash_ret, "2008-01-02", horizon=21)
    ic_63 = compute_prediction_ic_table(preds_63, rets, cash_ret, "2008-01-02", horizon=63)
    ic_all = pd.concat([ic_21, ic_63], ignore_index=True)
    ic_all.to_csv(RES_DIR / "prediction_ic_audit.csv", index=False)
    print("\n=== OOS PREDICTION RANK IC (2008-2026) ===")
    print(ic_21.groupby("model")[["rank_ic_fwd_ex", "rank_ic_fwd_sort", "sign_hit_rate"]].mean().sort_values("rank_ic_fwd_sort", ascending=False).to_string())

    # 3. End-to-End PyTorch Differentiable Sparse-Sortino Policy Network!
    print("\n[STEP] Training PyTorch Sparse-Sortino Policy Network (walk-forward 2008-2026)...")
    tp = time.time()
    # Use a compact high-signal feature subset for PyTorch neural policy to avoid overfitting 376 dims on ~600 weeks
    compact_cols = [
        c for c in [
            "spy_tstat_63", "spy_tstat_126", "spy_dist_sma200", "spy_rv21", "spy_dd_252",
            "gld_tstat_63", "gld_tstat_126", "gld_dist_sma200", "gld_rv21",
            "tlt_tstat_63", "tlt_tstat_126", "tlt_dist_sma200", "tlt_rv21",
            "corr_spy_tlt_63", "corr_spy_gld_63",
            "pmi_proxy_comp", "pmi_proxy_chg_3m", "icsa_yoy", "sahm_rule",
            "earn_eps_6m", "earn_erp_real", "cpi_accel_6m",
            "t10y2y", "t10y3m", "y10y_chg_63", "real10y_chg_63", "net_liq_chg_63",
            "hy_oas_z252", "hy_oas_chg_21", "nfci", "move_z252",
            "oil_ret_63", "cu_au_ret_63", "lumber_gld_ret_63", "dxy_ret_63", "gdx_gld_ret_63",
            "sec_xly_xlp_63", "sec_breadth_200",
            "vix_z252", "vix_term_3m_1m", "vx_contango_pct", "vvix_z252", "skew_z252", "cor1m_z252",
            "opt_gex_z252", "opt_dix_z252", "opex_week",
            "flow_vwap_breadth_126", "flow_ntg_63", "flow_cmf_63", "flow_absorption_pc1",
            "kn_disp_pct_3y", "kn_ew_vol_pct_3y", "kn_avg_corr",
            "gr_growth_impulse", "gr_inflation_impulse", "gr_liq_stress_composite", "gr_nowcast_pmi_6m",
            "btc_ret_63",
        ] if c in X_full.columns
    ]
    w_torch = train_torch_sparse_sortino_policy(
        X_full[compact_cols], rets, cash_ret,
        start_date="2008-01-02", rebal_step=5, min_train_weeks=120, refit_every=26,
        max_gross=2.0, sparsity_lambda=0.65, dd_lambda=20.0, dd_thresh=0.12,
        borrow_spread_bps=100.0, cost_bps=5.0,
    )
    print(f"  PyTorch policy done in {time.time()-tp:.1f}s")

    # 4. Core Tournament: 2008-2026 (~19 years)
    cfg = BacktestConfig(cost_bps=5.0, borrow_spread_bps=100.0, max_gross=2.0, max_single=2.0, execution_lag=1)
    t_2008 = eval_benchmarks(rets, cash_ret, "2008-01-02", cfg)

    # Test every model with strict Single-Asset 2.0x + DD Cushion (<15% target!)
    for mname, sc_df in preds_21.items():
        # Adaptive threshold matching score scale
        thr = 0.05 if mname in ("macro_regime", "ens_meta", "ens_pure_ml_mh") else 0.08
        w = allocate_weights(
            sc_df, rets, cash_ret,
            mode="single_2x_dd",
            target_dvol=0.115,
            entry_thr=thr,
            max_weight=2.0,
            dd_budget=0.135,
            crash_prob=crash_21.get(mname),
            crash_cut=0.58,
            smooth_span=5,
            rebal_every=5,
            kalman_vol_Series=kalman_vol,
            cost_bps=cfg.cost_bps,
            borrow_spread_bps=cfg.borrow_spread_bps,
            use_trend_guard=True,
            use_dd_cushion=True,
            start_date="2008-01-02",
        )
        t_2008[f"Single2xDD_{mname}"] = run_backtest(w, rets, cash_ret, cfg)

    # Also test without crash classifier gate for MacroRegime & Ensemble (clean ablation!)
    w_mr_nocp = allocate_weights(
        macro_sc, rets, cash_ret,
        mode="single_2x_dd", target_dvol=0.12, entry_thr=0.05, max_weight=2.0,
        dd_budget=0.135, crash_prob=None, smooth_span=5, rebal_every=5,
        kalman_vol_Series=kalman_vol, cost_bps=cfg.cost_bps, borrow_spread_bps=cfg.borrow_spread_bps,
        use_trend_guard=True, use_dd_cushion=True, start_date="2008-01-02",
    )
    t_2008["Single2xDD_macro_regime_noCrashGate"] = run_backtest(w_mr_nocp, rets, cash_ret, cfg)

    # Test Dual-2x-DD (allows near-tie top-2 split) & CVX L1-Sparse Optimizer
    w_dual = allocate_weights(
        ens_meta, rets, cash_ret,
        mode="dual_2x_dd", target_dvol=0.12, entry_thr=0.05, max_weight=2.0,
        dd_budget=0.135, crash_prob=None, smooth_span=5, rebal_every=5,
        kalman_vol_Series=kalman_vol, cost_bps=cfg.cost_bps, borrow_spread_bps=cfg.borrow_spread_bps,
        use_trend_guard=True, use_dd_cushion=True, start_date="2008-01-02",
    )
    t_2008["Dual2xDD_ens_meta"] = run_backtest(w_dual, rets, cash_ret, cfg)

    w_cvx = sparse_sortino_cvx_allocator(
        ens_meta, rets, cash_ret, start_date="2008-01-02", rebal_every=5,
        max_gross=2.0, l1_pen=0.05, conc_bonus=0.25, dd_budget=0.135,
    )
    t_2008["CVX_SparseSortino_ens_meta"] = run_backtest(w_cvx, rets, cash_ret, cfg)
    t_2008["PyTorch_SparseSortino_Policy"] = run_backtest(w_torch.loc["2008-01-02":], rets, cash_ret, cfg)

    # Aggressive NO-DD-Brake reference (to show why DD cushion matters!)
    w_mr_nodd = allocate_weights(
        macro_sc, rets, cash_ret,
        mode="single_2x", target_dvol=0.12, entry_thr=0.05, max_weight=2.0,
        crash_prob=None, smooth_span=5, rebal_every=5,
        kalman_vol_Series=kalman_vol, use_trend_guard=True, use_dd_cushion=False,
        start_date="2008-01-02",
    )
    t_2008["Single2x_macro_regime_noBrake"] = run_backtest(w_mr_nodd, rets, cash_ret, cfg)

    # Summary 2008-2026
    df_2008 = summarize_results(t_2008)
    df_2008.to_csv(RES_DIR / "tournament_2008_2026.csv", index=False)
    print("\n=== TOURNAMENT 2008-2026 (SORTED BY SORTINO, NET OF 5bps + 100bps BORROW) ===")
    show_cols = ["strategy", "sortino", "sharpe", "cagr", "ann_vol", "max_dd", "pct_single_asset", "avg_gross_risk", "pct_levered", "top10pct_up_capture", "upside_capture", "downside_capture", "ann_turnover"]
    print(df_2008[show_cols].to_string(index=False))

    # 5. Full-Feature Era Tournament: 2015-2026 (ALL features incl. BTC, GEX/DIX, VX, VIX9D, Kalman!)
    t_2015 = eval_benchmarks(rets, cash_ret, "2015-01-02", cfg)
    for name, obj in t_2008.items():
        if name.startswith("Bench_"):
            continue
        w_sub = obj["weights"].loc["2015-01-02":, RISK_ASSETS]
        t_2015[name] = run_backtest(w_sub, rets, cash_ret, cfg)
    df_2015 = summarize_results(t_2015)
    df_2015.to_csv(RES_DIR / "tournament_2015_2026.csv", index=False)
    print("\n=== FULL-FEATURE ERA 2015-2026 (BTC + GEX/DIX + VX + KALMAN ALL LIVE) ===")
    print(df_2015[show_cols].head(15).to_string(index=False))

    # 6. Sparsity x Leverage Frontier (on ens_meta & macro_regime_noCrashGate)
    frontier_rows = []
    for base_name, sc_df in [("macro_regime", macro_sc), ("ens_meta", ens_meta)]:
        for mode, max_w, dvol, l1p, use_dd, use_tg in [
            ("dense_soft", 1.0, 0.11, 0.0, True, True),
            ("dense_soft", 2.0, 0.12, 0.0, True, True),
            ("sparse_l1", 2.0, 0.12, 0.05, True, True),
            ("sparse_l1", 2.0, 0.12, 0.15, True, True),
            ("dual_2x_dd", 2.0, 0.12, 0.0, True, True),
            ("single_1x", 1.0, 0.12, 0.0, True, True),
            ("single_2x", 1.5, 0.12, 0.0, False, True),
            ("single_2x", 2.0, 0.12, 0.0, False, True),
            ("single_2x_dd", 1.5, 0.11, 0.0, True, True),
            ("single_2x_dd", 2.0, 0.10, 0.0, True, True),
            ("single_2x_dd", 2.0, 0.12, 0.0, True, True),
            ("single_2x_dd", 2.0, 0.14, 0.0, True, True),
            ("single_2x_dd", 2.0, 0.16, 0.0, True, True),
            ("single_2x_dd", 2.0, 0.12, 0.0, True, False),
        ]:
            w_f = allocate_weights(
                sc_df, rets, cash_ret, mode=mode, target_dvol=dvol, entry_thr=0.05,
                max_weight=max_w, dd_budget=0.135, l1_penalty=l1p,
                crash_prob=None, smooth_span=5, rebal_every=5,
                kalman_vol_Series=kalman_vol, use_trend_guard=use_tg, use_dd_cushion=use_dd,
                start_date="2008-01-02",
            )
            r_f = run_backtest(w_f, rets, cash_ret, cfg)
            m = dict(r_f["metrics"])
            m.update({"score_model": base_name, "mode": mode, "max_w": max_w, "target_dvol": dvol, "l1_pen": l1p, "dd_brake": use_dd, "trend_guard": use_tg})
            frontier_rows.append(m)
    df_front = pd.DataFrame(frontier_rows)
    df_front.to_csv(RES_DIR / "sparsity_leverage_frontier.csv", index=False)
    print("\n=== SPARSITY x LEVERAGE FRONTIER (macro_regime, 2008-2026) ===")
    fcols = ["mode", "max_w", "target_dvol", "l1_pen", "dd_brake", "trend_guard", "sortino", "cagr", "max_dd", "pct_single_asset", "avg_enb", "pct_levered", "top10pct_up_capture"]
    print(df_front[df_front["score_model"] == "macro_regime"][fcols].to_string(index=False))

    # 7. Feature-Block Ablation (Leave-One-Block-Out + Cumulative Build on PLS+Ridge combo_lin!)
    print("\n[STEP] Running Feature-Block Ablation (2008-2026 & 2015-2026)...")
    block_order = [
        "asset_trend", "macro_pmi_earn", "rates_liq_credit", "commodities_fx",
        "sectors", "vol_contango", "money_flow", "kalman", "granger", "gex_dix", "opex_cal", "bitcoin",
    ]
    abl_rows = []
    # Cumulative addition ladder (starting from asset_trend)
    active_cols: list[str] = []
    for blk in block_order:
        if blk not in ds["block_map"]:
            continue
        active_cols = active_cols + ds["block_map"][blk]
        ps_a, _ = walk_forward_predict(
            X_full[active_cols], rets, cash_ret, model_name="pls",
            horizon=21, rebal_step=10, start_date="2008-01-02",
            min_train_days=504, purge_days=4, refit_every_n_rebals=3,
        )
        w_a = allocate_weights(
            ps_a, rets, cash_ret, mode="single_2x_dd", target_dvol=0.115,
            entry_thr=0.05, max_weight=2.0, dd_budget=0.135, crash_prob=None,
            smooth_span=5, rebal_every=5, kalman_vol_Series=None,
            use_trend_guard=True, use_dd_cushion=True, start_date="2008-01-02",
        )
        r_a08 = run_backtest(w_a, rets, cash_ret, cfg)
        r_a15 = run_backtest(w_a.loc["2015-01-02":], rets, cash_ret, cfg)
        # Mean Rank IC across 3 assets (2008+ and 2015+)
        fwd_ex, fwd_sort, _ = compute_forward_targets(rets, cash_ret, horizon=21)
        ics08, ics15 = [], []
        for a in RISK_ASSETS:
            d08 = pd.DataFrame({"p": ps_a.loc["2008-01-02":, a], "y": fwd_sort[a]}).dropna()
            d15 = pd.DataFrame({"p": ps_a.loc["2015-01-02":, a], "y": fwd_sort[a]}).dropna()
            if len(d08) > 100: ics08.append(float(d08["p"].corr(d08["y"], method="spearman")))
            if len(d15) > 100: ics15.append(float(d15["p"].corr(d15["y"], method="spearman")))
        abl_rows.append({
            "step_type": "cumulative",
            "block": f"+{blk}",
            "n_features": len(active_cols),
            "ic_2008": round(float(np.mean(ics08)), 4) if ics08 else np.nan,
            "sortino_2008": r_a08["metrics"]["sortino"],
            "cagr_2008": r_a08["metrics"]["cagr"],
            "max_dd_2008": r_a08["metrics"]["max_dd"],
            "ic_2015": round(float(np.mean(ics15)), 4) if ics15 else np.nan,
            "sortino_2015": r_a15["metrics"]["sortino"],
            "cagr_2015": r_a15["metrics"]["cagr"],
            "max_dd_2015": r_a15["metrics"]["max_dd"],
        })

    # Also test EACH block standalone!
    for blk in block_order:
        if blk not in ds["block_map"]:
            continue
        cols_b = ds["block_map"][blk]
        sdate = "2015-01-02" if blk in ("bitcoin", "gex_dix") else "2008-01-02"
        ps_b, _ = walk_forward_predict(
            X_full[cols_b], rets, cash_ret, model_name="pls",
            horizon=21, rebal_step=10, start_date=sdate,
            min_train_days=252 if sdate == "2015-01-02" else 504,
            purge_days=4, refit_every_n_rebals=3,
        )
        w_b = allocate_weights(
            ps_b, rets, cash_ret, mode="single_2x_dd", target_dvol=0.115,
            entry_thr=0.05, max_weight=2.0, dd_budget=0.135, crash_prob=None,
            smooth_span=5, rebal_every=5, use_trend_guard=True, use_dd_cushion=True,
            start_date=sdate,
        )
        r_b = run_backtest(w_b.loc["2015-01-02":], rets, cash_ret, cfg)
        fwd_ex, fwd_sort, _ = compute_forward_targets(rets, cash_ret, horizon=21)
        ics15 = []
        for a in RISK_ASSETS:
            d15 = pd.DataFrame({"p": ps_b.loc["2015-01-02":, a], "y": fwd_sort[a]}).dropna()
            if len(d15) > 100: ics15.append(float(d15["p"].corr(d15["y"], method="spearman")))
        abl_rows.append({
            "step_type": "standalone_2015",
            "block": blk,
            "n_features": len(cols_b),
            "ic_2008": np.nan, "sortino_2008": np.nan, "cagr_2008": np.nan, "max_dd_2008": np.nan,
            "ic_2015": round(float(np.mean(ics15)), 4) if ics15 else np.nan,
            "sortino_2015": r_b["metrics"]["sortino"],
            "cagr_2015": r_b["metrics"]["cagr"],
            "max_dd_2015": r_b["metrics"]["max_dd"],
        })

    df_abl = pd.DataFrame(abl_rows)
    df_abl.to_csv(RES_DIR / "feature_block_ablation.csv", index=False)
    print("\n=== FEATURE-BLOCK ABLATION ===")
    print(df_abl.to_string(index=False))

    # 8. Stress Tests on top model (`Single2xDD_macro_regime_noCrashGate` & `Single2xDD_ens_meta`)
    print("\n[STEP] Running robustness stress tests & bootstrap comparisons...")
    stress_rows = []
    for label, w_raw in [
        ("Single2xDD_macro_regime_noCrashGate", t_2008["Single2xDD_macro_regime_noCrashGate"]["weights"][RISK_ASSETS]),
        ("Single2xDD_ens_meta", t_2008["Single2xDD_ens_meta"]["weights"][RISK_ASSETS]),
        ("Single2xDD_ens_pure_ml_mh", t_2008["Single2xDD_ens_pure_ml_mh"]["weights"][RISK_ASSETS]),
    ]:
        # Note: weights stored in t_2008 already shifted by 1; recover unshifted signal via shift(-1)
        w_sig = w_raw.shift(-1).fillna(0.0)
        for cost_bps, spread_bps, lag in [
            (0, 100, 1), (5, 100, 1), (10, 100, 1), (25, 100, 1),
            (5, 0, 1), (5, 150, 1), (5, 200, 1), (5, 300, 1),
            (5, 100, 2), (5, 100, 3), (5, 100, 5),
        ]:
            c_s = BacktestConfig(cost_bps=cost_bps, borrow_spread_bps=spread_bps, max_gross=2.0, max_single=2.0, execution_lag=lag)
            rb = run_backtest(w_sig, rets, cash_ret, c_s)
            stress_rows.append({
                "strategy": label, "cost_bps": cost_bps, "borrow_spread_bps": spread_bps, "lag_d": lag,
                "sortino": rb["metrics"]["sortino"], "sharpe": rb["metrics"]["sharpe"],
                "cagr": rb["metrics"]["cagr"], "max_dd": rb["metrics"]["max_dd"],
                "total_cost_ann_bps": rb["metrics"]["total_cost_ann_bps"],
            })
    df_stress = pd.DataFrame(stress_rows)
    df_stress.to_csv(RES_DIR / "stress_tests.csv", index=False)

    # 9. Block-Bootstrap Sortino Tests vs Benchmarks
    boot_rows = []
    champs = [
        "Single2xDD_macro_regime_noCrashGate", "Single2xDD_ens_meta",
        "Single2xDD_ens_pure_ml_mh", "PyTorch_SparseSortino_Policy",
        "CVX_SparseSortino_ens_meta", "Single2xDD_pls", "Single2xDD_lgbm",
    ]
    benches = ["Bench_SPY_BH", "Bench_60_40", "Bench_EW_3", "Bench_VolTgt_SPY_12", "Bench_TSMOM_Single_2xDD"]
    for ch in champs:
        if ch not in t_2008:
            continue
        for bn in benches:
            bt = block_bootstrap_sortino_diff(t_2008[ch]["daily_ret"], t_2008[bn]["daily_ret"], cash_ret, block_len=21, n_boot=2000)
            boot_rows.append({"strategy": ch, "benchmark": bn, **bt})
    df_boot = pd.DataFrame(boot_rows)
    df_boot.to_csv(RES_DIR / "bootstrap_tests.csv", index=False)
    print("\n=== BOOTSTRAP SORTINO TESTS (2008-2026) ===")
    print(df_boot[df_boot["strategy"].isin(["Single2xDD_macro_regime_noCrashGate", "Single2xDD_ens_meta"])].to_string(index=False))

    # 10. Macro Regime Breakdown
    reg_frames = []
    for k in ["Single2xDD_macro_regime_noCrashGate", "Single2xDD_ens_meta", "Single2xDD_ens_pure_ml_mh", "Bench_SPY_BH", "Bench_60_40", "Bench_VolTgt_SPY_12"]:
        sr = subperiod_metrics(t_2008[k]["daily_ret"], cash_ret, rets["SPY"], t_2008[k]["weights"])
        sr["strategy"] = k
        reg_frames.append(sr)
    df_reg = pd.concat(reg_frames, ignore_index=True)
    df_reg.to_csv(RES_DIR / "regime_breakdown.csv", index=False)

    # 11. LightGBM Feature Importance (2015-2026 full feature set)
    df_fi = compute_lgbm_feature_importance(ds, X_full, horizon=21)
    df_fi.to_csv(RES_DIR / "lgbm_feature_importance.csv", index=False)
    print("\n=== LGBM FEATURE IMPORTANCE BY BLOCK (2015-2026, MEAN %) ===")
    print(df_fi.groupby("block")["gain_pct"].sum().div(3.0).sort_values(ascending=False).round(2).to_string())

    # Save key curves & weights for plotting & audit
    keep_keys = [
        "Bench_SPY_BH", "Bench_60_40", "Bench_EW_3", "Bench_VolTgt_SPY_12",
        "Bench_TSMOM_Single_1x", "Bench_TSMOM_Single_2xDD",
        "Single2xDD_macro_regime_noCrashGate", "Single2x_macro_regime_noBrake",
        "Single2xDD_ens_meta", "Single2xDD_ens_pure_ml_mh", "Dual2xDD_ens_meta",
        "Single2xDD_pls", "Single2xDD_ridge", "Single2xDD_lgbm",
        "CVX_SparseSortino_ens_meta", "PyTorch_SparseSortino_Policy",
    ]
    out_pkl = {
        "results": {k: t_2008[k] for k in keep_keys if k in t_2008},
        "cash_ret": cash_ret.loc["2008-01-02":],
        "spy_ret": rets["SPY"].loc["2008-01-02":],
        "preds_21": {k: v.loc["2008-01-02":] for k, v in preds_21.items()},
    }
    pd.to_pickle(out_pkl, DATA_DIR / "experiment_outputs.pkl")
    print(f"\n[DONE] Entire research suite finished in {time.time()-t0:.1f}s!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
