"""Export the RSP + PE_50 + Trailing-10%-Stop Model Portfolio bundle for Nashboard production.

Produces a compact gzipped JSON asset at `backend/app/assets/model_portfolio_bundle.json.gz`
with zero PyTorch/SciPy dependency at runtime. Includes:
- Current target weights (RSP, GLD, TLT, Cash), valid-as-of date & next scheduled rebalance
- Current signal diagnostics (scores, PE_50 raw & 2Y percentile, downside vol, rolling DD)
- Full daily historical equity curve, benchmarks, weights, and PE_50 (2008-2026)
- Complete rebalancing events log with trigger category (scheduled/stop_loss/dd_brake/risk_adj)
- Per-source data freshness manifest for live stale-data warnings in the backend
"""

from __future__ import annotations

import gzip
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from backtest import RISK_ASSETS, compute_metrics
from stage7_entropy_sectors_rsp import _read_tr_ret, run_custom_backtest
from stage7b_perm_entropy_exact import rolling_price_perm_entropy
from stage8_event_rebal_stoploss import simulate_event_rebal
from stage10_stagflation_sleeves import (
    _build_candidate_signals,
    _read_tr_px,
    simulate_multi_asset_hyst60,
)
from stage12_single_vs_top2_gate import simulate_gated_top2

ROOT = SRC_DIR.parents[0]
REPO_ROOT = ROOT.parents[1]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
OUT_PATH = REPO_ROOT / "backend" / "app" / "assets" / "model_portfolio_bundle.json.gz"


def _categorize_trigger(trigger: str) -> str:
    t = trigger.lower()
    if "stop" in t or "plunge" in t:
        return "stop_loss" if "trailstop" in t or "plunge" in t else "dd_brake"
    if "ddbrake" in t:
        return "dd_brake"
    if "scheduled" in t or "initial" in t:
        return "scheduled"
    if "sigma" in t or "drift" in t or "flip" in t:
        return "event"
    return "risk_adj"


def _next_business_day_offset(anchor_iso: str, n_bdays: int) -> str:
    dt = pd.Timestamp(anchor_iso) + pd.offsets.BDay(n_bdays)
    return dt.strftime("%Y-%m-%d")


def _build_source_manifest(ds: dict[str, Any]) -> list[dict[str, Any]]:
    """Record exact latest observation date of every upstream feed used by the model."""
    manifest: list[dict[str, Any]] = []
    manifest_json_path = DATA_DIR / "manifest.json"
    fred_meta = {}
    cboe_meta = {}
    misc_meta = {}
    if manifest_json_path.exists():
        m = json.loads(manifest_json_path.read_text())
        fred_meta = m.get("fred", {})
        cboe_meta = m.get("cboe_indices", {})
        misc_meta = m.get("misc", {})

    # Core tradable ETFs (plus XLE stagflation cash-only fallback sleeve)
    for sym, label in [("RSP", "Equal-Weight S&P 500 (RSP)"), ("GLD", "Gold ETF (GLD)"), ("TLT", "20+Y Treasury ETF (TLT)"), ("XLE", "Energy Select Sector ETF (XLE Fallback)"), ("SPY", "S&P 500 ETF (SPY)")]:
        p = DATA_DIR / "yf" / f"tr_{sym}.csv"
        if p.exists():
            df = pd.read_csv(p, index_col=0, parse_dates=True)
            last = df.index[-1].strftime("%Y-%m-%d")
            manifest.append({"source_id": f"yf_{sym}", "label": label, "group": "Market ETFs", "last_date": last, "max_age_days": 5, "live_db_symbol": sym if sym in ("SPY", "GLD", "TLT") else None})

    # Volatility / Options / Flow / Kalman
    for cid, label, max_age, db_sym in [
        ("VIX", "CBOE VIX Index", 5, "^VIX"),
        ("VIX3M", "CBOE VIX3M Term Structure", 5, "^VIX3M"),
        ("VVIX", "CBOE VVIX (Vol of VIX)", 5, "^VVIX"),
        ("SKEW", "CBOE SKEW Index", 5, None),
        ("COR1M", "CBOE Implied Correlation (COR1M)", 5, None),
    ]:
        end = cboe_meta.get(cid, {}).get("end")
        if end:
            iso = pd.to_datetime(end).strftime("%Y-%m-%d")
            manifest.append({"source_id": f"cboe_{cid}", "label": label, "group": "Vol Surface", "last_date": iso, "max_age_days": max_age, "live_db_symbol": db_sym})

    dix_end = misc_meta.get("dix_gex", {}).get("end")
    if dix_end:
        manifest.append({"source_id": "squeezemetrics_gex", "label": "SqueezeMetrics DIX & GEX", "group": "Options / GEX", "last_date": dix_end, "max_age_days": 6, "live_db_symbol": None})

    # DB-backed series
    for pkl_name, sid, label, group, max_age in [
        ("flow.pkl", "db_sp500_flow", "S&P 500 Clean Money Flow (DB)", "Nashboard DB", 5),
        ("vx.pkl", "db_vx_futures", "CBOE VX Futures M1-M6 (DB)", "Nashboard DB", 5),
        ("kalman.pkl", "db_kalman_multi", "Kalman-Net Multi-DCC OOS", "Nashboard DB", 7),
    ]:
        pp = DATA_DIR / "db_cache" / pkl_name
        if pp.exists():
            d = pd.read_pickle(pp).dropna(how="all")
            if len(d):
                manifest.append({"source_id": sid, "label": label, "group": group, "last_date": d.index[-1].strftime("%Y-%m-%d"), "max_age_days": max_age, "live_db_symbol": None})

    # Key FRED macro series (daily / weekly / monthly / quarterly)
    # Daily FRED H.15/ICE feeds use max_age_days=7 to avoid false-failing over long holiday weekends
    for sid, label, max_age in [
        ("T10Y2Y", "Yield Curve 10Y-2Y (FRED)", 7),
        ("DFII10", "10Y Real Yield TIPS (FRED)", 7),
        ("BAMLH0A0HYM2", "High Yield OAS (FRED)", 7),
        ("RRPONTSYD", "Overnight RRP Facility (FRED)", 7),
        ("SOFR", "SOFR Overnight Rate (FRED)", 7),
        ("DTB3", "3M T-Bill Cash Rate (FRED)", 7),
        ("WALCL", "Fed Balance Sheet H.4.1 (FRED)", 14),
        ("NFCI", "Chicago Fed NFCI (FRED)", 14),
        ("ICSA", "Initial Jobless Claims (FRED)", 14),
        ("GACDFSA066MSFRBPHI", "Philly Fed Mfg PMI Proxy (FRED)", 45),
        ("GACDISA066MSFRBNY", "Empire State Mfg Proxy (FRED)", 45),
        ("CPIAUCSL", "CPI Inflation (FRED)", 75),
        ("CP", "Corporate Profits (FRED, Qtrly)", 200),
    ]:
        end = fred_meta.get(sid, {}).get("end")
        if end:
            manifest.append({"source_id": f"fred_{sid}", "label": label, "group": "Macro (FRED)", "last_date": end, "max_age_days": max_age, "live_db_symbol": None})

    sh_end = misc_meta.get("shiller_csv", {}).get("end")
    if sh_end:
        manifest.append({"source_id": "shiller_eps", "label": "Shiller S&P 500 Earnings & CAPE", "group": "Macro (FRED)", "last_date": sh_end, "max_age_days": 90, "live_db_symbol": None})

    return manifest


def _build_drift_monitor(
    scores_all: pd.DataFrame,
    dsv_all: pd.DataFrame,
    rets_all: pd.DataFrame,
    cash_ret: pd.Series,
    X_full: pd.DataFrame,
    rb_champ: dict[str, Any],
    rb_s10: dict[str, Any],
    rb_ew3: dict[str, Any],
    stop_exits_detail: list[dict[str, Any]],
    idx: pd.DatetimeIndex,
) -> dict[str, Any]:
    """Strictly causal 4-layer drift monitor (alpha IC, DSV calib, |z|>3 shift, P&L bands)."""
    from scipy.stats import spearmanr

    as_of_dt = idx[-1]
    core_cols = ["RSP", "GLD", "TLT"]
    eval_cols = ["RSP", "GLD", "TLT", "XLE"]
    horizon = 21

    # Use matured 21d forward windows ending <= as_of_dt (zero lookahead!)
    sc_sm = scores_all[eval_cols].reindex(rets_all.index).ewm(span=10, min_periods=1).mean()
    matured_ic_per_asset: dict[str, pd.Series] = {}
    per_asset_rows: list[dict[str, Any]] = []
    dsv_ratio_series_map: dict[str, pd.Series] = {}

    for sym in eval_cols:
        ex_r = rets_all[sym].fillna(0.0) - cash_ret.fillna(0.0)
        # At evaluation date t, realized trailing 21d return matches prediction made at t - 21
        real_21 = (1.0 + ex_r).rolling(horizon).apply(np.prod, raw=True) - 1.0
        pred_lag = sc_sm[sym].shift(horizon)
        pair_df = pd.DataFrame({"p": pred_lag, "y": real_21}).reindex(idx).dropna()

        # Rolling 252d rank IC via rolling Spearman on ranked slices (sampled every 5d for speed)
        ic_252_vals = pd.Series(np.nan, index=idx, dtype=np.float64)
        p_arr = pair_df["p"].to_numpy(dtype=np.float64)
        y_arr = pair_df["y"].to_numpy(dtype=np.float64)
        p_idx = pair_df.index
        for pos in range(251, len(pair_df), 5):
            r_val = spearmanr(p_arr[pos - 251 : pos + 1], y_arr[pos - 251 : pos + 1]).statistic
            if np.isfinite(r_val):
                ic_252_vals.loc[p_idx[pos]] = float(r_val)
        # Always compute exact final point at latest matured date
        if len(pair_df) >= 252:
            r_last = spearmanr(p_arr[-252:], y_arr[-252:]).statistic
            ic_252_vals.loc[p_idx[-1]] = float(r_last) if np.isfinite(r_last) else np.nan
        ic_252_vals = ic_252_vals.ffill()
        matured_ic_per_asset[sym] = ic_252_vals

        ic_252_now = float(spearmanr(p_arr[-252:], y_arr[-252:]).statistic) if len(pair_df) >= 252 else float("nan")
        ic_126_now = float(spearmanr(p_arr[-126:], y_arr[-126:]).statistic) if len(pair_df) >= 126 else float("nan")
        ic_full_now = float(spearmanr(p_arr, y_arr).statistic) if len(pair_df) >= 252 else float("nan")

        # Realized 21d downside semivolatility vs predicted DSV lagged 21d
        dn_r = np.minimum(ex_r, 0.0)
        real_dsv_21 = (dn_r.rolling(horizon).std() * math.sqrt(252.0) * math.sqrt(2.0))
        pred_dsv_lag = dsv_all[sym].reindex(rets_all.index).shift(horizon).clip(lower=0.035)
        ratio_raw = (real_dsv_21 / pred_dsv_lag).replace([np.inf, -np.inf], np.nan).reindex(idx)
        ratio_252 = ratio_raw.rolling(252, min_periods=63).mean()
        dsv_ratio_series_map[sym] = ratio_252
        dsv_now = float(ratio_252.dropna().iloc[-1]) if ratio_252.notna().any() else 1.0
        dsv_st = "critical" if dsv_now > 1.60 else ("warning" if (dsv_now > 1.35 or dsv_now < 0.65) else "healthy")

        per_asset_rows.append({
            "symbol": sym,
            "ic_126": round(ic_126_now, 3) if np.isfinite(ic_126_now) else None,
            "ic_252": round(ic_252_now, 3) if np.isfinite(ic_252_now) else None,
            "ic_full": round(ic_full_now, 3) if np.isfinite(ic_full_now) else None,
            "dsv_ratio_252": round(dsv_now, 2),
            "dsv_status": dsv_st,
        })

    ic_core_252 = pd.concat([matured_ic_per_asset[s] for s in core_cols], axis=1).mean(axis=1)
    dsv_core_252 = pd.concat([dsv_ratio_series_map[s] for s in core_cols], axis=1).mean(axis=1)
    ic_now = float(np.mean([r["ic_252"] for r in per_asset_rows if r["symbol"] in core_cols and r["ic_252"] is not None]))
    ic_126_mean = float(np.mean([r["ic_126"] for r in per_asset_rows if r["symbol"] in core_cols and r["ic_126"] is not None]))
    dsv_now_mean = float(np.mean([r["dsv_ratio_252"] for r in per_asset_rows if r["symbol"] in core_cols]))

    # Layer 3: Covariate / regime shift across numeric X_full features (expanding 504d causal z-score)
    X_num = X_full.reindex(rets_all.index).apply(pd.to_numeric, errors="coerce")
    # Keep features populated at end of sample with >= 252 valid obs
    good_cols = [c for c in X_num.columns if X_num[c].notna().sum() >= 504 and pd.notna(X_num[c].loc[:as_of_dt].iloc[-1])]
    X_sub = X_num[good_cols].loc[:as_of_dt]
    mu_hist = X_sub.rolling(1260, min_periods=252).mean()
    sd_hist = X_sub.rolling(1260, min_periods=252).std().replace(0.0, np.nan)
    z_df = ((X_sub - mu_hist) / sd_hist).clip(-8.0, 8.0)
    extreme_pct_ser = (z_df.abs() > 3.0).mean(axis=1).reindex(idx) * 100.0
    extreme_pct_now = float(extreme_pct_ser.dropna().iloc[-1]) if extreme_pct_ser.notna().any() else 0.0
    last_z = z_df.iloc[-1].dropna()
    top_ext_names = last_z.abs().sort_values(ascending=False).head(6).index.tolist()
    extreme_features = [
        {"feature": str(nm), "z_score": round(float(last_z[nm]), 2)}
        for nm in top_ext_names
    ]

    # Layer 4: Rolling 2Y Sortino & 1Y shadow comparison vs Stage 10 and EW-3
    eq_c = rb_champ["equity"].reindex(idx)
    eq_10 = rb_s10["equity"].reindex(idx)
    eq_ew = rb_ew3["equity"].reindex(idx)
    r_c = eq_c.pct_change().fillna(0.0)
    rf_c = cash_ret.reindex(idx).fillna(0.0)
    ex_c = r_c - rf_c
    dn_c = np.minimum(ex_c, 0.0)
    srt_504_ser = (ex_c.rolling(504, min_periods=126).mean() * 252.0) / (
        (dn_c.pow(2).rolling(504, min_periods=126).mean().pow(0.5) * math.sqrt(252.0)).clip(lower=1e-4)
    )
    srt_504_now = float(srt_504_ser.dropna().iloc[-1]) if srt_504_ser.notna().any() else 0.0
    dd_252_now = float((eq_c.iloc[-252:] / eq_c.iloc[-252:].cummax() - 1.0).min() * 100.0)
    dd_all_now = float((eq_c / eq_c.cummax() - 1.0).min() * 100.0)

    cutoff_1y = idx[-252].strftime("%Y-%m-%d")
    stops_1y = sum(1 for sx in stop_exits_detail if sx["date"] >= cutoff_1y)

    shadow_252d = {
        "stage12_ret_pct": round(float((eq_c.iloc[-1] / eq_c.iloc[-252] - 1.0) * 100.0), 1),
        "stage10_ret_pct": round(float((eq_10.iloc[-1] / eq_10.iloc[-252] - 1.0) * 100.0), 1),
        "ew3_ret_pct": round(float((eq_ew.iloc[-1] / eq_ew.iloc[-252] - 1.0) * 100.0), 1),
        "stage12_dd_pct": round(dd_252_now, 1),
        "stage10_dd_pct": round(float((eq_10.iloc[-252:] / eq_10.iloc[-252:].cummax() - 1.0).min() * 100.0), 1),
        "ew3_dd_pct": round(float((eq_ew.iloc[-252:] / eq_ew.iloc[-252:].cummax() - 1.0).min() * 100.0), 1),
        "stops_1y": stops_1y,
    }

    # Status thresholds
    alpha_st = "critical" if ic_now < 0.0 else ("warning" if ic_now < 0.01 else "healthy")
    dsv_st_all = "critical" if dsv_now_mean > 1.60 else ("warning" if (dsv_now_mean > 1.35 or dsv_now_mean < 0.65) else "healthy")
    feat_st = "critical" if extreme_pct_now > 10.0 else ("warning" if extreme_pct_now > 5.0 else "healthy")
    pnl_st = "critical" if (srt_504_now < 0.0 or dd_all_now < -26.0 or stops_1y >= 5) else (
        "warning" if (dd_252_now < -20.0 or srt_504_now < 0.35 or stops_1y >= 3) else "healthy"
    )

    rank_order = {"healthy": 0, "warning": 1, "critical": 2}
    overall = max([alpha_st, dsv_st_all, feat_st, pnl_st], key=lambda s: rank_order[s])

    signals = [
        {
            "key": "alpha_ic",
            "label": "Alpha Signal (252d Rank IC)",
            "value": f"{ic_now:+.3f}",
            "detail": f"Core RSP/GLD/TLT mean (126d: {ic_126_mean:+.3f})",
            "healthy_band": "> +0.010 (target > +0.030)",
            "status": alpha_st,
        },
        {
            "key": "dsv_calib",
            "label": "Risk Model (DSV Calib)",
            "value": f"{dsv_now_mean:.2f}×",
            "detail": "Realized 21d DSV / Pred DSV (252d avg)",
            "healthy_band": "0.65× – 1.35×",
            "status": dsv_st_all,
        },
        {
            "key": "feature_shift",
            "label": "Input / Regime (|z| > 3)",
            "value": f"{extreme_pct_now:.1f}%",
            "detail": f"{len(good_cols)} active macro/vol features vs 5Y window",
            "healthy_band": "< 5.0% extreme",
            "status": feat_st,
        },
        {
            "key": "realized_pnl",
            "label": "Realized P&L (2Y Sortino)",
            "value": f"{srt_504_now:.2f}",
            "detail": f"1Y MaxDD {dd_252_now:.1f}% · Stops (1Y): {stops_1y}",
            "healthy_band": "≥ 0.35, DD ≥ -20%, ≤ 2 stops/yr",
            "status": pnl_st,
        },
    ]

    # Monthly-spaced history (~230 points) keeps gzip tiny while preserving crisp sparklines
    sample_idx = idx[::21].tolist()
    if idx[-1] not in sample_idx:
        sample_idx.append(idx[-1])
    series = []
    for dt in sample_idx:
        ic_v = ic_core_252.loc[dt]
        dr_v = dsv_core_252.loc[dt]
        s2_v = srt_504_ser.loc[dt]
        ef_v = extreme_pct_ser.loc[dt]
        series.append({
            "day": dt.strftime("%Y-%m-%d"),
            "ic_252_mean": round(float(ic_v), 3) if pd.notna(ic_v) else None,
            "dsv_ratio_252": round(float(dr_v), 2) if pd.notna(dr_v) else None,
            "sortino_504": round(float(s2_v), 2) if pd.notna(s2_v) else None,
            "extreme_feat_pct": round(float(ef_v), 1) if pd.notna(ef_v) else None,
        })

    return {
        "overall_status": overall,
        "as_of_date": as_of_dt.strftime("%Y-%m-%d"),
        "refit_cadence_note": (
            "Production serves a static exported snapshot (no auto-refit inside Docker). "
            "Offline research refits expanding-window ML weights quarterly (~63 trading days) "
            "while keeping policy thresholds frozen."
        ),
        "signals": signals,
        "per_asset_metrics": per_asset_rows,
        "extreme_features": extreme_features,
        "shadow_252d": shadow_252d,
        "series": series,
    }


def main() -> int:
    ds = pd.read_pickle(DATA_DIR / "feature_dataset.pkl")
    s6 = pd.read_pickle(DATA_DIR / "stage6_outputs.pkl")
    rets, cash_ret, X_full = ds["returns"], ds["cash_ret"], ds["features"]
    grid = rets.index
    rsp_ret = _read_tr_ret("RSP", grid)
    xle_ret = _read_tr_ret("XLE", grid)
    xle_px = _read_tr_px("XLE", grid)
    rets_rsp_core = pd.DataFrame({
        "RSP": rsp_ret, "GLD": rets["GLD"], "TLT": rets["TLT"], "SPY_ORIG": rets["SPY"],
    }, index=grid)
    rets_all = pd.DataFrame({
        "RSP": rsp_ret, "GLD": rets["GLD"], "TLT": rets["TLT"], "XLE": xle_ret,
    }, index=grid)

    pe50_map = pd.DataFrame({
        "RSP": rolling_price_perm_entropy((1.0 + rsp_ret.fillna(0.0)).cumprod(), 50, 3),
        "GLD": rolling_price_perm_entropy(ds["prices"]["GLD"], 50, 3),
        "TLT": rolling_price_perm_entropy(ds["prices"]["TLT"], 50, 3),
        "XLE": rolling_price_perm_entropy(xle_px, 50, 3),
    }, index=grid)

    # Purged expanding-window MacroRidge signal for XLE cash-only fallback
    macro_blocks = ["macro_pmi_earn", "rates_liq_credit", "commodities_fx", "vol_contango", "granger"]
    macro_cols: list[str] = []
    for bk in macro_blocks:
        macro_cols.extend(list(ds["blocks"][bk].columns))
    macro_cols = [c for c in dict.fromkeys(macro_cols) if c in X_full.columns]
    X_macro = X_full[macro_cols].apply(pd.to_numeric, errors="coerce")
    xle_macro_score, _ = _build_candidate_signals("XLE", xle_ret, xle_px, cash_ret, X_macro, grid)
    dn_xle = np.minimum(xle_ret.fillna(0.0) - cash_ret.fillna(0.0), 0.0)
    xle_dsv = (dn_xle.ewm(span=63, min_periods=21).std() * math.sqrt(252.0) * math.sqrt(2.0)).clip(lower=0.035)

    p_s6 = s6["preds"]["Blend_Champ+MoESoft"]
    ssm_dsv = s6["ssm_dsv"]
    scores_all = p_s6.rename(columns={"SPY": "RSP"}).reindex(grid).copy()
    scores_all["XLE"] = xle_macro_score
    dsv_raw = ssm_dsv.rename(columns={"SPY": "RSP"}).reindex(grid).copy()
    dsv_raw["XLE"] = xle_dsv

    # Stage 13 safety floor: never assume downside vol < 0.75 * max(EWMA21, EWMA63) realized DSV
    DSV_FLOOR_MULT = 0.75
    dsv_all = dsv_raw.copy()
    for sym in ["RSP", "GLD", "TLT", "XLE"]:
        dn_s = np.minimum(rets_all[sym].fillna(0.0) - cash_ret.fillna(0.0), 0.0)
        rdsv_21 = (dn_s.ewm(span=21, min_periods=10).std() * math.sqrt(252.0) * math.sqrt(2.0)).clip(lower=0.035)
        rdsv_63 = (dn_s.ewm(span=63, min_periods=21).std() * math.sqrt(252.0) * math.sqrt(2.0)).clip(lower=0.035)
        dsv_all[sym] = np.maximum(dsv_raw[sym], DSV_FLOOR_MULT * np.maximum(rdsv_21, rdsv_63))

    # Stage 10 baseline reference (Single L0<=1, raw DSV)
    rb_s10 = simulate_multi_asset_hyst60(
        scores_all, dsv_raw, rets_all, cash_ret, X_full, pe50_map, rets["SPY"],
        extra_cols=["XLE"], mode="cash_fallback",
        dd_window=252, dd_budget=0.145, dd_stop_frac=0.88, dd_release_frac=0.60,
        dd_cooldown=4, base_interval=21, pe_span=0.30, stop_loss_pct=0.10,
        stop_cooldown=10, return_events=False,
    )

    # Production Champion (Stage 13): Stage 12 Pair126_0.10+CPI3Acc + 0.75x realized DSV safety floor
    PAIR_CORR_WIN = 126
    PAIR_CORR_THR = 0.10
    CPI_YOY_THR = 0.03
    SCORE_POWER = 2.0
    idx08 = rets_all.loc["2008-01-02":].index
    cpi_yoy_ser = X_full["cpi_yoy"].reindex(idx08)
    cpi_acc_ser = X_full["cpi_accel_6m"].reindex(idx08)
    cpi3_acc_mask = ((cpi_yoy_ser > CPI_YOY_THR) & (cpi_acc_ser > 0.0)).fillna(False).to_numpy()

    rb_champ = simulate_gated_top2(
        scores_all, dsv_all, rets_all, cash_ret, X_full, pe50_map, rets["SPY"],
        core_cols=["RSP", "GLD", "TLT"], extra_cols=["XLE"],
        pair_corr_thr=PAIR_CORR_THR, pair_corr_win=PAIR_CORR_WIN,
        gate_single_mask=cpi3_acc_mask, score_power=SCORE_POWER, use_div_boost=True,
        dd_window=252, dd_budget=0.145, dd_stop_frac=0.88, dd_release_frac=0.60,
        dd_cooldown=4, base_interval=21, pe_span=0.30, stop_loss_pct=0.10,
        stop_cooldown=10, return_events=True,
    )
    # Comparison: Monthly without stop-loss & pure SPY/RSP/60-40/EW-3 benchmarks
    rb_nostop = simulate_event_rebal(
        p_s6, ssm_dsv, rets_rsp_core, cash_ret, X_full, pe50_map,
        base_interval=21, pe_span=0.30, stop_loss_pct=None, return_events=False,
    )
    idx = rb_champ["weights"].index
    rb_rsp_bh = run_custom_backtest(pd.DataFrame({"RSP": 1.0}, index=idx), rets_rsp_core[["RSP"]], cash_ret, rets_rsp_core["SPY_ORIG"], 5.0, 100.0)
    rb_spy_bh = run_custom_backtest(pd.DataFrame({"SPY": 1.0}, index=idx), rets[["SPY"]], cash_ret, rets["SPY"], 5.0, 100.0)
    w6040 = pd.DataFrame(np.nan, index=idx, columns=["SPY", "TLT"])
    w6040.loc[idx[::21]] = [0.6, 0.4]
    rb_6040 = run_custom_backtest(w6040.ffill().fillna(0.0), rets[["SPY", "TLT"]], cash_ret, rets["SPY"], 5.0, 100.0)
    rb_ew3 = run_custom_backtest(pd.DataFrame({"RSP": 1/3, "GLD": 1/3, "TLT": 1/3}, index=idx), rets_rsp_core[["RSP", "GLD", "TLT"]], cash_ret, rets["SPY"], 5.0, 100.0)

    # Current snapshot metrics (as of last trading day in bundle)
    risk_cols = ["RSP", "GLD", "TLT", "XLE"]
    as_of_dt = idx[-1]
    as_of_iso = as_of_dt.strftime("%Y-%m-%d")
    last_w = rb_champ["weights"].iloc[-1]
    cur_risk = float(last_w[risk_cols].sum())
    cur_weights = {
        "RSP": round(float(last_w["RSP"]), 4),
        "GLD": round(float(last_w["GLD"]), 4),
        "TLT": round(float(last_w["TLT"]), 4),
        "XLE": round(float(last_w["XLE"]), 4),
        "Cash": round(float(1.0 - cur_risk), 4),
    }
    # Next scheduled monthly rebalance on the actual 21-trading-day cadence (t % 21 == 0)
    last_t = len(idx) - 1
    rem = last_t % 21
    last_sched = idx[last_t - rem].strftime("%Y-%m-%d")
    days_until_next = 21 - rem
    next_sched = _next_business_day_offset(as_of_iso, days_until_next)

    # Asset diagnostics as of as_of_dt
    sc_sm = scores_all[risk_cols].ewm(span=10, min_periods=1).mean()
    sv_m = dsv_all[risk_cols]
    asset_diag = []
    for a in risk_cols:
        pe_s = pe50_map[a].dropna()
        pe_val = float(pe_s.loc[:as_of_dt].iloc[-1])
        pe_pct = float(pe50_map[a].rolling(504, min_periods=63).rank(pct=True).loc[:as_of_dt].dropna().iloc[-1]) * 100.0
        pe_regime = "ordered" if pe_pct < 33.3 else ("random" if pe_pct > 66.7 else "neutral")
        score_val = float(sc_sm.loc[as_of_dt, a])
        dsv_val = float(sv_m.loc[as_of_dt, a]) * 100.0
        mult = float(np.clip(1.30 - 0.60 * (pe_pct / 100.0), 0.70, 1.30))
        asset_diag.append({
            "symbol": a,
            "target_weight_pct": round(cur_weights[a] * 100.0, 1),
            "model_score": round(score_val, 3),
            "pe50_raw": round(pe_val, 3),
            "pe50_pct_2y": round(pe_pct, 1),
            "pe50_regime": pe_regime,
            "pe50_multiplier": round(mult, 2),
            "pred_downside_vol_pct": round(dsv_val, 1),
        })

    # Rolling 252d portfolio DD & exact Stage 10 risk-guardrail config (HYST_88_to_60 + XLE fallback)
    STOP_LOSS_PCT = 10.0
    STOP_COOLDOWN_DAYS = 10
    DD_BUDGET_PCT = 14.5
    DD_BRAKE_TRIGGER_PCT = round(0.88 * DD_BUDGET_PCT, 2)  # 12.76%
    DD_BRAKE_RELEASE_PCT = round(0.60 * DD_BUDGET_PCT, 2)  # 8.70%
    DD_COOLDOWN_DAYS = 4

    eq_ser = rb_champ["equity"]
    cur_dd_pct = round(float(eq_ser.iloc[-1] / eq_ser.iloc[-252:].max() - 1.0) * 100.0, 2)

    # Real close prices for actionable trailing-stop reference levels
    rsp_raw_df = pd.read_csv(DATA_DIR / "yf" / "tr_RSP.csv", index_col=0, parse_dates=True)
    real_prices = pd.DataFrame({
        "RSP": rsp_raw_df["Close"].reindex(grid).ffill(),
        "GLD": ds["prices"]["GLD"].reindex(grid).ffill(),
        "TLT": ds["prices"]["TLT"].reindex(grid).ffill(),
        "XLE": xle_px.reindex(grid).ffill(),
    }, index=grid)

    # Active allocation-gate status as of as_of_dt (for next/current rebalance)
    core_cols = ["RSP", "GLD", "TLT"]
    core_ranked = sorted(core_cols, key=lambda s: float(sc_sm.loc[as_of_dt, s]), reverse=True)
    pair_top2 = core_ranked[:2]
    pair_i0 = risk_cols.index(pair_top2[0])
    pair_i1 = risk_cols.index(pair_top2[1])
    last_pair_corr = round(float(rb_champ["corr_np"][-1, pair_i0, pair_i1]), 3)
    last_cpi_yoy = float(cpi_yoy_ser.loc[as_of_dt]) if pd.notna(cpi_yoy_ser.loc[as_of_dt]) else 0.0
    last_cpi_acc = float(cpi_acc_ser.loc[as_of_dt]) if pd.notna(cpi_acc_ser.loc[as_of_dt]) else 0.0
    pair_corr_trig = last_pair_corr > PAIR_CORR_THR
    cpi_gate_trig = (last_cpi_yoy > CPI_YOY_THR) and (last_cpi_acc > 0.0)
    gate_mode_now = "SINGLE" if (pair_corr_trig or cpi_gate_trig) else "TOP2"
    if pair_corr_trig and cpi_gate_trig:
        gate_reason = f"{pair_top2[0]}/{pair_top2[1]} 126d corr {last_pair_corr:+.2f} > +{PAIR_CORR_THR:.2f} & CPI {last_cpi_yoy*100:.1f}% rising"
    elif pair_corr_trig:
        gate_reason = f"{pair_top2[0]}/{pair_top2[1]} 126d corr {last_pair_corr:+.2f} > +{PAIR_CORR_THR:.2f}"
    elif cpi_gate_trig:
        gate_reason = f"CPI YoY {last_cpi_yoy*100:.1f}% > {CPI_YOY_THR*100:.1f}% & 6m accel {last_cpi_acc*100:+.1f}%"
    else:
        gate_reason = f"{pair_top2[0]}/{pair_top2[1]} 126d corr {last_pair_corr:+.2f} ≤ +{PAIR_CORR_THR:.2f} & CPI not accelerating"
    single_mode_pct = float(rb_champ["forced_single_pct"])
    allocation_gate = {
        "rule_name": "Pair126_0.10+CPI3Acc",
        "active_mode": gate_mode_now,
        "reason": gate_reason,
        "pair_symbols": pair_top2,
        "pair_corr_126": last_pair_corr,
        "pair_corr_threshold": PAIR_CORR_THR,
        "pair_corr_triggered": pair_corr_trig,
        "cpi_yoy_pct": round(last_cpi_yoy * 100.0, 2),
        "cpi_yoy_threshold_pct": round(CPI_YOY_THR * 100.0, 1),
        "cpi_accel_6m_pct": round(last_cpi_acc * 100.0, 2),
        "cpi_gate_triggered": cpi_gate_trig,
        "score_power": SCORE_POWER,
        "single_mode_pct": round(single_mode_pct, 1),
        "top2_mode_pct": round(100.0 - single_mode_pct, 1),
    }

    # Active position trailing-stop state
    w_df = rb_champ["weights"]
    held_now = [k for k in risk_cols if cur_weights[k] >= 5.0 / 100.0]
    active_asset = "+".join(sorted(held_now, key=lambda k: cur_weights[k], reverse=True)) if held_now else None
    entry_date_iso: str | None = None
    entry_px: float | None = None
    peak_px: float | None = None
    cur_px: float | None = None
    stop_px: float | None = None
    pos_dd_from_peak: float | None = None
    dist_to_stop: float | None = None
    if held_now:
        primary_asset = sorted(held_now, key=lambda k: cur_weights[k], reverse=True)[0]
        held_mask = (w_df[primary_asset] > 0.05).to_numpy()
        # Find start of the contiguous holding streak ending at last bar
        streak_start = len(held_mask) - 1
        while streak_start > 0 and held_mask[streak_start - 1]:
            streak_start -= 1
        entry_dt = idx[streak_start]
        entry_date_iso = entry_dt.strftime("%Y-%m-%d")
        px_slice = real_prices[primary_asset].loc[entry_dt:as_of_dt].dropna()
        if len(px_slice):
            entry_px = round(float(px_slice.iloc[0]), 2)
            peak_px = round(float(px_slice.max()), 2)
            cur_px = round(float(px_slice.iloc[-1]), 2)
            stop_px = round(peak_px * (1.0 - STOP_LOSS_PCT / 100.0), 2)
            pos_dd_from_peak = round((cur_px / peak_px - 1.0) * 100.0, 2)
            dist_to_stop = round((cur_px / stop_px - 1.0) * 100.0, 2)

    # Full daily history array (compact rounded floats!)
    pe_rsp_pct = (pe50_map["RSP"].rolling(504, min_periods=63).rank(pct=True) * 100.0).reindex(idx)
    eq_c = eq_ser.reindex(idx)
    pk_c = eq_c.cummax()
    dd_c = (eq_c / pk_c - 1.0) * 100.0
    history = []
    for i, dt in enumerate(idx):
        history.append({
            "day": dt.strftime("%Y-%m-%d"),
            "equity": round(float(eq_c.iloc[i]), 4),
            "drawdown_pct": round(float(dd_c.iloc[i]), 2),
            "eq_rsp": round(float(rb_rsp_bh["equity"].iloc[i]), 4),
            "eq_spy": round(float(rb_spy_bh["equity"].iloc[i]), 4),
            "eq_6040": round(float(rb_6040["equity"].iloc[i]), 4),
            "eq_ew3": round(float(rb_ew3["equity"].iloc[i]), 4),
            "eq_nostop": round(float(rb_nostop["equity"].iloc[i]), 4),
            "w_rsp": round(float(rb_champ["weights"]["RSP"].iloc[i]), 3),
            "w_gld": round(float(rb_champ["weights"]["GLD"].iloc[i]), 3),
            "w_tlt": round(float(rb_champ["weights"]["TLT"].iloc[i]), 3),
            "w_xle": round(float(rb_champ["weights"]["XLE"].iloc[i]), 3),
            "w_cash": round(float(1.0 - rb_champ["weights"][risk_cols].iloc[i].sum()), 3),
            "pe50_rsp": round(float(pe50_map["RSP"].reindex(idx).iloc[i]), 3) if pd.notna(pe50_map["RSP"].reindex(idx).iloc[i]) else None,
            "pe50_rsp_pct": round(float(pe_rsp_pct.iloc[i]), 1) if pd.notna(pe_rsp_pct.iloc[i]) else None,
        })

    # Enrich rebalance events with category
    events_clean = []
    for e in rb_champ["events"]:
        events_clean.append({
            "date": e["date"],
            "trigger": e["trigger"],
            "category": _categorize_trigger(e["trigger"]),
            "prev_asset": e["prev_asset"],
            "next_asset": e["next_asset"],
            "prev_w": {k: round(v * 100.0, 1) for k, v in e["prev_w"].items()},
            "next_w": {k: round(v * 100.0, 1) for k, v in e["next_w"].items()},
            "turnover_pct": round(e["turnover"] * 100.0, 1),
        })

    # Compute remaining stop-loss cooldown trading days & stop/dd-brake exits log
    stop_events = [e for e in events_clean if e["category"] == "stop_loss"]
    dd_brake_events = [e for e in events_clean if e["category"] == "dd_brake"]
    stop_cd_rem = 0
    if stop_events:
        last_stop_dt = pd.Timestamp(stop_events[-1]["date"])
        bars_since = int(idx.get_indexer([as_of_dt])[0] - idx.searchsorted(last_stop_dt, side="left"))
        stop_cd_rem = max(0, STOP_COOLDOWN_DAYS - bars_since)

    stop_exits_detail = []
    for e in stop_events:
        dt_e = pd.Timestamp(e["date"])
        sym_e = e["prev_asset"]
        px_e = round(float(real_prices[sym_e].loc[:dt_e].iloc[-1]), 2) if sym_e in real_prices.columns else None
        eq_e = round(float(eq_c.loc[:dt_e].iloc[-1]), 3)
        dd_e = round(float(dd_c.loc[:dt_e].iloc[-1]), 2)
        stop_exits_detail.append({
            "date": e["date"],
            "asset": sym_e,
            "trigger": e["trigger"],
            "exit_price": px_e,
            "prev_weight_pct": round(float(e["prev_w"].get(sym_e, 0.0)), 1),
            "equity_at_exit": eq_e,
            "drawdown_pct_at_exit": dd_e,
        })

    # Track true DD brake active state from hysteresis (stop >= 12.76%, release < 8.70%)
    dd_brake_active_now = False
    for dd_val in (eq_ser / eq_ser.rolling(252, min_periods=1).max() - 1.0).reindex(idx).to_numpy():
        cur_d = -float(dd_val) * 100.0
        if cur_d >= DD_BRAKE_TRIGGER_PCT:
            dd_brake_active_now = True
        elif dd_brake_active_now and cur_d < DD_BRAKE_RELEASE_PCT:
            dd_brake_active_now = False

    ref_levels = []
    for diag in asset_diag:
        sym = diag["symbol"]
        cpx = round(float(real_prices[sym].loc[:as_of_dt].iloc[-1]), 2)
        ref_stop = round(cpx * (1.0 - STOP_LOSS_PCT / 100.0), 2)
        if sym in held_now:
            held_mask = (w_df[sym] > 0.05).to_numpy()
            st_i = len(held_mask) - 1
            while st_i > 0 and held_mask[st_i - 1]:
                st_i -= 1
            pk_s = float(real_prices[sym].loc[idx[st_i]:as_of_dt].dropna().max())
            sp_s = round(pk_s * (1.0 - STOP_LOSS_PCT / 100.0), 2)
            note = f"ACTIVE stop at ${sp_s:.2f} (peak ${pk_s:.2f})"
        elif dd_brake_active_now:
            prefix = "Cash fallback · " if sym == "XLE" else ""
            note = f"{prefix}Blocked by DD Brake (releases > -{DD_BRAKE_RELEASE_PCT:.2f}%)"
        elif diag["model_score"] <= 0.08:
            note = "Below entry threshold (score ≤ +0.08)"
        elif sym == "XLE":
            note = f"Cash-only fallback (≤1.5×) · -10% stop = ${ref_stop:.2f}"
        else:
            note = f"If entered at close, -10% stop = ${ref_stop:.2f}"
        ref_levels.append({
            "symbol": sym,
            "current_price": cpx,
            "ref_stop_price": ref_stop,
            "model_score": diag["model_score"],
            "pe50_pct_2y": diag["pe50_pct_2y"],
            "status_note": note,
        })

    active_trailing_stops = {
        "has_active_position": active_asset is not None,
        "active_asset": active_asset,
        "active_weight_pct": round(sum(cur_weights[k] for k in held_now) * 100.0, 1) if held_now else 0.0,
        "entry_date": entry_date_iso,
        "entry_price": entry_px,
        "peak_price": peak_px,
        "current_price": cur_px,
        "stop_price": stop_px,
        "drawdown_from_peak_pct": pos_dd_from_peak,
        "distance_to_stop_pct": dist_to_stop,
        "stop_loss_pct": STOP_LOSS_PCT,
        "stop_cooldown_days": STOP_COOLDOWN_DAYS,
        "stop_cooldown_days_remaining": stop_cd_rem,
        "dd_budget_pct": DD_BUDGET_PCT,
        "dd_brake_trigger_pct": DD_BRAKE_TRIGGER_PCT,
        "dd_brake_release_pct": DD_BRAKE_RELEASE_PCT,
        "dd_cooldown_days": DD_COOLDOWN_DAYS,
        "dd_brake_active": dd_brake_active_now,
        "current_rolling_dd_pct": cur_dd_pct,
        "last_stop_exit": stop_exits_detail[-1] if stop_exits_detail else None,
        "last_dd_brake_exit": dd_brake_events[-1] if dd_brake_events else None,
        "reference_levels": ref_levels,
    }

    # Stage 8 comparison table (curated representative slice covering winners, baseline & rejected triggers)
    s8_csv = RES_DIR / "stage8_event_rebal_stoploss.csv"
    keep_variants = [
        "STOP_Trail10%_cd10",
        "STOP_Trail10%_cd20",
        "HYB_Mo+Sigma2.0",
        "STOP_Trail12%_cd10",
        "BASE_Monthly_21d",
        "EVT_Sigma2.0_Pure",
        "STOP_5dPlunge-8%_cd5",
        "STOP_Trail7%_cd10",
        "CAL_Biweekly_10d",
        "EVT_Drift0.70_Pure",
        "CAL_Weekly_5d",
        "EVT_Drift0.35_Pure",
        "EVT_Sigma1.2_Pure",
        "STOP_Trail5%_cd10",
        "EVT_Flip_Pure",
    ]
    if s8_csv.exists():
        s8_df = pd.read_csv(s8_csv)
        stage8_summary = (
            s8_df[s8_df["variant"].isin(keep_variants)]
            .sort_values("SRt_08_26", ascending=False)
            .to_dict(orient="records")
        )
    elif OUT_PATH.exists():
        with gzip.open(OUT_PATH, "rb") as f_prev:
            stage8_summary = json.loads(f_prev.read().decode("utf-8")).get("stage8_event_study", [])
    else:
        stage8_summary = []

    # Metrics summary (2008-2026 & 2015-2026)
    def _m_pack(rb: dict[str, Any]) -> dict[str, Any]:
        m = rb["metrics"]
        return {
            "sortino": m["sortino"],
            "sharpe": m["sharpe"],
            "cagr_pct": round(m["cagr"] * 100.0, 2),
            "ann_vol_pct": round(m["ann_vol"] * 100.0, 2),
            "max_dd_pct": round(m["max_dd"] * 100.0, 2),
            "calmar": m["calmar"],
            "upside_capture": m.get("upside_capture"),
            "downside_capture": m.get("downside_capture"),
            "top10_up_capture": m.get("top10pct_up_capture"),
            "ann_turnover": m["ann_turnover"],
            "avg_gross": m.get("avg_gross", 1.0),
            "pct_levered": round(m.get("pct_levered", 0.0) * 100.0, 1),
        }

    w_sig_c = rb_champ["weights_df"]
    rb_c_15 = run_custom_backtest(w_sig_c.loc["2015-01-02":], rets_all[risk_cols], cash_ret, rets["SPY"], 5.0, 100.0)
    rb_c_0816 = run_custom_backtest(w_sig_c.loc["2008-01-02":"2016-12-31"], rets_all[risk_cols], cash_ret, rets["SPY"], 5.0, 100.0)
    rb_c_1726 = run_custom_backtest(w_sig_c.loc["2017-01-01":], rets_all[risk_cols], cash_ret, rets["SPY"], 5.0, 100.0)

    drift_monitor = _build_drift_monitor(
        scores_all, dsv_all, rets_all, cash_ret, X_full,
        rb_champ, rb_s10, rb_ew3, stop_exits_detail, idx,
    )

    bundle = {
        "model_name": "RSP + PE_50 Macro Model Portfolio (Stage 13 Gated Top-2 + DSV Floor)",
        "model_version": "stage13-rsp-pe50-trail10-hyst60-xle-pair126-cpi3acc-dsv75-v1",
        "universe": ["RSP", "GLD", "TLT", "XLE", "Cash"],
        "as_of_date": as_of_iso,
        "valid_from_date": as_of_iso,
        "last_scheduled_rebalance": last_sched,
        "next_scheduled_rebalance": next_sched,
        "rebalance_rule": "Monthly (21d) + Gated Top-2 (126d corr ≤ 0.10 & not CPI>3%↑) + 0.75× DSV floor + -10% trail stop (10d cd) + DD brake (-12.76% / -8.70%) + XLE fallback (≤1.5×)",
        "execution_assumptions": "Strict lag=1d, 5 bps one-way ETF cost, 100 bps/yr margin borrow spread over 3M T-bill rate (DTB3), max 2.0x gross / 1.5x XLE fallback",
        "current_weights_pct": {k: round(v * 100.0, 1) for k, v in cur_weights.items()},
        "current_gross_leverage": round(cur_risk, 3),
        "current_borrowed_pct": round(max(cur_risk - 1.0, 0.0) * 100.0, 1),
        "current_rolling_dd_pct": cur_dd_pct,
        "current_regime_label": (
            "Defensive Cash" if cur_risk < 0.05
            else f"Long {active_asset} ({cur_risk:.2f}x)"
        ),
        "last_event": events_clean[-1] if events_clean else None,
        "asset_diagnostics": asset_diag,
        "allocation_gate": allocation_gate,
        "metrics_2008_2026": _m_pack(rb_champ),
        "metrics_2015_2026": _m_pack(rb_c_15),
        "metrics_2008_2016": _m_pack(rb_c_0816),
        "metrics_2017_2026": _m_pack(rb_c_1726),
        "benchmarks_2008_2026": {
            "stage10_single": _m_pack(rb_s10),
            "monthly_no_stop": _m_pack(rb_nostop),
            "rsp_bh": _m_pack(rb_rsp_bh),
            "spy_bh": _m_pack(rb_spy_bh),
            "b60_40": _m_pack(rb_6040),
            "ew_3": _m_pack(rb_ew3),
        },
        "stage8_event_study": stage8_summary,
        "total_rebalance_events": len(events_clean),
        "stop_loss_events_count": len(stop_events),
        "dd_brake_events_count": len(dd_brake_events),
        "active_trailing_stops": active_trailing_stops,
        "stop_exits": stop_exits_detail,
        "drift_monitor": drift_monitor,
        "data_sources": _build_source_manifest(ds),
        "history": history,
        "events": events_clean,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = json.dumps(bundle, separators=(",", ":")).encode("utf-8")
    with gzip.open(OUT_PATH, "wb", compresslevel=6) as f:
        f.write(raw_bytes)
    print(f"[EXPORT] Wrote {OUT_PATH} ({OUT_PATH.stat().st_size/1024:.1f} KB gz, {len(raw_bytes)/1024:.1f} KB raw)")
    print(f"  as_of_date={as_of_iso}, next_sched={next_sched}, events={len(events_clean)}, stops={bundle['stop_loss_events_count']}")
    print(f"  current_weights_pct={bundle['current_weights_pct']}")
    print(f"  metrics_2008_2026: Sortino={bundle['metrics_2008_2026']['sortino']}, Shp={bundle['metrics_2008_2026']['sharpe']}, CAGR={bundle['metrics_2008_2026']['cagr_pct']}%, DD={bundle['metrics_2008_2026']['max_dd_pct']}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
