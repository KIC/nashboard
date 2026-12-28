"""Stage 14: TIPS Breakeven, Realized Inflation (CPI/Core/PCE), PMI & Granger Experiments.

Runs on top of the exact Stage 13 production stack:
  RSP + GLD + TLT + XLE (Cash-only fallback)
  PE_50 + TrailStop -10% (cd=10d, GlobalCD) + HYST_88_to_60
  Pair126_0.10 + CPI3Acc + Floor_Max21_63_0.75

Four strictly causal, offline experiments (zero lookahead, zero production mutations):
1. Allocation Gate Shootout: Replace/combine CPI3Acc with TIPS breakeven (T5YIE, T10YIE,
   T5YIFR, 5s10s slope, TIP/IEF, BE-CPI gap), Core CPI, PCE, Headline CPI variants,
   and PMI / stagflation combos. Full anti-overfitting split & bootstrap audit.
2. Signal Model Feature Ablation & Expansion: Test exact purged expanding-window
   MacroRidge(alpha=200) Rank IC on RSP, GLD, TLT, XLE when:
   - baseline macro features
   - drop existing TIPS breakevens (be5y/be10y/be10y_chg_63/fwd5y5y)
   - add enriched TIPS breakeven block
   - add PCE / CPI-Core wedge block
   - add enriched PMI / BE x PMI block
   - add all combined
   Plus Stage 13 backtest check on XLE signal swap.
3. Granger Causality Discovery (BH-FDR corrected):
   - Monthly (lags 1, 3, 6, 9, 12m): TIPS/CPI/Core/PCE/PMI -> macro targets, asset returns,
     asset vol, AND RSP-TLT / RSP-GLD rolling correlations.
   - Daily/Weekly (sampled weekly W-FRI, lags 1, 2, 4, 8, 13w): daily TIPS breakevens,
     BE slope, TIP/IEF, real yields -> asset returns, downside vol, & correlations.
4. Causal Real-Time Inflation Nowcast Gate: Strictly causal expanding Ridge predicting
   3m-ahead CPI YoY & CPI accel from daily TIPS breakevens + Oil + M2 + Cu/Au + PMI
   (replacing 45d-lagged CPI3Acc inside the Stage 13 gate!) + direct correlation-regime test.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from granger import _bh_fdr, granger_f_test, single_lag_predictive_corr
from stage7_entropy_sectors_rsp import _read_tr_ret, run_custom_backtest
from stage7b_perm_entropy_exact import rolling_price_perm_entropy
from stage9_dd_brake_release import _block_bootstrap_diff
from stage10_stagflation_sleeves import _build_candidate_signals, _read_tr_px
from stage12_single_vs_top2_gate import _compute_ex_years_sortino, simulate_gated_top2

ROOT = SRC_DIR.parents[0]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"


def _zscore_rolling(s: pd.Series, win: int = 252, min_p: int = 63) -> pd.Series:
    mu = s.rolling(win, min_periods=min_p).mean()
    sd = s.rolling(win, min_periods=min_p).std()
    return ((s - mu) / sd.replace(0.0, np.nan)).clip(-5.0, 5.0)


def _build_enriched_inflation_features(ds: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Build strictly causal enriched TIPS, PCE, CPI-Core wedge, and PMI interaction blocks."""
    grid = ds["grid"]
    fred = ds["fred"]
    X = ds["features"]
    yf_tr = ds["yf_tr"]

    # 1. Enriched TIPS breakeven block (all daily, 1d PIT lag already applied in fred_df!)
    b_tips = pd.DataFrame(index=grid)
    be5 = fred["be5y"]
    be10 = fred["be10y"]
    fwd = fred["fwd5y5y"]
    real5 = fred["real5y"]
    real10 = fred["real10y"]

    b_tips["tips_be5y_chg_21"] = be5.diff(21)
    b_tips["tips_be5y_chg_63"] = be5.diff(63)
    b_tips["tips_be5y_chg_126"] = be5.diff(126)
    b_tips["tips_be10y_chg_21"] = be10.diff(21)
    b_tips["tips_be10y_chg_126"] = be10.diff(126)
    b_tips["tips_fwd5y5y_chg_63"] = fwd.diff(63)
    b_tips["tips_fwd5y5y_chg_126"] = fwd.diff(126)
    b_tips["tips_be_slope_5_10"] = be5 - be10          # >0 = inverted = near-term inflation panic
    b_tips["tips_be_slope_chg_63"] = b_tips["tips_be_slope_5_10"].diff(63)
    b_tips["tips_be5y_z252"] = _zscore_rolling(be5, 252, 63)
    b_tips["tips_be10y_z252"] = _zscore_rolling(be10, 252, 63)
    b_tips["tips_fwd5y5y_z252"] = _zscore_rolling(fwd, 252, 63)
    b_tips["tips_be5y_minus_cpi"] = (be5 / 100.0) - X["cpi_yoy"]
    b_tips["tips_be10y_minus_core"] = (be10 / 100.0) - X["core_cpi_yoy"]
    b_tips["tips_be5y_minus_be10y_z"] = _zscore_rolling(b_tips["tips_be_slope_5_10"], 252, 63)
    b_tips["tips_real_slope_5_10"] = real10 - real5
    b_tips["tips_be10y_minus_real10y"] = be10 - real10  # inflation share of nominal 10Y yield
    if "TIP" in yf_tr and "IEF" in yf_tr:
        tip_ief = yf_tr["TIP"] / yf_tr["IEF"].replace(0.0, np.nan)
        b_tips["tips_tip_ief_ret_21"] = tip_ief.pct_change(21, fill_method=None)
        b_tips["tips_tip_ief_ret_63"] = tip_ief.pct_change(63, fill_method=None)
        b_tips["tips_tip_ief_ret_126"] = tip_ief.pct_change(126, fill_method=None)
        b_tips["tips_tip_ief_z252"] = _zscore_rolling(tip_ief.pct_change(63, fill_method=None), 252, 63)

    # 2. Enriched realized inflation block (PCEPI unused so far + Core/Headline wedges & 3m ann!)
    b_infl = pd.DataFrame(index=grid)
    pce_yoy = fred["pce"].pct_change(252, fill_method=None)
    cpi_3m_ann = fred["cpi"].pct_change(63, fill_method=None) * 4.0
    core_3m_ann = fred["core_cpi"].pct_change(63, fill_method=None) * 4.0
    pce_3m_ann = fred["pce"].pct_change(63, fill_method=None) * 4.0
    b_infl["infl_pce_yoy"] = pce_yoy
    b_infl["infl_pce_accel_6m"] = pce_yoy.diff(126)
    b_infl["infl_pce_3m_ann"] = pce_3m_ann
    b_infl["infl_cpi_3m_ann"] = cpi_3m_ann
    b_infl["infl_core_3m_ann"] = core_3m_ann
    b_infl["infl_core_accel_6m"] = X["core_cpi_yoy"].diff(126)
    b_infl["infl_core_accel_3m"] = X["core_cpi_yoy"].diff(63)
    b_infl["infl_cpi_accel_3m"] = X["cpi_yoy"].diff(63)
    b_infl["infl_cpi_minus_core"] = X["cpi_yoy"] - X["core_cpi_yoy"]
    b_infl["infl_cpi_minus_pce"] = X["cpi_yoy"] - pce_yoy
    b_infl["infl_core_minus_be5y"] = X["core_cpi_yoy"] - (be5 / 100.0)
    b_infl["infl_pce_minus_be5y"] = pce_yoy - (be5 / 100.0)

    # 3. Enriched PMI / Stagflation interaction block
    b_pmi = pd.DataFrame(index=grid)
    pmi = X["pmi_proxy_comp"]
    pmi_c3 = X["pmi_proxy_chg_3m"]
    b_pmi["pmi_stag_be5y_chg"] = b_tips["tips_be5y_chg_63"] * (-pmi_c3.clip(-3, 3))
    b_pmi["pmi_stag_be10y_chg"] = X["be10y_chg_63"] * (-pmi_c3.clip(-3, 3))
    b_pmi["pmi_stag_cpi_acc"] = X["cpi_accel_6m"] * (-pmi_c3.clip(-3, 3))
    b_pmi["pmi_be_slope_x_pmi"] = b_tips["tips_be_slope_5_10"] * (-pmi.clip(-3, 3))
    b_pmi["pmi_philly_chg_3m"] = X["pmi_philly"].diff(63)
    b_pmi["pmi_empire_chg_3m"] = X["pmi_empire"].diff(63)
    b_pmi["pmi_cfnai_chg_3m"] = X["cfnai_ma3m"].diff(63)

    return {
        "tips_extra": b_tips.replace([np.inf, -np.inf], np.nan),
        "infl_extra": b_infl.replace([np.inf, -np.inf], np.nan),
        "pmi_extra": b_pmi.replace([np.inf, -np.inf], np.nan),
    }


def _eval_gate(
    name: str,
    mask: np.ndarray | None,
    scores_all: pd.DataFrame,
    dsv_eff: pd.DataFrame,
    rets_all: pd.DataFrame,
    cash_ret: pd.Series,
    X_full: pd.DataFrame,
    pe50_all: pd.DataFrame,
    spy_orig: pd.Series,
    rf_s: pd.Series,
    rf_arr: np.ndarray,
    idx08: pd.DatetimeIndex,
    base_ret: np.ndarray | None,
    nomac_ret: np.ndarray | None,
    *,
    pair_corr_thr: float | None = 0.10,
    pair_corr_win: int = 126,
    always_single: bool = False,
    last_flag: str = "",
) -> dict[str, Any]:
    cols = ["RSP", "GLD", "TLT", "XLE"]
    rb = simulate_gated_top2(
        scores_all, dsv_eff, rets_all, cash_ret, X_full, pe50_all, spy_orig,
        core_cols=["RSP", "GLD", "TLT"], extra_cols=["XLE"],
        gate_single_mask=mask,
        pair_corr_thr=pair_corr_thr,
        pair_corr_win=pair_corr_win,
        always_single=always_single,
        score_power=2.0,
        use_div_boost=True,
    )
    m = rb["metrics"]
    w = rb["weights_df"]
    r = rb["daily_net"]
    eq = rb["equity"]
    p_s13 = 1.0 if base_ret is None else _block_bootstrap_diff(r, base_ret, rf_arr, B=1500, block=21, seed=42)[1]
    p_nm = 1.0 if nomac_ret is None else _block_bootstrap_diff(r, nomac_ret, rf_arr, B=1500, block=21, seed=42)[1]
    m0816 = run_custom_backtest(w.loc["2008":"2016"], rets_all[cols], cash_ret, spy_orig, 5.0, 100.0)["metrics"]
    m1726 = run_custom_backtest(w.loc["2017":"2026"], rets_all[cols], cash_ret, spy_orig, 5.0, 100.0)["metrics"]
    ex22_26 = _compute_ex_years_sortino(eq, rf_s, (2022, 2026))
    ex26 = _compute_ex_years_sortino(eq, rf_s, (2026,))
    if not last_flag and mask is not None:
        last_flag = "ON" if bool(mask[-1]) else "off"
    return {
        "gate": name,
        "SRt": m["sortino"],
        "p_S13": round(p_s13, 3),
        "p_NoM": round(p_nm, 3),
        "Shp": m["sharpe"],
        "CAGR": round(m["cagr"] * 100, 2),
        "MaxDD": round(m["max_dd"] * 100, 2),
        "W1d": round(float(np.min(r) * 100), 2),
        "S_08_16": m0816["sortino"],
        "S_17_26": m1726["sortino"],
        "S_ex22_26": ex22_26,
        "S_ex26": ex26,
        "Sng%": rb["forced_single_pct"],
        "Turn": m["ann_turnover"],
        "R2008": rb["ret_2008"],
        "R2022": rb["ret_2022"],
        "R2026": rb["ret_2026"],
        "G2027": last_flag,
        "_ret": r,
    }


def _build_causal_inflation_nowcast(ds: dict[str, Any], extra: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Strictly causal expanding Ridge forecasting 3m-ahead CPI YoY & CPI accel from daily TIPS + macro."""
    grid = ds["grid"]
    X = ds["features"]
    tips = extra["tips_extra"]
    infl = extra["infl_extra"]
    fred = ds["fred"]

    # Monthly observations (month-end)
    m_idx = pd.DatetimeIndex(grid.to_series().resample("ME").last().dropna().values)
    driver_df = pd.DataFrame({
        "be5y": fred["be5y"],
        "be10y": fred["be10y"],
        "be5y_chg63": tips["tips_be5y_chg_63"],
        "be10y_chg63": X["be10y_chg_63"],
        "be_slope": tips["tips_be_slope_5_10"],
        "tip_ief_63": tips.get("tips_tip_ief_ret_63", np.nan),
        "oil_126": X["oil_ret_126"],
        "m2_yoy": X["m2_yoy"],
        "cu_au_63": X.get("cu_au_ret_63", np.nan),
        "dxy_63": X["dxy_ret_63"],
        "pmi_comp": X["pmi_proxy_comp"],
        "cpi_yoy": X["cpi_yoy"],
        "core_yoy": X["core_cpi_yoy"],
        "pce_yoy": infl["infl_pce_yoy"],
    }, index=grid).reindex(m_idx)

    # Target: actual raw CPI YoY (shifted back by 0 so we predict t+3m relative to reference!)
    # Use PIT-aligned X['cpi_yoy'] at t+3m so zero lookahead vs publication!
    targets = {
        "nc_cpi_yoy_3m": (X["cpi_yoy"].reindex(m_idx), 3),
        "nc_cpi_acc_3m": (X["cpi_yoy"].reindex(m_idx).diff(6), 3),
        "nc_core_yoy_3m": (X["core_cpi_yoy"].reindex(m_idx), 3),
    }
    out_m = pd.DataFrame(index=m_idx)
    X_np = driver_df.to_numpy(dtype=np.float64)
    for name, (y_ser, h_m) in targets.items():
        preds = np.full(len(m_idx), np.nan)
        y_fwd = y_ser.shift(-h_m).to_numpy(dtype=np.float64)
        for i in range(42 + h_m, len(m_idx)):
            end_j = i - h_m + 1
            X_tr = X_np[:end_j]
            y_tr = y_fwd[:end_j]
            ok = np.isfinite(y_tr)
            if ok.sum() < 30:
                continue
            Xt, yt = X_tr[ok], y_tr[ok]
            # Keep cols with >= 18 valid rows
            gc = np.sum(np.isfinite(Xt), axis=0) >= 18
            if gc.sum() < 4:
                continue
            Xt = Xt[:, gc]
            med = np.nanmedian(Xt, axis=0)
            Xt = np.where(np.isfinite(Xt), Xt, med)
            mu = Xt.mean(axis=0)
            sd = np.where(Xt.std(axis=0) < 1e-8, 1.0, Xt.std(axis=0))
            Z = np.clip((Xt - mu) / sd, -4.0, 4.0)
            ym, ys = float(yt.mean()), max(float(yt.std()), 1e-8)
            w = np.linalg.solve(Z.T @ Z + 25.0 * np.eye(Z.shape[1]), Z.T @ ((yt - ym) / ys))
            xc = np.where(np.isfinite(X_np[i, gc]), X_np[i, gc], med)
            zc = np.clip((xc - mu) / sd, -4.0, 4.0)
            preds[i] = float(ym + ys * (zc @ w))
        out_m[name] = preds
    # Report OOS correlation of nowcast vs realized future CPI
    print("\n=== Experiment 4 Diagnostics: Causal TIPS+Macro Inflation Nowcast (OOS 2008-2026) ===")
    for name, (y_ser, h_m) in targets.items():
        real = y_ser.shift(-h_m).loc["2008":]
        pred = out_m[name].loc["2008":]
        ok = real.notna() & pred.notna()
        r_corr = float(np.corrcoef(pred[ok], real[ok])[0, 1]) if ok.sum() > 20 else float("nan")
        naive = y_ser.loc["2008":]
        ok2 = real.notna() & naive.notna()
        n_corr = float(np.corrcoef(naive[ok2], real[ok2])[0, 1]) if ok2.sum() > 20 else float("nan")
        rmse_nc = float(np.sqrt(np.mean((pred[ok] - real[ok]) ** 2))) if ok.sum() > 20 else float("nan")
        rmse_nv = float(np.sqrt(np.mean((naive[ok2] - real[ok2]) ** 2))) if ok2.sum() > 20 else float("nan")
        print(f"  {name:16s} n={ok.sum():3d}  corr={r_corr:+.3f} (naive={n_corr:+.3f})  RMSE={rmse_nc*100:.2f}% (naive={rmse_nv*100:.2f}%)")
    return out_m.reindex(grid.union(out_m.index)).sort_index().ffill().reindex(grid)


def run_exp1_gates(
    ds: dict[str, Any],
    extra: dict[str, pd.DataFrame],
    scores_all: pd.DataFrame,
    dsv_eff: pd.DataFrame,
    rets_all: pd.DataFrame,
    cash_ret: pd.Series,
    pe50_all: pd.DataFrame,
    nowcast_df: pd.DataFrame,
) -> pd.DataFrame:
    X = ds["features"]
    idx08 = rets_all.loc["2008-01-02":].index
    rf_s = cash_ret.reindex(idx08).fillna(0.0)
    rf_arr = rf_s.to_numpy(dtype=np.float64)
    spy_orig = ds["returns"]["SPY"]
    tips = extra["tips_extra"].reindex(idx08)
    infl = extra["infl_extra"].reindex(idx08)
    fred = ds["fred"].reindex(idx08)

    # Shortcuts
    cpi = X["cpi_yoy"].reindex(idx08)
    cpi_a6 = X["cpi_accel_6m"].reindex(idx08)
    cpi_a3 = infl["infl_cpi_accel_3m"]
    core = X["core_cpi_yoy"].reindex(idx08)
    core_a6 = infl["infl_core_accel_6m"]
    core_a3 = infl["infl_core_accel_3m"]
    pce = infl["infl_pce_yoy"]
    pce_a6 = infl["infl_pce_accel_6m"]
    be5 = fred["be5y"]
    be10 = fred["be10y"]
    fwd = fred["fwd5y5y"]
    be5_c63 = tips["tips_be5y_chg_63"]
    be10_c63 = X["be10y_chg_63"].reindex(idx08)
    be5_c126 = tips["tips_be5y_chg_126"]
    be10_c126 = tips["tips_be10y_chg_126"]
    be_slope = tips["tips_be_slope_5_10"]
    be5_z = tips["tips_be5y_z252"]
    be10_z = tips["tips_be10y_z252"]
    tip_ief_63 = tips["tips_tip_ief_ret_63"]
    tip_ief_z = tips["tips_tip_ief_z252"]
    pmi = X["pmi_proxy_comp"].reindex(idx08)
    pmi_c3 = X["pmi_proxy_chg_3m"].reindex(idx08)
    philly = X["pmi_philly"].reindex(idx08)
    empire = X["pmi_empire"].reindex(idx08)
    cfnai = X["cfnai_ma3m"].reindex(idx08)
    nc_cpi = nowcast_df["nc_cpi_yoy_3m"].reindex(idx08)
    nc_acc = nowcast_df["nc_cpi_acc_3m"].reindex(idx08)
    nc_core = nowcast_df["nc_core_yoy_3m"].reindex(idx08)

    cpi3_acc = ((cpi > 0.03) & (cpi_a6 > 0.0)).fillna(False).to_numpy()
    cpi3_acc_lag21 = ((X["cpi_yoy"].shift(21).reindex(idx08) > 0.03) & (X["cpi_accel_6m"].shift(21).reindex(idx08) > 0.0)).fillna(False).to_numpy()

    def _m(s: pd.Series) -> np.ndarray:
        return s.fillna(False).to_numpy(dtype=bool)

    # First evaluate S13 baseline and No-Macro control
    base_res = _eval_gate("BASE_S13_CPI3Acc", cpi3_acc, scores_all, dsv_eff, rets_all, cash_ret, X, pe50_all, spy_orig, rf_s, rf_arr, idx08, None, None)
    base_ret = base_res["_ret"]
    nom_res = _eval_gate("CTRL_Pair126_NoMacro", None, scores_all, dsv_eff, rets_all, cash_ret, X, pe50_all, spy_orig, rf_s, rf_arr, idx08, base_ret, None, last_flag="dyn")
    nom_ret = nom_res["_ret"]
    base_res["p_NoM"] = round(_block_bootstrap_diff(base_ret, nom_ret, rf_arr, B=1500, block=21, seed=42)[1], 3)

    rows = [base_res, nom_res]
    rows.append(_eval_gate("CTRL_Always_Top2", None, scores_all, dsv_eff, rets_all, cash_ret, X, pe50_all, spy_orig, rf_s, rf_arr, idx08, base_ret, nom_ret, pair_corr_thr=None, last_flag="TOP2"))
    rows.append(_eval_gate("CTRL_Always_Single", None, scores_all, dsv_eff, rets_all, cash_ret, X, pe50_all, spy_orig, rf_s, rf_arr, idx08, base_ret, nom_ret, always_single=True, last_flag="SINGLE"))

    specs: list[tuple[str, np.ndarray]] = [
        # --- TIPS Breakeven Levels ---
        ("TIPS_BE5Y_gt_2.25", _m(be5 > 2.25)),
        ("TIPS_BE5Y_gt_2.50", _m(be5 > 2.50)),
        ("TIPS_BE5Y_gt_2.75", _m(be5 > 2.75)),
        ("TIPS_BE5Y_gt_3.00", _m(be5 > 3.00)),
        ("TIPS_BE10Y_gt_2.25", _m(be10 > 2.25)),
        ("TIPS_BE10Y_gt_2.50", _m(be10 > 2.50)),
        ("TIPS_BE10Y_gt_2.75", _m(be10 > 2.75)),
        ("TIPS_5Y5Y_gt_2.50", _m(fwd > 2.50)),
        ("TIPS_5Y5Y_gt_2.75", _m(fwd > 2.75)),
        # --- TIPS Breakeven Momentum / Z-score / Curve Inversion ---
        ("TIPS_BE5Y_c63_gt_0.25", _m(be5_c63 > 0.25)),
        ("TIPS_BE5Y_c63_gt_0.40", _m(be5_c63 > 0.40)),
        ("TIPS_BE10Y_c63_gt_0.20", _m(be10_c63 > 0.20)),
        ("TIPS_BE10Y_c63_gt_0.35", _m(be10_c63 > 0.35)),
        ("TIPS_BE5Y_c126_gt_0.40", _m(be5_c126 > 0.40)),
        ("TIPS_BE10Y_c126_gt_0.35", _m(be10_c126 > 0.35)),
        ("TIPS_BE5Y_gt2.5_and_c63+", _m((be5 > 2.50) & (be5_c63 > 0.0))),
        ("TIPS_BE5Y_gt2.25_and_c63+", _m((be5 > 2.25) & (be5_c63 > 0.0))),
        ("TIPS_BE10Y_gt2.3_and_c63+", _m((be10 > 2.30) & (be10_c63 > 0.0))),
        ("TIPS_BE10Y_gt2.5_and_c63+", _m((be10 > 2.50) & (be10_c63 > 0.0))),
        ("TIPS_Slope_5s10s_Inv", _m(be_slope > 0.0)),
        ("TIPS_Slope_5s10s_gt_0.15", _m(be_slope > 0.15)),
        ("TIPS_Slope_Inv_and_c63+", _m((be_slope > 0.0) & (be5_c63 > 0.0))),
        ("TIPS_BE5Y_z252_gt_1.0", _m(be5_z > 1.0)),
        ("TIPS_BE5Y_z252_gt_1.5", _m(be5_z > 1.5)),
        ("TIPS_BE10Y_z252_gt_1.0", _m(be10_z > 1.0)),
        ("TIPS_BE10Y_z252_gt_1.5", _m(be10_z > 1.5)),
        ("TIPS_TIP_IEF_r63_gt_1.5%", _m(tip_ief_63 > 0.015)),
        ("TIPS_TIP_IEF_r63_gt_2.5%", _m(tip_ief_63 > 0.025)),
        ("TIPS_TIP_IEF_z252_gt_1.0", _m(tip_ief_z > 1.0)),
        # --- Inflation Expectations vs Realized Gap ---
        ("GAP_BE5Y_minus_CPI_gt_0.5%", _m((be5 / 100.0 - cpi) > 0.005)),
        ("GAP_CPI_minus_BE5Y_gt_1.0%", _m((cpi - be5 / 100.0) > 0.010)),
        ("GAP_BE10Y_minus_Core_gt_0.5%", _m((be10 / 100.0 - core) > 0.005)),
        ("GAP_CPI_minus_Core_gt_0.8%", _m((cpi - core) > 0.008)),
        # --- Alternative Realized Inflation (CPI, Core CPI, PCE) ---
        ("CPI_lag21d_check", cpi3_acc_lag21),
        ("CPI_gt2.5_and_a6+", _m((cpi > 0.025) & (cpi_a6 > 0.0))),
        ("CPI_gt3.0_and_a3+", _m((cpi > 0.030) & (cpi_a3 > 0.0))),
        ("CPI_gt3.5_and_a6+", _m((cpi > 0.035) & (cpi_a6 > 0.0))),
        ("CPI_gt3.0_level", _m(cpi > 0.030)),
        ("CORE_gt2.5_level", _m(core > 0.025)),
        ("CORE_gt3.0_level", _m(core > 0.030)),
        ("CORE_gt2.5_and_a6+", _m((core > 0.025) & (core_a6 > 0.0))),
        ("CORE_gt3.0_and_a6+", _m((core > 0.030) & (core_a6 > 0.0))),
        ("CORE_gt2.5_and_a3+", _m((core > 0.025) & (core_a3 > 0.0))),
        ("CORE_3mAnn_gt_3.5%", _m(infl["infl_core_3m_ann"] > 0.035)),
        ("PCE_gt2.5_level", _m(pce > 0.025)),
        ("PCE_gt3.0_level", _m(pce > 0.030)),
        ("PCE_gt2.5_and_a6+", _m((pce > 0.025) & (pce_a6 > 0.0))),
        ("PCE_gt3.0_and_a6+", _m((pce > 0.030) & (pce_a6 > 0.0))),
        # --- PMI / Growth-Inflation (Stagflation) ---
        ("PMI_comp_lt_0", _m(pmi < 0.0)),
        ("PMI_c3m_lt_0", _m(pmi_c3 < 0.0)),
        ("PMI_philly_lt_0", _m(philly < 0.0)),
        ("PMI_empire_lt_0", _m(empire < 0.0)),
        ("PMI_cfnai_lt_-0.35", _m(cfnai < -0.35)),
        ("STAG_BE5Y_c63>0.2_PMI_dn", _m((be5_c63 > 0.20) & (pmi_c3 < 0.0))),
        ("STAG_BE10Y_c63>0.15_PMI_dn", _m((be10_c63 > 0.15) & (pmi_c3 < 0.0))),
        ("STAG_BE5Y>2.5_and_PMI<0", _m((be5 > 2.50) & (pmi < 0.0))),
        ("STAG_BE_Inv_and_PMI<0", _m((be_slope > 0.0) & (pmi < 0.0))),
        ("STAG_Core>2.5_a6+_PMI_dn", _m((core > 0.025) & (core_a6 > 0.0) & (pmi_c3 < 0.0))),
        ("STAG_PCE>2.5_a6+_PMI_dn", _m((pce > 0.025) & (pce_a6 > 0.0) & (pmi_c3 < 0.0))),
        # --- Combos: CPI3Acc + Real-Time TIPS Confirmation / Early Warning ---
        ("COMBO_CPI3Acc_AND_BE5_c63+", cpi3_acc & _m(be5_c63 > 0.0)),
        ("COMBO_CPI3Acc_AND_BE10>2.25", cpi3_acc & _m(be10 > 2.25)),
        ("COMBO_CPI3Acc_AND_BE_Inv", cpi3_acc & _m(be_slope > 0.0)),
        ("COMBO_CPI3Acc_OR_BE5>2.75+", cpi3_acc | _m((be5 > 2.75) & (be5_c63 > 0.0))),
        ("COMBO_CPI3Acc_OR_BE10c63>.35", cpi3_acc | _m(be10_c63 > 0.35)),
        ("COMBO_CPI3Acc_OR_BE_Inv2.5", cpi3_acc | _m((be_slope > 0.0) & (be5 > 2.50))),
        ("COMBO_Core2.5A_OR_BE5_2.75+", _m(((core > 0.025) & (core_a6 > 0.0)) | ((be5 > 2.75) & (be5_c63 > 0.0)))),
        ("COMBO_PCE2.5A_OR_BE10c>.35", _m(((pce > 0.025) & (pce_a6 > 0.0)) | (be10_c63 > 0.35))),
        # --- Causal Granger-Inspired TIPS Inflation Nowcast Gates ---
        ("NOWCAST_CPI_gt3_and_acc+", _m((nc_cpi > 0.030) & (nc_acc > 0.0))),
        ("NOWCAST_CPI_gt2.5_and_acc+", _m((nc_cpi > 0.025) & (nc_acc > 0.0))),
        ("NOWCAST_Core_gt2.8", _m(nc_core > 0.028)),
        ("NOWCAST_OR_CPI3Acc", cpi3_acc | _m((nc_cpi > 0.030) & (nc_acc > 0.0))),
    ]

    for name, msk in specs:
        rows.append(_eval_gate(name, msk, scores_all, dsv_eff, rets_all, cash_ret, X, pe50_all, spy_orig, rf_s, rf_arr, idx08, base_ret, nom_ret))

    df = pd.DataFrame([{k: v for k, v in r.items() if k != "_ret"} for r in rows])
    df = df.sort_values("SRt", ascending=False).reset_index(drop=True)
    return df


def _eval_ic_windows(pred: pd.Series, ret: pd.Series, cash_ret: pd.Series) -> dict[str, float]:
    ex = ret.fillna(0.0) - cash_ret.fillna(0.0)
    fwd = (1.0 + ex).rolling(21).apply(np.prod, raw=True).shift(-21) - 1.0
    out = {}
    for label, s_dt, e_dt in [("all", "2008-01-01", "2026-12-31"), ("08_16", "2008-01-01", "2016-12-31"), ("17_26", "2017-01-01", "2026-12-31"), ("2022", "2022-01-01", "2022-12-31")]:
        m = (pred.index >= s_dt) & (pred.index <= e_dt) & pred.notna() & fwd.notna()
        out[label] = round(float(spearmanr(pred[m], fwd[m]).statistic), 4) if m.sum() >= 30 else float("nan")
    return out


def run_exp2_signal_ablation(
    ds: dict[str, Any],
    extra: dict[str, pd.DataFrame],
    rets_all: pd.DataFrame,
    cash_ret: pd.Series,
    scores_all: pd.DataFrame,
    dsv_eff: pd.DataFrame,
    pe50_all: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    grid = ds["grid"]
    X_full = ds["features"]
    macro_blocks = ["macro_pmi_earn", "rates_liq_credit", "commodities_fx", "vol_contango", "granger"]
    base_cols = list(dict.fromkeys([c for bk in macro_blocks for c in ds["blocks"][bk].columns if c in X_full.columns]))
    X_base = X_full[base_cols].apply(pd.to_numeric, errors="coerce")

    existing_tips_cols = [c for c in ["be5y", "be10y", "be10y_chg_63", "fwd5y5y"] if c in X_base.columns]
    existing_cpi_cols = [c for c in ["cpi_yoy", "core_cpi_yoy", "cpi_accel_6m"] if c in X_base.columns]
    existing_pmi_cols = [c for c in X_base.columns if "pmi" in c.lower() or "cfnai" in c.lower() or "indpro" in c.lower()]

    feature_sets: dict[str, pd.DataFrame] = {
        "BASE_macro": X_base,
        "DROP_tips_existing": X_base.drop(columns=existing_tips_cols),
        "DROP_cpi_existing": X_base.drop(columns=existing_cpi_cols),
        "DROP_pmi_existing": X_base.drop(columns=existing_pmi_cols),
        "ADD_tips_extra": pd.concat([X_base, extra["tips_extra"]], axis=1),
        "ADD_infl_pce_extra": pd.concat([X_base, extra["infl_extra"]], axis=1),
        "ADD_pmi_extra": pd.concat([X_base, extra["pmi_extra"]], axis=1),
        "ADD_all_extra": pd.concat([X_base, extra["tips_extra"], extra["infl_extra"], extra["pmi_extra"]], axis=1),
        "ONLY_tips_replace_cpi": pd.concat([X_base.drop(columns=existing_cpi_cols), extra["tips_extra"]], axis=1),
    }

    ic_rows = []
    px_map = {
        "RSP": (1.0 + rets_all["RSP"].fillna(0.0)).cumprod(),
        "GLD": ds["prices"]["GLD"],
        "TLT": ds["prices"]["TLT"],
        "XLE": _read_tr_px("XLE", grid),
    }

    xle_scores: dict[str, pd.Series] = {}
    for fs_name, X_mat in feature_sets.items():
        for sym in ["RSP", "GLD", "TLT", "XLE"]:
            sc, _ = _build_candidate_signals(sym, rets_all[sym], px_map[sym], cash_ret, X_mat, grid)
            ics = _eval_ic_windows(sc, rets_all[sym], cash_ret)
            ic_rows.append({
                "feature_set": fs_name,
                "n_feats": X_mat.shape[1],
                "asset": sym,
                "IC_all": ics["all"],
                "IC_08_16": ics["08_16"],
                "IC_17_26": ics["17_26"],
                "IC_2022": ics["2022"],
            })
            if sym == "XLE":
                xle_scores[fs_name] = sc

    ic_df = pd.DataFrame(ic_rows)
    # Pivot mean IC across core 3 + XLE for quick comparison
    # Also run Stage 13 backtest swapping ONLY XLE's MacroRidge score
    idx08 = rets_all.loc["2008-01-02":].index
    rf_s = cash_ret.reindex(idx08).fillna(0.0)
    rf_arr = rf_s.to_numpy(dtype=np.float64)
    cpi3_acc = ((X_full["cpi_yoy"].reindex(idx08) > 0.03) & (X_full["cpi_accel_6m"].reindex(idx08) > 0.0)).fillna(False).to_numpy()
    spy_orig = ds["returns"]["SPY"]

    bt_rows = []
    base_ret = None
    for fs_name, sc_xle in xle_scores.items():
        sc_mod = scores_all.copy()
        sc_mod["XLE"] = sc_xle
        res = _eval_gate(fs_name, cpi3_acc, sc_mod, dsv_eff, rets_all, cash_ret, X_full, pe50_all, spy_orig, rf_s, rf_arr, idx08, base_ret, None)
        if base_ret is None:
            base_ret = res["_ret"]
        res.pop("_ret", None)
        res.pop("p_NoM", None)
        bt_rows.append(res)

    return ic_df, pd.DataFrame(bt_rows)


def _run_granger_battery(
    df_ts: pd.DataFrame,
    pairs: list[tuple[str, str, str]],
    lags: list[int],
    lag_unit: str,
) -> pd.DataFrame:
    rows = []
    for src, tgt, label in pairs:
        if src not in df_ts.columns or tgt not in df_ts.columns:
            continue
        x = df_ts[src].to_numpy(dtype=np.float64)
        y = df_ts[tgt].to_numpy(dtype=np.float64)
        best = None
        for L in lags:
            res = granger_f_test(x, y, L)
            sc = single_lag_predictive_corr(x, y, L)
            row = {
                "hypothesis": label,
                "source": src,
                "target": tgt,
                f"lag_{lag_unit}": L,
                "n": int(res["n"]),
                "f_stat": round(res["f_stat"], 3) if np.isfinite(res["f_stat"]) else np.nan,
                "p_value": res["p_value"],
                "delta_r2": round(res["delta_r2"], 4),
                "sum_beta": round(res["sum_beta"], 4),
                "lag_corr": round(sc["corr"], 3) if np.isfinite(sc["corr"]) else np.nan,
                "lag_t": round(sc["t_stat"], 2) if np.isfinite(sc["t_stat"]) else np.nan,
            }
            if best is None or res["p_value"] < best["p_value"]:
                best = row
        if best is not None:
            rows.append(best)
    out = pd.DataFrame(rows)
    if len(out):
        out["fdr_q"] = _bh_fdr(out["p_value"].to_numpy(dtype=np.float64))
        out["p_value"] = out["p_value"].round(6)
        out["fdr_q"] = out["fdr_q"].round(6)
        out = out.sort_values("p_value").reset_index(drop=True)
    return out


def run_exp3_granger(ds: dict[str, Any], extra: dict[str, pd.DataFrame], rets_all: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    X = ds["features"]
    fred = ds["fred"]
    tips = extra["tips_extra"]
    infl = extra["infl_extra"]
    grid = ds["grid"]

    # Build stationary daily frame first, then resample ME and W-FRI
    d = pd.DataFrame(index=grid)
    for asset in ["RSP", "GLD", "TLT", "XLE"]:
        d[f"{asset}_ret"] = rets_all[asset].fillna(0.0)
    d["SPY_ret"] = ds["returns"]["SPY"].fillna(0.0)
    if "TIP" in ds["yf_tr"]:
        d["TIP_ret"] = ds["yf_tr"]["TIP"].pct_change(fill_method=None)
    # Rolling realized correlations (Stage 12 diversification gate target!)
    d["corr_RSP_TLT"] = d["RSP_ret"].rolling(63, min_periods=21).corr(d["TLT_ret"])
    d["corr_RSP_GLD"] = d["RSP_ret"].rolling(63, min_periods=21).corr(d["GLD_ret"])
    d["corr_GLD_TLT"] = d["GLD_ret"].rolling(63, min_periods=21).corr(d["TLT_ret"])
    # Rolling vols / downside vols
    for asset in ["RSP", "GLD", "TLT", "XLE"]:
        dn = np.minimum(d[f"{asset}_ret"], 0.0)
        d[f"{asset}_dvol"] = dn.rolling(21, min_periods=10).std() * math.sqrt(252.0) * math.sqrt(2.0)

    # Monthly (month-end) frame — STRICTLY stationary transformations
    m_eq = {a: (1.0 + d[f"{a}_ret"]).cumprod().resample("ME").last() for a in ["RSP", "SPY", "GLD", "TLT", "XLE"]}
    m = pd.DataFrame(index=m_eq["RSP"].index)
    for a, eq in m_eq.items():
        m[f"{a}_ret"] = eq.pct_change()
        m[f"{a}_vol"] = d[f"{a}_ret"].resample("ME").std() * math.sqrt(252.0)
        if f"{a}_dvol" in d:
            m[f"{a}_dvol"] = d[f"{a}_dvol"].resample("ME").last()
    if "TIP_ret" in d:
        m["TIP_ret"] = (1.0 + d["TIP_ret"].fillna(0.0)).cumprod().resample("ME").last().pct_change()
    for c in ["corr_RSP_TLT", "corr_RSP_GLD", "corr_GLD_TLT"]:
        m[f"{c}_chg"] = d[c].resample("ME").last().diff(1)
        m[f"{c}_lvl"] = d[c].resample("ME").last()

    # TIPS breakevens & real yields (stationary 1m diffs & slope level!)
    m["be5y_chg"] = fred["be5y"].resample("ME").last().diff(1)
    m["be10y_chg"] = fred["be10y"].resample("ME").last().diff(1)
    m["fwd5y5y_chg"] = fred["fwd5y5y"].resample("ME").last().diff(1)
    m["be_slope"] = tips["tips_be_slope_5_10"].resample("ME").last()
    m["be_slope_chg"] = m["be_slope"].diff(1)
    m["real5y_chg"] = fred["real5y"].resample("ME").last().diff(1)
    m["real10y_chg"] = fred["real10y"].resample("ME").last().diff(1)
    m["tip_ief_chg"] = tips["tips_tip_ief_ret_21"].resample("ME").last() if "tips_tip_ief_ret_21" in tips else np.nan
    m["be5y_minus_cpi"] = tips["tips_be5y_minus_cpi"].resample("ME").last()
    m["be10y_minus_core"] = tips["tips_be10y_minus_core"].resample("ME").last()
    # Realized inflation (stationary YoY diffs!)
    m["cpi_yoy_chg"] = X["cpi_yoy"].resample("ME").last().diff(1)
    m["core_yoy_chg"] = X["core_cpi_yoy"].resample("ME").last().diff(1)
    m["pce_yoy_chg"] = infl["infl_pce_yoy"].resample("ME").last().diff(1)
    m["cpi_minus_core"] = infl["infl_cpi_minus_core"].resample("ME").last()
    # PMI & macro drivers
    m["pmi_lvl"] = X["pmi_proxy_comp"].resample("ME").last()
    m["pmi_chg"] = m["pmi_lvl"].diff(1)
    m["philly_chg"] = X["pmi_philly"].resample("ME").last().diff(1)
    m["empire_chg"] = X["pmi_empire"].resample("ME").last().diff(1)
    m["cfnai_lvl"] = X["cfnai_ma3m"].resample("ME").last()
    m["oil_chg"] = X["oil_ret_63"].resample("ME").last()
    m["m2_yoy"] = X["m2_yoy"].resample("ME").last()
    m["cu_au_chg"] = X["cu_au_ret_63"].resample("ME").last() if "cu_au_ret_63" in X else np.nan
    m["dxy_chg"] = X["dxy_ret_63"].resample("ME").last()
    m["icsa_yoy"] = X["icsa_yoy"].resample("ME").last()
    m["y10y_chg"] = fred["y10y"].resample("ME").last().diff(1)
    m["eps_yoy"] = X["earn_eps_yoy"].resample("ME").last() if "earn_eps_yoy" in X else np.nan
    m["hy_oas_chg"] = fred["hy_oas"].resample("ME").last().diff(1)

    m_pairs = [
        # 1. TIPS breakevens -> Realized inflation & Macro
        ("be5y_chg", "cpi_yoy_chg", "BE5Y chg -> CPI YoY chg"),
        ("be10y_chg", "cpi_yoy_chg", "BE10Y chg -> CPI YoY chg"),
        ("be_slope", "cpi_yoy_chg", "BE 5s10s slope -> CPI YoY chg"),
        ("tip_ief_chg", "cpi_yoy_chg", "TIP/IEF -> CPI YoY chg"),
        ("be5y_chg", "core_yoy_chg", "BE5Y chg -> Core CPI chg"),
        ("be10y_chg", "core_yoy_chg", "BE10Y chg -> Core CPI chg"),
        ("be5y_minus_cpi", "cpi_yoy_chg", "BE5Y-CPI gap -> CPI YoY chg"),
        ("be5y_chg", "pce_yoy_chg", "BE5Y chg -> PCE YoY chg"),
        ("be10y_chg", "pce_yoy_chg", "BE10Y chg -> PCE YoY chg"),
        ("fwd5y5y_chg", "core_yoy_chg", "5Y5Y chg -> Core CPI chg"),
        ("be5y_chg", "pmi_lvl", "BE5Y chg -> PMI"),
        ("be10y_chg", "pmi_lvl", "BE10Y chg -> PMI"),
        ("be_slope", "pmi_lvl", "BE 5s10s slope -> PMI"),
        ("be5y_chg", "eps_yoy", "BE5Y chg -> Earnings YoY"),
        ("be10y_chg", "y10y_chg", "BE10Y chg -> 10Y Yield chg"),
        ("be5y_chg", "hy_oas_chg", "BE5Y chg -> HY OAS chg"),
        ("be5y_chg", "real10y_chg", "BE5Y chg -> Real 10Y chg"),
        # 2. Macro / Commodity -> TIPS & Inflation
        ("oil_chg", "be5y_chg", "Oil -> BE5Y chg"),
        ("oil_chg", "be10y_chg", "Oil -> BE10Y chg"),
        ("oil_chg", "core_yoy_chg", "Oil -> Core CPI chg"),
        ("oil_chg", "pce_yoy_chg", "Oil -> PCE chg"),
        ("m2_yoy", "be5y_chg", "M2 YoY -> BE5Y chg"),
        ("m2_yoy", "core_yoy_chg", "M2 YoY -> Core CPI chg"),
        ("cu_au_chg", "be5y_chg", "Copper/Gold -> BE5Y chg"),
        ("cu_au_chg", "cpi_yoy_chg", "Copper/Gold -> CPI chg"),
        ("pmi_lvl", "be5y_chg", "PMI -> BE5Y chg"),
        ("pmi_lvl", "core_yoy_chg", "PMI -> Core CPI chg"),
        ("cpi_yoy_chg", "core_yoy_chg", "CPI chg -> Core CPI chg"),
        ("core_yoy_chg", "pce_yoy_chg", "Core CPI chg -> PCE chg"),
        ("cpi_minus_core", "core_yoy_chg", "CPI-Core wedge -> Core CPI chg"),
        # 3. TIPS / Inflation / PMI -> Asset RETURNS
        ("be5y_chg", "RSP_ret", "BE5Y chg -> RSP ret"),
        ("be5y_chg", "SPY_ret", "BE5Y chg -> SPY ret"),
        ("be5y_chg", "GLD_ret", "BE5Y chg -> GLD ret"),
        ("be5y_chg", "TLT_ret", "BE5Y chg -> TLT ret"),
        ("be5y_chg", "XLE_ret", "BE5Y chg -> XLE ret"),
        ("be10y_chg", "RSP_ret", "BE10Y chg -> RSP ret"),
        ("be10y_chg", "GLD_ret", "BE10Y chg -> GLD ret"),
        ("be10y_chg", "TLT_ret", "BE10Y chg -> TLT ret"),
        ("be10y_chg", "XLE_ret", "BE10Y chg -> XLE ret"),
        ("fwd5y5y_chg", "TLT_ret", "5Y5Y chg -> TLT ret"),
        ("fwd5y5y_chg", "GLD_ret", "5Y5Y chg -> GLD ret"),
        ("be_slope", "RSP_ret", "BE 5s10s slope -> RSP ret"),
        ("be_slope", "GLD_ret", "BE 5s10s slope -> GLD ret"),
        ("be_slope", "TLT_ret", "BE 5s10s slope -> TLT ret"),
        ("be_slope", "XLE_ret", "BE 5s10s slope -> XLE ret"),
        ("tip_ief_chg", "GLD_ret", "TIP/IEF -> GLD ret"),
        ("tip_ief_chg", "TLT_ret", "TIP/IEF -> TLT ret"),
        ("tip_ief_chg", "XLE_ret", "TIP/IEF -> XLE ret"),
        ("tip_ief_chg", "RSP_ret", "TIP/IEF -> RSP ret"),
        ("be5y_minus_cpi", "GLD_ret", "BE5Y-CPI -> GLD ret"),
        ("be5y_minus_cpi", "TLT_ret", "BE5Y-CPI -> TLT ret"),
        ("cpi_yoy_chg", "GLD_ret", "CPI chg -> GLD ret"),
        ("cpi_yoy_chg", "TLT_ret", "CPI chg -> TLT ret"),
        ("cpi_yoy_chg", "XLE_ret", "CPI chg -> XLE ret"),
        ("core_yoy_chg", "RSP_ret", "Core CPI chg -> RSP ret"),
        ("core_yoy_chg", "TLT_ret", "Core CPI chg -> TLT ret"),
        ("core_yoy_chg", "GLD_ret", "Core CPI chg -> GLD ret"),
        ("pce_yoy_chg", "TLT_ret", "PCE chg -> TLT ret"),
        ("pce_yoy_chg", "GLD_ret", "PCE chg -> GLD ret"),
        ("pmi_chg", "RSP_ret", "PMI chg -> RSP ret"),
        ("pmi_chg", "TLT_ret", "PMI chg -> TLT ret"),
        ("pmi_chg", "XLE_ret", "PMI chg -> XLE ret"),
        ("philly_chg", "RSP_ret", "Philly Fed chg -> RSP ret"),
        # 4. TIPS / Inflation / PMI -> Asset VOL / DVOL
        ("be5y_chg", "RSP_vol", "BE5Y chg -> RSP vol"),
        ("be5y_chg", "TLT_vol", "BE5Y chg -> TLT vol"),
        ("be5y_chg", "GLD_vol", "BE5Y chg -> GLD vol"),
        ("be5y_chg", "XLE_vol", "BE5Y chg -> XLE vol"),
        ("be_slope", "RSP_vol", "BE 5s10s slope -> RSP vol"),
        ("be_slope", "TLT_vol", "BE 5s10s slope -> TLT vol"),
        ("be_slope", "GLD_vol", "BE 5s10s slope -> GLD vol"),
        ("core_yoy_chg", "TLT_vol", "Core CPI chg -> TLT vol"),
        ("core_yoy_chg", "RSP_vol", "Core CPI chg -> RSP vol"),
        ("cpi_yoy_chg", "TLT_vol", "CPI chg -> TLT vol"),
        ("pmi_lvl", "RSP_vol", "PMI -> RSP vol"),
        ("pmi_lvl", "XLE_vol", "PMI -> XLE vol"),
        # 5. Stage-12 Gate Targets: Stock-Bond & Stock-Gold Correlations!
        ("be5y_chg", "corr_RSP_TLT_lvl", "BE5Y chg -> corr(RSP,TLT)"),
        ("be10y_chg", "corr_RSP_TLT_lvl", "BE10Y chg -> corr(RSP,TLT)"),
        ("be_slope", "corr_RSP_TLT_lvl", "BE 5s10s -> corr(RSP,TLT)"),
        ("cpi_yoy_chg", "corr_RSP_TLT_lvl", "CPI chg -> corr(RSP,TLT)"),
        ("core_yoy_chg", "corr_RSP_TLT_lvl", "Core CPI chg -> corr(RSP,TLT)"),
        ("pce_yoy_chg", "corr_RSP_TLT_lvl", "PCE chg -> corr(RSP,TLT)"),
        ("pmi_lvl", "corr_RSP_TLT_lvl", "PMI -> corr(RSP,TLT)"),
        ("be5y_chg", "corr_RSP_GLD_lvl", "BE5Y chg -> corr(RSP,GLD)"),
        ("be10y_chg", "corr_RSP_GLD_lvl", "BE10Y chg -> corr(RSP,GLD)"),
        ("be_slope", "corr_RSP_GLD_lvl", "BE 5s10s -> corr(RSP,GLD)"),
        ("cpi_yoy_chg", "corr_RSP_GLD_lvl", "CPI chg -> corr(RSP,GLD)"),
        ("core_yoy_chg", "corr_RSP_GLD_lvl", "Core CPI chg -> corr(RSP,GLD)"),
        ("real10y_chg", "corr_RSP_GLD_lvl", "Real 10Y -> corr(RSP,GLD)"),
        ("real10y_chg", "corr_RSP_TLT_lvl", "Real 10Y -> corr(RSP,TLT)"),
        ("tip_ief_chg", "corr_RSP_TLT_lvl", "TIP/IEF -> corr(RSP,TLT)"),
        ("tip_ief_chg", "corr_RSP_GLD_lvl", "TIP/IEF -> corr(RSP,GLD)"),
    ]
    g_monthly = _run_granger_battery(m, m_pairs, [1, 3, 6, 9, 12], "m")

    # Weekly (W-FRI) high-frequency TIPS breakeven Granger battery (daily market-implied!)
    w = pd.DataFrame(index=d.resample("W-FRI").last().index)
    for a in ["RSP", "GLD", "TLT", "XLE"]:
        eq = (1.0 + d[f"{a}_ret"]).cumprod().resample("W-FRI").last()
        w[f"{a}_ret"] = eq.pct_change()
        w[f"{a}_dvol"] = d[f"{a}_dvol"].resample("W-FRI").last()
    w["be5y_chg"] = fred["be5y"].resample("W-FRI").last().diff(1)
    w["be10y_chg"] = fred["be10y"].resample("W-FRI").last().diff(1)
    w["fwd5y5y_chg"] = fred["fwd5y5y"].resample("W-FRI").last().diff(1)
    w["be_slope"] = tips["tips_be_slope_5_10"].resample("W-FRI").last()
    w["be_slope_chg"] = w["be_slope"].diff(1)
    w["real10y_chg"] = fred["real10y"].resample("W-FRI").last().diff(1)
    w["real5y_chg"] = fred["real5y"].resample("W-FRI").last().diff(1)
    if "TIP" in ds["yf_tr"] and "IEF" in ds["yf_tr"]:
        tip_ief = ds["yf_tr"]["TIP"] / ds["yf_tr"]["IEF"].replace(0.0, np.nan)
        w["tip_ief_ret"] = tip_ief.resample("W-FRI").last().pct_change()
    w["corr_RSP_TLT"] = d["corr_RSP_TLT"].resample("W-FRI").last()
    w["corr_RSP_GLD"] = d["corr_RSP_GLD"].resample("W-FRI").last()

    w_pairs = [
        ("be5y_chg", "RSP_ret", "W BE5Y chg -> RSP ret"),
        ("be5y_chg", "GLD_ret", "W BE5Y chg -> GLD ret"),
        ("be5y_chg", "TLT_ret", "W BE5Y chg -> TLT ret"),
        ("be5y_chg", "XLE_ret", "W BE5Y chg -> XLE ret"),
        ("be10y_chg", "RSP_ret", "W BE10Y chg -> RSP ret"),
        ("be10y_chg", "GLD_ret", "W BE10Y chg -> GLD ret"),
        ("be10y_chg", "TLT_ret", "W BE10Y chg -> TLT ret"),
        ("be10y_chg", "XLE_ret", "W BE10Y chg -> XLE ret"),
        ("be_slope", "RSP_ret", "W BE 5s10s -> RSP ret"),
        ("be_slope", "GLD_ret", "W BE 5s10s -> GLD ret"),
        ("be_slope", "TLT_ret", "W BE 5s10s -> TLT ret"),
        ("be_slope", "XLE_ret", "W BE 5s10s -> XLE ret"),
        ("tip_ief_ret", "RSP_ret", "W TIP/IEF -> RSP ret"),
        ("tip_ief_ret", "GLD_ret", "W TIP/IEF -> GLD ret"),
        ("tip_ief_ret", "TLT_ret", "W TIP/IEF -> TLT ret"),
        ("tip_ief_ret", "XLE_ret", "W TIP/IEF -> XLE ret"),
        ("be5y_chg", "RSP_dvol", "W BE5Y chg -> RSP dvol"),
        ("be5y_chg", "TLT_dvol", "W BE5Y chg -> TLT dvol"),
        ("be5y_chg", "GLD_dvol", "W BE5Y chg -> GLD dvol"),
        ("be5y_chg", "XLE_dvol", "W BE5Y chg -> XLE dvol"),
        ("be10y_chg", "RSP_dvol", "W BE10Y chg -> RSP dvol"),
        ("be10y_chg", "TLT_dvol", "W BE10Y chg -> TLT dvol"),
        ("be_slope", "RSP_dvol", "W BE 5s10s -> RSP dvol"),
        ("be_slope", "TLT_dvol", "W BE 5s10s -> TLT dvol"),
        ("real10y_chg", "RSP_dvol", "W Real10Y -> RSP dvol"),
        ("real10y_chg", "TLT_dvol", "W Real10Y -> TLT dvol"),
        ("real10y_chg", "GLD_dvol", "W Real10Y -> GLD dvol"),
        ("be5y_chg", "corr_RSP_TLT", "W BE5Y chg -> corr(RSP,TLT)"),
        ("be10y_chg", "corr_RSP_TLT", "W BE10Y chg -> corr(RSP,TLT)"),
        ("be_slope", "corr_RSP_TLT", "W BE 5s10s -> corr(RSP,TLT)"),
        ("tip_ief_ret", "corr_RSP_TLT", "W TIP/IEF -> corr(RSP,TLT)"),
        ("be5y_chg", "corr_RSP_GLD", "W BE5Y chg -> corr(RSP,GLD)"),
        ("be10y_chg", "corr_RSP_GLD", "W BE10Y chg -> corr(RSP,GLD)"),
        ("real10y_chg", "corr_RSP_GLD", "W Real10Y -> corr(RSP,GLD)"),
        ("real10y_chg", "corr_RSP_TLT", "W Real10Y -> corr(RSP,TLT)"),
    ]
    g_weekly = _run_granger_battery(w, w_pairs, [1, 2, 4, 8, 13], "w")
    return g_monthly, g_weekly


def main() -> int:
    t0 = time.time()
    ds = pd.read_pickle(DATA_DIR / "feature_dataset.pkl")
    s6 = pd.read_pickle(DATA_DIR / "stage6_outputs.pkl")
    rets, cash_ret, X_full = ds["returns"], ds["cash_ret"], ds["features"]
    grid = rets.index

    macro_blocks = ["macro_pmi_earn", "rates_liq_credit", "commodities_fx", "vol_contango", "granger"]
    macro_cols = list(dict.fromkeys([c for bk in macro_blocks for c in ds["blocks"][bk].columns if c in X_full.columns]))
    X_macro = X_full[macro_cols].apply(pd.to_numeric, errors="coerce")

    core = ["RSP", "GLD", "TLT"]
    cols = core + ["XLE"]
    rets_all = pd.DataFrame({
        "RSP": _read_tr_ret("RSP", grid),
        "GLD": rets["GLD"],
        "TLT": rets["TLT"],
        "XLE": _read_tr_ret("XLE", grid),
    }, index=grid)
    xle_px = _read_tr_px("XLE", grid)
    pe50_all = pd.DataFrame({
        "RSP": rolling_price_perm_entropy((1.0 + rets_all["RSP"].fillna(0.0)).cumprod(), 50, 3),
        "GLD": rolling_price_perm_entropy(ds["prices"]["GLD"], 50, 3),
        "TLT": rolling_price_perm_entropy(ds["prices"]["TLT"], 50, 3),
        "XLE": rolling_price_perm_entropy(xle_px, 50, 3),
    }, index=grid)

    scores_all = s6["preds"]["Blend_Champ+MoESoft"].rename(columns={"SPY": "RSP"}).reindex(grid).copy()
    scores_all["XLE"], _ = _build_candidate_signals("XLE", rets_all["XLE"], xle_px, cash_ret, X_macro, grid)

    # Exact Stage 13 DSV floor: Floor_Max21_63_0.75
    dsv_base = s6["ssm_dsv"].rename(columns={"SPY": "RSP"}).reindex(grid).copy()
    dn_xle = np.minimum(rets_all["XLE"].fillna(0.0) - cash_ret.fillna(0.0), 0.0)
    dsv_base["XLE"] = (dn_xle.ewm(span=63, min_periods=21).std() * math.sqrt(252.0) * math.sqrt(2.0)).clip(lower=0.035)
    rdsv_21 = pd.DataFrame(index=grid)
    rdsv_63 = pd.DataFrame(index=grid)
    for s in cols:
        dn = np.minimum(rets_all[s].fillna(0.0) - cash_ret.fillna(0.0), 0.0)
        rdsv_21[s] = (dn.ewm(span=21, min_periods=10).std() * math.sqrt(252.0) * math.sqrt(2.0)).clip(lower=0.035)
        rdsv_63[s] = (dn.ewm(span=63, min_periods=21).std() * math.sqrt(252.0) * math.sqrt(2.0)).clip(lower=0.035)
    dsv_eff = np.maximum(dsv_base, 0.75 * np.maximum(rdsv_21, rdsv_63))

    extra = _build_enriched_inflation_features(ds)
    nowcast_df = _build_causal_inflation_nowcast(ds, extra)

    # EXP 1: Allocation Gates
    print("\n[EXP 1] Running Stage 13 TIPS / Inflation / PMI Gate Shootout...")
    df_gates = run_exp1_gates(ds, extra, scores_all, dsv_eff, rets_all, cash_ret, pe50_all, nowcast_df)
    df_gates.to_csv(RES_DIR / "stage14_tips_inflation_gates.csv", index=False)
    print(f"\n=== EXP 1: Top 25 Gates (out of {len(df_gates)}) ===")
    print(df_gates.head(25).to_string(index=False))
    print("\n=== EXP 1: Bottom 10 Gates ===")
    print(df_gates.tail(10).to_string(index=False))

    # Print key baselines & specific comparison rows if not in top 25
    key_tags = ["BASE_S13", "CTRL_", "CORE_gt3.0", "PCE_gt2.5", "TIPS_BE5Y_gt2.5", "TIPS_BE10Y_gt2.5", "TIPS_Slope_5s10s_Inv", "NOWCAST_"]
    sub = df_gates[df_gates["gate"].apply(lambda g: any(t in g for t in key_tags))]
    print("\n=== EXP 1: Key Reference Rows ===")
    print(sub.to_string(index=False))

    # EXP 2: Feature Ablation & Expansion
    print("\n[EXP 2] Running MacroRidge Feature Ablation & Expansion (RSP/GLD/TLT/XLE)...")
    ic_df, bt_df = run_exp2_signal_ablation(ds, extra, rets_all, cash_ret, scores_all, dsv_eff, pe50_all)
    ic_df.to_csv(RES_DIR / "stage14_feature_ic_ablation.csv", index=False)
    bt_df.to_csv(RES_DIR / "stage14_xle_feature_bt.csv", index=False)
    piv = ic_df.pivot(index="feature_set", columns="asset", values="IC_all")
    piv["CORE_avg"] = piv[["RSP", "GLD", "TLT"]].mean(axis=1).round(4)
    piv["ALL_avg"] = piv[["RSP", "GLD", "TLT", "XLE"]].mean(axis=1).round(4)
    piv_0816 = ic_df.pivot(index="feature_set", columns="asset", values="IC_08_16").mean(axis=1).round(4)
    piv_1726 = ic_df.pivot(index="feature_set", columns="asset", values="IC_17_26").mean(axis=1).round(4)
    piv["avg_08_16"] = piv_0816
    piv["avg_17_26"] = piv_1726
    print("\n=== EXP 2A: OOS Rank IC (2008-2026) MacroRidge(alpha=200) ===")
    print(piv.sort_values("ALL_avg", ascending=False).to_string())
    print("\n=== EXP 2B: Stage 13 Backtest (Swapping XLE MacroRidge Features Only) ===")
    print(bt_df.sort_values("SRt", ascending=False).to_string(index=False))

    # EXP 3: Granger Discovery
    print("\n[EXP 3] Running Inflation / TIPS / PMI Granger Causality Discovery (BH-FDR)...")
    g_monthly, g_weekly = run_exp3_granger(ds, extra, rets_all)
    g_monthly.to_csv(RES_DIR / "stage14_granger_monthly.csv", index=False)
    g_weekly.to_csv(RES_DIR / "stage14_granger_weekly.csv", index=False)
    print(f"\n=== EXP 3A: Monthly Granger Top 25 (BH-FDR across {len(g_monthly)} pairs) ===")
    print(g_monthly.head(25).to_string(index=False))
    print(f"\n=== EXP 3B: Weekly TIPS Granger Top 20 (BH-FDR across {len(g_weekly)} pairs) ===")
    print(g_weekly.head(20).to_string(index=False))

    print(f"\nDone in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
