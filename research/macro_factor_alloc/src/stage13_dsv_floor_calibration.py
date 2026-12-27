"""Stage 13: Test Realized/Online/Implied DSV Floors & Calibration on Stage 12 Champion.

Triggered by the live Drift Monitor catching GLD DSV calibration = 1.83x (overall 1.39x Watch).
Tests strictly causal, zero-asset-hacked fixes for under-predicted downside semivolatility:
1. Realized downside-vol floors: max(pred_dsv, f * realized_dsv_{21,63,max})
2. Online matured trailing calibration scalar: pred_dsv * clip(mean(real/pred), lo, hi)
3. Simple blends with realized downside vol + pure realized DSV ablation
4. Forward-looking implied-vol floor (VIX for RSP, GVZ for GLD, MOVE*dur proxy or 1.0x for TLT, OVX for XLE)
Evaluates:
- Full 2008-26 Sortino, Sharpe, CAGR, MaxDD, Worst1d, Worst5d, CVaR99, Turnover
- Split stability: 2008-16, 2017-26, 2015-26, STRICT ex-2026
- Calibration accuracy: 2008-26 & 2026-only realized/pred DSV ratio (all core + GLD!)
- Block bootstrap p-value vs exact live Stage 12 baseline.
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
from stage9_dd_brake_release import _block_bootstrap_diff
from stage10_stagflation_sleeves import _build_candidate_signals, _read_tr_px
from stage12_single_vs_top2_gate import simulate_gated_top2

ROOT = SRC_DIR.parents[0]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"


def _read_iv_series(fname: str, grid: pd.DatetimeIndex) -> pd.Series:
    p = DATA_DIR / "yf" / fname
    if not p.exists():
        return pd.Series(np.nan, index=grid)
    df = pd.read_csv(p, index_col=0, parse_dates=True)
    return pd.to_numeric(df["Close"], errors="coerce").reindex(grid).ffill() / 100.0


def _calib_stats(dsv_df: pd.DataFrame, rets_all: pd.DataFrame, cash_ret: pd.Series, idx: pd.DatetimeIndex) -> dict[str, float]:
    out = {}
    core_all, core_26 = [], []
    for sym in ["RSP", "GLD", "TLT"]:
        ex_r = rets_all[sym].fillna(0.0) - cash_ret.fillna(0.0)
        dn_r = np.minimum(ex_r, 0.0)
        real_21 = dn_r.rolling(21).std() * math.sqrt(252.0) * math.sqrt(2.0)
        pred_lag = dsv_df[sym].reindex(rets_all.index).shift(21).clip(lower=0.035)
        ratio = (real_21 / pred_lag).replace([np.inf, -np.inf], np.nan).reindex(idx)
        m_all = float(ratio.dropna().mean())
        m_26 = float(ratio.loc["2026-01-01":].dropna().mean())
        core_all.append(m_all)
        core_26.append(m_26)
        if sym == "GLD":
            out["gld_r_all"] = round(m_all, 2)
            out["gld_r_26"] = round(m_26, 2)
    out["core_r_all"] = round(float(np.mean(core_all)), 2)
    out["core_r_26"] = round(float(np.mean(core_26)), 2)
    return out


def _ex26_sortino(eq: pd.Series, rf: pd.Series) -> float:
    r = eq.pct_change().fillna(0.0)
    m = r.index.year != 2026
    ex = (r[m] - rf.reindex(r.index).fillna(0.0)[m]).to_numpy(dtype=np.float64)
    mu = float(np.mean(ex)) * 252.0
    dn = np.minimum(ex, 0.0)
    dd = math.sqrt(float(np.mean(dn * dn))) * math.sqrt(252.0)
    return round(mu / max(dd, 1e-6), 3)


def main() -> int:
    t0 = time.time()
    ds = pd.read_pickle(DATA_DIR / "feature_dataset.pkl")
    s6 = pd.read_pickle(DATA_DIR / "stage6_outputs.pkl")
    rets, cash_ret, X_full = ds["returns"], ds["cash_ret"], ds["features"]
    grid = rets.index
    idx08 = rets.loc["2008-01-02":].index
    rf_s = cash_ret.reindex(idx08).fillna(0.0)
    rf_arr = rf_s.to_numpy(dtype=np.float64)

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

    dsv_base = s6["ssm_dsv"].rename(columns={"SPY": "RSP"}).reindex(grid).copy()
    dn_xle = np.minimum(rets_all["XLE"].fillna(0.0) - cash_ret.fillna(0.0), 0.0)
    dsv_base["XLE"] = (dn_xle.ewm(span=63, min_periods=21).std() * math.sqrt(252.0) * math.sqrt(2.0)).clip(lower=0.035)

    # Causal realized downside semivolatility
    rdsv_21 = pd.DataFrame(index=grid)
    rdsv_63 = pd.DataFrame(index=grid)
    rdsv_126 = pd.DataFrame(index=grid)
    rdsv_max = pd.DataFrame(index=grid)
    for s in cols:
        dn = np.minimum(rets_all[s].fillna(0.0) - cash_ret.fillna(0.0), 0.0)
        rdsv_21[s] = (dn.ewm(span=21, min_periods=10).std() * math.sqrt(252.0) * math.sqrt(2.0)).clip(lower=0.035)
        rdsv_63[s] = (dn.ewm(span=63, min_periods=21).std() * math.sqrt(252.0) * math.sqrt(2.0)).clip(lower=0.035)
        rdsv_126[s] = (dn.ewm(span=126, min_periods=42).std() * math.sqrt(252.0) * math.sqrt(2.0)).clip(lower=0.035)
        rdsv_max[s] = np.maximum(rdsv_21[s], rdsv_63[s])

    # Online matured trailing calibration scalar (strictly causal: uses ratio lagged >= 21d!)
    def _make_online_calib(lo: float, hi: float, win: int = 252) -> pd.DataFrame:
        out = dsv_base.copy()
        for s in cols:
            dn = np.minimum(rets_all[s].fillna(0.0) - cash_ret.fillna(0.0), 0.0)
            real_21 = dn.rolling(21).std() * math.sqrt(252.0) * math.sqrt(2.0)
            pred_lag = dsv_base[s].shift(21).clip(lower=0.035)
            ratio = (real_21 / pred_lag).replace([np.inf, -np.inf], np.nan)
            # At time t, ratio[t] already uses returns <= t and pred[t-21] — strictly causal!
            k = ratio.rolling(win, min_periods=63).mean().clip(lower=lo, upper=hi).fillna(1.0)
            out[s] = (dsv_base[s] * k).clip(lower=0.035)
        return out

    # Implied-vol proxy floor (VIX for RSP, GVZ for GLD, OVX*0.7 for XLE, 0 for TLT)
    iv_map = pd.DataFrame({
        "RSP": _read_iv_series("px__VIX.csv", grid),
        "GLD": _read_iv_series("px__GVZ.csv", grid),
        "TLT": 0.0,
        "XLE": _read_iv_series("px__OVX.csv", grid) * 0.70,
    }, index=grid).fillna(0.0)

    # Exact Stage 12 CPI3Acc gate mask
    cpi_yoy = X_full["cpi_yoy"].reindex(idx08)
    cpi_acc = X_full["cpi_accel_6m"].reindex(idx08)
    cpi3_acc = ((cpi_yoy > 0.03) & (cpi_acc > 0.0)).fillna(False).to_numpy()

    candidates: list[tuple[str, pd.DataFrame]] = [
        ("BASE_S12_Raw_DSV", dsv_base),
        # Realized downside-vol floors
        ("Floor_EW21_0.60", np.maximum(dsv_base, 0.60 * rdsv_21)),
        ("Floor_EW21_0.75", np.maximum(dsv_base, 0.75 * rdsv_21)),
        ("Floor_EW21_0.85", np.maximum(dsv_base, 0.85 * rdsv_21)),
        ("Floor_EW21_1.00", np.maximum(dsv_base, 1.00 * rdsv_21)),
        ("Floor_EW63_0.60", np.maximum(dsv_base, 0.60 * rdsv_63)),
        ("Floor_EW63_0.75", np.maximum(dsv_base, 0.75 * rdsv_63)),
        ("Floor_EW63_0.85", np.maximum(dsv_base, 0.85 * rdsv_63)),
        ("Floor_EW63_1.00", np.maximum(dsv_base, 1.00 * rdsv_63)),
        ("Floor_Max21_63_0.75", np.maximum(dsv_base, 0.75 * rdsv_max)),
        ("Floor_Max21_63_0.85", np.maximum(dsv_base, 0.85 * rdsv_max)),
        ("Floor_Max21_63_1.00", np.maximum(dsv_base, 1.00 * rdsv_max)),
        # Online trailing calibration scalar
        ("Calib_1Sided_126d", _make_online_calib(1.00, 2.00, 126)),
        ("Calib_1Sided_252d", _make_online_calib(1.00, 2.00, 252)),
        ("Calib_2Sided_252d", _make_online_calib(0.75, 2.00, 252)),
        ("Calib_1Sided_63d", _make_online_calib(1.00, 2.00, 63)),
        # Simple blends & pure realized ablation
        ("Blend_70_30_EW63", 0.70 * dsv_base + 0.30 * rdsv_63),
        ("Blend_50_50_EW63", 0.50 * dsv_base + 0.50 * rdsv_63),
        ("Blend_50_50_EW21", 0.50 * dsv_base + 0.50 * rdsv_21),
        ("Pure_Real_EW21", rdsv_21),
        ("Pure_Real_EW63", rdsv_63),
        ("Pure_Real_EW126", rdsv_126),
        # Implied-vol floor (GVZ/VIX/OVX)
        ("IV_Floor_0.50", np.maximum(dsv_base, 0.50 * iv_map)),
        ("IV_Floor_0.65", np.maximum(dsv_base, 0.65 * iv_map)),
        ("IV_Floor_0.80", np.maximum(dsv_base, 0.80 * iv_map)),
        ("IV_Floor_1.00", np.maximum(dsv_base, 1.00 * iv_map)),
        # Combined online calib + EW21 floor
        ("Calib252+FloorEW21_0.75", np.maximum(_make_online_calib(1.00, 2.00, 252), 0.75 * rdsv_21)),
    ]

    # Also print baseline GLD & core DSV readings on 2026-01-29 (right before the -15.46% GLD crash!)
    print("=== Pre-crash 2026-01-29 GLD DSV Diagnostics ===")
    dt_pre = pd.Timestamp("2026-01-29")
    print(f"  pred_dsv (Mamba-Lite): {dsv_base.loc[dt_pre, 'GLD']*100:.1f}%")
    print(f"  realized rdsv_21:      {rdsv_21.loc[dt_pre, 'GLD']*100:.1f}%")
    print(f"  realized rdsv_63:      {rdsv_63.loc[dt_pre, 'GLD']*100:.1f}%")
    print(f"  implied GVZ:           {iv_map.loc[dt_pre, 'GLD']*100:.1f}%")
    print(f"  online calib k(252d):  {_make_online_calib(1.0, 2.0, 252).loc[dt_pre, 'GLD']/dsv_base.loc[dt_pre, 'GLD']:.2f}x")
    print(f"  online calib k(126d):  {_make_online_calib(1.0, 2.0, 126).loc[dt_pre, 'GLD']/dsv_base.loc[dt_pre, 'GLD']:.2f}x")

    rows = []
    base_ret = None
    for name, dsv_df in candidates:
        rb = simulate_gated_top2(
            scores_all, dsv_df, rets_all, cash_ret, X_full, pe50_all, rets["SPY"],
            core_cols=core, extra_cols=["XLE"],
            pair_corr_thr=0.10, pair_corr_win=126, gate_single_mask=cpi3_acc,
            score_power=2.0, use_div_boost=True,
        )
        m = rb["metrics"]
        w = rb["weights_df"]
        r = rb["daily_net"]
        if base_ret is None:
            base_ret = r
            pv = 1.0
        else:
            _, pv, _, _ = _block_bootstrap_diff(r, base_ret, rf_arr, B=2000, block=21, seed=42)
        m0816 = run_custom_backtest(w.loc["2008":"2016"], rets_all[cols], cash_ret, rets["SPY"], 5.0, 100.0)["metrics"]
        m1726 = run_custom_backtest(w.loc["2017":"2026"], rets_all[cols], cash_ret, rets["SPY"], 5.0, 100.0)["metrics"]
        m1526 = run_custom_backtest(w.loc["2015":"2026"], rets_all[cols], cash_ret, rets["SPY"], 5.0, 100.0)["metrics"]
        ex26 = _ex26_sortino(rb["equity"], rf_s)
        cs = _calib_stats(dsv_df, rets_all, cash_ret, idx08)
        rows.append({
            "variant": name,
            "SRt": m["sortino"],
            "p": round(pv, 3),
            "Shp": m["sharpe"],
            "CAGR": round(m["cagr"] * 100, 2),
            "MaxDD": round(m["max_dd"] * 100, 2),
            "W1d": round(float(np.min(r) * 100), 2),
            "S_08_16": m0816["sortino"],
            "S_17_26": m1726["sortino"],
            "S_15_26": m1526["sortino"],
            "S_ex26": ex26,
            "Turn": m["ann_turnover"],
            "R2022": rb["ret_2022"],
            "R2026": rb["ret_2026"],
            "cR_all": cs["core_r_all"],
            "gR_all": cs["gld_r_all"],
            "cR_26": cs["core_r_26"],
            "gR_26": cs["gld_r_26"],
        })

    df = pd.DataFrame(rows).sort_values("SRt", ascending=False)
    out_csv = RES_DIR / "stage13_dsv_floor_calibration.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n=== Stage 13 DSV Floor & Calibration Shootout ({time.time()-t0:.1f}s) ===")
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
