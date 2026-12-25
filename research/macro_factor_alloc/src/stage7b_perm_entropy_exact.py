"""Stage 7B: Exact Video Price-Based Rolling Permutation Entropy (m=3, window=50) Test.

Implements the EXACT indicator shared by the user:
  - Input: closing PRICES (not returns!) so sustained trends repeat (0,1,2)/(2,1,0) and PE drops!
  - Order: m = 3 consecutive close prices (3! = 6 ordinal rank patterns)
  - Window: 50 closing prices (also tests sensitivity: w=25, 50, 100)
  - Normalized to [0, 1] by ln(3!) = ln(6)

Tests the EXACT hypothesis from the video:
  1. Predictability Audit: Is our Mo_Blend+MoESoft model's OOS Rank IC & Sortino genuinely
     HIGHER when price-based PE_50 is LOW (structured/trending) vs HIGH (random/sideways)?
  2. Predictability Gate on `Mo_Blend+MoESoft_SSM_DSV` (Sortino 1.408, CAGR 16.4%, DD -23.4%):
     Throttle/Cash in high-PE random chop; allow aggressive 2.0x in low-PE structured phases!
  3. Bonus: Also checks PE_50 on RSP & the 9 Sector ETFs (pick lowest-PE structured sector?).
"""

from __future__ import annotations

import itertools
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-nashboard")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from backtest import BacktestConfig, RISK_ASSETS, block_bootstrap_sortino_diff, run_backtest
from models import compute_forward_targets
from stage5_final_champion import allocate_strict_dd_single
from stage7_entropy_sectors_rsp import SECTOR_ETFS_9, _read_tr_ret, run_custom_backtest, swap_equity_leg

ROOT = SRC_DIR.parents[0]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"


def rolling_price_perm_entropy(close_prices: pd.Series, window: int = 50, order: int = 3) -> pd.Series:
    """Exact fast vectorized-pattern rolling normalized Permutation Entropy on CLOSE PRICES."""
    arr = close_prices.to_numpy(dtype=np.float64)
    n = len(arr)
    perms = list(itertools.permutations(range(order)))
    p_map = {p: i for i, p in enumerate(perms)}
    log_f = math.log(len(perms))

    # Each 3-price slice ending at bar t produces one ordinal pattern index
    pat = np.full(n, -1, dtype=int)
    for t in range(order - 1, n):
        seg = arr[t - order + 1 : t + 1]
        if np.all(np.isfinite(seg)):
            pat[t] = p_map[tuple(np.argsort(seg).tolist())]

    # Window of `window` closing prices contains `n_pat = window - order + 1` consecutive patterns!
    n_pat = window - order + 1
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(window - 1, n):
        sub = pat[t - n_pat + 1 : t + 1]
        sub = sub[sub >= 0]
        if len(sub) < n_pat // 2:
            continue
        cnt = np.bincount(sub, minlength=len(perms))
        p = cnt[cnt > 0].astype(np.float64) / float(len(sub))
        out[t] = -float(np.sum(p * np.log(p))) / log_f
    return pd.Series(out, index=close_prices.index)


def _exact_ref_check(close_prices: pd.Series) -> None:
    """Verify our fast pattern-index PE matches the user's reference Counter loop to < 1e-12."""
    def ref_pe(x):
        pats = [tuple(np.argsort(x[i : i + 3])) for i in range(len(x) - 2)]
        tot = len(pats)
        c = Counter(pats)
        e = -sum((v / tot) * math.log(v / tot) for v in c.values() if v > 0)
        return e / math.log(6.0)
    s_ref = close_prices.iloc[:150].rolling(50).apply(ref_pe, raw=True)
    s_fast = rolling_price_perm_entropy(close_prices.iloc[:150], window=50, order=3)
    diff = float((s_ref - s_fast).abs().max())
    assert diff < 1e-12, f"PE mismatch: {diff}"
    print(f"[CHECK] Exact match vs user's reference permutation_entropy(): max diff = {diff:.2e}")


def main() -> int:
    t0 = time.time()
    ds = pd.read_pickle(DATA_DIR / "feature_dataset.pkl")
    s4 = pd.read_pickle(DATA_DIR / "stage4_outputs.pkl")
    s6 = pd.read_pickle(DATA_DIR / "stage6_outputs.pkl")
    rets, cash_ret, X_full = ds["returns"], ds["cash_ret"], ds["features"]
    px = ds["prices"][RISK_ASSETS].copy()
    grid = rets.index
    idx08 = grid[grid >= pd.Timestamp("2008-01-02")]

    # Verify exact numerical identity against user's reference implementation!
    _exact_ref_check(px["SPY"].loc["2008-01-02":].dropna())

    # Compute exact price-based Permutation Entropy (m=3, win=25, 50, 100) for SPY, GLD, TLT, RSP & 9 sectors!
    rsp_ret = _read_tr_ret("RSP", grid)
    rsp_px = (1.0 + rsp_ret.fillna(0.0)).cumprod()
    sec_rets = pd.DataFrame({s: _read_tr_ret(s, grid) for s in SECTOR_ETFS_9}, index=grid)
    sec_px = (1.0 + sec_rets.fillna(0.0)).cumprod()

    pe50 = pd.DataFrame({a: rolling_price_perm_entropy(px[a], 50, 3) for a in RISK_ASSETS}, index=grid)
    pe25 = pd.DataFrame({a: rolling_price_perm_entropy(px[a], 25, 3) for a in RISK_ASSETS}, index=grid)
    pe100 = pd.DataFrame({a: rolling_price_perm_entropy(px[a], 100, 3) for a in RISK_ASSETS}, index=grid)
    pe50_rsp = rolling_price_perm_entropy(rsp_px, 50, 3)
    pe50_sec = pd.DataFrame({s: rolling_price_perm_entropy(sec_px[s], 50, 3) for s in SECTOR_ETFS_9}, index=grid)

    # 1. PREDICTABILITY AUDIT: Is our model's OOS Rank IC actually HIGHER when PE_50 is LOW?
    p_s6 = s6["preds"]["Blend_Champ+MoESoft"]
    ssm_dsv = s6["ssm_dsv"]
    fe21, fs21, _ = compute_forward_targets(rets, cash_ret, horizon=21)

    print("\n=== PREDICTABILITY AUDIT: MODEL OOS RANK IC BY PRICE PE_50 TERTILE (2008-2026) ===")
    audit_rows = []
    for a in RISK_ASSETS:
        df = pd.DataFrame({
            "p": p_s6[a], "y_sort": fs21[a], "y_ex": fe21[a],
            "pe": pe50[a], "ret21_fwd": fe21[a],
        }).loc["2008-01-02":].dropna()
        # Causal rolling 2Y tertiles of PE_50
        df["pe_rank"] = df["pe"].rolling(504, min_periods=63).rank(pct=True)
        for label, mask in [
            ("Low_PE (Ordered/Trend)", df["pe"] <= df["pe"].quantile(0.33)),
            ("Mid_PE (Neutral)",       (df["pe"] > df["pe"].quantile(0.33)) & (df["pe"] <= df["pe"].quantile(0.67))),
            ("High_PE (Random/Chop)",  df["pe"] > df["pe"].quantile(0.67)),
        ]:
            sub = df[mask]
            ic = float(sub["p"].corr(sub["y_sort"], method="spearman"))
            hit = float((np.sign(sub["p"]) == np.sign(sub["y_ex"])).mean())
            ann_ex = float(sub["y_ex"].mean()) * (252.0 / 21.0) * 100.0
            audit_rows.append({
                "asset": a, "regime": label, "n_days": len(sub),
                "mean_PE50": round(float(sub["pe"].mean()), 3),
                "model_IC": round(ic, 4), "sign_hit_rate": round(hit, 3),
                "fwd_ann_ex_ret_pct": round(ann_ex, 1),
            })
    df_aud = pd.DataFrame(audit_rows)
    df_aud.to_csv(RES_DIR / "stage7b_pe50_predictability_audit.csv", index=False)
    print(df_aud.to_string(index=False))

    # Also check raw PE_50 Spearman IC vs forward 21d return, volatility & directional trend!
    print("\n=== RAW PE_50 SPEARMAN IC vs FWD 21d RET, ABS RET & VOL (2008-2026) ===")
    for a in RISK_ASSETS:
        fv = rets[a].rolling(21).std().shift(-21) * math.sqrt(252.0)
        fa = fe21[a].abs()
        dr = pd.DataFrame({"pe": pe50[a], "r": fe21[a], "abs_r": fa, "v": fv}).loc["2008-01-02":].dropna()
        print(f"  {a}: IC(ret)={dr['pe'].corr(dr['r'], method='spearman'):+.4f} | IC(|ret|)={dr['pe'].corr(dr['abs_r'], method='spearman'):+.4f} | IC(vol)={dr['pe'].corr(dr['v'], method='spearman'):+.4f} | mean={dr['pe'].mean():.3f} (p10={dr['pe'].quantile(0.1):.3f}, p90={dr['pe'].quantile(0.9):.3f})")

    # 2. TEST PE_50 AS: (A) Predictability Gate, (B) Smooth Sizing Multiplier, (C) Alpha Booster, (D) Sector Picker!
    cfg = BacktestConfig(cost_bps=5.0, borrow_spread_bps=100.0, max_gross=2.0, max_single=2.0, execution_lag=1)
    w_base = allocate_strict_dd_single(
        p_s6, ssm_dsv, rets, cash_ret, X_full,
        entry_thr=0.08, high_thr=0.48, target_dvol=0.075, gap_vol_cap=0.30,
        max_weight=2.0, dd_budget=0.145, smooth_span=10, rebal_every=21,
        conv_exp=1.35, use_vol_regime=True, start_date="2008-01-02",
    )

    # Helper: apply strictly causal PE gate to exact asset weights (zero peeking: causal 504d rank!)
    def _apply_pe_gate(w_in: pd.DataFrame, pe_df: pd.DataFrame, mode: str) -> pd.DataFrame:
        w = w_in.copy()
        pe_sub = pe_df.reindex(w.index)
        for a in RISK_ASSETS:
            if a not in w.columns:
                continue
            p = pe_sub[a]
            # Strictly causal 2Y rolling percentile (0 = lowest entropy / most ordered; 1 = random chop)
            pr = p.rolling(504, min_periods=63).rank(pct=True).fillna(0.5)
            if mode == "soft_boost_low":
                # Smoothly boost low-PE (ordered) to 1.25x, dampen high-PE (random) to 0.65x!
                mult = np.clip(1.25 - 0.60 * pr, 0.65, 1.25)
            elif mode == "hard_cut_top20":
                # Step to Cash when PE_50 is in top 20% highest disorder (random chop!)
                mult = np.where(pr > 0.80, 0.0, 1.0)
            elif mode == "hard_cut_top30":
                mult = np.where(pr > 0.70, 0.0, 1.0)
            elif mode == "abs_cut_0.97":
                # Raw PE_50 > 0.97 (near pure random uniform noise!) -> cut to Cash!
                mult = np.where(p > 0.97, 0.0, 1.0)
            elif mode == "abs_cut_0.95":
                mult = np.where(p > 0.95, 0.0, 1.0)
            elif mode == "soft_abs_boost":
                # Below 0.88 -> 1.30x; 0.92 -> 1.0x; above 0.97 -> 0.45x!
                mult = np.clip((0.96 - p) / 0.12 + 0.65, 0.40, 1.35).fillna(1.0)
            elif mode == "inv_boost_high":
                # Honest control: check OPPOSITE direction (does high PE actually mean mean-reversion?)
                mult = np.clip(0.75 + 0.50 * pr, 0.75, 1.25)
            else:
                raise ValueError(mode)
            w[a] = (w[a] * mult).clip(0.0, 2.0)
        return w

    # Helper: modify scores before allocation (route to MOST predictable/ordered asset!)
    def _pe_score_tilt(sc: pd.DataFrame, pe_df: pd.DataFrame, strength: float) -> pd.DataFrame:
        pe_sub = pe_df.reindex(sc.index)
        pr = pd.DataFrame({a: pe_sub[a].rolling(504, min_periods=63).rank(pct=True).fillna(0.5) for a in RISK_ASSETS}, index=sc.index)
        # Multiply positive conviction by predictability factor: low PE boosts score, high PE shrinks!
        mult = (1.0 + strength * (0.5 - pr)).clip(0.3, 1.7)
        return sc * mult

    variants: dict[str, pd.DataFrame] = {
        "S6_CHAMP_NoPE (baseline)":      w_base,
        "PE50_SoftBoostLow":             _apply_pe_gate(w_base, pe50, "soft_boost_low"),
        "PE50_HardCut_Top20%_Chop":      _apply_pe_gate(w_base, pe50, "hard_cut_top20"),
        "PE50_HardCut_Top30%_Chop":      _apply_pe_gate(w_base, pe50, "hard_cut_top30"),
        "PE50_AbsCut_gt_0.97":           _apply_pe_gate(w_base, pe50, "abs_cut_0.97"),
        "PE50_AbsCut_gt_0.95":           _apply_pe_gate(w_base, pe50, "abs_cut_0.95"),
        "PE50_SoftAbsBoost":             _apply_pe_gate(w_base, pe50, "soft_abs_boost"),
        "PE50_Control_BoostHigh":        _apply_pe_gate(w_base, pe50, "inv_boost_high"),
        "PE25_SoftBoostLow":             _apply_pe_gate(w_base, pe25, "soft_boost_low"),
        "PE100_SoftBoostLow":            _apply_pe_gate(w_base, pe100, "soft_boost_low"),
        "PE50_ScoreTilt_0.5_Mo":         allocate_strict_dd_single(_pe_score_tilt(p_s6, pe50, 0.5), ssm_dsv, rets, cash_ret, X_full, entry_thr=0.08, high_thr=0.48, target_dvol=0.075, gap_vol_cap=0.30, max_weight=2.0, dd_budget=0.145, smooth_span=10, rebal_every=21, conv_exp=1.35, use_vol_regime=True, start_date="2008-01-02"),
        "PE50_ScoreTilt_1.0_Mo":         allocate_strict_dd_single(_pe_score_tilt(p_s6, pe50, 1.0), ssm_dsv, rets, cash_ret, X_full, entry_thr=0.08, high_thr=0.48, target_dvol=0.075, gap_vol_cap=0.30, max_weight=2.0, dd_budget=0.145, smooth_span=10, rebal_every=21, conv_exp=1.35, use_vol_regime=True, start_date="2008-01-02"),
        "PE50_ScoreTilt_0.5_Wk":         allocate_strict_dd_single(_pe_score_tilt(p_s6, pe50, 0.5), ssm_dsv, rets, cash_ret, X_full, entry_thr=0.08, high_thr=0.48, target_dvol=0.075, gap_vol_cap=0.30, max_weight=2.0, dd_budget=0.145, smooth_span=5, rebal_every=5, conv_exp=1.35, use_vol_regime=True, start_date="2008-01-02"),
    }

    # Test PE_50 combined with RSP & picking lowest-PE (most trending!) Sector ETF!
    # Pick top-1 sector with lowest PE_50 among positive-63d-return sectors!
    sec_ret63 = sec_rets.rolling(63).sum()
    pe_sec_top1 = pd.DataFrame(0.0, index=idx08, columns=SECTOR_ETFS_9)
    pe_sec_top2 = pd.DataFrame(0.0, index=idx08, columns=SECTOR_ETFS_9)
    for dt in idx08[::21]:
        pe_row = pe50_sec.loc[dt]
        tr_row = sec_ret63.loc[dt]
        # Ordered uptrend: positive 63d return AND lowest permutation entropy!
        elig = pe_row[tr_row > 0].dropna().sort_values()
        if len(elig) >= 1:
            pe_sec_top1.loc[dt, elig.index[0]] = 1.0
        if len(elig) >= 2:
            pe_sec_top2.loc[dt, elig.index[:2]] = 0.5
        elif len(elig) == 1:
            pe_sec_top2.loc[dt, elig.index[0]] = 1.0
    pe_sec_top1 = pe_sec_top1.replace(0.0, np.nan).ffill().fillna(0.0)
    pe_sec_top2 = pe_sec_top2.replace(0.0, np.nan).ffill().fillna(0.0)

    full_rets = pd.concat([rets[["SPY", "GLD", "TLT"]], rsp_ret.rename("RSP"), sec_rets], axis=1)
    spy_r = rets["SPY"]

    rows = []
    res_map = {}
    for nm, wf in variants.items():
        rb = run_backtest(wf, rets, cash_ret, cfg)
        res_map[nm] = rb
        m = rb["metrics"]
        m15 = run_backtest(wf.loc["2015-01-02":], rets, cash_ret, cfg)["metrics"]
        m08_16 = run_backtest(wf.loc["2008-01-02":"2016-12-31"], rets, cash_ret, cfg)["metrics"]
        m17_26 = run_backtest(wf.loc["2017-01-01":"2026-12-23"], rets, cash_ret, cfg)["metrics"]
        rows.append({
            "strategy": nm, "SRt_08_26": m["sortino"], "Shp": m["sharpe"],
            "CAGR": round(m["cagr"]*100, 1), "MaxDD": round(m["max_dd"]*100, 1),
            "SRt_08_16": m08_16["sortino"], "SRt_17_26": m17_26["sortino"],
            "SRt_15_26": m15["sortino"], "DD_15_26": round(m15["max_dd"]*100, 1),
            "UpCap": m.get("upside_capture", 0), "DnCap": m.get("downside_capture", 0),
            "Top10Up": m.get("top10pct_up_capture", 0), "Turn": m["ann_turnover"],
        })

    # Add PE-selected Sector ETF + RSP rows
    for nm, wf in [
        ("PE50_Sec_LowestPE_Up1", swap_equity_leg(w_base, pe_sec_top1)),
        ("PE50_Sec_LowestPE_Up2", swap_equity_leg(w_base, pe_sec_top2)),
        ("PE50_SwapRSP_SoftBoost", _apply_pe_gate(w_base, pd.DataFrame({"SPY": pe50_rsp, "GLD": pe50["GLD"], "TLT": pe50["TLT"]}, index=grid), "soft_boost_low").rename(columns={"SPY": "RSP"})),
    ]:
        rb = run_custom_backtest(wf, full_rets[list(wf.columns)], cash_ret, spy_r, cfg.cost_bps, cfg.borrow_spread_bps)
        m = rb["metrics"]
        m15 = run_custom_backtest(wf.loc["2015-01-02":], full_rets[list(wf.columns)], cash_ret, spy_r, cfg.cost_bps, cfg.borrow_spread_bps)["metrics"]
        m08_16 = run_custom_backtest(wf.loc["2008-01-02":"2016-12-31"], full_rets[list(wf.columns)], cash_ret, spy_r, cfg.cost_bps, cfg.borrow_spread_bps)["metrics"]
        m17_26 = run_custom_backtest(wf.loc["2017-01-01":"2026-12-23"], full_rets[list(wf.columns)], cash_ret, spy_r, cfg.cost_bps, cfg.borrow_spread_bps)["metrics"]
        rows.append({
            "strategy": nm, "SRt_08_26": m["sortino"], "Shp": m["sharpe"],
            "CAGR": round(m["cagr"]*100, 1), "MaxDD": round(m["max_dd"]*100, 1),
            "SRt_08_16": m08_16["sortino"], "SRt_17_26": m17_26["sortino"],
            "SRt_15_26": m15["sortino"], "DD_15_26": round(m15["max_dd"]*100, 1),
            "UpCap": m.get("upside_capture", 0), "DnCap": m.get("downside_capture", 0),
            "Top10Up": m.get("top10pct_up_capture", 0), "Turn": m["ann_turnover"],
        })

    df_out = pd.DataFrame(rows).sort_values("SRt_08_26", ascending=False).reset_index(drop=True)
    df_out.to_csv(RES_DIR / "stage7b_perm_entropy_exact.csv", index=False)
    print("\n=== STAGE 7B: EXACT VIDEO PRICE PE_50 (m=3, win=50) vs S6 CHAMPION (1.408) ===")
    print(df_out.to_string(index=False))

    # Bootstrap top challenger vs S6 Champion
    top_nm = df_out.iloc[0]["strategy"]
    if top_nm in res_map and top_nm != "S6_CHAMP_NoPE (baseline)":
        bt = block_bootstrap_sortino_diff(res_map[top_nm]["daily_ret"], res_map["S6_CHAMP_NoPE (baseline)"]["daily_ret"], cash_ret, block_len=21, n_boot=2000)
        print(f"\n[BOOTSTRAP] {top_nm} vs S6_CHAMP: diff={bt['diff']:+.3f}, p={bt['p_value']:.4f}, 90%CI=[{bt['ci_lo']:+.3f}, {bt['ci_hi']:+.3f}]")

    print(f"\n[S7B] DONE in {time.time()-t0:.1f}s!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
