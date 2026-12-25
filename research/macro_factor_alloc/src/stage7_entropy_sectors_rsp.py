"""Stage 7: Testing Entropy Indicators, Equal-Weight S&P 500 (RSP), and Sector ETFs
against our Stage 6 Champion `Mo_Blend+MoESoft_SSM_DSV` (Sortino 1.408, CAGR 16.4%, DD -23.4%).

Note: The Gemini share link (https://share.gemini.google/hvTp5pPSqBRr) is JS-rendered and
could not be read via curl, so this script tests a principled suite of standard quantitative
market entropy indicators (Spectral/Eigenvalue correlation entropy, Shannon return-bin entropy,
Permutation entropy, Cross-sectional sign entropy, and Sector Dollar-Volume Flow entropy) as
proxy features until the user shares their exact formula.

Exact fair apples-to-apples evaluation:
- Window: 2008-01-02 to 2026-12-23 (4,775 exact trading days) + 2015-01-02+ (3,012 days)
- Execution: strict lag=1d, 5 bps one-way ETF cost, 100 bps/yr borrow spread, DTB3 cash yield
- Max gross/single weight: 2.0x
"""

from __future__ import annotations

import itertools
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-nashboard")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from backtest import (
    BacktestConfig,
    block_bootstrap_sortino_diff,
    compute_metrics,
    run_backtest,
)
from models import compute_downside_semivol
from stage5_final_champion import allocate_strict_dd_single
from stage6_arch_shootout import run_soft_moe_torch

ROOT = SRC_DIR.parents[0]
DATA_DIR = ROOT / "data"
YF_DIR = DATA_DIR / "yf"
DB_CACHE = DATA_DIR / "db_cache"
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

SECTOR_ETFS_9 = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB"]


def _read_tr_ret(ticker: str, grid: pd.DatetimeIndex) -> pd.Series:
    p = YF_DIR / f"tr_{ticker}.csv"
    df = pd.read_csv(p, index_col=0, parse_dates=True)
    col = "Close" if "Close" in df.columns else df.columns[0]
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.reindex(grid).pct_change(fill_method=None)


# =========================================================================
# 1. STANDARD QUANTITATIVE MARKET ENTROPY INDICATORS (STRICTLY CAUSAL)
# =========================================================================
def _shannon_bin_entropy_rolling(r: np.ndarray, win: int = 63, n_bins: int = 6) -> np.ndarray:
    """Normalized Shannon entropy of discretized rolling returns (0 = ordered/extreme, 1 = uniform)."""
    n = len(r)
    out = np.full(n, np.nan, dtype=np.float64)
    log_b = math.log(n_bins)
    for t in range(win - 1, n):
        w = r[t - win + 1 : t + 1]
        w = w[np.isfinite(w)]
        if len(w) < win // 2:
            continue
        sd = float(np.std(w))
        if sd < 1e-8:
            continue
        # Standardized fixed quantile-like edges in [-2.5, 2.5] sigma
        z = (w - float(np.mean(w))) / sd
        hist, _ = np.histogram(z, bins=[-1e9, -1.5, -0.5, 0.0, 0.5, 1.5, 1e9])
        p = hist[hist > 0].astype(np.float64) / float(len(w))
        out[t] = -float(np.sum(p * np.log(p))) / log_b
    return out


def _perm_entropy_rolling(r: np.ndarray, win: int = 42, order: int = 3) -> np.ndarray:
    """Bandt-Pompe permutation entropy (order=3 -> 6 patterns). Low = trending/structured; 1 = random."""
    n = len(r)
    out = np.full(n, np.nan, dtype=np.float64)
    perms = list(itertools.permutations(range(order)))
    p_map = {p: i for i, p in enumerate(perms)}
    log_f = math.log(len(perms))
    # Precompute pattern index at each bar t (using r[t-order+1..t])
    pat = np.full(n, -1, dtype=int)
    for t in range(order - 1, n):
        seg = r[t - order + 1 : t + 1]
        if np.all(np.isfinite(seg)):
            pat[t] = p_map[tuple(np.argsort(seg).tolist())]
    for t in range(win - 1, n):
        sub = pat[t - win + 1 : t + 1]
        sub = sub[sub >= 0]
        if len(sub) < 15:
            continue
        cnt = np.bincount(sub, minlength=len(perms))
        p = cnt[cnt > 0].astype(np.float64) / float(len(sub))
        out[t] = -float(np.sum(p * np.log(p))) / log_f
    return out


def build_entropy_features(
    grid: pd.DatetimeIndex,
    rets: pd.DataFrame,
    sec_etf_rets: pd.DataFrame,
    rsp_ret: pd.Series,
) -> pd.DataFrame:
    """Compute strictly causal market entropy features across correlation, time-series & cross-section."""
    ent = pd.DataFrame(index=grid)

    # A. Spectral / Eigenvalue Entropy of rolling 9-sector correlation matrix!
    #    Low = macro herding/crisis (PC1 dominates); High = healthy diversified dispersion!
    sec_np = sec_etf_rets.fillna(0.0).to_numpy(dtype=np.float64)
    n_t, n_s = sec_np.shape
    log_ns = math.log(n_s)
    for win in (21, 63, 126):
        eig_ent = np.full(n_t, np.nan, dtype=np.float64)
        for t in range(win - 1, n_t, 1):
            blk = sec_np[t - win + 1 : t + 1]
            sd = blk.std(axis=0)
            if np.sum(sd > 1e-8) < 5:
                continue
            valid = sd > 1e-8
            z = (blk[:, valid] - blk[:, valid].mean(axis=0)) / sd[valid]
            c = (z.T @ z) / max(win - 1, 1)
            eigs = np.maximum(np.linalg.eigvalsh(c), 0.0)
            tot = float(np.sum(eigs))
            if tot > 1e-12:
                p = eigs[eigs > 1e-12] / tot
                eig_ent[t] = -float(np.sum(p * np.log(p))) / math.log(len(eigs))
        ent[f"ent_sec_eig_{win}"] = eig_ent

    # B. Cross-sectional return sign entropy across sectors (binary Shannon: 1=50/50 split, 0=all up/down!)
    pos_frac = (sec_etf_rets > 0).mean(axis=1).clip(1e-4, 1.0 - 1e-4)
    sign_ent = -(pos_frac * np.log(pos_frac) + (1.0 - pos_frac) * np.log(1.0 - pos_frac)) / math.log(2.0)
    ent["ent_sec_sign_21"] = sign_ent.rolling(21, min_periods=7).mean()
    ent["ent_sec_sign_63"] = sign_ent.rolling(63, min_periods=21).mean()

    # C. Cross-sectional magnitude entropy (sector dispersion concentration!)
    abs_sec = sec_etf_rets.abs()
    p_abs = abs_sec.div(abs_sec.sum(axis=1).replace(0.0, np.nan), axis=0)
    mag_ent = -(p_abs * np.log(p_abs.clip(lower=1e-12))).sum(axis=1) / log_ns
    ent["ent_sec_mag_21"] = mag_ent.rolling(21, min_periods=7).mean()

    # D. Time-series Shannon & Permutation Entropy for SPY, GLD, TLT, RSP
    for nm, s in [("spy", rets["SPY"]), ("gld", rets["GLD"]), ("tlt", rets["TLT"]), ("rsp", rsp_ret)]:
        arr = s.fillna(0.0).to_numpy(dtype=np.float64)
        ent[f"ent_{nm}_shan_63"] = _shannon_bin_entropy_rolling(arr, win=63, n_bins=6)
        ent[f"ent_{nm}_perm_42"] = _perm_entropy_rolling(arr, win=42, order=3)

    # E. Z-scores & changes (regime transition indicators!)
    for col in ["ent_sec_eig_21", "ent_sec_eig_63", "ent_sec_eig_126", "ent_spy_perm_42", "ent_spy_shan_63", "ent_sec_sign_21"]:
        s = ent[col]
        ent[f"{col}_z252"] = ((s - s.rolling(252, min_periods=63).mean()) / s.rolling(252, min_periods=63).std().replace(0.0, np.nan)).clip(-4.0, 4.0)
    ent["ent_sec_eig_chg21"] = ent["ent_sec_eig_63"].diff(21)
    ent["ent_sec_eig_spread"] = ent["ent_sec_eig_21"] - ent["ent_sec_eig_126"]
    # Also RSP-vs-SPY relative strength (breadth signal!)
    ent["rsp_minus_spy_21"] = rsp_ret.rolling(21).sum() - rets["SPY"].rolling(21).sum()
    ent["rsp_minus_spy_63"] = rsp_ret.rolling(63).sum() - rets["SPY"].rolling(63).sum()
    ent["rsp_minus_spy_126"] = rsp_ret.rolling(126).sum() - rets["SPY"].rolling(126).sum()
    ent = ent.replace([np.inf, -np.inf], np.nan)
    print(f"[ENT] Built {ent.shape[1]} strictly causal entropy & breadth features")
    return ent


# =========================================================================
# 2. CAUSAL SECTOR ROTATION PICKER (PLS(2) + Ridge on 9 SPDR ETFs!)
# =========================================================================
def build_sector_rotation_scores(
    sec_etf_rets: pd.DataFrame,
    grid: pd.DatetimeIndex,
    horizon: int = 63,
    rebal_step: int = 21,
    start_date: str = "2008-01-02",
) -> pd.DataFrame:
    """Strictly purged expanding PLS(2)+Ridge cross-sectional sector ranker on 9 SPDR ETFs."""
    cols = list(sec_etf_rets.columns)
    n_t = len(grid)
    n_s = len(cols)
    px = (1.0 + sec_etf_rets.fillna(0.0)).cumprod()

    # Cross-sectional features per (t, s): momentum, reversal, trend, vol, drawdown, relative strength
    feat_list = []
    for w in (5, 21, 63, 126, 252):
        feat_list.append(px.pct_change(w, fill_method=None))
    feat_list.append(px.shift(21) / px.shift(252) - 1.0)  # 12-1 mom
    feat_list.append(px / px.rolling(200, min_periods=60).mean() - 1.0)
    feat_list.append(sec_etf_rets.rolling(21, min_periods=10).std() * math.sqrt(252.0))
    feat_list.append(sec_etf_rets.rolling(63, min_periods=21).std() * math.sqrt(252.0))
    feat_list.append(px / px.rolling(252, min_periods=63).max() - 1.0)

    # Cross-sectionally z-score each feature at each day t!
    cs_feats = []
    for df_f in feat_list:
        mu = df_f.mean(axis=1)
        sd = df_f.std(axis=1).replace(0.0, np.nan)
        cs_feats.append(df_f.sub(mu, axis=0).div(sd, axis=0).clip(-3.0, 3.0).fillna(0.0).to_numpy(dtype=np.float64))
    X_panel = np.stack(cs_feats, axis=-1)  # (T, S, F)
    n_f = X_panel.shape[2]

    # Forward h-day excess return over cross-sectional mean
    fwd = (px.shift(-horizon) / px - 1.0)
    fwd_cs = fwd.sub(fwd.mean(axis=1), axis=0).to_numpy(dtype=np.float64)

    first_live = int(np.argmax(sec_etf_rets.notna().all(axis=1).to_numpy())) + 252
    start_pos = max(int(grid.searchsorted(pd.Timestamp(start_date))), first_live)

    scores = np.full((n_t, n_s), np.nan, dtype=np.float64)
    for pos in range(start_pos, n_t, rebal_step):
        end_tr = pos - horizon - 5
        if end_tr - first_live < 252:
            continue
        # Subsample every 5th day for speed
        tr_idx = np.arange(first_live, end_tr, 5)
        Xt = X_panel[tr_idx].reshape(-1, n_f)
        yt = fwd_cs[tr_idx].reshape(-1)
        ok = np.isfinite(yt)
        if ok.sum() < 200:
            continue
        Xt_ok, yt_ok = Xt[ok], yt[ok]
        m_r = Ridge(alpha=200.0).fit(Xt_ok, yt_ok)
        m_p = PLSRegression(n_components=2, scale=False).fit(Xt_ok, yt_ok)
        X_cur = X_panel[pos]
        scores[pos] = 0.5 * m_r.predict(X_cur) + 0.5 * np.asarray(m_p.predict(X_cur)).ravel()

    return pd.DataFrame(scores, index=grid, columns=cols).ffill()


# =========================================================================
# 3. GENERALIZED MULTI-ASSET BACKTEST (for arbitrary equity leg / basket!)
# =========================================================================
def run_custom_backtest(
    w_df: pd.DataFrame,
    asset_rets: pd.DataFrame,
    cash_ret: pd.Series,
    bench_spy: pd.Series,
    cost_bps: float = 5.0,
    borrow_spread_bps: float = 100.0,
    max_gross: float = 2.0,
) -> dict[str, Any]:
    """Generalized leveraged backtest over arbitrary column set (e.g. SPY/RSP/9 Sectors + GLD + TLT)."""
    idx = w_df.index.intersection(asset_rets.index).sort_values()
    cols = list(w_df.columns)
    w_sig = w_df.loc[idx, cols].fillna(0.0).clip(lower=0.0, upper=max_gross)
    gross = w_sig.sum(axis=1)
    scale = np.where(gross > max_gross, max_gross / np.maximum(gross, 1e-12), 1.0)
    w_sig = w_sig.mul(scale, axis=0)

    w_held = w_sig.shift(1).fillna(0.0)
    w_cash = 1.0 - w_held.sum(axis=1)
    dw = w_held.diff().abs().fillna(w_held.abs())
    turn = dw.sum(axis=1)
    tx_c = turn * (cost_bps * 1e-4)
    br_c = (-w_cash).clip(lower=0.0) * (borrow_spread_bps * 1e-4 / 252.0)

    r_mat = asset_rets.loc[idx, cols].fillna(0.0)
    cr = cash_ret.reindex(idx).fillna(0.0)
    p_net = (w_held * r_mat).sum(axis=1) + w_cash * cr - br_c - tx_c
    m = compute_metrics(p_net, weights=None, cash_ret=cr, bench_ret=bench_spy.reindex(idx), turnover_series=turn)
    m["avg_gross"] = round(float(w_held.sum(axis=1).mean()), 3)
    m["pct_levered"] = round(float((w_held.sum(axis=1) > 1.01).mean()), 3)
    return {"daily_ret": p_net, "equity": (1.0 + p_net).cumprod(), "weights": w_held, "metrics": m}


def swap_equity_leg(
    base_w: pd.DataFrame,
    eq_weights_map: pd.DataFrame,
    start_date: str = "2008-01-02",
) -> pd.DataFrame:
    """Take Champion's [SPY, GLD, TLT] weights and route SPY's exact dollar weight into eq_weights_map."""
    idx = base_w.loc[start_date:].index
    out = pd.DataFrame(0.0, index=idx, columns=list(eq_weights_map.columns) + ["GLD", "TLT"])
    spy_w = base_w.loc[idx, "SPY"]
    for c in eq_weights_map.columns:
        out[c] = spy_w * eq_weights_map.reindex(idx)[c].fillna(0.0)
    out["GLD"] = base_w.loc[idx, "GLD"]
    out["TLT"] = base_w.loc[idx, "TLT"]
    return out


def _eval_row(name: str, rb: dict[str, Any], full_rets: pd.DataFrame, cash_ret: pd.Series, spy_r: pd.Series, cfg: BacktestConfig) -> dict[str, Any]:
    m = rb["metrics"]
    cols = list(rb["weights"].columns)
    rb15 = run_custom_backtest(rb["weights"].loc["2015-01-02":].shift(-1).fillna(0.0), full_rets[cols], cash_ret, spy_r, cfg.cost_bps, cfg.borrow_spread_bps)
    m15 = rb15["metrics"]
    rb08_16 = run_custom_backtest(rb["weights"].loc["2008-01-02":"2016-12-31"].shift(-1).fillna(0.0), full_rets[cols], cash_ret, spy_r, cfg.cost_bps, cfg.borrow_spread_bps)
    rb17_26 = run_custom_backtest(rb["weights"].loc["2017-01-01":"2026-12-23"].shift(-1).fillna(0.0), full_rets[cols], cash_ret, spy_r, cfg.cost_bps, cfg.borrow_spread_bps)
    return {
        "strategy": name,
        "SRt_08_26": m["sortino"], "Shp_08_26": m["sharpe"], "CAGR": round(m["cagr"]*100, 1),
        "MaxDD": round(m["max_dd"]*100, 1), "SRt_08_16": rb08_16["metrics"]["sortino"],
        "SRt_17_26": rb17_26["metrics"]["sortino"], "SRt_15_26": m15["sortino"],
        "DD_15_26": round(m15["max_dd"]*100, 1),
        "UpCap": m.get("upside_capture", 0), "DnCap": m.get("downside_capture", 0),
        "Top10Up": m.get("top10pct_up_capture", 0), "Turn": m["ann_turnover"],
    }


def main() -> int:
    t0 = time.time()
    ds = pd.read_pickle(DATA_DIR / "feature_dataset.pkl")
    s4 = pd.read_pickle(DATA_DIR / "stage4_outputs.pkl")
    s6 = pd.read_pickle(DATA_DIR / "stage6_outputs.pkl")
    rets, cash_ret, X_full, bmap = ds["returns"], ds["cash_ret"], ds["features"], ds["block_map"]
    grid = rets.index
    cfg = BacktestConfig(cost_bps=5.0, borrow_spread_bps=100.0, max_gross=2.0, max_single=2.0, execution_lag=1)

    # Load RSP + 9 continuous Sector ETFs (1998-2026!)
    rsp_ret = _read_tr_ret("RSP", grid)
    sec_rets = pd.DataFrame({s: _read_tr_ret(s, grid) for s in SECTOR_ETFS_9}, index=grid)
    full_asset_rets = pd.concat([rets[["SPY", "GLD", "TLT"]], rsp_ret.rename("RSP"), sec_rets], axis=1)

    # 1. Build strictly causal Entropy features
    ent_df = build_entropy_features(grid, rets, sec_rets, rsp_ret)

    # Quick diagnostic: Entropy vs forward 21d SPY/GLD/TLT return & volatility!
    print("\n=== ENTROPY FEATURE DIAGNOSTIC (SPEARMAN IC vs FWD 21d RET & VOL, 2008-2026) ===")
    fwd_spy_r = (1.0 + rets["SPY"].fillna(0)).rolling(21).apply(np.prod, raw=True).shift(-21) - 1.0
    fwd_spy_v = rets["SPY"].rolling(21).std().shift(-21) * math.sqrt(252.0)
    ent_rows = []
    for c in ent_df.columns:
        dr = pd.DataFrame({"x": ent_df[c], "y": fwd_spy_r}).loc["2008-01-02":].dropna()
        dv = pd.DataFrame({"x": ent_df[c], "y": fwd_spy_v}).loc["2008-01-02":].dropna()
        ent_rows.append({"feature": c, "IC_fwd_SPY_ret": round(float(dr.corr(method="spearman").iloc[0, 1]), 4), "IC_fwd_SPY_vol": round(float(dv.corr(method="spearman").iloc[0, 1]), 4)})
    df_ent = pd.DataFrame(ent_rows).sort_values("IC_fwd_SPY_vol", key=np.abs, ascending=False)
    df_ent.to_csv(RES_DIR / "stage7_entropy_diagnostic.csv", index=False)
    print(df_ent.head(14).to_string(index=False))

    # 2. Build Sector Rotation scores (9 SPDR ETFs, strictly purged OOS!)
    print("\n[S7] Computing purged OOS Sector Rotation scores (9 SPDR ETFs)...", flush=True)
    sec_scores = build_sector_rotation_scores(sec_rets, grid, horizon=63, rebal_step=21, start_date="2008-01-02")
    # Build equity-leg routing maps (updated monthly at exact same cadence!)
    idx08 = grid[grid >= pd.Timestamp("2008-01-02")]
    top1_map = pd.DataFrame(0.0, index=idx08, columns=SECTOR_ETFS_9)
    top2_map = pd.DataFrame(0.0, index=idx08, columns=SECTOR_ETFS_9)
    top3_map = pd.DataFrame(0.0, index=idx08, columns=SECTOR_ETFS_9)
    # Also simple 12-1m momentum top-1 / top-3 sector routing (zero ML!)
    sec_px = (1.0 + sec_rets.fillna(0.0)).cumprod()
    sec_mom = (sec_px.shift(21) / sec_px.shift(252) - 1.0)
    mom_top1_map = pd.DataFrame(0.0, index=idx08, columns=SECTOR_ETFS_9)
    mom_top2_map = pd.DataFrame(0.0, index=idx08, columns=SECTOR_ETFS_9)

    for dt in idx08:
        row = sec_scores.loc[dt]
        if row.notna().sum() >= 3:
            ord_s = row.sort_values(ascending=False).index.tolist()
            top1_map.loc[dt, ord_s[0]] = 1.0
            top2_map.loc[dt, ord_s[:2]] = 0.5
            top3_map.loc[dt, ord_s[:3]] = 1.0 / 3.0
        rm = sec_mom.loc[dt]
        if rm.notna().sum() >= 3:
            ord_m = rm.sort_values(ascending=False).index.tolist()
            mom_top1_map.loc[dt, ord_m[0]] = 1.0
            mom_top2_map.loc[dt, ord_m[:2]] = 0.5

    # Direct asset-return matrix substituting RSP for SPY!
    rets_rsp = rets.copy()
    rets_rsp["SPY"] = rsp_ret

    # 3. Retrain fast Asset-Matched Linear + Soft-MoE WITH Entropy features added!
    print("[S7] Training Asset-Matched Ridge+ENet+PLS+SoftMoE WITH Entropy features...", flush=True)
    noseas_blocks = ["macro_pmi_earn", "rates_liq_credit", "commodities_fx", "sectors", "money_flow", "kalman", "granger", "gex_dix", "opex_cal"]
    cols_ns = [c for b in noseas_blocks for c in bmap.get(b, []) if c not in ("cal_season_sin", "cal_season_cos")]
    X_full_ent = pd.concat([X_full, ent_df], axis=1)
    X_ns_ent = pd.concat([X_full[cols_ns], ent_df], axis=1)

    # Also test predicting RSP directly instead of SPY!
    from models import walk_forward_predict
    def _fast_lin_ens(X_d, r_df):
        p_r, _ = walk_forward_predict(X_d, r_df, cash_ret, "ridge", horizon=21, rebal_step=5, start_date="2008-01-02", refit_every_n_rebals=10)
        p_e, _ = walk_forward_predict(X_d, r_df, cash_ret, "enet", horizon=21, rebal_step=5, start_date="2008-01-02", refit_every_n_rebals=10)
        p_p, _ = walk_forward_predict(X_d, r_df, cash_ret, "pls", horizon=21, rebal_step=5, start_date="2008-01-02", refit_every_n_rebals=10)
        p_rl, _ = walk_forward_predict(X_d, r_df, cash_ret, "ridge_lo", horizon=21, rebal_step=5, start_date="2008-01-02", refit_every_n_rebals=10)
        return 0.28 * p_r.fillna(0) + 0.28 * p_rl.fillna(0) + 0.24 * p_e.fillna(0) + 0.20 * p_p.fillna(0)

    # Base Stage 6 champion signal (`Mo_Blend+MoESoft_SSM_DSV`)
    p_s6_champ = s6["preds"]["Blend_Champ+MoESoft"]
    p_s6_base = s6["preds"]["Champ_AssetMatched_NS"]
    ssm_dsv = s6["ssm_dsv"]
    ridge_dsv = s4["pred_dsv"]

    # Entropy-augmented alpha!
    p_spy_ent = _fast_lin_ens(X_full_ent, rets)["SPY"]
    p_gt_ent = _fast_lin_ens(X_ns_ent, rets)
    router_cols = ["vix_term_3m_1m", "nfci", "cpi_accel_6m", "real10y_chg_63", "corr_spy_tlt_63", "kn_disp_pct_3y"]
    p_moe_ent, _ = run_soft_moe_torch(
        {"SPY": X_full_ent, "GLD": X_ns_ent, "TLT": X_ns_ent},
        X_full[router_cols], rets, cash_ret, n_experts=3, n_seeds=3, refit_every=18,
    )
    sig_ent_ns = pd.DataFrame({"SPY": p_spy_ent, "GLD": p_gt_ent["GLD"], "TLT": p_gt_ent["TLT"]}, index=grid)
    sig_ent_blend = 0.55 * sig_ent_ns.fillna(0) + 0.45 * p_moe_ent.fillna(0)

    # RSP-targeted model (predict RSP excess Sortino directly!)
    p_rsp_lin = _fast_lin_ens(X_full, rets_rsp)["SPY"]
    sig_rsp_direct = p_s6_champ.copy()
    sig_rsp_direct["SPY"] = 0.55 * p_rsp_lin.fillna(0) + 0.45 * p_s6_champ["SPY"].fillna(0)

    # Check Entropy IC lift directly!
    from models import compute_forward_targets
    _, fs_spy, _ = compute_forward_targets(rets, cash_ret, horizon=21)
    print("\n=== STAGE 7 SIGNAL RANK IC (h=21d, 2008-2026) ===")
    for nm, pdf in [
        ("S6_Blend+MoESoft (base)", p_s6_champ),
        ("S7_WithEntropy_Lin",      sig_ent_ns),
        ("S7_WithEntropy+MoESoft",  sig_ent_blend),
        ("S7_Ent+S6_50_50",         0.5 * p_s6_champ.fillna(0) + 0.5 * sig_ent_blend.fillna(0)),
    ]:
        ics = [float(pd.DataFrame({"p": pdf.loc["2008-01-02":, a], "y": fs_spy[a]}).dropna().corr(method="spearman").iloc[0, 1]) for a in ["SPY", "GLD", "TLT"]]
        print(f"  {nm:26s}: mean={np.mean(ics):+.4f}  (SPY={ics[0]:+.4f}, GLD={ics[1]:+.4f}, TLT={ics[2]:+.4f})")

    # 4. Run exact apples-to-apples Champion Monthly allocator across ALL variants!
    def _mo_w(sc, dsv, r_df=rets):
        return allocate_strict_dd_single(
            sc, dsv, r_df, cash_ret, X_full,
            entry_thr=0.08, high_thr=0.48, target_dvol=0.075, gap_vol_cap=0.30,
            max_weight=2.0, dd_budget=0.145, smooth_span=10, rebal_every=21,
            conv_exp=1.35, use_vol_regime=True, start_date="2008-01-02",
        )

    # Also test an ENTROPY RISK-GATE overlay on top of Champion's exact weights!
    # Low correlation eigenvalue entropy (macro herding!) -> throttle SPY risk; high entropy -> boost up to 2.0x!
    ent_z = ent_df["ent_sec_eig_63_z252"].reindex(idx08).fillna(0.0)
    ent_risk_mult = np.clip(1.0 + 0.16 * ent_z.to_numpy(dtype=np.float64), 0.55, 1.30)

    w_s6_champ = _mo_w(p_s6_champ, ssm_dsv)
    w_s6_ent_gate = w_s6_champ.copy()
    w_s6_ent_gate["SPY"] = (w_s6_ent_gate["SPY"] * ent_risk_mult).clip(0.0, 2.0)

    # Swap SPY -> RSP (both same-weights swap AND RSP-retargeted model!)
    w_rsp_swap = w_s6_champ.rename(columns={"SPY": "RSP"})
    w_rsp_model = _mo_w(sig_rsp_direct, ssm_dsv, r_df=rets_rsp).rename(columns={"SPY": "RSP"})
    # Hybrid 50/50 SPY+RSP equity leg
    w_spy_rsp_50 = pd.DataFrame({
        "SPY": 0.5 * w_s6_champ["SPY"], "RSP": 0.5 * w_s6_champ["SPY"],
        "GLD": w_s6_champ["GLD"], "TLT": w_s6_champ["TLT"],
    }, index=idx08)

    # Swap SPY -> Sector ETFs (Top-1, Top-2, Top-3 via Track-B PLS+Ridge & pure Mom!)
    w_sec_top1 = swap_equity_leg(w_s6_champ, top1_map)
    w_sec_top2 = swap_equity_leg(w_s6_champ, top2_map)
    w_sec_top3 = swap_equity_leg(w_s6_champ, top3_map)
    w_sec_mom1 = swap_equity_leg(w_s6_champ, mom_top1_map)
    w_sec_mom2 = swap_equity_leg(w_s6_champ, mom_top2_map)

    # Entropy-alpha models (on SPY and on RSP and on Top-1 Sector!)
    w_ent_alpha = _mo_w(sig_ent_blend, ssm_dsv)
    w_ent_50_s6 = _mo_w(0.5 * p_s6_champ.fillna(0) + 0.5 * sig_ent_blend.fillna(0), ssm_dsv)
    w_ent_alpha_rsp = w_ent_alpha.rename(columns={"SPY": "RSP"})
    w_ent_sec_top1 = swap_equity_leg(w_ent_alpha, top1_map)
    w_ent_sec_mom1 = swap_equity_leg(w_ent_alpha, mom_top1_map)
    w_ent_50_mom2 = swap_equity_leg(w_ent_50_s6, mom_top2_map)
    w_s6_mom1_entgate = swap_equity_leg(w_s6_ent_gate, mom_top1_map)
    w_s6_top1_entgate = swap_equity_leg(w_s6_ent_gate, top1_map)

    # Also test exact RSP & SPY raw B&H baselines!
    experiments = {
        "S6_CHAMP_Mo_MoESoft_SSM":  w_s6_champ,
        "S7_S6+EntropyGate":        w_s6_ent_gate,
        "S7_EntropyAlpha_SPY":      w_ent_alpha,
        "S7_50%Ent+50%S6_SPY":      w_ent_50_s6,
        "S7_S6_Swap_RSP":           w_rsp_swap,
        "S7_S6_Retarget_RSP":       w_rsp_model,
        "S7_S6_50SPY_50RSP":        w_spy_rsp_50,
        "S7_EntAlpha_RSP":          w_ent_alpha_rsp,
        "S7_S6_Sector_RotTop1":     w_sec_top1,
        "S7_S6_Sector_RotTop2":     w_sec_top2,
        "S7_S6_Sector_RotTop3":     w_sec_top3,
        "S7_S6_Sector_MomTop1":     w_sec_mom1,
        "S7_S6_Sector_MomTop2":     w_sec_mom2,
        "S7_EntAlpha_SecRotTop1":   w_ent_sec_top1,
        "S7_EntAlpha_SecMomTop1":   w_ent_sec_mom1,
        "S7_50EntS6_SecMomTop2":    w_ent_50_mom2,
        "S7_S6+EntGate_SecMom1":    w_s6_mom1_entgate,
        "S7_S6+EntGate_SecRot1":    w_s6_top1_entgate,
        "Bench_RSP_BH":             pd.DataFrame({"RSP": 1.0}, index=idx08),
        "Bench_SPY_BH":             pd.DataFrame({"SPY": 1.0}, index=idx08),
    }

    rows = []
    res_map = {}
    spy_r = rets["SPY"]
    for name, wf in experiments.items():
        rb = run_custom_backtest(wf, full_asset_rets[list(wf.columns)], cash_ret, spy_r, cfg.cost_bps, cfg.borrow_spread_bps)
        res_map[name] = rb
        rows.append(_eval_row(name, rb, full_asset_rets, cash_ret, spy_r, cfg))
    df_out = pd.DataFrame(rows).sort_values("SRt_08_26", ascending=False).reset_index(drop=True)
    df_out.to_csv(RES_DIR / "stage7_entropy_sectors_rsp.csv", index=False)
    print("\n=== STAGE 7 RESULTS: ENTROPY + RSP + SECTOR ETFs vs S6 CHAMPION (2008-2026) ===")
    print(df_out.to_string(index=False))

    # Block-bootstrap vs S6_CHAMP_Mo_MoESoft_SSM
    ref = res_map["S6_CHAMP_Mo_MoESoft_SSM"]["daily_ret"]
    bt_rows = []
    for nm in df_out["strategy"].head(10).tolist():
        if nm == "S6_CHAMP_Mo_MoESoft_SSM":
            continue
        bt = block_bootstrap_sortino_diff(res_map[nm]["daily_ret"], ref, cash_ret, block_len=21, n_boot=2000)
        bt_rows.append({"challenger": nm, "vs": "S6_CHAMP_Mo_MoESoft_SSM", **bt})
    df_bt = pd.DataFrame(bt_rows)
    df_bt.to_csv(RES_DIR / "stage7_bootstrap_vs_s6.csv", index=False)
    print("\n=== BOOTSTRAP VS S6 CHAMPION (1.408) ===")
    print(df_bt.to_string(index=False))

    # Plot Figure 09
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.6))
    top_p = df_out[df_out["strategy"] != "Bench_RSP_BH"].head(12).iloc[::-1]
    y = np.arange(len(top_p))
    axes[0].barh(y + 0.18, top_p["SRt_08_26"], height=0.35, color="#059669", label="2008–2026 Sortino")
    axes[0].barh(y - 0.18, top_p["SRt_15_26"], height=0.35, color="#2563eb", alpha=0.85, label="2015–2026 Sortino")
    axes[0].axvline(1.408, color="#dc2626", linestyle="--", linewidth=1.2, label="S6 Champion (1.408)")
    axes[0].set_yticks(y); axes[0].set_yticklabels(top_p["strategy"], fontsize=7.8)
    axes[0].set_xlabel("OOS Sortino (net 5 bps + 100 bps borrow)")
    axes[0].set_title("Stage 7: Entropy / RSP / Sector ETFs vs S6 Champion")
    axes[0].legend(fontsize=8.0, loc="lower right")

    # Right: Equity curves of S6 Champion vs best Entropy, RSP, and Sector swap!
    best_ent = df_out[df_out["strategy"].str.contains("Ent")].iloc[0]["strategy"]
    best_rsp = df_out[df_out["strategy"].str.contains("RSP")].iloc[0]["strategy"]
    best_sec = df_out[df_out["strategy"].str.contains("Sec")].iloc[0]["strategy"]
    for nm, col, ls in [
        ("S6_CHAMP_Mo_MoESoft_SSM", "#0f172a", "-"),
        (best_sec, "#059669", "-"),
        (best_ent, "#2563eb", "--"),
        (best_rsp, "#d97706", "-."),
        ("Bench_SPY_BH", "#dc2626", ":"),
    ]:
        eq = res_map[nm]["equity"]
        m = res_map[nm]["metrics"]
        axes[1].plot(eq.index, eq.values, color=col, linestyle=ls, linewidth=1.8, label=f"{nm} [{m['sortino']:.2f}, {m['cagr']*100:.1f}%]")
    axes[1].set_yscale("log")
    axes[1].set_title("Growth of $1 (2008–2026, log scale)")
    axes[1].set_ylabel("Equity ($)")
    axes[1].legend(fontsize=7.6, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "09_stage7_entropy_sectors_rsp.png", bbox_inches="tight")
    plt.close(fig)

    print(f"\n[S7] DONE in {time.time()-t0:.1f}s! Saved figure 09_stage7_entropy_sectors_rsp.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
