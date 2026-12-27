"""Stage 11: Multi-Asset Simultaneous Allocation & Volume Profile Experiments.

Tests two orthogonal hypotheses on top of the exact Stage 10 live champion
(RSP + GLD + TLT + Cash + XLE cash-only fallback, PE_50, TrailStop -10% cd=10d,
HYST_88_to_60 DD brake, lag=1d, 5 bps + 100 bps borrow, 2008-01-02 to 2026-12-23):

Part A — Volume Profile (VAP) Feature Engine & Standalone OOS Rank IC Audit:
  Computes strictly causal rolling OHLCV Volume-at-Price (VAP) profiles (40 bins,
  fractional [Low, High] overlap, exact greedy 70% Value Area) across W=50, 63, 126
  plus classic volume-flow metrics (VWAP dist, CMF, OBV z-score, RVOL, Up/Down asym,
  Price-Volume corr, Amihud illiquidity) and audits 21d forward excess-return &
  downside-vol Rank IC across RSP, GLD, TLT, XLE with BH-FDR correction.

Part B — Simultaneous Multi-Asset Allocation Shootout:
  Tests whether holding multiple positive-score assets simultaneously (Top-2, Top-3,
  Conviction-Gap adaptive split, Score-weighted, InvDSV risk parity, Corr-aware MV,
  and independent per-asset stop sleeves) beats winner-take-all (L0 <= 1) on the
  Stage 10 stack — both on Core (RSP/GLD/TLT + XLE) AND expanded cached ETF universes
  (QQQ, IWM, EEM, IEF, TIP, UUP, DBC, SLV, XLP, XLU, XLV) using strictly causal
  expanding-window MacroRidge(alpha=200) signals + PE_50.

Part C — Volume Profile Strategy Overlay & In-Model Feature Augmentation:
  Evaluates Volume Profile as:
  1. Sizing multiplier (replacing PE_50 and multiplying alongside PE_50)
  2. Structural entry/risk/exit gates (below-VAL filter, climax blow-off cut,
     VAH breakout boost, VAL breakdown stop)
  3. Asset-selection score tilt
  4. Direct MacroRidge feature augmentation (OOS Rank IC delta vs baseline)

Part D — Combined Multi-Asset x Volume Profile Shootout:
  Crosses top principled multi-asset allocators with top Volume Profile overlays,
  computing block-bootstrap p-values vs BASE_S10_Single, split stability (08-16,
  17-26, 15-26), 10/15 bps cost stress, and crisis/yearly returns.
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

from stage7_entropy_sectors_rsp import _read_tr_ret, run_custom_backtest
from stage7b_perm_entropy_exact import rolling_price_perm_entropy
from stage9_dd_brake_release import _block_bootstrap_diff
from stage10_stagflation_sleeves import (
    _build_candidate_signals,
    _read_tr_px,
    simulate_multi_asset_hyst60,
)

ROOT = SRC_DIR.parents[0]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"


# =============================================================================
# 1. OHLCV LOADER & STRICTLY CAUSAL VOLUME PROFILE ENGINE
# =============================================================================
def _read_tr_ohlcv(sym: str, grid: pd.DatetimeIndex) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "yf" / f"tr_{sym}.csv", index_col=0, parse_dates=True)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    out = pd.DataFrame(index=grid)
    for col in ("Open", "High", "Low", "Close", "Volume"):
        out[col] = pd.to_numeric(df[col], errors="coerce").reindex(grid)
    out["Close"] = out["Close"].ffill()
    for col in ("Open", "High", "Low"):
        out[col] = out[col].fillna(out["Close"])
    out["Volume"] = out["Volume"].fillna(0.0).clip(lower=0.0)
    return out


def compute_volume_profile_features(
    ohlcv: pd.DataFrame,
    windows: tuple[int, ...] = (50, 63, 126),
    n_bins: int = 40,
    va_pct: float = 0.70,
) -> pd.DataFrame:
    """Strictly causal rolling Volume-at-Price (VAP) & classic volume-flow indicators."""
    h = ohlcv["High"].to_numpy(dtype=np.float64)
    l = ohlcv["Low"].to_numpy(dtype=np.float64)
    c = ohlcv["Close"].to_numpy(dtype=np.float64)
    v = ohlcv["Volume"].to_numpy(dtype=np.float64)
    idx = ohlcv.index
    n = len(idx)

    # Ensure h >= l defensively
    hi = np.maximum(h, l)
    lo = np.minimum(h, l)
    typ = (hi + lo + c) / 3.0
    ret = pd.Series(c, index=idx).pct_change().fillna(0.0).to_numpy(dtype=np.float64)
    rv21 = (
        pd.Series(ret, index=idx).ewm(span=21, min_periods=10).std().to_numpy(dtype=np.float64)
        * math.sqrt(252.0)
    )
    rv21_daily = np.maximum(rv21 / math.sqrt(252.0), 0.002)

    feats: dict[str, np.ndarray] = {}
    log_b = math.log(n_bins)

    for w in windows:
        pos_poc = np.full(n, np.nan, dtype=np.float64)
        va_pos = np.full(n, np.nan, dtype=np.float64)
        va_width = np.full(n, np.nan, dtype=np.float64)
        vp_ent = np.full(n, np.nan, dtype=np.float64)
        vp_skew = np.full(n, np.nan, dtype=np.float64)
        vp_dens = np.full(n, np.nan, dtype=np.float64)
        poc_arr = np.full(n, np.nan, dtype=np.float64)
        above_vah = np.full(n, np.nan, dtype=np.float64)
        below_val = np.full(n, np.nan, dtype=np.float64)
        bin_idx_grid = np.arange(n_bins, dtype=np.float64)

        for t in range(w - 1, n):
            s = t - w + 1
            ct = c[t]
            if not np.isfinite(ct) or ct <= 0:
                continue
            hw = hi[s : t + 1]
            lw = lo[s : t + 1]
            vw = v[s : t + 1]
            tot_v = float(np.sum(vw))
            if tot_v <= 0.0:
                continue
            p_min = float(np.min(lw))
            p_max = float(np.max(hw))
            span = p_max - p_min
            if not np.isfinite(span) or span <= 1e-8:
                continue

            bw = span / n_bins
            # Vectorized fractional overlap of each bar's [lo, hi] across bins [edge_j, edge_{j+1}]
            left_f = (lw - p_min) / bw
            right_f = (hw - p_min) / bw
            bar_w = right_f - left_f

            hist = np.zeros(n_bins, dtype=np.float64)
            # Zero-range bars go entirely to one bin
            zero_mask = bar_w < 1e-9
            if np.any(zero_mask):
                bi_z = np.clip(left_f[zero_mask].astype(int), 0, n_bins - 1)
                np.add.at(hist, bi_z, vw[zero_mask])
            nz = ~zero_mask
            if np.any(nz):
                lf = left_f[nz][:, None]
                rf = right_f[nz][:, None]
                ov = np.clip(np.minimum(rf, bin_idx_grid + 1.0) - np.maximum(lf, bin_idx_grid), 0.0, None)
                frac = ov / bar_w[nz][:, None]
                hist += vw[nz] @ frac

            h_sum = float(np.sum(hist))
            if h_sum <= 0.0:
                continue
            probs = hist / h_sum
            poc_i = int(np.argmax(hist))
            poc_px = p_min + (poc_i + 0.5) * bw
            poc_arr[t] = poc_px

            # Greedy 70% Value Area expansion from POC
            cum_v = hist[poc_i]
            target_v = va_pct * h_sum
            li = poc_i
            ri = poc_i
            while cum_v < target_v and (li > 0 or ri < n_bins - 1):
                lv = hist[li - 1] if li > 0 else -1.0
                rv = hist[ri + 1] if ri < n_bins - 1 else -1.0
                if lv >= rv:
                    li -= 1
                    cum_v += hist[li]
                else:
                    ri += 1
                    cum_v += hist[ri]
            val_px = p_min + li * bw
            vah_px = p_min + (ri + 1) * bw

            # Normalized distances
            denom = max(ct * rv21_daily[t] * math.sqrt(w / 5.0), bw * 0.5)
            pos_poc[t] = (ct - poc_px) / denom
            va_span = max(vah_px - val_px, bw)
            va_pos[t] = (ct - val_px) / va_span
            va_width[t] = (vah_px - val_px) / max(ct * rv21[t] * math.sqrt(w / 252.0), 1e-6)
            above_vah[t] = 1.0 if ct > vah_px else 0.0
            below_val[t] = 1.0 if ct < val_px else 0.0

            # Shannon entropy of Volume-at-Price distribution
            nz_p = probs[probs > 0]
            vp_ent[t] = -float(np.sum(nz_p * np.log(nz_p))) / log_b

            # Volume-profile skewness around volume-weighted mean bin
            centers = p_min + (bin_idx_grid + 0.5) * bw
            mu = float(np.sum(probs * centers))
            var = float(np.sum(probs * (centers - mu) ** 2))
            if var > 1e-12:
                vp_skew[t] = float(np.sum(probs * ((centers - mu) / math.sqrt(var)) ** 3))

            # Local HVN/LVN density around current Close (smoothed +/-1 bin)
            c_bin = int(np.clip((ct - p_min) / bw, 0, n_bins - 1))
            b0 = max(0, c_bin - 1)
            b1 = min(n_bins, c_bin + 2)
            vp_dens[t] = float(np.mean(hist[b0:b1])) / (h_sum / n_bins)

        poc_s = pd.Series(poc_arr, index=idx)
        poc_trend = (
            (poc_s - poc_s.shift(21)) / (pd.Series(c, index=idx) * pd.Series(rv21_daily, index=idx) * math.sqrt(21.0))
        ).to_numpy(dtype=np.float64)

        feats[f"vp_pos_poc_{w}"] = np.clip(pos_poc, -5.0, 5.0)
        feats[f"vp_va_pos_{w}"] = np.clip(va_pos, -2.5, 3.5)
        feats[f"vp_va_width_{w}"] = np.clip(va_width, 0.0, 10.0)
        feats[f"vp_entropy_{w}"] = vp_ent
        feats[f"vp_skew_{w}"] = np.clip(vp_skew, -4.0, 4.0)
        feats[f"vp_dens_{w}"] = np.clip(vp_dens, 0.0, 6.0)
        feats[f"vp_poc_trend_{w}"] = np.clip(poc_trend, -5.0, 5.0)
        feats[f"vp_above_vah_{w}"] = above_vah
        feats[f"vp_below_val_{w}"] = below_val

    # Classic volume-flow companions (strictly causal)
    c_s = pd.Series(c, index=idx)
    hi_s = pd.Series(hi, index=idx)
    lo_s = pd.Series(lo, index=idx)
    v_s = pd.Series(v, index=idx)
    typ_s = pd.Series(typ, index=idx)
    ret_s = pd.Series(ret, index=idx)
    dv_s = typ_s * v_s

    # Rolling VWAP distance normalized by vol
    for w in (21, 63, 126):
        vwap = (dv_s.rolling(w, min_periods=w // 2).sum() / v_s.rolling(w, min_periods=w // 2).sum().replace(0, np.nan))
        feats[f"vwap_dist_{w}"] = ((c_s - vwap) / (c_s * pd.Series(rv21_daily, index=idx) * math.sqrt(w / 5.0))).clip(-5.0, 5.0).to_numpy()

    # Chaikin Money Flow (CLV * Volume / sum(Volume))
    hl_range = (hi_s - lo_s).replace(0, np.nan)
    clv = ((c_s - lo_s) - (hi_s - c_s)) / hl_range
    clv = clv.fillna(0.0).clip(-1.0, 1.0)
    for w in (21, 63):
        feats[f"cmf_{w}"] = ((clv * v_s).rolling(w, min_periods=w // 2).sum() / v_s.rolling(w, min_periods=w // 2).sum().replace(0, np.nan)).to_numpy()

    # OBV trend z-score
    obv = (np.sign(ret_s) * v_s).cumsum()
    obv_chg = obv.diff(21)
    obv_z = (obv_chg / obv_chg.rolling(252, min_periods=63).std().replace(0, np.nan)).clip(-4.0, 4.0)
    feats["obv_z21"] = obv_z.to_numpy()

    # Relative Volume & Up/Down volume asymmetry
    v5 = v_s.rolling(5, min_periods=3).mean()
    v63 = v_s.rolling(63, min_periods=21).mean().replace(0, np.nan)
    feats["rvol_5_63"] = (v5 / v63).clip(0.0, 5.0).to_numpy()
    rvol_1_63 = (v_s / v63).clip(0.0, 6.0)
    feats["rvol_1_63"] = rvol_1_63.to_numpy()

    up_v = v_s.where(ret_s > 0, 0.0)
    feats["up_dn_vol_63"] = (up_v.rolling(63, min_periods=21).sum() / v_s.rolling(63, min_periods=21).sum().replace(0, np.nan) - 0.5).to_numpy()

    # Return-Volume correlation (positive = healthy participation; negative = fear/exhaustion)
    feats["pv_corr_63"] = ret_s.rolling(63, min_periods=21).corr(rvol_1_63).to_numpy()

    # Signed Amihud illiquidity z-score (rolling 252d so secular ETF volume growth cancels!)
    amihud = (ret_s.abs() / dv_s.replace(0, np.nan)).rolling(21, min_periods=10).mean()
    amihud_log = np.log(amihud.replace(0, np.nan))
    feats["amihud_z21"] = ((amihud_log - amihud_log.rolling(252, min_periods=63).mean()) / amihud_log.rolling(252, min_periods=63).std().replace(0, np.nan)).clip(-4.0, 4.0).to_numpy()

    # Daily return z-score for climax-volume blow-off / capitulation detection
    ret_z = (ret_s / pd.Series(rv21_daily, index=idx)).clip(-6.0, 6.0)
    feats["climax_up"] = ((rvol_1_63 > 2.0) & (ret_z > 1.5)).astype(np.float64).to_numpy()
    feats["climax_dn"] = ((rvol_1_63 > 2.0) & (ret_z < -1.5)).astype(np.float64).to_numpy()

    # Composite structural Volume Profile score (fixed, zero IC peeking!):
    # combines price-above-POC, POC upward migration, CMF_63, and negative VP_entropy_63
    out_df = pd.DataFrame(feats, index=idx)
    parts = [
        out_df["vp_pos_poc_63"].rolling(504, min_periods=63).rank(pct=True),
        out_df["vp_poc_trend_63"].rolling(504, min_periods=63).rank(pct=True),
        out_df["cmf_63"].rolling(504, min_periods=63).rank(pct=True),
        1.0 - out_df["vp_entropy_63"].rolling(504, min_periods=63).rank(pct=True),
    ]
    out_df["vp_comp_bull"] = pd.concat(parts, axis=1).mean(axis=1)
    # Volume-profile entropy & density composite (for risk/sizing parallel to PE_50)
    out_df["vp_ent_dens"] = (
        0.5 * out_df["vp_entropy_63"].rolling(504, min_periods=63).rank(pct=True)
        + 0.5 * (1.0 - out_df["vp_dens_63"].rolling(504, min_periods=63).rank(pct=True))
    )
    # Volume-profile risk-state composite (high = elevated downside-vol regime)
    out_df["vp_risk_state"] = (
        0.25 * out_df["amihud_z21"].rolling(504, min_periods=63).rank(pct=True)
        + 0.25 * out_df["vp_va_width_63"].rolling(504, min_periods=63).rank(pct=True)
        + 0.25 * out_df["rvol_5_63"].rolling(504, min_periods=63).rank(pct=True)
        + 0.25 * (1.0 - out_df["vp_va_pos_126"].rolling(504, min_periods=63).rank(pct=True))
    )
    return out_df


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, ranked[i] * m / (i + 1))
        q[order[i]] = val
        prev = val
    return np.clip(q, 0.0, 1.0)


def _eval_ic_pair(feat: pd.Series, fwd: pd.Series, mask: pd.Series) -> tuple[float, float]:
    m = mask & feat.notna() & fwd.notna()
    if m.sum() < 60:
        return float("nan"), float("nan")
    r, _ = spearmanr(feat[m], fwd[m])
    # Newey-West-adjusted approx t-stat with effective N = n / 21 for overlapping 21d horizon
    n_eff = max(float(m.sum()) / 21.0, 3.0)
    if not np.isfinite(r) or abs(r) >= 0.9999:
        return float("nan"), float("nan")
    t_stat = float(r * math.sqrt((n_eff - 2.0) / (1.0 - r * r)))
    return float(r), t_stat


# =============================================================================
# 2. GENERALIZED MULTI-ASSET + VOLUME-PROFILE SIMULATOR
# =============================================================================
def simulate_stage11(
    scores_all: pd.DataFrame,
    dsv_all: pd.DataFrame,
    rets_all: pd.DataFrame,
    cash_ret: pd.Series,
    X_full: pd.DataFrame,
    pe50_all: pd.DataFrame,
    spy_orig: pd.Series,
    *,
    core_cols: list[str] = ["RSP", "GLD", "TLT"],
    extra_cols: list[str] = ["XLE"],
    extra_mode: str = "cash_fallback",  # "cash_fallback" | "full"
    alloc_mode: str = "single",         # "single" | "top2_score" | "top2_eqrisk" | "top2_split" | "top2_gap" | "top3_score" | "top3_invdsv" | "corr_mv" | "indep_sleeves"
    score_power: float = 1.0,
    gap_thr: float = 0.20,
    split_ratio: float = 0.65,
    extra_cap: float = 1.5,
    # Volume Profile overlay options
    vp_feats: dict[str, pd.DataFrame] | None = None,
    vp_mult_col: str | None = None,
    vp_mult_sign: float = -1.0,         # -1: low value => bigger mult (like PE_50); +1: high value => bigger mult
    vp_mult_span: float = 0.20,
    use_pe50: bool = True,
    pe_span: float = 0.30,
    vp_gate_mode: str | None = None,    # None | "no_below_val" | "climax_cut" | "vah_boost" | "poc_stop" | "combo_gate"
    vp_tilt_col: str | None = None,
    vp_tilt_weight: float = 0.0,
    # Standard Stage 10 parameters
    dd_window: int = 252,
    dd_budget: float = 0.145,
    dd_stop_frac: float = 0.88,
    dd_release_frac: float = 0.60,
    dd_cooldown: int = 4,
    base_interval: int = 21,
    stop_loss_pct: float = 0.10,
    stop_cooldown: int = 10,
    entry_thr: float = 0.08,
    high_thr: float = 0.48,
    target_dvol: float = 0.075,
    gap_vol_cap: float = 0.30,
    smooth_span: int = 10,
    max_gross: float = 2.0,
    cost_bps: float = 5.0,
    borrow_spread_bps: float = 100.0,
    start_date: str = "2008-01-02",
) -> dict[str, Any]:
    cols = list(core_cols) + list(extra_cols)
    n_core = len(core_cols)
    nc = len(cols)
    idx = rets_all.loc[start_date:].index
    n = len(idx)

    # Smooth model scores
    sc_s = scores_all[cols].reindex(rets_all.index).loc[: idx[-1]].ewm(span=smooth_span, min_periods=1).mean()
    # Optional causal Volume-Profile score tilt (z-scored via 504d rolling rank mapped to [-1, +1])
    if vp_feats is not None and vp_tilt_col is not None and vp_tilt_weight != 0.0:
        sc_s = sc_s.copy()
        for c in cols:
            if c in vp_feats and vp_tilt_col in vp_feats[c].columns:
                pr = vp_feats[c][vp_tilt_col].reindex(sc_s.index).rolling(504, min_periods=63).rank(pct=True).fillna(0.5)
                sc_s[c] = sc_s[c] + vp_tilt_weight * (2.0 * pr - 1.0)
    sc_np = sc_s.reindex(idx).to_numpy(dtype=np.float64)
    sv_np = np.maximum(dsv_all[cols].reindex(idx).to_numpy(dtype=np.float64), 0.035)

    r_full = rets_all[cols].fillna(0.0)
    rv5 = (r_full.ewm(span=5, min_periods=3).std() * math.sqrt(252.0)).reindex(idx).to_numpy(dtype=np.float64)
    rv21 = (r_full.ewm(span=21, min_periods=10).std() * math.sqrt(252.0)).reindex(idx).to_numpy(dtype=np.float64)
    rv_shock = np.maximum(np.maximum(rv5, rv21), 0.05)

    # Rolling 63d correlation matrix (used only for corr_mv mode)
    need_cov = alloc_mode in ("corr_mv", "top2_eqrisk", "top2_split", "top3_invdsv", "top2_score", "top3_score")
    if need_cov:
        r_idx = r_full.reindex(idx)
        # Fast causal EWMA covariance matrix (span=63)
        ew_r = r_idx.ewm(span=63, min_periods=21).cov()
        cov_np = np.zeros((n, nc, nc), dtype=np.float64)
        for j in range(nc):
            cov_np[:, j, j] = (sv_np[:, j] ** 2)
        # Pull correlation from pandas ewm cov
        ew_vals = ew_r.to_numpy(dtype=np.float64).reshape(n, nc, nc)
        for t in range(n):
            C = ew_vals[t]
            if not np.all(np.isfinite(C)):
                continue
            d_std = np.sqrt(np.maximum(np.diag(C), 1e-10))
            corr = np.clip(C / np.outer(d_std, d_std), -0.95, 0.95)
            np.fill_diagonal(corr, 1.0)
            cov_np[t] = corr * np.outer(sv_np[t], sv_np[t])
    else:
        cov_np = None

    # PE_50 multiplier
    pe_mult = np.ones((n, nc), dtype=np.float64)
    if use_pe50:
        for j, c in enumerate(cols):
            pr = pe50_all[c].reindex(rets_all.index).rolling(504, min_periods=63).rank(pct=True).fillna(0.5)
            pe_mult[:, j] = np.clip(
                (1.0 + pe_span) - (2.0 * pe_span) * pr.reindex(idx).to_numpy(dtype=np.float64),
                1.0 - pe_span,
                1.0 + pe_span,
            )

    # Volume Profile multiplier (strictly causal 504d rolling rank pct)
    vp_mult = np.ones((n, nc), dtype=np.float64)
    if vp_feats is not None and vp_mult_col is not None:
        for j, c in enumerate(cols):
            if c in vp_feats and vp_mult_col in vp_feats[c].columns:
                raw_s = vp_feats[c][vp_mult_col].reindex(rets_all.index)
                # Pre-normalized columns in [0,1] can still be ranked causally
                pr = raw_s.rolling(504, min_periods=63).rank(pct=True).fillna(0.5).reindex(idx).to_numpy(dtype=np.float64)
                centered = (2.0 * pr - 1.0) * vp_mult_sign
                vp_mult[:, j] = np.clip(1.0 + vp_mult_span * centered, 1.0 - vp_mult_span, 1.0 + vp_mult_span)

    # Volume Profile arrays for structural gates
    vp_below_val = np.zeros((n, nc), dtype=np.float64)
    vp_above_vah = np.zeros((n, nc), dtype=np.float64)
    vp_poc_tr = np.zeros((n, nc), dtype=np.float64)
    vp_rvol = np.ones((n, nc), dtype=np.float64)
    vp_climax_up = np.zeros((n, nc), dtype=np.float64)
    vp_climax_dn = np.zeros((n, nc), dtype=np.float64)
    vp_below_val126 = np.zeros((n, nc), dtype=np.float64)
    if vp_feats is not None:
        for j, c in enumerate(cols):
            if c in vp_feats:
                vf = vp_feats[c].reindex(idx)
                vp_below_val[:, j] = vf["vp_below_val_63"].fillna(0.0).to_numpy()
                vp_above_vah[:, j] = vf["vp_above_vah_63"].fillna(0.0).to_numpy()
                vp_poc_tr[:, j] = vf["vp_poc_trend_63"].fillna(0.0).to_numpy()
                vp_rvol[:, j] = vf["rvol_1_63"].fillna(1.0).to_numpy()
                vp_climax_up[:, j] = vf["climax_up"].fillna(0.0).to_numpy()
                vp_climax_dn[:, j] = vf["climax_dn"].fillna(0.0).to_numpy()
                vp_below_val126[:, j] = vf["vp_below_val_126"].fillna(0.0).to_numpy()

    # Regime multipliers (exact Stage 10 for RSP = index 0)
    vix_t = X_full["vix_term_3m_1m"].reindex(idx).to_numpy(dtype=np.float64)
    vx_c = X_full["vx_contango_pct"].reindex(idx).to_numpy(dtype=np.float64)
    vix_l = X_full["vix"].reindex(idx).to_numpy(dtype=np.float64)
    kn_vp = X_full["kn_ew_vol_pct_3y"].reindex(idx).to_numpy(dtype=np.float64)
    fl_br = X_full["flow_vwap_breadth_126"].reindex(idx).to_numpy(dtype=np.float64)

    risk_r = r_full.reindex(idx).to_numpy(dtype=np.float64)
    cash_r = cash_ret.reindex(idx).fillna(0.0).to_numpy(dtype=np.float64)

    weights = np.zeros((n, nc), dtype=np.float64)
    eq_hist = np.ones(n, dtype=np.float64)
    eq = 1.0
    cur_w = np.zeros(nc, dtype=np.float64)
    asset_px = np.ones(nc, dtype=np.float64)
    entry_peak_px = np.ones(nc, dtype=np.float64)
    stop_cd = np.zeros(nc, dtype=int)
    active_w_raw = np.zeros(nc, dtype=np.float64)
    dd_cd = 0
    in_dd_brake = False
    n_stops = 0
    n_dd_brakes = 0

    d_spread = (borrow_spread_bps * 1e-4) / 252.0
    tx_rate = cost_bps * 1e-4

    def _asset_raw_wt(t: int, j: int, bs: float) -> float:
        if bs <= entry_thr:
            return 0.0
        frac = float(np.clip((bs - entry_thr) / max(high_thr - entry_thr, 0.10), 0.0, 1.8))
        conv = float(np.clip(0.45 + 1.55 * (frac ** 1.35), 0.35, 2.25))
        rm = 1.0
        if j == 0:  # RSP regime multiplier (exact Stage 10)
            vt = vx_c[t] if np.isfinite(vx_c[t]) else vix_t[t]
            if np.isfinite(vt):
                rm *= 0.35 if vt < -0.02 else (1.20 if vt > 0.05 else 1.0)
            if np.isfinite(kn_vp[t]):
                rm *= 0.60 if kn_vp[t] > 0.85 else (1.15 if kn_vp[t] < 0.35 else 1.0)
            if np.isfinite(fl_br[t]) and fl_br[t] > 0.60:
                rm *= 1.12
            if np.isfinite(vix_l[t]) and vix_l[t] > 32.0:
                rm *= 0.55
        if vp_gate_mode in ("no_below_val", "combo_gate"):
            if vp_below_val[t, j] > 0.5 and vp_poc_tr[t, j] < 0.0:
                rm *= 0.50
        if vp_gate_mode in ("vah_boost", "combo_gate"):
            if vp_above_vah[t, j] > 0.5 and vp_rvol[t, j] > 1.15:
                rm *= 1.15
        cap_w = max_gross if j < n_core else extra_cap
        return float(np.clip((target_dvol / float(sv_np[t, j])) * conv * rm, 0.0, cap_w))

    def _compute_desired_weights(t: int) -> np.ndarray:
        out = np.zeros(nc, dtype=np.float64)
        row = sc_np[t]
        if not np.any(np.isfinite(row)):
            return out
        # Available assets (respect per-asset stop cooldown)
        avail = stop_cd == 0
        core_scores = np.array([
            row[j] if (avail[j] and np.isfinite(row[j])) else -999.0 for j in range(n_core)
        ])
        ext_scores = np.array([
            row[j] if (avail[j] and np.isfinite(row[j])) else -999.0 for j in range(n_core, nc)
        ])

        if extra_cols and extra_mode == "cash_fallback":
            core_pos = [j for j in range(n_core) if core_scores[j] > entry_thr]
            if core_pos:
                cand_idx = core_pos
            else:
                ext_pos = [n_core + k for k in range(len(extra_cols)) if ext_scores[k] > entry_thr]
                cand_idx = ext_pos
        else:
            cand_idx = [j for j in range(nc) if avail[j] and np.isfinite(row[j]) and row[j] > entry_thr]

        if not cand_idx:
            return out
        cand_idx = sorted(cand_idx, key=lambda j: float(row[j]), reverse=True)

        if alloc_mode == "single":
            j0 = cand_idx[0]
            out[j0] = _asset_raw_wt(t, j0, float(row[j0]))
            return out

        if alloc_mode == "top2_gap":
            j0 = cand_idx[0]
            if len(cand_idx) == 1 or (float(row[j0]) - float(row[cand_idx[1]])) >= gap_thr:
                out[j0] = _asset_raw_wt(t, j0, float(row[j0]))
                return out
            use = cand_idx[:2]
            ex = np.array([max(float(row[j]) - entry_thr, 1e-4) ** score_power for j in use])
            shares = ex / ex.sum()
            base_w = _asset_raw_wt(t, j0, float(row[j0]))
            for s, j in zip(shares, use):
                cap_w = max_gross if j < n_core else extra_cap
                out[j] = min(s * base_w * (sv_np[t, j0] / sv_np[t, j]), cap_w)
            tot = float(out.sum())
            if tot > max_gross:
                out *= max_gross / tot
            return out

        if alloc_mode in ("top2_split", "top2_score", "top2_eqrisk", "top3_score", "top3_invdsv", "indep_sleeves"):
            k = 2 if alloc_mode.startswith("top2") else min(3, len(cand_idx))
            use = cand_idx[:k]
            if len(use) == 1:
                j0 = use[0]
                out[j0] = _asset_raw_wt(t, j0, float(row[j0]))
                return out

            if alloc_mode == "indep_sleeves":
                for j in use:
                    out[j] = _asset_raw_wt(t, j, float(row[j]))
                tot = float(out.sum())
                if tot > max_gross:
                    out *= max_gross / tot
                return out

            # Risk budget anchored to Top-1 conviction-scaled vol target (apples-to-apples!)
            j0 = use[0]
            w0_solo = _asset_raw_wt(t, j0, float(row[j0]))
            if alloc_mode == "top2_split":
                shares = np.array([split_ratio, 1.0 - split_ratio], dtype=np.float64)
            elif alloc_mode in ("top2_eqrisk", "top3_invdsv"):
                shares = np.ones(len(use), dtype=np.float64) / len(use)
            else:
                ex = np.array([max(float(row[j]) - entry_thr, 1e-4) ** score_power for j in use])
                shares = ex / ex.sum()

            # Target total asset vol = w0_solo * dsv[j0], then rescale by diversification benefit
            raw_unit = np.array([shares[idx_k] / sv_np[t, j] for idx_k, j in enumerate(use)])
            port_v_unit = math.sqrt(max(float(raw_unit @ cov_np[t][np.ix_(use, use)] @ raw_unit), 1e-8))
            target_pv = w0_solo * sv_np[t, j0]
            w_sub = raw_unit * (target_pv / port_v_unit)
            for idx_k, j in enumerate(use):
                cap_w = max_gross if j < n_core else extra_cap
                out[j] = min(float(w_sub[idx_k]), cap_w)
            tot = float(out.sum())
            if tot > max_gross:
                out *= max_gross / tot
            return out

        if alloc_mode == "corr_mv":
            use = cand_idx[: min(4, len(cand_idx))]
            if len(use) == 1:
                j0 = use[0]
                out[j0] = _asset_raw_wt(t, j0, float(row[j0]))
                return out
            mu = np.array([max(float(row[j]) - entry_thr, 0.0) for j in use], dtype=np.float64)
            C = cov_np[t][np.ix_(use, use)].copy()
            # Light shrinkage toward diagonal for stability
            C_sh = 0.70 * C + 0.30 * np.diag(np.diag(C))
            try:
                w_raw = np.linalg.solve(C_sh, mu)
            except np.linalg.LinAlgError:
                w_raw = mu / np.maximum(np.diag(C_sh), 1e-6)
            w_raw = np.maximum(w_raw, 0.0)
            if float(w_raw.sum()) <= 1e-8:
                j0 = use[0]
                out[j0] = _asset_raw_wt(t, j0, float(row[j0]))
                return out
            # Match Top-1 conviction vol target (with slight diversification upside)
            j0 = use[0]
            target_pv = _asset_raw_wt(t, j0, float(row[j0])) * sv_np[t, j0]
            pv = math.sqrt(max(float(w_raw @ C @ w_raw), 1e-8))
            w_sub = w_raw * (target_pv / pv)
            for idx_k, j in enumerate(use):
                cap_w = max_gross if j < n_core else extra_cap
                out[j] = min(float(w_sub[idx_k]), cap_w)
            tot = float(out.sum())
            if tot > max_gross:
                out *= max_gross / tot
            return out

        raise ValueError(f"Unknown alloc_mode: {alloc_mode}")

    for t in range(n):
        asset_px *= np.maximum(1.0 + risk_r[t], 0.1)
        if t > 0:
            cw = 1.0 - float(np.sum(cur_w))
            pr = float(np.dot(cur_w, risk_r[t])) + cw * float(cash_r[t]) - max(-cw, 0.0) * d_spread
            eq *= max(1.0 + pr, 0.01)
        eq_hist[t] = eq
        ref_peak = max(float(np.max(eq_hist[max(0, t - dd_window) : t + 1])), 1e-12)
        cur_dd = 1.0 - eq / ref_peak

        stop_cd = np.maximum(stop_cd - 1, 0)
        if dd_cd > 0:
            dd_cd -= 1

        # Update per-asset peak prices while held
        for j in range(nc):
            if cur_w[j] > 0.05 and asset_px[j] > entry_peak_px[j]:
                entry_peak_px[j] = float(asset_px[j])

        trigger = (t == 0) or (t % base_interval == 0)
        stopped_any = False
        # Per-asset trailing stop (-10%) + optional VP VAL-126 breakdown stop
        for j in range(nc):
            if cur_w[j] > 0.05 and stop_cd[j] == 0:
                pos_dd = 1.0 - float(asset_px[j]) / max(entry_peak_px[j], 1e-12)
                vp_stop = (vp_gate_mode == "poc_stop") and (pos_dd >= 0.06) and (vp_below_val126[t, j] > 0.5)
                if pos_dd >= stop_loss_pct or vp_stop:
                    active_w_raw[j] = 0.0
                    stop_cd[j] = max(1, stop_cooldown)
                    stopped_any = True
                    n_stops += 1

        if trigger:
            des = _compute_desired_weights(t)
            # In single mode, mirror Stage 10 exactly: only overwrite if not stopped out globally
            if alloc_mode == "single":
                if not np.any(stop_cd > 0):
                    active_w_raw = des
            else:
                active_w_raw = des
        elif stopped_any and alloc_mode == "single":
            active_w_raw[:] = 0.0

        # Apply gap-vol cap, DD brake hysteresis, PE_50, VP mult, climax cut
        w_new = np.zeros(nc, dtype=np.float64)
        if cur_dd >= dd_stop_frac * dd_budget:
            if not in_dd_brake:
                n_dd_brakes += 1
            in_dd_brake = True
            dd_cd = dd_cooldown
            dd_scale = 0.0
        elif in_dd_brake:
            if cur_dd >= dd_release_frac * dd_budget:
                dd_scale = 0.0
            else:
                in_dd_brake = False
                if dd_cd > 0:
                    dd_scale = 0.20
                elif cur_dd > 0.30 * dd_budget:
                    cush = max(dd_budget - cur_dd, 0.0) / dd_budget
                    dd_scale = float(np.clip((cush / 0.70) ** 1.15, 0.05, 1.0))
                else:
                    dd_scale = 1.0
        elif dd_cd > 0:
            dd_scale = 0.20
        elif cur_dd > 0.30 * dd_budget:
            cush = max(dd_budget - cur_dd, 0.0) / dd_budget
            dd_scale = float(np.clip((cush / 0.70) ** 1.15, 0.05, 1.0))
        else:
            dd_scale = 1.0

        if dd_scale > 0.0:
            for j in range(nc):
                if stop_cd[j] == 0 and active_w_raw[j] > 0.0:
                    v_sh = float(rv_shock[t, j])
                    wt = min(float(active_w_raw[j]), gap_vol_cap / max(v_sh, 0.05))
                    if cur_dd > 0.30 * dd_budget and dd_cd == 0 and not in_dd_brake:
                        wt = min(wt * dd_scale, max((dd_budget - cur_dd) * 3.2, 0.05) / max(v_sh, 0.05))
                    else:
                        wt *= dd_scale
                    wt *= pe_mult[t, j] * vp_mult[t, j]
                    if vp_gate_mode in ("climax_cut", "combo_gate"):
                        if vp_climax_up[t, j] > 0.5 or vp_climax_dn[t, j] > 0.5:
                            wt *= 0.50
                    cap_w = max_gross if j < n_core else extra_cap
                    w_new[j] = float(np.clip(wt, 0.0, cap_w))
            tot_w = float(np.sum(w_new))
            if tot_w > max_gross:
                w_new *= max_gross / tot_w

        if (not trigger) and (not stopped_any) and float(np.sum(np.abs(w_new - cur_w))) < 0.08 and float(np.sum(w_new)) > 0.0:
            w_new = cur_w.copy()

        # Reset entry peak for newly entered positions
        for j in range(nc):
            if w_new[j] > 0.05 and cur_w[j] <= 0.05:
                entry_peak_px[j] = float(asset_px[j])

        trade_l1 = float(np.sum(np.abs(w_new - cur_w)))
        eq *= max(1.0 - trade_l1 * tx_rate, 0.01)
        cur_w = w_new
        weights[t] = cur_w

    w_df = pd.DataFrame(weights, index=idx, columns=cols)
    rb = run_custom_backtest(w_df, rets_all[cols], cash_ret, spy_orig, cost_bps, borrow_spread_bps, max_gross=max_gross)
    rb["weights_df"] = w_df
    rb["daily_net"] = rb["equity"].pct_change().fillna(0.0).to_numpy()
    rb["n_stops"] = n_stops
    rb["n_dd_brakes"] = n_dd_brakes
    rb["avg_n_assets"] = round(float((w_df > 0.05).sum(axis=1).mean()), 2)
    rb["cash_pct"] = round(float((w_df.sum(axis=1) <= 0.05).mean() * 100.0), 1)
    rb["extra_pct"] = round(float((w_df[extra_cols].sum(axis=1) > 0.05).mean() * 100.0), 1) if extra_cols else 0.0
    for yr in [2008, 2018, 2020, 2022, 2024, 2026]:
        ey = rb["equity"].loc[f"{yr}-01-01":f"{yr}-12-31"]
        rb[f"ret_{yr}"] = round(float((ey.iloc[-1] / ey.iloc[0] - 1.0) * 100.0), 1) if len(ey) >= 2 else 0.0
    return rb


def _eval_row(
    name: str,
    rb: dict[str, Any],
    cols: list[str],
    rets_all: pd.DataFrame,
    cash_ret: pd.Series,
    spy_orig: pd.Series,
    base_ret: np.ndarray | None,
    base_srt: float | None,
    rf_arr: np.ndarray,
) -> dict[str, Any]:
    m = rb["metrics"]
    w = rb["weights_df"]
    m_0816 = run_custom_backtest(w.loc["2008-01-02":"2016-12-31"], rets_all[cols], cash_ret, spy_orig, 5.0, 100.0)["metrics"]
    m_1726 = run_custom_backtest(w.loc["2017-01-01":"2026-12-23"], rets_all[cols], cash_ret, spy_orig, 5.0, 100.0)["metrics"]
    m_1526 = run_custom_backtest(w.loc["2015-01-01":"2026-12-23"], rets_all[cols], cash_ret, spy_orig, 5.0, 100.0)["metrics"]
    m_10b = run_custom_backtest(w, rets_all[cols], cash_ret, spy_orig, 10.0, 100.0)["metrics"]
    if base_ret is None:
        d_srt, p_val = 0.0, 1.0
    else:
        _, p_val, _, _ = _block_bootstrap_diff(rb["daily_net"], base_ret, rf_arr, B=2000, block=21, seed=42)
        d_srt = round(m["sortino"] - base_srt, 3)
    return {
        "variant": name,
        "SRt_08_26": m["sortino"],
        "d_SRt": d_srt,
        "p_vs_base": round(p_val, 4),
        "Shp": m["sharpe"],
        "CAGR": round(m["cagr"] * 100.0, 2),
        "MaxDD": round(m["max_dd"] * 100.0, 2),
        "Calmar": round(m["cagr"] / max(abs(m["max_dd"]), 1e-6), 2),
        "SRt_08_16": m_0816["sortino"],
        "SRt_17_26": m_1726["sortino"],
        "SRt_15_26": m_1526["sortino"],
        "SRt_10bps": m_10b["sortino"],
        "Turn": m["ann_turnover"],
        "AvgN": rb["avg_n_assets"],
        "Cash_%": rb["cash_pct"],
        "Stops": rb["n_stops"],
        "DDBrk": rb["n_dd_brakes"],
        "R2008": rb["ret_2008"],
        "R2018": rb["ret_2018"],
        "R2020": rb["ret_2020"],
        "R2022": rb["ret_2022"],
        "R2026": rb["ret_2026"],
    }


def _build_augmented_macro_ridge(
    sym: str,
    ret: pd.Series,
    cash_ret: pd.Series,
    X_macro: pd.DataFrame,
    vp_df: pd.DataFrame,
    grid: pd.DatetimeIndex,
    horizon: int = 21,
    refit: int = 63,
    min_train: int = 378,
) -> tuple[pd.Series, pd.Series]:
    """Compare MacroRidge(alpha=200) WITHOUT vs WITH per-asset Volume Profile features."""
    ex_r = ret.fillna(0.0) - cash_ret.fillna(0.0)
    fwd = (1.0 + ex_r).rolling(horizon).apply(np.prod, raw=True).shift(-horizon) - 1.0
    r63 = (1.0 + ex_r).rolling(63, min_periods=21).apply(np.prod, raw=True) - 1.0
    r126 = (1.0 + ex_r).rolling(126, min_periods=42).apply(np.prod, raw=True) - 1.0
    rv21 = ex_r.ewm(span=21, min_periods=10).std() * math.sqrt(252.0)
    own_df = pd.DataFrame({f"{sym}_r63": r63, f"{sym}_r126": r126, f"{sym}_rv21": rv21}, index=grid)

    vp_cols = [
        "vp_pos_poc_63", "vp_va_pos_63", "vp_va_width_63", "vp_entropy_63",
        "vp_skew_63", "vp_dens_63", "vp_poc_trend_63", "vwap_dist_63",
        "cmf_63", "up_dn_vol_63", "pv_corr_63", "amihud_z21",
    ]
    X_base = pd.concat([X_macro, own_df], axis=1).reindex(grid)
    X_aug = pd.concat([X_base, vp_df[vp_cols].reindex(grid).add_prefix(f"{sym}_")], axis=1)

    out = []
    for X in (X_base, X_aug):
        X_np = X.to_numpy(dtype=np.float64)
        y_np = fwd.to_numpy(dtype=np.float64)
        n = len(grid)
        preds = np.full(n, np.nan, dtype=np.float64)
        valid_mask = X.notna().sum(axis=1) > 10
        first_valid = int(np.argmax(valid_mask.to_numpy() & np.isfinite(ret.to_numpy())))
        start_t = max(first_valid + min_train, int(grid.searchsorted(pd.Timestamp("2008-01-02"))))
        for t in range(start_t, n, refit):
            tr_end = t - horizon
            if tr_end <= first_valid + 126:
                continue
            X_tr = X_np[first_valid:tr_end]
            y_tr = y_np[first_valid:tr_end]
            ok = np.isfinite(y_tr)
            if ok.sum() < 180:
                continue
            X_tr = X_tr[ok]
            y_tr = y_tr[ok]
            good_c = np.sum(np.isfinite(X_tr), axis=0) >= 60
            if good_c.sum() < 5:
                continue
            X_tr_g = X_tr[:, good_c]
            med = np.nanmedian(X_tr_g, axis=0)
            X_tr_g = np.where(np.isfinite(X_tr_g), X_tr_g, med)
            mu = X_tr_g.mean(axis=0)
            sd = np.where(X_tr_g.std(axis=0) < 1e-8, 1.0, X_tr_g.std(axis=0))
            X_tr_z = np.clip((X_tr_g - mu) / sd, -4.0, 4.0)
            y_tr_z = y_tr / max(float(np.std(y_tr)), 1e-6)
            mdl = Ridge(alpha=200.0)
            mdl.fit(X_tr_z, y_tr_z)
            te_end = min(t + refit, n)
            X_te_g = X_np[t:te_end, good_c]
            X_te_g = np.where(np.isfinite(X_te_g), X_te_g, med)
            X_te_z = np.clip((X_te_g - mu) / sd, -4.0, 4.0)
            preds[t:te_end] = mdl.predict(X_te_z)
        out.append(pd.Series(preds, index=grid, name=sym))
    return out[0], out[1]


# =============================================================================
# MAIN
# =============================================================================
def main() -> int:
    t0 = time.time()
    ds = pd.read_pickle(DATA_DIR / "feature_dataset.pkl")
    s6 = pd.read_pickle(DATA_DIR / "stage6_outputs.pkl")
    rets, cash_ret, X_full = ds["returns"], ds["cash_ret"], ds["features"]
    grid = rets.index
    idx08 = rets.loc["2008-01-02":].index
    rf_arr = cash_ret.reindex(idx08).fillna(0.0).to_numpy(dtype=np.float64)

    macro_blocks = ["macro_pmi_earn", "rates_liq_credit", "commodities_fx", "vol_contango", "granger"]
    macro_cols = [c for bk in macro_blocks for c in ds["blocks"][bk].columns if c in X_full.columns]
    macro_cols = list(dict.fromkeys(macro_cols))
    X_macro = X_full[macro_cols].apply(pd.to_numeric, errors="coerce")

    core_syms = ["RSP", "GLD", "TLT"]
    ext_syms = ["XLE", "QQQ", "IWM", "EEM", "IEF", "TIP", "UUP", "DBC", "SLV", "XLP", "XLU", "XLV"]
    all_syms = core_syms + ext_syms

    rets_all = pd.DataFrame(index=grid)
    pe50_all = pd.DataFrame(index=grid)
    dsv_all = s6["ssm_dsv"].rename(columns={"SPY": "RSP"}).reindex(grid).copy()
    scores_all = s6["preds"]["Blend_Champ+MoESoft"].rename(columns={"SPY": "RSP"}).reindex(grid).copy()

    print(f"[1/5] Loading {len(all_syms)} ETFs, computing PE_50 & causal MacroRidge signals...")
    for sym in all_syms:
        r_s = _read_tr_ret(sym, grid)
        px_s = _read_tr_px(sym, grid)
        rets_all[sym] = r_s
        if sym in core_syms:
            # Exact Stage 10 core price/return alignment
            if sym == "RSP":
                px_c = (1.0 + r_s.fillna(0.0)).cumprod()
            else:
                px_c = ds["prices"][sym].reindex(grid)
                rets_all[sym] = rets[sym]
            pe50_all[sym] = rolling_price_perm_entropy(px_c, 50, 3)
        else:
            pe50_all[sym] = rolling_price_perm_entropy(px_s, 50, 3)
            dn_r = np.minimum(r_s.fillna(0.0) - cash_ret.fillna(0.0), 0.0)
            dsv_all[sym] = (dn_r.ewm(span=63, min_periods=21).std() * math.sqrt(252.0) * math.sqrt(2.0)).clip(lower=0.035)
            sc_m, _ = _build_candidate_signals(sym, r_s, px_s, cash_ret, X_macro, grid)
            scores_all[sym] = sc_m

    # Verify exact Stage 10 champion reproduction!
    rb_check_s10 = simulate_multi_asset_hyst60(
        scores_all, dsv_all, rets_all, cash_ret, X_full, pe50_all, rets["SPY"],
        extra_cols=["XLE"], mode="cash_fallback",
    )
    rb_base = simulate_stage11(
        scores_all, dsv_all, rets_all, cash_ret, X_full, pe50_all, rets["SPY"],
        core_cols=core_syms, extra_cols=["XLE"], extra_mode="cash_fallback", alloc_mode="single",
    )
    print(f"  Stage 10 ref:  Sortino={rb_check_s10['metrics']['sortino']:.3f} Shp={rb_check_s10['metrics']['sharpe']:.3f} CAGR={rb_check_s10['metrics']['cagr']*100:.2f}% MaxDD={rb_check_s10['metrics']['max_dd']*100:.2f}%")
    print(f"  Stage 11 base: Sortino={rb_base['metrics']['sortino']:.3f} Shp={rb_base['metrics']['sharpe']:.3f} CAGR={rb_base['metrics']['cagr']*100:.2f}% MaxDD={rb_base['metrics']['max_dd']*100:.2f}%")
    base_ret = rb_base["daily_net"]
    base_srt = rb_base["metrics"]["sortino"]

    # -------------------------------------------------------------------------
    # PART A: VOLUME PROFILE ENGINE & STANDALONE IC AUDIT
    # -------------------------------------------------------------------------
    print(f"\n[2/5] Computing strictly causal OHLCV Volume Profiles (W=50,63,126; 40 bins)...")
    t_vp = time.time()
    vp_feats: dict[str, pd.DataFrame] = {}
    for sym in all_syms:
        ohlcv = _read_tr_ohlcv(sym, grid)
        vp_feats[sym] = compute_volume_profile_features(ohlcv, windows=(50, 63, 126), n_bins=40, va_pct=0.70)
    print(f"  Computed Volume Profiles for {len(all_syms)} ETFs ({vp_feats['RSP'].shape[1]} features each) in {time.time() - t_vp:.1f}s")

    m_all = grid >= pd.Timestamp("2008-01-02")
    m_0816 = (grid >= pd.Timestamp("2008-01-02")) & (grid <= pd.Timestamp("2016-12-31"))
    m_1726 = grid >= pd.Timestamp("2017-01-01")

    audit_cols = [
        "vp_pos_poc_50", "vp_pos_poc_63", "vp_pos_poc_126",
        "vp_va_pos_63", "vp_va_pos_126", "vp_va_width_63",
        "vp_entropy_50", "vp_entropy_63", "vp_entropy_126",
        "vp_skew_63", "vp_dens_63", "vp_poc_trend_63",
        "vwap_dist_21", "vwap_dist_63", "vwap_dist_126",
        "cmf_21", "cmf_63", "obv_z21", "rvol_5_63",
        "up_dn_vol_63", "pv_corr_63", "amihud_z21", "vp_comp_bull",
    ]
    ic_rows = []
    from scipy.stats import t as t_dist
    for col in audit_cols:
        r_ret_list, t_ret_list = [], []
        r_dsv_list, t_dsv_list = [], []
        per_asset = {}
        r_0816_list, r_1726_list = [], []
        for sym in ["RSP", "GLD", "TLT", "XLE"]:
            ex_r = rets_all[sym].fillna(0.0) - cash_ret.fillna(0.0)
            fwd_r = (1.0 + ex_r).rolling(21).apply(np.prod, raw=True).shift(-21) - 1.0
            fwd_dsv = np.minimum(ex_r, 0.0).rolling(21).std().shift(-21) * math.sqrt(252.0) * math.sqrt(2.0)
            f_s = vp_feats[sym][col]
            ic_r, ts_r = _eval_ic_pair(f_s, fwd_r, m_all)
            ic_v, ts_v = _eval_ic_pair(f_s, fwd_dsv, m_all)
            ic_1, _ = _eval_ic_pair(f_s, fwd_r, m_0816)
            ic_2, _ = _eval_ic_pair(f_s, fwd_r, m_1726)
            r_ret_list.append(ic_r); t_ret_list.append(ts_r)
            r_dsv_list.append(ic_v); t_dsv_list.append(ts_v)
            r_0816_list.append(ic_1); r_1726_list.append(ic_2)
            per_asset[sym] = round(ic_r, 4)
        mean_t_ret = float(np.nanmean(t_ret_list) * math.sqrt(4.0))
        mean_t_dsv = float(np.nanmean(t_dsv_list) * math.sqrt(4.0))
        p_ret = float(2.0 * t_dist.sf(abs(mean_t_ret), df=800))
        p_dsv = float(2.0 * t_dist.sf(abs(mean_t_dsv), df=800))
        ic_rows.append({
            "feature": col,
            "IC_ret_mean": round(float(np.nanmean(r_ret_list)), 4),
            "IC_ret_0816": round(float(np.nanmean(r_0816_list)), 4),
            "IC_ret_1726": round(float(np.nanmean(r_1726_list)), 4),
            "p_ret": round(p_ret, 4),
            "IC_RSP": per_asset["RSP"],
            "IC_GLD": per_asset["GLD"],
            "IC_TLT": per_asset["TLT"],
            "IC_XLE": per_asset["XLE"],
            "IC_dsv_mean": round(float(np.nanmean(r_dsv_list)), 4),
            "p_dsv": round(p_dsv, 4),
        })
    ic_df = pd.DataFrame(ic_rows)
    ic_df["q_ret"] = np.round(_bh_fdr(ic_df["p_ret"].to_numpy()), 4)
    ic_df["q_dsv"] = np.round(_bh_fdr(ic_df["p_dsv"].to_numpy()), 4)
    ic_df = ic_df.sort_values("IC_ret_mean", key=np.abs, ascending=False)
    ic_df.to_csv(RES_DIR / "stage11_volume_profile_ic.csv", index=False)
    print("\n=== Part A: Volume Profile Standalone OOS Rank IC (21d fwd, RSP/GLD/TLT/XLE) ===")
    print(ic_df.to_string(index=False))

    # -------------------------------------------------------------------------
    # PART B: MULTI-ASSET SIMULTANEOUS ALLOCATION SHOOTOUT
    # -------------------------------------------------------------------------
    print("\n[3/5] Running Part B: Multi-Asset Simultaneous Allocation Shootout...")
    ma_specs: list[tuple[str, dict[str, Any]]] = [
        ("BASE_S10_Single", dict(core_cols=core_syms, extra_cols=["XLE"], extra_mode="cash_fallback", alloc_mode="single")),
        ("MA_CoreOnly_Single", dict(core_cols=core_syms, extra_cols=[], extra_mode="cash_fallback", alloc_mode="single")),
        # Core 3 (+XLE cash fallback) simultaneous allocators
        ("MA_Top2_Split_65_35", dict(core_cols=core_syms, extra_cols=["XLE"], extra_mode="cash_fallback", alloc_mode="top2_split", split_ratio=0.65)),
        ("MA_Top2_Split_50_50", dict(core_cols=core_syms, extra_cols=["XLE"], extra_mode="cash_fallback", alloc_mode="top2_split", split_ratio=0.50)),
        ("MA_Top2_ScoreW_p1", dict(core_cols=core_syms, extra_cols=["XLE"], extra_mode="cash_fallback", alloc_mode="top2_score", score_power=1.0)),
        ("MA_Top2_ScoreW_p2", dict(core_cols=core_syms, extra_cols=["XLE"], extra_mode="cash_fallback", alloc_mode="top2_score", score_power=2.0)),
        ("MA_Top2_EqRisk", dict(core_cols=core_syms, extra_cols=["XLE"], extra_mode="cash_fallback", alloc_mode="top2_eqrisk")),
        ("MA_Top2_Gap015", dict(core_cols=core_syms, extra_cols=["XLE"], extra_mode="cash_fallback", alloc_mode="top2_gap", gap_thr=0.15)),
        ("MA_Top2_Gap025", dict(core_cols=core_syms, extra_cols=["XLE"], extra_mode="cash_fallback", alloc_mode="top2_gap", gap_thr=0.25)),
        ("MA_Top3_ScoreW_p1", dict(core_cols=core_syms, extra_cols=["XLE"], extra_mode="cash_fallback", alloc_mode="top3_score", score_power=1.0)),
        ("MA_Top3_ScoreW_p2", dict(core_cols=core_syms, extra_cols=["XLE"], extra_mode="cash_fallback", alloc_mode="top3_score", score_power=2.0)),
        ("MA_Top3_InvDSV", dict(core_cols=core_syms, extra_cols=["XLE"], extra_mode="cash_fallback", alloc_mode="top3_invdsv")),
        ("MA_CorrMV_Core", dict(core_cols=core_syms, extra_cols=["XLE"], extra_mode="cash_fallback", alloc_mode="corr_mv")),
        ("MA_IndepSleeves_Core", dict(core_cols=core_syms, extra_cols=["XLE"], extra_mode="cash_fallback", alloc_mode="indep_sleeves")),
        # Core + XLE competing directly
        ("MA_4A_Top2_ScoreW", dict(core_cols=core_syms, extra_cols=["XLE"], extra_mode="full", alloc_mode="top2_score", score_power=1.0)),
        ("MA_4A_Top3_ScoreW", dict(core_cols=core_syms, extra_cols=["XLE"], extra_mode="full", alloc_mode="top3_score", score_power=1.0)),
        ("MA_4A_CorrMV", dict(core_cols=core_syms, extra_cols=["XLE"], extra_mode="full", alloc_mode="corr_mv")),
        # Expanded Multi-Asset Universes (Cash-Fallback Baskets!)
        ("MA_CF_Real_Top2", dict(core_cols=core_syms, extra_cols=["XLE", "DBC", "SLV"], extra_mode="cash_fallback", alloc_mode="top2_score")),
        ("MA_CF_Def_Top2", dict(core_cols=core_syms, extra_cols=["IEF", "TIP", "UUP"], extra_mode="cash_fallback", alloc_mode="top2_score")),
        ("MA_CF_Sec_Top2", dict(core_cols=core_syms, extra_cols=["XLE", "XLP", "XLU", "XLV"], extra_mode="cash_fallback", alloc_mode="top2_score")),
        ("MA_CF_RiskOn_Top2", dict(core_cols=core_syms, extra_cols=["QQQ", "IWM", "EEM"], extra_mode="cash_fallback", alloc_mode="top2_score")),
        ("MA_CF_All12_Single", dict(core_cols=core_syms, extra_cols=ext_syms, extra_mode="cash_fallback", alloc_mode="single")),
        ("MA_CF_All12_Top2", dict(core_cols=core_syms, extra_cols=ext_syms, extra_mode="cash_fallback", alloc_mode="top2_score")),
        # Expanded Multi-Asset Universes (Full Compete)
        ("MA_Full_Core+Sec_Top2", dict(core_cols=core_syms, extra_cols=["XLE", "XLP", "XLU", "XLV"], extra_mode="full", alloc_mode="top2_score")),
        ("MA_Full_Core+Sec_Top3", dict(core_cols=core_syms, extra_cols=["XLE", "XLP", "XLU", "XLV"], extra_mode="full", alloc_mode="top3_score")),
        ("MA_Full_Core+Def_Top2", dict(core_cols=core_syms, extra_cols=["IEF", "TIP", "UUP"], extra_mode="full", alloc_mode="top2_score")),
        ("MA_Full_Core+Real_Top2", dict(core_cols=core_syms, extra_cols=["XLE", "DBC", "SLV"], extra_mode="full", alloc_mode="top2_score")),
        ("MA_Full_Core+RiskOn_Top2", dict(core_cols=core_syms, extra_cols=["QQQ", "IWM", "EEM"], extra_mode="full", alloc_mode="top2_score")),
        ("MA_Full_All15_Top2", dict(core_cols=core_syms, extra_cols=ext_syms, extra_mode="full", alloc_mode="top2_score")),
        ("MA_Full_All15_Top3", dict(core_cols=core_syms, extra_cols=ext_syms, extra_mode="full", alloc_mode="top3_score")),
        ("MA_Full_All15_CorrMV", dict(core_cols=core_syms, extra_cols=ext_syms, extra_mode="full", alloc_mode="corr_mv")),
    ]
    ma_rows = []
    ma_cache: dict[str, dict[str, Any]] = {}
    for name, kw in ma_specs:
        rb = simulate_stage11(scores_all, dsv_all, rets_all, cash_ret, X_full, pe50_all, rets["SPY"], **kw)
        cols_use = list(kw["core_cols"]) + list(kw["extra_cols"])
        is_base = name == "BASE_S10_Single"
        ma_rows.append(_eval_row(name, rb, cols_use, rets_all, cash_ret, rets["SPY"], None if is_base else base_ret, None if is_base else base_srt, rf_arr))
        ma_cache[name] = kw
    ma_df = pd.DataFrame(ma_rows).sort_values("SRt_08_26", ascending=False)
    ma_df.to_csv(RES_DIR / "stage11_multi_asset_shootout.csv", index=False)
    print("\n=== Part B: Multi-Asset Simultaneous Allocation Shootout ===")
    print(ma_df.to_string(index=False))

    # -------------------------------------------------------------------------
    # PART C: VOLUME PROFILE OVERLAYS & IN-MODEL FEATURE AUGMENTATION
    # -------------------------------------------------------------------------
    print("\n[4/5] Running Part C: Volume Profile Overlays & MacroRidge Augmentation...")
    vp_specs: list[tuple[str, dict[str, Any]]] = [
        ("BASE_S10_Single", dict()),
        ("NO_PE50_Ablation", dict(use_pe50=False)),
        # Replace PE_50 with Volume Profile multiplier (testing whether VP beats PE_50)
        ("REPL_VP_Entropy_50", dict(use_pe50=False, vp_mult_col="vp_entropy_50", vp_mult_sign=-1.0, vp_mult_span=0.30)),
        ("REPL_VP_Entropy_63", dict(use_pe50=False, vp_mult_col="vp_entropy_63", vp_mult_sign=-1.0, vp_mult_span=0.30)),
        ("REPL_VP_PosPOC_63", dict(use_pe50=False, vp_mult_col="vp_pos_poc_63", vp_mult_sign=1.0, vp_mult_span=0.30)),
        ("REPL_VP_VAPos_63", dict(use_pe50=False, vp_mult_col="vp_va_pos_63", vp_mult_sign=1.0, vp_mult_span=0.30)),
        ("REPL_VP_POCTrend_63", dict(use_pe50=False, vp_mult_col="vp_poc_trend_63", vp_mult_sign=1.0, vp_mult_span=0.30)),
        ("REPL_VP_Dens_63", dict(use_pe50=False, vp_mult_col="vp_dens_63", vp_mult_sign=1.0, vp_mult_span=0.30)),
        ("REPL_VP_CMF_63", dict(use_pe50=False, vp_mult_col="cmf_63", vp_mult_sign=1.0, vp_mult_span=0.30)),
        ("REPL_VP_CompBull", dict(use_pe50=False, vp_mult_col="vp_comp_bull", vp_mult_sign=1.0, vp_mult_span=0.30)),
        # Add Volume Profile multiplier alongside PE_50
        ("ADD_VP_Entropy_50_20", dict(vp_mult_col="vp_entropy_50", vp_mult_sign=-1.0, vp_mult_span=0.20)),
        ("ADD_VP_Entropy_63_20", dict(vp_mult_col="vp_entropy_63", vp_mult_sign=-1.0, vp_mult_span=0.20)),
        ("ADD_VP_PosPOC_63_20", dict(vp_mult_col="vp_pos_poc_63", vp_mult_sign=1.0, vp_mult_span=0.20)),
        ("ADD_VP_PosPOC_126_20", dict(vp_mult_col="vp_pos_poc_126", vp_mult_sign=1.0, vp_mult_span=0.20)),
        ("ADD_VP_VAPos_63_20", dict(vp_mult_col="vp_va_pos_63", vp_mult_sign=1.0, vp_mult_span=0.20)),
        ("ADD_VP_VAWidth_63_20", dict(vp_mult_col="vp_va_width_63", vp_mult_sign=-1.0, vp_mult_span=0.20)),
        ("ADD_VP_Dens_63_20", dict(vp_mult_col="vp_dens_63", vp_mult_sign=1.0, vp_mult_span=0.20)),
        ("ADD_VP_Skew_63_20", dict(vp_mult_col="vp_skew_63", vp_mult_sign=1.0, vp_mult_span=0.20)),
        ("ADD_VP_POCTrend_63_20", dict(vp_mult_col="vp_poc_trend_63", vp_mult_sign=1.0, vp_mult_span=0.20)),
        ("ADD_VP_VWAPDist_63_20", dict(vp_mult_col="vwap_dist_63", vp_mult_sign=1.0, vp_mult_span=0.20)),
        ("ADD_VP_VWAPDist_126_20", dict(vp_mult_col="vwap_dist_126", vp_mult_sign=1.0, vp_mult_span=0.20)),
        ("ADD_VP_CMF_63_20", dict(vp_mult_col="cmf_63", vp_mult_sign=1.0, vp_mult_span=0.20)),
        ("ADD_VP_PVCorr_63_20", dict(vp_mult_col="pv_corr_63", vp_mult_sign=1.0, vp_mult_span=0.20)),
        ("ADD_VP_Amihud_20", dict(vp_mult_col="amihud_z21", vp_mult_sign=-1.0, vp_mult_span=0.20)),
        ("ADD_VP_UpDnVol_20", dict(vp_mult_col="up_dn_vol_63", vp_mult_sign=1.0, vp_mult_span=0.20)),
        ("ADD_VP_CompBull_20", dict(vp_mult_col="vp_comp_bull", vp_mult_sign=1.0, vp_mult_span=0.20)),
        ("ADD_VP_EntDens_20", dict(vp_mult_col="vp_ent_dens", vp_mult_sign=-1.0, vp_mult_span=0.20)),
        # Risk-state VP multipliers (matching Part A FDR-significant downside-vol predictors)
        ("ADD_VP_VAPos126_20", dict(vp_mult_col="vp_va_pos_126", vp_mult_sign=1.0, vp_mult_span=0.20)),
        ("ADD_VP_VAWidth63_20", dict(vp_mult_col="vp_va_width_63", vp_mult_sign=-1.0, vp_mult_span=0.20)),
        ("ADD_VP_RVOL5_63_20", dict(vp_mult_col="rvol_5_63", vp_mult_sign=-1.0, vp_mult_span=0.20)),
        ("ADD_VP_RiskState_20", dict(vp_mult_col="vp_risk_state", vp_mult_sign=-1.0, vp_mult_span=0.20)),
        ("ADD_VP_RiskState_30", dict(vp_mult_col="vp_risk_state", vp_mult_sign=-1.0, vp_mult_span=0.30)),
        ("REPL_VP_RiskState_30", dict(use_pe50=False, vp_mult_col="vp_risk_state", vp_mult_sign=-1.0, vp_mult_span=0.30)),
        # Mean-reversion equity test (Part A showed RSP pos_poc_126 / obv_z21 negative IC)
        ("ADD_VP_PosPOC126_MR20", dict(vp_mult_col="vp_pos_poc_126", vp_mult_sign=-1.0, vp_mult_span=0.20)),
        ("ADD_VP_OBV_MR20", dict(vp_mult_col="obv_z21", vp_mult_sign=-1.0, vp_mult_span=0.20)),
        # Structural entry / risk / stop gates
        ("GATE_NoBelowVAL", dict(vp_gate_mode="no_below_val")),
        ("GATE_ClimaxCut", dict(vp_gate_mode="climax_cut")),
        ("GATE_VAHBoost", dict(vp_gate_mode="vah_boost")),
        ("GATE_POCStop", dict(vp_gate_mode="poc_stop")),
        ("GATE_Combo", dict(vp_gate_mode="combo_gate")),
        # Asset-selection score tilt
        ("TILT_PosPOC_010", dict(vp_tilt_col="vp_pos_poc_63", vp_tilt_weight=0.10)),
        ("TILT_POCTrend_010", dict(vp_tilt_col="vp_poc_trend_63", vp_tilt_weight=0.10)),
        ("TILT_CMF_010", dict(vp_tilt_col="cmf_63", vp_tilt_weight=0.10)),
        ("TILT_CompBull_010", dict(vp_tilt_col="vp_comp_bull", vp_tilt_weight=0.10)),
        ("TILT_VP_Ent_m010", dict(vp_tilt_col="vp_entropy_63", vp_tilt_weight=-0.10)),
    ]
    vp_rows = []
    for name, extra_kw in vp_specs:
        rb = simulate_stage11(
            scores_all, dsv_all, rets_all, cash_ret, X_full, pe50_all, rets["SPY"],
            core_cols=core_syms, extra_cols=["XLE"], extra_mode="cash_fallback", alloc_mode="single",
            vp_feats=vp_feats, **extra_kw,
        )
        is_base = name == "BASE_S10_Single"
        vp_rows.append(_eval_row(name, rb, core_syms + ["XLE"], rets_all, cash_ret, rets["SPY"], None if is_base else base_ret, None if is_base else base_srt, rf_arr))
    vp_df = pd.DataFrame(vp_rows).sort_values("SRt_08_26", ascending=False)
    vp_df.to_csv(RES_DIR / "stage11_volume_profile_shootout.csv", index=False)
    print("\n=== Part C1: Volume Profile Overlay Shootout ===")
    print(vp_df.to_string(index=False))

    # C2: Direct MacroRidge feature augmentation IC check
    print("\n=== Part C2: MacroRidge(alpha=200) In-Model VP Feature Augmentation (21d OOS Rank IC) ===")
    aug_rows = []
    for sym in ["RSP", "GLD", "TLT", "XLE"]:
        p_b, p_a = _build_augmented_macro_ridge(sym, rets_all[sym], cash_ret, X_macro, vp_feats[sym], grid)
        ex_r = rets_all[sym].fillna(0.0) - cash_ret.fillna(0.0)
        fwd = (1.0 + ex_r).rolling(21).apply(np.prod, raw=True).shift(-21) - 1.0
        ib, _ = _eval_ic_pair(p_b, fwd, m_all)
        ia, _ = _eval_ic_pair(p_a, fwd, m_all)
        ib1, _ = _eval_ic_pair(p_b, fwd, m_0816)
        ia1, _ = _eval_ic_pair(p_a, fwd, m_0816)
        ib2, _ = _eval_ic_pair(p_b, fwd, m_1726)
        ia2, _ = _eval_ic_pair(p_a, fwd, m_1726)
        aug_rows.append({
            "asset": sym,
            "IC_base_0826": round(ib, 4), "IC_VP_0826": round(ia, 4), "d_IC_0826": round(ia - ib, 4),
            "IC_base_0816": round(ib1, 4), "IC_VP_0816": round(ia1, 4),
            "IC_base_1726": round(ib2, 4), "IC_VP_1726": round(ia2, 4),
        })
    aug_df = pd.DataFrame(aug_rows)
    aug_df.to_csv(RES_DIR / "stage11_vp_macroridge_ic.csv", index=False)
    print(aug_df.to_string(index=False))

    # -------------------------------------------------------------------------
    # PART D: COMBINED MULTI-ASSET x VOLUME PROFILE SHOOTOUT
    # -------------------------------------------------------------------------
    print("\n[5/5] Running Part D: Combined Multi-Asset x Volume Profile Shootout...")
    top_ma_names = [r for r in ma_df["variant"].tolist() if r != "BASE_S10_Single"][:3]
    top_vp_candidates = [r for r in vp_df["variant"].tolist() if r not in ("BASE_S10_Single", "NO_PE50_Ablation")][:3]
    vp_lookup = dict(vp_specs)
    comb_rows = [_eval_row("BASE_S10_Single", rb_base, core_syms + ["XLE"], rets_all, cash_ret, rets["SPY"], None, None, rf_arr)]
    for ma_name in top_ma_names:
        mkw = ma_cache[ma_name]
        cols_use = list(mkw["core_cols"]) + list(mkw["extra_cols"])
        for vp_name in top_vp_candidates:
            vkw = vp_lookup[vp_name]
            rb = simulate_stage11(
                scores_all, dsv_all, rets_all, cash_ret, X_full, pe50_all, rets["SPY"],
                vp_feats=vp_feats, **mkw, **vkw,
            )
            comb_rows.append(_eval_row(f"{ma_name} + {vp_name}", rb, cols_use, rets_all, cash_ret, rets["SPY"], base_ret, base_srt, rf_arr))

    comb_df = pd.DataFrame(comb_rows).sort_values("SRt_08_26", ascending=False)
    comb_df.to_csv(RES_DIR / "stage11_combined_shootout.csv", index=False)
    print("\n=== Part D: Combined Top-3 Multi-Asset x Top-3 Volume Profile ===")
    print(comb_df.to_string(index=False))
    print(f"\nDone in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
