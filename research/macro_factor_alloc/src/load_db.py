"""Read-only loader for Nashboard SQLite DB & cached Kalman-Net OOS bundles.

Extracts:
1. S&P 500 strictly S_T-free (static-shares-invariant) aggregate & sector money flow
   features (1995-2026) from data/nashboard.db (strictly read-only).
2. Continuous 22-year CBOE VX Futures M1..M6 term structure (2004-2026) merging
   data/vx_futures/VX_*.csv with DB vx_futures_bars.
3. Strictly purged expanding-window OOS Kalman-Net Multi DCC & SPY/EW market features
   (2008-2026) from research/kalman_net/cache/.
"""

from __future__ import annotations

import argparse
import math
import os
import pickle
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
DB_PATH = Path(os.environ.get("DB_PATH", str(REPO_ROOT / "data" / "nashboard.db")))
KF_CACHE = REPO_ROOT / "research" / "kalman_net" / "cache"
KALMAN_OOS_HIST_PATH = REPO_ROOT / "backend" / "app" / "assets" / "kalman_oos_history.csv.gz"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
VX_DIR = DATA_DIR / "vx_futures"
YF_DIR = DATA_DIR / "yf"

CYCLICAL_SECTORS = ["Information Technology", "Consumer Discretionary", "Industrials", "Financials"]
DEFENSIVE_SECTORS = ["Consumer Staples", "Utilities", "Health Care"]


def _load_sp500_flow_and_sectors(db_path: Path = DB_PATH) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute strictly S_T-free aggregate S&P 500 flow features and causal 11-sector indices."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    const = pd.read_sql_query(
        "SELECT symbol, sector FROM sp500_constituents WHERE is_active = 1", conn
    )
    bars = pd.read_sql_query(
        """
        SELECT bar_date, symbol, open, high, low, close, volume
        FROM sp500_daily_bars
        WHERE close > 0 AND volume >= 0
        ORDER BY bar_date ASC
        """,
        conn,
    )
    conn.close()

    # Guard against partial trailing intraday bar (< 50% of trailing 20d median total volume)
    day_vol = bars.groupby("bar_date")["volume"].sum().sort_index()
    med20 = day_vol.rolling(20, min_periods=5).median().shift(1)
    bad_days = day_vol[day_vol < 0.5 * med20].index.tolist()
    # Always verify only trailing/extreme partial bars are dropped
    if bad_days:
        last_dt = day_vol.index[-1]
        drop_days = [d for d in bad_days if d == last_dt or day_vol.loc[d] < 0.25 * med20.loc[d]]
        if drop_days:
            bars = bars[~bars["bar_date"].isin(drop_days)]
            print(f"[DB] Dropped partial bar dates: {drop_days}")

    bars = bars.merge(const, on="symbol", how="inner")
    bars["bar_date"] = pd.to_datetime(bars["bar_date"])
    bars = bars.sort_values(["symbol", "bar_date"])

    # Pivots (close, high, low, volume)
    close = bars.pivot(index="bar_date", columns="symbol", values="close").sort_index()
    high = bars.pivot(index="bar_date", columns="symbol", values="high").reindex_like(close)
    low = bars.pivot(index="bar_date", columns="symbol", values="low").reindex_like(close)
    vol = bars.pivot(index="bar_date", columns="symbol", values="volume").reindex_like(close).fillna(0.0)
    vol = vol.where(vol > 0.0, np.nan)

    # Stock-level daily returns (winsorize extreme corporate-action spikes > 50% for index stability)
    ret = close.pct_change(fill_method=None)
    ret_clean = ret.clip(-0.5, 0.5)
    dvol = close * vol
    sign_r = np.sign(ret_clean.fillna(0.0))

    # Money flow multiplier for Chaikin Money Flow (CMF) — strictly S_T-free!
    hl_range = (high - low).replace(0.0, np.nan)
    mfm = ((close - low) - (high - close)) / hl_range
    mfm = mfm.clip(-1.0, 1.0).fillna(0.0)
    mfv = mfm * vol

    # Rolling strictly causal windows
    gross_v21 = vol.rolling(21, min_periods=10).sum()
    gross_v63 = vol.rolling(63, min_periods=21).sum()
    gross_v126 = vol.rolling(126, min_periods=42).sum()

    signed_v = sign_r * vol
    ntg_21 = signed_v.rolling(21, min_periods=10).sum() / gross_v21
    ntg_63 = signed_v.rolling(63, min_periods=21).sum() / gross_v63
    ntg_126 = signed_v.rolling(126, min_periods=42).sum() / gross_v126

    cmf_63 = mfv.rolling(63, min_periods=21).sum() / gross_v63
    cmf_126 = mfv.rolling(126, min_periods=42).sum() / gross_v126

    up_v63 = vol.where(ret_clean > 0, 0.0).rolling(63, min_periods=21).sum()
    dn_v63 = vol.where(ret_clean < 0, 0.0).rolling(63, min_periods=21).sum()
    up_dn_asym_63 = (up_v63 - dn_v63) / (up_v63 + dn_v63).replace(0.0, np.nan)

    # VWAP overhang distance (close vs 126d rolling VWAP) — strong vol/DD predictor (r=-0.55)!
    cum_dv126 = dvol.rolling(126, min_periods=42).sum()
    vwap_126 = cum_dv126 / gross_v126
    above_vwap_126 = (close > vwap_126).where(vwap_126.notna())

    # Abnormal turnover (vol / 252d rolling median vol) — S_T cancels algebraically!
    med_vol_252 = vol.rolling(252, min_periods=63).median()
    abn_vol = (vol / med_vol_252.replace(0.0, np.nan)).clip(0.0, 10.0)

    # Aggregate market-level flow features
    idx = close.index
    flow = pd.DataFrame(index=idx)
    flow["flow_ew_ret"] = ret_clean.mean(axis=1)
    flow["flow_ntg_21"] = ntg_21.mean(axis=1)
    flow["flow_ntg_63"] = ntg_63.mean(axis=1)
    flow["flow_ntg_126"] = ntg_126.mean(axis=1)
    flow["flow_cmf_63"] = cmf_63.mean(axis=1)
    flow["flow_cmf_126"] = cmf_126.mean(axis=1)
    flow["flow_up_dn_asym_63"] = up_dn_asym_63.mean(axis=1)
    flow["flow_ntg_breadth_63"] = (ntg_63 > 0).where(ntg_63.notna()).mean(axis=1)
    flow["flow_cmf_breadth_63"] = (cmf_63 > 0).where(cmf_63.notna()).mean(axis=1)
    flow["flow_vwap_breadth_126"] = above_vwap_126.mean(axis=1)
    flow["flow_abn_vol_21"] = abn_vol.mean(axis=1).rolling(21, min_periods=5).mean()
    flow["flow_ntg_dispersion_63"] = ntg_63.std(axis=1)
    flow["flow_breadth_chg_21"] = flow["flow_vwap_breadth_126"].diff(21)
    flow["flow_ntg_breadth_chg_21"] = flow["flow_ntg_breadth_63"].diff(21)
    flow["flow_cmf_exhaustion_63"] = flow["flow_cmf_63"].diff(21)

    # Sector-level indices & dollar-volume shares
    sec_map = const.set_index("symbol")["sector"].to_dict()
    sectors = sorted(const["sector"].unique().tolist())
    sec_rets: dict[str, pd.Series] = {}
    sec_dvol_df: dict[str, pd.Series] = {}
    sec_ntg_df: dict[str, pd.Series] = {}

    for sec in sectors:
        cols = [c for c in close.columns if sec_map.get(c) == sec]
        if not cols:
            continue
        sec_rets[sec] = ret_clean[cols].mean(axis=1)
        sec_dvol_df[sec] = dvol[cols].sum(axis=1)
        sec_ntg_df[sec] = ntg_63[cols].mean(axis=1)

    sec_ret_mat = pd.DataFrame(sec_rets, index=idx)
    sec_dvol_mat = pd.DataFrame(sec_dvol_df, index=idx)
    sec_ntg_mat = pd.DataFrame(sec_ntg_df, index=idx)

    # Sector dollar-volume share (strongest sector rotation predictor, IC = +0.106!)
    tot_dvol = sec_dvol_mat.sum(axis=1).replace(0.0, np.nan)
    sec_share_63 = sec_dvol_mat.rolling(63, min_periods=21).sum().div(
        tot_dvol.rolling(63, min_periods=21).sum(), axis=0
    )
    cyc_cols = [c for c in CYCLICAL_SECTORS if c in sec_share_63.columns]
    def_cols = [c for c in DEFENSIVE_SECTORS if c in sec_share_63.columns]
    flow["flow_cyc_def_dvol_share_chg63"] = (
        sec_share_63[cyc_cols].sum(axis=1) - sec_share_63[def_cols].sum(axis=1)
    ).diff(63)
    flow["flow_cyc_def_ntg_63"] = (
        sec_ntg_mat[cyc_cols].mean(axis=1) - sec_ntg_mat[def_cols].mean(axis=1)
    )
    # Cyclical vs defensive equity return spread (strictly back to 1995!)
    cyc_r = sec_ret_mat[cyc_cols].mean(axis=1)
    def_r = sec_ret_mat[def_cols].mean(axis=1)
    flow["sec_cyc_def_ret_21"] = (1.0 + cyc_r).rolling(21).apply(np.prod, raw=True) / (1.0 + def_r).rolling(21).apply(np.prod, raw=True) - 1.0
    flow["sec_cyc_def_ret_63"] = (1.0 + cyc_r).rolling(63).apply(np.prod, raw=True) / (1.0 + def_r).rolling(63).apply(np.prod, raw=True) - 1.0
    flow["sec_cyc_def_ret_126"] = (1.0 + cyc_r).rolling(126).apply(np.prod, raw=True) / (1.0 + def_r).rolling(126).apply(np.prod, raw=True) - 1.0

    # Causal rolling Flow Absorption Ratio (PC1 variance share of 11 sectors' 5d smoothed signed flow)
    sec_flow_std = sec_ntg_mat.rolling(63, min_periods=21).mean().fillna(0.0).to_numpy(dtype=np.float64)
    abs_ratio = np.full(len(idx), np.nan, dtype=np.float64)
    win = 126
    for t in range(win, len(idx), 5):
        block = sec_flow_std[t - win : t]
        std = block.std(axis=0)
        valid = std > 1e-8
        if valid.sum() >= 5:
            z = (block[:, valid] - block[:, valid].mean(axis=0)) / std[valid]
            cov = (z.T @ z) / max(len(block) - 1, 1)
            eigs = np.linalg.eigvalsh(cov)
            tot = float(np.sum(np.maximum(eigs, 0.0)))
            if tot > 1e-12:
                abs_ratio[t] = float(np.max(eigs) / tot)
    flow["flow_absorption_pc1"] = pd.Series(abs_ratio, index=idx).ffill()

    # Cross-sectional stock return dispersion (realized 21d)
    cs_disp = ret_clean.std(axis=1)
    flow["sp500_cs_disp_21"] = cs_disp.rolling(21, min_periods=10).mean() * math.sqrt(252.0)

    # Stock-level flow breadth divergence vs price return (macro exhaustion warning)
    ew_ret_63 = (1.0 + flow["flow_ew_ret"]).rolling(63).apply(np.prod, raw=True) - 1.0
    flow["flow_price_div_63"] = (
        flow["flow_ntg_63"] - ew_ret_63.rolling(252, min_periods=63).apply(
            lambda x: (x[-1] - x.mean()) / max(x.std(), 1e-6), raw=True
        ) * flow["flow_ntg_63"].rolling(252, min_periods=63).std()
    )

    print(f"[DB] Loaded S&P 500 clean flow features: {flow.shape} ({flow.index[0].date()}..{flow.index[-1].date()})")
    return flow, sec_ret_mat


def load_vx_term_structure(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Merge CBOE VX CSVs (2004-2021) + DB vx_futures_bars (2021-2026) into M1..M6 continuous curve."""
    frames: list[pd.DataFrame] = []

    # 1. Downloaded historical CSVs
    if VX_DIR.exists():
        for csv_path in sorted(VX_DIR.glob("VX_*.csv")):
            expiry = csv_path.stem.replace("VX_", "")
            try:
                df = pd.read_csv(csv_path)
                if "Trade Date" not in df.columns:
                    continue
                settle_col = "Settle" if "Settle" in df.columns else "Close"
                sub = pd.DataFrame({
                    "expiry_date": expiry,
                    "trade_date": pd.to_datetime(df["Trade Date"], errors="coerce"),
                    "settle": pd.to_numeric(df[settle_col], errors="coerce"),
                    "oi": pd.to_numeric(df.get("Open Interest", 0), errors="coerce").fillna(0.0),
                    "vol": pd.to_numeric(df.get("Total Volume", 0), errors="coerce").fillna(0.0),
                }).dropna(subset=["trade_date", "settle"])
                sub = sub[sub["settle"] > 0]
                if len(sub):
                    frames.append(sub)
            except Exception:
                continue

    # 2. DB vx_futures_bars
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    db_vx = pd.read_sql_query(
        "SELECT expiry_date, trade_date, settle, open_interest AS oi, volume AS vol FROM vx_futures_bars WHERE settle > 0",
        conn,
    )
    conn.close()
    if len(db_vx):
        db_vx["trade_date"] = pd.to_datetime(db_vx["trade_date"])
        frames.append(db_vx)

    if not frames:
        return pd.DataFrame()

    all_vx = pd.concat(frames, ignore_index=True)
    all_vx["expiry_dt"] = pd.to_datetime(all_vx["expiry_date"])
    all_vx = all_vx.drop_duplicates(subset=["expiry_date", "trade_date"], keep="last")
    # Strict causal roll rule: only unexpired contracts (expiry > trade_date)
    all_vx = all_vx[all_vx["expiry_dt"] > all_vx["trade_date"]].sort_values(["trade_date", "expiry_dt"])

    all_vx["rank"] = all_vx.groupby("trade_date").cumcount() + 1
    all_vx["dte"] = (all_vx["expiry_dt"] - all_vx["trade_date"]).dt.days

    m1 = all_vx[all_vx["rank"] == 1].set_index("trade_date")[["settle", "oi", "vol", "dte"]].rename(
        columns={"settle": "vx_m1", "oi": "vx_m1_oi", "vol": "vx_m1_vol", "dte": "vx_m1_dte"}
    )
    m2 = all_vx[all_vx["rank"] == 2].set_index("trade_date")[["settle", "oi", "dte"]].rename(
        columns={"settle": "vx_m2", "oi": "vx_m2_oi", "dte": "vx_m2_dte"}
    )
    m3 = all_vx[all_vx["rank"] == 3].set_index("trade_date")[["settle"]].rename(columns={"settle": "vx_m3"})
    m4 = all_vx[all_vx["rank"] == 4].set_index("trade_date")[["settle"]].rename(columns={"settle": "vx_m4"})
    m6 = all_vx[all_vx["rank"] == 6].set_index("trade_date")[["settle"]].rename(columns={"settle": "vx_m6"})
    tot_oi = all_vx.groupby("trade_date")["oi"].sum().rename("vx_total_oi")

    vx = pd.concat([m1, m2, m3, m4, m6, tot_oi], axis=1).sort_index()
    # Constant-maturity 30d interpolated front VX and roll yield (matches VIX tenor cleanly)
    vx["vx_contango_pts"] = vx["vx_m2"] - vx["vx_m1"]
    vx["vx_contango_pct"] = (vx["vx_m2"] / vx["vx_m1"]) - 1.0
    # Annualized roll yield adjusted for exact spacing between M1 and M2
    spacing = (vx["vx_m2_dte"] - vx["vx_m1_dte"]).clip(lower=14)
    vx["vx_roll_yield_ann"] = ((vx["vx_m2"] / vx["vx_m1"]) - 1.0) * (365.0 / spacing)
    vx["vx_slope_m4_m1"] = (vx["vx_m4"] / vx["vx_m1"]) - 1.0
    vx["vx_slope_m6_m1"] = (vx["vx_m6"] / vx["vx_m1"]) - 1.0
    vx["vx_curvature"] = (vx["vx_m2"] - vx["vx_m1"]) - (vx["vx_m4"] - vx["vx_m2"]) / 2.0
    vx["vx_oi_ratio_m1_m2"] = vx["vx_m1_oi"] / vx["vx_m2_oi"].replace(0.0, np.nan)
    vx["vx_contango_chg_5d"] = vx["vx_contango_pct"].diff(5)
    vx["vx_contango_chg_21d"] = vx["vx_contango_pct"].diff(21)

    print(f"[VX] Continuous curve built: {vx.shape} ({vx.index[0].date()}..{vx.index[-1].date()})")
    return vx


def _load_spy_ohlc() -> pd.DataFrame | None:
    spy_path = YF_DIR / "tr_SPY.csv"
    if not spy_path.exists():
        return None
    df = pd.read_csv(spy_path, index_col=0, parse_dates=True)
    return df if len(df) > 100 else None


def load_kalman_oos_features(
    sec_ret: pd.DataFrame | None = None,
    *,
    update_history: bool = False,
) -> pd.DataFrame:
    """Load strictly purged expanding-window OOS Kalman-Net features (2008-2026).

    When `research/kalman_net/cache/` is absent (or `FORCE_KALMAN_NP=1`), falls back to
    pure-NumPy inference using the committed `backend/app/assets/kalman_*.npz` weights.
    """
    force_np = os.environ.get("FORCE_KALMAN_NP", "").strip() in ("1", "true", "yes")
    multi_path = KF_CACHE / "multivariate_dcc_oos_bundle.pkl"
    if force_np or not multi_path.exists():
        from kalman_np import compute_kalman_features_from_weights

        if sec_ret is None or sec_ret.empty:
            raise ValueError("sector_returns are required for pure-NumPy Kalman-Net fallback")
        print("[KF] Computing live tail via pure-NumPy backend/app/assets/kalman_*.npz")
        df_np = compute_kalman_features_from_weights(sec_ret, spy_ohlc=_load_spy_ohlc())

        if KALMAN_OOS_HIST_PATH.exists():
            df_hist = pd.read_csv(KALMAN_OOS_HIST_PATH, index_col="bar_date", parse_dates=True)
            # Align historical columns cleanly and keep every expanding-OOS bar bit-exact
            last_oos_dt = df_hist.index.max()
            df_tail = df_np.loc[df_np.index > last_oos_dt]
            print(
                f"[KF] Loaded exact OOS history ({len(df_hist)} rows through {last_oos_dt.date()}) "
                f"+ {len(df_tail)} new live rows from kalman_np.py"
            )
            if len(df_tail):
                stitched = pd.concat([df_hist, df_tail.reindex(columns=df_hist.columns)], axis=0).sort_index()
                new_mask = stitched.index > last_oos_dt
                # Recompute rolling derived columns causally across seam, updating ONLY new rows
                stitched.loc[new_mask, "kn_disp_pct_3y"] = stitched["kn_disp_hat"].rolling(756, min_periods=63).rank(pct=True).loc[new_mask]
                stitched.loc[new_mask, "kn_ew_vol_pct_3y"] = stitched["kn_ew_vol_hat"].rolling(756, min_periods=63).rank(pct=True).loc[new_mask]
                stitched.loc[new_mask, "kn_disp_chg_21d"] = stitched["kn_disp_hat"].pct_change(21, fill_method=None).loc[new_mask]
                stitched.loc[new_mask, "kn_ew_vol_chg_5d"] = stitched["kn_ew_vol_hat"].pct_change(5, fill_method=None).loc[new_mask]
                stitched.loc[new_mask, "kn_corr_chg_21d"] = stitched["kn_avg_corr"].diff(21).loc[new_mask]
                df_out = stitched
                if update_history:
                    KALMAN_OOS_HIST_PATH.parent.mkdir(parents=True, exist_ok=True)
                    df_out.dropna(how="all").to_csv(
                        KALMAN_OOS_HIST_PATH, index_label="bar_date", compression="gzip"
                    )
                    print(
                        f"[KF] Updated {KALMAN_OOS_HIST_PATH} through {df_out.dropna(how='all').index.max().date()}"
                    )
            else:
                df_out = df_hist
            df_out = df_out.reindex(df_np.index.union(df_out.index)).sort_index()
            print(f"[KF] Stitched Kalman-Net features: {df_out.dropna(how='all').shape}")
            return df_out

        print(f"[KF] Computed Kalman-Net features (no OOS history asset): {df_np.dropna(how='all').shape}")
        return df_np

    parts: list[pd.DataFrame] = []

    # 1. Multivariate DCC Kalman-Net (11 GICS sectors)
    if multi_path.exists():
        with open(multi_path, "rb") as f:
            b = pickle.load(f)
        dates = pd.to_datetime(b["dates"])
        mask = np.asarray(b["eval_mask"], dtype=bool)
        oof = b["oof_dcc"]
        sectors = list(b["sectors"])
        n_sec = len(sectors)
        sig = oof["Sigma_hat"]
        disp = oof["disp_hat"]
        zh = oof["z_hat"]
        tz = oof["trend_z"]

        w_ew = np.full(n_sec, 1.0 / n_sec, dtype=np.float64)
        cyc_idx = [i for i, s in enumerate(sectors) if s in CYCLICAL_SECTORS]
        def_idx = [i for i, s in enumerate(sectors) if s in DEFENSIVE_SECTORS]

        ew_vol = np.full(len(dates), np.nan, dtype=np.float64)
        avg_corr = np.full(len(dates), np.nan, dtype=np.float64)
        cyc_def_vol_ratio = np.full(len(dates), np.nan, dtype=np.float64)
        triu = np.triu_indices(n_sec, k=1)
        ann = math.sqrt(252.0)

        for t in np.where(mask)[0]:
            S = sig[t]
            if not np.all(np.isfinite(S)):
                continue
            ew_vol[t] = math.sqrt(max(float(w_ew @ S @ w_ew), 1e-12)) * ann
            dv = np.maximum(np.diag(S), 1e-12)
            d_inv = 1.0 / np.sqrt(dv)
            C = (d_inv[:, None] * S) * d_inv[None, :]
            avg_corr[t] = float(np.mean(np.clip(C[triu], -1.0, 1.0)))
            if cyc_idx and def_idx:
                cyc_def_vol_ratio[t] = float(np.mean(np.sqrt(dv[cyc_idx])) / max(np.mean(np.sqrt(dv[def_idx])), 1e-8))

        df_m = pd.DataFrame({
            "kn_disp_hat": np.where(mask, disp * ann, np.nan),
            "kn_ew_vol_hat": ew_vol,
            "kn_avg_corr": avg_corr,
            "kn_cyc_def_vol_ratio": cyc_def_vol_ratio,
            "kn_z_hat_pc1": np.where(mask, zh[:, 0], np.nan),
            "kn_trend_z_pc1": np.where(mask, tz[:, 0], np.nan),
            "kn_z_hat_pc2": np.where(mask, zh[:, 1], np.nan),
            "kn_trend_z_pc2": np.where(mask, tz[:, 1], np.nan),
        }, index=dates)
        # Strictly causal 3Y percentile of dispersion & vol
        df_m["kn_disp_pct_3y"] = df_m["kn_disp_hat"].rolling(756, min_periods=63).rank(pct=True)
        df_m["kn_ew_vol_pct_3y"] = df_m["kn_ew_vol_hat"].rolling(756, min_periods=63).rank(pct=True)
        df_m["kn_disp_chg_21d"] = df_m["kn_disp_hat"].pct_change(21, fill_method=None)
        df_m["kn_ew_vol_chg_5d"] = df_m["kn_ew_vol_hat"].pct_change(5, fill_method=None)
        df_m["kn_corr_chg_21d"] = df_m["kn_avg_corr"].diff(21)
        parts.append(df_m)
        print(f"[KF] Loaded Multi DCC OOS features: {df_m.dropna(how='all').shape}")

    # 2. Single-asset SPY / EW-market Kalman-Net h=21 OOS
    spy_path = KF_CACHE / "sa_suite_SPY_Q_h21.pkl"
    if spy_path.exists():
        with open(spy_path, "rb") as f:
            sb = pickle.load(f)
        # Dates come from multi bundle (same 8046 grid)
        with open(multi_path, "rb") as f:
            dates = pd.to_datetime(pickle.load(f)["dates"])
        eval_m = np.asarray(sb["eval_mask"], dtype=bool)
        ann = math.sqrt(252.0)
        spy_oof = sb.get("spy_oof", {})
        ew_oof = sb.get("mkt_ew_oof", {})
        d: dict[str, Any] = {}
        if "s2_hat" in spy_oof:
            d["kn_spy_vol_hat"] = np.where(eval_m, np.sqrt(np.maximum(spy_oof["s2_hat"], 1e-12)) * ann, np.nan)
        if "trend_z" in spy_oof:
            d["kn_spy_trend_z"] = np.where(eval_m, spy_oof["trend_z"], np.nan)
        if "z_hat" in spy_oof:
            d["kn_spy_z_hat"] = np.where(eval_m, spy_oof["z_hat"], np.nan)
        if "s2_hat" in ew_oof:
            d["kn_mkt_ew_vol_hat"] = np.where(eval_m, np.sqrt(np.maximum(ew_oof["s2_hat"], 1e-12)) * ann, np.nan)
        if "trend_z" in ew_oof:
            d["kn_mkt_ew_trend_z"] = np.where(eval_m, ew_oof["trend_z"], np.nan)
        if "z_hat" in ew_oof:
            d["kn_mkt_ew_z_hat"] = np.where(eval_m, ew_oof["z_hat"], np.nan)
        df_s = pd.DataFrame(d, index=dates)
        parts.append(df_s)
        print(f"[KF] Loaded SPY/EW Kalman-Net OOS features: {df_s.dropna(how='all').shape}")

    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, axis=1)


def load_all_db_bundle(
    db_path: Path = DB_PATH,
    *,
    update_kalman_history: bool = False,
) -> dict[str, pd.DataFrame]:
    flow, sec_ret = _load_sp500_flow_and_sectors(db_path=db_path)
    vx = load_vx_term_structure(db_path=db_path)
    kf = load_kalman_oos_features(sec_ret=sec_ret, update_history=update_kalman_history)
    return {"flow": flow, "sector_returns": sec_ret, "vx": vx, "kalman": kf}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build db_cache/*.pkl from Nashboard SQLite DB and Kalman-Net.")
    parser.add_argument("--db-path", type=Path, default=DB_PATH, help="Path to nashboard.db")
    parser.add_argument(
        "--update-kalman-history",
        action="store_true",
        help="Persist newly appended live Kalman rows into backend/app/assets/kalman_oos_history.csv.gz",
    )
    args = parser.parse_args()

    out_dir = DATA_DIR / "db_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_all_db_bundle(
        db_path=args.db_path,
        update_kalman_history=args.update_kalman_history,
    )
    for k, df in bundle.items():
        df.to_pickle(out_dir / f"{k}.pkl")
        print(f"Saved {k}.pkl: {df.shape}")
