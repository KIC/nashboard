"""Strictly causal, point-in-time (PIT) lagged feature engineering pipeline.

Combines all requested macro, yield curve, liquidity/repo, commodity/lumber-gold/oil,
futures contango, volatility surface (VIX/VIX9D/VIX3M/VIX6M/VVIX/SKEW/COR1M/OVX/GVZ/MOVE),
options dealer positioning (SqueezeMetrics GEX & DIX), OPEX/expiration calendar,
forward-earnings/profits proxies, sector ETFs, Bitcoin, Nashboard S_T-free Money Flow,
and strictly OOS Kalman-Net Multi-DCC + SPY features.

Zero lookahead bias:
- Every macro series is shifted forward by a conservative PIT publication lag BEFORE ffill.
- Rolling z-scores, ranks, and ratios use strictly trailing observations.
- Feature availability masks naturally preserve 2008-2026 without dropping pre-2015 history.
"""

from __future__ import annotations

import calendar
import datetime as dt
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
FRED_DIR = DATA_DIR / "fred"
CBOE_DIR = DATA_DIR / "cboe"
YF_DIR = DATA_DIR / "yf"
MISC_DIR = DATA_DIR / "misc"
DB_CACHE = DATA_DIR / "db_cache"

# Conservative calendar-day PIT publication lags for FRED series
FRED_LAG_DAYS: dict[str, int] = {
    # Daily market rates (available end-of-day / next morning; 1d safe lag + backtest lag=1)
    "DTB3": 1, "DGS3MO": 1, "DGS1": 1, "DGS2": 1, "DGS5": 1, "DGS10": 1, "DGS30": 1,
    "T10Y2Y": 1, "T10Y3M": 1, "T10YFF": 1, "DFF": 1, "DFII5": 1, "DFII10": 1,
    "T5YIE": 1, "T10YIE": 1, "T5YIFR": 1,
    "SOFR": 1, "EFFR": 1, "RRPONTSYD": 1,
    "BAMLH0A0HYM2": 1, "BAMLC0A0CM": 1, "BAMLH0A3HYC": 1,
    "DCOILWTICO": 2, "DCOILBRENTEU": 2, "DTWEXBGS": 2,
    # Weekly series
    "MORTGAGE30US": 2,
    "WALCL": 2, "WTREGEN": 2, "WRESBAL": 2,
    "ICSA": 6, "CCSA": 12,
    "NFCI": 7, "ANFCI": 7, "STLFSI4": 7,
    # Monthly regional Fed PMI surveys (released mid-month of reference month)
    "GACDFSA066MSFRBPHI": 22, "GACDISA066MSFRBNY": 22,
    # Monthly macro (conservative end-of-next-month / mid-month+1)
    "UNRATE": 38, "PAYEMS": 38, "MANEMP": 38, "AWHMAN": 38, "UEMPMEAN": 38, "AWHAETP": 38,
    "UMCSENT": 32,
    "INDPRO": 48, "RSXFS": 48, "PERMIT": 50, "HOUST": 50, "DGORDER": 56, "NEWORDER": 56,
    "CPIAUCSL": 45, "CPILFESL": 45, "PCEPI": 60, "CFNAI": 52, "M2SL": 58, "USSLIND": 60,
    "JTSJOL": 65, "ISRATIO": 75,
    # Quarterly series
    "CP": 120, "CPATAX": 120, "DRTSCILM": 110,
}

# Mapping FRED ID -> friendly alias
FRED_ALIASES: dict[str, str] = {
    "GACDFSA066MSFRBPHI": "philly_fed", "GACDISA066MSFRBNY": "empire_mfg",
    "INDPRO": "indpro", "DGORDER": "durable_orders", "NEWORDER": "capex_orders",
    "MANEMP": "mfg_emp", "AWHMAN": "mfg_hours", "PERMIT": "permits", "HOUST": "starts",
    "UMCSENT": "umich", "CFNAI": "cfnai", "RSXFS": "retail", "USSLIND": "leading_idx",
    "ISRATIO": "inv_sales",
    "DTB3": "tbill_3m", "DGS3MO": "y3m", "DGS1": "y1y", "DGS2": "y2y",
    "DGS5": "y5y", "DGS10": "y10y", "DGS30": "y30y",
    "T10Y2Y": "t10y2y", "T10Y3M": "t10y3m", "T10YFF": "t10yff", "DFF": "dff",
    "DFII5": "real5y", "DFII10": "real10y", "T5YIE": "be5y", "T10YIE": "be10y",
    "T5YIFR": "fwd5y5y", "MORTGAGE30US": "mort30y",
    "RRPONTSYD": "rrp", "SOFR": "sofr", "EFFR": "effr",
    "WALCL": "walcl", "WTREGEN": "tga", "WRESBAL": "reserves", "M2SL": "m2",
    "BAMLH0A0HYM2": "hy_oas", "BAMLC0A0CM": "ig_oas", "BAMLH0A3HYC": "ccc_oas",
    "NFCI": "nfci", "ANFCI": "anfci", "STLFSI4": "stlfsi4", "DRTSCILM": "sloos",
    "ICSA": "icsa", "CCSA": "ccsa", "UNRATE": "unrate", "PAYEMS": "payrolls",
    "UEMPMEAN": "unemp_dur", "JTSJOL": "jolts", "AWHAETP": "priv_hours",
    "CP": "corp_profits", "CPATAX": "corp_profits_at",
    "CPIAUCSL": "cpi", "CPILFESL": "core_cpi", "PCEPI": "pce",
    "DCOILWTICO": "wti_fred", "DCOILBRENTEU": "brent_fred", "DTWEXBGS": "usd_broad",
}


def _read_fred_pit(series_id: str, grid: pd.DatetimeIndex) -> pd.Series:
    p = FRED_DIR / f"{series_id}.csv"
    if not p.exists():
        return pd.Series(np.nan, index=grid, dtype=float)
    df = pd.read_csv(p)
    dt_col, val_col = df.columns[0], df.columns[1]
    s = pd.Series(
        pd.to_numeric(df[val_col], errors="coerce").to_numpy(dtype=np.float64),
        index=pd.to_datetime(df[dt_col], errors="coerce"),
    ).dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    lag = FRED_LAG_DAYS.get(series_id, 45)
    # Apply strict PIT publication lag before aligning to trading-day grid
    s.index = s.index + pd.Timedelta(days=lag)
    # Merge & forward-fill (never backfill!)
    combined = s.reindex(grid.union(s.index)).sort_index().ffill()
    return combined.reindex(grid)


def _read_yf_close(ticker: str, prefix: str = "tr") -> pd.Series:
    safe = ticker.replace("^", "_").replace("=", "_").replace("-", "_")
    p = YF_DIR / f"{prefix}_{safe}.csv"
    if not p.exists():
        return pd.Series(dtype=float)
    df = pd.read_csv(p, index_col=0, parse_dates=True)
    col = "Close" if "Close" in df.columns else df.columns[0]
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def _read_cboe(name: str) -> pd.Series:
    p = CBOE_DIR / f"{name}_History.csv"
    if not p.exists():
        return pd.Series(dtype=float)
    df = pd.read_csv(p)
    dt_col = df.columns[0]
    close_cols = [c for c in df.columns if "close" in c.lower() or c.lower() == name.lower()]
    val_col = close_cols[0] if close_cols else df.columns[-1]
    s = pd.Series(
        pd.to_numeric(df[val_col], errors="coerce").to_numpy(dtype=np.float64),
        index=pd.to_datetime(df[dt_col], errors="coerce"),
    ).dropna()
    return s[~s.index.duplicated(keep="last")].sort_index()


def _zscore_rolling(s: pd.Series, win: int = 252, min_p: int = 63) -> pd.Series:
    mu = s.rolling(win, min_periods=min_p).mean()
    sd = s.rolling(win, min_periods=min_p).std()
    return ((s - mu) / sd.replace(0.0, np.nan)).clip(-5.0, 5.0)


def _pct_rank(s: pd.Series, win: int = 252, min_p: int = 63) -> pd.Series:
    return s.rolling(win, min_periods=min_p).rank(pct=True)


def _third_friday(year: int, month: int) -> dt.date:
    cal = calendar.monthcalendar(year, month)
    fridays = [w[calendar.FRIDAY] for w in cal if w[calendar.FRIDAY] != 0]
    return dt.date(year, month, fridays[2])


def _vix_expiry(year: int, month: int) -> dt.date:
    ny, nm = (year + 1, 1) if month == 12 else (year, month + 1)
    return _third_friday(ny, nm) - dt.timedelta(days=30)


def _build_opex_features(grid: pd.DatetimeIndex) -> pd.DataFrame:
    """Calendar-based monthly OPEX, Quad-Witching, VIX expiry, and month-end rebalancing features."""
    years = sorted(set(grid.year))
    opex_dates: list[pd.Timestamp] = []
    quad_dates: list[pd.Timestamp] = []
    vix_dates: list[pd.Timestamp] = []
    for y in range(min(years) - 1, max(years) + 2):
        for m in range(1, 13):
            tf = pd.Timestamp(_third_friday(y, m))
            opex_dates.append(tf)
            if m in (3, 6, 9, 12):
                quad_dates.append(tf)
            vix_dates.append(pd.Timestamp(_vix_expiry(y, m)))

    opex_arr = np.sort(np.array(opex_dates, dtype="datetime64[ns]"))
    quad_arr = np.sort(np.array(quad_dates, dtype="datetime64[ns]"))
    vix_arr = np.sort(np.array(vix_dates, dtype="datetime64[ns]"))
    g_arr = grid.to_numpy(dtype="datetime64[ns]")

    # Next / prev OPEX calendar days
    idx_next = np.searchsorted(opex_arr, g_arr, side="left")
    days_to_opex = (opex_arr[idx_next] - g_arr) / np.timedelta64(1, "D")
    days_since_opex = (g_arr - opex_arr[np.maximum(idx_next - 1, 0)]) / np.timedelta64(1, "D")

    idx_qn = np.searchsorted(quad_arr, g_arr, side="left")
    days_to_quad = (quad_arr[idx_qn] - g_arr) / np.timedelta64(1, "D")

    idx_vn = np.searchsorted(vix_arr, g_arr, side="left")
    days_to_vixexp = (vix_arr[idx_vn] - g_arr) / np.timedelta64(1, "D")

    out = pd.DataFrame(index=grid)
    out["opex_days_to"] = days_to_opex
    out["opex_days_since"] = days_since_opex
    out["opex_week"] = ((days_to_opex >= 0) & (days_to_opex <= 5)).astype(float)
    out["opex_post_week"] = ((days_since_opex >= 1) & (days_since_opex <= 7)).astype(float)
    out["opex_quad_week"] = ((days_to_quad >= 0) & (days_to_quad <= 5)).astype(float)
    out["opex_vix_days_to"] = days_to_vixexp
    out["opex_vix_week"] = ((days_to_vixexp >= 0) & (days_to_vixexp <= 5)).astype(float)
    # Cyclical phase encodings
    phase = 2.0 * math.pi * np.clip(days_to_opex, 0, 35) / 30.0
    out["opex_phase_sin"] = np.sin(phase)
    out["opex_phase_cos"] = np.cos(phase)
    # Month-end / quarter-end institutional rebalancing windows
    dom = grid.day
    dim = grid.days_in_month
    out["cal_month_end_3d"] = ((dim - dom) <= 4).astype(float)
    out["cal_month_start_3d"] = (dom <= 4).astype(float)
    out["cal_quarter_end"] = (grid.month.isin([3, 6, 9, 12]) & ((dim - dom) <= 7)).astype(float)
    # Turn-of-the-year & classic sell-in-May seasonality (soft continuous sin/cos)
    doy = grid.dayofyear.to_numpy(dtype=np.float64)
    out["cal_season_sin"] = np.sin(2.0 * math.pi * doy / 365.25)
    out["cal_season_cos"] = np.cos(2.0 * math.pi * doy / 365.25)
    return out


def _build_shiller_earnings(grid: pd.DatetimeIndex) -> pd.DataFrame:
    """PIT-lagged Shiller S&P 500 Earnings, Dividend Yield, Earnings Yield, CAPE & ERP."""
    p = MISC_DIR / "shiller_sp500.csv"
    if not p.exists():
        return pd.DataFrame(index=grid)
    df = pd.read_csv(p)
    df["dt"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["dt"]).sort_values("dt")
    # Lag monthly Shiller earnings/dividends/CPI by 90 calendar days (conservative reporting lag!)
    e_raw = pd.Series(pd.to_numeric(df["Earnings"], errors="coerce").to_numpy(), index=df["dt"] + pd.Timedelta(days=90)).dropna()
    d_raw = pd.Series(pd.to_numeric(df["Dividend"], errors="coerce").to_numpy(), index=df["dt"] + pd.Timedelta(days=60)).dropna()
    pe10_raw = pd.Series(pd.to_numeric(df["PE10"], errors="coerce").to_numpy(), index=df["dt"] + pd.Timedelta(days=90)).dropna()
    re_raw = pd.Series(pd.to_numeric(df["Real Earnings"], errors="coerce").to_numpy(), index=df["dt"] + pd.Timedelta(days=90)).dropna()

    def _align(s: pd.Series) -> pd.Series:
        s = s[~s.index.duplicated(keep="last")].sort_index()
        return s.reindex(grid.union(s.index)).sort_index().ffill().reindex(grid)

    out = pd.DataFrame(index=grid)
    eps = _align(e_raw)
    div = _align(d_raw)
    cape = _align(pe10_raw)
    r_eps = _align(re_raw)

    out["earn_eps_yoy"] = eps.pct_change(252, fill_method=None).clip(-1.0, 2.0)
    out["earn_eps_6m"] = eps.pct_change(126, fill_method=None).clip(-0.8, 1.5)
    out["earn_eps_accel"] = out["earn_eps_6m"] - out["earn_eps_yoy"] / 2.0
    out["earn_real_eps_yoy"] = r_eps.pct_change(252, fill_method=None).clip(-1.0, 2.0)
    out["earn_cape"] = cape
    out["earn_cape_z3y"] = _zscore_rolling(cape, 756, 126)
    out["earn_div_level"] = div
    return out


def _build_dix_gex(grid: pd.DatetimeIndex) -> pd.DataFrame:
    """SqueezeMetrics daily SPX Dark Index (DIX) and Dealer Gamma Exposure (GEX)."""
    p = MISC_DIR / "DIX.csv"
    if not p.exists():
        return pd.DataFrame(index=grid)
    df = pd.read_csv(p)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).drop_duplicates("date", keep="last").set_index("date").sort_index()
    dix = pd.to_numeric(df["dix"], errors="coerce").reindex(grid)
    gex = pd.to_numeric(df["gex"], errors="coerce").reindex(grid)
    spx = pd.to_numeric(df["price"], errors="coerce").reindex(grid)
    # Scale GEX by SPX^2 or SPX market cap proxy to make it regime-stationary across 2011->2026!
    gex_norm = gex / (spx.replace(0.0, np.nan) * 1e6)

    out = pd.DataFrame(index=grid)
    out["opt_dix"] = dix
    out["opt_dix_ma10"] = dix.rolling(10, min_periods=3).mean()
    out["opt_dix_z63"] = _zscore_rolling(dix, 63, 20)
    out["opt_dix_z252"] = _zscore_rolling(dix, 252, 63)
    out["opt_gex_norm"] = gex_norm
    out["opt_gex_ma5"] = gex_norm.rolling(5, min_periods=2).mean()
    out["opt_gex_z63"] = _zscore_rolling(gex_norm, 63, 20)
    out["opt_gex_z252"] = _zscore_rolling(gex_norm, 252, 63)
    out["opt_gex_neg_flag"] = (gex < 0).where(gex.notna()).astype(float)
    out["opt_gex_chg_5d"] = gex_norm.diff(5)
    out["opt_gex_flip_dist"] = out["opt_gex_z252"].clip(-4.0, 4.0)
    # High DIX + positive GEX = stealth institutional accumulation in pinned tape
    out["opt_dix_x_gex"] = out["opt_dix_z252"] * out["opt_gex_z252"].clip(-3, 3)
    return out


def build_dataset() -> dict[str, Any]:
    """Assemble full aligned daily dataset: returns, cash yield, raw macro/market, and grouped features."""
    # Master trading-day grid anchored on SPY (earliest & cleanest equity calendar)
    spy_px = _read_yf_close("SPY", "tr")
    gld_px = _read_yf_close("GLD", "tr")
    tlt_px = _read_yf_close("TLT", "tr")
    shv_px = _read_yf_close("SHV", "tr")
    grid = spy_px.loc["1995-01-03":].index.sort_values()

    # Asset daily total returns
    px_df = pd.DataFrame({
        "SPY": spy_px.reindex(grid),
        "GLD": gld_px.reindex(grid),
        "TLT": tlt_px.reindex(grid),
        "SHV": shv_px.reindex(grid),
    }, index=grid)
    ret_df = px_df.pct_change(fill_method=None)

    # Real causal Cash return: prefer FRED DTB3 (annualized T-bill %) converted to daily, fallback SHV
    tbill_ann = _read_fred_pit("DTB3", grid) / 100.0
    cash_from_tbill = tbill_ann.clip(lower=0.0) / 252.0
    cash_ret = cash_from_tbill.where(cash_from_tbill.notna(), ret_df["SHV"]).fillna(0.0)
    ret_df["Cash"] = cash_ret

    # ---- Load FRED PIT macro frame ----
    fred_df = pd.DataFrame(index=grid)
    for sid, alias in FRED_ALIASES.items():
        fred_df[alias] = _read_fred_pit(sid, grid)

    # ---- Load DB cache (flow, causal sector returns, VX curve, Kalman-Net OOS) ----
    flow_db = pd.read_pickle(DB_CACHE / "flow.pkl").reindex(grid)
    sec_ret_db = pd.read_pickle(DB_CACHE / "sector_returns.pkl").reindex(grid)
    vx_df = pd.read_pickle(DB_CACHE / "vx.pkl").reindex(grid)
    kf_df = pd.read_pickle(DB_CACHE / "kalman.pkl").reindex(grid)

    # ---- Load CBOE vol indices ----
    cboe_df = pd.DataFrame(index=grid)
    for name in ["VIX", "VIX9D", "VIX3M", "VIX6M", "VVIX", "SKEW", "OVX", "GVZ", "COR1M", "COR3M"]:
        s = _read_cboe(name)
        if len(s):
            cboe_df[name.lower()] = s.reindex(grid)

    # ---- Load YF prices (raw + total return) ----
    yf_tr = {}
    for t in [
        "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC",
        "USO", "DBO", "BNO", "UNG", "DBC", "GSG", "SLV", "GDX", "CPER", "WOOD",
        "HYG", "LQD", "TIP", "EMB", "UUP", "EEM", "FXI", "EWJ", "IWM", "QQQ", "RSP",
        "SMH", "KRE", "XHB", "JNK", "IEF", "SHY", "BTC-USD", "ETH-USD",
    ]:
        s = _read_yf_close(t, "tr")
        if len(s):
            # BTC trades 24/7 -> align to trading-day close via ffill from prior day
            yf_tr[t] = s.reindex(grid.union(s.index)).sort_index().ffill().reindex(grid) if "USD" in t else s.reindex(grid)
    yf_tr_df = pd.DataFrame(yf_tr, index=grid)

    yf_px = {}
    for t in ["CL=F", "BZ=F", "LBR=F", "GC=F", "SI=F", "HG=F", "NG=F", "ZC=F", "DX-Y.NYB", "^MOVE", "^TNX", "^TYX", "^FVX", "^IRX", "^GSPC"]:
        s = _read_yf_close(t, "px")
        if len(s):
            yf_px[t] = s.reindex(grid)
    yf_px_df = pd.DataFrame(yf_px, index=grid)

    # =====================================================================
    # BUILD ENGINEERED FEATURE BLOCKS (all tagged by group for ablation!)
    # =====================================================================
    blocks: dict[str, pd.DataFrame] = {}

    # --- 1. TARGET PRICE / TREND / MOMENTUM / REALIZED VOL (core baseline) ---
    b_mom = pd.DataFrame(index=grid)
    for asset in ["SPY", "GLD", "TLT"]:
        p = px_df[asset]
        r = ret_df[asset]
        for w in (5, 10, 21, 63, 126, 252):
            b_mom[f"{asset.lower()}_ret_{w}d"] = p.pct_change(w, fill_method=None)
        b_mom[f"{asset.lower()}_mom_12_1"] = p.shift(21) / p.shift(252) - 1.0
        for w in (20, 50, 100, 200):
            sma = p.rolling(w, min_periods=max(10, w // 2)).mean()
            b_mom[f"{asset.lower()}_dist_sma{w}"] = p / sma - 1.0
        rv10 = r.rolling(10, min_periods=5).std() * math.sqrt(252.0)
        rv21 = r.rolling(21, min_periods=10).std() * math.sqrt(252.0)
        rv63 = r.rolling(63, min_periods=21).std() * math.sqrt(252.0)
        rv126 = r.rolling(126, min_periods=42).std() * math.sqrt(252.0)
        b_mom[f"{asset.lower()}_rv21"] = rv21
        b_mom[f"{asset.lower()}_rv63"] = rv63
        b_mom[f"{asset.lower()}_rv_ratio_10_63"] = (rv10 / rv63.replace(0.0, np.nan)).clip(0.2, 4.0)
        b_mom[f"{asset.lower()}_rv_ratio_21_126"] = (rv21 / rv126.replace(0.0, np.nan)).clip(0.2, 4.0)
        # Trend strength (risk-adjusted momentum)
        b_mom[f"{asset.lower()}_tstat_63"] = (b_mom[f"{asset.lower()}_ret_63d"] / (rv63 * math.sqrt(63.0 / 252.0)).replace(0.0, np.nan)).clip(-5, 5)
        b_mom[f"{asset.lower()}_tstat_126"] = (b_mom[f"{asset.lower()}_ret_126d"] / (rv63 * math.sqrt(126.0 / 252.0)).replace(0.0, np.nan)).clip(-5, 5)
        b_mom[f"{asset.lower()}_tstat_252"] = (b_mom[f"{asset.lower()}_ret_252d"] / (rv126).replace(0.0, np.nan)).clip(-5, 5)
        # Rolling drawdown from 252d high
        b_mom[f"{asset.lower()}_dd_252"] = p / p.rolling(252, min_periods=42).max() - 1.0
        # RSI-14 (classic mean-reversion / overbought)
        delta = r
        up = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False).mean()
        dn = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False).mean()
        rs = up / dn.replace(0.0, np.nan)
        b_mom[f"{asset.lower()}_rsi14"] = 100.0 - 100.0 / (1.0 + rs)

    # Cross-asset relative strength & rolling correlation regime
    b_mom["rel_spy_gld_63"] = b_mom["spy_ret_63d"] - b_mom["gld_ret_63d"]
    b_mom["rel_spy_tlt_63"] = b_mom["spy_ret_63d"] - b_mom["tlt_ret_63d"]
    b_mom["rel_gld_tlt_63"] = b_mom["gld_ret_63d"] - b_mom["tlt_ret_63d"]
    b_mom["corr_spy_tlt_63"] = ret_df["SPY"].rolling(63, min_periods=21).corr(ret_df["TLT"])
    b_mom["corr_spy_gld_63"] = ret_df["SPY"].rolling(63, min_periods=21).corr(ret_df["GLD"])
    b_mom["corr_tlt_gld_63"] = ret_df["TLT"].rolling(63, min_periods=21).corr(ret_df["GLD"])
    blocks["asset_trend"] = b_mom

    # --- 2. MACRO: PMI PROXIES, GROWTH, EMPLOYMENT, INFLATION, EARNINGS ---
    b_macro = pd.DataFrame(index=grid)
    # Composite PMI proxy (standardized blend of Philly Fed, Empire State, CFNAI, IndPro YoY, Mfg Hours)
    philly_z = _zscore_rolling(fred_df["philly_fed"], 1260, 126)
    empire_z = _zscore_rolling(fred_df["empire_state_mfg"] if "empire_state_mfg" in fred_df else fred_df["empire_mfg"], 1260, 126)
    indpro_yoy = fred_df["indpro"].pct_change(252, fill_method=None)
    indpro_3m = fred_df["indpro"].pct_change(63, fill_method=None)
    dur_yoy = fred_df["durable_orders"].pct_change(252, fill_method=None)
    capex_yoy = fred_df["capex_orders"].pct_change(252, fill_method=None)
    permits_yoy = fred_df["permits"].pct_change(252, fill_method=None)
    starts_yoy = fred_df["starts"].pct_change(252, fill_method=None)
    cfnai_ma = fred_df["cfnai"].rolling(63, min_periods=21).mean()
    b_macro["pmi_philly"] = fred_df["philly_fed"]
    b_macro["pmi_empire"] = fred_df["empire_mfg"]
    b_macro["pmi_proxy_comp"] = pd.concat([philly_z, empire_z, _zscore_rolling(cfnai_ma, 1260, 126)], axis=1).mean(axis=1)
    b_macro["pmi_proxy_chg_3m"] = b_macro["pmi_proxy_comp"].diff(63)
    b_macro["pmi_proxy_chg_6m"] = b_macro["pmi_proxy_comp"].diff(126)
    b_macro["indpro_yoy"] = indpro_yoy
    b_macro["indpro_3m"] = indpro_3m
    b_macro["durable_yoy"] = dur_yoy
    b_macro["capex_yoy"] = capex_yoy
    b_macro["permits_yoy"] = permits_yoy
    b_macro["starts_yoy"] = starts_yoy
    b_macro["umich_level"] = fred_df["umich"]
    b_macro["umich_chg_6m"] = fred_df["umich"].diff(126)
    b_macro["retail_yoy"] = fred_df["retail"].pct_change(252, fill_method=None)
    b_macro["cfnai_ma3m"] = cfnai_ma
    b_macro["inv_sales_chg6m"] = fred_df["inv_sales"].diff(126)

    # Employment / Labor (Sahm-like indicator + ICSA surge + payrolls decel!)
    icsa_ma4 = fred_df["icsa"].rolling(20, min_periods=5).mean()
    b_macro["icsa_yoy"] = icsa_ma4.pct_change(252, fill_method=None).clip(-0.8, 3.0)
    b_macro["icsa_chg_3m"] = icsa_ma4.pct_change(63, fill_method=None).clip(-0.6, 2.0)
    b_macro["icsa_vs_1y_low"] = (icsa_ma4 / icsa_ma4.rolling(252, min_periods=63).min() - 1.0).clip(0, 3.0)
    b_macro["ccsa_yoy"] = fred_df["ccsa"].rolling(20, min_periods=5).mean().pct_change(252, fill_method=None).clip(-0.8, 3.0)
    b_macro["unrate"] = fred_df["unrate"]
    # Real-time Sahm rule proxy: current UNRATE - 12m rolling min
    b_macro["sahm_rule"] = fred_df["unrate"] - fred_df["unrate"].rolling(252, min_periods=63).min()
    b_macro["payrolls_yoy"] = fred_df["payrolls"].pct_change(252, fill_method=None).clip(-0.2, 0.2)
    b_macro["payrolls_chg_6m"] = fred_df["payrolls"].pct_change(126, fill_method=None).clip(-0.15, 0.15)
    b_macro["mfg_hours_chg_6m"] = fred_df["mfg_hours"].diff(126)
    b_macro["jolts_yoy"] = fred_df["jolts"].pct_change(252, fill_method=None).clip(-0.6, 1.0)

    # Inflation
    cpi_yoy = fred_df["cpi"].pct_change(252, fill_method=None)
    core_yoy = fred_df["core_cpi"].pct_change(252, fill_method=None)
    b_macro["cpi_yoy"] = cpi_yoy
    b_macro["core_cpi_yoy"] = core_yoy
    b_macro["cpi_accel_6m"] = cpi_yoy.diff(126)
    b_macro["be10y"] = fred_df["be10y"]
    b_macro["be5y"] = fred_df["be5y"]
    b_macro["be10y_chg_63"] = fred_df["be10y"].diff(63)
    b_macro["fwd5y5y"] = fred_df["fwd5y5y"]

    # Corporate profits & Shiller earnings (PIT-lagged!)
    shiller = _build_shiller_earnings(grid)
    b_macro = pd.concat([b_macro, shiller], axis=1)
    cp_yoy = fred_df["corp_profits"].pct_change(252, fill_method=None).clip(-0.8, 1.5)
    b_macro["corp_profits_yoy"] = cp_yoy
    b_macro["corp_profits_6m"] = fred_df["corp_profits"].pct_change(126, fill_method=None).clip(-0.6, 1.0)
    # Real-time Earnings Yield & Equity Risk Premium (1/CAPE - 10Y real yield / nominal yield)
    if "earn_cape" in b_macro.columns:
        b_macro["earn_ey_cape"] = 100.0 / b_macro["earn_cape"].replace(0.0, np.nan)
        b_macro["earn_erp_nom"] = b_macro["earn_ey_cape"] - fred_df["y10y"]
        b_macro["earn_erp_real"] = b_macro["earn_ey_cape"] - fred_df["real10y"]
    blocks["macro_pmi_earn"] = b_macro

    # --- 3. YIELD CURVE, RATES, REAL YIELDS, CREDIT, REPO & FED LIQUIDITY ---
    b_rates = pd.DataFrame(index=grid)
    b_rates["y2y"] = fred_df["y2y"]
    b_rates["y10y"] = fred_df["y10y"]
    b_rates["y30y"] = fred_df["y30y"]
    b_rates["y2y_chg_21"] = fred_df["y2y"].diff(21)
    b_rates["y2y_chg_63"] = fred_df["y2y"].diff(63)
    b_rates["y2y_chg_126"] = fred_df["y2y"].diff(126)
    b_rates["y10y_chg_21"] = fred_df["y10y"].diff(21)
    b_rates["y10y_chg_63"] = fred_df["y10y"].diff(63)
    b_rates["y10y_chg_126"] = fred_df["y10y"].diff(126)
    b_rates["t10y2y"] = fred_df["t10y2y"]
    b_rates["t10y3m"] = fred_df["t10y3m"]
    b_rates["t10yff"] = fred_df["t10yff"]
    b_rates["t10y2y_chg_63"] = fred_df["t10y2y"].diff(63)
    b_rates["t10y2y_chg_126"] = fred_df["t10y2y"].diff(126)
    b_rates["curve_fly_2s5s10s"] = 2.0 * fred_df["y5y"] - fred_df["y2y"] - fred_df["y10y"]
    b_rates["real10y"] = fred_df["real10y"]
    b_rates["real10y_chg_21"] = fred_df["real10y"].diff(21)
    b_rates["real10y_chg_63"] = fred_df["real10y"].diff(63)
    b_rates["real10y_chg_126"] = fred_df["real10y"].diff(126)
    b_rates["real5y_chg_63"] = fred_df["real5y"].diff(63)
    # Yield curve inversion flag (and steepening-after-inversion!)
    b_rates["curve_inverted"] = (fred_df["t10y3m"] < 0).where(fred_df["t10y3m"].notna()).astype(float)
    inv_lag126 = fred_df["t10y3m"].rolling(252, min_periods=63).min() < 0
    b_rates["curve_uninverting"] = (inv_lag126 & (fred_df["t10y3m"].diff(63) > 0.3)).astype(float)

    # Overnight repo, SOFR-EFFR funding stress, & Fed Net Liquidity = WALCL - TGA - ON RRP
    rrp_bn = fred_df["rrp"].fillna(0.0)  # already in $B
    walcl_bn = fred_df["walcl"] / 1000.0  # $M -> $B
    tga_bn = fred_df["tga"] / 1000.0      # $M -> $B
    net_liq = (walcl_bn - tga_bn - rrp_bn).where(walcl_bn.notna())
    b_rates["net_liq_chg_21"] = net_liq.pct_change(21, fill_method=None)
    b_rates["net_liq_chg_63"] = net_liq.pct_change(63, fill_method=None)
    b_rates["net_liq_chg_126"] = net_liq.pct_change(126, fill_method=None)
    b_rates["net_liq_z252"] = _zscore_rolling(net_liq.pct_change(63, fill_method=None), 504, 63)
    b_rates["rrp_level_bn"] = fred_df["rrp"]
    b_rates["rrp_chg_21"] = fred_df["rrp"].diff(21)
    b_rates["rrp_chg_63"] = fred_df["rrp"].diff(63)
    b_rates["sofr_effr_spread"] = fred_df["sofr"] - fred_df["effr"]
    b_rates["sofr_effr_z63"] = _zscore_rolling(b_rates["sofr_effr_spread"], 63, 20)
    b_rates["reserves_chg_63"] = fred_df["reserves"].pct_change(63, fill_method=None)
    b_rates["m2_yoy"] = fred_df["m2"].pct_change(252, fill_method=None)
    b_rates["m2_impulse"] = b_rates["m2_yoy"].diff(63)

    # Credit spreads & Financial Conditions
    b_rates["hy_oas"] = fred_df["hy_oas"]
    b_rates["hy_oas_chg_21"] = fred_df["hy_oas"].diff(21)
    b_rates["hy_oas_chg_63"] = fred_df["hy_oas"].diff(63)
    b_rates["hy_oas_z252"] = _zscore_rolling(fred_df["hy_oas"], 252, 63)
    b_rates["ig_oas"] = fred_df["ig_oas"]
    b_rates["ccc_hy_diff"] = fred_df["ccc_oas"] - fred_df["hy_oas"]
    b_rates["nfci"] = fred_df["nfci"]
    b_rates["nfci_chg_21"] = fred_df["nfci"].diff(21)
    b_rates["nfci_chg_63"] = fred_df["nfci"].diff(63)
    b_rates["stlfsi4"] = fred_df["stlfsi4"]
    b_rates["sloos"] = fred_df["sloos"]
    # Credit ETF ratio HYG/LQD & HYG/IEF
    if "HYG" in yf_tr_df and "LQD" in yf_tr_df:
        hyg_lqd = yf_tr_df["HYG"] / yf_tr_df["LQD"]
        b_rates["hyg_lqd_ret_21"] = hyg_lqd.pct_change(21, fill_method=None)
        b_rates["hyg_lqd_ret_63"] = hyg_lqd.pct_change(63, fill_method=None)
    if "HYG" in yf_tr_df and "IEF" in yf_tr_df:
        hyg_ief = yf_tr_df["HYG"] / yf_tr_df["IEF"]
        b_rates["hyg_ief_ret_63"] = hyg_ief.pct_change(63, fill_method=None)
    # Bond vol ^MOVE
    if "^MOVE" in yf_px_df:
        b_rates["move_level"] = yf_px_df["^MOVE"]
        b_rates["move_z252"] = _zscore_rolling(yf_px_df["^MOVE"], 252, 63)
        b_rates["move_chg_21"] = yf_px_df["^MOVE"].pct_change(21, fill_method=None)
    blocks["rates_liq_credit"] = b_rates

    # --- 4. COMMODITIES: OIL, LUMBER/GOLD, COPPER/GOLD, DXY, BTC ---
    b_comm = pd.DataFrame(index=grid)
    # Oil: stitch FRED WTI with CL=F where available
    wti = yf_px_df["CL=F"].where(yf_px_df["CL=F"].notna(), fred_df["wti_fred"])
    brent = yf_px_df["BZ=F"].where(yf_px_df["BZ=F"].notna(), fred_df["brent_fred"])
    b_comm["oil_ret_21"] = wti.pct_change(21, fill_method=None).clip(-0.8, 1.5)
    b_comm["oil_ret_63"] = wti.pct_change(63, fill_method=None).clip(-0.8, 2.0)
    b_comm["oil_ret_126"] = wti.pct_change(126, fill_method=None).clip(-0.8, 2.5)
    b_comm["oil_ret_252"] = wti.pct_change(252, fill_method=None).clip(-0.8, 3.0)
    b_comm["oil_z252"] = _zscore_rolling(np.log(wti.clip(lower=5.0)), 252, 63)
    b_comm["oil_brent_wti_spread"] = (brent - wti) / wti.clip(lower=10.0)

    # Gold spot / futures
    gold_px = px_df["GLD"].where(px_df["GLD"].notna(), yf_px_df.get("GC=F"))
    # Copper / Gold ratio ("Dr. Copper" vs safe-haven Gold)
    if "HG=F" in yf_px_df and "GC=F" in yf_px_df:
        cu_au = yf_px_df["HG=F"] / yf_px_df["GC=F"].replace(0.0, np.nan)
        b_comm["cu_au_ret_21"] = cu_au.pct_change(21, fill_method=None)
        b_comm["cu_au_ret_63"] = cu_au.pct_change(63, fill_method=None)
        b_comm["cu_au_ret_126"] = cu_au.pct_change(126, fill_method=None)
        b_comm["cu_au_z252"] = _zscore_rolling(np.log(cu_au.replace(0.0, np.nan)), 252, 63)
    # Oil / Gold ratio
    oil_au = wti / yf_px_df.get("GC=F", gold_px).replace(0.0, np.nan)
    b_comm["oil_au_ret_63"] = oil_au.pct_change(63, fill_method=None).clip(-0.8, 2.0)
    b_comm["oil_au_z252"] = _zscore_rolling(np.log(oil_au.clip(lower=1e-4)), 252, 63)
    # Silver / Gold ratio
    if "SI=F" in yf_px_df and "GC=F" in yf_px_df:
        au_ag = yf_px_df["GC=F"] / yf_px_df["SI=F"].replace(0.0, np.nan)
        b_comm["au_ag_ret_63"] = au_ag.pct_change(63, fill_method=None)
        b_comm["au_ag_z252"] = _zscore_rolling(au_ag, 252, 63)
    # Lumber / Gold ratio: stitch WOOD/GLD (2008+) and LBR=F/GLD (2022+) via returns (no jump!)
    if "WOOD" in yf_tr_df:
        wood_gld = yf_tr_df["WOOD"] / gold_px.replace(0.0, np.nan)
        b_comm["lumber_gld_ret_21"] = wood_gld.pct_change(21, fill_method=None)
        b_comm["lumber_gld_ret_63"] = wood_gld.pct_change(63, fill_method=None)
        b_comm["lumber_gld_ret_126"] = wood_gld.pct_change(126, fill_method=None)
        b_comm["lumber_gld_z252"] = _zscore_rolling(np.log(wood_gld.replace(0.0, np.nan)), 252, 63)
    if "LBR=F" in yf_px_df:
        lbr_gld = yf_px_df["LBR=F"] / gold_px.replace(0.0, np.nan)
        b_comm["lbr_fut_gld_ret_21"] = lbr_gld.pct_change(21, fill_method=None)
        b_comm["lbr_fut_gld_ret_63"] = lbr_gld.pct_change(63, fill_method=None)
    # Gold miners / Gold (GDX/GLD — risk appetite in metals!)
    if "GDX" in yf_tr_df:
        gdx_gld = yf_tr_df["GDX"] / gold_px.replace(0.0, np.nan)
        b_comm["gdx_gld_ret_21"] = gdx_gld.pct_change(21, fill_method=None)
        b_comm["gdx_gld_ret_63"] = gdx_gld.pct_change(63, fill_method=None)
        b_comm["gdx_gld_z252"] = _zscore_rolling(np.log(gdx_gld.replace(0.0, np.nan)), 252, 63)
    # Broad USD
    dxy = yf_px_df.get("DX-Y.NYB", fred_df["usd_broad"])
    b_comm["dxy_ret_21"] = dxy.pct_change(21, fill_method=None)
    b_comm["dxy_ret_63"] = dxy.pct_change(63, fill_method=None)
    b_comm["dxy_ret_126"] = dxy.pct_change(126, fill_method=None)
    b_comm["dxy_z252"] = _zscore_rolling(dxy, 252, 63)
    # Homebuilders vs SPY (real-economy housing/rate lead!)
    if "XHB" in yf_tr_df:
        xhb_spy = yf_tr_df["XHB"] / px_df["SPY"]
        b_comm["xhb_spy_ret_63"] = xhb_spy.pct_change(63, fill_method=None)
    # Emerging markets vs SPY (global growth/USD risk appetite!)
    if "EEM" in yf_tr_df:
        eem_spy = yf_tr_df["EEM"] / px_df["SPY"]
        b_comm["eem_spy_ret_63"] = eem_spy.pct_change(63, fill_method=None)
    # Small-cap vs Large-cap (IWM/SPY) & Equal-weight vs Cap-weight (RSP/SPY)
    if "IWM" in yf_tr_df:
        b_comm["iwm_spy_ret_63"] = (yf_tr_df["IWM"] / px_df["SPY"]).pct_change(63, fill_method=None)
    if "RSP" in yf_tr_df:
        b_comm["rsp_spy_ret_63"] = (yf_tr_df["RSP"] / px_df["SPY"]).pct_change(63, fill_method=None)
    if "SMH" in yf_tr_df:
        b_comm["smh_spy_ret_63"] = (yf_tr_df["SMH"] / px_df["SPY"]).pct_change(63, fill_method=None)
    if "KRE" in yf_tr_df:
        b_comm["kre_spy_ret_63"] = (yf_tr_df["KRE"] / px_df["SPY"]).pct_change(63, fill_method=None)
    blocks["commodities_fx"] = b_comm

    # --- 5. BITCOIN (dedicated block so we can ablate 2015+ cleanly!) ---
    b_btc = pd.DataFrame(index=grid)
    if "BTC-USD" in yf_tr_df:
        btc = yf_tr_df["BTC-USD"]
        b_btc["btc_ret_21"] = btc.pct_change(21, fill_method=None).clip(-0.8, 3.0)
        b_btc["btc_ret_63"] = btc.pct_change(63, fill_method=None).clip(-0.8, 5.0)
        b_btc["btc_ret_126"] = btc.pct_change(126, fill_method=None).clip(-0.8, 8.0)
        b_btc["btc_log_z252"] = _zscore_rolling(np.log(btc.replace(0.0, np.nan)), 252, 63)
        b_btc["btc_rv21"] = btc.pct_change(fill_method=None).rolling(21, min_periods=10).std() * math.sqrt(252.0)
        b_btc["btc_dd_252"] = btc / btc.rolling(252, min_periods=42).max() - 1.0
    blocks["bitcoin"] = b_btc

    # --- 6. SECTOR ETFS (cyclical vs defensive, energy vs tech, breadth!) ---
    b_sec = pd.DataFrame(index=grid)
    sec_etfs = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB"]
    avail = [s for s in sec_etfs if s in yf_tr_df]
    for s in avail:
        b_sec[f"sec_{s.lower()}_rel63"] = yf_tr_df[s].pct_change(63, fill_method=None) - b_mom["spy_ret_63d"]
    if all(x in yf_tr_df for x in ["XLY", "XLP"]):
        xly_xlp = yf_tr_df["XLY"] / yf_tr_df["XLP"]
        b_sec["sec_xly_xlp_21"] = xly_xlp.pct_change(21, fill_method=None)
        b_sec["sec_xly_xlp_63"] = xly_xlp.pct_change(63, fill_method=None)
        b_sec["sec_xly_xlp_z252"] = _zscore_rolling(np.log(xly_xlp), 252, 63)
    if all(x in yf_tr_df for x in ["XLK", "XLU"]):
        xlk_xlu = yf_tr_df["XLK"] / yf_tr_df["XLU"]
        b_sec["sec_xlk_xlu_63"] = xlk_xlu.pct_change(63, fill_method=None)
    if all(x in yf_tr_df for x in ["XLE", "XLK"]):
        b_sec["sec_xle_xlk_63"] = (yf_tr_df["XLE"] / yf_tr_df["XLK"]).pct_change(63, fill_method=None)
    if all(x in yf_tr_df for x in ["XLF", "XLU"]):
        b_sec["sec_xlf_xlu_63"] = (yf_tr_df["XLF"] / yf_tr_df["XLU"]).pct_change(63, fill_method=None)
    if all(x in yf_tr_df for x in ["XLI", "XLU"]):
        b_sec["sec_xli_xlu_63"] = (yf_tr_df["XLI"] / yf_tr_df["XLU"]).pct_change(63, fill_method=None)
    # Sector ETF breadth (% of 9 core sectors > 50d and 200d SMA)
    if avail:
        sec_px = yf_tr_df[avail]
        b_sec["sec_breadth_50"] = (sec_px > sec_px.rolling(50, min_periods=20).mean()).mean(axis=1)
        b_sec["sec_breadth_200"] = (sec_px > sec_px.rolling(200, min_periods=60).mean()).mean(axis=1)
        b_sec["sec_disp_21"] = sec_px.pct_change(fill_method=None).std(axis=1).rolling(21, min_periods=10).mean() * math.sqrt(252.0)
    # Extend with pre-1998 causal sector indices from DB
    if len(sec_ret_db.columns):
        b_sec["sec_db_cyc_def_21"] = flow_db.get("sec_cyc_def_ret_21")
        b_sec["sec_db_cyc_def_63"] = flow_db.get("sec_cyc_def_ret_63")
        b_sec["sec_db_cyc_def_126"] = flow_db.get("sec_cyc_def_ret_126")
    blocks["sectors"] = b_sec

    # --- 7. VOLATILITY SURFACE & MULTI-ASSET FUTURES CONTANGO ---
    b_vol = pd.DataFrame(index=grid)
    vix = cboe_df.get("vix", pd.Series(np.nan, index=grid))
    vix9d = cboe_df.get("vix9d", pd.Series(np.nan, index=grid))
    vix3m = cboe_df.get("vix3m", pd.Series(np.nan, index=grid))
    vix6m = cboe_df.get("vix6m", pd.Series(np.nan, index=grid))
    vvix = cboe_df.get("vvix", pd.Series(np.nan, index=grid))
    skew = cboe_df.get("skew", pd.Series(np.nan, index=grid))
    ovx = cboe_df.get("ovx", pd.Series(np.nan, index=grid))
    gvz = cboe_df.get("gvz", pd.Series(np.nan, index=grid))
    cor1m = cboe_df.get("cor1m", pd.Series(np.nan, index=grid))
    cor3m = cboe_df.get("cor3m", pd.Series(np.nan, index=grid))

    b_vol["vix"] = vix
    b_vol["vix_z252"] = _zscore_rolling(vix, 252, 63)
    b_vol["vix_pct252"] = _pct_rank(vix, 252, 63)
    b_vol["vix_chg_5d"] = vix.pct_change(5, fill_method=None)
    b_vol["vix_chg_21d"] = vix.pct_change(21, fill_method=None)
    b_vol["vrp_spy"] = vix / 100.0 - b_mom["spy_rv21"]
    b_vol["vrp_spy_z252"] = _zscore_rolling(b_vol["vrp_spy"], 252, 63)

    b_vol["vvix"] = vvix
    b_vol["vvix_z252"] = _zscore_rolling(vvix, 252, 63)
    b_vol["vvix_vix_ratio"] = (vvix / vix.replace(0.0, np.nan)).clip(1.0, 15.0)
    b_vol["skew"] = skew
    b_vol["skew_z252"] = _zscore_rolling(skew, 252, 63)
    b_vol["skew_ma10"] = skew.rolling(10, min_periods=3).mean()
    b_vol["skew_vix_ratio"] = skew / vix.replace(0.0, np.nan)
    b_vol["ovx"] = ovx
    b_vol["ovx_z252"] = _zscore_rolling(ovx, 252, 63)
    b_vol["gvz"] = gvz
    b_vol["gvz_z252"] = _zscore_rolling(gvz, 252, 63)
    b_vol["gvz_vix_ratio"] = gvz / vix.replace(0.0, np.nan)
    b_vol["cor1m"] = cor1m
    b_vol["cor1m_z252"] = _zscore_rolling(cor1m, 252, 63)
    b_vol["cor_slope_3m_1m"] = cor3m - cor1m

    # VIX Term Structure Contango / Backwardation (short, mid, long)
    b_vol["vix_term_3m_1m"] = (vix3m / vix.replace(0.0, np.nan)) - 1.0
    b_vol["vix_term_6m_1m"] = (vix6m / vix.replace(0.0, np.nan)) - 1.0
    b_vol["vix_term_1m_9d"] = (vix / vix9d.replace(0.0, np.nan)) - 1.0
    b_vol["vix_term_3m_1m_chg10"] = b_vol["vix_term_3m_1m"].diff(10)
    b_vol["vix_backwardation"] = (vix > vix3m).where(vix3m.notna()).astype(float)

    # Real CBOE VX Futures Contango M1..M6 (2013-2026+)
    for col in ["vx_contango_pct", "vx_roll_yield_ann", "vx_slope_m4_m1", "vx_slope_m6_m1", "vx_curvature", "vx_oi_ratio_m1_m2", "vx_contango_chg_5d", "vx_contango_chg_21d"]:
        if col in vx_df.columns:
            b_vol[col] = vx_df[col]
    if "vx_m1" in vx_df.columns:
        b_vol["vx_m1_vix_basis"] = (vx_df["vx_m1"] / vix.replace(0.0, np.nan)) - 1.0

    # Commodity Futures Contango / Roll-Yield Proxies!
    # Oil: DBO (optimum-yield roll) vs USO (front-month roll) -> rising USO/DBO = backwardation (tight supply), falling = contango (glut)!
    if all(x in yf_tr_df for x in ["USO", "DBO"]):
        uso_dbo = yf_tr_df["USO"] / yf_tr_df["DBO"]
        b_vol["contango_oil_proxy_21"] = uso_dbo.pct_change(21, fill_method=None)
        b_vol["contango_oil_proxy_63"] = uso_dbo.pct_change(63, fill_method=None)
        b_vol["contango_oil_proxy_z252"] = _zscore_rolling(uso_dbo.pct_change(63, fill_method=None), 252, 63)
    if "USO" in yf_tr_df and "CL=F" in yf_px_df:
        uso_cl = yf_tr_df["USO"] / yf_px_df["CL=F"].clip(lower=10.0)
        b_vol["contango_uso_spot_roll_63"] = uso_cl.pct_change(63, fill_method=None).clip(-0.5, 0.5)
    # Nat Gas roll-drag proxy: UNG total return vs NG=F spot
    if "UNG" in yf_tr_df and "NG=F" in yf_px_df:
        ung_ng = yf_tr_df["UNG"] / yf_px_df["NG=F"].clip(lower=1.0)
        b_vol["contango_ng_roll_63"] = ung_ng.pct_change(63, fill_method=None).clip(-0.6, 0.6)
    # Gold futures basis vs GLD (carry/convenience yield proxy)
    if "GC=F" in yf_px_df:
        gc_gld = yf_px_df["GC=F"] / px_df["GLD"].replace(0.0, np.nan)
        b_vol["contango_gold_basis_21"] = gc_gld.pct_change(21, fill_method=None).clip(-0.2, 0.2)
    # Treasury roll/curve carry proxy: TLT/IEF & IEF/SHY
    if "IEF" in yf_tr_df and "SHY" in yf_tr_df:
        b_vol["tsy_curve_tlt_ief_63"] = (px_df["TLT"] / yf_tr_df["IEF"]).pct_change(63, fill_method=None)
        b_vol["tsy_curve_ief_shy_63"] = (yf_tr_df["IEF"] / yf_tr_df["SHY"]).pct_change(63, fill_method=None)
    blocks["vol_contango"] = b_vol

    # --- 8. OPTIONS GEX/DIX + OPEX CALENDAR ---
    b_opt = _build_dix_gex(grid)
    b_opex = _build_opex_features(grid)
    blocks["gex_dix"] = b_opt
    blocks["opex_cal"] = b_opex

    # --- 9. S&P 500 $S_T$-FREE MONEY FLOW (from data/nashboard.db!) ---
    flow_cols = [c for c in flow_db.columns if c != "flow_ew_ret"]
    b_flow = flow_db[flow_cols].copy()
    b_flow["flow_vwap_breadth_z252"] = _zscore_rolling(b_flow["flow_vwap_breadth_126"], 252, 63)
    b_flow["flow_cmf_63_z252"] = _zscore_rolling(b_flow["flow_cmf_63"], 252, 63)
    b_flow["flow_abs_pc1_z252"] = _zscore_rolling(b_flow["flow_absorption_pc1"], 252, 63)
    blocks["money_flow"] = b_flow

    # --- 10. KALMAN-NET MULTI-DCC & SPY/EW (strictly OOS 2008-2026!) ---
    b_kf = kf_df.copy()
    if "kn_ew_vol_hat" in b_kf and "vix" in b_vol:
        # Implied vs Kalman-Net predicted VRP (rich risk-regime indicator!)
        b_kf["kn_vix_minus_ew_vol"] = (b_vol["vix"] / 100.0) - b_kf["kn_ew_vol_hat"]
    if "kn_spy_vol_hat" in b_kf and "vix" in b_vol:
        b_kf["kn_spy_vrp"] = (b_vol["vix"] / 100.0) - b_kf["kn_spy_vol_hat"]
    if "cor1m" in b_vol and "kn_avg_corr" in b_kf:
        # Implied correlation (COR1M) minus Kalman-Net realized/predicted sector correlation!
        b_kf["kn_corr_risk_prem"] = (b_vol["cor1m"] / 100.0) - b_kf["kn_avg_corr"]
    blocks["kalman"] = b_kf

    # Combine all features cleanly (replace inf with nan)
    X_all = pd.concat(list(blocks.values()), axis=1)
    X_all = X_all.replace([np.inf, -np.inf], np.nan)
    block_map = {name: list(df.columns) for name, df in blocks.items()}

    # Extra macro targets (for Granger lead-lag discovery study!)
    macro_targets = pd.DataFrame({
        "pmi_proxy": b_macro["pmi_proxy_comp"],
        "indpro_yoy": b_macro["indpro_yoy"],
        "eps_yoy": b_macro.get("earn_eps_yoy"),
        "corp_profits_yoy": b_macro["corp_profits_yoy"],
        "cpi_yoy": b_macro["cpi_yoy"],
        "icsa_yoy": b_macro["icsa_yoy"],
        "hy_oas": fred_df["hy_oas"],
        "y10y": fred_df["y10y"],
        "t10y2y": fred_df["t10y2y"],
        "oil_ret_63": b_comm["oil_ret_63"],
        "cu_au_ret_63": b_comm.get("cu_au_ret_63"),
        "lumber_gld_ret_63": b_comm.get("lumber_gld_ret_63"),
        "net_liq_chg_63": b_rates["net_liq_chg_63"],
        "dxy_ret_63": b_comm["dxy_ret_63"],
        "vix": b_vol["vix"],
    }, index=grid)

    summary = {k: len(v) for k, v in block_map.items()}
    print(f"[FEAT] Built {X_all.shape[1]} features across {len(blocks)} blocks: {summary}")
    ds = {
        "grid": grid,
        "prices": px_df,
        "returns": ret_df,
        "cash_ret": cash_ret,
        "features": X_all,
        "blocks": blocks,
        "block_map": block_map,
        "macro_targets": macro_targets,
        "fred": fred_df,
        "cboe": cboe_df,
        "yf_tr": yf_tr_df,
        "yf_px": yf_px_df,
    }

    # --- 11. CAUSAL GRANGER LEAD-LAG & NOWCAST BLOCK (matches production feature_dataset.pkl) ---
    from granger import build_causal_granger_features

    b_granger = build_causal_granger_features(ds)
    blocks["granger"] = b_granger
    block_map["granger"] = list(b_granger.columns)
    X_all = pd.concat([X_all, b_granger], axis=1).replace([np.inf, -np.inf], np.nan)
    ds["features"] = X_all
    print(f"[FEAT] Final feature count with granger block: {X_all.shape[1]} across {len(blocks)} blocks")
    return ds


if __name__ == "__main__":
    ds = build_dataset()
    out = DATA_DIR / "feature_dataset.pkl"
    pd.to_pickle(ds, out)
    print(f"Saved {out} ({out.stat().st_size/1e6:.1f} MB)")
