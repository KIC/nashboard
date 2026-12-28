"""Daily pure-NumPy Model Portfolio updater backed 100% by SQLite.

Refreshes incremental raw market/macro feeds into `model_portfolio_raw_series`, builds
causal daily features (zero PyTorch, zero SciPy, zero scikit-learn), runs pure-NumPy
Stage 13 inference using the frozen quarterly weights in `model_portfolio_weights.npz`
ONLY for new trading days after the last stored prediction, re-runs the fast (<50 ms)
Stage 13 simulator, and atomically updates:
  - `model_portfolio_daily_preds`
  - `model_portfolio_history`
  - `model_portfolio_events`
  - `model_portfolio_feeds`
  - `model_portfolio_state`
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import datetime as dt
import gzip
import io
import json
import logging
import math
import time
import traceback as tb_mod
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import yfinance as yf

from app.config import Settings
from app.db import get_conn
from app.services.kalman_sector_risk import (
    CYCLICAL_SECTORS as _CYCLICAL_SECTORS,
)
from app.services.kalman_sector_risk import (
    DEFENSIVE_SECTORS as _DEFENSIVE_SECTORS,
)
from app.services.kalman_sector_risk import (
    compute_kalman_features_df,
)
from app.services.market_store import load_market_bars
from app.services.model_portfolio import clear_model_portfolio_cache
from app.services.model_portfolio_np import (
    DEFAULT_WEIGHTS_PATH,
    compute_downside_semivol_np,
    infer_stage13_day,
    load_model_weights,
    rolling_price_perm_entropy_np,
)
from app.services.volatility import _third_friday, vx_expiry_candidates

logger = logging.getLogger("nashboard.model_portfolio_daily")

KALMAN_OOS_HIST_PATH = (
    Path(__file__).resolve().parent.parent / "assets" / "kalman_oos_history.csv.gz"
)
OOS_PREDS_SEED_PATH = (
    Path(__file__).resolve().parent.parent / "assets" / "model_portfolio_oos_preds.csv.gz"
)

DEFAULT_FEED_CATALOG: tuple[tuple[str, str, str, int, str | None], ...] = (
    ("cboe_COR1M", "CBOE Implied Correlation (COR1M)", "Vol Surface", 5, None),
    ("cboe_SKEW", "CBOE SKEW Index", "Vol Surface", 5, None),
    ("cboe_VIX", "CBOE VIX Index", "Vol Surface", 5, "^VIX"),
    ("cboe_VIX3M", "CBOE VIX3M Term Structure", "Vol Surface", 5, "^VIX3M"),
    ("cboe_VVIX", "CBOE VVIX (Vol of VIX)", "Vol Surface", 5, "^VVIX"),
    ("db_kalman_multi", "Kalman-Net Multi-DCC OOS", "Nashboard DB", 7, None),
    ("db_sp500_flow", "S&P 500 Clean Money Flow (DB)", "Nashboard DB", 5, None),
    ("db_vx_futures", "CBOE VX Futures M1-M6 (DB)", "Nashboard DB", 5, None),
    ("fred_BAMLH0A0HYM2", "High Yield OAS (FRED)", "Macro (FRED)", 6, None),
    ("fred_CP", "Corporate Profits (FRED, Qtrly)", "Macro (FRED)", 200, None),
    ("fred_CPIAUCSL", "CPI Inflation (FRED)", "Macro (FRED)", 75, None),
    ("fred_DFII10", "10Y Real Yield TIPS (FRED)", "Macro (FRED)", 5, None),
    ("fred_DTB3", "3M T-Bill Cash Rate (FRED)", "Macro (FRED)", 6, None),
    ("fred_GACDFSA066MSFRBPHI", "Philly Fed Mfg PMI Proxy (FRED)", "Macro (FRED)", 45, None),
    ("fred_GACDISA066MSFRBNY", "Empire State Mfg Proxy (FRED)", "Macro (FRED)", 45, None),
    ("fred_ICSA", "Initial Jobless Claims (FRED)", "Macro (FRED)", 14, None),
    ("fred_NFCI", "Chicago Fed NFCI (FRED)", "Macro (FRED)", 14, None),
    ("fred_RRPONTSYD", "Overnight RRP Facility (FRED)", "Macro (FRED)", 6, None),
    ("fred_SOFR", "SOFR Overnight Rate (FRED)", "Macro (FRED)", 6, None),
    ("fred_T10Y2Y", "Yield Curve 10Y-2Y (FRED)", "Macro (FRED)", 5, None),
    ("fred_WALCL", "Fed Balance Sheet H.4.1 (FRED)", "Macro (FRED)", 14, None),
    ("shiller_eps", "Shiller S&P 500 Earnings & CAPE", "Macro (FRED)", 90, None),
    ("squeezemetrics_gex", "SqueezeMetrics DIX & GEX", "Options / GEX", 6, None),
    ("yf_GLD", "Gold ETF (GLD)", "Market ETFs", 5, "GLD"),
    ("yf_RSP", "Equal-Weight S&P 500 (RSP)", "Market ETFs", 5, None),
    ("yf_SPY", "S&P 500 ETF (SPY)", "Market ETFs", 5, "SPY"),
    ("yf_TLT", "20+Y Treasury ETF (TLT)", "Market ETFs", 5, "TLT"),
    ("yf_XLE", "Energy Select Sector ETF (XLE Fallback)", "Market ETFs", 5, None),
)

FRED_LAG_DAYS: dict[str, int] = {
    "DTB3": 1, "DGS3MO": 1, "DGS1": 1, "DGS2": 1, "DGS5": 1, "DGS10": 1, "DGS30": 1,
    "T10Y2Y": 1, "T10Y3M": 1, "T10YFF": 1, "DFF": 1, "DFII5": 1, "DFII10": 1,
    "T5YIE": 1, "T10YIE": 1, "T5YIFR": 1,
    "SOFR": 1, "EFFR": 1, "RRPONTSYD": 1,
    "BAMLH0A0HYM2": 1, "BAMLC0A0CM": 1, "BAMLH0A3HYC": 1,
    "DCOILWTICO": 2, "DCOILBRENTEU": 2, "DTWEXBGS": 2,
    "MORTGAGE30US": 2, "WALCL": 2, "WTREGEN": 2, "WRESBAL": 2,
    "ICSA": 6, "CCSA": 12, "NFCI": 7, "ANFCI": 7, "STLFSI4": 7,
    "GACDFSA066MSFRBPHI": 22, "GACDISA066MSFRBNY": 22,
    "UNRATE": 38, "PAYEMS": 38, "MANEMP": 38, "AWHMAN": 38, "UEMPMEAN": 38, "AWHAETP": 38,
    "UMCSENT": 32, "INDPRO": 48, "RSXFS": 48, "PERMIT": 50, "HOUST": 50,
    "DGORDER": 56, "NEWORDER": 56, "CPIAUCSL": 45, "CPILFESL": 45, "PCEPI": 60,
    "CFNAI": 52, "M2SL": 58, "USSLIND": 60, "JTSJOL": 65, "ISRATIO": 75,
    "CP": 120, "CPATAX": 120, "DRTSCILM": 110,
}

FRED_ALIASES: dict[str, str] = {
    "GACDFSA066MSFRBPHI": "philly_fed", "GACDISA066MSFRBNY": "empire_mfg",
    "INDPRO": "indpro", "DGORDER": "durable_orders", "NEWORDER": "capex_orders",
    "MANEMP": "mfg_emp", "AWHMAN": "mfg_avg_hours", "PERMIT": "permits", "HOUST": "starts",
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

YF_TR_TICKERS = [
    "SPY", "GLD", "TLT", "SHV", "BIL", "IEF", "SHY",
    "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC",
    "USO", "DBO", "BNO", "UNG", "DBC", "GSG", "SLV", "GDX", "CPER", "WOOD",
    "HYG", "LQD", "TIP", "EMB", "UUP", "EEM", "FXI", "EWJ", "IWM", "QQQ", "RSP",
    "SMH", "KRE", "XHB", "JNK", "BTC-USD", "ETH-USD",
]

YF_PX_TICKERS = [
    "CL=F", "BZ=F", "LBR=F", "GC=F", "SI=F", "HG=F", "NG=F", "ZC=F",
    "DX-Y.NYB", "^MOVE", "^TNX", "^TYX", "^FVX", "^IRX", "^GSPC",
]

CBOE_INDICES = ["VIX", "VIX9D", "VIX3M", "VIX6M", "VVIX", "SKEW", "OVX", "GVZ", "COR1M", "COR3M"]

_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; Nashboard/1.0)", "Accept": "*/*"}


def _safe_ticker(ticker: str) -> str:
    return ticker.replace("^", "_").replace("=", "_").replace("-", "_")


def _zscore_rolling(s: pd.Series, win: int = 252, min_p: int = 63) -> pd.Series:
    mu = s.rolling(win, min_periods=min_p).mean()
    sd = s.rolling(win, min_periods=min_p).std()
    return ((s - mu) / sd.replace(0.0, np.nan)).clip(-5.0, 5.0)


def _pct_rank(s: pd.Series, win: int = 252, min_p: int = 63) -> pd.Series:
    return s.rolling(win, min_periods=min_p).rank(pct=True)


def _vix_expiry(year: int, month: int) -> dt.date:
    return vx_expiry_candidates(year, month)[0]


def _fetch_csv_series_delta(
    client: httpx.Client,
    url: str,
    source_id: str,
    *,
    full_history: bool = False,
    delta_days: int = 180,
    match_col: str | None = None,
) -> tuple[str | None, list[tuple[str, str, float]]]:
    try:
        r = client.get(url, timeout=25.0)
        if r.status_code != 200 or not r.text.strip():
            return f"{source_id} (HTTP {r.status_code})", []
        df = pd.read_csv(io.StringIO(r.text))
        if df.shape[1] < 2:
            return f"{source_id} (malformed CSV)", []
        val_col = df.columns[1]
        if match_col is not None:
            close_cols = [c for c in df.columns if "close" in c.lower() or c.lower() == match_col.lower()]
            val_col = close_cols[0] if close_cols else df.columns[-1]
        dates = pd.to_datetime(df[df.columns[0]], errors="coerce")
        vals = pd.to_numeric(df[val_col], errors="coerce")
        cutoff = pd.Timestamp("1990-01-01") if full_history else pd.Timestamp.now() - pd.Timedelta(days=delta_days)
        rows: list[tuple[str, str, float]] = [
            (source_id, d.strftime("%Y-%m-%d"), float(v))
            for d, v in zip(dates, vals, strict=True)
            if pd.notna(d) and d >= cutoff and pd.notna(v) and math.isfinite(float(v))
        ]
        return None, rows
    except Exception as exc:  # noqa: BLE001
        logger.debug("CSV fetch failed for %s: %s", source_id, exc)
        return f"{source_id} ({str(exc)[:80]})", []


def _fetch_fred_delta(
    client: httpx.Client,
    sid: str,
    *,
    full_history: bool = False,
) -> tuple[str | None, list[tuple[str, str, float]]]:
    return _fetch_csv_series_delta(
        client,
        f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}",
        f"fred:{sid}",
        full_history=full_history,
        delta_days=180,
    )


def _fetch_cboe_delta(
    client: httpx.Client,
    sym: str,
    *,
    full_history: bool = False,
) -> tuple[str | None, list[tuple[str, str, float]]]:
    return _fetch_csv_series_delta(
        client,
        f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{sym}_History.csv",
        f"cboe:{sym}",
        full_history=full_history,
        delta_days=90,
        match_col=sym,
    )


def _fetch_dix_delta(
    client: httpx.Client,
    *,
    full_history: bool = False,
) -> tuple[str | None, list[tuple[str, str, float]]]:
    url = "https://squeezemetrics.com/monitor/static/DIX.csv"
    try:
        r = client.get(url, timeout=25.0)
        if r.status_code != 200 or not r.text.strip():
            return f"misc:DIX (HTTP {r.status_code})", []
        df = pd.read_csv(io.StringIO(r.text))
        dates = pd.to_datetime(df["date"], errors="coerce")
        dix = pd.to_numeric(df["dix"], errors="coerce")
        gex = pd.to_numeric(df["gex"], errors="coerce")
        cutoff = pd.Timestamp("1990-01-01") if full_history else pd.Timestamp.now() - pd.Timedelta(days=90)
        rows: list[tuple[str, str, float]] = []
        for d, dv, gv in zip(dates, dix, gex, strict=True):
            if pd.notna(d) and d >= cutoff:
                ds = d.strftime("%Y-%m-%d")
                if pd.notna(dv) and math.isfinite(float(dv)):
                    rows.append(("misc:DIX", ds, float(dv)))
                if pd.notna(gv) and math.isfinite(float(gv)):
                    rows.append(("misc:GEX", ds, float(gv)))
        return None, rows
    except Exception as exc:  # noqa: BLE001
        logger.debug("DIX fetch failed: %s", exc)
        return f"misc:DIX ({str(exc)[:80]})", []


def _fetch_shiller_delta(
    client: httpx.Client,
    *,
    full_history: bool = False,
) -> tuple[str | None, list[tuple[str, str, float]]]:
    urls = [
        "https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv",
        "https://datahub.io/core/s-and-p-500/_r/-/data/data.csv",
    ]
    last_err = "unavailable"
    for url in urls:
        try:
            r = client.get(url, timeout=25.0)
            if r.status_code != 200 or not r.text.strip() or "Earnings" not in r.text.splitlines()[0]:
                last_err = f"HTTP {r.status_code}"
                continue
            df = pd.read_csv(io.StringIO(r.text))
            dates = pd.to_datetime(df["Date"], errors="coerce")
            cutoff = pd.Timestamp("1990-01-01") if full_history else pd.Timestamp.now() - pd.Timedelta(days=730)
            rows: list[tuple[str, str, float]] = []
            for col, sid in [
                ("Earnings", "misc:shiller_earnings"),
                ("Dividend", "misc:shiller_dividend"),
                ("PE10", "misc:shiller_pe10"),
                ("Real Earnings", "misc:shiller_real_earnings"),
            ]:
                if col not in df.columns:
                    continue
                vals = pd.to_numeric(df[col], errors="coerce")
                for d, v in zip(dates, vals, strict=True):
                    if pd.notna(d) and d >= cutoff and pd.notna(v) and math.isfinite(float(v)):
                        rows.append((sid, d.strftime("%Y-%m-%d"), float(v)))
            return None, rows
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)[:80]
    return f"misc:shiller ({last_err})", []


def _fetch_yf_delta_batch(
    tickers: list[str],
    auto_adjust: bool,
    prefix: str,
    *,
    full_history: bool = False,
) -> tuple[str | None, list[tuple[str, str, float]]]:
    rows: list[tuple[str, str, float]] = []
    try:
        dl_kwargs: dict[str, Any] = {
            "interval": "1d",
            "auto_adjust": auto_adjust,
            "progress": False,
            "threads": True,
        }
        if full_history:
            dl_kwargs["start"] = "1993-01-01"
        else:
            dl_kwargs["period"] = "3mo"
        df = yf.download(tickers, **dl_kwargs)
        if df is None or df.empty:
            return f"yf:{prefix} (empty response)", []
        close = df["Close"] if isinstance(df.columns, pd.MultiIndex) else df[["Close"]]
        if not isinstance(close, pd.DataFrame):
            close = close.to_frame(name=tickers[0])
        for sym in close.columns:
            col = close[sym].dropna()
            src_id = f"yf:{prefix}_{_safe_ticker(str(sym))}"
            for d, v in col.items():
                if math.isfinite(float(v)) and float(v) > 0:
                    rows.append((src_id, pd.Timestamp(d).strftime("%Y-%m-%d"), float(v)))
        return None, rows
    except Exception as exc:  # noqa: BLE001
        logger.warning("yfinance %s delta fetch failed: %s", prefix, exc)
        return f"yf:{prefix} ({str(exc)[:80]})", []


def refresh_raw_feeds_in_db(db_path: Path, *, full_history: bool = False) -> tuple[int, list[str]]:
    """Incrementally fetch latest daily deltas (or full history on empty DB) into SQLite."""
    rows: list[tuple[str, str, float]] = []
    failed_feeds: list[str] = []

    with httpx.Client(headers=_HEADERS, follow_redirects=True) as client, ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_fetch_fred_delta, client, sid, full_history=full_history) for sid in FRED_ALIASES]
        futs += [pool.submit(_fetch_cboe_delta, client, sym, full_history=full_history) for sym in CBOE_INDICES]
        futs.append(pool.submit(_fetch_dix_delta, client, full_history=full_history))
        futs.append(pool.submit(_fetch_shiller_delta, client, full_history=full_history))
        for fut in futs:
            err, chunk = fut.result()
            if err:
                failed_feeds.append(err)
            rows.extend(chunk)

    for prefix, tickers, auto_adj in [("tr", YF_TR_TICKERS, True), ("px", YF_PX_TICKERS, False)]:
        err, chunk = _fetch_yf_delta_batch(
            tickers, auto_adjust=auto_adj, prefix=prefix, full_history=full_history
        )
        if err:
            failed_feeds.append(err)
        rows.extend(chunk)

    if not rows:
        return 0, failed_feeds

    now_iso = datetime.now(UTC).isoformat()
    with get_conn(db_path) as conn:
        for i in range(0, len(rows), 20000):
            conn.executemany(
                """
                INSERT OR REPLACE INTO model_portfolio_raw_series (source_id, obs_date, value)
                VALUES (?, ?, ?)
                """,
                rows[i : i + 20000],
            )
        max_rows = conn.execute(
            "SELECT source_id, MAX(obs_date) AS max_d FROM model_portfolio_raw_series GROUP BY source_id"
        ).fetchall()
        max_map = {str(r["source_id"]): str(r["max_d"]) for r in max_rows}

        feed_updates: list[tuple[str, str, str]] = []
        for row in conn.execute("SELECT source_id FROM model_portfolio_feeds").fetchall():
            fid = str(row["source_id"])
            raw_key = None
            if fid.startswith("yf_"):
                raw_key = f"yf:tr_{_safe_ticker(fid[3:])}"
            elif fid.startswith("cboe_"):
                raw_key = f"cboe:{fid[5:]}"
            elif fid.startswith("fred_"):
                raw_key = f"fred:{fid[5:]}"
            elif fid == "squeezemetrics_gex":
                raw_key = "misc:GEX"
            elif fid == "shiller_eps":
                raw_key = "misc:shiller_earnings"
            if raw_key and raw_key in max_map:
                feed_updates.append((max_map[raw_key], now_iso, fid))
        if feed_updates:
            conn.executemany(
                "UPDATE model_portfolio_feeds SET last_date = ?, updated_at = ? WHERE source_id = ?",
                feed_updates,
            )
    logger.info(
        "Refreshed %d raw model-portfolio feed points in SQLite (failed=%d)",
        len(rows),
        len(failed_feeds),
    )
    return len(rows), failed_feeds


def _load_raw_series_map(db_path: Path) -> dict[str, pd.Series]:
    """Load all cached raw time series from `model_portfolio_raw_series` into pandas Series."""
    with get_conn(db_path) as conn:
        rows = conn.execute(
            "SELECT source_id, obs_date, value FROM model_portfolio_raw_series ORDER BY source_id, obs_date"
        ).fetchall()
    buckets: dict[str, tuple[list[str], list[float]]] = {}
    for r in rows:
        sid = str(r["source_id"])
        if sid not in buckets:
            buckets[sid] = ([], [])
        buckets[sid][0].append(str(r["obs_date"]))
        buckets[sid][1].append(float(r["value"]))
    out: dict[str, pd.Series] = {}
    for sid, (ds, vs) in buckets.items():
        s = pd.Series(vs, index=pd.to_datetime(ds), dtype=np.float64)
        out[sid] = s[~s.index.duplicated(keep="last")].sort_index()
    return out


def _align_pit(series: pd.Series | None, lag_days: int, grid: pd.DatetimeIndex) -> pd.Series:
    if series is None or series.empty:
        return pd.Series(np.nan, index=grid, dtype=float)
    s = series.copy()
    s.index = s.index + pd.Timedelta(days=lag_days)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.reindex(grid.union(s.index)).sort_index().ffill().reindex(grid)


def _align_fred_pit(series: pd.Series | None, sid: str, grid: pd.DatetimeIndex) -> pd.Series:
    return _align_pit(series, FRED_LAG_DAYS.get(sid, 45), grid)


def _load_vx_features_from_db(db_path: Path, grid: pd.DatetimeIndex) -> pd.DataFrame:
    """Compute VX M1..M6 term-structure contango features from SQLite `vx_futures_bars`."""
    out = pd.DataFrame(index=grid)
    try:
        with get_conn(db_path) as conn:
            rows = conn.execute(
                """
                SELECT trade_date, expiry_date, settle, open_interest
                FROM vx_futures_bars
                WHERE settle > 0 AND trade_date >= '2004-01-01'
                ORDER BY trade_date ASC, expiry_date ASC
                """
            ).fetchall()
    except Exception:  # noqa: BLE001
        return out
    if not rows:
        return out
    df = pd.DataFrame(
        [(r["trade_date"], r["expiry_date"], float(r["settle"]), float(r["open_interest"])) for r in rows],
        columns=["trade_date", "expiry_date", "settle", "oi"],
    )
    df["dt"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values(["dt", "expiry_date"])
    df["rank"] = df.groupby("dt").cumcount() + 1
    df = df[df["rank"] <= 6]
    piv = df.pivot(index="dt", columns="rank", values="settle").reindex(grid).ffill(limit=3)
    oi_piv = df.pivot(index="dt", columns="rank", values="oi").reindex(grid).ffill(limit=3)
    if 1 in piv and 2 in piv:
        m1, m2 = piv[1], piv[2]
        out["vx_m1"] = m1
        out["vx_contango_pct"] = (m2 / m1.replace(0.0, np.nan)) - 1.0
        out["vx_roll_yield_ann"] = out["vx_contango_pct"] * 12.0
        out["vx_contango_chg_5d"] = out["vx_contango_pct"].diff(5)
        out["vx_contango_chg_21d"] = out["vx_contango_pct"].diff(21)
        if 4 in piv:
            out["vx_slope_m4_m1"] = (piv[4] / m1.replace(0.0, np.nan)) - 1.0
        if 6 in piv:
            out["vx_slope_m6_m1"] = (piv[6] / m1.replace(0.0, np.nan)) - 1.0
        if 3 in piv:
            out["vx_curvature"] = (m2 - m1) - (piv[3] - m2)
        if 1 in oi_piv and 2 in oi_piv:
            out["vx_oi_ratio_m1_m2"] = oi_piv[1] / oi_piv[2].replace(0.0, np.nan)
    return out


def _load_sector_returns_for_kalman(db_path: Path, end_date: pd.Timestamp) -> pd.DataFrame:
    """Aggregate daily 11-sector equal-weight returns directly in SQLite (fast full history)."""
    sql = """
        WITH ordered_bars AS (
            SELECT
                b.symbol,
                b.bar_date,
                b.close,
                LAG(b.close) OVER (PARTITION BY b.symbol ORDER BY b.bar_date) AS prev_close,
                c.sector
            FROM sp500_daily_bars b
            JOIN sp500_constituents c ON c.symbol = b.symbol
            WHERE c.is_active = 1 AND b.close > 0 AND b.bar_date <= ?
        )
        SELECT
            sector,
            bar_date,
            AVG(
                CASE
                    WHEN prev_close IS NOT NULL AND prev_close > 0
                    THEN MAX(-0.5, MIN(0.5, (close - prev_close) / prev_close))
                    ELSE NULL
                END
            ) AS avg_ret
        FROM ordered_bars
        GROUP BY sector, bar_date
        ORDER BY bar_date ASC, sector ASC
    """
    with get_conn(db_path) as conn:
        rows = conn.execute(sql, (end_date.strftime("%Y-%m-%d"),)).fetchall()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(
        [(r["bar_date"], r["sector"], r["avg_ret"]) for r in rows],
        columns=["bar_date", "sector", "avg_ret"],
    )
    df["bar_date"] = pd.to_datetime(df["bar_date"])
    return df.pivot(index="bar_date", columns="sector", values="avg_ret").sort_index()


def _load_live_kalman_features(
    db_path: Path,
    grid: pd.DatetimeIndex,
    spy_px: pd.Series,
    vix: pd.Series,
    cor1m: pd.Series,
) -> pd.DataFrame:
    """Keep expanding-OOS `kalman_oos_history.csv.gz` bit-exact and append live tail rows.

    Delegates all Kalman math to `kalman_sector_risk.compute_kalman_features_df` and
    reuses `market_store.load_market_bars` for SPY High/Low candles.
    """
    if not KALMAN_OOS_HIST_PATH.exists():
        return pd.DataFrame(index=grid)

    df_hist = pd.read_csv(KALMAN_OOS_HIST_PATH, index_col=0, parse_dates=True).sort_index()
    last_oos_dt = df_hist.index.max()
    kf_df = df_hist

    if not grid.empty and grid[-1] > last_oos_dt:
        try:
            sec_ret = _load_sector_returns_for_kalman(db_path, grid[-1])
            spy_h = spy_l = None
            try:
                mb_bars = load_market_bars(db_path, "SPY", "1d")
                if mb_bars:
                    mb_df = pd.DataFrame(mb_bars)
                    mb_idx = pd.to_datetime(mb_df["time"])
                    spy_h = pd.Series(mb_df["high"].to_numpy(dtype=float), index=mb_idx)
                    spy_l = pd.Series(mb_df["low"].to_numpy(dtype=float), index=mb_idx)
            except Exception:  # noqa: BLE001
                spy_h = spy_l = None

            df_np = (
                compute_kalman_features_df(sec_ret, spy_close=spy_px, spy_high=spy_h, spy_low=spy_l)
                if not sec_ret.empty
                else None
            )
            if df_np is not None and not df_np.empty:
                df_tail = df_np.loc[df_np.index > last_oos_dt]
                if not df_tail.empty:
                    stitched = pd.concat(
                        [df_hist, df_tail.reindex(columns=df_hist.columns)], axis=0
                    ).sort_index()
                    new_mask = stitched.index > last_oos_dt
                    # Recompute rolling derived columns causally across seam for ONLY new rows
                    stitched.loc[new_mask, "kn_disp_pct_3y"] = (
                        stitched["kn_disp_hat"].rolling(756, min_periods=63).rank(pct=True).loc[new_mask]
                    )
                    stitched.loc[new_mask, "kn_ew_vol_pct_3y"] = (
                        stitched["kn_ew_vol_hat"].rolling(756, min_periods=63).rank(pct=True).loc[new_mask]
                    )
                    stitched.loc[new_mask, "kn_disp_chg_21d"] = (
                        stitched["kn_disp_hat"].pct_change(21, fill_method=None).loc[new_mask]
                    )
                    stitched.loc[new_mask, "kn_ew_vol_chg_5d"] = (
                        stitched["kn_ew_vol_hat"].pct_change(5, fill_method=None).loc[new_mask]
                    )
                    stitched.loc[new_mask, "kn_corr_chg_21d"] = (
                        stitched["kn_avg_corr"].diff(21).loc[new_mask]
                    )
                    kf_df = stitched
                    logger.info(
                        "Appended %d live Kalman-Net row(s) after OOS history %s (through %s)",
                        int(df_tail.shape[0]),
                        last_oos_dt.strftime("%Y-%m-%d"),
                        df_tail.index.max().strftime("%Y-%m-%d"),
                    )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Live Kalman-Net tail-append failed, falling back to ffill: %s", exc)

    kf_df = kf_df.reindex(grid.union(kf_df.index)).sort_index().ffill().reindex(grid)
    if "kn_ew_vol_hat" in kf_df:
        kf_df["kn_vix_minus_ew_vol"] = (vix / 100.0) - kf_df["kn_ew_vol_hat"]
    if "kn_spy_vol_hat" in kf_df:
        kf_df["kn_spy_vrp"] = (vix / 100.0) - kf_df["kn_spy_vol_hat"]
    if "kn_avg_corr" in kf_df:
        kf_df["kn_corr_risk_prem"] = (cor1m / 100.0) - kf_df["kn_avg_corr"]
    return kf_df


def _load_sp500_flow_from_db(db_path: Path, grid: pd.DatetimeIndex) -> pd.DataFrame:
    """Compute full 25-col S&P 500 S_T-free money flow & sector spread features from SQLite."""
    out = pd.DataFrame(index=grid)
    try:
        cutoff = (grid[-1] - pd.Timedelta(days=1100)).strftime("%Y-%m-%d")
        with get_conn(db_path) as conn:
            const_rows = conn.execute(
                "SELECT symbol, sector FROM sp500_constituents WHERE is_active = 1"
            ).fetchall()
            bars = conn.execute(
                """
                SELECT b.bar_date, b.symbol, b.high, b.low, b.close, b.volume
                FROM sp500_daily_bars b
                JOIN sp500_constituents c ON c.symbol = b.symbol
                WHERE c.is_active = 1 AND b.bar_date >= ? AND b.close > 0
                ORDER BY b.bar_date ASC
                """,
                (cutoff,),
            ).fetchall()
    except Exception:  # noqa: BLE001
        return out
    if not bars or not const_rows:
        return out

    sec_map = {str(r["symbol"]): str(r["sector"]) for r in const_rows}
    sectors = sorted(set(sec_map.values()))
    df = pd.DataFrame(
        [(r["bar_date"], r["symbol"], float(r["high"]), float(r["low"]), float(r["close"]), float(r["volume"])) for r in bars],
        columns=["bar_date", "symbol", "high", "low", "close", "volume"],
    )
    df["bar_date"] = pd.to_datetime(df["bar_date"])
    close = df.pivot(index="bar_date", columns="symbol", values="close").sort_index()
    high = df.pivot(index="bar_date", columns="symbol", values="high").reindex_like(close)
    low = df.pivot(index="bar_date", columns="symbol", values="low").reindex_like(close)
    vol = df.pivot(index="bar_date", columns="symbol", values="volume").reindex_like(close).fillna(0.0)
    vol = vol.where(vol > 0.0, np.nan)

    ret_clean = close.pct_change(fill_method=None).clip(-0.5, 0.5)
    dvol = close * vol
    sign_r = np.sign(ret_clean.fillna(0.0))
    hl = (high - low).replace(0.0, np.nan)
    mfm = (((close - low) - (high - close)) / hl).clip(-1.0, 1.0).fillna(0.0)
    mfv = mfm * vol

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

    vwap_126 = dvol.rolling(126, min_periods=42).sum() / gross_v126
    above_vwap_126 = (close > vwap_126).where(vwap_126.notna())
    med_vol_252 = vol.rolling(252, min_periods=63).median()
    abn_vol = (vol / med_vol_252.replace(0.0, np.nan)).clip(0.0, 10.0)

    idx = close.index
    flow = pd.DataFrame(index=idx)
    ew_ret = ret_clean.mean(axis=1)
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

    sec_rets, sec_dvol_df, sec_ntg_df = {}, {}, {}
    for sec in sectors:
        scols = [c for c in close.columns if sec_map.get(c) == sec]
        if not scols:
            continue
        sec_rets[sec] = ret_clean[scols].mean(axis=1)
        sec_dvol_df[sec] = dvol[scols].sum(axis=1)
        sec_ntg_df[sec] = ntg_63[scols].mean(axis=1)

    sec_ret_mat = pd.DataFrame(sec_rets, index=idx)
    sec_dvol_mat = pd.DataFrame(sec_dvol_df, index=idx)
    sec_ntg_mat = pd.DataFrame(sec_ntg_df, index=idx)
    tot_dvol = sec_dvol_mat.sum(axis=1).replace(0.0, np.nan)
    sec_share_63 = sec_dvol_mat.rolling(63, min_periods=21).sum().div(
        tot_dvol.rolling(63, min_periods=21).sum(), axis=0
    )
    cyc_cols = [c for c in _CYCLICAL_SECTORS if c in sec_share_63.columns]
    def_cols = [c for c in _DEFENSIVE_SECTORS if c in sec_share_63.columns]
    if cyc_cols and def_cols:
        flow["flow_cyc_def_dvol_share_chg63"] = (
            sec_share_63[cyc_cols].sum(axis=1) - sec_share_63[def_cols].sum(axis=1)
        ).diff(63)
        flow["flow_cyc_def_ntg_63"] = sec_ntg_mat[cyc_cols].mean(axis=1) - sec_ntg_mat[def_cols].mean(axis=1)
        cyc_r = sec_ret_mat[cyc_cols].mean(axis=1)
        def_r = sec_ret_mat[def_cols].mean(axis=1)
        for w in (21, 63, 126):
            val = (1.0 + cyc_r).rolling(w).apply(np.prod, raw=True) / (1.0 + def_r).rolling(w).apply(np.prod, raw=True) - 1.0
            flow[f"sec_cyc_def_ret_{w}"] = val
            flow[f"sec_db_cyc_def_{w}"] = val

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
    flow["sp500_cs_disp_21"] = ret_clean.std(axis=1).rolling(21, min_periods=10).mean() * math.sqrt(252.0)

    ew_ret_63 = (1.0 + ew_ret).rolling(63).apply(np.prod, raw=True) - 1.0
    ew_z = ew_ret_63.rolling(252, min_periods=63).apply(
        lambda x: (x[-1] - x.mean()) / max(x.std(), 1e-6), raw=True
    )
    flow["flow_price_div_63"] = flow["flow_ntg_63"] - ew_z * flow["flow_ntg_63"].rolling(252, min_periods=63).std()
    flow["flow_vwap_breadth_z252"] = _zscore_rolling(flow["flow_vwap_breadth_126"], 252, 63)
    flow["flow_cmf_63_z252"] = _zscore_rolling(flow["flow_cmf_63"], 252, 63)
    flow["flow_abs_pc1_z252"] = _zscore_rolling(flow["flow_absorption_pc1"], 252, 63)
    return flow.reindex(grid)


def _build_live_feature_frame(
    db_path: Path,
    raw_map: dict[str, pd.Series],
    weights_meta: dict[str, Any],
) -> tuple[pd.DatetimeIndex, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame]:
    """Build pure-NumPy/Pandas feature matrix & price/return frames for live daily inference."""
    spy_px = raw_map.get("yf:tr_SPY", pd.Series(dtype=float))
    if spy_px.empty:
        raise ValueError("Missing yf:tr_SPY series in model_portfolio_raw_series")
    grid = spy_px.loc["1995-01-03":].index.sort_values()
    # Guard against partial intraday bars before US market close (21:00 UTC)
    now_utc = datetime.now(UTC)
    if now_utc.hour < 21:
        today_ts = pd.Timestamp(now_utc.date())
        grid = grid[grid < today_ts]
    if grid.empty:
        raise ValueError("No completed trading days available for SPY")

    px_df = pd.DataFrame({
        "SPY": spy_px.reindex(grid),
        "GLD": raw_map.get("yf:tr_GLD", pd.Series(dtype=float)).reindex(grid),
        "TLT": raw_map.get("yf:tr_TLT", pd.Series(dtype=float)).reindex(grid),
        "SHV": raw_map.get("yf:tr_SHV", pd.Series(dtype=float)).reindex(grid),
        "RSP": raw_map.get("yf:tr_RSP", pd.Series(dtype=float)).reindex(grid),
        "XLE": raw_map.get("yf:tr_XLE", pd.Series(dtype=float)).reindex(grid),
    }, index=grid)
    ret_df = px_df.pct_change(fill_method=None)

    tbill_ann = _align_fred_pit(raw_map.get("fred:DTB3"), "DTB3", grid) / 100.0
    cash_from_tbill = tbill_ann.clip(lower=0.0) / 252.0
    cash_ret = cash_from_tbill.where(cash_from_tbill.notna(), ret_df["SHV"]).fillna(0.0)
    ret_df["Cash"] = cash_ret

    fred_df = pd.DataFrame({
        alias: _align_fred_pit(raw_map.get(f"fred:{sid}"), sid, grid)
        for sid, alias in FRED_ALIASES.items()
    }, index=grid)

    cboe_df = pd.DataFrame({
        name.lower(): raw_map.get(f"cboe:{name}", pd.Series(dtype=float)).reindex(grid)
        for name in CBOE_INDICES
    }, index=grid)

    yf_tr_df = pd.DataFrame(index=grid)
    for t in YF_TR_TICKERS:
        s = raw_map.get(f"yf:tr_{_safe_ticker(t)}")
        if s is not None and not s.empty:
            yf_tr_df[t] = (
                s.reindex(grid.union(s.index)).sort_index().ffill().reindex(grid)
                if "USD" in t
                else s.reindex(grid)
            )

    yf_px_df = pd.DataFrame(index=grid)
    for t in YF_PX_TICKERS:
        s = raw_map.get(f"yf:px_{_safe_ticker(t)}")
        if s is not None and not s.empty:
            yf_px_df[t] = s.reindex(grid)

    feat_parts: list[pd.DataFrame] = []

    # 1. Asset trend / momentum / vol
    b_mom = pd.DataFrame(index=grid)
    for asset in ["SPY", "GLD", "TLT"]:
        p, r = px_df[asset], ret_df[asset]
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
        b_mom[f"{asset.lower()}_tstat_63"] = (b_mom[f"{asset.lower()}_ret_63d"] / (rv63 * math.sqrt(63.0 / 252.0)).replace(0.0, np.nan)).clip(-5, 5)
        b_mom[f"{asset.lower()}_tstat_126"] = (b_mom[f"{asset.lower()}_ret_126d"] / (rv63 * math.sqrt(126.0 / 252.0)).replace(0.0, np.nan)).clip(-5, 5)
        b_mom[f"{asset.lower()}_tstat_252"] = (b_mom[f"{asset.lower()}_ret_252d"] / rv126.replace(0.0, np.nan)).clip(-5, 5)
        b_mom[f"{asset.lower()}_dd_252"] = p / p.rolling(252, min_periods=42).max() - 1.0
        up = r.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False).mean()
        dn = (-r.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False).mean()
        b_mom[f"{asset.lower()}_rsi14"] = 100.0 - 100.0 / (1.0 + up / dn.replace(0.0, np.nan))
    b_mom["rel_spy_gld_63"] = b_mom["spy_ret_63d"] - b_mom["gld_ret_63d"]
    b_mom["rel_spy_tlt_63"] = b_mom["spy_ret_63d"] - b_mom["tlt_ret_63d"]
    b_mom["rel_gld_tlt_63"] = b_mom["gld_ret_63d"] - b_mom["tlt_ret_63d"]
    b_mom["corr_spy_tlt_63"] = ret_df["SPY"].rolling(63, min_periods=21).corr(ret_df["TLT"])
    b_mom["corr_spy_gld_63"] = ret_df["SPY"].rolling(63, min_periods=21).corr(ret_df["GLD"])
    b_mom["corr_tlt_gld_63"] = ret_df["TLT"].rolling(63, min_periods=21).corr(ret_df["GLD"])
    feat_parts.append(b_mom)

    # 2. Macro / Inflation / Labor
    b_macro = pd.DataFrame(index=grid)
    philly_z = _zscore_rolling(fred_df["philly_fed"], 1260, 126)
    empire_z = _zscore_rolling(fred_df["empire_mfg"], 1260, 126)
    cfnai_ma = fred_df["cfnai"].rolling(63, min_periods=21).mean()
    b_macro["pmi_philly"] = fred_df["philly_fed"]
    b_macro["pmi_empire"] = fred_df["empire_mfg"]
    b_macro["pmi_proxy_comp"] = pd.concat([philly_z, empire_z, _zscore_rolling(cfnai_ma, 1260, 126)], axis=1).mean(axis=1)
    b_macro["pmi_proxy_chg_3m"] = b_macro["pmi_proxy_comp"].diff(63)
    b_macro["pmi_proxy_chg_6m"] = b_macro["pmi_proxy_comp"].diff(126)
    b_macro["indpro_yoy"] = fred_df["indpro"].pct_change(252, fill_method=None)
    b_macro["indpro_3m"] = fred_df["indpro"].pct_change(63, fill_method=None)
    b_macro["durable_yoy"] = fred_df["durable_orders"].pct_change(252, fill_method=None)
    b_macro["capex_yoy"] = fred_df["capex_orders"].pct_change(252, fill_method=None)
    b_macro["permits_yoy"] = fred_df["permits"].pct_change(252, fill_method=None)
    b_macro["starts_yoy"] = fred_df["starts"].pct_change(252, fill_method=None)
    b_macro["umich_level"] = fred_df["umich"]
    b_macro["umich_chg_6m"] = fred_df["umich"].diff(126)
    b_macro["retail_yoy"] = fred_df["retail"].pct_change(252, fill_method=None)
    b_macro["cfnai_ma3m"] = cfnai_ma
    b_macro["inv_sales_chg6m"] = fred_df["inv_sales"].diff(126)
    icsa_ma4 = fred_df["icsa"].rolling(20, min_periods=5).mean()
    b_macro["icsa_yoy"] = icsa_ma4.pct_change(252, fill_method=None).clip(-0.8, 3.0)
    b_macro["icsa_chg_3m"] = icsa_ma4.pct_change(63, fill_method=None).clip(-0.6, 2.0)
    b_macro["icsa_vs_1y_low"] = (icsa_ma4 / icsa_ma4.rolling(252, min_periods=63).min() - 1.0).clip(0, 3.0)
    b_macro["ccsa_yoy"] = fred_df["ccsa"].rolling(20, min_periods=5).mean().pct_change(252, fill_method=None).clip(-0.8, 3.0)
    b_macro["unrate"] = fred_df["unrate"]
    b_macro["sahm_rule"] = fred_df["unrate"] - fred_df["unrate"].rolling(252, min_periods=63).min()
    b_macro["payrolls_yoy"] = fred_df["payrolls"].pct_change(252, fill_method=None).clip(-0.2, 0.2)
    b_macro["payrolls_chg_6m"] = fred_df["payrolls"].pct_change(126, fill_method=None).clip(-0.15, 0.15)
    b_macro["mfg_hours_chg_6m"] = fred_df["mfg_avg_hours"].diff(126)
    b_macro["jolts_yoy"] = fred_df["jolts"].pct_change(252, fill_method=None).clip(-0.6, 1.0)
    cpi_yoy = fred_df["cpi"].pct_change(252, fill_method=None)
    b_macro["cpi_yoy"] = cpi_yoy
    b_macro["core_cpi_yoy"] = fred_df["core_cpi"].pct_change(252, fill_method=None)
    b_macro["cpi_accel_6m"] = cpi_yoy.diff(126)
    b_macro["be10y"] = fred_df["be10y"]
    b_macro["be5y"] = fred_df["be5y"]
    b_macro["be10y_chg_63"] = fred_df["be10y"].diff(63)
    b_macro["fwd5y5y"] = fred_df["fwd5y5y"]
    b_macro["corp_profits_yoy"] = fred_df["corp_profits"].pct_change(252, fill_method=None).clip(-0.8, 1.5)
    b_macro["corp_profits_6m"] = fred_df["corp_profits"].pct_change(126, fill_method=None).clip(-0.6, 1.0)

    # Shiller PIT-lagged S&P 500 earnings / CAPE / ERP (from SQLite model_portfolio_raw_series)
    sh_eps = _align_pit(raw_map.get("misc:shiller_earnings"), 90, grid)
    sh_div = _align_pit(raw_map.get("misc:shiller_dividend"), 60, grid)
    sh_cape = _align_pit(raw_map.get("misc:shiller_pe10"), 90, grid)
    sh_reps = _align_pit(raw_map.get("misc:shiller_real_earnings"), 90, grid)
    b_macro["earn_eps_yoy"] = sh_eps.pct_change(252, fill_method=None).clip(-1.0, 2.0)
    b_macro["earn_eps_6m"] = sh_eps.pct_change(126, fill_method=None).clip(-0.8, 1.5)
    b_macro["earn_eps_accel"] = b_macro["earn_eps_6m"] - b_macro["earn_eps_yoy"] / 2.0
    b_macro["earn_real_eps_yoy"] = sh_reps.pct_change(252, fill_method=None).clip(-1.0, 2.0)
    b_macro["earn_cape"] = sh_cape
    b_macro["earn_cape_z3y"] = _zscore_rolling(sh_cape, 756, 126)
    b_macro["earn_div_level"] = sh_div
    b_macro["earn_ey_cape"] = 100.0 / sh_cape.replace(0.0, np.nan)
    b_macro["earn_erp_nom"] = b_macro["earn_ey_cape"] - fred_df["y10y"]
    b_macro["earn_erp_real"] = b_macro["earn_ey_cape"] - fred_df["real10y"]
    feat_parts.append(b_macro)

    # 3. Rates / Liquidity / Credit
    b_rates = pd.DataFrame(index=grid)
    for col in ["y2y", "y10y", "y30y", "t10y2y", "t10y3m", "t10yff", "real10y", "hy_oas", "ig_oas", "nfci", "stlfsi4", "sloos"]:
        b_rates[col] = fred_df[col]
    for w in (21, 63, 126):
        b_rates[f"y2y_chg_{w}"] = fred_df["y2y"].diff(w)
        b_rates[f"y10y_chg_{w}"] = fred_df["y10y"].diff(w)
        b_rates[f"real10y_chg_{w}"] = fred_df["real10y"].diff(w)
    b_rates["t10y2y_chg_63"] = fred_df["t10y2y"].diff(63)
    b_rates["t10y2y_chg_126"] = fred_df["t10y2y"].diff(126)
    b_rates["curve_fly_2s5s10s"] = 2.0 * fred_df["y5y"] - fred_df["y2y"] - fred_df["y10y"]
    b_rates["real5y_chg_63"] = fred_df["real5y"].diff(63)
    b_rates["curve_inverted"] = (fred_df["t10y3m"] < 0).where(fred_df["t10y3m"].notna()).astype(float)
    b_rates["curve_uninverting"] = ((fred_df["t10y3m"].rolling(252, min_periods=63).min() < 0) & (fred_df["t10y3m"].diff(63) > 0.3)).astype(float)
    net_liq = (fred_df["walcl"] / 1000.0 - fred_df["tga"] / 1000.0 - fred_df["rrp"].fillna(0.0)).where(fred_df["walcl"].notna())
    b_rates["net_liq_chg_21"] = net_liq.pct_change(21, fill_method=None)
    b_rates["net_liq_chg_63"] = net_liq.pct_change(63, fill_method=None)
    b_rates["net_liq_chg_126"] = net_liq.pct_change(126, fill_method=None)
    b_rates["net_liq_z252"] = _zscore_rolling(b_rates["net_liq_chg_63"], 504, 63)
    b_rates["rrp_level_bn"] = fred_df["rrp"]
    b_rates["rrp_chg_21"] = fred_df["rrp"].diff(21)
    b_rates["rrp_chg_63"] = fred_df["rrp"].diff(63)
    b_rates["sofr_effr_spread"] = fred_df["sofr"] - fred_df["effr"]
    b_rates["sofr_effr_z63"] = _zscore_rolling(b_rates["sofr_effr_spread"], 63, 20)
    b_rates["reserves_chg_63"] = fred_df["reserves"].pct_change(63, fill_method=None)
    b_rates["m2_yoy"] = fred_df["m2"].pct_change(252, fill_method=None)
    b_rates["m2_impulse"] = b_rates["m2_yoy"].diff(63)
    b_rates["hy_oas_chg_21"] = fred_df["hy_oas"].diff(21)
    b_rates["hy_oas_chg_63"] = fred_df["hy_oas"].diff(63)
    b_rates["hy_oas_z252"] = _zscore_rolling(fred_df["hy_oas"], 252, 63)
    b_rates["ccc_hy_diff"] = fred_df["ccc_oas"] - fred_df["hy_oas"]
    b_rates["nfci_chg_21"] = fred_df["nfci"].diff(21)
    b_rates["nfci_chg_63"] = fred_df["nfci"].diff(63)
    if "HYG" in yf_tr_df and "LQD" in yf_tr_df:
        b_rates["hyg_lqd_ret_21"] = (yf_tr_df["HYG"] / yf_tr_df["LQD"]).pct_change(21, fill_method=None)
        b_rates["hyg_lqd_ret_63"] = (yf_tr_df["HYG"] / yf_tr_df["LQD"]).pct_change(63, fill_method=None)
    if "HYG" in yf_tr_df and "IEF" in yf_tr_df:
        b_rates["hyg_ief_ret_63"] = (yf_tr_df["HYG"] / yf_tr_df["IEF"]).pct_change(63, fill_method=None)
    if "^MOVE" in yf_px_df:
        b_rates["move_level"] = yf_px_df["^MOVE"]
        b_rates["move_z252"] = _zscore_rolling(yf_px_df["^MOVE"], 252, 63)
        b_rates["move_chg_21"] = yf_px_df["^MOVE"].pct_change(21, fill_method=None)
    feat_parts.append(b_rates)

    # 4. Commodities & FX
    b_comm = pd.DataFrame(index=grid)
    wti = yf_px_df.get("CL=F", pd.Series(np.nan, index=grid)).where(lambda s: s.notna(), fred_df["wti_fred"])
    brent = yf_px_df.get("BZ=F", pd.Series(np.nan, index=grid)).where(lambda s: s.notna(), fred_df["brent_fred"])
    b_comm["oil_ret_21"] = wti.pct_change(21, fill_method=None).clip(-0.8, 1.5)
    b_comm["oil_ret_63"] = wti.pct_change(63, fill_method=None).clip(-0.8, 2.0)
    b_comm["oil_ret_126"] = wti.pct_change(126, fill_method=None).clip(-0.8, 2.5)
    b_comm["oil_ret_252"] = wti.pct_change(252, fill_method=None).clip(-0.8, 3.0)
    b_comm["oil_z252"] = _zscore_rolling(np.log(wti.clip(lower=5.0)), 252, 63)
    b_comm["oil_brent_wti_spread"] = (brent - wti) / wti.clip(lower=10.0)
    gold_px = px_df["GLD"].where(px_df["GLD"].notna(), yf_px_df.get("GC=F"))
    if "HG=F" in yf_px_df and "GC=F" in yf_px_df:
        cu_au = yf_px_df["HG=F"] / yf_px_df["GC=F"].replace(0.0, np.nan)
        b_comm["cu_au_ret_21"] = cu_au.pct_change(21, fill_method=None)
        b_comm["cu_au_ret_63"] = cu_au.pct_change(63, fill_method=None)
        b_comm["cu_au_ret_126"] = cu_au.pct_change(126, fill_method=None)
        b_comm["cu_au_z252"] = _zscore_rolling(np.log(cu_au.replace(0.0, np.nan)), 252, 63)
    oil_au = wti / yf_px_df.get("GC=F", gold_px).replace(0.0, np.nan)
    b_comm["oil_au_ret_63"] = oil_au.pct_change(63, fill_method=None).clip(-0.8, 2.0)
    b_comm["oil_au_z252"] = _zscore_rolling(np.log(oil_au.clip(lower=1e-4)), 252, 63)
    if "SI=F" in yf_px_df and "GC=F" in yf_px_df:
        au_ag = yf_px_df["GC=F"] / yf_px_df["SI=F"].replace(0.0, np.nan)
        b_comm["au_ag_ret_63"] = au_ag.pct_change(63, fill_method=None)
        b_comm["au_ag_z252"] = _zscore_rolling(au_ag, 252, 63)
    if "WOOD" in yf_tr_df:
        wg = yf_tr_df["WOOD"] / gold_px.replace(0.0, np.nan)
        b_comm["lumber_gld_ret_21"] = wg.pct_change(21, fill_method=None)
        b_comm["lumber_gld_ret_63"] = wg.pct_change(63, fill_method=None)
        b_comm["lumber_gld_ret_126"] = wg.pct_change(126, fill_method=None)
        b_comm["lumber_gld_z252"] = _zscore_rolling(np.log(wg.replace(0.0, np.nan)), 252, 63)
    if "LBR=F" in yf_px_df:
        lg = yf_px_df["LBR=F"] / gold_px.replace(0.0, np.nan)
        b_comm["lbr_fut_gld_ret_21"] = lg.pct_change(21, fill_method=None)
        b_comm["lbr_fut_gld_ret_63"] = lg.pct_change(63, fill_method=None)
    if "GDX" in yf_tr_df:
        gg = yf_tr_df["GDX"] / gold_px.replace(0.0, np.nan)
        b_comm["gdx_gld_ret_21"] = gg.pct_change(21, fill_method=None)
        b_comm["gdx_gld_ret_63"] = gg.pct_change(63, fill_method=None)
        b_comm["gdx_gld_z252"] = _zscore_rolling(np.log(gg.replace(0.0, np.nan)), 252, 63)
    dxy = yf_px_df.get("DX-Y.NYB", fred_df["usd_broad"])
    b_comm["dxy_ret_21"] = dxy.pct_change(21, fill_method=None)
    b_comm["dxy_ret_63"] = dxy.pct_change(63, fill_method=None)
    b_comm["dxy_ret_126"] = dxy.pct_change(126, fill_method=None)
    b_comm["dxy_z252"] = _zscore_rolling(dxy, 252, 63)
    for pair_t, name in [("XHB", "xhb_spy_ret_63"), ("EEM", "eem_spy_ret_63"), ("IWM", "iwm_spy_ret_63"), ("RSP", "rsp_spy_ret_63"), ("SMH", "smh_spy_ret_63"), ("KRE", "kre_spy_ret_63")]:
        if pair_t in yf_tr_df:
            b_comm[name] = (yf_tr_df[pair_t] / px_df["SPY"]).pct_change(63, fill_method=None)
    feat_parts.append(b_comm)

    # 5. Bitcoin
    if "BTC-USD" in yf_tr_df:
        btc = yf_tr_df["BTC-USD"]
        b_btc = pd.DataFrame(index=grid)
        b_btc["btc_ret_21"] = btc.pct_change(21, fill_method=None).clip(-0.8, 3.0)
        b_btc["btc_ret_63"] = btc.pct_change(63, fill_method=None).clip(-0.8, 5.0)
        b_btc["btc_ret_126"] = btc.pct_change(126, fill_method=None).clip(-0.8, 8.0)
        b_btc["btc_log_z252"] = _zscore_rolling(np.log(btc.replace(0.0, np.nan)), 252, 63)
        b_btc["btc_rv21"] = btc.pct_change(fill_method=None).rolling(21, min_periods=10).std() * math.sqrt(252.0)
        b_btc["btc_dd_252"] = btc / btc.rolling(252, min_periods=42).max() - 1.0
        feat_parts.append(b_btc)

    # 6. Sectors
    b_sec = pd.DataFrame(index=grid)
    sec_etfs = [s for s in ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB"] if s in yf_tr_df]
    for s in sec_etfs:
        b_sec[f"sec_{s.lower()}_rel63"] = yf_tr_df[s].pct_change(63, fill_method=None) - b_mom["spy_ret_63d"]
    if "XLY" in yf_tr_df and "XLP" in yf_tr_df:
        xl = yf_tr_df["XLY"] / yf_tr_df["XLP"]
        b_sec["sec_xly_xlp_21"] = xl.pct_change(21, fill_method=None)
        b_sec["sec_xly_xlp_63"] = xl.pct_change(63, fill_method=None)
        b_sec["sec_xly_xlp_z252"] = _zscore_rolling(np.log(xl), 252, 63)
    for n1, n2 in [("XLK", "XLU"), ("XLE", "XLK"), ("XLF", "XLU"), ("XLI", "XLU")]:
        if n1 in yf_tr_df and n2 in yf_tr_df:
            b_sec[f"sec_{n1.lower()}_{n2.lower()}_63"] = (yf_tr_df[n1] / yf_tr_df[n2]).pct_change(63, fill_method=None)
    if sec_etfs:
        sp = yf_tr_df[sec_etfs]
        b_sec["sec_breadth_50"] = (sp > sp.rolling(50, min_periods=20).mean()).mean(axis=1)
        b_sec["sec_breadth_200"] = (sp > sp.rolling(200, min_periods=60).mean()).mean(axis=1)
        b_sec["sec_disp_21"] = sp.pct_change(fill_method=None).std(axis=1).rolling(21, min_periods=10).mean() * math.sqrt(252.0)
    feat_parts.append(b_sec)

    # 7. Volatility & Contango
    b_vol = pd.DataFrame(index=grid)
    vix = cboe_df["vix"]
    vix9d, vix3m, vix6m = cboe_df["vix9d"], cboe_df["vix3m"], cboe_df["vix6m"]
    vvix, skew, ovx, gvz, cor1m, cor3m = cboe_df["vvix"], cboe_df["skew"], cboe_df["ovx"], cboe_df["gvz"], cboe_df["cor1m"], cboe_df["cor3m"]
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
    b_vol["vix_term_3m_1m"] = (vix3m / vix.replace(0.0, np.nan)) - 1.0
    b_vol["vix_term_6m_1m"] = (vix6m / vix.replace(0.0, np.nan)) - 1.0
    b_vol["vix_term_1m_9d"] = (vix / vix9d.replace(0.0, np.nan)) - 1.0
    b_vol["vix_term_3m_1m_chg10"] = b_vol["vix_term_3m_1m"].diff(10)
    b_vol["vix_backwardation"] = (vix > vix3m).where(vix3m.notna()).astype(float)
    vx_df = _load_vx_features_from_db(db_path, grid)
    if not vx_df.empty:
        for col in ["vx_contango_pct", "vx_roll_yield_ann", "vx_slope_m4_m1", "vx_slope_m6_m1", "vx_curvature", "vx_oi_ratio_m1_m2", "vx_contango_chg_5d", "vx_contango_chg_21d"]:
            if col in vx_df:
                b_vol[col] = vx_df[col]
        if "vx_m1" in vx_df:
            b_vol["vx_m1_vix_basis"] = (vx_df["vx_m1"] / vix.replace(0.0, np.nan)) - 1.0
    if "USO" in yf_tr_df and "DBO" in yf_tr_df:
        ud = yf_tr_df["USO"] / yf_tr_df["DBO"]
        b_vol["contango_oil_proxy_21"] = ud.pct_change(21, fill_method=None)
        b_vol["contango_oil_proxy_63"] = ud.pct_change(63, fill_method=None)
        b_vol["contango_oil_proxy_z252"] = _zscore_rolling(b_vol["contango_oil_proxy_63"], 252, 63)
    if "USO" in yf_tr_df and "CL=F" in yf_px_df:
        b_vol["contango_uso_spot_roll_63"] = (yf_tr_df["USO"] / yf_px_df["CL=F"].clip(lower=10.0)).pct_change(63, fill_method=None).clip(-0.5, 0.5)
    if "UNG" in yf_tr_df and "NG=F" in yf_px_df:
        b_vol["contango_ng_roll_63"] = (yf_tr_df["UNG"] / yf_px_df["NG=F"].clip(lower=1.0)).pct_change(63, fill_method=None).clip(-0.6, 0.6)
    if "GC=F" in yf_px_df:
        b_vol["contango_gold_basis_21"] = (yf_px_df["GC=F"] / px_df["GLD"].replace(0.0, np.nan)).pct_change(21, fill_method=None).clip(-0.2, 0.2)
    if "IEF" in yf_tr_df and "SHY" in yf_tr_df:
        b_vol["tsy_curve_tlt_ief_63"] = (px_df["TLT"] / yf_tr_df["IEF"]).pct_change(63, fill_method=None)
        b_vol["tsy_curve_ief_shy_63"] = (yf_tr_df["IEF"] / yf_tr_df["SHY"]).pct_change(63, fill_method=None)
    feat_parts.append(b_vol)

    # 8. GEX/DIX + OPEX
    b_opt = pd.DataFrame(index=grid)
    dix = raw_map.get("misc:DIX", pd.Series(dtype=float)).reindex(grid)
    gex = raw_map.get("misc:GEX", pd.Series(dtype=float)).reindex(grid)
    spx = yf_px_df.get("^GSPC", spy_px * 10.0).reindex(grid)
    gex_norm = gex / (spx.replace(0.0, np.nan) * 1e6)
    b_opt["opt_dix"] = dix
    b_opt["opt_dix_ma10"] = dix.rolling(10, min_periods=3).mean()
    b_opt["opt_dix_z63"] = _zscore_rolling(dix, 63, 20)
    b_opt["opt_dix_z252"] = _zscore_rolling(dix, 252, 63)
    b_opt["opt_gex_norm"] = gex_norm
    b_opt["opt_gex_ma5"] = gex_norm.rolling(5, min_periods=2).mean()
    b_opt["opt_gex_z63"] = _zscore_rolling(gex_norm, 63, 20)
    b_opt["opt_gex_z252"] = _zscore_rolling(gex_norm, 252, 63)
    b_opt["opt_gex_neg_flag"] = (gex < 0).where(gex.notna()).astype(float)
    b_opt["opt_gex_chg_5d"] = gex_norm.diff(5)
    b_opt["opt_gex_flip_dist"] = b_opt["opt_gex_z252"].clip(-4.0, 4.0)
    b_opt["opt_dix_x_gex"] = b_opt["opt_dix_z252"] * b_opt["opt_gex_z252"].clip(-3, 3)
    feat_parts.append(b_opt)

    years = sorted(set(grid.year))
    opex_dates, quad_dates, vix_dates = [], [], []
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
    idx_next = np.searchsorted(opex_arr, g_arr, side="left")
    days_to_opex = (opex_arr[idx_next] - g_arr) / np.timedelta64(1, "D")
    days_since_opex = (g_arr - opex_arr[np.maximum(idx_next - 1, 0)]) / np.timedelta64(1, "D")
    days_to_quad = (quad_arr[np.searchsorted(quad_arr, g_arr, side="left")] - g_arr) / np.timedelta64(1, "D")
    days_to_vixexp = (vix_arr[np.searchsorted(vix_arr, g_arr, side="left")] - g_arr) / np.timedelta64(1, "D")
    phase = 2.0 * math.pi * np.clip(days_to_opex, 0, 35) / 30.0
    doy = grid.dayofyear.to_numpy(dtype=np.float64)
    dom, dim = grid.day, grid.days_in_month
    feat_parts.append(pd.DataFrame({
        "opex_days_to": days_to_opex,
        "opex_days_since": days_since_opex,
        "opex_week": ((days_to_opex >= 0) & (days_to_opex <= 5)).astype(float),
        "opex_post_week": ((days_since_opex >= 1) & (days_since_opex <= 7)).astype(float),
        "opex_quad_week": ((days_to_quad >= 0) & (days_to_quad <= 5)).astype(float),
        "opex_vix_days_to": days_to_vixexp,
        "opex_vix_week": ((days_to_vixexp >= 0) & (days_to_vixexp <= 5)).astype(float),
        "opex_phase_sin": np.sin(phase),
        "opex_phase_cos": np.cos(phase),
        "cal_month_end_3d": ((dim - dom) <= 4).astype(float),
        "cal_month_start_3d": (dom <= 4).astype(float),
        "cal_quarter_end": (grid.month.isin([3, 6, 9, 12]) & ((dim - dom) <= 7)).astype(float),
        "cal_season_sin": np.sin(2.0 * math.pi * doy / 365.25),
        "cal_season_cos": np.cos(2.0 * math.pi * doy / 365.25),
    }, index=grid))

    # 9. Money Flow & Kalman-Net OOS history + DRY live pure-NumPy tail-append
    flow_df = _load_sp500_flow_from_db(db_path, grid)
    if not flow_df.empty:
        feat_parts.append(flow_df)
    kf_df = _load_live_kalman_features(db_path, grid, spy_px, vix, cor1m)
    if not kf_df.empty:
        feat_parts.append(kf_df)

    feats = pd.concat(feat_parts, axis=1).replace([np.inf, -np.inf], np.nan)

    # 10. Fixed causal Granger lead-lag features
    gr = pd.DataFrame(index=grid)
    if "oil_ret_126" in feats:
        gr["gr_oil_lead_6m"] = feats["oil_ret_126"].shift(126)
        gr["gr_oil_lead_9m"] = feats["oil_ret_126"].shift(189)
        gr["gr_oil_shock_combo"] = feats["oil_ret_126"].shift(126) - feats["oil_ret_126"].shift(21)
    if "y10y_chg_126" in feats:
        gr["gr_y10y_lead_6m"] = feats["y10y_chg_126"].shift(126)
        gr["gr_y10y_lead_9m"] = feats["y10y_chg_126"].shift(189)
        gr["gr_y10y_lead_12m"] = feats["y10y_chg_126"].shift(252)
    if "real10y_chg_126" in feats:
        gr["gr_real10y_lead_6m"] = feats["real10y_chg_126"].shift(126)
        gr["gr_real10y_lead_12m"] = feats["real10y_chg_126"].shift(252)
    if "t10y2y" in feats:
        gr["gr_t10y2y_lead_9m"] = feats["t10y2y"].shift(189)
        gr["gr_t10y2y_lead_12m"] = feats["t10y2y"].shift(252)
        gr["gr_t10y2y_lead_18m"] = feats["t10y2y"].shift(378)
        gr["gr_curve_bull_steep"] = (feats["t10y2y"] - feats["t10y2y"].shift(126)) * (feats["t10y2y"].shift(189) < 0.25).astype(float)
    if "icsa_yoy" in feats:
        gr["gr_icsa_lead_3m"] = feats["icsa_yoy"].shift(63)
        gr["gr_icsa_lead_6m"] = feats["icsa_yoy"].shift(126)
        gr["gr_icsa_mom"] = feats["icsa_yoy"] - feats["icsa_yoy"].shift(63)
    if "cu_au_ret_126" in feats:
        gr["gr_cu_au_lead_3m"] = feats["cu_au_ret_126"].shift(63)
        gr["gr_cu_au_lead_6m"] = feats["cu_au_ret_126"].shift(126)
    if "lumber_gld_ret_126" in feats:
        gr["gr_lumber_gld_lead_3m"] = feats["lumber_gld_ret_126"].shift(63)
        gr["gr_lumber_gld_lead_6m"] = feats["lumber_gld_ret_126"].shift(126)
    if "net_liq_chg_63" in feats:
        gr["gr_net_liq_lead_2m"] = feats["net_liq_chg_63"].shift(42)
        gr["gr_net_liq_lead_4m"] = feats["net_liq_chg_63"].shift(84)
    if "m2_yoy" in feats:
        gr["gr_m2_lead_6m"] = feats["m2_yoy"].shift(126)
        gr["gr_m2_lead_12m"] = feats["m2_yoy"].shift(252)
    if "sloos" in feats:
        gr["gr_sloos_lead_6m"] = feats["sloos"].shift(126)
        gr["gr_sloos_lead_9m"] = feats["sloos"].shift(189)

    # Growth, inflation & liquidity-stress composites (exact granger.py formulas)
    def _weighted_z_impulse(specs: list[tuple[str, float]]) -> pd.Series:
        parts = []
        for col, sgn in specs:
            if col in feats:
                sd = feats[col].rolling(504, min_periods=63).std().replace(0.0, np.nan)
                z = (feats[col] - feats[col].rolling(504, min_periods=63).mean()) / sd
                parts.append(z.clip(-3, 3) * sgn)
        return pd.concat(parts, axis=1).mean(axis=1) if parts else pd.Series(np.nan, index=grid)

    gr["gr_growth_impulse"] = _weighted_z_impulse([
        ("pmi_proxy_comp", 1.0), ("pmi_proxy_chg_3m", 1.0), ("icsa_yoy", -1.0),
        ("cu_au_z252", 1.0), ("lumber_gld_z252", 1.0), ("sec_xly_xlp_z252", 1.0),
        ("hy_oas_z252", -1.0),
    ])
    gr["gr_growth_impulse_chg63"] = gr["gr_growth_impulse"].diff(63)
    gr["gr_inflation_impulse"] = _weighted_z_impulse([
        ("cpi_accel_6m", 1.0), ("be10y_chg_63", 1.0), ("oil_ret_126", 1.0),
        ("dxy_ret_63", -0.5), ("y10y_chg_63", 0.5),
    ])
    gr["gr_inflation_impulse_chg63"] = gr["gr_inflation_impulse"].diff(63)
    gr["gr_liq_stress_composite"] = _weighted_z_impulse([
        ("net_liq_z252", 1.0), ("nfci", -1.0), ("hy_oas_z252", -1.0),
        ("flow_vwap_breadth_z252", 1.0), ("vix_term_3m_1m", 1.0), ("vvix_z252", -0.5),
    ])

    # Expanding pure-NumPy Ridge 2-stage macro nowcasts (monthly -> ffill daily)
    m_dates = grid.to_series().resample("ME").last().dropna()
    m_idx = pd.DatetimeIndex(m_dates.values)
    driver_cols = [
        c for c in [
            "oil_ret_126", "y10y_chg_126", "t10y2y", "real10y_chg_126",
            "icsa_yoy", "cu_au_ret_126", "hy_oas_z252", "nfci", "dxy_ret_63",
            "sloos", "m2_yoy", "vix_z252", "flow_vwap_breadth_126", "sec_db_cyc_def_63",
        ] if c in feats.columns
    ]
    Xm = feats.loc[m_idx, driver_cols].copy()
    targets_spec = {
        "gr_nowcast_pmi_6m": (b_macro["pmi_proxy_comp"].reindex(m_idx), 6),
        "gr_nowcast_eps_6m": (b_macro["earn_eps_yoy"].reindex(m_idx), 6),
        "gr_nowcast_spyvol_1m": ((ret_df["SPY"].rolling(21).std() * math.sqrt(252.0)).reindex(m_idx), 1),
        "gr_nowcast_hy_3m": (fred_df["hy_oas"].diff(63).reindex(m_idx), 3),
    }
    X_m_np = Xm.to_numpy(dtype=np.float64)
    for name, (y_ser, h_m) in targets_spec.items():
        preds_m = pd.Series(np.nan, index=m_idx, dtype=float)
        y_np = y_ser.shift(-h_m).to_numpy(dtype=np.float64)
        for i in range(36 + h_m, len(m_idx)):
            end_j = i - h_m + 1
            X_tr, y_tr = X_m_np[:end_j], y_np[:end_j]
            ok_y = np.isfinite(y_tr)
            if ok_y.sum() < 24:
                continue
            X_ok, y_ok = X_tr[ok_y], y_tr[ok_y]
            has_any = np.any(np.isfinite(X_ok), axis=0)
            mu = np.zeros(X_ok.shape[1], dtype=np.float64)
            sd = np.ones(X_ok.shape[1], dtype=np.float64)
            if np.any(has_any):
                mu[has_any] = np.nanmean(X_ok[:, has_any], axis=0)
                sd_part = np.nanstd(X_ok[:, has_any], axis=0)
                sd[has_any] = np.where(np.isfinite(sd_part) & (sd_part > 1e-8), sd_part, 1.0)
            Z_tr = np.clip(np.where(np.isfinite(X_ok), (X_ok - mu) / sd, 0.0), -4.0, 4.0)
            ym = float(np.mean(y_ok))
            ys = float(max(np.std(y_ok), 1e-8))
            yt = (y_ok - ym) / ys
            A = Z_tr.T @ Z_tr + 30.0 * np.eye(Z_tr.shape[1])
            w = np.linalg.solve(A, Z_tr.T @ yt)
            z_cur = np.clip(np.where(np.isfinite(X_m_np[i]), (X_m_np[i] - mu) / sd, 0.0), -4.0, 4.0)
            preds_m.iloc[i] = float(ym + ys * (z_cur @ w))
        gr[name] = preds_m.reindex(grid.union(preds_m.index)).sort_index().ffill().reindex(grid)
    gr["gr_nowcast_pmi_chg3m"] = gr["gr_nowcast_pmi_6m"].diff(63)
    gr["gr_nowcast_eps_chg3m"] = gr["gr_nowcast_eps_6m"].diff(63)
    feats = pd.concat([feats, gr], axis=1)

    # XLE own-trend features required by XLE MacroRidge
    ex_xle = ret_df["XLE"].fillna(0.0) - cash_ret
    feats["XLE_r63"] = (1.0 + ex_xle).rolling(63, min_periods=21).apply(np.prod, raw=True) - 1.0
    feats["XLE_r126"] = (1.0 + ex_xle).rolling(126, min_periods=42).apply(np.prod, raw=True) - 1.0
    feats["XLE_rv21"] = ex_xle.ewm(span=21, min_periods=10).std() * math.sqrt(252.0)

    # Ensure every column referenced by weights_meta exists (NaN-padded -> standardized to 0.0)
    needed_cols = set(
        weights_meta["full_cols"]
        + weights_meta["ns_cols"]
        + weights_meta["router_cols"]
        + weights_meta["risk_cols"]
        + weights_meta["xle_cols"]
    )
    missing = [c for c in needed_cols if c not in feats.columns]
    if missing:
        for c in missing:
            feats[c] = np.nan

    feats = feats.replace([np.inf, -np.inf], np.nan)
    return grid, feats, px_df, ret_df, cash_ret, b_macro


def _infer_and_store_new_days(
    db_path: Path,
    grid: pd.DatetimeIndex,
    feats: pd.DataFrame,
    ret_df: pd.DataFrame,
    cash_ret: pd.Series,
    weights_pack: dict[str, Any],
) -> int:
    """Run pure-NumPy Stage 13 inference ONLY for days after the last stored prediction."""
    meta = weights_pack["meta"]
    seq_len = int(meta["ssm_seq_len"])
    weights_version = str(meta["model_version"])

    with get_conn(db_path) as conn:
        row = conn.execute("SELECT MAX(day) AS max_d FROM model_portfolio_daily_preds").fetchone()
        last_pred_day = str(row["max_d"]) if row and row["max_d"] else None

    if last_pred_day:
        new_positions = [
            i for i, d in enumerate(grid)
            if d.strftime("%Y-%m-%d") > last_pred_day and i >= seq_len
        ]
    else:
        new_positions = [i for i, d in enumerate(grid) if d >= pd.Timestamp("2008-01-02") and i >= seq_len]

    if not new_positions:
        return 0

    ewma_dsv = compute_downside_semivol_np(ret_df, cash_ret, assets=("SPY", "GLD", "TLT"), span_fast=15, span_slow=42)
    X_full_np = feats[meta["full_cols"]].to_numpy(dtype=np.float64)
    X_ns_np = feats[meta["ns_cols"]].to_numpy(dtype=np.float64)
    R_np = feats[meta["router_cols"]].to_numpy(dtype=np.float64)
    X_risk_np = feats[meta["risk_cols"]].to_numpy(dtype=np.float64)
    X_xle_np = feats[meta["xle_cols"]].to_numpy(dtype=np.float64)
    ewma_np = ewma_dsv.to_numpy(dtype=np.float64)

    now_iso = datetime.now(UTC).isoformat()
    inserts = []
    for pos in new_positions:
        pred = infer_stage13_day(
            x_full_row=X_full_np[pos],
            x_ns_row=X_ns_np[pos],
            router_row=R_np[pos],
            risk_seq=X_risk_np[pos - seq_len + 1 : pos + 1],
            xle_row=X_xle_np[pos],
            ewma_dsv_row=ewma_np[pos],
            weights_pack=weights_pack,
        )
        inserts.append((
            grid[pos].strftime("%Y-%m-%d"),
            pred["spy_score"],
            pred["gld_score"],
            pred["tlt_score"],
            pred["xle_score"],
            pred["spy_dsv"],
            pred["gld_dsv"],
            pred["tlt_dsv"],
            weights_version,
            "live_inference",
            now_iso,
        ))

    with get_conn(db_path) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO model_portfolio_daily_preds
                (day, spy_score, gld_score, tlt_score, xle_score, spy_dsv, gld_dsv, tlt_dsv, weights_version, source, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            inserts,
        )
    logger.info("Computed pure-NumPy live inference for %d new trading day(s)", len(inserts))
    return len(inserts)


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
    return (pd.Timestamp(anchor_iso) + pd.offsets.BDay(n_bdays)).strftime("%Y-%m-%d")


def _rankdata_avg(arr: np.ndarray) -> np.ndarray:
    """Compute 1D ranks with average tie-breaking in pure NumPy (matches scipy.stats.rankdata)."""
    n = arr.shape[0]
    order = np.argsort(arr, kind="mergesort")
    sorted_arr = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_arr[j + 1] == sorted_arr[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def _spearman_corr_np(x: np.ndarray, y: np.ndarray) -> float:
    """Pure-NumPy Spearman rank correlation (matches scipy.stats.spearmanr)."""
    if x.shape[0] < 3 or y.shape[0] < 3 or x.shape[0] != y.shape[0]:
        return float("nan")
    rx = _rankdata_avg(x)
    ry = _rankdata_avg(y)
    dx = rx - float(np.mean(rx))
    dy = ry - float(np.mean(ry))
    denom = float(math.sqrt(float(np.dot(dx, dx)) * float(np.dot(dy, dy))))
    if denom <= 1e-12:
        return float("nan")
    return float(np.dot(dx, dy) / denom)


def _compute_metrics_dict(
    eq: pd.Series,
    rf: pd.Series,
    turn: float = 0.0,
    *,
    bench_ret: pd.Series | None = None,
    weights_mat: np.ndarray | None = None,
) -> dict[str, Any]:
    r = eq.pct_change().fillna(0.0)
    rf_a = rf.reindex(eq.index).fillna(0.0)
    ex = (r - rf_a).to_numpy(dtype=np.float64)
    n_years = max(len(r) / 252.0, 1e-6)
    cagr = float((eq.iloc[-1] / max(eq.iloc[0], 1e-12)) ** (1.0 / n_years) - 1.0)
    vol = float(np.std(ex) * math.sqrt(252.0))
    dn = np.minimum(ex, 0.0)
    dd_dev = float(math.sqrt(np.mean(dn * dn)) * math.sqrt(252.0))
    sharpe = float((np.mean(ex) * 252.0) / max(vol, 1e-6))
    sortino = float((np.mean(ex) * 252.0) / max(dd_dev, 1e-6))
    max_dd = float((eq / eq.cummax() - 1.0).min())
    out: dict[str, Any] = {
        "cagr_pct": round(cagr * 100.0, 2),
        "ann_vol_pct": round(vol * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "calmar": round(cagr / max(abs(max_dd), 1e-6), 2),
        "ann_turnover": round(turn, 2),
    }
    if bench_ret is not None:
        b = bench_ret.reindex(eq.index).fillna(0.0).to_numpy(dtype=np.float64)
        rv = r.to_numpy(dtype=np.float64)
        up_m = b > 0.0
        dn_m = b < 0.0
        if np.any(up_m) and abs(float(np.sum(b[up_m]))) > 1e-12:
            out["upside_capture"] = round(float(np.sum(rv[up_m]) / np.sum(b[up_m])), 3)
        if np.any(dn_m) and abs(float(np.sum(b[dn_m]))) > 1e-12:
            out["downside_capture"] = round(float(np.sum(rv[dn_m]) / np.sum(b[dn_m])), 3)
        if b.shape[0] >= 10:
            q90 = float(np.quantile(b, 0.90))
            t10_m = b >= q90
            if np.any(t10_m) and abs(float(np.sum(b[t10_m]))) > 1e-12:
                out["top10_up_capture"] = round(float(np.sum(rv[t10_m]) / np.sum(b[t10_m])), 3)
    if weights_mat is not None and weights_mat.size > 0:
        gross = np.sum(np.abs(weights_mat), axis=1)
        out["avg_gross"] = round(float(np.mean(gross)), 3)
        out["pct_levered"] = round(float(np.mean(gross > 1.001) * 100.0), 1)
    return out


def _simulate_strategy_variant(
    *,
    sc_np: np.ndarray,
    sv_np: np.ndarray,
    risk_r: np.ndarray,
    cash_r: np.ndarray,
    rv_shock: np.ndarray,
    pe_m_np: np.ndarray,
    cov_np: np.ndarray,
    corr_np: np.ndarray,
    vix_t: np.ndarray,
    vx_c: np.ndarray,
    vix_l: np.ndarray,
    kn_vp: np.ndarray,
    fl_br: np.ndarray,
    cpi_gate: np.ndarray,
    n_core: int = 3,
    dd_window: int = 252,
    dd_budget: float = 0.145,
    dd_stop_frac: float = 0.88,
    dd_release_frac: float = 0.60,
    dd_cooldown: int = 4,
    base_interval: int = 21,
    stop_loss_pct: float | None = 0.10,
    stop_cooldown: int = 10,
    entry_thr: float = 0.08,
    high_thr: float = 0.48,
    target_dvol: float = 0.075,
    gap_vol_cap: float = 0.30,
    max_gross: float = 2.0,
    extra_cap: float = 1.5,
    pair_corr_thr: float = 0.10,
    score_power: float = 2.0,
    d_spread: float = (100.0 * 1e-4) / 252.0,
    tx_rate: float = 5.0 * 1e-4,
    always_single: bool = False,
    use_dd_brake: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run a fast pure-NumPy strategy variant (Stage 10 single or Monthly no-stop)."""
    n, nc = sc_np.shape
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

    def _raw(t: int, j: int, bs: float) -> float:
        if bs <= entry_thr:
            return 0.0
        frac = float(np.clip((bs - entry_thr) / max(high_thr - entry_thr, 0.10), 0.0, 1.8))
        conv = float(np.clip(0.45 + 1.55 * (frac ** 1.35), 0.35, 2.25))
        rm = 1.0
        if j == 0:
            vt = vx_c[t] if np.isfinite(vx_c[t]) else vix_t[t]
            if np.isfinite(vt):
                rm *= 0.35 if vt < -0.02 else (1.20 if vt > 0.05 else 1.0)
            if np.isfinite(kn_vp[t]):
                rm *= 0.60 if kn_vp[t] > 0.85 else (1.15 if kn_vp[t] < 0.35 else 1.0)
            if np.isfinite(fl_br[t]) and fl_br[t] > 0.60:
                rm *= 1.12
            if np.isfinite(vix_l[t]) and vix_l[t] > 32.0:
                rm *= 0.55
        cap_w = max_gross if j < n_core else extra_cap
        return float(np.clip((target_dvol / float(sv_np[t, j])) * conv * rm, 0.0, cap_w))

    def _des(t: int) -> np.ndarray:
        out = np.zeros(nc, dtype=np.float64)
        row = sc_np[t]
        if not np.any(np.isfinite(row)):
            return out
        avail = stop_cd == 0
        cand = [j for j in range(n_core) if avail[j] and np.isfinite(row[j]) and row[j] > entry_thr]
        if not cand:
            cand = [j for j in range(n_core, nc) if avail[j] and np.isfinite(row[j]) and row[j] > entry_thr]
        if not cand:
            return out
        cand.sort(key=lambda j: float(row[j]), reverse=True)
        j0 = cand[0]
        w0 = _raw(t, j0, float(row[j0]))
        if always_single or len(cand) < 2:
            out[j0] = w0
            return out
        j1 = cand[1]
        if bool(cpi_gate[t]) or float(corr_np[t, j0, j1]) > pair_corr_thr:
            out[j0] = w0
            return out
        use = [j0, j1]
        ex = np.array([
            max(float(row[j0]) - entry_thr, 1e-4) ** score_power,
            max(float(row[j1]) - entry_thr, 1e-4) ** score_power,
        ])
        shares = ex / ex.sum()
        raw_unit = np.array([shares[k] / sv_np[t, j] for k, j in enumerate(use)])
        pv_u = math.sqrt(max(float(raw_unit @ cov_np[t][np.ix_(use, use)] @ raw_unit), 1e-8))
        w_sub = raw_unit * ((w0 * sv_np[t, j0]) / pv_u)
        for k, j in enumerate(use):
            out[j] = min(float(w_sub[k]), max_gross if j < n_core else extra_cap)
        tot = float(out.sum())
        if tot > max_gross:
            out *= max_gross / tot
        return out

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
        for j in range(nc):
            if cur_w[j] > 0.05 and asset_px[j] > entry_peak_px[j]:
                entry_peak_px[j] = float(asset_px[j])

        trigger = (t == 0) or (t % base_interval == 0)
        stopped_any = False
        if stop_loss_pct is not None:
            for j in range(nc):
                if cur_w[j] > 0.05 and stop_cd[j] == 0:
                    pos_dd = 1.0 - float(asset_px[j]) / max(entry_peak_px[j], 1e-12)
                    if pos_dd >= stop_loss_pct:
                        active_w_raw[j] = 0.0
                        stop_cd[j] = max(1, stop_cooldown)
                        stopped_any = True
        if stopped_any:
            active_w_raw[:] = 0.0
        elif trigger and not np.any(stop_cd > 0):
            active_w_raw = _des(t)

        w_new = np.zeros(nc, dtype=np.float64)
        if use_dd_brake and cur_dd >= dd_stop_frac * dd_budget:
            in_dd_brake = True
            dd_cd = dd_cooldown
            dd_scale = 0.0
        elif use_dd_brake and in_dd_brake:
            if cur_dd >= dd_release_frac * dd_budget:
                dd_scale = 0.0
            else:
                in_dd_brake = False
                dd_scale = (
                    0.20 if dd_cd > 0
                    else (float(np.clip(((max(dd_budget - cur_dd, 0.0) / dd_budget) / 0.70) ** 1.15, 0.05, 1.0)) if cur_dd > 0.30 * dd_budget else 1.0)
                )
        elif use_dd_brake and dd_cd > 0:
            dd_scale = 0.20
        elif use_dd_brake and cur_dd > 0.30 * dd_budget:
            dd_scale = float(np.clip(((max(dd_budget - cur_dd, 0.0) / dd_budget) / 0.70) ** 1.15, 0.05, 1.0))
        else:
            dd_scale = 1.0

        if dd_scale > 0.0:
            for j in range(nc):
                if stop_cd[j] == 0 and active_w_raw[j] > 0.0:
                    v_sh = float(rv_shock[t, j])
                    wt = min(float(active_w_raw[j]), gap_vol_cap / max(v_sh, 0.05))
                    if use_dd_brake and cur_dd > 0.30 * dd_budget and dd_cd == 0 and not in_dd_brake:
                        wt = min(wt * dd_scale, max((dd_budget - cur_dd) * 3.2, 0.05) / max(v_sh, 0.05))
                    else:
                        wt *= dd_scale
                    wt *= pe_m_np[t, j]
                    w_new[j] = float(np.clip(wt, 0.0, max_gross if j < n_core else extra_cap))
            tot_w = float(w_new.sum())
            if tot_w > max_gross:
                w_new *= max_gross / tot_w

        if (not trigger) and (not stopped_any) and float(np.sum(np.abs(w_new - cur_w))) < 0.08 and float(np.sum(w_new)) > 0.0:
            w_new = cur_w.copy()

        trade_l1 = float(np.sum(np.abs(w_new - cur_w)))
        for j in range(nc):
            if w_new[j] > 0.05 and cur_w[j] <= 0.05:
                entry_peak_px[j] = float(asset_px[j])
        if t > 0 and trade_l1 > 0:
            eq *= max(1.0 - trade_l1 * tx_rate, 0.01)
            eq_hist[t] = eq
        cur_w = w_new
        weights[t] = cur_w

    ann_turn = float(np.sum(np.abs(np.diff(weights, axis=0))) / max(n / 252.0, 1e-6))
    return eq_hist, weights, ann_turn


def _compute_drift_monitor(
    *,
    idx: pd.DatetimeIndex,
    grid: pd.DatetimeIndex,
    as_of_dt: pd.Timestamp,
    sc_s: pd.DataFrame,
    dsv_all: pd.DataFrame,
    rets_all: pd.DataFrame,
    cash_ret: pd.Series,
    feats: pd.DataFrame,
    eq_ser: pd.Series,
    eq_s10: pd.Series,
    eq_ew3: pd.Series,
    stop_exits: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute the 4-layer pure-NumPy/Pandas Model Drift & Refit Monitor (zero SciPy)."""
    core_cols = ["RSP", "GLD", "TLT"]
    cols = ["RSP", "GLD", "TLT", "XLE"]
    horizon = 21

    matured_ic_per_asset: dict[str, pd.Series] = {}
    dsv_ratio_series_map: dict[str, pd.Series] = {}
    per_asset_rows: list[dict[str, Any]] = []

    for sym in cols:
        ex_r = (rets_all[sym].reindex(grid).fillna(0.0) - cash_ret.reindex(grid).fillna(0.0))
        real_21 = (1.0 + ex_r).rolling(horizon).apply(np.prod, raw=True) - 1.0
        pred_lag = sc_s[sym].reindex(grid).shift(horizon)
        pair_df = pd.DataFrame({"p": pred_lag, "y": real_21}).reindex(idx).dropna()

        ic_252_vals = pd.Series(np.nan, index=idx, dtype=np.float64)
        p_arr = pair_df["p"].to_numpy(dtype=np.float64)
        y_arr = pair_df["y"].to_numpy(dtype=np.float64)
        p_idx = pair_df.index
        for pos in range(251, len(pair_df), 5):
            r_val = _spearman_corr_np(p_arr[pos - 251 : pos + 1], y_arr[pos - 251 : pos + 1])
            if np.isfinite(r_val):
                ic_252_vals.loc[p_idx[pos]] = r_val
        if len(pair_df) >= 252:
            r_last = _spearman_corr_np(p_arr[-252:], y_arr[-252:])
            ic_252_vals.loc[p_idx[-1]] = r_last if np.isfinite(r_last) else np.nan
        ic_252_vals = ic_252_vals.ffill()
        matured_ic_per_asset[sym] = ic_252_vals

        ic_252_now = _spearman_corr_np(p_arr[-252:], y_arr[-252:]) if len(pair_df) >= 252 else float("nan")
        ic_126_now = _spearman_corr_np(p_arr[-126:], y_arr[-126:]) if len(pair_df) >= 126 else float("nan")
        ic_full_now = _spearman_corr_np(p_arr, y_arr) if len(pair_df) >= 252 else float("nan")

        dn_r = np.minimum(ex_r, 0.0)
        real_dsv_21 = dn_r.rolling(horizon).std() * math.sqrt(252.0) * math.sqrt(2.0)
        pred_dsv_lag = dsv_all[sym].reindex(grid).shift(horizon).clip(lower=0.035)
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
    ic_vals_core = [r["ic_252"] for r in per_asset_rows if r["symbol"] in core_cols and r["ic_252"] is not None]
    ic126_vals_core = [r["ic_126"] for r in per_asset_rows if r["symbol"] in core_cols and r["ic_126"] is not None]
    ic_now = float(np.mean(ic_vals_core)) if ic_vals_core else 0.0
    ic_126_mean = float(np.mean(ic126_vals_core)) if ic126_vals_core else 0.0
    dsv_now_mean = float(np.mean([r["dsv_ratio_252"] for r in per_asset_rows if r["symbol"] in core_cols]))

    # Layer 3: Covariate / regime shift across active numeric features (5Y rolling causal z-score)
    X_num = feats.reindex(grid).apply(pd.to_numeric, errors="coerce")
    good_cols = [
        c for c in X_num.columns
        if X_num[c].notna().sum() >= 504 and pd.notna(X_num[c].loc[:as_of_dt].iloc[-1])
    ]
    extreme_features: list[dict[str, Any]] = []
    if good_cols:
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
    else:
        extreme_pct_ser = pd.Series(0.0, index=idx, dtype=np.float64)
        extreme_pct_now = 0.0

    # Layer 4: Rolling 2Y Sortino & 1Y shadow comparison vs Stage 10 and EW-3
    r_c = eq_ser.pct_change().fillna(0.0)
    rf_c = cash_ret.reindex(idx).fillna(0.0)
    ex_c = r_c - rf_c
    dn_c = np.minimum(ex_c, 0.0)
    srt_504_ser = (ex_c.rolling(504, min_periods=126).mean() * 252.0) / (
        (dn_c.pow(2).rolling(504, min_periods=126).mean().pow(0.5) * math.sqrt(252.0)).clip(lower=1e-4)
    )
    srt_504_now = float(srt_504_ser.dropna().iloc[-1]) if srt_504_ser.notna().any() else 0.0
    win_252 = min(len(idx), 252)
    dd_252_now = float((eq_ser.iloc[-win_252:] / eq_ser.iloc[-win_252:].cummax() - 1.0).min() * 100.0)
    dd_all_now = float((eq_ser / eq_ser.cummax() - 1.0).min() * 100.0)
    cutoff_1y = idx[-win_252].strftime("%Y-%m-%d")
    stops_1y = sum(1 for sx in stop_exits if sx["date"] >= cutoff_1y)

    shadow_252d = {
        "stage12_ret_pct": round(float((eq_ser.iloc[-1] / max(eq_ser.iloc[-win_252], 1e-12) - 1.0) * 100.0), 1),
        "stage10_ret_pct": round(float((eq_s10.iloc[-1] / max(eq_s10.iloc[-win_252], 1e-12) - 1.0) * 100.0), 1),
        "ew3_ret_pct": round(float((eq_ew3.iloc[-1] / max(eq_ew3.iloc[-win_252], 1e-12) - 1.0) * 100.0), 1),
        "stage12_dd_pct": round(dd_252_now, 1),
        "stage10_dd_pct": round(float((eq_s10.iloc[-win_252:] / eq_s10.iloc[-win_252:].cummax() - 1.0).min() * 100.0), 1),
        "ew3_dd_pct": round(float((eq_ew3.iloc[-win_252:] / eq_ew3.iloc[-win_252:].cummax() - 1.0).min() * 100.0), 1),
        "stops_1y": stops_1y,
    }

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

    sample_idx = idx[::21].tolist()
    if idx[-1] not in sample_idx:
        sample_idx.append(idx[-1])
    series = []
    for d in sample_idx:
        ic_v = ic_core_252.loc[d]
        dr_v = dsv_core_252.loc[d]
        s2_v = srt_504_ser.loc[d]
        ef_v = extreme_pct_ser.loc[d]
        series.append({
            "day": d.strftime("%Y-%m-%d"),
            "ic_252_mean": round(float(ic_v), 3) if pd.notna(ic_v) else None,
            "dsv_ratio_252": round(float(dr_v), 2) if pd.notna(dr_v) else None,
            "sortino_504": round(float(s2_v), 2) if pd.notna(s2_v) else None,
            "extreme_feat_pct": round(float(ef_v), 1) if pd.notna(ef_v) else None,
        })

    return {
        "overall_status": overall,
        "as_of_date": as_of_dt.strftime("%Y-%m-%d"),
        "refit_cadence_note": (
            "Daily pure-NumPy inference runs in SQLite; expanding-window ML weights are "
            "refit quarterly (~63 trading days) via automated CI/CD PR while policy thresholds stay frozen."
        ),
        "signals": signals,
        "per_asset_metrics": per_asset_rows,
        "extreme_features": extreme_features,
        "shadow_252d": shadow_252d,
        "series": series,
    }


def _recompute_portfolio_and_persist(
    db_path: Path,
    grid: pd.DatetimeIndex,
    feats: pd.DataFrame,
    px_df: pd.DataFrame,
    ret_df: pd.DataFrame,
    cash_ret: pd.Series,
    weights_pack: dict[str, Any],
) -> str:
    """Run the EXACT stateful Stage 13 simulator over SQLite `model_portfolio_daily_preds`.

    Enforces monthly 21-trading-day cadence, Pair126_0.10+CPI3Acc gate, 0.75x realized DSV
    floor, PE_50 multiplier, -10% trailing stop (10d global cooldown), rolling-252d DD-brake
    hysteresis (-12.76% stop / -8.70% release, 4d cooldown), and XLE Cash-only fallback.
    """
    with get_conn(db_path) as conn:
        pred_rows = conn.execute(
            "SELECT * FROM model_portfolio_daily_preds ORDER BY day ASC"
        ).fetchall()
        state_row = conn.execute(
            "SELECT overview_json FROM model_portfolio_state WHERE id = 1"
        ).fetchone()
    if not pred_rows:
        raise ValueError("No predictions found in model_portfolio_daily_preds")

    existing_overview = json.loads(state_row["overview_json"]) if state_row else {}
    preds_df = pd.DataFrame(
        [
            (
                r["day"],
                r["spy_score"],
                r["gld_score"],
                r["tlt_score"],
                r["xle_score"],
                r["spy_dsv"],
                r["gld_dsv"],
                r["tlt_dsv"],
            )
            for r in pred_rows
        ],
        columns=["day", "RSP", "GLD", "TLT", "XLE", "dsv_RSP", "dsv_GLD", "dsv_TLT"],
    )
    preds_df["dt"] = pd.to_datetime(preds_df["day"])
    preds_df = preds_df.set_index("dt").sort_index()

    core_cols = ["RSP", "GLD", "TLT"]
    cols = ["RSP", "GLD", "TLT", "XLE"]
    n_core = len(core_cols)
    nc = len(cols)
    rets_all = pd.DataFrame({c: ret_df[c].reindex(grid) for c in cols}, index=grid)
    idx = rets_all.index.intersection(preds_df.index)
    idx = idx[idx >= pd.Timestamp("2008-01-02")]
    if idx.empty:
        raise ValueError("No overlapping trading dates for Stage 13 simulation")

    as_of_dt = idx[-1]
    as_of_date = as_of_dt.strftime("%Y-%m-%d")
    n = len(idx)

    # Exact Stage 13 hyperparameters
    dd_window = 252
    dd_budget = 0.145
    dd_stop_frac = 0.88
    dd_release_frac = 0.60
    dd_cooldown = 4
    base_interval = 21
    stop_loss_pct = 0.10
    stop_cooldown = 10
    entry_thr = 0.08
    high_thr = 0.48
    target_dvol = 0.075
    gap_vol_cap = 0.30
    smooth_span = 10
    pe_span = 0.30
    max_gross = 2.0
    extra_cap = 1.5
    pair_corr_win = 126
    pair_corr_thr = 0.10
    cpi_yoy_thr = 0.03
    score_power = 2.0
    d_spread = (100.0 * 1e-4) / 252.0
    tx_rate = 5.0 * 1e-4

    # Smoothed scores & raw DSV + 0.75x realized DSV safety floor
    sc_s = preds_df[cols].reindex(grid).ffill().loc[:as_of_dt].ewm(span=smooth_span, min_periods=1).mean()
    sc_np = sc_s.reindex(idx).to_numpy(dtype=np.float64)

    dsv_raw = pd.DataFrame(
        {"RSP": preds_df["dsv_RSP"], "GLD": preds_df["dsv_GLD"], "TLT": preds_df["dsv_TLT"]},
        index=preds_df.index,
    ).reindex(grid).ffill()
    dn_xle = np.minimum(rets_all["XLE"].fillna(0.0) - cash_ret.fillna(0.0), 0.0)
    dsv_raw["XLE"] = (dn_xle.ewm(span=63, min_periods=21).std() * math.sqrt(252.0) * math.sqrt(2.0)).clip(lower=0.035)
    dsv_all = pd.DataFrame(index=grid, columns=cols, dtype=float)
    for sym in cols:
        dn_s = np.minimum(rets_all[sym].fillna(0.0) - cash_ret.fillna(0.0), 0.0)
        rdsv_21 = (dn_s.ewm(span=21, min_periods=10).std() * math.sqrt(252.0) * math.sqrt(2.0)).clip(lower=0.035)
        rdsv_63 = (dn_s.ewm(span=63, min_periods=21).std() * math.sqrt(252.0) * math.sqrt(2.0)).clip(lower=0.035)
        dsv_all[sym] = np.maximum(dsv_raw[sym].fillna(0.15), 0.75 * np.maximum(rdsv_21, rdsv_63))
    sv_np = np.maximum(dsv_all.reindex(idx).to_numpy(dtype=np.float64), 0.035)

    # Returns, realized vol shock, and 126d EWMA correlation/covariance
    r_full = rets_all.fillna(0.0)
    r_idx = r_full.reindex(idx)
    risk_r = r_idx.to_numpy(dtype=np.float64)
    cash_r = cash_ret.reindex(idx).fillna(0.0).to_numpy(dtype=np.float64)
    rv5 = (r_full.ewm(span=5, min_periods=3).std() * math.sqrt(252.0)).reindex(idx).to_numpy(dtype=np.float64)
    rv21 = (r_full.ewm(span=21, min_periods=10).std() * math.sqrt(252.0)).reindex(idx).to_numpy(dtype=np.float64)
    rv_shock = np.maximum(np.maximum(rv5, rv21), 0.05)

    ew_vals = r_idx.ewm(span=pair_corr_win, min_periods=21).cov().to_numpy(dtype=np.float64).reshape(n, nc, nc)
    cov_np = np.zeros((n, nc, nc), dtype=np.float64)
    corr_np = np.zeros((n, nc, nc), dtype=np.float64)
    for j in range(nc):
        cov_np[:, j, j] = sv_np[:, j] ** 2
        corr_np[:, j, j] = 1.0
    for t in range(n):
        C = ew_vals[t]
        if np.all(np.isfinite(C)):
            sd = np.sqrt(np.maximum(np.diag(C), 1e-10))
            cr = np.clip(C / np.outer(sd, sd), -0.95, 0.95)
            np.fill_diagonal(cr, 1.0)
            corr_np[t] = cr
            cov_np[t] = cr * np.outer(sv_np[t], sv_np[t])

    # Exact price-based Bandt-Pompe PE_50 (m=3, win=50)
    pe50_map = pd.DataFrame(
        {sym: rolling_price_perm_entropy_np(px_df[sym], window=50, order=3) for sym in cols},
        index=grid,
    )
    pe_pct_map = pe50_map.rolling(504, min_periods=63).rank(pct=True).fillna(0.5)
    pe_m_np = np.clip(
        (1.0 + pe_span) - (2.0 * pe_span) * pe_pct_map.reindex(idx).to_numpy(dtype=np.float64),
        1.0 - pe_span,
        1.0 + pe_span,
    )

    # Regime overlays matching stage12_single_vs_top2_gate.py
    vix_t = feats["vix_term_3m_1m"].reindex(idx).to_numpy(dtype=np.float64)
    vx_c = feats["vx_contango_pct"].reindex(idx).to_numpy(dtype=np.float64)
    vix_l = feats["vix"].reindex(idx).to_numpy(dtype=np.float64)
    kn_vp = feats["kn_ew_vol_pct_3y"].reindex(idx).to_numpy(dtype=np.float64)
    fl_br = feats["flow_vwap_breadth_126"].reindex(idx).to_numpy(dtype=np.float64)
    cpi_yoy_arr = feats["cpi_yoy"].reindex(idx).fillna(0.0).to_numpy(dtype=np.float64)
    cpi_acc_arr = feats["cpi_accel_6m"].reindex(idx).fillna(0.0).to_numpy(dtype=np.float64)
    cpi_gate = (cpi_yoy_arr > cpi_yoy_thr) & (cpi_acc_arr > 0.0)

    def _fmt_held(w_vec: np.ndarray) -> str:
        held = [cols[j] for j in range(nc) if float(w_vec[j]) > 0.05]
        return "+".join(sorted(held, key=lambda s: float(w_vec[cols.index(s)]), reverse=True)) if held else "Cash"

    def _raw_w(t: int, j: int, bs: float) -> float:
        if bs <= entry_thr:
            return 0.0
        frac = float(np.clip((bs - entry_thr) / max(high_thr - entry_thr, 0.10), 0.0, 1.8))
        conv = float(np.clip(0.45 + 1.55 * (frac ** 1.35), 0.35, 2.25))
        rm = 1.0
        if j == 0:
            vt = vx_c[t] if np.isfinite(vx_c[t]) else vix_t[t]
            if np.isfinite(vt):
                rm *= 0.35 if vt < -0.02 else (1.20 if vt > 0.05 else 1.0)
            if np.isfinite(kn_vp[t]):
                rm *= 0.60 if kn_vp[t] > 0.85 else (1.15 if kn_vp[t] < 0.35 else 1.0)
            if np.isfinite(fl_br[t]) and fl_br[t] > 0.60:
                rm *= 1.12
            if np.isfinite(vix_l[t]) and vix_l[t] > 32.0:
                rm *= 0.55
        cap_w = max_gross if j < n_core else extra_cap
        return float(np.clip((target_dvol / float(sv_np[t, j])) * conv * rm, 0.0, cap_w))

    def _desired(t: int) -> tuple[np.ndarray, bool, bool]:
        out = np.zeros(nc, dtype=np.float64)
        row = sc_np[t]
        if not np.any(np.isfinite(row)):
            return out, False, True
        avail = stop_cd == 0
        cand = [j for j in range(n_core) if avail[j] and np.isfinite(row[j]) and row[j] > entry_thr]
        if not cand:
            cand = [j for j in range(n_core, nc) if avail[j] and np.isfinite(row[j]) and row[j] > entry_thr]
        if not cand:
            return out, False, True
        cand.sort(key=lambda j: float(row[j]), reverse=True)
        j0 = cand[0]
        w0 = _raw_w(t, j0, float(row[j0]))
        has_two = len(cand) >= 2
        if not has_two:
            out[j0] = w0
            return out, False, True
        j1 = cand[1]
        s2 = 0.0 if (bool(cpi_gate[t]) or float(corr_np[t, j0, j1]) > pair_corr_thr) else 1.0
        if s2 <= 1e-6:
            out[j0] = w0
            return out, True, True
        use = [j0, j1]
        ex = np.array([
            max(float(row[j0]) - entry_thr, 1e-4) ** score_power,
            s2 * (max(float(row[j1]) - entry_thr, 1e-4) ** score_power),
        ])
        shares = ex / ex.sum()
        raw_unit = np.array([shares[k] / sv_np[t, j] for k, j in enumerate(use)])
        pv_u = math.sqrt(max(float(raw_unit @ cov_np[t][np.ix_(use, use)] @ raw_unit), 1e-8))
        w_sub = raw_unit * ((w0 * sv_np[t, j0]) / pv_u)
        for k, j in enumerate(use):
            out[j] = min(float(w_sub[k]), max_gross if j < n_core else extra_cap)
        tot = float(out.sum())
        if tot > max_gross:
            out *= max_gross / tot
        return out, True, False

    # Full stateful simulation loop (2008-01-02 .. as_of_dt)
    weights = np.zeros((n, nc), dtype=np.float64)
    eq_hist = np.ones(n, dtype=np.float64)
    dd_hist = np.zeros(n, dtype=np.float64)
    eq = 1.0
    cur_w = np.zeros(nc, dtype=np.float64)
    asset_px = np.ones(nc, dtype=np.float64)
    entry_peak_px = np.ones(nc, dtype=np.float64)
    stop_cd = np.zeros(nc, dtype=int)
    active_w_raw = np.zeros(nc, dtype=np.float64)
    dd_cd = 0
    in_dd_brake = False
    forced_single_days = 0
    two_cand_days = 0
    events_clean: list[dict[str, Any]] = []
    stop_exits: list[dict[str, Any]] = []
    last_sched_idx = 0

    for t in range(n):
        asset_px *= np.maximum(1.0 + risk_r[t], 0.1)
        if t > 0:
            cw = 1.0 - float(np.sum(cur_w))
            pr = float(np.dot(cur_w, risk_r[t])) + cw * float(cash_r[t]) - max(-cw, 0.0) * d_spread
            eq *= max(1.0 + pr, 0.01)
        eq_hist[t] = eq
        ref_peak = max(float(np.max(eq_hist[max(0, t - dd_window) : t + 1])), 1e-12)
        cur_dd = 1.0 - eq / ref_peak
        dd_hist[t] = -cur_dd * 100.0
        stop_cd = np.maximum(stop_cd - 1, 0)
        if dd_cd > 0:
            dd_cd -= 1
        for j in range(nc):
            if cur_w[j] > 0.05 and asset_px[j] > entry_peak_px[j]:
                entry_peak_px[j] = float(asset_px[j])

        is_sched = (t == 0) or (t % base_interval == 0)
        if is_sched:
            last_sched_idx = t
        trigger_label: str | None = "Initial" if t == 0 else ("Scheduled" if is_sched else None)
        trigger = trigger_label is not None

        stopped_any = False
        stopped_syms: list[str] = []
        stopped_msgs: list[str] = []
        for j in range(nc):
            if cur_w[j] > 0.05 and stop_cd[j] == 0:
                pos_dd = 1.0 - float(asset_px[j]) / max(entry_peak_px[j], 1e-12)
                if pos_dd >= stop_loss_pct:
                    active_w_raw[j] = 0.0
                    stop_cd[j] = max(1, stop_cooldown)
                    stopped_any = True
                    stopped_syms.append(cols[j])
                    stopped_msgs.append(f"TrailStop(-{pos_dd * 100:.1f}%)")
        if stopped_any:
            trigger_label = stopped_msgs[0]

        if stopped_any:
            active_w_raw[:] = 0.0
        elif trigger and not np.any(stop_cd > 0):
            active_w_raw, h2, fs = _desired(t)
            if h2:
                two_cand_days += 1
                if fs:
                    forced_single_days += 1

        w_new = np.zeros(nc, dtype=np.float64)
        if cur_dd >= dd_stop_frac * dd_budget:
            in_dd_brake = True
            dd_cd = dd_cooldown
            dd_scale = 0.0
            if trigger_label is None:
                trigger_label = "DDBrakeStop"
        elif in_dd_brake:
            if cur_dd >= dd_release_frac * dd_budget:
                dd_scale = 0.0
            else:
                in_dd_brake = False
                dd_scale = (
                    0.20 if dd_cd > 0
                    else (float(np.clip(((max(dd_budget - cur_dd, 0.0) / dd_budget) / 0.70) ** 1.15, 0.05, 1.0)) if cur_dd > 0.30 * dd_budget else 1.0)
                )
        elif dd_cd > 0:
            dd_scale = 0.20
        elif cur_dd > 0.30 * dd_budget:
            dd_scale = float(np.clip(((max(dd_budget - cur_dd, 0.0) / dd_budget) / 0.70) ** 1.15, 0.05, 1.0))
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
                    wt *= pe_m_np[t, j]
                    w_new[j] = float(np.clip(wt, 0.0, max_gross if j < n_core else extra_cap))
            tot_w = float(w_new.sum())
            if tot_w > max_gross:
                w_new *= max_gross / tot_w

        if (not trigger) and (not stopped_any) and float(np.sum(np.abs(w_new - cur_w))) < 0.08 and float(np.sum(w_new)) > 0.0:
            w_new = cur_w.copy()

        trade_l1 = float(np.sum(np.abs(w_new - cur_w)))
        if trade_l1 >= 0.04:
            prev_map = {cols[j]: round(float(cur_w[j]) * 100.0, 1) for j in range(nc)}
            prev_map["Cash"] = round((1.0 - float(np.sum(cur_w))) * 100.0, 1)
            next_map = {cols[j]: round(float(w_new[j]) * 100.0, 1) for j in range(nc)}
            next_map["Cash"] = round((1.0 - float(np.sum(w_new))) * 100.0, 1)
            prev_lbl = "+".join(stopped_syms) if stopped_any else _fmt_held(cur_w)
            next_lbl = _fmt_held(w_new)
            trig = trigger_label or "RiskAdj"
            cat = _categorize_trigger(trig)
            evt_obj = {
                "date": idx[t].strftime("%Y-%m-%d"),
                "trigger": trig,
                "category": cat,
                "prev_asset": prev_lbl,
                "next_asset": next_lbl,
                "prev_w": prev_map,
                "next_w": next_map,
                "turnover_pct": round(trade_l1 * 100.0, 1),
            }
            events_clean.append(evt_obj)
            if cat == "stop_loss":
                s_asset = stopped_syms[0] if stopped_syms else prev_lbl
                s_px = float(px_df.loc[idx[t], s_asset]) if (s_asset in px_df and pd.notna(px_df.loc[idx[t], s_asset])) else None
                prev_wt = prev_map.get(s_asset, 0.0)
                stop_exits.append({
                    "date": idx[t].strftime("%Y-%m-%d"),
                    "asset": s_asset,
                    "trigger": trig,
                    "exit_price": round(s_px, 2) if s_px is not None else None,
                    "prev_weight_pct": prev_wt,
                    "equity_at_exit": round(float(eq), 2),
                    "drawdown_pct_at_exit": round(float(dd_hist[t]), 2),
                })

        for j in range(nc):
            if w_new[j] > 0.05 and cur_w[j] <= 0.05:
                entry_peak_px[j] = float(asset_px[j])
        if t > 0 and trade_l1 > 0:
            eq *= max(1.0 - trade_l1 * tx_rate, 0.01)
            eq_hist[t] = eq
        cur_w = w_new
        weights[t] = cur_w

    # Benchmarks (exact cumulative return series + live Stage 10 / Monthly no-stop simulations)
    dsv_raw_np = np.maximum(dsv_raw.reindex(idx).fillna(0.15).to_numpy(dtype=np.float64), 0.035)
    eq_s10_np, w_s10_np, turn_s10 = _simulate_strategy_variant(
        sc_np=sc_np,
        sv_np=dsv_raw_np,
        risk_r=risk_r,
        cash_r=cash_r,
        rv_shock=rv_shock,
        pe_m_np=pe_m_np,
        cov_np=cov_np,
        corr_np=corr_np,
        vix_t=vix_t,
        vx_c=vx_c,
        vix_l=vix_l,
        kn_vp=kn_vp,
        fl_br=fl_br,
        cpi_gate=cpi_gate,
        always_single=True,
        stop_loss_pct=stop_loss_pct,
        use_dd_brake=True,
    )
    eq_ns_np, w_ns_np, turn_ns = _simulate_strategy_variant(
        sc_np=sc_np,
        sv_np=sv_np,
        risk_r=risk_r,
        cash_r=cash_r,
        rv_shock=rv_shock,
        pe_m_np=pe_m_np,
        cov_np=cov_np,
        corr_np=corr_np,
        vix_t=vix_t,
        vx_c=vx_c,
        vix_l=vix_l,
        kn_vp=kn_vp,
        fl_br=fl_br,
        cpi_gate=cpi_gate,
        always_single=False,
        stop_loss_pct=None,
        use_dd_brake=True,
    )
    eq_s10 = pd.Series(eq_s10_np, index=idx)
    eq_ns = pd.Series(eq_ns_np, index=idx)

    rsp_bh = (1.0 + ret_df["RSP"].reindex(idx).fillna(0.0)).cumprod()
    spy_bh = (1.0 + ret_df["SPY"].reindex(idx).fillna(0.0)).cumprod()
    b6040 = (1.0 + 0.6 * ret_df["SPY"].reindex(idx).fillna(0.0) + 0.4 * ret_df["TLT"].reindex(idx).fillna(0.0)).cumprod()
    ew3 = (1.0 + (ret_df["RSP"].reindex(idx).fillna(0.0) + ret_df["GLD"].reindex(idx).fillna(0.0) + ret_df["TLT"].reindex(idx).fillna(0.0)) / 3.0).cumprod()
    eq_ser = pd.Series(eq_hist, index=idx)
    cum_peak = eq_ser.cummax()
    cum_dd_pct = (eq_ser / cum_peak - 1.0) * 100.0
    ann_turn = float(np.sum(np.abs(np.diff(weights, axis=0))) / max(n / 252.0, 1e-6))

    pe_rsp_pct = (pe50_map["RSP"].rolling(504, min_periods=63).rank(pct=True) * 100.0).reindex(idx)
    hist_rows = []
    for i, d in enumerate(idx):
        ds = d.strftime("%Y-%m-%d")
        row_obj = {
            "day": ds,
            "equity": round(float(eq_ser.iloc[i]), 4),
            "drawdown_pct": round(float(cum_dd_pct.iloc[i]), 2),
            "eq_rsp": round(float(rsp_bh.iloc[i]), 4),
            "eq_spy": round(float(spy_bh.iloc[i]), 4),
            "eq_6040": round(float(b6040.iloc[i]), 4),
            "eq_ew3": round(float(ew3.iloc[i]), 4),
            "eq_nostop": round(float(eq_ns.iloc[i]), 4),
            "w_rsp": round(float(weights[i, 0]), 3),
            "w_gld": round(float(weights[i, 1]), 3),
            "w_tlt": round(float(weights[i, 2]), 3),
            "w_xle": round(float(weights[i, 3]), 3),
            "w_cash": round(float(1.0 - np.sum(weights[i])), 3),
            "pe50_rsp": round(float(pe50_map["RSP"].reindex(idx).iloc[i]), 3) if pd.notna(pe50_map["RSP"].reindex(idx).iloc[i]) else None,
            "pe50_rsp_pct": round(float(pe_rsp_pct.iloc[i]), 1) if pd.notna(pe_rsp_pct.iloc[i]) else None,
        }
        hist_rows.append((ds, row_obj["equity"], row_obj["drawdown_pct"], json.dumps(row_obj)))

    evt_rows = [(e["date"], e["category"], json.dumps(e)) for e in events_clean]

    # Latest-day target weights (100% faithful to DD-brake, cooldown & rebalance cadence!)
    last_i = n - 1
    gross_lev = float(np.sum(cur_w))
    weights_pct = {cols[j]: round(float(cur_w[j]) * 100.0, 1) for j in range(nc)}
    weights_pct["Cash"] = round((1.0 - gross_lev) * 100.0, 1)
    cur_rolling_dd_pct = round(float(dd_hist[last_i]), 2)

    # Diagnostics & gate status
    asset_diagnostics = []
    for j, sym in enumerate(cols):
        pe_raw = float(pe50_map.loc[as_of_dt, sym]) if pd.notna(pe50_map.loc[as_of_dt, sym]) else 0.95
        pe_pct = float(pe_pct_map.loc[as_of_dt, sym]) * 100.0
        regime = "ordered" if pe_pct <= 33.3 else ("random" if pe_pct >= 66.7 else "neutral")
        asset_diagnostics.append({
            "symbol": sym,
            "target_weight_pct": weights_pct[sym],
            "model_score": round(float(sc_np[last_i, j]), 3) if np.isfinite(sc_np[last_i, j]) else 0.0,
            "pe50_raw": round(pe_raw, 3),
            "pe50_pct_2y": round(pe_pct, 1),
            "pe50_regime": regime,
            "pe50_multiplier": round(float(pe_m_np[last_i, j]), 2),
            "pred_downside_vol_pct": round(float(sv_np[last_i, j]) * 100.0, 1),
        })

    core_ranked = sorted(core_cols, key=lambda s: float(sc_np[last_i, cols.index(s)]), reverse=True)
    p0, p1 = cols.index(core_ranked[0]), cols.index(core_ranked[1])
    last_pair_corr = round(float(corr_np[last_i, p0, p1]), 3)
    pair_trig = last_pair_corr > pair_corr_thr
    cpi_trig = bool(cpi_gate[last_i])
    gate_mode_now = "SINGLE" if (pair_trig or cpi_trig) else "TOP2"
    if pair_trig and cpi_trig:
        gate_reason = f"{core_ranked[0]}/{core_ranked[1]} 126d corr {last_pair_corr:+.2f} > +{pair_corr_thr:.2f} & CPI {cpi_yoy_arr[last_i]*100:.1f}% rising"
    elif pair_trig:
        gate_reason = f"{core_ranked[0]}/{core_ranked[1]} 126d corr {last_pair_corr:+.2f} > +{pair_corr_thr:.2f}"
    elif cpi_trig:
        gate_reason = f"CPI YoY {cpi_yoy_arr[last_i]*100:.1f}% > {cpi_yoy_thr*100:.1f}% & 6m accel {cpi_acc_arr[last_i]*100:+.1f}%"
    else:
        gate_reason = f"{core_ranked[0]}/{core_ranked[1]} 126d corr {last_pair_corr:+.2f} ≤ +{pair_corr_thr:.2f} & CPI not accelerating"
    single_pct = (100.0 * forced_single_days / max(two_cand_days, 1)) if two_cand_days else 0.0
    allocation_gate = {
        "rule_name": "Pair126_0.10+CPI3Acc",
        "active_mode": gate_mode_now,
        "reason": gate_reason,
        "pair_symbols": core_ranked[:2],
        "pair_corr_126": last_pair_corr,
        "pair_corr_threshold": pair_corr_thr,
        "pair_corr_triggered": pair_trig,
        "cpi_yoy_pct": round(float(cpi_yoy_arr[last_i]) * 100.0, 2),
        "cpi_yoy_threshold_pct": round(cpi_yoy_thr * 100.0, 1),
        "cpi_accel_6m_pct": round(float(cpi_acc_arr[last_i]) * 100.0, 2),
        "cpi_gate_triggered": cpi_trig,
        "score_power": score_power,
        "single_mode_pct": round(single_pct, 1),
        "top2_mode_pct": round(100.0 - single_pct, 1),
    }

    # Exact active trailing-stop state
    held_now = [cols[j] for j in range(nc) if weights_pct[cols[j]] >= 5.0]
    active_asset = "+".join(sorted(held_now, key=lambda k: weights_pct[k], reverse=True)) if held_now else None
    entry_date_iso = None
    entry_px = peak_px = cur_px = stop_px = pos_dd_peak = dist_stop = None
    if held_now:
        primary = max(held_now, key=lambda k: weights_pct[k])
        p_j = cols.index(primary)
        streak = last_i
        while streak > 0 and weights[streak - 1, p_j] > 0.05:
            streak -= 1
        entry_date_iso = idx[streak].strftime("%Y-%m-%d")
        px_slice = px_df[primary].loc[idx[streak] : as_of_dt].dropna()
        if len(px_slice):
            entry_px = round(float(px_slice.iloc[0]), 2)
            peak_px = round(float(px_slice.max()), 2)
            cur_px = round(float(px_slice.iloc[-1]), 2)
            stop_px = round(peak_px * 0.90, 2)
            pos_dd_peak = round((cur_px / peak_px - 1.0) * 100.0, 2)
            dist_stop = round((cur_px / stop_px - 1.0) * 100.0, 2)

    ref_levels = []
    for j, sym in enumerate(cols):
        last_c = float(px_df.loc[as_of_dt, sym]) if pd.notna(px_df.loc[as_of_dt, sym]) else 0.0
        sc_val = round(float(sc_np[last_i, j]), 3) if np.isfinite(sc_np[last_i, j]) else 0.0
        pe_pct = round(float(pe_pct_map.loc[as_of_dt, sym]) * 100.0, 1)
        if in_dd_brake:
            note = "Blocked by DD Brake (releases > -8.70%)"
        elif stop_cd[j] > 0:
            note = f"Stop cooldown ({int(stop_cd[j])}d left)"
        elif weights_pct[sym] >= 5.0:
            note = f"Active ({weights_pct[sym]:.1f}%)"
        elif sc_val <= entry_thr:
            note = "Below +0.08 entry threshold"
        else:
            note = "Eligible next rebalance"
        if sym == "XLE":
            note = f"Cash fallback · {note}"
        ref_levels.append({
            "symbol": sym,
            "current_price": round(last_c, 2),
            "ref_stop_price": round(last_c * 0.90, 2),
            "model_score": sc_val,
            "pe50_pct_2y": pe_pct,
            "status_note": note,
        })

    last_dd_brake_evt = next((e for e in reversed(events_clean) if e["category"] == "dd_brake"), None)
    last_stop_exit = stop_exits[-1] if stop_exits else None
    active_trailing_stops = {
        "has_active_position": bool(held_now),
        "active_asset": active_asset,
        "active_weight_pct": round(gross_lev * 100.0, 1),
        "entry_date": entry_date_iso,
        "entry_price": entry_px,
        "peak_price": peak_px,
        "current_price": cur_px,
        "stop_price": stop_px,
        "drawdown_from_peak_pct": pos_dd_peak,
        "distance_to_stop_pct": dist_stop,
        "stop_loss_pct": 10.0,
        "stop_cooldown_days": 10,
        "stop_cooldown_days_remaining": int(np.max(stop_cd)),
        "dd_budget_pct": 14.5,
        "dd_brake_trigger_pct": 12.76,
        "dd_brake_release_pct": 8.7,
        "dd_cooldown_days": 4,
        "dd_brake_active": bool(in_dd_brake),
        "current_rolling_dd_pct": cur_rolling_dd_pct,
        "last_stop_exit": last_stop_exit,
        "last_dd_brake_exit": last_dd_brake_evt,
        "reference_levels": ref_levels,
    }

    last_sched_iso = idx[last_sched_idx].strftime("%Y-%m-%d")
    bdays_since = n - 1 - last_sched_idx
    bdays_until = max(1, base_interval - bdays_since)
    next_sched_iso = _next_business_day_offset(as_of_date, bdays_until)

    # Bottom-up 21d forward portfolio cone (EWMA-126 realized asset covariance, neutral T-bill drift)
    cone_horizon = 21
    eq_0 = float(eq_hist[last_i])
    ref_peak_now = max(float(np.max(eq_hist[max(0, last_i - dd_window) : last_i + 1])), 1e-12)
    dd_stop_eq = round(ref_peak_now * (1.0 - dd_budget * dd_stop_frac), 4)
    dd_rel_eq = round(ref_peak_now * (1.0 - dd_budget * dd_release_frac), 4)

    cov_d = ew_vals[last_i]
    if not np.all(np.isfinite(cov_d)):
        cov_d = cov_np[last_i] / 252.0
    r_cash_d = float(cash_r[last_i])
    port_var_d = max(float(cur_w @ cov_d @ cur_w), 0.0)
    ann_vol_pct = round(math.sqrt(port_var_d * 252.0) * 100.0, 2)
    mu_d = r_cash_d - max(gross_lev - 1.0, 0.0) * d_spread
    drift_ann_pct = round(mu_d * 252.0 * 100.0, 2)

    if gross_lev >= 0.05:
        cone_basis = "active_weights"
        cone_basis_label = f"Active: {active_asset}"
    elif in_dd_brake:
        cone_basis = "cash_dd_brake"
        cone_basis_label = "Cash (DD Brake active)"
    elif int(np.max(stop_cd)) > 0:
        cone_basis = "cash_cooldown"
        cone_basis_label = f"Cash (Stop cooldown {int(np.max(stop_cd))}d)"
    else:
        cone_basis = "cash_neutral"
        cone_basis_label = "Cash (No signal > +0.08)"

    unbraked_w: np.ndarray | None = None
    unbraked_label: str | None = None
    unbraked_ann_vol_pct: float | None = None
    unbraked_weights_pct: dict[str, float] | None = None
    unbraked_var_d = 0.0
    unbraked_mu_d = r_cash_d
    if gross_lev < 0.05 and (in_dd_brake or int(np.max(stop_cd)) > 0):
        saved_cd = stop_cd.copy()
        stop_cd = np.zeros(nc, dtype=int)
        w_raw_u, _, _ = _desired(last_i)
        stop_cd = saved_cd
        w_u = np.clip(w_raw_u * pe_m_np[last_i], 0.0, max_gross)
        for j in range(n_core, nc):
            w_u[j] = min(w_u[j], extra_cap)
        tot_u = float(np.sum(w_u))
        if tot_u > max_gross:
            w_u *= max_gross / tot_u
        if tot_u >= 0.05:
            unbraked_w = w_u
            unbraked_var_d = max(float(w_u @ cov_d @ w_u), 0.0)
            unbraked_mu_d = r_cash_d - max(float(np.sum(w_u)) - 1.0, 0.0) * d_spread
            unbraked_ann_vol_pct = round(math.sqrt(unbraked_var_d * 252.0) * 100.0, 2)
            unbraked_weights_pct = {cols[j]: round(float(w_u[j]) * 100.0, 1) for j in range(nc)}
            unbraked_weights_pct["Cash"] = round((1.0 - float(np.sum(w_u))) * 100.0, 1)
            unbraked_label = _fmt_held(w_u)

    cone_points: list[dict[str, Any]] = [
        {
            "day": as_of_date,
            "median": round(eq_0, 4),
            "lower_1s": round(eq_0, 4),
            "upper_1s": round(eq_0, 4),
            "lower_2s": round(eq_0, 4),
            "upper_2s": round(eq_0, 4),
            "unbraked_lower_1s": round(eq_0, 4) if unbraked_w is not None else None,
            "unbraked_upper_1s": round(eq_0, 4) if unbraked_w is not None else None,
        }
    ]
    for k in range(1, cone_horizon + 1):
        dt_k = _next_business_day_offset(as_of_date, k)
        med_k = eq_0 * math.exp(mu_d * k)
        sig_k = math.sqrt(port_var_d * k)
        pt: dict[str, Any] = {
            "day": dt_k,
            "median": round(med_k, 4),
            "lower_1s": round(eq_0 * math.exp(mu_d * k - sig_k), 4),
            "upper_1s": round(eq_0 * math.exp(mu_d * k + sig_k), 4),
            "lower_2s": round(eq_0 * math.exp(mu_d * k - 2.0 * sig_k), 4),
            "upper_2s": round(eq_0 * math.exp(mu_d * k + 2.0 * sig_k), 4),
            "unbraked_lower_1s": None,
            "unbraked_upper_1s": None,
        }
        if unbraked_w is not None:
            sig_uk = math.sqrt(unbraked_var_d * k)
            pt["unbraked_lower_1s"] = round(eq_0 * math.exp(unbraked_mu_d * k - sig_uk), 4)
            pt["unbraked_upper_1s"] = round(eq_0 * math.exp(unbraked_mu_d * k + sig_uk), 4)
        cone_points.append(pt)

    forward_cone = {
        "horizon_days": cone_horizon,
        "as_of_date": as_of_date,
        "basis": cone_basis,
        "basis_label": cone_basis_label,
        "ann_vol_pct": ann_vol_pct,
        "daily_drift_ann_pct": drift_ann_pct,
        "unbraked_label": unbraked_label,
        "unbraked_ann_vol_pct": unbraked_ann_vol_pct,
        "unbraked_weights_pct": unbraked_weights_pct,
        "dd_brake_stop_equity": dd_stop_eq,
        "dd_brake_release_equity": dd_rel_eq,
        "points": cone_points,
    }

    rf_ser = cash_ret.reindex(idx).fillna(0.0)
    spy_r = ret_df["SPY"].reindex(idx).fillna(0.0)
    m_08_26 = _compute_metrics_dict(eq_ser, rf_ser, ann_turn, bench_ret=spy_r, weights_mat=weights)
    m_rsp = _compute_metrics_dict(rsp_bh, rf_ser, 0.0, bench_ret=spy_r)
    m_spy = _compute_metrics_dict(spy_bh, rf_ser, 0.0, bench_ret=spy_r)
    m_6040 = _compute_metrics_dict(b6040, rf_ser, 0.0, bench_ret=spy_r)
    m_ew3 = _compute_metrics_dict(ew3, rf_ser, 0.0, bench_ret=spy_r)
    m_s10 = _compute_metrics_dict(eq_s10, rf_ser, turn_s10, bench_ret=spy_r, weights_mat=w_s10_np)
    m_ns = _compute_metrics_dict(eq_ns, rf_ser, turn_ns, bench_ret=spy_r, weights_mat=w_ns_np)
    benchmarks = {
        "stage10_single": m_s10,
        "monthly_no_stop": m_ns,
        "rsp_bh": m_rsp,
        "spy_bh": m_spy,
        "b60_40": m_6040,
        "ew_3": m_ew3,
        "60_40": m_6040,
        "ew3_bh": m_ew3,
    }
    drift_monitor = _compute_drift_monitor(
        idx=idx,
        grid=grid,
        as_of_dt=as_of_dt,
        sc_s=sc_s,
        dsv_all=dsv_all,
        rets_all=rets_all,
        cash_ret=cash_ret,
        feats=feats,
        eq_ser=eq_ser,
        eq_s10=eq_s10,
        eq_ew3=ew3,
        stop_exits=stop_exits,
    )

    overview = dict(existing_overview)
    overview.update({
        "model_name": existing_overview.get(
            "model_name",
            "RSP + PE_50 Macro Model Portfolio (Stage 13 Gated Top-2 + DSV Floor)",
        ),
        "universe": existing_overview.get("universe", ["RSP", "GLD", "TLT", "XLE", "Cash"]),
        "rebalance_rule": existing_overview.get(
            "rebalance_rule",
            "Monthly (21d) + Gated Top-2 (126d corr ≤ 0.10 & not CPI>3%↑) + 0.75× DSV floor + -10% trail stop (10d cd) + DD brake (-12.76% / -8.70%) + XLE fallback (≤1.5×)",
        ),
        "execution_assumptions": existing_overview.get(
            "execution_assumptions",
            "Strict lag=1d, 5 bps one-way ETF cost, 100 bps/yr margin borrow spread over 3M T-bill rate (DTB3), max 2.0x gross / 1.5x XLE fallback",
        ),
        "benchmarks_2008_2026": benchmarks,
        "stage8_event_study": existing_overview.get("stage8_event_study", []),
        "drift_monitor": drift_monitor,
        "as_of_date": as_of_date,
        "valid_from_date": _next_business_day_offset(as_of_date, 1),
        "last_scheduled_rebalance": last_sched_iso,
        "next_scheduled_rebalance": next_sched_iso,
        "current_weights_pct": weights_pct,
        "current_gross_leverage": round(gross_lev, 3),
        "current_borrowed_pct": round(max(gross_lev - 1.0, 0.0) * 100.0, 1),
        "current_rolling_dd_pct": cur_rolling_dd_pct,
        "current_regime_label": (
            "DD Brake Active (Cash)" if in_dd_brake
            else (f"Stop Cooldown ({int(np.max(stop_cd))}d)" if int(np.max(stop_cd)) > 0
                  else f"{gate_mode_now} ({active_asset or 'Cash'})")
        ),
        "last_event": events_clean[-1] if events_clean else None,
        "asset_diagnostics": asset_diagnostics,
        "allocation_gate": allocation_gate,
        "metrics_2008_2026": m_08_26,
        "metrics_2015_2026": _compute_metrics_dict(eq_ser.loc["2015-01-02":], rf_ser, ann_turn),
        "metrics_2008_2016": _compute_metrics_dict(eq_ser.loc["2008-01-02":"2016-12-31"], rf_ser, ann_turn),
        "metrics_2017_2026": _compute_metrics_dict(eq_ser.loc["2017-01-01":], rf_ser, ann_turn),
        "total_rebalance_events": len(events_clean),
        "stop_loss_events_count": len(stop_exits),
        "dd_brake_events_count": sum(1 for e in events_clean if e["category"] == "dd_brake"),
        "active_trailing_stops": active_trailing_stops,
        "stop_exits": stop_exits,
        "forward_cone": forward_cone,
    })

    now_iso = datetime.now(UTC).isoformat()
    with get_conn(db_path) as conn:
        conn.execute("DELETE FROM model_portfolio_history")
        conn.execute("DELETE FROM model_portfolio_events")
        conn.executemany(
            "INSERT INTO model_portfolio_history (day, equity, drawdown_pct, row_json) VALUES (?, ?, ?, ?)",
            hist_rows,
        )
        conn.executemany(
            "INSERT INTO model_portfolio_events (event_date, category, event_json) VALUES (?, ?, ?)",
            evt_rows,
        )
        conn.execute(
            """
            INSERT OR REPLACE INTO model_portfolio_state
                (id, model_version, weights_trained_at, as_of_date, last_updated_at, last_error, overview_json)
            VALUES (1, ?, ?, ?, ?, NULL, ?)
            """,
            (
                weights_pack["meta"]["model_version"],
                weights_pack["meta"].get("trained_as_of_date"),
                as_of_date,
                now_iso,
                json.dumps(overview),
            ),
        )
    clear_model_portfolio_cache()
    return as_of_date


def _record_sync_log(
    db_path: Path,
    *,
    started_at: str,
    trigger: str,
    status: str,
    duration_ms: int,
    as_of_date: str | None = None,
    fetched_points: int = 0,
    new_predictions: int = 0,
    missing_features: list[str] | None = None,
    failed_feeds: list[str] | None = None,
    error_message: str | None = None,
    traceback_text: str | None = None,
) -> None:
    missing = missing_features or []
    failed = failed_feeds or []
    finished_at = datetime.now(UTC).isoformat()
    try:
        with get_conn(db_path) as conn:
            conn.execute(
                """
                INSERT INTO model_portfolio_sync_logs (
                    started_at, finished_at, trigger, status, duration_ms,
                    as_of_date, fetched_points, new_predictions,
                    missing_features_count, missing_features_json,
                    failed_feeds_json, error_message, traceback
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    started_at,
                    finished_at,
                    trigger,
                    status,
                    duration_ms,
                    as_of_date,
                    fetched_points,
                    new_predictions,
                    len(missing),
                    json.dumps(missing[:60]),
                    json.dumps(failed[:60]),
                    error_message,
                    traceback_text,
                ),
            )
            conn.execute(
                "DELETE FROM model_portfolio_sync_logs WHERE id NOT IN "
                "(SELECT id FROM model_portfolio_sync_logs ORDER BY id DESC LIMIT 100)"
            )
            if error_message:
                conn.execute(
                    "UPDATE model_portfolio_state SET last_error = ? WHERE id = 1",
                    (error_message,),
                )
    except Exception as log_exc:  # noqa: BLE001
        logger.warning("Failed to persist model portfolio sync log: %s", log_exc)


def _seed_defaults_if_empty(db_path: Path, *, force: bool = False) -> None:
    """Seed `model_portfolio_feeds` and expanding-OOS predictions from committed compact assets."""
    now_iso = datetime.now(UTC).isoformat()
    with get_conn(db_path) as conn:
        feed_cnt = int(conn.execute("SELECT COUNT(*) FROM model_portfolio_feeds").fetchone()[0])
        if force or feed_cnt == 0:
            conn.executemany(
                """
                INSERT OR IGNORE INTO model_portfolio_feeds
                    (source_id, label, group_name, last_date, max_age_days, live_db_symbol, updated_at)
                VALUES (?, ?, ?, '1995-01-01', ?, ?, ?)
                """,
                [(sid, lbl, grp, mad, lsym, now_iso) for sid, lbl, grp, mad, lsym in DEFAULT_FEED_CATALOG],
            )
        pred_cnt = int(conn.execute("SELECT COUNT(*) FROM model_portfolio_daily_preds").fetchone()[0])
        if (force or pred_cnt == 0) and OOS_PREDS_SEED_PATH.exists():
            with gzip.open(OOS_PREDS_SEED_PATH, "rt", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                rows = []
                for r in reader:
                    def _pf(v: str) -> float | None:
                        try:
                            f = float(v)
                            return f if math.isfinite(f) else None
                        except (TypeError, ValueError):
                            return None

                    rows.append((
                        r["day"],
                        _pf(r["spy_score"]),
                        _pf(r["gld_score"]),
                        _pf(r["tlt_score"]),
                        _pf(r["xle_score"]),
                        _pf(r["spy_dsv"]),
                        _pf(r["gld_dsv"]),
                        _pf(r["tlt_dsv"]),
                        r["weights_version"],
                        "oos_history",
                        now_iso,
                    ))
            if rows:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO model_portfolio_daily_preds
                        (day, spy_score, gld_score, tlt_score, xle_score, spy_dsv, gld_dsv, tlt_dsv, weights_version, source, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
                logger.info("Seeded %d expanding-OOS predictions from %s", len(rows), OOS_PREDS_SEED_PATH.name)


def _sync_model_portfolio_daily_sync(
    db_path: Path,
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    *,
    fetch_feeds: bool = True,
    force_bootstrap: bool = False,
    trigger: str = "scheduled",
) -> dict[str, Any]:
    t0 = time.monotonic()
    started_at = datetime.now(UTC).isoformat()
    fetched_pts = 0
    new_preds = 0
    failed_feeds: list[str] = []
    missing_features: list[str] = []
    as_of_date: str | None = None
    try:
        weights_pack = load_model_weights(weights_path)
        meta = weights_pack["meta"]
        _seed_defaults_if_empty(db_path, force=force_bootstrap)

        with get_conn(db_path) as conn:
            raw_cnt = int(conn.execute("SELECT COUNT(*) FROM model_portfolio_raw_series").fetchone()[0])
        need_full = force_bootstrap or raw_cnt < 50000
        if fetch_feeds:
            fetched_pts, failed_feeds = refresh_raw_feeds_in_db(db_path, full_history=need_full)

        # Update DB-derived feed last_date metadata cleanly
        now_iso = datetime.now(UTC).isoformat()
        with get_conn(db_path) as conn:
            for fid, tbl, col in [
                ("db_sp500_flow", "sp500_daily_bars", "bar_date"),
                ("db_vx_futures", "vx_futures_bars", "trade_date"),
            ]:
                row = conn.execute(f"SELECT MAX({col}) AS max_d FROM {tbl}").fetchone()
                if row and row["max_d"]:
                    conn.execute(
                        "UPDATE model_portfolio_feeds SET last_date = ?, updated_at = ? WHERE source_id = ?",
                        (str(row["max_d"])[:10], now_iso, fid),
                    )
        if KALMAN_OOS_HIST_PATH.exists():
            try:
                kf_tail = pd.read_csv(KALMAN_OOS_HIST_PATH, usecols=[0]).iloc[-1, 0]
                with get_conn(db_path) as conn:
                    conn.execute(
                        "UPDATE model_portfolio_feeds SET last_date = ?, updated_at = ? WHERE source_id = 'db_kalman_multi'",
                        (str(kf_tail)[:10], now_iso),
                    )
            except Exception as exc:  # noqa: BLE001
                logger.debug("Could not read Kalman OOS tail date: %s", exc)

        raw_map = _load_raw_series_map(db_path)
        grid, feats, px_df, ret_df, cash_ret, _ = _build_live_feature_frame(
            db_path, raw_map, meta
        )
        all_needed = sorted(
            set(
                meta["full_cols"]
                + meta["ns_cols"]
                + meta["router_cols"]
                + meta["risk_cols"]
                + meta["xle_cols"]
            )
        )
        last_row = feats.iloc[-1]
        missing_features = [c for c in all_needed if not np.isfinite(last_row.get(c, np.nan))]
        new_preds = _infer_and_store_new_days(db_path, grid, feats, ret_df, cash_ret, weights_pack)
        as_of_date = _recompute_portfolio_and_persist(
            db_path, grid, feats, px_df, ret_df, cash_ret, weights_pack
        )
        status = "partial" if (failed_feeds or missing_features) else "ok"
        duration_ms = int((time.monotonic() - t0) * 1000)
        _record_sync_log(
            db_path,
            started_at=started_at,
            trigger=trigger,
            status=status,
            duration_ms=duration_ms,
            as_of_date=as_of_date,
            fetched_points=fetched_pts,
            new_predictions=new_preds,
            missing_features=missing_features,
            failed_feeds=failed_feeds,
        )
        return {
            "status": status,
            "as_of_date": as_of_date,
            "fetched_points": fetched_pts,
            "new_predictions": new_preds,
            "failed_feeds": failed_feeds,
            "missing_features_count": len(missing_features),
            "duration_ms": duration_ms,
        }
    except Exception as exc:
        duration_ms = int((time.monotonic() - t0) * 1000)
        tb_str = tb_mod.format_exc()[-4000:]
        logger.exception("Model portfolio daily sync failed (%s)", trigger)
        _record_sync_log(
            db_path,
            started_at=started_at,
            trigger=trigger,
            status="error",
            duration_ms=duration_ms,
            as_of_date=as_of_date,
            fetched_points=fetched_pts,
            new_predictions=new_preds,
            missing_features=missing_features,
            failed_feeds=failed_feeds,
            error_message=str(exc)[:1000],
            traceback_text=tb_str,
        )
        raise


async def sync_model_portfolio_daily(
    settings: Settings,
    *,
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    fetch_feeds: bool = True,
    force_bootstrap: bool = False,
    trigger: str = "scheduled",
) -> dict[str, Any]:
    """Async entrypoint offloading SQLite + NumPy + yfinance work to a worker thread."""
    return await asyncio.to_thread(
        _sync_model_portfolio_daily_sync,
        settings.resolved_db_path,
        weights_path,
        fetch_feeds=fetch_feeds,
        force_bootstrap=force_bootstrap,
        trigger=trigger,
    )


def main() -> int:
    from app.config import get_settings
    from app.db import init_db

    parser = argparse.ArgumentParser(description="Daily pure-NumPy Model Portfolio updater / bootstrap CLI")
    parser.add_argument("--bootstrap", action="store_true", help="Force full seed & history download into SQLite")
    parser.add_argument("--no-fetch", action="store_true", help="Skip remote feed downloads (use cached SQLite series)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    init_db(settings.resolved_db_path)
    result = _sync_model_portfolio_daily_sync(
        settings.resolved_db_path,
        fetch_feeds=not args.no_fetch,
        force_bootstrap=args.bootstrap,
        trigger="cli_bootstrap" if args.bootstrap else "cli_sync",
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
