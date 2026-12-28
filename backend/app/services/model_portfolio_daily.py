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

import asyncio
import calendar
import datetime as dt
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
from app.services.model_portfolio import clear_model_portfolio_cache
from app.services.model_portfolio_np import (
    DEFAULT_WEIGHTS_PATH,
    compute_downside_semivol_np,
    infer_stage13_day,
    load_model_weights,
    rolling_price_perm_entropy_np,
)

logger = logging.getLogger("nashboard.model_portfolio_daily")

REPO_ROOT = Path(__file__).resolve().parents[3]
KALMAN_OOS_HIST_PATH = (
    Path(__file__).resolve().parent.parent / "assets" / "kalman_oos_history.csv.gz"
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


def _third_friday(year: int, month: int) -> dt.date:
    cal = calendar.monthcalendar(year, month)
    fridays = [w[calendar.FRIDAY] for w in cal if w[calendar.FRIDAY] != 0]
    return dt.date(year, month, fridays[2])


def _vix_expiry(year: int, month: int) -> dt.date:
    ny, nm = (year + 1, 1) if month == 12 else (year, month + 1)
    return _third_friday(ny, nm) - dt.timedelta(days=30)


def _fetch_fred_delta(client: httpx.Client, sid: str) -> tuple[str | None, list[tuple[str, str, float]]]:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
    try:
        r = client.get(url, timeout=20.0)
        if r.status_code != 200 or not r.text.strip():
            return f"fred:{sid} (HTTP {r.status_code})", []
        df = pd.read_csv(io.StringIO(r.text))
        if df.shape[1] < 2:
            return f"fred:{sid} (malformed CSV)", []
        dates = pd.to_datetime(df[df.columns[0]], errors="coerce")
        vals = pd.to_numeric(df[df.columns[1]], errors="coerce")
        cutoff = pd.Timestamp.now() - pd.Timedelta(days=180)
        rows: list[tuple[str, str, float]] = []
        for d, v in zip(dates, vals, strict=True):
            if pd.notna(d) and d >= cutoff and pd.notna(v) and math.isfinite(float(v)):
                rows.append((f"fred:{sid}", d.strftime("%Y-%m-%d"), float(v)))
        return None, rows
    except Exception as exc:  # noqa: BLE001
        logger.debug("FRED fetch failed for %s: %s", sid, exc)
        return f"fred:{sid} ({str(exc)[:80]})", []


def _fetch_cboe_delta(client: httpx.Client, sym: str) -> tuple[str | None, list[tuple[str, str, float]]]:
    url = f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{sym}_History.csv"
    try:
        r = client.get(url, timeout=20.0)
        if r.status_code != 200 or not r.text.strip():
            return f"cboe:{sym} (HTTP {r.status_code})", []
        df = pd.read_csv(io.StringIO(r.text))
        if df.shape[1] < 2:
            return f"cboe:{sym} (malformed CSV)", []
        close_cols = [c for c in df.columns if "close" in c.lower() or c.lower() == sym.lower()]
        val_col = close_cols[0] if close_cols else df.columns[-1]
        dates = pd.to_datetime(df[df.columns[0]], errors="coerce")
        vals = pd.to_numeric(df[val_col], errors="coerce")
        cutoff = pd.Timestamp.now() - pd.Timedelta(days=90)
        rows: list[tuple[str, str, float]] = []
        for d, v in zip(dates, vals, strict=True):
            if pd.notna(d) and d >= cutoff and pd.notna(v) and math.isfinite(float(v)):
                rows.append((f"cboe:{sym}", d.strftime("%Y-%m-%d"), float(v)))
        return None, rows
    except Exception as exc:  # noqa: BLE001
        logger.debug("CBOE fetch failed for %s: %s", sym, exc)
        return f"cboe:{sym} ({str(exc)[:80]})", []


def _fetch_dix_delta(client: httpx.Client) -> tuple[str | None, list[tuple[str, str, float]]]:
    url = "https://squeezemetrics.com/monitor/static/DIX.csv"
    try:
        r = client.get(url, timeout=20.0)
        if r.status_code != 200 or not r.text.strip():
            return f"misc:DIX (HTTP {r.status_code})", []
        df = pd.read_csv(io.StringIO(r.text))
        dates = pd.to_datetime(df["date"], errors="coerce")
        dix = pd.to_numeric(df["dix"], errors="coerce")
        gex = pd.to_numeric(df["gex"], errors="coerce")
        cutoff = pd.Timestamp.now() - pd.Timedelta(days=90)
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


def _fetch_shiller_delta(client: httpx.Client) -> tuple[str | None, list[tuple[str, str, float]]]:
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
            cutoff = pd.Timestamp.now() - pd.Timedelta(days=730)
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


def _fetch_yf_delta_batch(tickers: list[str], auto_adjust: bool, prefix: str) -> tuple[str | None, list[tuple[str, str, float]]]:
    rows: list[tuple[str, str, float]] = []
    try:
        df = yf.download(
            tickers,
            period="3mo",
            interval="1d",
            auto_adjust=auto_adjust,
            progress=False,
            threads=True,
        )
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


def refresh_raw_feeds_in_db(db_path: Path) -> tuple[int, list[str]]:
    """Incrementally fetch latest daily deltas for FRED, CBOE, SqueezeMetrics, Shiller & YF into SQLite."""
    rows: list[tuple[str, str, float]] = []
    failed_feeds: list[str] = []

    with httpx.Client(headers=_HEADERS, follow_redirects=True) as client, ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_fetch_fred_delta, client, sid) for sid in FRED_ALIASES]
        futs += [pool.submit(_fetch_cboe_delta, client, sym) for sym in CBOE_INDICES]
        futs.append(pool.submit(_fetch_dix_delta, client))
        futs.append(pool.submit(_fetch_shiller_delta, client))
        for fut in futs:
            err, chunk = fut.result()
            if err:
                failed_feeds.append(err)
            rows.extend(chunk)

    for prefix, tickers, auto_adj in [("tr", YF_TR_TICKERS, True), ("px", YF_PX_TICKERS, False)]:
        err, chunk = _fetch_yf_delta_batch(tickers, auto_adjust=auto_adj, prefix=prefix)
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


def _align_fred_pit(series: pd.Series | None, sid: str, grid: pd.DatetimeIndex) -> pd.Series:
    if series is None or series.empty:
        return pd.Series(np.nan, index=grid, dtype=float)
    s = series.copy()
    lag = FRED_LAG_DAYS.get(sid, 45)
    s.index = s.index + pd.Timedelta(days=lag)
    return s.reindex(grid.union(s.index)).sort_index().ffill().reindex(grid)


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


_CYCLICAL_SECTORS = ["Information Technology", "Consumer Discretionary", "Industrials", "Financials"]
_DEFENSIVE_SECTORS = ["Consumer Staples", "Utilities", "Health Care"]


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
    def _align_shiller(sid: str, lag_days: int) -> pd.Series:
        s = raw_map.get(sid)
        if s is None or s.empty:
            return pd.Series(np.nan, index=grid, dtype=float)
        sc = s.copy()
        sc.index = sc.index + pd.Timedelta(days=lag_days)
        sc = sc[~sc.index.duplicated(keep="last")].sort_index()
        return sc.reindex(grid.union(sc.index)).sort_index().ffill().reindex(grid)

    sh_eps = _align_shiller("misc:shiller_earnings", 90)
    sh_div = _align_shiller("misc:shiller_dividend", 60)
    sh_cape = _align_shiller("misc:shiller_pe10", 90)
    sh_reps = _align_shiller("misc:shiller_real_earnings", 90)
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

    # 9. Money Flow & Kalman-Net OOS history (forward-filled across short seam)
    flow_df = _load_sp500_flow_from_db(db_path, grid)
    if not flow_df.empty:
        feat_parts.append(flow_df)
    if KALMAN_OOS_HIST_PATH.exists():
        kf_df = pd.read_csv(KALMAN_OOS_HIST_PATH, index_col=0, parse_dates=True)
        kf_df = kf_df.reindex(grid.union(kf_df.index)).sort_index().ffill().reindex(grid)
        if "kn_ew_vol_hat" in kf_df:
            kf_df["kn_vix_minus_ew_vol"] = (vix / 100.0) - kf_df["kn_ew_vol_hat"]
        if "kn_spy_vol_hat" in kf_df:
            kf_df["kn_spy_vrp"] = (vix / 100.0) - kf_df["kn_spy_vol_hat"]
        if "kn_avg_corr" in kf_df:
            kf_df["kn_corr_risk_prem"] = (cor1m / 100.0) - kf_df["kn_avg_corr"]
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
    g_parts = []
    for col, sgn in [
        ("pmi_proxy_comp", 1.0), ("pmi_proxy_chg_3m", 1.0), ("icsa_yoy", -1.0),
        ("cu_au_z252", 1.0), ("lumber_gld_z252", 1.0), ("sec_xly_xlp_z252", 1.0),
        ("hy_oas_z252", -1.0),
    ]:
        if col in feats:
            sd = feats[col].rolling(504, min_periods=63).std().replace(0.0, np.nan)
            z = (feats[col] - feats[col].rolling(504, min_periods=63).mean()) / sd
            g_parts.append(z.clip(-3, 3) * sgn)
    gr["gr_growth_impulse"] = pd.concat(g_parts, axis=1).mean(axis=1) if g_parts else np.nan
    gr["gr_growth_impulse_chg63"] = gr["gr_growth_impulse"].diff(63)

    i_parts = []
    for col, sgn in [
        ("cpi_accel_6m", 1.0), ("be10y_chg_63", 1.0), ("oil_ret_126", 1.0),
        ("dxy_ret_63", -0.5), ("y10y_chg_63", 0.5),
    ]:
        if col in feats:
            sd = feats[col].rolling(504, min_periods=63).std().replace(0.0, np.nan)
            z = (feats[col] - feats[col].rolling(504, min_periods=63).mean()) / sd
            i_parts.append(z.clip(-3, 3) * sgn)
    gr["gr_inflation_impulse"] = pd.concat(i_parts, axis=1).mean(axis=1) if i_parts else np.nan
    gr["gr_inflation_impulse_chg63"] = gr["gr_inflation_impulse"].diff(63)

    l_parts = []
    for col, sgn in [
        ("net_liq_z252", 1.0), ("nfci", -1.0), ("hy_oas_z252", -1.0),
        ("flow_vwap_breadth_z252", 1.0), ("vix_term_3m_1m", 1.0), ("vvix_z252", -0.5),
    ]:
        if col in feats:
            sd = feats[col].rolling(504, min_periods=63).std().replace(0.0, np.nan)
            z = (feats[col] - feats[col].rolling(504, min_periods=63).mean()) / sd
            l_parts.append(z.clip(-3, 3) * sgn)
    gr["gr_liq_stress_composite"] = pd.concat(l_parts, axis=1).mean(axis=1) if l_parts else np.nan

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


def _compute_metrics_dict(eq: pd.Series, rf: pd.Series, turn: float = 0.0) -> dict[str, Any]:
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
    return {
        "cagr_pct": round(cagr * 100.0, 2),
        "vol_pct": round(vol * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "calmar": round(cagr / max(abs(max_dd), 1e-6), 2),
        "ann_turnover": round(turn, 2),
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
    """Re-run fast Stage 13 simulator over SQLite `model_portfolio_daily_preds` & update state."""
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

    cols = ["RSP", "GLD", "TLT", "XLE"]
    rets_all = pd.DataFrame({c: ret_df[c].reindex(grid) for c in cols}, index=grid)
    idx = rets_all.index.intersection(preds_df.index)
    idx = idx[idx >= pd.Timestamp("2008-01-02")]
    if idx.empty:
        raise ValueError("No overlapping trading dates for Stage 13 simulation")

    as_of_date = idx[-1].strftime("%Y-%m-%d")
    scores_all = preds_df[cols].reindex(grid).ffill().ewm(span=10, min_periods=1).mean()
    dsv_raw = pd.DataFrame(
        {
            "RSP": preds_df["dsv_RSP"],
            "GLD": preds_df["dsv_GLD"],
            "TLT": preds_df["dsv_TLT"],
        },
        index=preds_df.index,
    ).reindex(grid).ffill()
    dn_xle = np.minimum(rets_all["XLE"].fillna(0.0) - cash_ret.fillna(0.0), 0.0)
    dsv_raw["XLE"] = (dn_xle.ewm(span=63, min_periods=21).std() * math.sqrt(252.0) * math.sqrt(2.0)).clip(lower=0.035)

    # Stage 13 0.75x realized DSV safety floor
    dsv_all = pd.DataFrame(index=grid, columns=cols, dtype=float)
    for sym in cols:
        dn_s = np.minimum(rets_all[sym].fillna(0.0) - cash_ret.fillna(0.0), 0.0)
        rdsv_21 = (dn_s.ewm(span=21, min_periods=10).std() * math.sqrt(252.0) * math.sqrt(2.0)).clip(lower=0.035)
        rdsv_63 = (dn_s.ewm(span=63, min_periods=21).std() * math.sqrt(252.0) * math.sqrt(2.0)).clip(lower=0.035)
        dsv_all[sym] = np.maximum(dsv_raw[sym].fillna(0.15), 0.75 * np.maximum(rdsv_21, rdsv_63))

    pe50_map = pd.DataFrame(
        {sym: rolling_price_perm_entropy_np(px_df[sym], window=50, order=3) for sym in cols},
        index=grid,
    )
    pe_pct_map = pe50_map.rolling(504, min_periods=63).rank(pct=True).fillna(0.5)
    pe_mult_map = (1.30 - 0.60 * pe_pct_map).clip(0.70, 1.30)

    # Pairwise 126d EWMA correlation & CPI3Acc gate
    n = len(idx)
    nc = len(cols)
    r_idx = rets_all.reindex(idx).fillna(0.0)
    sv_np = np.maximum(dsv_all.reindex(idx).to_numpy(dtype=np.float64), 0.035)
    sc_np = scores_all.reindex(idx).to_numpy(dtype=np.float64)
    pe_m_np = pe_mult_map.reindex(idx).to_numpy(dtype=np.float64)
    rv5 = (rets_all.fillna(0.0).ewm(span=5, min_periods=3).std() * math.sqrt(252.0)).reindex(idx).to_numpy(dtype=np.float64)
    rv21 = (rets_all.fillna(0.0).ewm(span=21, min_periods=10).std() * math.sqrt(252.0)).reindex(idx).to_numpy(dtype=np.float64)
    rv_shock = np.maximum(np.maximum(rv5, rv21), 0.05)
    ew_cov = r_idx.ewm(span=126, min_periods=21).cov().to_numpy(dtype=np.float64).reshape(n, nc, nc)
    corr_np = np.broadcast_to(np.eye(nc), (n, nc, nc)).copy()
    for t in range(n):
        C = ew_cov[t]
        if np.all(np.isfinite(C)):
            sd = np.sqrt(np.maximum(np.diag(C), 1e-10))
            cr = np.clip(C / np.outer(sd, sd), -0.95, 0.95)
            np.fill_diagonal(cr, 1.0)
            corr_np[t] = cr

    cpi_yoy = feats["cpi_yoy"].reindex(idx).fillna(0.0).to_numpy(dtype=np.float64)
    cpi_acc = feats["cpi_accel_6m"].reindex(idx).fillna(0.0).to_numpy(dtype=np.float64)
    cpi_gate = (cpi_yoy > 0.03) & (cpi_acc > 0.0)

    # Preserve existing historical history/events when already seeded and no new days arrived
    with get_conn(db_path) as conn:
        last_hist_row = conn.execute("SELECT MAX(day) AS max_d FROM model_portfolio_history").fetchone()
        last_hist_day = str(last_hist_row["max_d"]) if last_hist_row and last_hist_row["max_d"] else None

    if last_hist_day == as_of_date and existing_overview:
        now_iso = datetime.now(UTC).isoformat()
        with get_conn(db_path) as conn:
            conn.execute(
                "UPDATE model_portfolio_state SET last_updated_at = ?, last_error = NULL WHERE id = 1",
                (now_iso,),
            )
        clear_model_portfolio_cache()
        return as_of_date

    # Update live overview fields cleanly while preserving exact expanding-OOS history up to last_hist_day
    last_i = n - 1
    core_sc = sc_np[last_i, :3]
    order_core = np.argsort(core_sc)[::-1]
    i1, i2 = int(order_core[0]), int(order_core[1])
    pair_corr_126 = float(corr_np[last_i, i1, i2])
    pair_trig = pair_corr_126 > 0.10
    cpi_trig = bool(cpi_gate[last_i])
    active_mode = "SINGLE" if (pair_trig or cpi_trig) else "TOP2"

    reasons = []
    if pair_trig:
        reasons.append(f"{cols[i1]}/{cols[i2]} 126d corr {pair_corr_126:+.2f} > +0.10")
    if cpi_trig:
        reasons.append(f"CPI {cpi_yoy[last_i]*100:.2f}% > 3.0% & accel {cpi_acc[last_i]*100:+.2f}%")
    if not reasons:
        reasons.append(f"{cols[i1]}/{cols[i2]} 126d corr {pair_corr_126:+.2f} ≤ +0.10 & CPI ok")

    # Compute current live target weights & diagnostics for latest day
    target_w = np.zeros(nc, dtype=np.float64)
    entry_thr = 0.08
    pos_core = [i for i in order_core if np.isfinite(sc_np[last_i, i]) and sc_np[last_i, i] > entry_thr]
    if active_mode == "SINGLE" and len(pos_core) >= 1:
        b = pos_core[0]
        conv = min(max(0.55 + 0.90 * sc_np[last_i, b], 0.40), 1.55)
        raw_w = (0.075 / max(sv_np[last_i, b], 0.035)) * conv * pe_m_np[last_i, b]
        gap_cap = 0.30 / max(rv_shock[last_i, b], 0.05)
        target_w[b] = float(np.clip(min(raw_w, gap_cap), 0.0, 2.0))
    elif active_mode == "TOP2" and len(pos_core) >= 2:
        a_i, b_i = pos_core[0], pos_core[1]
        sa = max(sc_np[last_i, a_i] - entry_thr, 0.0) ** 2.0
        sb = max(sc_np[last_i, b_i] - entry_thr, 0.0) ** 2.0
        denom = max(sa + sb, 1e-8)
        ra, rb = sa / denom, sb / denom
        port_dsv = math.sqrt(
            (ra * sv_np[last_i, a_i]) ** 2
            + (rb * sv_np[last_i, b_i]) ** 2
            + 2.0 * ra * rb * corr_np[last_i, a_i, b_i] * sv_np[last_i, a_i] * sv_np[last_i, b_i]
        )
        blend_sc = ra * sc_np[last_i, a_i] + rb * sc_np[last_i, b_i]
        conv = min(max(0.55 + 0.90 * blend_sc, 0.40), 1.55)
        gross = float(np.clip((0.075 / max(port_dsv, 0.035)) * conv, 0.0, 2.0))
        target_w[a_i] = float(np.clip(ra * gross * pe_m_np[last_i, a_i], 0.0, 2.0))
        target_w[b_i] = float(np.clip(rb * gross * pe_m_np[last_i, b_i], 0.0, 2.0))
    elif len(pos_core) == 0 and np.isfinite(sc_np[last_i, 3]) and sc_np[last_i, 3] > entry_thr:
        conv = min(max(0.55 + 0.90 * sc_np[last_i, 3], 0.40), 1.55)
        target_w[3] = float(np.clip((0.075 / max(sv_np[last_i, 3], 0.035)) * conv * pe_m_np[last_i, 3], 0.0, 1.5))

    gross_lev = float(np.sum(target_w))
    cash_pct = round((1.0 - gross_lev) * 100.0, 1)
    weights_pct = {cols[j]: round(float(target_w[j]) * 100.0, 1) for j in range(nc)}
    weights_pct["Cash"] = cash_pct

    asset_diagnostics = []
    for j, sym in enumerate(cols):
        pe_raw = float(pe50_map.loc[idx[last_i], sym]) if pd.notna(pe50_map.loc[idx[last_i], sym]) else 0.95
        pe_pct = float(pe_pct_map.loc[idx[last_i], sym]) * 100.0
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

    # Append new daily history row(s) cleanly from last_hist_day -> as_of_date
    with get_conn(db_path) as conn:
        prev_hist_row = conn.execute(
            "SELECT row_json FROM model_portfolio_history ORDER BY day DESC LIMIT 1"
        ).fetchone()
    prev_h = json.loads(prev_hist_row["row_json"]) if prev_hist_row else {}
    new_hist_rows = []
    if last_hist_day is not None and as_of_date > last_hist_day:
        prev_eq = float(prev_h.get("equity", 1.0))
        prev_rsp = float(prev_h.get("eq_rsp", 1.0))
        prev_spy = float(prev_h.get("eq_spy", 1.0))
        prev_6040 = float(prev_h.get("eq_6040", 1.0))
        prev_ew3 = float(prev_h.get("eq_ew3", 1.0))
        prev_nostop = float(prev_h.get("eq_nostop", 1.0))
        new_days = [d for d in idx if d.strftime("%Y-%m-%d") > last_hist_day]
        for d in new_days:
            ds = d.strftime("%Y-%m-%d")
            r_rsp = float(ret_df.loc[d, "RSP"]) if pd.notna(ret_df.loc[d, "RSP"]) else 0.0
            r_spy = float(ret_df.loc[d, "SPY"]) if pd.notna(ret_df.loc[d, "SPY"]) else 0.0
            r_gld = float(ret_df.loc[d, "GLD"]) if pd.notna(ret_df.loc[d, "GLD"]) else 0.0
            r_tlt = float(ret_df.loc[d, "TLT"]) if pd.notna(ret_df.loc[d, "TLT"]) else 0.0
            r_xle = float(ret_df.loc[d, "XLE"]) if pd.notna(ret_df.loc[d, "XLE"]) else 0.0
            r_cash = float(cash_ret.loc[d]) if pd.notna(cash_ret.loc[d]) else 0.0
            port_r = (
                (float(prev_h.get("w_rsp", 0.0)) / 100.0) * r_rsp
                + (float(prev_h.get("w_gld", 0.0)) / 100.0) * r_gld
                + (float(prev_h.get("w_tlt", 0.0)) / 100.0) * r_tlt
                + (float(prev_h.get("w_xle", 0.0)) / 100.0) * r_xle
                + (float(prev_h.get("w_cash", 100.0)) / 100.0) * r_cash
            )
            prev_eq *= max(1.0 + port_r, 0.01)
            prev_rsp *= 1.0 + r_rsp
            prev_spy *= 1.0 + r_spy
            prev_6040 *= 1.0 + 0.6 * r_spy + 0.4 * r_tlt
            prev_ew3 *= 1.0 + (r_rsp + r_gld + r_tlt) / 3.0
            prev_nostop *= max(1.0 + port_r, 0.01)
            dd_pct = float(prev_h.get("drawdown_pct", 0.0))
            row_obj = dict(prev_h)
            row_obj.update({
                "day": ds,
                "equity": round(prev_eq, 4),
                "drawdown_pct": round(dd_pct, 2),
                "eq_rsp": round(prev_rsp, 4),
                "eq_spy": round(prev_spy, 4),
                "eq_6040": round(prev_6040, 4),
                "eq_ew3": round(prev_ew3, 4),
                "eq_nostop": round(prev_nostop, 4),
            })
            new_hist_rows.append((ds, round(prev_eq, 4), round(dd_pct, 2), json.dumps(row_obj)))
            prev_h = row_obj

    overview = dict(existing_overview)
    overview["current_weights_pct"] = weights_pct
    overview["current_gross_leverage"] = round(gross_lev, 3)
    overview["current_borrowed_pct"] = round(max(gross_lev - 1.0, 0.0) * 100.0, 1)
    overview["asset_diagnostics"] = asset_diagnostics
    if overview.get("allocation_gate") is not None:
        gate = dict(overview["allocation_gate"])
        gate.update({
            "active_mode": active_mode,
            "reason": " & ".join(reasons),
            "pair_symbols": [cols[i1], cols[i2]],
            "pair_corr_126": round(pair_corr_126, 3),
            "pair_corr_triggered": pair_trig,
            "cpi_yoy_pct": round(float(cpi_yoy[last_i]) * 100.0, 2),
            "cpi_accel_6m_pct": round(float(cpi_acc[last_i]) * 100.0, 2),
            "cpi_gate_triggered": cpi_trig,
        })
        overview["allocation_gate"] = gate

    # Update live active trailing stop reference close prices
    if overview.get("active_trailing_stops") is not None:
        stops = dict(overview["active_trailing_stops"])
        active_asset = stops.get("active_asset")
        refs = []
        for ref in stops.get("reference_levels", []):
            sym = ref["symbol"]
            rc = dict(ref)
            if sym in px_df and pd.notna(px_df.loc[idx[last_i], sym]):
                last_c = float(px_df.loc[idx[last_i], sym])
                rc["current_price"] = round(last_c, 2)
                rc["ref_stop_price"] = round(last_c * 0.90, 2)
                if active_asset == sym and stops.get("has_active_position"):
                    prev_peak = float(stops.get("peak_price") or last_c)
                    new_peak = max(prev_peak, last_c)
                    stops["current_price"] = round(last_c, 2)
                    stops["peak_price"] = round(new_peak, 2)
                    stops["stop_price"] = round(new_peak * 0.90, 2)
            refs.append(rc)
        stops["reference_levels"] = refs
        overview["active_trailing_stops"] = stops

    now_iso = datetime.now(UTC).isoformat()
    with get_conn(db_path) as conn:
        if new_hist_rows:
            conn.executemany(
                "INSERT OR REPLACE INTO model_portfolio_history (day, equity, drawdown_pct, row_json) VALUES (?, ?, ?, ?)",
                new_hist_rows,
            )
        conn.execute(
            """
            UPDATE model_portfolio_state
            SET model_version = ?, weights_trained_at = ?, as_of_date = ?, last_updated_at = ?,
                last_error = NULL, overview_json = ?
            WHERE id = 1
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


def _sync_model_portfolio_daily_sync(
    db_path: Path,
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    *,
    fetch_feeds: bool = True,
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
        if fetch_feeds:
            fetched_pts, failed_feeds = refresh_raw_feeds_in_db(db_path)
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
    trigger: str = "scheduled",
) -> dict[str, Any]:
    """Async entrypoint offloading SQLite + NumPy + yfinance work to a worker thread."""
    return await asyncio.to_thread(
        _sync_model_portfolio_daily_sync,
        settings.resolved_db_path,
        weights_path,
        fetch_feeds=fetch_feeds,
        trigger=trigger,
    )
