import asyncio
import json
import logging
import math
import time
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger("nashboard.indices")

from app.config import Settings
from app.db import get_conn
from app.models import (
    CandleBar,
    CloudPoint,
    FlaggedUpBar,
    IchimokuPayload,
    IndexHistoryResponse,
    IndexQuote,
    TimeValuePoint,
    UpBarStats,
)

WORLD_INDICES: list[dict[str, str]] = [
    # Americas
    {"symbol": "^GSPC", "name": "S&P 500", "region": "Americas", "country": "USA", "currency": "USD"},
    {"symbol": "^DJI", "name": "Dow Jones", "region": "Americas", "country": "USA", "currency": "USD"},
    {"symbol": "^IXIC", "name": "NASDAQ Composite", "region": "Americas", "country": "USA", "currency": "USD"},
    {"symbol": "^RUT", "name": "Russell 2000", "region": "Americas", "country": "USA", "currency": "USD"},
    {"symbol": "^GSPTSE", "name": "S&P/TSX Composite", "region": "Americas", "country": "Canada", "currency": "CAD"},
    {"symbol": "^BVSP", "name": "IBOVESPA", "region": "Americas", "country": "Brazil", "currency": "BRL"},
    # Europe
    {"symbol": "^GDAXI", "name": "DAX", "region": "Europe", "country": "Germany", "currency": "EUR"},
    {"symbol": "^FTSE", "name": "FTSE 100", "region": "Europe", "country": "UK", "currency": "GBP"},
    {"symbol": "^FCHI", "name": "CAC 40", "region": "Europe", "country": "France", "currency": "EUR"},
    {"symbol": "^STOXX50E", "name": "EURO STOXX 50", "region": "Europe", "country": "Eurozone", "currency": "EUR"},
    {"symbol": "^IBEX", "name": "IBEX 35", "region": "Europe", "country": "Spain", "currency": "EUR"},
    {"symbol": "^SSMI", "name": "SMI", "region": "Europe", "country": "Switzerland", "currency": "CHF"},
    # Asia-Pacific
    {"symbol": "^N225", "name": "Nikkei 225", "region": "Asia-Pacific", "country": "Japan", "currency": "JPY"},
    {"symbol": "^HSI", "name": "Hang Seng", "region": "Asia-Pacific", "country": "Hong Kong", "currency": "HKD"},
    {"symbol": "000001.SS", "name": "SSE Composite", "region": "Asia-Pacific", "country": "China", "currency": "CNY"},
    {"symbol": "^KS11", "name": "KOSPI", "region": "Asia-Pacific", "country": "South Korea", "currency": "KRW"},
    {"symbol": "^BSESN", "name": "BSE SENSEX", "region": "Asia-Pacific", "country": "India", "currency": "INR"},
    {"symbol": "^AXJO", "name": "S&P/ASX 200", "region": "Asia-Pacific", "country": "Australia", "currency": "AUD"},
]

INDEX_MAP = {item["symbol"]: item for item in WORLD_INDICES}

VALID_PERIODS = {"3mo", "6mo", "1y", "2y", "5y", "max"}
PERIOD_ALIASES = {"3m": "3mo", "6m": "6mo"}
VALID_INTERVALS = {"1d", "1wk"}


def _safe_float(val: Any) -> float | None:
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except (TypeError, ValueError):
        return None


def _normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df


def _df_to_raw_bars(df: pd.DataFrame) -> list[dict[str, Any]]:
    df = _normalize_df(df)
    if df.empty:
        return []

    bars_by_day: dict[str, dict[str, Any]] = {}
    for idx, row in df.iterrows():
        o = _safe_float(row.get("Open"))
        h = _safe_float(row.get("High"))
        l = _safe_float(row.get("Low"))
        c = _safe_float(row.get("Close"))
        v = _safe_float(row.get("Volume")) or 0.0
        if o is None or h is None or l is None or c is None:
            continue
        day_str = pd.Timestamp(idx).strftime("%Y-%m-%d")
        bars_by_day[day_str] = {
            "time": day_str,
            "open": round(o, 4),
            "high": round(h, 4),
            "low": round(l, 4),
            "close": round(c, 4),
            "volume": round(max(0.0, v), 2),
        }

    return [bars_by_day[k] for k in sorted(bars_by_day.keys())]


def compute_up_bars(
    raw_bars: list[dict[str, Any]],
    percentile: float = 95.0,
    return_mode: Literal["close_to_close", "open_to_close"] = "close_to_close",
) -> tuple[list[CandleBar], UpBarStats]:
    """Compute bar returns, up-bar percentile threshold, and flagged biggest up bars."""
    pct_clamped = max(0.0, min(100.0, float(percentile)))
    candle_bars: list[CandleBar] = []
    up_returns: list[float] = []
    candidate_bars: list[tuple[dict[str, Any], float]] = []

    prev_close: float | None = None
    for bar in raw_bars:
        o = float(bar["open"])
        c = float(bar["close"])
        c2c = ((c - prev_close) / prev_close * 100.0) if prev_close and prev_close > 0 else None
        o2c = ((c - o) / o * 100.0) if o > 0 else None
        prev_close = c

        candle_bars.append(
            CandleBar(
                time=bar["time"],
                open=o,
                high=float(bar["high"]),
                low=float(bar["low"]),
                close=c,
                volume=float(bar.get("volume", 0.0)),
                close_to_close_pct=round(c2c, 4) if c2c is not None else None,
                open_to_close_pct=round(o2c, 4) if o2c is not None else None,
            )
        )

        metric = c2c if return_mode == "close_to_close" else o2c
        if metric is not None and metric > 0:
            up_returns.append(metric)
            candidate_bars.append((bar, metric))

    if not up_returns:
        return candle_bars, UpBarStats(
            percentile=pct_clamped,
            return_mode=return_mode,
            threshold_pct=None,
            total_up_bars=0,
            flagged_count=0,
            flagged_bars=[],
        )

    threshold = float(np.percentile(up_returns, pct_clamped))
    flagged: list[FlaggedUpBar] = [
        FlaggedUpBar(
            time=b["time"],
            return_pct=round(ret, 4),
            open=float(b["open"]),
            high=float(b["high"]),
            low=float(b["low"]),
            close=float(b["close"]),
            volume=float(b.get("volume", 0.0)),
        )
        for b, ret in candidate_bars
        if ret >= threshold - 1e-12
    ]
    flagged.sort(key=lambda x: x.return_pct, reverse=True)

    return candle_bars, UpBarStats(
        percentile=pct_clamped,
        return_mode=return_mode,
        threshold_pct=round(threshold, 4),
        total_up_bars=len(up_returns),
        flagged_count=len(flagged),
        flagged_bars=flagged,
    )


def _generate_future_dates(last_day: str, count: int, interval: str) -> list[str]:
    if count <= 0:
        return []
    last_ts = pd.Timestamp(last_day)
    if interval == "1wk":
        return [(last_ts + timedelta(days=7 * (i + 1))).strftime("%Y-%m-%d") for i in range(count)]
    bdays = pd.bdate_range(start=last_ts + timedelta(days=1), periods=count)
    return [ts.strftime("%Y-%m-%d") for ts in bdays]


def compute_ichimoku(
    raw_bars: list[dict[str, Any]],
    tenkan: int = 9,
    kijun: int = 26,
    senkou_b: int = 52,
    displacement: int = 26,
    interval: str = "1d",
) -> IchimokuPayload:
    """Calculate Ichimoku Kinko Hyo lines and forward/backward displaced Kumo cloud."""
    if not raw_bars:
        return IchimokuPayload(
            tenkan=tenkan,
            kijun=kijun,
            senkou_b=senkou_b,
            displacement=displacement,
            tenkan_sen=[],
            kijun_sen=[],
            chikou_span=[],
            senkou_a=[],
            senkou_b_line=[],
            cloud=[],
        )

    times = [b["time"] for b in raw_bars]
    highs = [float(b["high"]) for b in raw_bars]
    lows = [float(b["low"]) for b in raw_bars]
    closes = [float(b["close"]) for b in raw_bars]
    n = len(raw_bars)

    future_times = _generate_future_dates(times[-1], displacement, interval)
    extended_times = times + future_times

    def midpoint(i: int, period: int) -> float | None:
        if i < period - 1:
            return None
        slice_h = highs[i - period + 1 : i + 1]
        slice_l = lows[i - period + 1 : i + 1]
        return (max(slice_h) + min(slice_l)) / 2.0

    tenkan_sen: list[TimeValuePoint] = []
    kijun_sen: list[TimeValuePoint] = []
    chikou_span: list[TimeValuePoint] = []
    senkou_a_map: dict[str, float] = {}
    senkou_b_map: dict[str, float] = {}

    for i in range(n):
        t_val = midpoint(i, tenkan)
        k_val = midpoint(i, kijun)
        sb_val = midpoint(i, senkou_b)

        if t_val is not None:
            tenkan_sen.append(TimeValuePoint(time=times[i], value=round(t_val, 4)))
        if k_val is not None:
            kijun_sen.append(TimeValuePoint(time=times[i], value=round(k_val, 4)))

        fwd_idx = i + displacement
        if fwd_idx < len(extended_times):
            fwd_time = extended_times[fwd_idx]
            if t_val is not None and k_val is not None:
                senkou_a_map[fwd_time] = round((t_val + k_val) / 2.0, 4)
            if sb_val is not None:
                senkou_b_map[fwd_time] = round(sb_val, 4)

        bwd_idx = i - displacement
        if bwd_idx >= 0:
            chikou_span.append(TimeValuePoint(time=times[bwd_idx], value=round(closes[i], 4)))

    senkou_a = [TimeValuePoint(time=t, value=v) for t, v in sorted(senkou_a_map.items())]
    senkou_b_line = [TimeValuePoint(time=t, value=v) for t, v in sorted(senkou_b_map.items())]

    cloud: list[CloudPoint] = []
    for t in extended_times:
        if t in senkou_a_map and t in senkou_b_map:
            cloud.append(CloudPoint(time=t, spanA=senkou_a_map[t], spanB=senkou_b_map[t]))

    return IchimokuPayload(
        tenkan=tenkan,
        kijun=kijun,
        senkou_b=senkou_b,
        displacement=displacement,
        tenkan_sen=tenkan_sen,
        kijun_sen=kijun_sen,
        chikou_span=chikou_span,
        senkou_a=senkou_a,
        senkou_b_line=senkou_b_line,
        cloud=cloud,
    )


def _get_cached_json(db_path: Path, cache_key: str, ttl_seconds: int) -> Any | None:
    now = time.time()
    with get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT fetched_at, payload_json FROM index_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
    if not row:
        return None
    if now - float(row["fetched_at"]) > ttl_seconds:
        return None
    return json.loads(row["payload_json"])


def _set_cached_json(db_path: Path, cache_key: str, payload: Any) -> None:
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO index_cache (cache_key, fetched_at, payload_json)
            VALUES (?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                fetched_at = excluded.fetched_at,
                payload_json = excluded.payload_json
            """,
            (cache_key, time.time(), json.dumps(payload)),
        )


def _fetch_single_quote_sync(meta: dict[str, str]) -> IndexQuote:
    try:
        df = yf.Ticker(meta["symbol"]).history(period="10d", interval="1d", auto_adjust=False)
        bars = _df_to_raw_bars(df)
        if len(bars) >= 2:
            last_c = bars[-1]["close"]
            prev_c = bars[-2]["close"]
            chg = ((last_c - prev_c) / prev_c * 100.0) if prev_c > 0 else None
            return IndexQuote(
                symbol=meta["symbol"],
                name=meta["name"],
                region=meta["region"],  # type: ignore[arg-type]
                country=meta["country"],
                currency=meta["currency"],
                last_close=round(last_c, 2),
                prev_close=round(prev_c, 2),
                change_pct=round(chg, 2) if chg is not None else None,
                last_date=bars[-1]["time"],
            )
        if len(bars) == 1:
            return IndexQuote(
                symbol=meta["symbol"],
                name=meta["name"],
                region=meta["region"],  # type: ignore[arg-type]
                country=meta["country"],
                currency=meta["currency"],
                last_close=round(bars[0]["close"], 2),
                last_date=bars[0]["time"],
            )
    except Exception as exc:  # noqa: BLE001
        logger.debug("Quote fetch failed for %s: %s", meta["symbol"], exc)

    return IndexQuote(
        symbol=meta["symbol"],
        name=meta["name"],
        region=meta["region"],  # type: ignore[arg-type]
        country=meta["country"],
        currency=meta["currency"],
    )


async def list_world_indices(settings: Settings) -> list[IndexQuote]:
    cache_key = "world_indices_list_v1"
    cached = _get_cached_json(settings.resolved_db_path, cache_key, settings.index_cache_ttl_seconds)
    if cached is not None:
        return [IndexQuote(**item) for item in cached]

    def _fetch_all() -> list[dict[str, Any]]:
        quotes = [_fetch_single_quote_sync(meta) for meta in WORLD_INDICES]
        return [q.model_dump() for q in quotes]

    data = await asyncio.to_thread(_fetch_all)
    _set_cached_json(settings.resolved_db_path, cache_key, data)
    return [IndexQuote(**item) for item in data]


async def get_index_history(
    settings: Settings,
    symbol: str,
    period: str = "1y",
    interval: str = "1d",
    percentile: float = 95.0,
    return_mode: Literal["close_to_close", "open_to_close"] = "close_to_close",
    tenkan: int = 9,
    kijun: int = 26,
    senkou_b: int = 52,
    displacement: int = 26,
) -> IndexHistoryResponse:
    norm_period = PERIOD_ALIASES.get(period.lower(), period.lower())
    if norm_period not in VALID_PERIODS:
        norm_period = "1y"
    norm_interval = interval.lower() if interval.lower() in VALID_INTERVALS else "1d"

    meta = INDEX_MAP.get(
        symbol,
        {"symbol": symbol, "name": symbol, "region": "Americas", "country": "", "currency": ""},
    )

    cache_key = f"history:{symbol}:{norm_period}:{norm_interval}"
    raw_bars = _get_cached_json(settings.resolved_db_path, cache_key, settings.index_cache_ttl_seconds)
    if raw_bars is None:
        def _download() -> list[dict[str, Any]]:
            df = yf.Ticker(symbol).history(period=norm_period, interval=norm_interval, auto_adjust=False)
            return _df_to_raw_bars(df)

        raw_bars = await asyncio.to_thread(_download)
        if raw_bars:
            _set_cached_json(settings.resolved_db_path, cache_key, raw_bars)

    candle_bars, up_bars = compute_up_bars(
        raw_bars=raw_bars or [],
        percentile=percentile,
        return_mode=return_mode,
    )
    ichimoku = compute_ichimoku(
        raw_bars=raw_bars or [],
        tenkan=max(2, tenkan),
        kijun=max(2, kijun),
        senkou_b=max(2, senkou_b),
        displacement=max(1, displacement),
        interval=norm_interval,
    )

    return IndexHistoryResponse(
        symbol=meta["symbol"],
        name=meta["name"],
        region=meta["region"],
        currency=meta["currency"],
        period=norm_period,
        interval=norm_interval,
        bars=candle_bars,
        ichimoku=ichimoku,
        up_bars=up_bars,
    )
