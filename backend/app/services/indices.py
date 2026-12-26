import asyncio
import logging
from datetime import date, timedelta
from typing import Any, Literal

import numpy as np
import pandas as pd

from app.config import RatioItem, Settings, load_ratios_config
from app.models import (
    CandleBar,
    CloudPoint,
    FlaggedUpBar,
    IchimokuPayload,
    IndexHistoryResponse,
    IndexQuote,
    RatioQuote,
    TimeValuePoint,
    UpBarStats,
)
from app.services.kalman_cone import compute_kalman_cone
from app.services.market_store import (
    get_incremental_bars,
    load_recent_market_bars,
    normalize_period,
    sync_recent_quote_bars_batch,
)
from app.services.perm_entropy import PE_HISTORY_BARS_NEEDED, compute_pe50_regime

logger = logging.getLogger("nashboard.indices")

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

VALID_INTERVALS = {"1d", "1wk"}


def compute_up_bars(
    raw_bars: list[dict[str, Any]],
    percentile: float = 95.0,
    return_mode: Literal["close_to_close", "open_to_close"] = "open_to_close",
    initial_prev_close: float | None = None,
) -> tuple[list[CandleBar], UpBarStats]:
    """Compute bar returns, up-bar percentile threshold, and flagged biggest up bars."""
    pct_clamped = max(0.0, min(100.0, float(percentile)))
    candle_bars: list[CandleBar] = []
    up_returns: list[float] = []
    candidate_bars: list[tuple[dict[str, Any], float]] = []

    prev_close: float | None = initial_prev_close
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
            tenkan_sen.append(TimeValuePoint(time=times[i], value=round(t_val, 6)))
        if k_val is not None:
            kijun_sen.append(TimeValuePoint(time=times[i], value=round(k_val, 6)))

        fwd_idx = i + displacement
        if fwd_idx < len(extended_times):
            fwd_time = extended_times[fwd_idx]
            if t_val is not None and k_val is not None:
                senkou_a_map[fwd_time] = round((t_val + k_val) / 2.0, 6)
            if sb_val is not None:
                senkou_b_map[fwd_time] = round(sb_val, 6)

        bwd_idx = i - displacement
        if bwd_idx >= 0:
            chikou_span.append(TimeValuePoint(time=times[bwd_idx], value=round(closes[i], 6)))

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


def _extract_quote_stats(
    bars: list[dict[str, Any]],
    *,
    decimals: int = 2,
) -> dict[str, Any]:
    """Compute last_close, prev_close, change_pct, and last_date from ordered bars."""
    if len(bars) >= 2:
        last_c = bars[-1]["close"]
        prev_c = bars[-2]["close"]
        chg = ((last_c - prev_c) / prev_c * 100.0) if prev_c > 0 else None
        return {
            "last_close": round(last_c, decimals),
            "prev_close": round(prev_c, decimals),
            "change_pct": round(chg, 2) if chg is not None else None,
            "last_date": bars[-1]["time"],
        }
    if len(bars) == 1:
        return {
            "last_close": round(bars[0]["close"], decimals),
            "prev_close": None,
            "change_pct": None,
            "last_date": bars[0]["time"],
        }
    return {
        "last_close": None,
        "prev_close": None,
        "change_pct": None,
        "last_date": None,
    }


def _normalize_interval(interval: str) -> str:
    norm = interval.lower()
    return norm if norm in VALID_INTERVALS else "1d"


def _ichimoku_warmup_days(
    tenkan: int,
    kijun: int,
    senkou_b: int,
    displacement: int,
    interval: str,
) -> int:
    """Estimate calendar days of prior history needed so Ichimoku spans are populated at display start."""
    warmup_bars = max(max(2, tenkan), max(2, kijun), max(2, senkou_b)) + max(1, displacement)
    if interval == "1wk":
        return warmup_bars * 7 + 21
    return int(warmup_bars * 1.6) + 14


def _build_history_response(
    raw_bars: list[dict[str, Any]],
    *,
    symbol: str,
    name: str,
    region: str,
    currency: str,
    period: str,
    interval: str,
    percentile: float,
    return_mode: Literal["close_to_close", "open_to_close"],
    tenkan: int,
    kijun: int,
    senkou_b: int,
    displacement: int,
    display_start_iso: str | None = None,
    pe50_bars: list[dict[str, Any]] | None = None,
) -> IndexHistoryResponse:
    if display_start_iso is not None:
        warmup_bars = [b for b in raw_bars if b["time"] < display_start_iso]
        display_bars = [b for b in raw_bars if b["time"] >= display_start_iso]
        initial_prev = float(warmup_bars[-1]["close"]) if warmup_bars else None
    else:
        display_bars = raw_bars
        initial_prev = None

    candle_bars, up_bars = compute_up_bars(
        raw_bars=display_bars,
        percentile=percentile,
        return_mode=return_mode,
        initial_prev_close=initial_prev,
    )
    eff_tenkan = max(2, tenkan)
    eff_kijun = max(2, kijun)
    eff_senkou_b = max(2, senkou_b)
    eff_displacement = max(1, displacement)
    cutoff_time: str | None = None
    if display_start_iso is not None and not display_bars:
        ichimoku = compute_ichimoku(
            raw_bars=[],
            tenkan=eff_tenkan,
            kijun=eff_kijun,
            senkou_b=eff_senkou_b,
            displacement=eff_displacement,
            interval=interval,
        )
    else:
        ichimoku = compute_ichimoku(
            raw_bars=raw_bars,
            tenkan=eff_tenkan,
            kijun=eff_kijun,
            senkou_b=eff_senkou_b,
            displacement=eff_displacement,
            interval=interval,
        )
        if display_start_iso is not None and display_bars:
            cutoff_time = display_bars[0]["time"]
            ichimoku = IchimokuPayload(
                tenkan=ichimoku.tenkan,
                kijun=ichimoku.kijun,
                senkou_b=ichimoku.senkou_b,
                displacement=ichimoku.displacement,
                tenkan_sen=[p for p in ichimoku.tenkan_sen if p.time >= cutoff_time],
                kijun_sen=[p for p in ichimoku.kijun_sen if p.time >= cutoff_time],
                chikou_span=[p for p in ichimoku.chikou_span if p.time >= cutoff_time],
                senkou_a=[p for p in ichimoku.senkou_a if p.time >= cutoff_time],
                senkou_b_line=[p for p in ichimoku.senkou_b_line if p.time >= cutoff_time],
                cloud=[p for p in ichimoku.cloud if p.time >= cutoff_time],
            )
    kalman_cone = None
    if display_bars:
        future_times = _generate_future_dates(raw_bars[-1]["time"], eff_displacement, interval)
        kalman_cone = compute_kalman_cone(
            raw_bars=raw_bars,
            future_times=future_times,
            interval=interval,
            cutoff_time=cutoff_time,
        )
    pe50_source = (
        pe50_bars
        if pe50_bars is not None
        else (raw_bars if interval == "1d" else None)
    )
    pe50 = compute_pe50_regime(pe50_source) if pe50_source else None
    return IndexHistoryResponse(
        symbol=symbol,
        name=name,
        region=region,
        currency=currency,
        period=period,
        interval=interval,
        bars=candle_bars,
        ichimoku=ichimoku,
        up_bars=up_bars,
        kalman_cone=kalman_cone,
        pe50=pe50,
    )


async def list_world_indices(settings: Settings) -> list[IndexQuote]:
    bars_by_sym = await sync_recent_quote_bars_batch(
        settings.resolved_db_path,
        [meta["symbol"] for meta in WORLD_INDICES],
        ttl_seconds=settings.index_cache_ttl_seconds,
        limit=2,
    )
    return [
        IndexQuote(
            symbol=meta["symbol"],
            name=meta["name"],
            region=meta["region"],  # type: ignore[arg-type]
            country=meta["country"],
            currency=meta["currency"],
            **_extract_quote_stats(bars_by_sym.get(meta["symbol"], []), decimals=2),
        )
        for meta in WORLD_INDICES
    ]


async def get_index_history(
    settings: Settings,
    symbol: str,
    period: str = "1y",
    interval: str = "1d",
    percentile: float = 95.0,
    return_mode: Literal["close_to_close", "open_to_close"] = "open_to_close",
    tenkan: int = 9,
    kijun: int = 26,
    senkou_b: int = 52,
    displacement: int = 26,
) -> IndexHistoryResponse:
    norm_period = normalize_period(period)
    norm_interval = _normalize_interval(interval)

    meta = INDEX_MAP.get(
        symbol,
        {"symbol": symbol, "name": symbol, "region": "Americas", "country": "", "currency": ""},
    )

    raw_bars = await get_incremental_bars(
        settings.resolved_db_path,
        symbol=symbol,
        period=norm_period,
        interval=norm_interval,
        ttl_seconds=settings.index_cache_ttl_seconds,
    )

    pe50_bars: list[dict[str, Any]] | None = None
    if norm_interval == "1d" and raw_bars and len(raw_bars) >= PE_HISTORY_BARS_NEEDED:
        pe50_bars = raw_bars
    else:
        recent_daily = await asyncio.to_thread(
            load_recent_market_bars,
            settings.resolved_db_path,
            symbol,
            "1d",
            600,
        )
        if recent_daily and (norm_interval != "1d" or len(recent_daily) >= len(raw_bars or [])):
            pe50_bars = recent_daily

    return _build_history_response(
        raw_bars or [],
        symbol=meta["symbol"],
        name=meta["name"],
        region=meta["region"],
        currency=meta["currency"],
        period=norm_period,
        interval=norm_interval,
        percentile=percentile,
        return_mode=return_mode,
        tenkan=tenkan,
        kijun=kijun,
        senkou_b=senkou_b,
        displacement=displacement,
        pe50_bars=pe50_bars,
    )


def _canonical_bar_key(day_str: str, interval: str) -> str:
    """Normalize bar timestamp so weekly futures (Sunday) and ETFs (Monday) align."""
    if interval != "1wk":
        return day_str
    dt = date.fromisoformat(day_str)
    if dt.weekday() == 6:
        return (dt + timedelta(days=1)).isoformat()
    return (dt - timedelta(days=dt.weekday())).isoformat()


def compute_ratio_bars(
    numerator_bars: list[dict[str, Any]],
    denominator_bars: list[dict[str, Any]],
    interval: str = "1d",
) -> list[dict[str, Any]]:
    """Compute synthetic OHLC bars for numerator / denominator across aligned dates."""
    num_map = {_canonical_bar_key(b["time"], interval): b for b in numerator_bars}
    den_map = {_canonical_bar_key(b["time"], interval): b for b in denominator_bars}
    common_keys = sorted(set(num_map.keys()) & set(den_map.keys()))

    ratio_bars: list[dict[str, Any]] = []
    for key in common_keys:
        a = num_map[key]
        b = den_map[key]
        ao, ah, al, ac = float(a["open"]), float(a["high"]), float(a["low"]), float(a["close"])
        bo, bh, bl, bc = float(b["open"]), float(b["high"]), float(b["low"]), float(b["close"])
        if min(ao, ah, al, ac, bo, bh, bl, bc) <= 0:
            continue

        o = ao / bo
        c = ac / bc
        h = max(o, c, ah / bh)
        low_v = min(o, c, al / bl)
        ratio_bars.append(
            {
                "time": key,
                "open": round(o, 6),
                "high": round(h, 6),
                "low": round(low_v, 6),
                "close": round(c, 6),
                "volume": 0.0,
            }
        )
    return ratio_bars


async def list_ratio_quotes(settings: Settings) -> list[RatioQuote]:
    cfg = load_ratios_config(settings)
    if not cfg.ratios:
        return []

    bars_by_sym = await sync_recent_quote_bars_batch(
        settings.resolved_db_path,
        [sym for r in cfg.ratios for sym in (r.numerator, r.denominator)],
        ttl_seconds=settings.index_cache_ttl_seconds,
        limit=10,
    )

    quotes: list[RatioQuote] = []
    for ratio in cfg.ratios:
        aligned = compute_ratio_bars(
            bars_by_sym.get(ratio.numerator, []),
            bars_by_sym.get(ratio.denominator, []),
            interval="1d",
        )
        quotes.append(
            RatioQuote(
                id=ratio.id,
                name=ratio.name,
                numerator=ratio.numerator,
                denominator=ratio.denominator,
                expression=ratio.expression,
                description=ratio.description,
                **_extract_quote_stats(aligned, decimals=6),
            )
        )
    return quotes


async def get_ratio_history(
    settings: Settings,
    ratio: RatioItem,
    period: str = "1y",
    interval: str = "1d",
    percentile: float = 95.0,
    return_mode: Literal["close_to_close", "open_to_close"] = "open_to_close",
    tenkan: int = 9,
    kijun: int = 26,
    senkou_b: int = 52,
    displacement: int = 26,
) -> IndexHistoryResponse:
    norm_period = normalize_period(period)
    norm_interval = _normalize_interval(interval)

    num_bars, den_bars = await asyncio.gather(
        get_incremental_bars(
            settings.resolved_db_path,
            symbol=ratio.numerator,
            period=norm_period,
            interval=norm_interval,
            ttl_seconds=settings.index_cache_ttl_seconds,
        ),
        get_incremental_bars(
            settings.resolved_db_path,
            symbol=ratio.denominator,
            period=norm_period,
            interval=norm_interval,
            ttl_seconds=settings.index_cache_ttl_seconds,
        ),
    )

    raw_bars = compute_ratio_bars(num_bars or [], den_bars or [], interval=norm_interval)
    pe50_bars: list[dict[str, Any]] | None = None
    if norm_interval == "1d" and raw_bars and len(raw_bars) >= PE_HISTORY_BARS_NEEDED:
        pe50_bars = raw_bars
    else:
        num_daily, den_daily = await asyncio.gather(
            asyncio.to_thread(
                load_recent_market_bars,
                settings.resolved_db_path,
                ratio.numerator,
                "1d",
                650,
            ),
            asyncio.to_thread(
                load_recent_market_bars,
                settings.resolved_db_path,
                ratio.denominator,
                "1d",
                650,
            ),
        )
        if num_daily and den_daily:
            daily_ratio = compute_ratio_bars(num_daily, den_daily, interval="1d")
            if daily_ratio and (norm_interval != "1d" or len(daily_ratio) >= len(raw_bars)):
                pe50_bars = daily_ratio

    return _build_history_response(
        raw_bars,
        symbol=ratio.expression,
        name=ratio.name,
        region="Ratios",
        currency="Ratio",
        period=norm_period,
        interval=norm_interval,
        percentile=percentile,
        return_mode=return_mode,
        tenkan=tenkan,
        kijun=kijun,
        senkou_b=senkou_b,
        displacement=displacement,
        pe50_bars=pe50_bars,
    )
