import asyncio
import logging
import math
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf

from app.db import get_conn

logger = logging.getLogger("nashboard.market_store")

PERIOD_DAYS: dict[str, int | None] = {
    "1mo": 32,
    "3mo": 95,
    "6mo": 190,
    "1y": 375,
    "2y": 745,
    "3y": 1110,
    "5y": 1840,
    "max": None,
}
VALID_PERIODS = set(PERIOD_DAYS.keys())
PERIOD_ALIASES = {"1m": "1mo", "3m": "3mo", "6m": "6mo"}


def normalize_period(period: str) -> str:
    norm = PERIOD_ALIASES.get(period.lower(), period.lower())
    return norm if norm in VALID_PERIODS else "1y"


def last_expected_trading_day(today: date | None = None) -> date:
    ref = today or date.today()
    if ref.weekday() == 5:  # Saturday -> Friday
        return ref - timedelta(days=1)
    if ref.weekday() == 6:  # Sunday -> Friday
        return ref - timedelta(days=2)
    return ref


def needs_recent_delta_sync(
    latest_iso: str | None,
    last_synced_at: float,
    ttl_seconds: int,
    *,
    today: date | None = None,
    now: float | None = None,
    eod_only: bool = False,
) -> bool:
    if not latest_iso:
        return True
    now_ts = time.time() if now is None else now
    if now_ts - last_synced_at <= ttl_seconds:
        return False
    ref = today or date.today()
    expected_day = last_expected_trading_day(ref)
    expected_iso = expected_day.isoformat()
    if latest_iso >= expected_iso:
        if eod_only:
            return False
        # On weekends, once we already have Friday's close and synced on/after Saturday UTC, skip.
        if ref.weekday() >= 5 and last_synced_at > 0:
            synced_day = datetime.fromtimestamp(last_synced_at, tz=UTC).date()
            if synced_day > expected_day:
                return False
    return True

_LOCK_REGISTRY: dict[tuple[int | str, ...], asyncio.Lock] = {}


def get_loop_lock(*parts: str) -> asyncio.Lock:
    """Return an event-loop-scoped asyncio.Lock keyed by the given string parts."""
    key = (id(asyncio.get_running_loop()), *parts)
    lock = _LOCK_REGISTRY.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _LOCK_REGISTRY[key] = lock
    return lock


def _get_symbol_lock(symbol: str, interval: str) -> asyncio.Lock:
    return get_loop_lock("market_store", symbol, interval)


def _safe_float(val: Any) -> float | None:
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except (TypeError, ValueError):
        return None


def normalize_df(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df


def df_to_raw_bars(df: pd.DataFrame | None) -> list[dict[str, Any]]:
    df_norm = normalize_df(df)
    if df_norm.empty:
        return []

    bars_by_day: dict[str, dict[str, Any]] = {}
    for idx, row in df_norm.iterrows():
        o = _safe_float(row.get("Open"))
        h = _safe_float(row.get("High"))
        low_v = _safe_float(row.get("Low"))
        c = _safe_float(row.get("Close"))
        v = _safe_float(row.get("Volume")) or 0.0
        if o is None or h is None or low_v is None or c is None:
            continue
        day_str = pd.Timestamp(idx).strftime("%Y-%m-%d")
        bars_by_day[day_str] = {
            "time": day_str,
            "open": round(o, 4),
            "high": round(h, 4),
            "low": round(low_v, 4),
            "close": round(c, 4),
            "volume": round(max(0.0, v), 2),
        }

    return [bars_by_day[k] for k in sorted(bars_by_day.keys())]


def _download_yf_bars_sync(
    symbol: str,
    interval: str,
    *,
    period: str | None = None,
    start: str | None = None,
    end: str | None = None,
) -> list[dict[str, Any]]:
    kwargs: dict[str, Any] = {"interval": interval, "auto_adjust": False}
    if start is not None:
        kwargs["start"] = start
        if end is not None:
            kwargs["end"] = end
    elif period is not None:
        kwargs["period"] = period
    else:
        kwargs["period"] = "1y"

    df = yf.Ticker(symbol).history(**kwargs)
    return df_to_raw_bars(df)


def upsert_market_bars(
    db_path: Path,
    symbol: str,
    interval: str,
    bars: list[dict[str, Any]],
) -> int:
    if not bars:
        return 0
    rows = [
        (
            symbol,
            interval,
            str(b["time"]),
            float(b["open"]),
            float(b["high"]),
            float(b["low"]),
            float(b["close"]),
            float(b.get("volume", 0.0) or 0.0),
        )
        for b in bars
    ]
    with get_conn(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO market_bars (symbol, interval, bar_date, open, high, low, close, volume)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(symbol, interval, bar_date) DO UPDATE SET
                open = excluded.open,
                high = excluded.high,
                low = excluded.low,
                close = excluded.close,
                volume = excluded.volume
            """,
            rows,
        )
    return len(rows)


def get_sync_state(db_path: Path, symbol: str, interval: str) -> dict[str, Any] | None:
    with get_conn(db_path) as conn:
        row = conn.execute(
            """
            SELECT symbol, interval, earliest_date, latest_date, covered_since, has_max_history, last_synced_at
            FROM market_sync_state
            WHERE symbol = ? AND interval = ?
            """,
            (symbol, interval),
        ).fetchone()
        bounds = conn.execute(
            """
            SELECT MIN(bar_date) AS earliest_date, MAX(bar_date) AS latest_date
            FROM market_bars
            WHERE symbol = ? AND interval = ?
            """,
            (symbol, interval),
        ).fetchone()
    if row is None and (bounds is None or bounds["earliest_date"] is None):
        return None
    earliest = bounds["earliest_date"] if bounds else (row["earliest_date"] if row else None)
    covered = (row["covered_since"] if row and row["covered_since"] else None) or earliest
    return {
        "symbol": symbol,
        "interval": interval,
        "earliest_date": earliest,
        "latest_date": bounds["latest_date"] if bounds else (row["latest_date"] if row else None),
        "covered_since": covered,
        "has_max_history": bool(row["has_max_history"]) if row else False,
        "last_synced_at": float(row["last_synced_at"]) if row else 0.0,
    }


def update_sync_state(
    db_path: Path,
    symbol: str,
    interval: str,
    *,
    covered_since: str | None = None,
    has_max_history: bool | None = None,
) -> dict[str, Any]:
    now = time.time()
    with get_conn(db_path) as conn:
        bounds = conn.execute(
            """
            SELECT MIN(bar_date) AS earliest_date, MAX(bar_date) AS latest_date
            FROM market_bars
            WHERE symbol = ? AND interval = ?
            """,
            (symbol, interval),
        ).fetchone()
        prev = conn.execute(
            "SELECT covered_since, has_max_history FROM market_sync_state WHERE symbol = ? AND interval = ?",
            (symbol, interval),
        ).fetchone()
        earliest = bounds["earliest_date"] if bounds else None
        latest = bounds["latest_date"] if bounds else None
        prev_covered = prev["covered_since"] if prev and prev["covered_since"] else None
        eff_covered = covered_since or prev_covered or earliest
        if prev_covered and covered_since:
            eff_covered = min(prev_covered, covered_since)
        max_flag = (
            1
            if (has_max_history is True or (has_max_history is None and prev and prev["has_max_history"]))
            else 0
        )
        conn.execute(
            """
            INSERT INTO market_sync_state
                (symbol, interval, earliest_date, latest_date, covered_since, has_max_history, last_synced_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(symbol, interval) DO UPDATE SET
                earliest_date = excluded.earliest_date,
                latest_date = excluded.latest_date,
                covered_since = CASE
                    WHEN market_sync_state.covered_since IS NULL THEN excluded.covered_since
                    WHEN excluded.covered_since IS NULL THEN market_sync_state.covered_since
                    WHEN excluded.covered_since < market_sync_state.covered_since THEN excluded.covered_since
                    ELSE market_sync_state.covered_since
                END,
                has_max_history = CASE
                    WHEN excluded.has_max_history = 1 THEN 1
                    ELSE market_sync_state.has_max_history
                END,
                last_synced_at = excluded.last_synced_at
            """,
            (symbol, interval, earliest, latest, eff_covered, max_flag, now),
        )
    return {
        "symbol": symbol,
        "interval": interval,
        "earliest_date": earliest,
        "latest_date": latest,
        "covered_since": eff_covered,
        "has_max_history": bool(max_flag),
        "last_synced_at": now,
    }


def _row_to_bar(row: Any) -> dict[str, Any]:
    return {
        "time": row["bar_date"],
        "open": float(row["open"]),
        "high": float(row["high"]),
        "low": float(row["low"]),
        "close": float(row["close"]),
        "volume": float(row["volume"]),
    }


def _load_recent_bars(
    db_path: Path,
    symbol: str,
    interval: str,
    limit: int,
) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT bar_date, open, high, low, close, volume
            FROM market_bars
            WHERE symbol = ? AND interval = ?
            ORDER BY bar_date DESC
            LIMIT ?
            """,
            (symbol, interval, limit),
        ).fetchall()
    return [_row_to_bar(r) for r in reversed(rows)]


def load_recent_market_bars(
    db_path: Path,
    symbol: str,
    interval: str = "1d",
    limit: int = 600,
) -> list[dict[str, Any]]:
    """Load the most recent `limit` cached OHLCV bars from SQLite without network calls."""
    return _load_recent_bars(db_path, symbol, interval, limit)


def load_market_bars(
    db_path: Path,
    symbol: str,
    interval: str,
    start_date: str | None = None,
) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        if start_date:
            rows = conn.execute(
                """
                SELECT bar_date, open, high, low, close, volume
                FROM market_bars
                WHERE symbol = ? AND interval = ? AND bar_date >= ?
                ORDER BY bar_date ASC
                """,
                (symbol, interval, start_date),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT bar_date, open, high, low, close, volume
                FROM market_bars
                WHERE symbol = ? AND interval = ?
                ORDER BY bar_date ASC
                """,
                (symbol, interval),
            ).fetchall()
    return [_row_to_bar(r) for r in rows]


async def _sync_recent_delta(
    db_path: Path,
    symbol: str,
    interval: str,
    latest_iso: str,
) -> None:
    overlap_days = 4 if interval == "1d" else 14
    delta_start = (date.fromisoformat(latest_iso) - timedelta(days=overlap_days)).isoformat()
    delta_bars = await asyncio.to_thread(
        _download_yf_bars_sync,
        symbol,
        interval,
        start=delta_start,
    )
    if delta_bars:
        upsert_market_bars(db_path, symbol, interval, delta_bars)
    update_sync_state(db_path, symbol, interval)


def compute_period_start_date(
    period: str,
    extra_warmup_days: int = 0,
    today: date | None = None,
) -> tuple[str | None, str | None]:
    """Return (display_start_iso, needed_start_iso) for a period string."""
    days = PERIOD_DAYS.get(period, PERIOD_DAYS["1y"])
    if days is None:
        return None, None
    ref = today or date.today()
    display_start = ref - timedelta(days=days)
    needed_start = display_start - timedelta(days=max(0, extra_warmup_days))
    return display_start.isoformat(), needed_start.isoformat()


async def get_incremental_bars(
    db_path: Path,
    symbol: str,
    period: str = "1y",
    interval: str = "1d",
    ttl_seconds: int = 900,
    extra_warmup_days: int = 0,
) -> list[dict[str, Any]]:
    """Return OHLCV bars from SQLite, pulling only historical gaps or recent deltas."""
    lock = _get_symbol_lock(symbol, interval)
    async with lock:
        today = date.today()
        _, needed_start_iso = compute_period_start_date(
            period, extra_warmup_days=extra_warmup_days, today=today
        )
        needed_start_dt = date.fromisoformat(needed_start_iso) if needed_start_iso else None

        state = get_sync_state(db_path, symbol, interval)
        earliest_iso = state["earliest_date"] if state else None
        latest_iso = state["latest_date"] if state else None
        covered_iso = state["covered_since"] if state else None
        has_max = state["has_max_history"] if state else False
        last_synced = state["last_synced_at"] if state else 0.0

        # 1. Initial seed when no bars exist in DB for (symbol, interval)
        if not earliest_iso or not latest_iso:
            seed_period: str | None = "max" if period == "max" else "5y"
            seed_start: str | None = None
            five_y_cutoff = today - timedelta(days=PERIOD_DAYS["5y"] or 1840)
            seed_covered = None if period == "max" else five_y_cutoff.isoformat()
            if period != "max" and extra_warmup_days > 0:
                warmup_cutoff = today - timedelta(days=(PERIOD_DAYS["5y"] or 1840) + extra_warmup_days)
                target_start = min(warmup_cutoff, needed_start_dt) if needed_start_dt is not None else warmup_cutoff
                seed_period = None
                seed_start = target_start.isoformat()
                seed_covered = seed_start
            elif period != "max" and needed_start_dt is not None and needed_start_dt < five_y_cutoff:
                seed_period = None
                seed_start = needed_start_dt.isoformat()
                seed_covered = seed_start

            try:
                bars = await asyncio.to_thread(
                    _download_yf_bars_sync,
                    symbol,
                    interval,
                    period=seed_period,
                    start=seed_start,
                )
                if bars:
                    upsert_market_bars(db_path, symbol, interval, bars)
                    update_sync_state(
                        db_path,
                        symbol,
                        interval,
                        covered_since=seed_covered,
                        has_max_history=(period == "max"),
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Initial download failed for %s (%s): %s", symbol, interval, exc)

            return load_market_bars(db_path, symbol, interval, start_date=needed_start_iso)

        # 2. Historical backfill if requested period/warmup predates stored coverage
        earliest_dt = date.fromisoformat(earliest_iso)
        covered_dt = date.fromisoformat(covered_iso) if covered_iso else earliest_dt
        needs_max_backfill = period == "max" and not has_max
        needs_range_backfill = (
            needed_start_dt is not None
            and not has_max
            and needed_start_dt < covered_dt - timedelta(days=14)
        )
        if needs_max_backfill or needs_range_backfill:
            try:
                if needs_max_backfill:
                    bars = await asyncio.to_thread(
                        _download_yf_bars_sync,
                        symbol,
                        interval,
                        period="max",
                    )
                    if bars:
                        upsert_market_bars(db_path, symbol, interval, bars)
                        state = update_sync_state(db_path, symbol, interval, has_max_history=True)
                else:
                    assert needed_start_dt is not None
                    five_y_ago = today - timedelta(days=(PERIOD_DAYS["5y"] or 1840) + max(0, extra_warmup_days))
                    backfill_start = min(needed_start_dt, five_y_ago).isoformat()
                    backfill_end = (earliest_dt + timedelta(days=7)).isoformat()
                    bars = await asyncio.to_thread(
                        _download_yf_bars_sync,
                        symbol,
                        interval,
                        start=backfill_start,
                        end=backfill_end,
                    )
                    if bars:
                        upsert_market_bars(db_path, symbol, interval, bars)
                    state = update_sync_state(
                        db_path,
                        symbol,
                        interval,
                        covered_since=backfill_start,
                    )
                latest_iso = state["latest_date"]
                last_synced = state["last_synced_at"]
            except Exception as exc:  # noqa: BLE001
                logger.warning("Backfill failed for %s (%s): %s", symbol, interval, exc)

        # 3. Incremental recent delta sync once TTL expires
        if latest_iso and needs_recent_delta_sync(latest_iso, last_synced, ttl_seconds, today=today):
            try:
                await _sync_recent_delta(db_path, symbol, interval, latest_iso)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Delta sync failed for %s (%s), serving cached bars: %s", symbol, interval, exc)

        return load_market_bars(db_path, symbol, interval, start_date=needed_start_iso)


async def sync_recent_quote_bars(
    db_path: Path,
    symbol: str,
    ttl_seconds: int = 900,
    limit: int = 2,
) -> list[dict[str, Any]]:
    """Fetch only the last ~7-10d delta for watchlist quotes, using SQLite for restarts."""
    eff_limit = max(1, int(limit))
    lock = _get_symbol_lock(symbol, "1d")
    async with lock:
        state = get_sync_state(db_path, symbol, "1d")

        if state and state["latest_date"] and not needs_recent_delta_sync(
            state["latest_date"], state["last_synced_at"], ttl_seconds
        ):
            bars = _load_recent_bars(db_path, symbol, "1d", eff_limit)
            if bars:
                return bars

        try:
            if state and state["latest_date"]:
                await _sync_recent_delta(db_path, symbol, "1d", state["latest_date"])
            else:
                bars = await asyncio.to_thread(
                    _download_yf_bars_sync,
                    symbol,
                    "1d",
                    period="1mo" if eff_limit > 2 else "10d",
                )
                if bars:
                    upsert_market_bars(db_path, symbol, "1d", bars)
                update_sync_state(db_path, symbol, "1d")
        except Exception as exc:  # noqa: BLE001
            logger.debug("Quote sync failed for %s: %s", symbol, exc)

        return _load_recent_bars(db_path, symbol, "1d", eff_limit)


async def sync_recent_quote_bars_batch(
    db_path: Path,
    symbols: list[str],
    *,
    ttl_seconds: int = 900,
    limit: int = 2,
    concurrency: int = 6,
) -> dict[str, list[dict[str, Any]]]:
    """Deduplicate symbols and fetch recent quote bars concurrently with bounded concurrency."""
    unique_symbols = list(dict.fromkeys(symbols))
    if not unique_symbols:
        return {}
    sem = asyncio.Semaphore(max(1, concurrency))

    async def _fetch_one(sym: str) -> tuple[str, list[dict[str, Any]]]:
        async with sem:
            try:
                bars = await sync_recent_quote_bars(
                    db_path,
                    sym,
                    ttl_seconds=ttl_seconds,
                    limit=limit,
                )
                return sym, bars
            except Exception as exc:  # noqa: BLE001
                logger.debug("Quote batch sync failed for %s: %s", sym, exc)
                return sym, []

    results = await asyncio.gather(*[_fetch_one(sym) for sym in unique_symbols])
    return dict(results)
