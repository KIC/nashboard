import asyncio
import csv
import io
import logging
import math
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Literal

import httpx
import pandas as pd
import yfinance as yf

from app.config import Settings, load_sp500_config
from app.db import get_conn
from app.models import (
    IndexHistoryResponse,
    Sp500HeatmapResponse,
    Sp500HistoryResponse,
    Sp500SectorSummary,
    Sp500StockDailyBar,
    Sp500StockDetailResponse,
    Sp500StockMetric,
    Sp500StreamPoint,
    Sp500StreamSeries,
    Sp500SyncStatus,
)
from app.services.http_cache import (
    BoundedPayloadCache,
    CachedJsonPayload,
    encode_json_payload,
)
from app.services.indices import (
    _build_history_response,
    _ichimoku_warmup_days,
    _normalize_interval,
)
from app.services.market_store import (
    _safe_float,
    compute_period_start_date,
    get_incremental_bars,
    load_recent_market_bars,
    needs_recent_delta_sync,
    normalize_period,
)
from app.services.perm_entropy import PE_HISTORY_BARS_NEEDED
from app.services.scheduler import is_run_stale_for_schedule

logger = logging.getLogger("nashboard.sp500")

CONSTITUENTS_CSV_URL = (
    "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
)
WIKIPEDIA_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
HTTP_HEADERS = {"User-Agent": "Nashboard/1.0 (https://github.com/KIC/nashboard)"}

SP500_SEED_START_DATE = "1995-01-01"

SP500_TIMEFRAMES: dict[str, int] = {
    "1d": 1,
    "3d": 3,
    "1w": 5,
    "2w": 10,
    "1m": 21,
    "3m": 63,
    "6m": 126,
    "1y": 252,
}

SP500_HISTORY_TIMEFRAMES: dict[str, int | None] = {
    "1w": 5,
    "2w": 10,
    "1m": 21,
    "3m": 63,
    "6m": 126,
    "1y": 252,
    "max": None,
}
SP500_HISTORY_ALIASES: dict[str, str] = {
    "3mo": "3m",
    "6mo": "6m",
    "all": "max",
}
_YEARS_RE = re.compile(r"^(\d+)y$")

_SYNC_LOCKS: dict[int, asyncio.Lock] = {}
_SYNC_IN_PROGRESS: bool = False
_CACHE_LOCK = threading.Lock()
_RANKED_CACHE: dict[
    tuple[Any, ...],
    tuple[
        dict[str, dict[str, Any]],
        list[str],
        list[Sp500StockMetric],
        list[Sp500SectorSummary],
    ],
] = {}
_RANKED_CACHE_MAX = 16
_HISTORY_CACHE: dict[tuple[Any, ...], Sp500HistoryResponse] = {}
_HISTORY_CACHE_MAX = 48
_SECTOR_DAILY_CACHE: dict[
    tuple[Any, ...],
    tuple[str, dict[str, dict[str, dict[str, float]]]],
] = {}
_SECTOR_CACHE_MAX = 24
_SP500_HTTP_CACHE = BoundedPayloadCache(max_size=64)


def clear_sp500_caches() -> None:
    """Clear in-memory S&P 500 ranked, history, sector, and HTTP payload caches."""
    from app.services.sector_rotation import clear_sector_rotation_caches

    with _CACHE_LOCK:
        _RANKED_CACHE.clear()
        _HISTORY_CACHE.clear()
        _SECTOR_DAILY_CACHE.clear()
    _SP500_HTTP_CACHE.clear()
    clear_sector_rotation_caches()


def _sync_data_version(sync_status: Sp500SyncStatus) -> tuple[Any, ...]:
    return (
        sync_status.status,
        sync_status.latest_bar_date,
        sync_status.bars_synced_at,
        sync_status.constituents_synced_at,
        sync_status.synced_symbol_count,
        sync_status.total_symbol_count,
    )


def _get_sync_lock() -> asyncio.Lock:
    loop_id = id(asyncio.get_running_loop())
    lock = _SYNC_LOCKS.get(loop_id)
    if lock is None:
        lock = asyncio.Lock()
        _SYNC_LOCKS[loop_id] = lock
    return lock


def normalize_sp500_timeframe(timeframe: str) -> tuple[str, int]:
    """Normalize timeframe query string to canonical key and trading-day count."""
    norm = SP500_HISTORY_ALIASES.get(
        (timeframe or "3d").strip().lower(),
        (timeframe or "3d").strip().lower(),
    )
    if norm in SP500_TIMEFRAMES:
        return norm, SP500_TIMEFRAMES[norm]
    return "3d", SP500_TIMEFRAMES["3d"]


def normalize_sp500_history_timeframe(
    history_timeframe: str | None,
    fallback_rank_days: int,
    stream_max_years: int = 3,
) -> tuple[str, int | None]:
    """Normalize Streamgraph history timeframe and enforce configured `stream_max_years` cap."""
    max_years = max(0, int(stream_max_years))
    cap_days: int | None = max_years * 252 if max_years > 0 else None
    cap_label = f"{max_years}y" if max_years > 0 else "all"

    if history_timeframe is None:
        days: int | None = max(21, fallback_rank_days)
        if cap_days is not None and days > cap_days:
            return cap_label, cap_days
        for key, val in SP500_HISTORY_TIMEFRAMES.items():
            if val == days:
                return key, val
        return "1m", days

    raw = history_timeframe.strip().lower()
    norm = SP500_HISTORY_ALIASES.get(raw, raw)

    req_days: int | None
    req_label: str
    if norm in SP500_HISTORY_TIMEFRAMES:
        req_days = SP500_HISTORY_TIMEFRAMES[norm]
        req_label = "all" if norm == "max" else norm
    else:
        match = _YEARS_RE.match(norm)
        if match and int(match.group(1)) >= 1:
            yrs = int(match.group(1))
            req_days = yrs * 252
            req_label = f"{yrs}y"
        else:
            req_days = SP500_HISTORY_TIMEFRAMES["3m"]
            req_label = "3m"

    if cap_days is not None and (req_days is None or req_days > cap_days):
        return cap_label, cap_days
    return req_label, req_days


def normalize_yahoo_symbol(display_symbol: str) -> str:
    """Convert standard S&P ticker (e.g. BRK.B) to Yahoo Finance symbol (BRK-B)."""
    return display_symbol.strip().upper().replace(".", "-")


def parse_constituents_csv(text: str) -> list[dict[str, str]]:
    """Parse datasets/s-and-p-500-companies CSV payload into constituent records."""
    reader = csv.DictReader(io.StringIO(text))
    items: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in reader:
        disp = str(row.get("Symbol") or "").strip().upper()
        name = str(row.get("Security") or "").strip()
        sector = str(row.get("GICS Sector") or "").strip()
        sub_ind = str(row.get("GICS Sub-Industry") or "").strip()
        if not disp or not name or not sector:
            continue
        sym = normalize_yahoo_symbol(disp)
        if sym in seen:
            continue
        seen.add(sym)
        items.append(
            {
                "symbol": sym,
                "display_symbol": disp,
                "name": name,
                "sector": sector,
                "sub_industry": sub_ind,
            }
        )
    return items


class _WikiConstituentsParser(HTMLParser):
    """Minimal stdlib parser for Wikipedia's <table id='constituents'>."""

    def __init__(self) -> None:
        super().__init__()
        self._in_table = False
        self._table_depth = 0
        self._in_row = False
        self._in_cell = False
        self._current_cell: list[str] = []
        self._current_row: list[str] = []
        self.rows: list[list[str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag == "table":
            if not self._in_table and attr_map.get("id") == "constituents":
                self._in_table = True
                self._table_depth = 1
            elif self._in_table:
                self._table_depth += 1
        elif self._in_table and self._table_depth == 1:
            if tag == "tr":
                self._in_row = True
                self._current_row = []
            elif tag in ("td", "th") and self._in_row:
                self._in_cell = True
                self._current_cell = []

    def handle_endtag(self, tag: str) -> None:
        if not self._in_table:
            return
        if tag == "table":
            self._table_depth -= 1
            if self._table_depth <= 0:
                self._in_table = False
        elif self._table_depth == 1:
            if tag in ("td", "th") and self._in_cell:
                self._in_cell = False
                self._current_row.append("".join(self._current_cell).strip())
            elif tag == "tr" and self._in_row:
                self._in_row = False
                if self._current_row:
                    self.rows.append(self._current_row)

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._current_cell.append(data)


def parse_wikipedia_constituents_html(html: str) -> list[dict[str, str]]:
    """Fallback HTML parser extracting S&P 500 constituents from Wikipedia."""
    parser = _WikiConstituentsParser()
    parser.feed(html)
    if len(parser.rows) < 2:
        return []

    headers = [h.lower() for h in parser.rows[0]]
    try:
        sym_idx = next(i for i, h in enumerate(headers) if "symbol" in h)
        sec_idx = next(i for i, h in enumerate(headers) if "security" in h)
        sector_idx = next(i for i, h in enumerate(headers) if "gics sector" in h)
        sub_idx = next(
            (i for i, h in enumerate(headers) if "sub-industry" in h), -1
        )
    except StopIteration:
        return []

    items: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in parser.rows[1:]:
        if max(sym_idx, sec_idx, sector_idx) >= len(row):
            continue
        disp = row[sym_idx].strip().upper()
        name = row[sec_idx].strip()
        sector = row[sector_idx].strip()
        sub_ind = row[sub_idx].strip() if 0 <= sub_idx < len(row) else ""
        if not disp or not name or not sector:
            continue
        sym = normalize_yahoo_symbol(disp)
        if sym in seen:
            continue
        seen.add(sym)
        items.append(
            {
                "symbol": sym,
                "display_symbol": disp,
                "name": name,
                "sector": sector,
                "sub_industry": sub_ind,
            }
        )
    return items


async def fetch_sp500_constituents() -> list[dict[str, str]]:
    """Fetch current S&P 500 constituents from datasets CSV with Wikipedia fallback."""
    async with httpx.AsyncClient(headers=HTTP_HEADERS, timeout=20.0, follow_redirects=True) as client:
        try:
            resp = await client.get(CONSTITUENTS_CSV_URL)
            resp.raise_for_status()
            parsed = parse_constituents_csv(resp.text)
            if len(parsed) >= 450:
                return parsed
        except Exception as exc:  # noqa: BLE001
            logger.warning("Primary S&P 500 CSV fetch failed (%s); trying Wikipedia", exc)

        resp = await client.get(WIKIPEDIA_SP500_URL)
        resp.raise_for_status()
        parsed = parse_wikipedia_constituents_html(resp.text)
        if not parsed:
            raise RuntimeError("Failed to parse S&P 500 constituent list from all sources")
        return parsed


def upsert_constituents(db_path: Path, items: list[dict[str, str]]) -> int:
    """Upsert active constituents and soft-deactivate removed symbols without deleting bars."""
    if not items:
        return 0
    now_iso = datetime.now(UTC).isoformat()
    active_syms = {item["symbol"] for item in items}
    rows = [
        (
            item["symbol"],
            item["display_symbol"],
            item["name"],
            item["sector"],
            item.get("sub_industry", ""),
            now_iso,
        )
        for item in items
    ]
    with get_conn(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO sp500_constituents
                (symbol, display_symbol, name, sector, sub_industry, is_active, updated_at)
            VALUES (?, ?, ?, ?, ?, 1, ?)
            ON CONFLICT(symbol) DO UPDATE SET
                display_symbol = excluded.display_symbol,
                name = excluded.name,
                sector = excluded.sector,
                sub_industry = excluded.sub_industry,
                is_active = 1,
                updated_at = excluded.updated_at
            """,
            rows,
        )
        existing = conn.execute("SELECT symbol FROM sp500_constituents WHERE is_active = 1").fetchall()
        stale = [(r["symbol"],) for r in existing if r["symbol"] not in active_syms]
        if stale:
            conn.executemany(
                "UPDATE sp500_constituents SET is_active = 0, updated_at = ? WHERE symbol = ?",
                [(now_iso, sym) for (sym,) in stale],
            )
    clear_sp500_caches()
    return len(rows)


def _fetch_single_fast_info_sync(symbol: str) -> tuple[str, float | None, float | None]:
    """Fetch (symbol, market_cap, shares_outstanding) via yfinance fast_info."""
    try:
        fi = yf.Ticker(symbol).fast_info
        mcap = _safe_float(fi.get("marketCap"))
        shares = _safe_float(fi.get("shares"))
        last_price = _safe_float(fi.get("lastPrice")) or _safe_float(fi.get("previousClose"))
        if (mcap is None or mcap <= 0) and shares and shares > 0 and last_price and last_price > 0:
            mcap = shares * last_price
        if (shares is None or shares <= 0) and mcap and mcap > 0 and last_price and last_price > 0:
            shares = mcap / last_price
        if mcap is not None and mcap <= 0:
            mcap = None
        if shares is not None and shares <= 0:
            shares = None
        return symbol, mcap, shares
    except Exception:  # noqa: BLE001
        return symbol, None, None


def _fetch_fast_info_batch_sync(
    symbols: list[str],
    max_workers: int = 8,
) -> list[tuple[str, float | None, float | None]]:
    if not symbols:
        return []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(_fetch_single_fast_info_sync, symbols))


def _extract_chunk_bars(
    df: pd.DataFrame | None,
    symbols: list[str],
) -> list[tuple[str, str, float, float, float, float, float]]:
    """Extract (symbol, bar_date, open, high, low, close, volume) rows from yf.download DataFrame."""
    if df is None or df.empty:
        return []

    rows: list[tuple[str, str, float, float, float, float, float]] = []
    is_multi = isinstance(df.columns, pd.MultiIndex)
    top_levels = set(df.columns.get_level_values(0)) if is_multi else set()

    for sym in symbols:
        if is_multi:
            if sym not in top_levels:
                continue
            sub = df[sym]
        else:
            if len(symbols) != 1:
                continue
            sub = df

        if sub is None or sub.empty:
            continue

        dedup_days: dict[str, tuple[str, str, float, float, float, float, float]] = {}
        for idx, rec in sub.iterrows():
            o = _safe_float(rec.get("Open"))
            h = _safe_float(rec.get("High"))
            low_v = _safe_float(rec.get("Low"))
            c = _safe_float(rec.get("Close"))
            v = _safe_float(rec.get("Volume")) or 0.0
            if o is None or h is None or low_v is None or c is None or c <= 0:
                continue
            day_str = pd.Timestamp(idx).strftime("%Y-%m-%d")
            dedup_days[day_str] = (
                sym,
                day_str,
                round(o, 4),
                round(h, 4),
                round(low_v, 4),
                round(c, 4),
                round(max(0.0, v), 2),
            )
        rows.extend(dedup_days.values())
    return rows


def _download_chunk_sync(
    symbols: list[str],
    start_iso: str,
) -> list[tuple[str, str, float, float, float, float, float]]:
    if not symbols:
        return []
    df = yf.download(
        symbols,
        start=start_iso,
        interval="1d",
        group_by="ticker",
        auto_adjust=False,
        progress=False,
        threads=True,
    )
    return _extract_chunk_bars(df, symbols)


def upsert_sp500_bars(
    db_path: Path,
    rows: list[tuple[str, str, float, float, float, float, float]],
    chunk_size: int = 10_000,
) -> int:
    if not rows:
        return 0
    step = max(1, chunk_size)
    sql = """
        INSERT INTO sp500_daily_bars (symbol, bar_date, open, high, low, close, volume)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(symbol, bar_date) DO UPDATE SET
            open = excluded.open,
            high = excluded.high,
            low = excluded.low,
            close = excluded.close,
            volume = excluded.volume
    """
    for i in range(0, len(rows), step):
        batch = rows[i : i + step]
        with get_conn(db_path) as conn:
            conn.executemany(sql, batch)
    clear_sp500_caches()
    return len(rows)


def _epoch_to_iso(ts: float | None) -> str | None:
    if not ts or ts <= 0:
        return None
    return datetime.fromtimestamp(ts, tz=UTC).isoformat()


def get_sp500_sync_status(db_path: Path) -> Sp500SyncStatus:
    """Read current S&P 500 sync metadata and active coverage counts from SQLite."""
    with get_conn(db_path) as conn:
        state = conn.execute(
            """
            SELECT constituents_synced_at, bars_synced_at, latest_bar_date,
                   synced_symbol_count, total_symbol_count, last_error
            FROM sp500_sync_state
            WHERE id = 1
            """
        ).fetchone()
        counts = conn.execute(
            "SELECT COUNT(*) AS total_active FROM sp500_constituents WHERE is_active = 1"
        ).fetchone()
        max_row = conn.execute("SELECT MAX(bar_date) AS latest_bar FROM sp500_daily_bars").fetchone()

        total_active = int(counts["total_active"] or 0) if counts else 0
        latest_bar = (max_row["latest_bar"] if max_row else None) or (
            state["latest_bar_date"] if state else None
        )
        sym_with_bars = int(state["synced_symbol_count"] or 0) if state else 0
        if sym_with_bars == 0 and latest_bar is not None:
            cnt_row = conn.execute(
                "SELECT COUNT(DISTINCT symbol) AS sym_with_bars FROM sp500_daily_bars"
            ).fetchone()
            sym_with_bars = int(cnt_row["sym_with_bars"] or 0) if cnt_row else 0

    if _SYNC_IN_PROGRESS:
        status_str = "syncing"
    elif sym_with_bars > 0 and total_active > 0:
        status_str = "ready"
    else:
        status_str = "empty"

    return Sp500SyncStatus(
        status=status_str,  # type: ignore[arg-type]
        constituents_synced_at=_epoch_to_iso(
            float(state["constituents_synced_at"]) if state else 0.0
        ),
        bars_synced_at=_epoch_to_iso(float(state["bars_synced_at"]) if state else 0.0),
        latest_bar_date=latest_bar,
        synced_symbol_count=sym_with_bars,
        total_symbol_count=total_active
        if total_active > 0
        else (int(state["total_symbol_count"]) if state else 0),
        last_error=state["last_error"] if state else None,
    )


def is_sp500_sync_stale(
    db_path: Path,
    refresh_hours: int,
    reference_time: str | None = None,
    timezone_name: str = "UTC",
    now: datetime | None = None,
) -> bool:
    """Return True when S&P 500 bars are missing, unbackfilled (<1995), or missed the schedule."""
    status = get_sp500_sync_status(db_path)
    if status.status == "empty" or not status.latest_bar_date:
        return True
    with get_conn(db_path) as conn:
        unbackfilled = conn.execute(
            """
            SELECT 1 FROM sp500_constituents
            WHERE is_active = 1
              AND (bars_covered_since IS NULL OR bars_covered_since > ?)
            LIMIT 1
            """,
            (SP500_SEED_START_DATE,),
        ).fetchone()
    if unbackfilled is not None:
        return True
    return is_run_stale_for_schedule(
        status.bars_synced_at,
        refresh_hours=refresh_hours,
        reference_time=reference_time,
        timezone_name=timezone_name,
        now=now,
    )


def _count_active_symbols_with_bars(conn: Any, active_symbols: list[str]) -> int:
    """Count active symbols having >= 1 bar using fast PK point lookups instead of full-table scan."""
    count = 0
    for sym in active_symbols:
        if conn.execute(
            "SELECT 1 FROM sp500_daily_bars WHERE symbol = ? LIMIT 1",
            (sym,),
        ).fetchone() is not None:
            count += 1
    return count


def _write_sync_state(
    db_path: Path,
    *,
    constituents_synced_at: float | None = None,
    bars_synced_at: float | None = None,
    last_error: str | None = None,
    clear_error: bool = False,
) -> None:
    with get_conn(db_path) as conn:
        prev = conn.execute(
            """
            SELECT constituents_synced_at, bars_synced_at, latest_bar_date,
                   synced_symbol_count, total_symbol_count, last_error
            FROM sp500_sync_state WHERE id = 1
            """
        ).fetchone()
        max_row = conn.execute("SELECT MAX(bar_date) AS latest_bar FROM sp500_daily_bars").fetchone()
        active_syms = [
            str(r["symbol"])
            for r in conn.execute(
                "SELECT symbol FROM sp500_constituents WHERE is_active = 1"
            ).fetchall()
        ]

        const_ts = (
            constituents_synced_at
            if constituents_synced_at is not None
            else (float(prev["constituents_synced_at"]) if prev else 0.0)
        )
        bars_ts = (
            bars_synced_at
            if bars_synced_at is not None
            else (float(prev["bars_synced_at"]) if prev else 0.0)
        )
        latest_bar = max_row["latest_bar"] if max_row else None
        synced_cnt = _count_active_symbols_with_bars(conn, active_syms)
        total_cnt = len(active_syms)
        err_val = None if clear_error else (last_error if last_error is not None else (prev["last_error"] if prev else None))

        conn.execute(
            """
            INSERT INTO sp500_sync_state
                (id, constituents_synced_at, bars_synced_at, latest_bar_date,
                 synced_symbol_count, total_symbol_count, last_error)
            VALUES (1, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                constituents_synced_at = excluded.constituents_synced_at,
                bars_synced_at = excluded.bars_synced_at,
                latest_bar_date = excluded.latest_bar_date,
                synced_symbol_count = excluded.synced_symbol_count,
                total_symbol_count = excluded.total_symbol_count,
                last_error = excluded.last_error
            """,
            (const_ts, bars_ts, latest_bar, synced_cnt, total_cnt, err_val),
        )


def _read_sync_bootstrap(db_path: Path) -> tuple[float, bool]:
    with get_conn(db_path) as conn:
        state_row = conn.execute(
            "SELECT constituents_synced_at FROM sp500_sync_state WHERE id = 1"
        ).fetchone()
        has_active = (
            conn.execute(
                "SELECT 1 FROM sp500_constituents WHERE is_active = 1 LIMIT 1"
            ).fetchone()
            is not None
        )
    const_synced_at = float(state_row["constituents_synced_at"]) if state_row else 0.0
    return const_synced_at, has_active


def _find_stale_meta_symbols(db_path: Path, stale_cutoff: float, force: bool) -> list[str]:
    with get_conn(db_path) as conn:
        if force:
            rows = conn.execute(
                "SELECT symbol FROM sp500_constituents WHERE is_active = 1 ORDER BY symbol"
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT symbol FROM sp500_constituents
                WHERE is_active = 1
                  AND (market_cap IS NULL OR market_cap <= 0
                       OR shares_outstanding IS NULL OR shares_outstanding <= 0
                       OR metadata_synced_at < ?)
                ORDER BY symbol
                """,
                (stale_cutoff,),
            ).fetchall()
    return [str(r["symbol"]) for r in rows]


def _update_meta_batch(
    db_path: Path,
    updates: list[tuple[float | None, float | None, float, str]],
) -> None:
    if not updates:
        return
    with get_conn(db_path) as conn:
        conn.executemany(
            """
            UPDATE sp500_constituents
            SET market_cap = COALESCE(?, market_cap),
                shares_outstanding = COALESCE(?, shares_outstanding),
                metadata_synced_at = ?
            WHERE symbol = ?
            """,
            updates,
        )


def _find_bar_sync_targets(
    db_path: Path,
) -> tuple[list[str], list[str], str | None, float]:
    """Identify seed vs delta symbols via PK index probes instead of scanning all 3M+ bars."""
    with get_conn(db_path) as conn:
        active_rows = conn.execute(
            """
            SELECT symbol, bars_covered_since
            FROM sp500_constituents
            WHERE is_active = 1
            ORDER BY symbol
            """
        ).fetchall()
        state_after = conn.execute(
            "SELECT bars_synced_at, latest_bar_date FROM sp500_sync_state WHERE id = 1"
        ).fetchone()

        need_seed: list[str] = []
        have_history: list[str] = []
        for r in active_rows:
            sym = str(r["symbol"])
            cov = r["bars_covered_since"]
            if not cov or str(cov) > SP500_SEED_START_DATE:
                need_seed.append(sym)
                continue
            has_enough = (
                conn.execute(
                    "SELECT 1 FROM sp500_daily_bars WHERE symbol = ? LIMIT 1 OFFSET 9",
                    (sym,),
                ).fetchone()
                is not None
            )
            if has_enough:
                have_history.append(sym)
            else:
                need_seed.append(sym)

    latest_global = state_after["latest_bar_date"] if state_after else None
    bars_synced_at = float(state_after["bars_synced_at"]) if state_after else 0.0
    return need_seed, have_history, latest_global, bars_synced_at


def _mark_bars_covered(db_path: Path, symbols: list[str], covered_since: str) -> None:
    if not symbols:
        return
    with get_conn(db_path) as conn:
        conn.executemany(
            "UPDATE sp500_constituents SET bars_covered_since = ? WHERE symbol = ?",
            [(covered_since, sym) for sym in symbols],
        )


def warm_sp500_caches(settings: Settings) -> None:
    """Pre-warm default 3D S&P 500 heatmap, 3M streamgraph, and Track B sector rotation caches."""
    from app.services.sector_rotation import get_sp500_sector_rotation_payload

    get_sp500_heatmap_payload(settings, timeframe="3d")
    get_sp500_history_payload(
        settings,
        timeframe="3d",
        history_timeframe="3m",
        window_days=5,
        include_sectors=False,
        include_tickers=True,
    )
    get_sp500_history_payload(
        settings,
        timeframe="3d",
        history_timeframe="3m",
        window_days=5,
        include_sectors=True,
        include_tickers=False,
    )
    get_sp500_sector_rotation_payload(settings, horizon="3m")
    get_sp500_sector_rotation_payload(settings, horizon="6m")


async def sync_sp500_data(settings: Settings, force: bool = False) -> Sp500SyncStatus:
    """Sync S&P 500 constituent list, market-cap metadata, and incremental daily OHLCV bars."""
    global _SYNC_IN_PROGRESS
    lock = _get_sync_lock()
    async with lock:
        db_path = settings.resolved_db_path
        cfg = load_sp500_config(settings)
        _SYNC_IN_PROGRESS = True
        try:
            now_ts = time.time()
            const_synced_at, has_active = await asyncio.to_thread(
                _read_sync_bootstrap, db_path
            )
            meta_ttl_sec = cfg.metadata_refresh_hours * 3600

            # 1. Constituent roster refresh
            if force or not has_active or (now_ts - const_synced_at) > meta_ttl_sec:
                try:
                    constituents = await fetch_sp500_constituents()
                    await asyncio.to_thread(upsert_constituents, db_path, constituents)
                    await asyncio.to_thread(
                        _write_sync_state,
                        db_path,
                        constituents_synced_at=time.time(),
                        clear_error=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("S&P 500 constituent sync failed: %s", exc)
                    await asyncio.to_thread(_write_sync_state, db_path, last_error=str(exc))

            # 2. Metadata (market_cap & shares_outstanding) refresh via fast_info
            stale_cutoff = time.time() - meta_ttl_sec
            meta_syms = await asyncio.to_thread(
                _find_stale_meta_symbols, db_path, stale_cutoff, force
            )
            if meta_syms:
                meta_chunk_size = 50
                for i in range(0, len(meta_syms), meta_chunk_size):
                    batch = meta_syms[i : i + meta_chunk_size]
                    results = await asyncio.to_thread(_fetch_fast_info_batch_sync, batch, 8)
                    ts_now = time.time()
                    updates: list[tuple[float | None, float | None, float, str]] = []
                    for sym, mcap, shares in results:
                        if mcap is not None or shares is not None:
                            updates.append((mcap, shares, ts_now, sym))
                    if updates:
                        await asyncio.to_thread(_update_meta_batch, db_path, updates)

            # 3. Incremental OHLCV bar sync (seeded from 1995-01-01, zero pruning)
            need_seed, have_history, latest_global, bars_synced_at = await asyncio.to_thread(
                _find_bar_sync_targets, db_path
            )

            if need_seed or have_history:
                today = date.today()
                ttl_seconds = settings.index_cache_ttl_seconds
                should_delta = bool(have_history) and (
                    force
                    or needs_recent_delta_sync(
                        latest_global, bars_synced_at, ttl_seconds, today=today, eod_only=True
                    )
                )

                if need_seed:
                    seed_chunk_size = 25
                    for i in range(0, len(need_seed), seed_chunk_size):
                        chunk = need_seed[i : i + seed_chunk_size]
                        rows = await asyncio.to_thread(
                            _download_chunk_sync, chunk, SP500_SEED_START_DATE
                        )
                        await asyncio.to_thread(upsert_sp500_bars, db_path, rows)
                        await asyncio.to_thread(
                            _mark_bars_covered, db_path, chunk, SP500_SEED_START_DATE
                        )

                if should_delta and latest_global:
                    delta_chunk_size = 100
                    delta_start = (date.fromisoformat(latest_global) - timedelta(days=5)).isoformat()
                    for i in range(0, len(have_history), delta_chunk_size):
                        chunk = have_history[i : i + delta_chunk_size]
                        rows = await asyncio.to_thread(_download_chunk_sync, chunk, delta_start)
                        await asyncio.to_thread(upsert_sp500_bars, db_path, rows)
                elif should_delta and not latest_global and have_history:
                    delta_chunk_size = 25
                    for i in range(0, len(have_history), delta_chunk_size):
                        chunk = have_history[i : i + delta_chunk_size]
                        rows = await asyncio.to_thread(
                            _download_chunk_sync, chunk, SP500_SEED_START_DATE
                        )
                        await asyncio.to_thread(upsert_sp500_bars, db_path, rows)

                await asyncio.to_thread(
                    _write_sync_state, db_path, bars_synced_at=time.time(), clear_error=True
                )

            return await asyncio.to_thread(get_sp500_sync_status, db_path)
        except Exception as exc:
            logger.exception("S&P 500 sync failed")
            await asyncio.to_thread(_write_sync_state, db_path, last_error=str(exc))
            return await asyncio.to_thread(get_sp500_sync_status, db_path)
        finally:
            _SYNC_IN_PROGRESS = False
            clear_sp500_caches()
            try:
                await asyncio.to_thread(warm_sp500_caches, settings)
            except Exception as warm_exc:  # noqa: BLE001
                logger.warning("Post-sync S&P 500 cache warm-up skipped: %s", warm_exc)


def _compute_daily_flow_records(
    bars: list[dict[str, Any]],
    market_cap: float,
    shares_outstanding: float | None,
) -> list[dict[str, Any]]:
    """Compute per-day return, USD volume, relative vol %, and signed flow % from chronological bars."""
    records: list[dict[str, Any]] = []
    for idx, bar in enumerate(bars):
        close = float(bar["close"])
        open_p = float(bar["open"])
        volume = max(0.0, float(bar["volume"]))
        prev_close = float(bars[idx - 1]["close"]) if idx > 0 else open_p
        if prev_close <= 0 or close <= 0:
            continue

        ret_pct = ((close - prev_close) / prev_close) * 100.0
        sign = 1 if close > prev_close else (-1 if close < prev_close else 0)
        dollar_vol = close * volume
        day_mcap = (shares_outstanding * close) if (shares_outstanding and shares_outstanding > 0) else market_cap
        if day_mcap <= 0:
            continue
        rel_vol_pct = (dollar_vol / day_mcap) * 100.0
        signed_flow_pct = sign * rel_vol_pct
        records.append(
            {
                "day": str(bar["bar_date"]),
                "open": open_p,
                "high": float(bar["high"]),
                "low": float(bar["low"]),
                "close": close,
                "volume": volume,
                "prev_close": prev_close,
                "sign": sign,
                "return_pct": ret_pct,
                "dollar_volume": dollar_vol,
                "rel_vol_pct": rel_vol_pct,
                "signed_flow_pct": signed_flow_pct,
            }
        )
    return records


def _load_constituents_and_bars(
    db_path: Path,
    num_days_needed: int | None,
) -> tuple[dict[str, dict[str, Any]], list[str], dict[str, list[dict[str, Any]]]]:
    """Load active constituents with market caps and bars covering `num_days_needed` + 1 prior day (or all when None)."""
    with get_conn(db_path) as conn:
        const_rows = conn.execute(
            """
            SELECT symbol, display_symbol, name, sector, sub_industry, market_cap, shares_outstanding
            FROM sp500_constituents
            WHERE is_active = 1 AND market_cap IS NOT NULL AND market_cap > 0
            ORDER BY symbol ASC
            """
        ).fetchall()

        if num_days_needed is None:
            day_rows = conn.execute(
                """
                SELECT DISTINCT bar_date
                FROM sp500_daily_bars
                ORDER BY bar_date DESC
                """
            ).fetchall()
        else:
            day_rows = conn.execute(
                """
                SELECT DISTINCT bar_date
                FROM sp500_daily_bars
                ORDER BY bar_date DESC
                LIMIT ?
                """,
                (num_days_needed + 1,),
            ).fetchall()

        all_days_desc = [r["bar_date"] for r in day_rows]
        if not const_rows or not all_days_desc:
            return {}, [], {}

        all_days = sorted(all_days_desc)
        earliest_needed = all_days[0]
        # Order by bar_date ASC so SQLite uses idx_sp500_daily_bars_date(bar_date, symbol)
        # instead of scanning the full 3M+ row primary-key index; bars_by_sym[sym] stays chronological.
        bar_rows = conn.execute(
            """
            SELECT symbol, bar_date, open, high, low, close, volume
            FROM sp500_daily_bars
            WHERE bar_date >= ?
            ORDER BY bar_date ASC
            """,
            (earliest_needed,),
        ).fetchall()

    constituents = {
        r["symbol"]: {
            "symbol": r["symbol"],
            "display_symbol": r["display_symbol"],
            "name": r["name"],
            "sector": r["sector"],
            "sub_industry": r["sub_industry"] or "",
            "market_cap": float(r["market_cap"]),
            "shares_outstanding": float(r["shares_outstanding"]) if r["shares_outstanding"] else None,
        }
        for r in const_rows
    }

    bars_by_sym: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in bar_rows:
        if r["symbol"] in constituents:
            bars_by_sym[r["symbol"]].append(dict(r))

    return constituents, all_days, bars_by_sym


def _compute_stock_metrics_for_days(
    constituents: dict[str, dict[str, Any]],
    bars_by_sym: dict[str, list[dict[str, Any]]],
    target_days: list[str],
) -> tuple[list[Sp500StockMetric], dict[str, dict[str, dict[str, Any]]]]:
    """Aggregate period metrics over `target_days` and retain per-day records per symbol."""
    target_set = set(target_days)
    raw_metrics: list[Sp500StockMetric] = []
    daily_by_sym: dict[str, dict[str, dict[str, Any]]] = {}

    for sym, info in constituents.items():
        bars = bars_by_sym.get(sym, [])
        if not bars:
            continue
        records = _compute_daily_flow_records(
            bars, info["market_cap"], info["shares_outstanding"]
        )
        if not records:
            continue

        day_map = {rec["day"]: rec for rec in records}
        daily_by_sym[sym] = day_map

        period_recs = [rec for rec in records if rec["day"] in target_set]
        if not period_recs:
            continue

        net_flow = sum(r["signed_flow_pct"] for r in period_recs)
        abs_flow = abs(net_flow)
        gross_turnover = sum(r["rel_vol_pct"] for r in period_recs)
        net_dollar = sum(r["sign"] * r["dollar_volume"] for r in period_recs)
        gross_dollar = sum(r["dollar_volume"] for r in period_recs)
        up_days = sum(1 for r in period_recs if r["sign"] > 0)
        down_days = sum(1 for r in period_recs if r["sign"] < 0)
        flat_days = sum(1 for r in period_recs if r["sign"] == 0)

        base_close = float(period_recs[0]["prev_close"])
        last_close = float(period_recs[-1]["close"])
        period_ret = ((last_close - base_close) / base_close) * 100.0 if base_close > 0 else 0.0

        has_div = (
            abs(net_flow) >= 0.5
            and abs(period_ret) >= 0.25
            and ((net_flow > 0) != (period_ret > 0))
        )

        raw_metrics.append(
            Sp500StockMetric(
                rank=0,
                symbol=sym,
                display_symbol=info["display_symbol"],
                name=info["name"],
                sector=info["sector"],
                sub_industry=info["sub_industry"],
                last_close=round(last_close, 4),
                market_cap=round(info["market_cap"], 2),
                period_return_pct=round(period_ret, 3),
                net_flow_pct=round(net_flow, 4),
                abs_flow_pct=round(abs_flow, 4),
                gross_turnover_pct=round(gross_turnover, 4),
                net_dollar_volume=round(net_dollar, 2),
                gross_dollar_volume=round(gross_dollar, 2),
                up_days=up_days,
                down_days=down_days,
                flat_days=flat_days,
                trading_days=len(period_recs),
                has_divergence=has_div,
            )
        )

    raw_metrics.sort(key=lambda m: (m.abs_flow_pct, m.gross_turnover_pct), reverse=True)
    ranked = [
        m.model_copy(update={"rank": idx + 1}) for idx, m in enumerate(raw_metrics)
    ]
    return ranked, daily_by_sym


def _get_ranked_snapshot(
    db_path: Path,
    sync_status: Sp500SyncStatus,
    norm_tf: str,
    trading_days: int,
    sector_etfs: dict[str, str],
) -> tuple[
    dict[str, dict[str, Any]],
    list[str],
    list[Sp500StockMetric],
    list[Sp500SectorSummary],
]:
    """Return cached ranked stocks and sector summaries for (db, data_version, timeframe)."""
    sector_etfs_key = tuple(sorted(sector_etfs.items()))
    cache_key = (
        str(db_path),
        _sync_data_version(sync_status),
        norm_tf,
        sector_etfs_key,
    )
    with _CACHE_LOCK:
        cached = _RANKED_CACHE.get(cache_key)
        if cached is not None:
            return cached

        constituents, all_days, bars_by_sym = _load_constituents_and_bars(
            db_path, trading_days
        )
        if not all_days or not constituents:
            empty_result: tuple[
                dict[str, dict[str, Any]],
                list[str],
                list[Sp500StockMetric],
                list[Sp500SectorSummary],
            ] = (constituents, [], [], [])
            return empty_result

        target_days = all_days[-trading_days:]
        ranked_stocks, _ = _compute_stock_metrics_for_days(
            constituents, bars_by_sym, target_days
        )

        by_sector: dict[str, list[Sp500StockMetric]] = defaultdict(list)
        for st in ranked_stocks:
            by_sector[st.sector].append(st)

        sectors: list[Sp500SectorSummary] = []
        for sec_name, sec_stocks in by_sector.items():
            cnt = len(sec_stocks)
            sectors.append(
                Sp500SectorSummary(
                    sector=sec_name,
                    etf_symbol=sector_etfs.get(sec_name),
                    stock_count=cnt,
                    total_abs_flow_pct=round(sum(s.abs_flow_pct for s in sec_stocks), 3),
                    avg_net_flow_pct=round(
                        sum(s.net_flow_pct for s in sec_stocks) / cnt, 3
                    ),
                    avg_return_pct=round(
                        sum(s.period_return_pct for s in sec_stocks) / cnt, 3
                    ),
                    net_dollar_volume=round(
                        sum(s.net_dollar_volume for s in sec_stocks), 2
                    ),
                )
            )
        sectors.sort(key=lambda s: s.total_abs_flow_pct, reverse=True)

        result = (constituents, target_days, ranked_stocks, sectors)
        if len(_RANKED_CACHE) >= _RANKED_CACHE_MAX:
            _RANKED_CACHE.pop(next(iter(_RANKED_CACHE)))
        _RANKED_CACHE[cache_key] = result
        return result


def compute_sp500_heatmap(
    settings: Settings,
    timeframe: str = "3d",
    sector: str = "ALL",
    limit: int = 0,
) -> Sp500HeatmapResponse:
    """Compute S&P 500 relative dollar-volume flow treemap/table payload from SQLite."""
    db_path = settings.resolved_db_path
    cfg = load_sp500_config(settings)
    norm_tf, trading_days = normalize_sp500_timeframe(timeframe)
    sync_status = get_sp500_sync_status(db_path)

    constituents, target_days, ranked_stocks, sectors = _get_ranked_snapshot(
        db_path, sync_status, norm_tf, trading_days, cfg.sector_etfs
    )
    if not target_days or not constituents:
        return Sp500HeatmapResponse(
            timeframe=norm_tf,
            trading_days=0,
            start_date=None,
            end_date=None,
            color_saturation_pct=cfg.color_saturation_pct,
            sectors=[],
            stocks=[],
            sync_status=sync_status,
        )

    filtered = ranked_stocks
    if sector and sector != "ALL":
        filtered = [s for s in filtered if s.sector == sector]
    if limit > 0:
        filtered = filtered[:limit]

    eff_sat = round(cfg.color_saturation_pct * math.sqrt(max(1, len(target_days))), 3)
    return Sp500HeatmapResponse(
        timeframe=norm_tf,
        trading_days=len(target_days),
        start_date=target_days[0],
        end_date=target_days[-1],
        color_saturation_pct=eff_sat,
        sectors=sectors,
        stocks=filtered,
        sync_status=sync_status,
    )


def _load_sector_daily_aggregates(
    db_path: Path,
    lag_start_date: str,
    display_start_date: str,
    sector: str = "ALL",
) -> dict[str, dict[str, dict[str, float]]]:
    """Aggregate per-(sector, day) flow & vol-weighted return directly in SQLite."""
    sector_filter_sql = "AND c.sector = ?" if sector and sector != "ALL" else ""
    params: list[Any] = [lag_start_date]
    if sector_filter_sql:
        params.append(sector)
    params.append(display_start_date)

    sql = f"""
        WITH ordered_bars AS (
            SELECT
                b.symbol,
                b.bar_date,
                b.open,
                b.close,
                b.volume,
                LAG(b.close) OVER (PARTITION BY b.symbol ORDER BY b.bar_date) AS prev_close,
                c.sector,
                c.market_cap,
                c.shares_outstanding
            FROM sp500_daily_bars b
            JOIN sp500_constituents c ON c.symbol = b.symbol
            WHERE c.is_active = 1
              AND c.market_cap IS NOT NULL AND c.market_cap > 0
              AND b.bar_date >= ?
              {sector_filter_sql}
        ),
        daily_flows AS (
            SELECT
                sector,
                bar_date,
                CASE WHEN prev_close IS NOT NULL AND prev_close > 0 THEN prev_close ELSE open END AS base_close,
                close,
                volume,
                CASE
                    WHEN shares_outstanding IS NOT NULL AND shares_outstanding > 0 THEN shares_outstanding * close
                    ELSE market_cap
                END AS day_mcap
            FROM ordered_bars
            WHERE close > 0
        ),
        per_stock AS (
            SELECT
                sector,
                bar_date,
                ((close - base_close) / base_close) * 100.0 AS ret_pct,
                CASE WHEN close > base_close THEN 1 WHEN close < base_close THEN -1 ELSE 0 END AS sign,
                (close * MAX(0.0, volume)) AS dollar_vol,
                ((close * MAX(0.0, volume)) / day_mcap) * 100.0 AS rel_vol_pct
            FROM daily_flows
            WHERE base_close > 0 AND day_mcap > 0
        )
        SELECT
            sector,
            bar_date,
            AVG(rel_vol_pct) AS avg_rel_vol,
            AVG(sign * rel_vol_pct) AS avg_signed_flow,
            SUM(rel_vol_pct * ret_pct) AS weighted_ret_sum,
            SUM(rel_vol_pct) AS rel_vol_sum,
            AVG(ret_pct) AS avg_ret,
            SUM(dollar_vol) AS tot_dollar_vol
        FROM per_stock
        WHERE bar_date >= ?
        GROUP BY sector, bar_date
        ORDER BY sector ASC, bar_date ASC
    """
    with get_conn(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()

    out: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for r in rows:
        rel_sum = float(r["rel_vol_sum"] or 0.0)
        avg_ret = (
            float(r["weighted_ret_sum"]) / rel_sum
            if rel_sum > 0
            else float(r["avg_ret"] or 0.0)
        )
        out[str(r["sector"])][str(r["bar_date"])] = {
            "rel_vol_pct": float(r["avg_rel_vol"] or 0.0),
            "signed_flow_pct": float(r["avg_signed_flow"] or 0.0),
            "return_pct": avg_ret,
            "dollar_volume": float(r["tot_dollar_vol"] or 0.0),
        }
    return out


def _build_stream_points(
    calc_days: list[str],
    display_indices: list[int],
    day_map: dict[str, dict[str, Any]],
    win_n: int,
) -> list[Sp500StreamPoint]:
    """Compute rolling MA streamgraph points in O(len(calc_days)) using prefix sums."""
    n_calc = len(calc_days)
    pref_cnt = [0] * (n_calc + 1)
    pref_rel = [0.0] * (n_calc + 1)
    pref_signed = [0.0] * (n_calc + 1)
    pref_ret = [0.0] * (n_calc + 1)
    pref_wret = [0.0] * (n_calc + 1)

    for i, day_str in enumerate(calc_days):
        rec = day_map.get(day_str)
        if rec is not None:
            rel_v = float(rec["rel_vol_pct"])
            ret_v = float(rec["return_pct"])
            pref_cnt[i + 1] = pref_cnt[i] + 1
            pref_rel[i + 1] = pref_rel[i] + rel_v
            pref_signed[i + 1] = pref_signed[i] + float(rec["signed_flow_pct"])
            pref_ret[i + 1] = pref_ret[i] + ret_v
            pref_wret[i + 1] = pref_wret[i] + rel_v * ret_v
        else:
            pref_cnt[i + 1] = pref_cnt[i]
            pref_rel[i + 1] = pref_rel[i]
            pref_signed[i + 1] = pref_signed[i]
            pref_ret[i + 1] = pref_ret[i]
            pref_wret[i + 1] = pref_wret[i]

    points: list[Sp500StreamPoint] = []
    for idx in display_indices:
        day_str = calc_days[idx]
        win_start = max(0, idx - win_n + 1)
        end = idx + 1
        cnt = pref_cnt[end] - pref_cnt[win_start]

        cur_rec = day_map.get(day_str)
        raw_rel = float(cur_rec["rel_vol_pct"]) if cur_rec else 0.0
        raw_signed = float(cur_rec["signed_flow_pct"]) if cur_rec else 0.0
        raw_ret = float(cur_rec["return_pct"]) if cur_rec else 0.0
        dollar_vol = float(cur_rec["dollar_volume"]) if cur_rec else 0.0

        if cnt > 0:
            rel_sum = pref_rel[end] - pref_rel[win_start]
            ma_rel = rel_sum / cnt
            ma_signed = (pref_signed[end] - pref_signed[win_start]) / cnt
            if rel_sum > 1e-12:
                ma_ret = (pref_wret[end] - pref_wret[win_start]) / rel_sum
            else:
                ma_ret = (pref_ret[end] - pref_ret[win_start]) / cnt
        else:
            ma_rel = 0.0
            ma_signed = 0.0
            ma_ret = 0.0

        points.append(
            Sp500StreamPoint(
                day=day_str,
                raw_rel_vol_pct=round(raw_rel, 4),
                ma_rel_vol_pct=round(ma_rel, 4),
                raw_signed_flow_pct=round(raw_signed, 4),
                ma_signed_flow_pct=round(ma_signed, 4),
                raw_return_pct=round(raw_ret, 3),
                ma_return_pct=round(ma_ret, 3),
                dollar_volume=round(dollar_vol, 2),
            )
        )
    return points


def compute_sp500_history(
    settings: Settings,
    timeframe: str = "3d",
    window_days: int = 5,
    sector: str = "ALL",
    tickers: list[str] | None = None,
    max_tickers: int | None = None,
    history_timeframe: str | None = None,
    include_sectors: bool = True,
    include_tickers: bool = True,
) -> Sp500HistoryResponse:
    """Compute moving-average flow streamgraph series for top-N stocks and GICS sectors."""
    db_path = settings.resolved_db_path
    cfg = load_sp500_config(settings)
    norm_tf, rank_days = normalize_sp500_timeframe(timeframe)
    norm_hist_tf, history_k = normalize_sp500_history_timeframe(
        history_timeframe, rank_days, stream_max_years=cfg.stream_max_years
    )
    win_n = max(1, min(30, int(window_days)))
    eff_max_tickers = cfg.history_max_tickers if max_tickers is None else max_tickers
    sync_status = get_sp500_sync_status(db_path)
    data_version = _sync_data_version(sync_status)
    norm_req_syms = tuple(normalize_yahoo_symbol(t) for t in (tickers or []) if t.strip())
    sector_etfs_key = tuple(sorted(cfg.sector_etfs.items()))
    hist_cache_key = (
        str(db_path),
        data_version,
        norm_tf,
        norm_hist_tf,
        win_n,
        sector,
        norm_req_syms,
        eff_max_tickers,
        include_sectors,
        include_tickers,
        cfg.color_saturation_pct,
        cfg.stream_max_years,
        sector_etfs_key,
    )
    with _CACHE_LOCK:
        cached_hist = _HISTORY_CACHE.get(hist_cache_key)
        if cached_hist is not None:
            return cached_hist

    # 1. Reuse shared cached ranking snapshot across heatmap & streamgraph
    rank_constituents, rank_target_days, ranked_stocks, _ = _get_ranked_snapshot(
        db_path, sync_status, norm_tf, rank_days, cfg.sector_etfs
    )
    if not rank_target_days or not rank_constituents:
        return Sp500HistoryResponse(
            timeframe=norm_tf,
            history_timeframe=norm_hist_tf,
            history_trading_days=0,
            window_days=win_n,
            sector=sector,
            color_saturation_pct=cfg.color_saturation_pct,
            days=[],
            ticker_series=[],
            sector_series=[],
            sync_status=sync_status,
        )

    scoped_stocks = (
        [s for s in ranked_stocks if s.sector == sector]
        if sector and sector != "ALL"
        else ranked_stocks
    )
    stock_by_sym = {s.symbol: s for s in ranked_stocks}

    if norm_req_syms:
        selected_stocks = [stock_by_sym[s] for s in norm_req_syms if s in stock_by_sym]
    else:
        cap = 25 if eff_max_tickers <= 0 else eff_max_tickers
        selected_stocks = scoped_stocks[:cap]

    # 2. Fetch distinct trading dates covering up to 30d MA warmup + 1 LAG day for sector cache reuse
    with get_conn(db_path) as conn:
        if history_k is None:
            day_rows = conn.execute(
                "SELECT DISTINCT bar_date FROM sp500_daily_bars ORDER BY bar_date DESC"
            ).fetchall()
        else:
            day_rows = conn.execute(
                "SELECT DISTINCT bar_date FROM sp500_daily_bars ORDER BY bar_date DESC LIMIT ?",
                (history_k + 31,),
            ).fetchall()

    all_days_desc = [r["bar_date"] for r in day_rows]
    if not all_days_desc:
        return Sp500HistoryResponse(
            timeframe=norm_tf,
            history_timeframe=norm_hist_tf,
            history_trading_days=0,
            window_days=win_n,
            sector=sector,
            color_saturation_pct=cfg.color_saturation_pct,
            days=[],
            ticker_series=[],
            sector_series=[],
            sync_status=sync_status,
        )

    max_days_loaded = sorted(all_days_desc)
    broad_lag_start = max_days_loaded[0]
    if history_k is None:
        display_days = max_days_loaded
        calc_days = max_days_loaded
        lag_start_date = broad_lag_start
    else:
        display_days = max_days_loaded[-min(history_k, len(max_days_loaded)) :]
        calc_count = min(len(max_days_loaded), len(display_days) + win_n)
        calc_days = max_days_loaded[-calc_count:]
        lag_idx = max(0, len(max_days_loaded) - calc_count - 1)
        lag_start_date = max_days_loaded[lag_idx]

    day_index_map = {d: i for i, d in enumerate(calc_days)}
    display_indices = [day_index_map[d] for d in display_days]

    # 3. Query daily bars ONLY for selected top-N / focused tickers (skip when include_tickers=False)
    ticker_series: list[Sp500StreamSeries] = []
    if include_tickers and selected_stocks:
        selected_syms = [s.symbol for s in selected_stocks]
        sel_bars_by_sym: dict[str, list[dict[str, Any]]] = defaultdict(list)
        placeholders = ",".join("?" for _ in selected_syms)
        with get_conn(db_path) as conn:
            bar_rows = conn.execute(
                f"""
                SELECT symbol, bar_date, open, high, low, close, volume
                FROM sp500_daily_bars
                WHERE symbol IN ({placeholders}) AND bar_date >= ?
                ORDER BY symbol ASC, bar_date ASC
                """,
                [*selected_syms, lag_start_date],
            ).fetchall()
        for r in bar_rows:
            sel_bars_by_sym[r["symbol"]].append(dict(r))

        for st in selected_stocks:
            info = rank_constituents.get(st.symbol)
            if not info:
                continue
            records = _compute_daily_flow_records(
                sel_bars_by_sym.get(st.symbol, []),
                info["market_cap"],
                info["shares_outstanding"],
            )
            day_map = {rec["day"]: rec for rec in records}
            points = _build_stream_points(calc_days, display_indices, day_map, win_n)

            ticker_series.append(
                Sp500StreamSeries(
                    key=st.symbol,
                    label=st.display_symbol,
                    sector=st.sector,
                    rank=st.rank,
                    net_flow_pct=st.net_flow_pct,
                    abs_flow_pct=st.abs_flow_pct,
                    period_return_pct=st.period_return_pct,
                    points=points,
                )
            )

    # 4. Sector-level streamgraph series computed cleanly via SQLite CTE (cached across MA windows & spans)
    sector_series: list[Sp500StreamSeries] = []
    if include_sectors:
        sector_stocks: dict[str, list[Sp500StockMetric]] = defaultdict(list)
        for st in scoped_stocks:
            sector_stocks[st.sector].append(st)

        sector_daily_map: dict[str, dict[str, dict[str, float]]] | None = None
        with _CACHE_LOCK:
            for (c_db, c_ver, _c_hist_tf, c_sec), (
                covered_display_start,
                cached_map,
            ) in _SECTOR_DAILY_CACHE.items():
                if (
                    c_db == str(db_path)
                    and c_ver == data_version
                    and c_sec == sector
                    and covered_display_start <= calc_days[0]
                ):
                    sector_daily_map = cached_map
                    break

        if sector_daily_map is None:
            broad_display_start = (
                max_days_loaded[1] if len(max_days_loaded) > 1 else max_days_loaded[0]
            )
            computed_map = _load_sector_daily_aggregates(
                db_path,
                lag_start_date=broad_lag_start,
                display_start_date=broad_display_start,
                sector=sector,
            )
            sec_cache_key = (str(db_path), data_version, norm_hist_tf, sector)
            with _CACHE_LOCK:
                if len(_SECTOR_DAILY_CACHE) >= _SECTOR_CACHE_MAX:
                    _SECTOR_DAILY_CACHE.pop(next(iter(_SECTOR_DAILY_CACHE)))
                _SECTOR_DAILY_CACHE[sec_cache_key] = (broad_display_start, computed_map)
            sector_daily_map = computed_map

        for sec_name, sec_list in sorted(
            sector_stocks.items(),
            key=lambda kv: sum(s.abs_flow_pct for s in kv[1]),
            reverse=True,
        ):
            sec_daily = sector_daily_map.get(sec_name, {})
            points = _build_stream_points(calc_days, display_indices, sec_daily, win_n)

            avg_net_flow = sum(s.net_flow_pct for s in sec_list) / len(sec_list)
            avg_abs_flow = abs(avg_net_flow)
            avg_ret_period = sum(s.period_return_pct for s in sec_list) / len(sec_list)
            sector_series.append(
                Sp500StreamSeries(
                    key=sec_name,
                    label=sec_name,
                    sector=sec_name,
                    etf_symbol=cfg.sector_etfs.get(sec_name),
                    rank=None,
                    net_flow_pct=round(avg_net_flow, 3),
                    abs_flow_pct=round(avg_abs_flow, 3),
                    period_return_pct=round(avg_ret_period, 3),
                    points=points,
                )
            )

    response = Sp500HistoryResponse(
        timeframe=norm_tf,
        history_timeframe=norm_hist_tf,
        history_trading_days=len(display_days),
        window_days=win_n,
        sector=sector,
        color_saturation_pct=cfg.color_saturation_pct,
        days=display_days,
        ticker_series=ticker_series,
        sector_series=sector_series,
        sync_status=sync_status,
    )
    with _CACHE_LOCK:
        if len(_HISTORY_CACHE) >= _HISTORY_CACHE_MAX:
            _HISTORY_CACHE.pop(next(iter(_HISTORY_CACHE)))
        _HISTORY_CACHE[hist_cache_key] = response
    return response


def get_sp500_heatmap_payload(
    settings: Settings,
    timeframe: str = "3d",
    sector: str = "ALL",
    limit: int = 0,
) -> CachedJsonPayload:
    """Return pre-serialized/gzipped S&P 500 heatmap payload from cache or compute."""
    db_path = settings.resolved_db_path
    cfg = load_sp500_config(settings)
    norm_tf, _ = normalize_sp500_timeframe(timeframe)
    sync_status = get_sp500_sync_status(db_path)
    key = (
        "heatmap",
        str(db_path),
        _sync_data_version(sync_status),
        cfg.color_saturation_pct,
        tuple(sorted(cfg.sector_etfs.items())),
        norm_tf,
        sector,
        limit,
    )
    cached = _SP500_HTTP_CACHE.get(key)
    if cached is not None:
        return cached
    payload = encode_json_payload(
        compute_sp500_heatmap(settings, timeframe=timeframe, sector=sector, limit=limit)
    )
    _SP500_HTTP_CACHE.set(key, payload)
    return payload


def get_sp500_history_payload(
    settings: Settings,
    timeframe: str = "3d",
    window_days: int = 5,
    sector: str = "ALL",
    tickers: list[str] | None = None,
    max_tickers: int | None = None,
    history_timeframe: str | None = None,
    include_sectors: bool = True,
    include_tickers: bool = True,
) -> CachedJsonPayload:
    """Return pre-serialized/gzipped S&P 500 history payload from cache or compute."""
    db_path = settings.resolved_db_path
    cfg = load_sp500_config(settings)
    norm_tf, rank_days = normalize_sp500_timeframe(timeframe)
    norm_hist_tf, _ = normalize_sp500_history_timeframe(
        history_timeframe, rank_days, stream_max_years=cfg.stream_max_years
    )
    win_n = max(1, min(30, int(window_days)))
    eff_max_tickers = cfg.history_max_tickers if max_tickers is None else max_tickers
    sync_status = get_sp500_sync_status(db_path)
    norm_req_syms = tuple(normalize_yahoo_symbol(t) for t in (tickers or []) if t.strip())
    key = (
        "history",
        str(db_path),
        _sync_data_version(sync_status),
        cfg.color_saturation_pct,
        cfg.stream_max_years,
        tuple(sorted(cfg.sector_etfs.items())),
        norm_tf,
        norm_hist_tf,
        win_n,
        sector,
        norm_req_syms,
        eff_max_tickers,
        include_sectors,
        include_tickers,
    )
    cached = _SP500_HTTP_CACHE.get(key)
    if cached is not None:
        return cached
    payload = encode_json_payload(
        compute_sp500_history(
            settings,
            timeframe=timeframe,
            window_days=window_days,
            sector=sector,
            tickers=tickers,
            max_tickers=max_tickers,
            history_timeframe=history_timeframe,
            include_sectors=include_sectors,
            include_tickers=include_tickers,
        )
    )
    _SP500_HTTP_CACHE.set(key, payload)
    return payload


def get_sp500_stock_detail(
    settings: Settings,
    symbol: str,
    timeframe: str = "3d",
) -> Sp500StockDetailResponse:
    """Return period summary and daily flow bars for a single whitelisted S&P 500 symbol."""
    db_path = settings.resolved_db_path
    cfg = load_sp500_config(settings)
    norm_tf, trading_days = normalize_sp500_timeframe(timeframe)
    req_sym = normalize_yahoo_symbol(symbol)

    with get_conn(db_path) as conn:
        const = conn.execute(
            """
            SELECT symbol, display_symbol, name, sector, sub_industry, market_cap, shares_outstanding
            FROM sp500_constituents
            WHERE UPPER(symbol) = ? OR UPPER(display_symbol) = ?
            LIMIT 1
            """,
            (req_sym, symbol.strip().upper()),
        ).fetchone()
        if const is None:
            raise KeyError(f"Unknown S&P 500 symbol: {symbol}")

    canonical_sym = str(const["symbol"])
    sync_status = get_sp500_sync_status(db_path)
    constituents, target_days, ranked, _ = _get_ranked_snapshot(
        db_path, sync_status, norm_tf, trading_days, cfg.sector_etfs
    )
    stock_metric = next((m for m in ranked if m.symbol == canonical_sym), None)

    # Query bars only for this single symbol via primary-key index
    with get_conn(db_path) as conn:
        if target_days:
            sym_bars = conn.execute(
                """
                SELECT symbol, bar_date, open, high, low, close, volume
                FROM sp500_daily_bars
                WHERE symbol = ? AND bar_date <= ?
                ORDER BY bar_date DESC
                LIMIT ?
                """,
                (canonical_sym, target_days[-1], trading_days + 1),
            ).fetchall()
        else:
            sym_bars = conn.execute(
                """
                SELECT symbol, bar_date, open, high, low, close, volume
                FROM sp500_daily_bars
                WHERE symbol = ?
                ORDER BY bar_date DESC
                LIMIT ?
                """,
                (canonical_sym, trading_days + 1),
            ).fetchall()

    sym_bar_list = [dict(r) for r in reversed(sym_bars)]
    if not target_days and sym_bar_list:
        target_days = sorted({str(r["bar_date"]) for r in sym_bar_list})[-trading_days:]

    info = constituents.get(canonical_sym)
    mcap = (
        info["market_cap"]
        if info is not None
        else float(const["market_cap"] or 0.0)
    )
    shares = (
        info["shares_outstanding"]
        if info is not None
        else (
            float(const["shares_outstanding"])
            if const["shares_outstanding"]
            else None
        )
    )
    records = _compute_daily_flow_records(sym_bar_list, mcap, shares) if mcap > 0 else []
    day_map = {rec["day"]: rec for rec in records}

    if stock_metric is None:
        stock_metric = Sp500StockMetric(
            rank=0,
            symbol=canonical_sym,
            display_symbol=const["display_symbol"],
            name=const["name"],
            sector=const["sector"],
            sub_industry=const["sub_industry"] or "",
            last_close=0.0,
            market_cap=float(const["market_cap"] or 0.0),
            period_return_pct=0.0,
            net_flow_pct=0.0,
            abs_flow_pct=0.0,
            gross_turnover_pct=0.0,
            net_dollar_volume=0.0,
            gross_dollar_volume=0.0,
            up_days=0,
            down_days=0,
            flat_days=0,
            trading_days=0,
            has_divergence=False,
        )

    daily_bars: list[Sp500StockDailyBar] = []
    for d in reversed(target_days):
        rec = day_map.get(d)
        if not rec:
            continue
        daily_bars.append(
            Sp500StockDailyBar(
                day=d,
                open=round(float(rec["open"]), 4),
                high=round(float(rec["high"]), 4),
                low=round(float(rec["low"]), 4),
                close=round(float(rec["close"]), 4),
                volume=round(float(rec["volume"]), 2),
                return_pct=round(float(rec["return_pct"]), 3),
                dollar_volume=round(float(rec["dollar_volume"]), 2),
                rel_vol_pct=round(float(rec["rel_vol_pct"]), 4),
                signed_flow_pct=round(float(rec["signed_flow_pct"]), 4),
            )
        )

    return Sp500StockDetailResponse(
        stock=stock_metric,
        timeframe=norm_tf,
        bars=daily_bars,
    )


def _resample_daily_to_weekly(bars: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate chronological daily OHLCV bars into ISO-week (Monday-keyed) bars."""
    if not bars:
        return []
    weekly: list[dict[str, Any]] = []
    cur_week: str | None = None
    cur_bar: dict[str, Any] | None = None

    for b in bars:
        dt = date.fromisoformat(str(b["time"]))
        week_key = (dt - timedelta(days=dt.weekday())).isoformat()
        if week_key != cur_week:
            if cur_bar is not None:
                weekly.append(cur_bar)
            cur_week = week_key
            cur_bar = {
                "time": week_key,
                "open": float(b["open"]),
                "high": float(b["high"]),
                "low": float(b["low"]),
                "close": float(b["close"]),
                "volume": float(b.get("volume", 0.0) or 0.0),
            }
        else:
            assert cur_bar is not None
            cur_bar["high"] = max(cur_bar["high"], float(b["high"]))
            cur_bar["low"] = min(cur_bar["low"], float(b["low"]))
            cur_bar["close"] = float(b["close"])
            cur_bar["volume"] += float(b.get("volume", 0.0) or 0.0)

    if cur_bar is not None:
        weekly.append(cur_bar)
    return weekly


def _load_sp500_stock_bars_sync(
    db_path: Path,
    symbol: str,
    display_start_iso: str | None,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    req_sym = normalize_yahoo_symbol(symbol)
    with get_conn(db_path) as conn:
        const = conn.execute(
            """
            SELECT symbol, display_symbol, name, sector
            FROM sp500_constituents
            WHERE UPPER(symbol) = ? OR UPPER(display_symbol) = ?
            LIMIT 1
            """,
            (req_sym, symbol.strip().upper()),
        ).fetchone()
        if const is None:
            raise KeyError(f"Unknown S&P 500 symbol: {symbol}")

        canonical_sym = str(const["symbol"])
        if display_start_iso:
            rows = conn.execute(
                """
                SELECT bar_date, open, high, low, close, volume
                FROM sp500_daily_bars
                WHERE symbol = ? AND bar_date >= ?
                ORDER BY bar_date ASC
                """,
                (canonical_sym, display_start_iso),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT bar_date, open, high, low, close, volume
                FROM sp500_daily_bars
                WHERE symbol = ?
                ORDER BY bar_date ASC
                """,
                (canonical_sym,),
            ).fetchall()

    meta = {
        "symbol": canonical_sym,
        "display_symbol": str(const["display_symbol"]),
        "name": str(const["name"]),
        "sector": str(const["sector"]),
    }
    raw_bars = [
        {
            "time": r["bar_date"],
            "open": float(r["open"]),
            "high": float(r["high"]),
            "low": float(r["low"]),
            "close": float(r["close"]),
            "volume": float(r["volume"]),
        }
        for r in rows
    ]
    return meta, raw_bars


def _load_recent_sp500_daily_bars_sync(
    db_path: Path,
    canonical_symbol: str,
    limit: int = 600,
) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT bar_date, open, high, low, close, volume
            FROM sp500_daily_bars
            WHERE symbol = ?
            ORDER BY bar_date DESC
            LIMIT ?
            """,
            (canonical_symbol, limit),
        ).fetchall()
    return [
        {
            "time": r["bar_date"],
            "open": float(r["open"]),
            "high": float(r["high"]),
            "low": float(r["low"]),
            "close": float(r["close"]),
            "volume": float(r["volume"]),
        }
        for r in reversed(rows)
    ]


async def get_sp500_stock_history(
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
    """Return candlestick, Ichimoku, and up-bar stats for a whitelisted S&P 500 symbol."""
    db_path = settings.resolved_db_path
    norm_period = normalize_period(period)
    norm_interval = _normalize_interval(interval)
    extra_warmup_days = _ichimoku_warmup_days(
        tenkan, kijun, senkou_b, displacement, norm_interval
    )
    display_start_iso, needed_start_iso = compute_period_start_date(
        norm_period, extra_warmup_days=extra_warmup_days
    )

    meta, raw_bars = await asyncio.to_thread(
        _load_sp500_stock_bars_sync, db_path, symbol, needed_start_iso
    )
    daily_source_bars = raw_bars
    if raw_bars and norm_interval == "1wk":
        raw_bars = _resample_daily_to_weekly(raw_bars)

    if not raw_bars:
        raw_bars = await get_incremental_bars(
            db_path,
            symbol=meta["symbol"],
            period=norm_period,
            interval=norm_interval,
            ttl_seconds=settings.index_cache_ttl_seconds,
            extra_warmup_days=extra_warmup_days,
        )
        if norm_interval == "1d":
            daily_source_bars = raw_bars

    pe50_bars: list[dict[str, Any]] | None = None
    if daily_source_bars and len(daily_source_bars) >= PE_HISTORY_BARS_NEEDED:
        pe50_bars = daily_source_bars
    else:
        recent_daily = await asyncio.to_thread(
            _load_recent_sp500_daily_bars_sync, db_path, meta["symbol"], 600
        )
        if not recent_daily:
            recent_daily = await asyncio.to_thread(
                load_recent_market_bars, db_path, meta["symbol"], "1d", 600
            )
        if recent_daily and (
            norm_interval != "1d" or len(recent_daily) >= len(daily_source_bars or [])
        ):
            pe50_bars = recent_daily
        elif daily_source_bars:
            pe50_bars = daily_source_bars

    return _build_history_response(
        raw_bars or [],
        symbol=meta["display_symbol"],
        name=meta["name"],
        region=meta["sector"],
        currency="USD",
        period=norm_period,
        interval=norm_interval,
        percentile=percentile,
        return_mode=return_mode,
        tenkan=tenkan,
        kijun=kijun,
        senkou_b=senkou_b,
        displacement=displacement,
        display_start_iso=display_start_iso,
        pe50_bars=pe50_bars,
    )


def resolve_sector_etf(
    sector_or_ticker: str,
    sector_etfs: dict[str, str],
) -> tuple[str, str]:
    """Resolve a sector name or configured ETF ticker to `(canonical_sector, etf_symbol)`."""
    needle = sector_or_ticker.strip().lower()
    if not needle:
        raise KeyError(f"Unknown S&P 500 sector: {sector_or_ticker}")
    for sec, etf in sector_etfs.items():
        if sec.lower() == needle:
            return sec, etf
    for sec, etf in sector_etfs.items():
        if etf.lower() == needle:
            return sec, etf
    raise KeyError(f"Unknown S&P 500 sector: {sector_or_ticker}")


async def get_sp500_sector_etf_history(
    settings: Settings,
    sector: str,
    period: str = "1y",
    interval: str = "1d",
    percentile: float = 95.0,
    return_mode: Literal["close_to_close", "open_to_close"] = "open_to_close",
    tenkan: int = 9,
    kijun: int = 26,
    senkou_b: int = 52,
    displacement: int = 26,
) -> IndexHistoryResponse:
    """Return candlestick, Ichimoku, and up-bar stats for a whitelisted GICS sector ETF."""
    cfg = load_sp500_config(settings)
    canonical_sector, etf_symbol = resolve_sector_etf(sector, cfg.sector_etfs)
    norm_period = normalize_period(period)
    norm_interval = _normalize_interval(interval)
    extra_warmup_days = _ichimoku_warmup_days(
        tenkan, kijun, senkou_b, displacement, norm_interval
    )
    display_start_iso, _ = compute_period_start_date(
        norm_period, extra_warmup_days=extra_warmup_days
    )

    raw_bars = await get_incremental_bars(
        settings.resolved_db_path,
        symbol=etf_symbol,
        period=norm_period,
        interval=norm_interval,
        ttl_seconds=settings.index_cache_ttl_seconds,
        extra_warmup_days=extra_warmup_days,
    )

    pe50_bars: list[dict[str, Any]] | None = None
    if norm_interval == "1d" and raw_bars and len(raw_bars) >= PE_HISTORY_BARS_NEEDED:
        pe50_bars = raw_bars
    else:
        recent_daily = await asyncio.to_thread(
            load_recent_market_bars,
            settings.resolved_db_path,
            etf_symbol,
            "1d",
            600,
        )
        if recent_daily and (norm_interval != "1d" or len(recent_daily) >= len(raw_bars or [])):
            pe50_bars = recent_daily

    return _build_history_response(
        raw_bars or [],
        symbol=etf_symbol,
        name=f"{canonical_sector} Sector ETF",
        region=canonical_sector,
        currency="USD",
        period=norm_period,
        interval=norm_interval,
        percentile=percentile,
        return_mode=return_mode,
        tenkan=tenkan,
        kijun=kijun,
        senkou_b=senkou_b,
        displacement=displacement,
        display_start_iso=display_start_iso,
        pe50_bars=pe50_bars,
    )
