import asyncio
import csv
import io
import logging
import math
import re
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np

from app.config import Settings
from app.db import get_conn
from app.models import (
    FuturesCurvePoint,
    TermStructurePoint,
    VolatilityDailyPoint,
    VolatilityOverviewResponse,
    VolatilitySummary,
    VvixPoint,
)
from app.services.market_store import (
    VALID_PERIODS,
    compute_period_start_date,
    get_incremental_bars,
    needs_recent_delta_sync,
    normalize_period,
)

logger = logging.getLogger("nashboard.volatility")

VALID_VOL_PERIODS = VALID_PERIODS
VX_HISTORY_START_DATE = "2004-05-01"
CBOE_VX_CSV_TEMPLATE = (
    "https://cdn.cboe.com/data/us/futures/market_statistics/historical_data/VX/VX_{expiry}.csv"
)
_LABEL_PAREN_RE = re.compile(r"\(([^)]+)\)")
_VX_SYNC_LOCKS: dict[int, asyncio.Lock] = {}


def _get_vx_lock() -> asyncio.Lock:
    loop_id = id(asyncio.get_running_loop())
    lock = _VX_SYNC_LOCKS.get(loop_id)
    if lock is None:
        lock = asyncio.Lock()
        _VX_SYNC_LOCKS[loop_id] = lock
    return lock


def _third_friday(year: int, month: int) -> date:
    first = date(year, month, 1)
    offset = (4 - first.weekday()) % 7  # Friday == 4
    return first + timedelta(days=offset + 14)


def _add_months(year: int, month: int, delta: int) -> tuple[int, int]:
    total = (year * 12 + (month - 1)) + delta
    return total // 12, (total % 12) + 1


def vx_expiry_candidates(year: int, month: int) -> list[date]:
    """Return likely CBOE VX settlement dates (standard Wed, then holiday-shifted Tue)."""
    ny, nm = _add_months(year, month, 1)
    wed = _third_friday(ny, nm) - timedelta(days=30)
    return [wed, wed - timedelta(days=1)]


def _clean_contract_label(raw: str, expiry_iso: str) -> str:
    text = (raw or "").strip()
    m = _LABEL_PAREN_RE.search(text)
    if m:
        return m.group(1).strip()
    if text:
        return text
    try:
        dt = date.fromisoformat(expiry_iso)
        return dt.strftime("%b %Y")
    except ValueError:
        return expiry_iso


def _parse_optional_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except (TypeError, ValueError):
        return None


def compute_spy_vix_correlation(
    spy_bars: list[dict[str, Any]],
    vix_bars: list[dict[str, Any]],
    window: int = 20,
) -> list[VolatilityDailyPoint]:
    """Compute SPY % return, VIX point change, and rolling Pearson correlation."""
    spy_map = {b["time"]: float(b["close"]) for b in spy_bars if b.get("close") is not None}
    vix_map = {b["time"]: float(b["close"]) for b in vix_bars if b.get("close") is not None}
    common_dates = sorted(set(spy_map.keys()) & set(vix_map.keys()))
    if not common_dates:
        return []

    win = max(2, int(window))
    spy_rets: list[float | None] = [None] * len(common_dates)
    vix_chgs: list[float | None] = [None] * len(common_dates)

    for i in range(1, len(common_dates)):
        prev_spy = spy_map[common_dates[i - 1]]
        curr_spy = spy_map[common_dates[i]]
        prev_vix = vix_map[common_dates[i - 1]]
        curr_vix = vix_map[common_dates[i]]
        if prev_spy > 0:
            spy_rets[i] = ((curr_spy - prev_spy) / prev_spy) * 100.0
        vix_chgs[i] = curr_vix - prev_vix

    out: list[VolatilityDailyPoint] = []
    for i, day in enumerate(common_dates):
        r_corr: float | None = None
        if i >= win:
            x_slice = spy_rets[i - win + 1 : i + 1]
            y_slice = vix_chgs[i - win + 1 : i + 1]
            if all(v is not None for v in x_slice) and all(v is not None for v in y_slice):
                xs = np.array(x_slice, dtype=float)
                ys = np.array(y_slice, dtype=float)
                x_centered = xs - xs.mean()
                y_centered = ys - ys.mean()
                denom = float(np.sqrt(np.dot(x_centered, x_centered) * np.dot(y_centered, y_centered)))
                if denom > 1e-12:
                    raw_r = float(np.dot(x_centered, y_centered) / denom)
                    raw_r = max(-1.0, min(1.0, raw_r))
                    r_corr = round(raw_r, 4)

        out.append(
            VolatilityDailyPoint(
                time=day,
                spy_close=round(spy_map[day], 4),
                spy_return_pct=round(spy_rets[i], 4) if spy_rets[i] is not None else None,
                vix_close=round(vix_map[day], 4),
                vix_change=round(vix_chgs[i], 4) if vix_chgs[i] is not None else None,
                rolling_corr=r_corr,
            )
        )
    return out


def parse_vx_csv(csv_text: str, expiry_iso: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    reader = csv.DictReader(io.StringIO(csv_text))
    for item in reader:
        trade_date = (item.get("Trade Date") or "").strip()
        if not trade_date:
            continue
        settle = _parse_optional_float(item.get("Settle"))
        if settle is None or settle <= 0:
            continue
        rows.append(
            {
                "expiry_date": expiry_iso,
                "trade_date": trade_date,
                "contract_label": _clean_contract_label(item.get("Futures", ""), expiry_iso),
                "open": _parse_optional_float(item.get("Open")),
                "high": _parse_optional_float(item.get("High")),
                "low": _parse_optional_float(item.get("Low")),
                "close": _parse_optional_float(item.get("Close")),
                "settle": round(settle, 4),
                "volume": _parse_optional_float(item.get("Total Volume")) or 0.0,
                "open_interest": _parse_optional_float(item.get("Open Interest")) or 0.0,
            }
        )
    return rows


def _upsert_vx_bars(
    db_path: Path,
    expiry_iso: str,
    contract_month: str,
    is_expired: bool,
    rows: list[dict[str, Any]],
) -> None:
    now = time.time()
    with get_conn(db_path) as conn:
        if rows:
            conn.executemany(
                """
                INSERT INTO vx_futures_bars
                    (expiry_date, trade_date, contract_label, open, high, low, close, settle, volume, open_interest)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(expiry_date, trade_date) DO UPDATE SET
                    contract_label = excluded.contract_label,
                    open = excluded.open,
                    high = excluded.high,
                    low = excluded.low,
                    close = excluded.close,
                    settle = excluded.settle,
                    volume = excluded.volume,
                    open_interest = excluded.open_interest
                """,
                [
                    (
                        r["expiry_date"],
                        r["trade_date"],
                        r["contract_label"],
                        r["open"],
                        r["high"],
                        r["low"],
                        r["close"],
                        r["settle"],
                        r["volume"],
                        r["open_interest"],
                    )
                    for r in rows
                ],
            )
        conn.execute(
            """
            INSERT INTO vx_contracts_sync (expiry_date, contract_month, is_expired, last_synced_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(expiry_date) DO UPDATE SET
                contract_month = excluded.contract_month,
                is_expired = excluded.is_expired,
                last_synced_at = excluded.last_synced_at
            """,
            (expiry_iso, contract_month, 1 if is_expired else 0, now),
        )


def _month_range(start_dt: date, end_dt: date) -> list[tuple[int, int]]:
    months: list[tuple[int, int]] = []
    cur_y, cur_m = start_dt.year, start_dt.month
    end_key = (end_dt.year, end_dt.month)
    while (cur_y, cur_m) <= end_key:
        months.append((cur_y, cur_m))
        cur_y, cur_m = _add_months(cur_y, cur_m, 1)
    return months


async def sync_cboe_vx_futures(
    db_path: Path,
    start_date: str,
    ttl_seconds: int = 900,
) -> None:
    """Incrementally sync CBOE VX monthly CSVs; expired contracts stay cached permanently."""
    lock = _get_vx_lock()
    async with lock:
        today = date.today()
        expire_cutoff_iso = (today - timedelta(days=2)).isoformat()
        start_dt = date.fromisoformat(start_date)
        end_y, end_m = _add_months(today.year, today.month, 7)
        end_dt = date(end_y, end_m, 28)
        target_months = _month_range(start_dt, end_dt)

        with get_conn(db_path) as conn:
            sync_rows = conn.execute(
                """
                SELECT s.expiry_date, s.contract_month, s.is_expired, s.last_synced_at,
                       MAX(b.trade_date) AS latest_trade_date, COUNT(b.trade_date) AS bar_count
                FROM vx_contracts_sync s
                LEFT JOIN vx_futures_bars b ON b.expiry_date = s.expiry_date
                GROUP BY s.expiry_date, s.contract_month, s.is_expired, s.last_synced_at
                """
            ).fetchall()

        by_month: dict[str, dict[str, Any]] = {}
        for r in sync_rows:
            cm = r["contract_month"]
            bar_count = int(r["bar_count"] or 0)
            prev = by_month.get(cm)
            if prev is None or bar_count > prev["bar_count"]:
                by_month[cm] = {
                    "expiry_date": r["expiry_date"],
                    "is_expired": bool(r["is_expired"]),
                    "last_synced_at": float(r["last_synced_at"]),
                    "latest_trade_date": r["latest_trade_date"],
                    "bar_count": bar_count,
                }

        now = time.time()
        to_fetch: list[tuple[int, int]] = []
        for y, m in target_months:
            cm = f"{y:04d}-{m:02d}"
            info = by_month.get(cm)
            if info is not None:
                if info["is_expired"]:
                    continue
                if info["bar_count"] > 0:
                    if not needs_recent_delta_sync(
                        info["latest_trade_date"],
                        info["last_synced_at"],
                        ttl_seconds,
                        today=today,
                        now=now,
                        eod_only=True,
                    ):
                        continue
                elif now - info["last_synced_at"] <= max(ttl_seconds, 3600):
                    continue
            to_fetch.append((y, m))

        if not to_fetch:
            return

        sem = asyncio.Semaphore(12)

        async def _fetch_month(
            client: httpx.AsyncClient, y: int, m: int
        ) -> tuple[str, str, str, bool, list[dict[str, Any]]] | None:
            cm = f"{y:04d}-{m:02d}"
            cached_info = by_month.get(cm)
            if cached_info and cached_info["bar_count"] > 0:
                cands = [date.fromisoformat(cached_info["expiry_date"])]
            else:
                cands = vx_expiry_candidates(y, m)

            all_404 = True
            async with sem:
                for cand in cands:
                    exp_iso = cand.isoformat()
                    url = CBOE_VX_CSV_TEMPLATE.format(expiry=exp_iso)
                    try:
                        resp = await client.get(url)
                        if resp.status_code == 200 and "Trade Date" in resp.text:
                            parsed = parse_vx_csv(resp.text, exp_iso)
                            if parsed:
                                is_exp = exp_iso < expire_cutoff_iso
                                return "ok", exp_iso, cm, is_exp, parsed
                            all_404 = False
                        elif resp.status_code != 404:
                            all_404 = False
                    except Exception as exc:  # noqa: BLE001
                        all_404 = False
                        logger.debug("Failed fetching VX %s: %s", exp_iso, exc)
            if all_404:
                fallback_exp = cands[0].isoformat()
                return "not_found", fallback_exp, cm, fallback_exp < expire_cutoff_iso, []
            return None

        try:
            async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
                results = await asyncio.gather(*[_fetch_month(client, y, m) for y, m in to_fetch])
        except Exception as exc:  # noqa: BLE001
            logger.warning("CBOE VX sync failed cleanly; serving existing SQLite rows: %s", exc)
            return

        for res in results:
            if res is None:
                continue
            status, exp_iso, cm, is_exp, rows = res
            if status == "ok":
                cached = by_month.get(cm)
                if cached and cached["bar_count"] == 0 and cached["expiry_date"] != exp_iso:
                    with get_conn(db_path) as conn:
                        conn.execute(
                            "DELETE FROM vx_contracts_sync WHERE expiry_date = ?",
                            (cached["expiry_date"],),
                        )
            _upsert_vx_bars(db_path, exp_iso, cm, is_exp, rows)


def load_vx_bars(db_path: Path, start_date: str | None = None) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        if start_date:
            rows = conn.execute(
                """
                SELECT expiry_date, trade_date, contract_label, settle, volume, open_interest
                FROM vx_futures_bars
                WHERE trade_date >= ?
                ORDER BY trade_date ASC, expiry_date ASC
                """,
                (start_date,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT expiry_date, trade_date, contract_label, settle, volume, open_interest
                FROM vx_futures_bars
                ORDER BY trade_date ASC, expiry_date ASC
                """
            ).fetchall()
    return [
        {
            "expiry_date": r["expiry_date"],
            "trade_date": r["trade_date"],
            "contract_label": r["contract_label"],
            "settle": float(r["settle"]),
            "volume": float(r["volume"]),
            "open_interest": float(r["open_interest"]),
        }
        for r in rows
    ]


def build_continuous_term_structure(
    vx_rows: list[dict[str, Any]],
    vix_by_date: dict[str, float],
    vix3m_by_date: dict[str, float],
    display_start: str | None = None,
) -> tuple[list[TermStructurePoint], list[FuturesCurvePoint], dict[str, Any]]:
    """Build daily M1/M2 VX contango history and the latest active futures term curve."""
    by_trade_date: dict[str, list[dict[str, Any]]] = {}
    for row in vx_rows:
        td = row["trade_date"]
        exp = row["expiry_date"]
        settle = float(row["settle"])
        if exp > td and settle > 0:
            by_trade_date.setdefault(td, []).append(row)

    for contracts in by_trade_date.values():
        contracts.sort(key=lambda r: r["expiry_date"])

    all_dates = sorted(set(vix_by_date.keys()) | set(by_trade_date.keys()))
    if display_start:
        all_dates = [d for d in all_dates if d >= display_start]

    history: list[TermStructurePoint] = []
    latest_vx_meta: dict[str, Any] = {}

    for td in all_dates:
        vix_val = vix_by_date.get(td)
        vix3m_val = vix3m_by_date.get(td)
        contracts = by_trade_date.get(td, [])

        vx1_settle = vx2_settle = contango_pts = contango_pct = None
        vx1_label = vx2_label = vx1_expiry = vx2_expiry = None
        if len(contracts) >= 2:
            c1, c2 = contracts[0], contracts[1]
            vx1_settle = round(float(c1["settle"]), 4)
            vx2_settle = round(float(c2["settle"]), 4)
            vx1_label = c1["contract_label"]
            vx2_label = c2["contract_label"]
            vx1_expiry = c1["expiry_date"]
            vx2_expiry = c2["expiry_date"]
            contango_pts = round(vx2_settle - vx1_settle, 4)
            if vx1_settle > 0:
                contango_pct = round(((vx2_settle - vx1_settle) / vx1_settle) * 100.0, 4)
            latest_vx_meta = {
                "trade_date": td,
                "vx1_settle": vx1_settle,
                "vx2_settle": vx2_settle,
                "vx1_label": vx1_label,
                "vx2_label": vx2_label,
                "vx1_expiry": vx1_expiry,
                "vx2_expiry": vx2_expiry,
                "contango_pts": contango_pts,
                "contango_pct": contango_pct,
            }

        vix3m_pts = vix3m_pct = None
        if vix_val is not None and vix3m_val is not None and vix_val > 0:
            vix3m_pts = round(vix3m_val - vix_val, 4)
            vix3m_pct = round(((vix3m_val - vix_val) / vix_val) * 100.0, 4)

        history.append(
            TermStructurePoint(
                time=td,
                vix_close=round(vix_val, 4) if vix_val is not None else None,
                vix3m_close=round(vix3m_val, 4) if vix3m_val is not None else None,
                vx1_settle=vx1_settle,
                vx2_settle=vx2_settle,
                vx1_label=vx1_label,
                vx2_label=vx2_label,
                contango_pts=contango_pts,
                contango_pct=contango_pct,
                vix3m_spread_pts=vix3m_pts,
                vix3m_spread_pct=vix3m_pct,
            )
        )

    current_curve: list[FuturesCurvePoint] = []
    if latest_vx_meta:
        td = latest_vx_meta["trade_date"]
        spot = vix_by_date.get(td)
        if spot is None and vix_by_date:
            spot = vix_by_date[max(vix_by_date.keys())]
        if spot is not None:
            current_curve.append(
                FuturesCurvePoint(
                    label="Spot VIX",
                    expiry_date=None,
                    price=round(spot, 4),
                    is_spot=True,
                )
            )
        for c in by_trade_date.get(td, [])[:6]:
            current_curve.append(
                FuturesCurvePoint(
                    label=c["contract_label"],
                    expiry_date=c["expiry_date"],
                    price=round(float(c["settle"]), 4),
                    is_spot=False,
                )
            )

    return history, current_curve, latest_vx_meta


def compute_vvix_series(
    vvix_bars: list[dict[str, Any]],
    display_start: str | None = None,
) -> list[VvixPoint]:
    """Compute daily VVIX closes and day-over-day changes, filtered by display_start."""
    valid_bars = sorted(
        (
            (str(b["time"]), float(b["close"]))
            for b in vvix_bars
            if b.get("time") and _parse_optional_float(b.get("close")) is not None
        ),
        key=lambda item: item[0],
    )
    if not valid_bars:
        return []

    out: list[VvixPoint] = []
    prev_close: float | None = None
    for day, close_val in valid_bars:
        chg: float | None = None
        chg_pct: float | None = None
        if prev_close is not None:
            chg = round(close_val - prev_close, 4)
            if prev_close > 0:
                chg_pct = round(((close_val - prev_close) / prev_close) * 100.0, 4)
        prev_close = close_val

        if display_start is None or day >= display_start:
            out.append(
                VvixPoint(
                    time=day,
                    close=round(close_val, 4),
                    change=chg,
                    change_pct=chg_pct,
                )
            )
    return out


async def get_volatility_overview(
    settings: Settings,
    period: str = "1y",
    window: int = 20,
) -> VolatilityOverviewResponse:
    norm_period = normalize_period(period)
    norm_window = max(5, min(252, int(window)))

    db_path = settings.resolved_db_path
    ttl = settings.index_cache_ttl_seconds
    display_start_iso, _ = compute_period_start_date(
        norm_period, extra_warmup_days=380
    )
    if norm_period == "max":
        vx_sync_start = VX_HISTORY_START_DATE
    else:
        five_y_iso, _ = compute_period_start_date("5y")
        assert display_start_iso is not None
        assert five_y_iso is not None
        vx_sync_start = min(display_start_iso, five_y_iso)

    spy_bars, vix_bars, vix3m_bars, vvix_bars, _ = await asyncio.gather(
        get_incremental_bars(
            db_path, "SPY", period=norm_period, interval="1d", ttl_seconds=ttl, extra_warmup_days=380
        ),
        get_incremental_bars(
            db_path, "^VIX", period=norm_period, interval="1d", ttl_seconds=ttl, extra_warmup_days=380
        ),
        get_incremental_bars(
            db_path, "^VIX3M", period=norm_period, interval="1d", ttl_seconds=ttl, extra_warmup_days=30
        ),
        get_incremental_bars(
            db_path, "^VVIX", period=norm_period, interval="1d", ttl_seconds=ttl, extra_warmup_days=30
        ),
        sync_cboe_vx_futures(db_path, start_date=vx_sync_start, ttl_seconds=ttl),
    )

    daily_series = compute_spy_vix_correlation(spy_bars, vix_bars, window=norm_window)
    vvix_series = compute_vvix_series(vvix_bars, display_start=display_start_iso)
    vix_by_date = {b["time"]: float(b["close"]) for b in vix_bars if b.get("close") is not None}
    vix3m_by_date = {b["time"]: float(b["close"]) for b in vix3m_bars if b.get("close") is not None}

    vx_rows = load_vx_bars(db_path, start_date=display_start_iso)
    term_history, current_curve, latest_vx_meta = build_continuous_term_structure(
        vx_rows, vix_by_date, vix3m_by_date, display_start=display_start_iso
    )

    displayed_daily = [
        p for p in daily_series if display_start_iso is None or p.time >= display_start_iso
    ]
    corrs = [p.rolling_corr for p in displayed_daily if p.rolling_corr is not None]
    last_daily = daily_series[-1] if daily_series else None

    futures_source: Literal["cboe_vx", "vix3m_fallback"] = (
        "cboe_vx" if latest_vx_meta else "vix3m_fallback"
    )
    spread_pcts = (
        [p.contango_pct for p in term_history if p.contango_pct is not None]
        if futures_source == "cboe_vx"
        else [p.vix3m_spread_pct for p in term_history if p.vix3m_spread_pct is not None]
    )

    contango_days_pct = backwardation_days_pct = None
    if spread_pcts:
        total = len(spread_pcts)
        contango_cnt = sum(1 for v in spread_pcts if v > 0)
        backwardation_cnt = sum(1 for v in spread_pcts if v < 0)
        contango_days_pct = round(contango_cnt / total * 100.0, 1)
        backwardation_days_pct = round(backwardation_cnt / total * 100.0, 1)

    latest_vix3m_pt = next(
        (p for p in reversed(term_history) if p.vix3m_close is not None), None
    )

    active_contango_pct = (
        latest_vx_meta.get("contango_pct")
        if futures_source == "cboe_vx"
        else (latest_vix3m_pt.vix3m_spread_pct if latest_vix3m_pt else None)
    )
    regime: Literal["contango", "backwardation", "flat", "unknown"] = "unknown"
    if active_contango_pct is not None:
        if active_contango_pct > 0.05:
            regime = "contango"
        elif active_contango_pct < -0.05:
            regime = "backwardation"
        else:
            regime = "flat"

    last_vvix = vvix_series[-1] if vvix_series else None
    vvix_avg = (
        round(float(np.mean([p.close for p in vvix_series])), 4) if vvix_series else None
    )

    summary = VolatilitySummary(
        spy_close=last_daily.spy_close if last_daily else None,
        spy_return_pct=last_daily.spy_return_pct if last_daily else None,
        vix_close=last_daily.vix_close if last_daily else None,
        vix_change=last_daily.vix_change if last_daily else None,
        current_correlation=last_daily.rolling_corr if last_daily else None,
        avg_correlation=round(float(np.mean(corrs)), 4) if corrs else None,
        min_correlation=round(float(np.min(corrs)), 4) if corrs else None,
        max_correlation=round(float(np.max(corrs)), 4) if corrs else None,
        vx1_settle=latest_vx_meta.get("vx1_settle"),
        vx2_settle=latest_vx_meta.get("vx2_settle"),
        vx1_label=latest_vx_meta.get("vx1_label"),
        vx2_label=latest_vx_meta.get("vx2_label"),
        vx1_expiry=latest_vx_meta.get("vx1_expiry"),
        vx2_expiry=latest_vx_meta.get("vx2_expiry"),
        contango_pts=latest_vx_meta.get("contango_pts"),
        contango_pct=latest_vx_meta.get("contango_pct"),
        regime=regime,
        contango_days_pct=contango_days_pct,
        backwardation_days_pct=backwardation_days_pct,
        vix3m_close=latest_vix3m_pt.vix3m_close if latest_vix3m_pt else None,
        vix3m_spread_pts=latest_vix3m_pt.vix3m_spread_pts if latest_vix3m_pt else None,
        vix3m_spread_pct=latest_vix3m_pt.vix3m_spread_pct if latest_vix3m_pt else None,
        futures_source=futures_source,
        vvix_close=last_vvix.close if last_vvix else None,
        vvix_change=last_vvix.change if last_vvix else None,
        vvix_avg=vvix_avg,
    )

    latest_date = (
        last_daily.time
        if last_daily
        else (
            term_history[-1].time
            if term_history
            else (last_vvix.time if last_vvix else None)
        )
    )

    return VolatilityOverviewResponse(
        period=norm_period,
        window=norm_window,
        display_start_date=display_start_iso,
        latest_date=latest_date,
        summary=summary,
        daily_series=daily_series,
        term_structure_history=term_history,
        current_curve=current_curve,
        vvix_series=vvix_series,
    )


async def sync_market_history(settings: Settings) -> None:
    """Incrementally sync market indices, volatility series, and CBOE VX futures."""
    from app.services.indices import list_ratio_quotes, list_world_indices

    db_path = settings.resolved_db_path
    ttl = settings.index_cache_ttl_seconds
    five_y_iso, _ = compute_period_start_date("5y")
    assert five_y_iso is not None

    await asyncio.gather(
        get_incremental_bars(
            db_path, "SPY", period="5y", interval="1d", ttl_seconds=ttl, extra_warmup_days=380
        ),
        get_incremental_bars(
            db_path, "^VIX", period="5y", interval="1d", ttl_seconds=ttl, extra_warmup_days=380
        ),
        get_incremental_bars(
            db_path, "^VIX3M", period="5y", interval="1d", ttl_seconds=ttl, extra_warmup_days=30
        ),
        get_incremental_bars(
            db_path, "^VVIX", period="5y", interval="1d", ttl_seconds=ttl, extra_warmup_days=30
        ),
        sync_cboe_vx_futures(db_path, start_date=five_y_iso, ttl_seconds=ttl),
        list_world_indices(settings),
        list_ratio_quotes(settings),
        return_exceptions=True,
    )
