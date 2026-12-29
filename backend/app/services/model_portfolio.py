"""Load and serve the Stage 13 Model Portfolio directly from SQLite with live staleness checks.

Runtime dependencies are pure stdlib (json, sqlite3, datetime) — zero PyTorch/SciPy and
zero static `.json.gz` snapshot bundle. Quarterly model weights live in
`backend/app/assets/model_portfolio_weights.npz`; all daily predictions, history, events,
raw feeds, and overview state are cached inside SQLite (`data/nashboard.db`).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from app.config import Settings
from app.db import get_conn
from app.models import (
    ModelPortfolioDataSourceStatus,
    ModelPortfolioResponse,
    ModelPortfolioSyncLogEntry,
)
from app.services.http_cache import (
    BoundedPayloadCache,
    CachedJsonPayload,
    encode_json_payload,
)

_HTTP_CACHE = BoundedPayloadCache(max_size=8)


def clear_model_portfolio_cache() -> None:
    """Clear the in-memory Model Portfolio HTTP payload cache."""
    _HTTP_CACHE.clear()


def _parse_iso_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def _fetch_live_db_dates(db_path: Path) -> dict[str, str]:
    """Inspect Nashboard's SQLite DB for the latest observation date per live-tracked feed."""
    if not db_path.exists():
        return {}
    live_dates: dict[str, str] = {}
    try:
        with get_conn(db_path) as conn:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "market_bars" in tables:
                rows = conn.execute(
                    "SELECT symbol, MAX(bar_date) AS max_date "
                    "FROM market_bars WHERE interval = '1d' GROUP BY symbol"
                ).fetchall()
                for row in rows:
                    sym = row["symbol"]
                    max_d = row["max_date"]
                    if sym and max_d:
                        live_dates[f"sym:{sym}"] = str(max_d)[:10]
            if "sp500_daily_bars" in tables:
                row = conn.execute(
                    "SELECT MAX(bar_date) AS max_date FROM sp500_daily_bars"
                ).fetchone()
                if row and row["max_date"]:
                    live_dates["source:db_sp500_flow"] = str(row["max_date"])[:10]
            if "vx_futures_bars" in tables:
                row = conn.execute(
                    "SELECT MAX(trade_date) AS max_date FROM vx_futures_bars"
                ).fetchone()
                if row and row["max_date"]:
                    live_dates["source:db_vx_futures"] = str(row["max_date"])[:10]
    except sqlite3.Error:
        return {}
    return live_dates


def _load_state_from_db(db_path: Path) -> dict[str, Any]:
    """Load the complete Stage 13 Model Portfolio state from SQLite tables."""
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found at {db_path}")
    with get_conn(db_path) as conn:
        state_row = conn.execute(
            "SELECT * FROM model_portfolio_state WHERE id = 1"
        ).fetchone()
        if state_row is None:
            raise FileNotFoundError(
                "Model portfolio state has not been initialized in SQLite yet. "
                "Run the daily model portfolio updater to populate it."
            )
        hist_rows = conn.execute(
            "SELECT row_json FROM model_portfolio_history ORDER BY day ASC"
        ).fetchall()
        evt_rows = conn.execute(
            "SELECT event_json FROM model_portfolio_events ORDER BY event_date ASC, id ASC"
        ).fetchall()
        feed_rows = conn.execute(
            """
            SELECT source_id, label, group_name, last_date, max_age_days, live_db_symbol
            FROM model_portfolio_feeds
            ORDER BY source_id ASC
            """
        ).fetchall()

    overview = json.loads(state_row["overview_json"])
    overview["model_version"] = state_row["model_version"]
    overview["as_of_date"] = state_row["as_of_date"]
    overview["last_updated_at"] = state_row["last_updated_at"]
    overview["weights_trained_at"] = state_row["weights_trained_at"]
    overview["history"] = [json.loads(r["row_json"]) for r in hist_rows]
    overview["events"] = [json.loads(r["event_json"]) for r in evt_rows]
    overview["data_sources"] = [
        {
            "source_id": r["source_id"],
            "label": r["label"],
            "group": r["group_name"],
            "last_date": r["last_date"],
            "max_age_days": r["max_age_days"],
            "live_db_symbol": r["live_db_symbol"],
        }
        for r in feed_rows
    ]
    return overview


def latest_model_portfolio_as_of(db_path: Path) -> str | None:
    """Return the latest stored `as_of_date` in `model_portfolio_state`, or None."""
    if not db_path.exists():
        return None
    try:
        with get_conn(db_path) as conn:
            row = conn.execute(
                "SELECT as_of_date FROM model_portfolio_state WHERE id = 1"
            ).fetchone()
            return str(row["as_of_date"])[:10] if row and row["as_of_date"] else None
    except sqlite3.Error:
        return None


def model_portfolio_needs_monitor_backfill(db_path: Path) -> bool:
    """Return True when stored state lacks live `drift_monitor`, benchmarks, or had missing features."""
    if not db_path.exists():
        return True
    try:
        with get_conn(db_path) as conn:
            row = conn.execute(
                "SELECT overview_json FROM model_portfolio_state WHERE id = 1"
            ).fetchone()
            if not row or not row["overview_json"]:
                return True
            ov = json.loads(row["overview_json"])
            if not ov.get("drift_monitor"):
                return True
            bms = ov.get("benchmarks_2008_2026") or {}
            if "monthly_no_stop" not in bms or "stage10_single" not in bms:
                return True
            has_logs = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='model_portfolio_sync_logs'"
            ).fetchone()
            if has_logs:
                log_row = conn.execute(
                    "SELECT status, missing_features_count FROM model_portfolio_sync_logs "
                    "ORDER BY id DESC LIMIT 1"
                ).fetchone()
                if log_row and int(log_row["missing_features_count"] or 0) > 0:
                    return True
            return False
    except (sqlite3.Error, ValueError, TypeError):
        return True


def get_model_portfolio_sync_logs(
    db_path: Path,
    limit: int = 20,
) -> list[ModelPortfolioSyncLogEntry]:
    """Return recent daily Model Portfolio sync logs (newest first)."""
    if not db_path.exists():
        return []
    safe_limit = max(1, min(200, int(limit)))
    try:
        with get_conn(db_path) as conn:
            has_tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='model_portfolio_sync_logs'"
            ).fetchone()
            if not has_tbl:
                return []
            rows = conn.execute(
                """
                SELECT id, started_at, finished_at, trigger, status, duration_ms,
                       as_of_date, fetched_points, new_predictions,
                       missing_features_count, missing_features_json,
                       failed_feeds_json, error_message, traceback
                FROM model_portfolio_sync_logs
                ORDER BY id DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
    except sqlite3.Error:
        return []
    return [
        ModelPortfolioSyncLogEntry(
            id=int(r["id"]),
            started_at=str(r["started_at"]),
            finished_at=str(r["finished_at"]),
            trigger=str(r["trigger"]),
            status=r["status"],
            duration_ms=int(r["duration_ms"]),
            as_of_date=r["as_of_date"],
            fetched_points=int(r["fetched_points"]),
            new_predictions=int(r["new_predictions"]),
            missing_features_count=int(r["missing_features_count"]),
            missing_features=json.loads(r["missing_features_json"] or "[]"),
            failed_feeds=json.loads(r["failed_feeds_json"] or "[]"),
            error_message=r["error_message"],
            traceback=r["traceback"],
        )
        for r in rows
    ]


def latest_model_portfolio_updated_at(db_path: Path) -> str | None:
    """Return the latest `last_updated_at` timestamp in `model_portfolio_state`, or None."""
    if not db_path.exists():
        return None
    try:
        with get_conn(db_path) as conn:
            row = conn.execute(
                "SELECT last_updated_at FROM model_portfolio_state WHERE id = 1"
            ).fetchone()
            return str(row["last_updated_at"]) if row and row["last_updated_at"] else None
    except sqlite3.Error:
        return None


def build_model_portfolio_response(
    settings: Settings,
    *,
    today: date | None = None,
) -> ModelPortfolioResponse:
    """Build the full Model Portfolio payload from SQLite enriched with live staleness diagnostics."""
    db_path = settings.resolved_db_path
    raw = _load_state_from_db(db_path)
    now_utc = datetime.now(UTC)
    ref_today = today or now_utc.date()
    live_dates = _fetch_live_db_dates(db_path)

    as_of_dt = _parse_iso_date(raw.get("as_of_date"))
    as_of_age_days = max(0, (ref_today - as_of_dt).days) if as_of_dt else 9999

    sources_out: list[ModelPortfolioDataSourceStatus] = []
    stale_sources: list[ModelPortfolioDataSourceStatus] = []
    behind_sources: list[str] = []

    for src in raw.get("data_sources", []):
        source_id = str(src["source_id"])
        db_last = str(src["last_date"])[:10]
        max_age = int(src.get("max_age_days", 7))
        live_sym = src.get("live_db_symbol")

        live_db_date: str | None = live_dates.get(f"source:{source_id}")
        if live_db_date is None and live_sym:
            live_db_date = live_dates.get(f"sym:{live_sym}")

        last_dt = _parse_iso_date(db_last)
        live_dt = _parse_iso_date(live_db_date)
        age_days = max(0, (ref_today - last_dt).days) if last_dt else 9999
        is_stale = age_days > max_age

        if live_dt is not None and last_dt is not None and (live_dt - last_dt).days >= 4:
            behind_sources.append(f"{src['label']} (DB {live_db_date} vs portfolio {db_last})")

        entry = ModelPortfolioDataSourceStatus(
            source_id=source_id,
            label=str(src["label"]),
            group=str(src.get("group", "Other")),
            last_date=db_last,
            live_db_date=live_db_date,
            age_days=age_days,
            max_age_days=max_age,
            is_stale=is_stale,
            source_origin="db_live" if live_db_date else "feed_sync",
            status="stale" if is_stale else "fresh",
        )
        sources_out.append(entry)
        if is_stale:
            stale_sources.append(entry)

    stale_warnings: list[str] = []
    if as_of_age_days > 5:
        stale_warnings.append(
            f"Model portfolio daily state is {as_of_age_days} calendar days old "
            f"(valid as of {raw.get('as_of_date')}). Check the daily model portfolio sync job."
        )
    if behind_sources:
        sample = ", ".join(behind_sources[:3])
        extra = f" (+{len(behind_sources) - 3} more)" if len(behind_sources) > 3 else ""
        stale_warnings.append(
            f"Live SQLite DB is ahead of the model portfolio state for {len(behind_sources)} "
            f"feed(s): {sample}{extra}."
        )
    if stale_sources:
        names = ", ".join(f"{s.label} ({s.age_days}d old)" for s in stale_sources[:4])
        extra = f" (+{len(stale_sources) - 4} more)" if len(stale_sources) > 4 else ""
        stale_warnings.append(
            f"{len(stale_sources)} data feed(s) exceeded freshness threshold: {names}{extra}."
        )

    recent_logs = get_model_portfolio_sync_logs(db_path, limit=1)
    latest_log = recent_logs[0] if recent_logs else None
    last_sync_status = latest_log.status if latest_log else "unknown"
    last_sync_at = latest_log.finished_at if latest_log else raw.get("last_updated_at")
    last_sync_error = latest_log.error_message if latest_log else None
    last_failed_feeds = latest_log.failed_feeds if latest_log else []
    last_missing_features_count = latest_log.missing_features_count if latest_log else 0

    if latest_log and latest_log.status == "error":
        stale_warnings.append(
            f"Latest daily model sync failed ({latest_log.finished_at[:19]} UTC): "
            f"{latest_log.error_message or 'unknown error'}."
        )
    elif latest_log and latest_log.status == "partial":
        parts = []
        if latest_log.failed_feeds:
            parts.append(f"{len(latest_log.failed_feeds)} feed fetch error(s)")
        if latest_log.missing_features_count > 0:
            parts.append(f"{latest_log.missing_features_count} missing feature(s)")
        if parts:
            stale_warnings.append(
                f"Latest daily model sync completed with issues: {', '.join(parts)}."
            )

    has_stale = bool(stale_warnings)
    if (
        as_of_age_days > 14
        or len(stale_sources) >= 5
        or last_sync_status == "error"
    ):
        severity = "critical"
    elif has_stale:
        severity = "warning"
    else:
        severity = "fresh"

    return ModelPortfolioResponse(
        model_name=raw["model_name"],
        model_version=raw["model_version"],
        universe=raw["universe"],
        as_of_date=raw["as_of_date"],
        valid_from_date=raw["valid_from_date"],
        as_of_age_days=as_of_age_days,
        last_scheduled_rebalance=raw["last_scheduled_rebalance"],
        next_scheduled_rebalance=raw["next_scheduled_rebalance"],
        rebalance_rule=raw["rebalance_rule"],
        execution_assumptions=raw["execution_assumptions"],
        current_weights_pct=raw["current_weights_pct"],
        current_gross_leverage=raw["current_gross_leverage"],
        current_borrowed_pct=raw["current_borrowed_pct"],
        current_rolling_dd_pct=raw["current_rolling_dd_pct"],
        current_regime_label=raw["current_regime_label"],
        last_event=raw.get("last_event"),
        asset_diagnostics=raw["asset_diagnostics"],
        allocation_gate=raw.get("allocation_gate"),
        metrics_2008_2026=raw["metrics_2008_2026"],
        metrics_2015_2026=raw["metrics_2015_2026"],
        metrics_2008_2016=raw["metrics_2008_2016"],
        metrics_2017_2026=raw["metrics_2017_2026"],
        benchmarks_2008_2026=raw["benchmarks_2008_2026"],
        stage8_event_study=raw.get("stage8_event_study", []),
        total_rebalance_events=raw["total_rebalance_events"],
        stop_loss_events_count=raw["stop_loss_events_count"],
        dd_brake_events_count=raw.get("dd_brake_events_count", 0),
        active_trailing_stops=raw.get("active_trailing_stops"),
        stop_exits=raw.get("stop_exits", []),
        drift_monitor=raw.get("drift_monitor"),
        forward_cone=raw.get("forward_cone"),
        has_stale_data=has_stale,
        stale_count=len(stale_sources),
        staleness_severity=severity,
        stale_warnings=stale_warnings,
        last_sync_status=last_sync_status,
        last_sync_at=last_sync_at,
        last_sync_error=last_sync_error,
        last_failed_feeds=last_failed_feeds,
        last_missing_features_count=last_missing_features_count,
        checked_at=now_utc.isoformat(),
        data_sources=sources_out,
        history=raw["history"],
        events=raw["events"],
    )


def get_model_portfolio_payload(settings: Settings) -> CachedJsonPayload:
    """Build and gzip-encode the Model Portfolio overview payload with SQLite version caching."""
    db_path = settings.resolved_db_path
    today_iso = datetime.now(UTC).date().isoformat()
    updated_at = latest_model_portfolio_updated_at(db_path)
    recent_logs = get_model_portfolio_sync_logs(db_path, limit=1)
    log_id = recent_logs[0].id if recent_logs else 0
    key = (str(db_path), today_iso, updated_at, log_id)
    cached = _HTTP_CACHE.get(key)
    if cached is not None:
        return cached
    model = build_model_portfolio_response(settings)
    payload = encode_json_payload(model, gzip_min_bytes=1000)
    _HTTP_CACHE.set(key, payload)
    return payload
