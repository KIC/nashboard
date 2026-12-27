"""Load and serve the RSP + PE_50 Model Portfolio bundle with live DB staleness checks.

Runtime dependencies are pure stdlib (json, gzip, sqlite3, datetime) — zero PyTorch/SciPy.
"""

from __future__ import annotations

import gzip
import json
import sqlite3
import threading
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from app.config import Settings
from app.db import get_conn
from app.models import (
    ModelPortfolioDataSourceStatus,
    ModelPortfolioResponse,
)
from app.services.http_cache import CachedJsonPayload, encode_json_payload

DEFAULT_BUNDLE_PATH = (
    Path(__file__).resolve().parent.parent / "assets" / "model_portfolio_bundle.json.gz"
)

_CACHE_LOCK = threading.Lock()
_RAW_BUNDLE_CACHE: dict[Path, tuple[int, dict[str, Any]]] = {}


def load_raw_bundle(bundle_path: Path = DEFAULT_BUNDLE_PATH) -> dict[str, Any]:
    """Load the gzipped JSON bundle from disk, caching by mtime_ns."""
    if not bundle_path.exists():
        raise FileNotFoundError(f"Model portfolio bundle not found at {bundle_path}")
    mtime_ns = bundle_path.stat().st_mtime_ns
    with _CACHE_LOCK:
        cached = _RAW_BUNDLE_CACHE.get(bundle_path)
        if cached is not None and cached[0] == mtime_ns:
            return cached[1]
    with gzip.open(bundle_path, "rb") as fh:
        data = json.loads(fh.read().decode("utf-8"))
    with _CACHE_LOCK:
        _RAW_BUNDLE_CACHE[bundle_path] = (mtime_ns, data)
    return data


def clear_bundle_cache() -> None:
    """Clear the in-memory model portfolio bundle cache."""
    with _CACHE_LOCK:
        _RAW_BUNDLE_CACHE.clear()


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


def build_model_portfolio_response(
    settings: Settings,
    *,
    bundle_path: Path = DEFAULT_BUNDLE_PATH,
    today: date | None = None,
) -> ModelPortfolioResponse:
    """Build the full Model Portfolio payload enriched with live staleness diagnostics."""
    raw = load_raw_bundle(bundle_path)
    now_utc = datetime.now(UTC)
    ref_today = today or now_utc.date()
    live_dates = _fetch_live_db_dates(settings.resolved_db_path)

    as_of_dt = _parse_iso_date(raw.get("as_of_date"))
    as_of_age_days = max(0, (ref_today - as_of_dt).days) if as_of_dt else 9999

    sources_out: list[ModelPortfolioDataSourceStatus] = []
    stale_sources: list[ModelPortfolioDataSourceStatus] = []
    snapshot_behind_sources: list[str] = []

    for src in raw.get("data_sources", []):
        source_id = str(src["source_id"])
        bundle_last = str(src["last_date"])[:10]
        max_age = int(src.get("max_age_days", 7))
        live_sym = src.get("live_db_symbol")

        live_db_date: str | None = live_dates.get(f"source:{source_id}")
        if live_db_date is None and live_sym:
            live_db_date = live_dates.get(f"sym:{live_sym}")

        bundle_dt = _parse_iso_date(bundle_last)
        live_dt = _parse_iso_date(live_db_date)
        age_days = max(0, (ref_today - bundle_dt).days) if bundle_dt else 9999
        is_stale = age_days > max_age

        if live_dt is not None and bundle_dt is not None and (live_dt - bundle_dt).days >= 4:
            snapshot_behind_sources.append(f"{src['label']} (DB {live_db_date} vs snapshot {bundle_last})")

        entry = ModelPortfolioDataSourceStatus(
            source_id=source_id,
            label=str(src["label"]),
            group=str(src.get("group", "Other")),
            last_date=bundle_last,
            live_db_date=live_db_date,
            age_days=age_days,
            max_age_days=max_age,
            is_stale=is_stale,
            source_origin="db_live" if live_db_date else "bundle_snapshot",
            status="stale" if is_stale else "fresh",
        )
        sources_out.append(entry)
        if is_stale:
            stale_sources.append(entry)

    stale_warnings: list[str] = []
    if as_of_age_days > 5:
        stale_warnings.append(
            f"Model weights snapshot is {as_of_age_days} calendar days old "
            f"(valid as of {raw.get('as_of_date')}). Rebuild the model bundle before executing trades."
        )
    if snapshot_behind_sources:
        sample = ", ".join(snapshot_behind_sources[:3])
        extra = (
            f" (+{len(snapshot_behind_sources) - 3} more)"
            if len(snapshot_behind_sources) > 3
            else ""
        )
        stale_warnings.append(
            f"Live SQLite DB is ahead of the exported model snapshot for {len(snapshot_behind_sources)} "
            f"feed(s): {sample}{extra}."
        )
    if stale_sources:
        names = ", ".join(f"{s.label} ({s.age_days}d old)" for s in stale_sources[:4])
        extra = f" (+{len(stale_sources) - 4} more)" if len(stale_sources) > 4 else ""
        stale_warnings.append(
            f"{len(stale_sources)} data feed(s) exceeded freshness threshold: {names}{extra}."
        )

    has_stale = bool(stale_warnings)
    if as_of_age_days > 14 or len(stale_sources) >= 5:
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
        has_stale_data=has_stale,
        stale_count=len(stale_sources),
        staleness_severity=severity,
        stale_warnings=stale_warnings,
        checked_at=now_utc.isoformat(),
        data_sources=sources_out,
        history=raw["history"],
        events=raw["events"],
    )


def get_model_portfolio_payload(settings: Settings) -> CachedJsonPayload:
    """Build and gzip-encode the Model Portfolio overview payload."""
    model = build_model_portfolio_response(settings)
    return encode_json_payload(model, gzip_min_bytes=1000)
