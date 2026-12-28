import asyncio
import logging
import os
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import (
    get_settings,
    load_analytics_config,
    load_conspiracy_config,
    load_heatmap_config,
    load_legal_config,
    load_news_config,
    load_sp500_config,
)
from app.db import init_db
from app.models import AnalyticsConfigResponse, HealthResponse, LegalConfigResponse
from app.routers import (
    conspiracy,
    heatmap,
    indices,
    model_portfolio,
    news,
    sp500,
    volatility,
)
from app.services.april_fools import is_april_fools_date
from app.services.conspiracy import (
    generate_conspiracy_edition,
    latest_conspiracy_created_at,
)
from app.services.heatmap import collect_snapshot, list_snapshots, warm_heatmap_caches
from app.services.model_portfolio import (
    latest_model_portfolio_as_of,
    model_portfolio_needs_monitor_backfill,
)
from app.services.model_portfolio_daily import sync_model_portfolio_daily
from app.services.news_list import generate_briefing, latest_briefing_created_at
from app.services.scheduler import (
    build_schedule_trigger,
    compute_schedule_slots,
    is_run_stale_for_schedule,
    resolve_timezone,
)
from app.services.sp500 import is_sp500_sync_stale, sync_sp500_data, warm_sp500_caches
from app.services.volatility import sync_market_history

logger = logging.getLogger("nashboard")


def is_snapshot_stale(
    db_path: Path,
    refresh_hours: int,
    now: datetime | None = None,
    reference_time: str | None = None,
    timezone_name: str = "UTC",
) -> bool:
    """Return True when no heatmap snapshot exists or the latest missed the schedule."""
    snapshots = list_snapshots(db_path, limit=1)
    last_at = snapshots[0].collected_at if snapshots else None
    return is_run_stale_for_schedule(
        last_at,
        refresh_hours=refresh_hours,
        reference_time=reference_time,
        timezone_name=timezone_name,
        now=now,
    )


def is_briefing_stale(
    db_path: Path,
    refresh_hours: int,
    now: datetime | None = None,
    reference_time: str | None = None,
    timezone_name: str = "UTC",
) -> bool:
    """Return True when no briefing exists or the latest missed the schedule."""
    created_at = latest_briefing_created_at(db_path)
    return is_run_stale_for_schedule(
        created_at,
        refresh_hours=refresh_hours,
        reference_time=reference_time,
        timezone_name=timezone_name,
        now=now,
    )


def is_conspiracy_stale(
    db_path: Path,
    refresh_hours: int,
    now: datetime | None = None,
    reference_time: str | None = None,
    timezone_name: str = "UTC",
    day_of_week: str | None = None,
) -> bool:
    """Return True when no conspiracy dossier exists or the latest missed the weekly slot."""
    created_at = latest_conspiracy_created_at(db_path)
    return is_run_stale_for_schedule(
        created_at,
        refresh_hours=refresh_hours,
        reference_time=reference_time,
        timezone_name=timezone_name,
        now=now,
        day_of_week=day_of_week,
    )


def _register_scheduled_job(
    scheduler: AsyncIOScheduler,
    *,
    job_id: str,
    label: str,
    func: Any,
    refresh_hours: int,
    reference_time: str,
    timezone_name: str,
    model: str,
    is_stale: bool,
    catchup_delay_seconds: int,
    base_job_kwargs: dict[str, Any],
    day_of_week: str | None = None,
) -> None:
    trigger = build_schedule_trigger(
        refresh_hours,
        reference_time=reference_time,
        timezone_name=timezone_name,
        day_of_week=day_of_week,
    )
    _, next_slot, slots = compute_schedule_slots(
        refresh_hours,
        reference_time=reference_time,
        timezone_name=timezone_name,
        day_of_week=day_of_week,
    )
    scheduler.add_job(func, trigger=trigger, id=job_id, **base_job_kwargs)

    catchup_scheduled = False
    if is_stale and (next_slot.astimezone(UTC) - datetime.now(UTC)) > timedelta(minutes=2):
        scheduler.add_job(
            func,
            "date",
            run_date=datetime.now(UTC) + timedelta(seconds=catchup_delay_seconds),
            id=f"{job_id}_startup_catchup",
            **base_job_kwargs,
        )
        catchup_scheduled = True

    logger.info(
        "%s scheduler enabled every %dh (slots=%s %s, next=%s, model=%s, startup catch-up=%s)",
        label,
        refresh_hours,
        slots,
        timezone_name,
        next_slot.isoformat(),
        model,
        catchup_scheduled,
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    init_db(settings.resolved_db_path)

    hm_cfg = load_heatmap_config(settings)
    news_cfg = load_news_config(settings)
    conspiracy_cfg = load_conspiracy_config(settings)
    sp500_cfg = load_sp500_config(settings)
    scheduler = AsyncIOScheduler()
    base_job_kwargs: dict[str, Any] = {
        "coalesce": True,
        "max_instances": 1,
        "misfire_grace_time": None,
    }

    async def _scheduled_market_sync():
        try:
            await sync_market_history(settings)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Scheduled incremental market sync failed: %s", exc)

    scheduler.add_job(
        _scheduled_market_sync,
        "interval",
        hours=4,
        id="market_incremental_sync",
        **base_job_kwargs,
    )
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        scheduler.add_job(
            _scheduled_market_sync,
            "date",
            run_date=datetime.now(UTC) + timedelta(seconds=10),
            id="market_incremental_sync_startup",
            **base_job_kwargs,
        )

    if sp500_cfg.refresh_hours > 0:
        async def _scheduled_sp500_sync():
            try:
                await sync_sp500_data(settings)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Scheduled S&P 500 sync failed: %s", exc)

        sp500_stale = is_sp500_sync_stale(
            settings.resolved_db_path,
            sp500_cfg.refresh_hours,
            reference_time=sp500_cfg.schedule_reference_time,
            timezone_name=sp500_cfg.schedule_timezone,
        )
        _register_scheduled_job(
            scheduler,
            job_id="sp500_periodic_sync",
            label="S&P 500 Flow",
            func=_scheduled_sp500_sync,
            refresh_hours=sp500_cfg.refresh_hours,
            reference_time=sp500_cfg.schedule_reference_time,
            timezone_name=sp500_cfg.schedule_timezone,
            model="yfinance",
            is_stale=sp500_stale and not os.environ.get("PYTEST_CURRENT_TEST"),
            catchup_delay_seconds=20,
            base_job_kwargs=base_job_kwargs,
        )

    async def _scheduled_model_portfolio_sync():
        try:
            await sync_model_portfolio_daily(settings, trigger="scheduled")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Scheduled daily Model Portfolio sync failed: %s", exc)

    mp_as_of = latest_model_portfolio_as_of(settings.resolved_db_path)
    mp_needs_bootstrap = mp_as_of is None or model_portfolio_needs_monitor_backfill(
        settings.resolved_db_path
    )
    mp_stale = mp_needs_bootstrap or is_run_stale_for_schedule(
        f"{mp_as_of}T22:15:00+00:00",
        refresh_hours=24,
        reference_time="22:15",
        timezone_name="UTC",
    )
    _register_scheduled_job(
        scheduler,
        job_id="model_portfolio_daily_sync",
        label="Model Portfolio",
        func=_scheduled_model_portfolio_sync,
        refresh_hours=24,
        reference_time="22:15",
        timezone_name="UTC",
        model="stage13-numpy",
        is_stale=mp_stale and not os.environ.get("PYTEST_CURRENT_TEST"),
        catchup_delay_seconds=15 if mp_needs_bootstrap else 30,
        base_job_kwargs=base_job_kwargs,
    )

    if settings.api_key:
        if hm_cfg.refresh_hours > 0:
            async def _scheduled_collect():
                try:
                    await collect_snapshot(settings)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Scheduled heatmap collection failed: %s", exc)

            hm_stale = is_snapshot_stale(
                settings.resolved_db_path,
                hm_cfg.refresh_hours,
                reference_time=hm_cfg.schedule_reference_time,
                timezone_name=hm_cfg.schedule_timezone,
            )
            _register_scheduled_job(
                scheduler,
                job_id="heatmap_periodic_collect",
                label="Heatmap",
                func=_scheduled_collect,
                refresh_hours=hm_cfg.refresh_hours,
                reference_time=hm_cfg.schedule_reference_time,
                timezone_name=hm_cfg.schedule_timezone,
                model=hm_cfg.model,
                is_stale=hm_stale,
                catchup_delay_seconds=15,
                base_job_kwargs=base_job_kwargs,
            )

        if news_cfg.refresh_hours > 0:
            async def _scheduled_briefing():
                try:
                    live_cfg = load_news_config(settings)
                    today_iso = (
                        datetime.now(resolve_timezone(live_cfg.schedule_timezone))
                        .date()
                        .isoformat()
                    )
                    if is_april_fools_date(today_iso):
                        logger.info(
                            "Skipping scheduled daily briefing on April 1 (%s) to prevent April Fools' jokes",
                            today_iso,
                        )
                        return
                    await generate_briefing(settings, briefing_date=today_iso, force=True)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Scheduled news briefing failed: %s", exc)

            news_today = datetime.now(resolve_timezone(news_cfg.schedule_timezone)).date()
            news_stale = is_briefing_stale(
                settings.resolved_db_path,
                news_cfg.refresh_hours,
                reference_time=news_cfg.schedule_reference_time,
                timezone_name=news_cfg.schedule_timezone,
            )
            _register_scheduled_job(
                scheduler,
                job_id="news_periodic_generate",
                label="News briefing",
                func=_scheduled_briefing,
                refresh_hours=news_cfg.refresh_hours,
                reference_time=news_cfg.schedule_reference_time,
                timezone_name=news_cfg.schedule_timezone,
                model=news_cfg.model,
                is_stale=news_stale and not is_april_fools_date(news_today),
                catchup_delay_seconds=25,
                base_job_kwargs=base_job_kwargs,
            )

        if conspiracy_cfg.refresh_hours > 0:
            async def _scheduled_conspiracy():
                try:
                    live_cfg = load_conspiracy_config(settings)
                    today_iso = (
                        datetime.now(resolve_timezone(live_cfg.schedule_timezone))
                        .date()
                        .isoformat()
                    )
                    if is_april_fools_date(today_iso):
                        logger.info(
                            "Skipping scheduled conspiratorial dossier on April 1 (%s) to prevent April Fools' jokes",
                            today_iso,
                        )
                        return
                    await generate_conspiracy_edition(
                        settings, edition_date=today_iso, force=True
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Scheduled conspiracy macro-synthesis failed: %s", exc)

            conspiracy_today = datetime.now(
                resolve_timezone(conspiracy_cfg.schedule_timezone)
            ).date()
            conspiracy_stale = is_conspiracy_stale(
                settings.resolved_db_path,
                conspiracy_cfg.refresh_hours,
                reference_time=conspiracy_cfg.schedule_reference_time,
                timezone_name=conspiracy_cfg.schedule_timezone,
                day_of_week=conspiracy_cfg.schedule_day_of_week,
            )
            _register_scheduled_job(
                scheduler,
                job_id="conspiracy_periodic_generate",
                label="Conspiratorial synthesis",
                func=_scheduled_conspiracy,
                refresh_hours=conspiracy_cfg.refresh_hours,
                reference_time=conspiracy_cfg.schedule_reference_time,
                timezone_name=conspiracy_cfg.schedule_timezone,
                model=conspiracy_cfg.model,
                is_stale=conspiracy_stale
                and not os.environ.get("PYTEST_CURRENT_TEST")
                and not is_april_fools_date(conspiracy_today),
                catchup_delay_seconds=35,
                base_job_kwargs=base_job_kwargs,
                day_of_week=conspiracy_cfg.schedule_day_of_week,
            )

    if not os.environ.get("PYTEST_CURRENT_TEST"):
        async def _startup_cache_warmup():
            try:
                await asyncio.to_thread(warm_sp500_caches, settings)
                await asyncio.to_thread(warm_heatmap_caches, settings)
                logger.info("Startup heatmap & S&P 500 caches warmed")
            except Exception as exc:  # noqa: BLE001
                logger.warning("Startup cache warm-up skipped: %s", exc)

        scheduler.add_job(
            _startup_cache_warmup,
            "date",
            run_date=datetime.now(UTC) + timedelta(seconds=1),
            id="startup_cache_warmup",
            **base_job_kwargs,
        )

    scheduler.start()

    try:
        yield
    finally:
        if scheduler:
            scheduler.shutdown(wait=False)


app = FastAPI(title="The Nashboard API", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)


@app.get("/api/health", response_model=HealthResponse)
def api_health():
    settings = get_settings()
    return HealthResponse(
        status="ok",
        openrouter_configured=bool(settings.api_key),
        default_model=settings.or_model,
    )


@app.get("/api/analytics/config", response_model=AnalyticsConfigResponse)
def api_analytics_config():
    cfg = load_analytics_config(get_settings())
    return AnalyticsConfigResponse(
        enabled=cfg.enabled,
        ga_measurement_id=cfg.ga_measurement_id or None,
    )


@app.get("/api/legal/config", response_model=LegalConfigResponse)
def api_legal_config():
    cfg = load_legal_config(get_settings())
    return LegalConfigResponse(
        enabled=cfg.enabled,
        operator_name=cfg.operator_name,
        location=cfg.location,
        contact_email=cfg.contact_email,
    )


app.include_router(news.router)
app.include_router(conspiracy.router)
app.include_router(heatmap.router)
app.include_router(sp500.router)
app.include_router(indices.router)
app.include_router(volatility.router)
app.include_router(model_portfolio.router)


def _mount_static_spa(application: FastAPI) -> None:
    static_dir: Path = get_settings().resolved_static_dir
    if not static_dir.is_dir():
        return

    assets_dir = static_dir / "assets"
    if assets_dir.is_dir():
        application.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    index_file = static_dir / "index.html"

    @application.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        candidate = (static_dir / full_path).resolve()
        if full_path and candidate.is_file() and candidate.is_relative_to(static_dir):
            return FileResponse(str(candidate))
        if index_file.is_file():
            return FileResponse(str(index_file))
        raise HTTPException(status_code=404, detail="Frontend build not found")


_mount_static_spa(app)
