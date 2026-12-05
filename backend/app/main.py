import logging
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings, load_heatmap_config, load_news_config
from app.db import init_db
from app.models import HealthResponse
from app.routers import heatmap, indices, news, volatility
from app.services.heatmap import collect_snapshot, list_snapshots
from app.services.news_list import generate_briefing, latest_briefing_created_at

logger = logging.getLogger("nashboard")


def is_snapshot_stale(
    db_path: Path,
    refresh_hours: int,
    now: datetime | None = None,
) -> bool:
    """Return True when no heatmap snapshot exists or the latest is older than refresh_hours."""
    snapshots = list_snapshots(db_path, limit=1)
    if not snapshots:
        return True
    ref_now = now or datetime.now(UTC)
    collected_dt = datetime.fromisoformat(snapshots[0].collected_at)
    if collected_dt.tzinfo is None:
        collected_dt = collected_dt.replace(tzinfo=UTC)
    return (ref_now - collected_dt) >= timedelta(hours=refresh_hours)


def is_briefing_stale(
    db_path: Path,
    refresh_hours: int,
    now: datetime | None = None,
) -> bool:
    """Return True when no briefing exists or the latest is older than refresh_hours."""
    created_at = latest_briefing_created_at(db_path)
    if not created_at:
        return True
    ref_now = now or datetime.now(UTC)
    created_dt = datetime.fromisoformat(created_at)
    if created_dt.tzinfo is None:
        created_dt = created_dt.replace(tzinfo=UTC)
    return (ref_now - created_dt) >= timedelta(hours=refresh_hours)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    init_db(settings.resolved_db_path)

    hm_cfg = load_heatmap_config(settings)
    news_cfg = load_news_config(settings)
    scheduler: AsyncIOScheduler | None = None

    if settings.api_key and (hm_cfg.refresh_hours > 0 or news_cfg.refresh_hours > 0):
        scheduler = AsyncIOScheduler()
        base_job_kwargs: dict[str, Any] = {
            "coalesce": True,
            "max_instances": 1,
            "misfire_grace_time": None,
        }

        if hm_cfg.refresh_hours > 0:
            async def _scheduled_collect():
                try:
                    await collect_snapshot(settings)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Scheduled heatmap collection failed: %s", exc)

            hm_stale = is_snapshot_stale(settings.resolved_db_path, hm_cfg.refresh_hours)
            hm_kwargs = dict(base_job_kwargs)
            if hm_stale:
                hm_kwargs["next_run_time"] = datetime.now(UTC) + timedelta(seconds=15)

            scheduler.add_job(
                _scheduled_collect,
                "interval",
                hours=hm_cfg.refresh_hours,
                id="heatmap_periodic_collect",
                **hm_kwargs,
            )
            logger.info(
                "Heatmap scheduler enabled every %dh (model=%s, startup catch-up=%s)",
                hm_cfg.refresh_hours,
                hm_cfg.model,
                hm_stale,
            )

        if news_cfg.refresh_hours > 0:
            async def _scheduled_briefing():
                try:
                    today_iso = datetime.now(UTC).date().isoformat()
                    await generate_briefing(settings, briefing_date=today_iso, force=True)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Scheduled news briefing failed: %s", exc)

            news_stale = is_briefing_stale(settings.resolved_db_path, news_cfg.refresh_hours)
            news_kwargs = dict(base_job_kwargs)
            if news_stale:
                news_kwargs["next_run_time"] = datetime.now(UTC) + timedelta(seconds=25)

            scheduler.add_job(
                _scheduled_briefing,
                "interval",
                hours=news_cfg.refresh_hours,
                id="news_periodic_generate",
                **news_kwargs,
            )
            logger.info(
                "News briefing scheduler enabled every %dh (model=%s, startup catch-up=%s)",
                news_cfg.refresh_hours,
                news_cfg.model,
                news_stale,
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


@app.get("/api/health", response_model=HealthResponse)
def api_health():
    settings = get_settings()
    return HealthResponse(
        status="ok",
        openrouter_configured=bool(settings.api_key),
        default_model=settings.or_model,
    )


app.include_router(news.router)
app.include_router(heatmap.router)
app.include_router(indices.router)
app.include_router(volatility.router)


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
