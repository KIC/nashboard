import logging
from contextlib import asynccontextmanager
from pathlib import Path

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.db import init_db
from app.models import HealthResponse
from app.routers import heatmap, indices, news
from app.services.heatmap import collect_snapshot

logger = logging.getLogger("nashboard")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    init_db(settings.resolved_db_path)

    scheduler: AsyncIOScheduler | None = None
    if settings.heatmap_refresh_hours > 0 and settings.api_key:
        scheduler = AsyncIOScheduler()

        async def _scheduled_collect():
            try:
                await collect_snapshot(settings)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Scheduled heatmap collection failed: %s", exc)

        scheduler.add_job(
            _scheduled_collect,
            "interval",
            hours=settings.heatmap_refresh_hours,
            id="heatmap_periodic_collect",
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
