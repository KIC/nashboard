from fastapi import APIRouter, Depends, HTTPException, Query

from app.config import get_settings, load_news_config
from app.models import (
    BriefingResponse,
    BriefingSummary,
    GenerateBriefingRequest,
    NewsConfigResponse,
)
from app.security import require_admin_token
from app.services.news_list import generate_briefing, get_briefing, list_briefings
from app.services.openrouter import OpenRouterError
from app.services.scheduler import compute_schedule_slots

router = APIRouter(prefix="/api/news", tags=["news"])


@router.get("/config", response_model=NewsConfigResponse)
def api_news_config():
    settings = get_settings()
    cfg = load_news_config(settings)
    slots: list[str] = []
    next_run_at: str | None = None
    if cfg.refresh_hours > 0:
        _, next_slot, slots = compute_schedule_slots(
            cfg.refresh_hours,
            reference_time=cfg.schedule_reference_time,
            timezone_name=cfg.schedule_timezone,
        )
        next_run_at = next_slot.isoformat()
    return NewsConfigResponse(
        model=cfg.model,
        refresh_hours=cfg.refresh_hours,
        lookback_days=cfg.lookback_days,
        schedule_reference_time=cfg.schedule_reference_time,
        schedule_timezone=cfg.schedule_timezone,
        schedule_slots=slots,
        next_run_at=next_run_at,
        web_search_max_results=cfg.web_search_max_results,
        web_search_max_total_results=cfg.web_search_max_total_results,
        config_path=str(settings.resolved_news_config_path),
    )


@router.get("/briefings", response_model=list[BriefingSummary])
def api_list_briefings():
    return list_briefings(get_settings())


@router.get("/briefings/{briefing_date}", response_model=BriefingResponse)
def api_get_briefing(
    briefing_date: str,
    model: str | None = Query(default=None),
    briefing_id: int | None = Query(default=None, alias="id"),
):
    briefing = get_briefing(
        get_settings(),
        briefing_date=briefing_date,
        model=model,
        briefing_id=briefing_id,
    )
    if not briefing:
        raise HTTPException(status_code=404, detail=f"No cached briefing for {briefing_date}")
    return briefing


@router.post(
    "/generate",
    response_model=BriefingResponse,
    dependencies=[Depends(require_admin_token)],
)
async def api_generate_briefing(req: GenerateBriefingRequest):
    settings = get_settings()
    try:
        return await generate_briefing(
            settings=settings,
            briefing_date=req.date,
            force=req.force,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid date format: {exc}") from exc
    except OpenRouterError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
