from fastapi import APIRouter, Depends, HTTPException, Query

from app.config import get_settings, load_conspiracy_config
from app.models import (
    ConspiracyConfigResponse,
    ConspiracyEditionResponse,
    ConspiracyEditionSummary,
    ConspiracyHistoryResponse,
    GenerateConspiracyRequest,
)
from app.security import require_admin_token
from app.services.conspiracy import (
    generate_conspiracy_edition,
    get_conspiracy_edition,
    get_conspiracy_history,
    list_conspiracy_editions,
)
from app.services.openrouter import OpenRouterError
from app.services.scheduler import compute_schedule_slots

router = APIRouter(prefix="/api/conspiracy", tags=["conspiracy"])


@router.get("/config", response_model=ConspiracyConfigResponse)
def api_conspiracy_config():
    settings = get_settings()
    cfg = load_conspiracy_config(settings)
    slots: list[str] = []
    next_run_at: str | None = None
    if cfg.refresh_hours > 0:
        _, next_slot, slots = compute_schedule_slots(
            cfg.refresh_hours,
            reference_time=cfg.schedule_reference_time,
            timezone_name=cfg.schedule_timezone,
            day_of_week=cfg.schedule_day_of_week,
        )
        next_run_at = next_slot.isoformat()
    return ConspiracyConfigResponse(
        model=cfg.model,
        refresh_hours=cfg.refresh_hours,
        lookback_days=cfg.lookback_days,
        schedule_day_of_week=cfg.schedule_day_of_week,
        schedule_reference_time=cfg.schedule_reference_time,
        schedule_timezone=cfg.schedule_timezone,
        schedule_slots=slots,
        next_run_at=next_run_at,
        max_tracked_theories=cfg.max_tracked_theories,
        web_search_max_results=cfg.web_search_max_results,
        web_search_max_total_results=cfg.web_search_max_total_results,
        config_path=str(settings.resolved_conspiracy_config_path),
    )


@router.get("/editions", response_model=list[ConspiracyEditionSummary])
def api_list_conspiracy_editions():
    return list_conspiracy_editions(get_settings())


@router.get("/history", response_model=ConspiracyHistoryResponse)
def api_conspiracy_history():
    return get_conspiracy_history(get_settings())


@router.get("/editions/{edition_date}", response_model=ConspiracyEditionResponse)
def api_get_conspiracy_edition(
    edition_date: str,
    model: str | None = Query(default=None),
    edition_id: int | None = Query(default=None, alias="id"),
):
    edition = get_conspiracy_edition(
        get_settings(),
        edition_date=edition_date,
        model=model,
        edition_id=edition_id,
    )
    if not edition:
        raise HTTPException(status_code=404, detail=f"No cached conspiracy dossier for {edition_date}")
    return edition


@router.post(
    "/generate",
    response_model=ConspiracyEditionResponse,
    dependencies=[Depends(require_admin_token)],
)
async def api_generate_conspiracy_edition(req: GenerateConspiracyRequest):
    settings = get_settings()
    try:
        return await generate_conspiracy_edition(
            settings=settings,
            edition_date=req.date,
            force=req.force,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid date format: {exc}") from exc
    except OpenRouterError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
