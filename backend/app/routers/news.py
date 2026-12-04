from fastapi import APIRouter, HTTPException, Query

from app.config import get_settings
from app.models import BriefingResponse, BriefingSummary, GenerateBriefingRequest
from app.services.news_list import generate_briefing, get_briefing, list_briefings
from app.services.openrouter import OpenRouterError

router = APIRouter(prefix="/api/news", tags=["news"])


@router.get("/briefings", response_model=list[BriefingSummary])
def api_list_briefings():
    return list_briefings(get_settings())


@router.get("/briefings/{briefing_date}", response_model=BriefingResponse)
def api_get_briefing(briefing_date: str, model: str | None = Query(default=None)):
    briefing = get_briefing(get_settings(), briefing_date=briefing_date, model=model)
    if not briefing:
        raise HTTPException(status_code=404, detail=f"No cached briefing for {briefing_date}")
    return briefing


@router.post("/generate", response_model=BriefingResponse)
async def api_generate_briefing(req: GenerateBriefingRequest):
    settings = get_settings()
    try:
        return await generate_briefing(
            settings=settings,
            briefing_date=req.date,
            model=req.model,
            force=req.force,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid date format: {exc}") from exc
    except OpenRouterError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
