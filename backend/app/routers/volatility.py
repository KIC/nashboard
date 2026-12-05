from fastapi import APIRouter, Query

from app.config import get_settings
from app.models import VolatilityOverviewResponse
from app.services.volatility import get_volatility_overview

router = APIRouter(prefix="/api/volatility", tags=["volatility"])


@router.get("/overview", response_model=VolatilityOverviewResponse)
async def api_volatility_overview(
    period: str = Query(default="1y"),
    window: int = Query(default=20, ge=5, le=252),
):
    return await get_volatility_overview(
        settings=get_settings(),
        period=period,
        window=window,
    )
