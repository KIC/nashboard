from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query

from app.config import get_settings, load_ratios_config
from app.models import IndexHistoryResponse, IndexQuote, RatioQuote
from app.services.indices import (
    INDEX_MAP,
    get_index_history,
    get_ratio_history,
    list_ratio_quotes,
    list_world_indices,
)

router = APIRouter(prefix="/api/indices", tags=["indices"])


class HistoryQueryParams:
    """Shared chart query parameters for world index and ratio history endpoints."""

    def __init__(
        self,
        period: str = Query(default="1y"),
        interval: str = Query(default="1d"),
        percentile: float = Query(default=95.0, ge=0.0, le=100.0),
        return_mode: Literal["close_to_close", "open_to_close"] = Query(default="close_to_close"),
        tenkan: int = Query(default=9, ge=2, le=100),
        kijun: int = Query(default=26, ge=2, le=200),
        senkou_b: int = Query(default=52, ge=2, le=300),
        displacement: int = Query(default=26, ge=1, le=120),
    ) -> None:
        self.period = period
        self.interval = interval
        self.percentile = percentile
        self.return_mode = return_mode
        self.tenkan = tenkan
        self.kijun = kijun
        self.senkou_b = senkou_b
        self.displacement = displacement


@router.get("/list", response_model=list[IndexQuote])
async def api_list_indices():
    return await list_world_indices(get_settings())


@router.get("/ratios", response_model=list[RatioQuote])
async def api_list_ratios():
    return await list_ratio_quotes(get_settings())


@router.get("/ratios/{ratio_id}/history", response_model=IndexHistoryResponse)
async def api_ratio_history(
    ratio_id: str,
    params: Annotated[HistoryQueryParams, Depends()],
):
    settings = get_settings()
    cfg = load_ratios_config(settings)
    ratio = next((item for item in cfg.ratios if item.id == ratio_id), None)
    if ratio is None:
        raise HTTPException(status_code=404, detail=f"Unsupported ratio id: {ratio_id}")
    return await get_ratio_history(
        settings=settings,
        ratio=ratio,
        **vars(params),
    )


@router.get("/{symbol}/history", response_model=IndexHistoryResponse)
async def api_index_history(
    symbol: str,
    params: Annotated[HistoryQueryParams, Depends()],
):
    if symbol not in INDEX_MAP:
        raise HTTPException(status_code=404, detail=f"Unsupported index symbol: {symbol}")
    return await get_index_history(
        settings=get_settings(),
        symbol=symbol,
        **vars(params),
    )
