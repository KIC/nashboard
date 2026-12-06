from typing import Literal

from fastapi import APIRouter, HTTPException, Query

from app.config import get_settings
from app.models import IndexHistoryResponse, IndexQuote
from app.services.indices import INDEX_MAP, get_index_history, list_world_indices

router = APIRouter(prefix="/api/indices", tags=["indices"])


@router.get("/list", response_model=list[IndexQuote])
async def api_list_indices():
    return await list_world_indices(get_settings())


@router.get("/{symbol}/history", response_model=IndexHistoryResponse)
async def api_index_history(
    symbol: str,
    period: str = Query(default="1y"),
    interval: str = Query(default="1d"),
    percentile: float = Query(default=95.0, ge=0.0, le=100.0),
    return_mode: Literal["close_to_close", "open_to_close"] = Query(default="close_to_close"),
    tenkan: int = Query(default=9, ge=2, le=100),
    kijun: int = Query(default=26, ge=2, le=200),
    senkou_b: int = Query(default=52, ge=2, le=300),
    displacement: int = Query(default=26, ge=1, le=120),
):
    if symbol not in INDEX_MAP:
        raise HTTPException(status_code=404, detail=f"Unsupported index symbol: {symbol}")
    return await get_index_history(
        settings=get_settings(),
        symbol=symbol,
        period=period,
        interval=interval,
        percentile=percentile,
        return_mode=return_mode,
        tenkan=tenkan,
        kijun=kijun,
        senkou_b=senkou_b,
        displacement=displacement,
    )
