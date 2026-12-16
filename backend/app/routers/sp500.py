from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from app.config import get_settings, load_sp500_config
from app.models import (
    IndexHistoryResponse,
    Sp500ConfigResponse,
    Sp500HeatmapResponse,
    Sp500HistoryResponse,
    Sp500SectorRotationResponse,
    Sp500StockDetailResponse,
    Sp500SyncStatus,
)
from app.routers.indices import HistoryQueryParams
from app.security import require_admin_token
from app.services.http_cache import build_cached_json_response
from app.services.scheduler import compute_schedule_slots
from app.services.sector_rotation import get_sp500_sector_rotation_payload
from app.services.sp500 import (
    get_sp500_heatmap_payload,
    get_sp500_history_payload,
    get_sp500_sector_etf_history,
    get_sp500_stock_detail,
    get_sp500_stock_history,
    sync_sp500_data,
)

router = APIRouter(prefix="/api/sp500", tags=["sp500"])


@router.get("/config", response_model=Sp500ConfigResponse)
def api_sp500_config():
    settings = get_settings()
    cfg = load_sp500_config(settings)
    slots: list[str] = []
    next_run_at: str | None = None
    if cfg.refresh_hours > 0:
        _, next_slot, slots = compute_schedule_slots(
            cfg.refresh_hours,
            reference_time=cfg.schedule_reference_time,
            timezone_name=cfg.schedule_timezone,
        )
        next_run_at = next_slot.isoformat()
    return Sp500ConfigResponse(
        refresh_hours=cfg.refresh_hours,
        schedule_reference_time=cfg.schedule_reference_time,
        schedule_timezone=cfg.schedule_timezone,
        schedule_slots=slots,
        next_run_at=next_run_at,
        stream_max_years=cfg.stream_max_years,
        history_max_tickers=cfg.history_max_tickers,
        metadata_refresh_hours=cfg.metadata_refresh_hours,
        color_saturation_pct=cfg.color_saturation_pct,
        sector_etfs=cfg.sector_etfs,
        config_path=str(settings.resolved_sp500_config_path),
    )


@router.get("/heatmap", response_model=Sp500HeatmapResponse)
def api_sp500_heatmap(
    request: Request,
    timeframe: str = Query(default="3d"),
    sector: str = Query(default="ALL"),
    limit: int = Query(default=0, ge=0, le=600),
):
    payload = get_sp500_heatmap_payload(
        settings=get_settings(),
        timeframe=timeframe,
        sector=sector,
        limit=limit,
    )
    return build_cached_json_response(payload, request.headers.get("accept-encoding"))


@router.get("/history", response_model=Sp500HistoryResponse)
def api_sp500_history(
    request: Request,
    timeframe: str = Query(default="3d"),
    history_timeframe: str | None = Query(default=None),
    window_days: int = Query(default=5, ge=1, le=30),
    sector: str = Query(default="ALL"),
    tickers: str | None = Query(default=None, description="Comma-separated ticker symbols"),
    max_tickers: int | None = Query(default=None, ge=0, le=50),
    include_sectors: bool = Query(default=True),
    include_tickers: bool = Query(default=True),
):
    ticker_list = [t.strip() for t in tickers.split(",") if t.strip()] if tickers else None
    payload = get_sp500_history_payload(
        settings=get_settings(),
        timeframe=timeframe,
        window_days=window_days,
        sector=sector,
        tickers=ticker_list,
        max_tickers=max_tickers,
        history_timeframe=history_timeframe,
        include_sectors=include_sectors,
        include_tickers=include_tickers,
    )
    return build_cached_json_response(payload, request.headers.get("accept-encoding"))


@router.get("/sector-rotation", response_model=Sp500SectorRotationResponse)
def api_sp500_sector_rotation(
    request: Request,
    horizon: str = Query(default="3m"),
):
    payload = get_sp500_sector_rotation_payload(
        settings=get_settings(),
        horizon=horizon,
    )
    return build_cached_json_response(payload, request.headers.get("accept-encoding"))


@router.get("/stock/{symbol}/history", response_model=IndexHistoryResponse)
async def api_sp500_stock_history(
    symbol: str,
    params: Annotated[HistoryQueryParams, Depends()],
):
    try:
        return await get_sp500_stock_history(
            settings=get_settings(),
            symbol=symbol,
            **vars(params),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/sector/{sector}/history", response_model=IndexHistoryResponse)
async def api_sp500_sector_history(
    sector: str,
    params: Annotated[HistoryQueryParams, Depends()],
):
    try:
        return await get_sp500_sector_etf_history(
            settings=get_settings(),
            sector=sector,
            **vars(params),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/stock/{symbol}", response_model=Sp500StockDetailResponse)
def api_sp500_stock_detail(
    symbol: str,
    timeframe: str = Query(default="3d"),
):
    try:
        return get_sp500_stock_detail(
            settings=get_settings(),
            symbol=symbol,
            timeframe=timeframe,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post(
    "/sync",
    response_model=Sp500SyncStatus,
    dependencies=[Depends(require_admin_token)],
)
async def api_sp500_sync(force: bool = Query(default=False)):
    return await sync_sp500_data(get_settings(), force=force)
