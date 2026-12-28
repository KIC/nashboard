from fastapi import APIRouter, Depends, HTTPException, Query, Request

from app.config import get_settings
from app.models import (
    ModelPortfolioRefreshResponse,
    ModelPortfolioResponse,
    ModelPortfolioSyncLogEntry,
)
from app.security import require_admin_token
from app.services.http_cache import build_cached_json_response
from app.services.model_portfolio import (
    build_model_portfolio_response,
    clear_model_portfolio_cache,
    get_model_portfolio_payload,
    get_model_portfolio_sync_logs,
)
from app.services.model_portfolio_daily import sync_model_portfolio_daily

router = APIRouter(prefix="/api/model-portfolio", tags=["model-portfolio"])


@router.get("/overview", response_model=ModelPortfolioResponse)
def api_model_portfolio_overview(request: Request):
    try:
        payload = get_model_portfolio_payload(get_settings())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return build_cached_json_response(payload, request.headers.get("accept-encoding"))


@router.get(
    "/logs",
    response_model=list[ModelPortfolioSyncLogEntry],
    dependencies=[Depends(require_admin_token)],
)
def api_model_portfolio_logs(limit: int = Query(default=20, ge=1, le=200)):
    """Admin-only debug log endpoint for daily Model Portfolio sync runs."""
    return get_model_portfolio_sync_logs(get_settings().resolved_db_path, limit=limit)


@router.post("/refresh", response_model=ModelPortfolioRefreshResponse)
async def api_model_portfolio_refresh(_: None = Depends(require_admin_token)):
    """Admin-only endpoint to run the daily pure-NumPy model portfolio sync & refresh cache."""
    settings = get_settings()
    try:
        await sync_model_portfolio_daily(settings, trigger="admin_api")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    clear_model_portfolio_cache()
    try:
        model = build_model_portfolio_response(settings)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return ModelPortfolioRefreshResponse(
        status="reloaded",
        as_of_date=model.as_of_date,
        has_stale_data=model.has_stale_data,
        stale_count=model.stale_count,
        checked_at=model.checked_at,
    )
