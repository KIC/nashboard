from fastapi import APIRouter, Depends, HTTPException, Request

from app.config import get_settings
from app.models import ModelPortfolioRefreshResponse, ModelPortfolioResponse
from app.security import require_admin_token
from app.services.http_cache import build_cached_json_response
from app.services.model_portfolio import (
    build_model_portfolio_response,
    clear_bundle_cache,
    get_model_portfolio_payload,
)

router = APIRouter(prefix="/api/model-portfolio", tags=["model-portfolio"])


@router.get("/overview", response_model=ModelPortfolioResponse)
def api_model_portfolio_overview(request: Request):
    try:
        payload = get_model_portfolio_payload(get_settings())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return build_cached_json_response(payload, request.headers.get("accept-encoding"))


@router.post("/refresh", response_model=ModelPortfolioRefreshResponse)
def api_model_portfolio_refresh(_: None = Depends(require_admin_token)):
    """Admin-only endpoint to reload the exported bundle cache and re-check freshness."""
    clear_bundle_cache()
    try:
        model = build_model_portfolio_response(get_settings())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return ModelPortfolioRefreshResponse(
        status="reloaded",
        as_of_date=model.as_of_date,
        has_stale_data=model.has_stale_data,
        stale_count=model.stale_count,
        checked_at=model.checked_at,
    )
