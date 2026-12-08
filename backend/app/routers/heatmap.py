from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from app.config import get_settings, load_heatmap_config
from app.models import (
    CollectHeatmapRequest,
    HeatmapConfigResponse,
    HeatmapHistoryResponse,
    HeatmapMatrixResponse,
    OutletInfo,
    SnapshotSummary,
)
from app.security import require_admin_token
from app.services.heatmap import (
    collect_snapshot,
    compute_heatmap_history,
    compute_heatmap_matrix,
    get_heatmap_history_payload,
    get_heatmap_matrix_payload,
    list_snapshots,
)
from app.services.http_cache import build_cached_json_response
from app.services.openrouter import OpenRouterError
from app.services.scheduler import compute_schedule_slots

router = APIRouter(prefix="/api/heatmap", tags=["heatmap"])


@router.get("/outlets", response_model=list[OutletInfo])
def api_list_outlets():
    return load_heatmap_config(get_settings()).outlets


@router.get("/config", response_model=HeatmapConfigResponse)
def api_heatmap_config():
    settings = get_settings()
    cfg = load_heatmap_config(settings)
    slots: list[str] = []
    next_run_at: str | None = None
    if cfg.refresh_hours > 0:
        _, next_slot, slots = compute_schedule_slots(
            cfg.refresh_hours,
            reference_time=cfg.schedule_reference_time,
            timezone_name=cfg.schedule_timezone,
        )
        next_run_at = next_slot.isoformat()
    return HeatmapConfigResponse(
        model=cfg.model,
        refresh_hours=cfg.refresh_hours,
        schedule_reference_time=cfg.schedule_reference_time,
        schedule_timezone=cfg.schedule_timezone,
        schedule_slots=slots,
        next_run_at=next_run_at,
        max_article_age_hours=cfg.max_article_age_hours,
        history_max_topics=cfg.history_max_topics,
        max_items_per_outlet=cfg.max_items_per_outlet,
        max_headlines_per_run=cfg.max_headlines_per_run,
        regions=cfg.regions,
        config_path=str(settings.resolved_heatmap_config_path),
    )


@router.get("/snapshots", response_model=list[SnapshotSummary])
def api_list_snapshots(limit: int = Query(default=25, ge=1, le=200)):
    return list_snapshots(get_settings().resolved_db_path, limit=limit)


@router.post(
    "/collect",
    response_model=SnapshotSummary,
    dependencies=[Depends(require_admin_token)],
)
async def api_collect_snapshot(req: CollectHeatmapRequest | None = None):
    settings = get_settings()
    try:
        return await collect_snapshot(
            settings=settings,
            rescore=req.rescore if req else False,
        )
    except OpenRouterError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/matrix", response_model=HeatmapMatrixResponse)
def api_heatmap_matrix(
    request: Request = None,  # type: ignore[assignment]
    timeframe_days: int = Query(default=3, ge=0, le=365),
    group_by: Literal["region", "outlet"] = Query(default="region"),
    sort_by: Literal["coverage", "disagreement", "sentiment"] = Query(default="coverage"),
    min_mentions: int = Query(default=1, ge=1, le=50),
    min_outlets: int = Query(default=1, ge=1, le=50),
    include_other: bool = Query(default=False),
):
    settings = get_settings()
    cfg = load_heatmap_config(settings)
    if request is None:
        return compute_heatmap_matrix(
            db_path=settings.resolved_db_path,
            timeframe_days=timeframe_days,
            group_by=group_by,
            sort_by=sort_by,
            min_mentions=min_mentions,
            min_outlets=min_outlets,
            include_other=include_other,
            outlets=cfg.outlets,
        )
    payload = get_heatmap_matrix_payload(
        db_path=settings.resolved_db_path,
        timeframe_days=timeframe_days,
        group_by=group_by,
        sort_by=sort_by,
        min_mentions=min_mentions,
        min_outlets=min_outlets,
        include_other=include_other,
        outlets=cfg.outlets,
    )
    return build_cached_json_response(payload, request.headers.get("accept-encoding"))


@router.get("/history", response_model=HeatmapHistoryResponse)
def api_heatmap_history(
    request: Request = None,  # type: ignore[assignment]
    timeframe_days: int = Query(default=30, ge=0, le=365),
    window_days: int = Query(default=3, ge=1, le=60),
    region: str = Query(default="ALL"),
    topics: str | None = Query(default=None, description="Comma-separated topic slugs"),
    include_other: bool = Query(default=False),
    max_topics: int | None = Query(default=None, ge=0, le=500),
):
    settings = get_settings()
    cfg = load_heatmap_config(settings)
    effective_max_topics = cfg.history_max_topics if max_topics is None else max_topics
    topic_list = [t.strip() for t in topics.split(",") if t.strip()] if topics else None
    if request is None:
        return compute_heatmap_history(
            db_path=settings.resolved_db_path,
            timeframe_days=timeframe_days,
            window_days=window_days,
            region=region,
            topic_slugs=topic_list,
            include_other=include_other,
            max_topics=effective_max_topics,
            outlets=cfg.outlets,
        )
    payload = get_heatmap_history_payload(
        db_path=settings.resolved_db_path,
        timeframe_days=timeframe_days,
        window_days=window_days,
        region=region,
        topic_slugs=topic_list,
        include_other=include_other,
        max_topics=effective_max_topics,
        outlets=cfg.outlets,
    )
    return build_cached_json_response(payload, request.headers.get("accept-encoding"))
