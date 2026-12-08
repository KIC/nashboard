import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from app.config import Settings, load_news_config
from app.db import get_conn
from app.models import BriefingResponse, BriefingSummary, Citation
from app.services.openrouter import (
    generate_web_search_briefing,
    validate_briefing_output,
)
from app.services.scheduler import resolve_timezone


def compute_prompt_date_window(edition_date: str, lookback_days: int = 1) -> tuple[str, str]:
    """Return (start_date, edition_date) where start_date = edition_date - lookback_days."""
    edition_dt = date.fromisoformat(edition_date)
    start_dt = edition_dt - timedelta(days=max(0, int(lookback_days)))
    return start_dt.isoformat(), edition_dt.isoformat()


def format_briefing_date(iso_date: str) -> str:
    """Format YYYY-MM-DD into a clear calendar string for the prompt."""
    parsed = date.fromisoformat(iso_date)
    return f"{parsed.isoformat()} ({parsed.strftime('%A, %B %-d, %Y')})"


def render_news_prompt(
    briefing_date: str,
    prompt_path: Path,
    today_date: str | None = None,
) -> str:
    """Load news.prompt and replace [DATE] (start date) and [TODAY] (current date) placeholders."""
    template = prompt_path.read_text(encoding="utf-8")
    current_iso = today_date or date.today().isoformat()
    return (
        template.replace("[TODAY]", format_briefing_date(current_iso))
        .replace("[DATE]", format_briefing_date(briefing_date))
    )


def _row_to_response(row, cached: bool) -> BriefingResponse:
    raw_citations = json.loads(row["citations_json"] or "[]")
    citations = [Citation(**c) for c in raw_citations]
    return BriefingResponse(
        id=row["id"],
        briefing_date=row["briefing_date"],
        model=row["model"],
        prompt_rendered=row["prompt_rendered"],
        content_markdown=row["content_markdown"],
        citations=citations,
        created_at=row["created_at"],
        cached=cached,
    )


def list_briefings(settings: Settings) -> list[BriefingSummary]:
    with get_conn(settings.resolved_db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, briefing_date, model, created_at, citations_json
            FROM briefings
            ORDER BY briefing_date DESC, created_at DESC, id DESC
            """
        ).fetchall()

    return [
        BriefingSummary(
            id=r["id"],
            briefing_date=r["briefing_date"],
            model=r["model"],
            created_at=r["created_at"],
            citation_count=len(json.loads(r["citations_json"] or "[]")),
        )
        for r in rows
    ]


def latest_briefing_created_at(db_path: Path) -> str | None:
    with get_conn(db_path) as conn:
        row = conn.execute(
            """
            SELECT content_markdown, citations_json, created_at
            FROM briefings
            ORDER BY created_at DESC, id DESC
            LIMIT 1
            """
        ).fetchone()
    if not row:
        return None
    raw_citations = json.loads(row["citations_json"] or "[]")
    citations = [Citation(**c) for c in raw_citations]
    if validate_briefing_output(row["content_markdown"], citations) is not None:
        return None
    return str(row["created_at"])


def get_briefing(
    settings: Settings,
    briefing_date: str,
    model: str | None = None,
    briefing_id: int | None = None,
) -> BriefingResponse | None:
    with get_conn(settings.resolved_db_path) as conn:
        if briefing_id is not None:
            row = conn.execute(
                "SELECT * FROM briefings WHERE id = ? AND briefing_date = ?",
                (briefing_id, briefing_date),
            ).fetchone()
        elif model:
            row = conn.execute(
                """
                SELECT * FROM briefings
                WHERE briefing_date = ? AND model = ?
                ORDER BY created_at DESC, id DESC
                LIMIT 1
                """,
                (briefing_date, model),
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT * FROM briefings
                WHERE briefing_date = ?
                ORDER BY created_at DESC, id DESC
                LIMIT 1
                """,
                (briefing_date,),
            ).fetchone()

    return _row_to_response(row, cached=True) if row else None


async def generate_briefing(
    settings: Settings,
    briefing_date: str | None = None,
    force: bool = False,
) -> BriefingResponse:
    news_cfg = load_news_config(settings)
    tz = resolve_timezone(news_cfg.schedule_timezone)
    target_date = briefing_date or datetime.now(tz).date().isoformat()
    # Validate ISO date format cleanly and compute [DATE] = t - lookback_days, [TODAY] = t
    start_date, today_date = compute_prompt_date_window(
        target_date, lookback_days=news_cfg.lookback_days
    )
    target_model = news_cfg.model

    if not force:
        existing = get_briefing(settings, target_date, target_model)
        if existing and validate_briefing_output(existing.content_markdown, existing.citations) is None:
            return existing

    rendered = render_news_prompt(
        start_date, settings.resolved_news_prompt_path, today_date=today_date
    )
    content_markdown, citations = await generate_web_search_briefing(
        api_key=settings.api_key,
        prompt=rendered,
        model=target_model,
        max_results=news_cfg.web_search_max_results,
        max_total_results=news_cfg.web_search_max_total_results,
    )
    created_at = datetime.now(UTC).isoformat()
    citations_json = json.dumps([c.model_dump() for c in citations])

    with get_conn(settings.resolved_db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO briefings (briefing_date, model, prompt_rendered, content_markdown, citations_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (target_date, target_model, rendered, content_markdown, citations_json, created_at),
        )
        row = conn.execute(
            "SELECT * FROM briefings WHERE id = ?",
            (cur.lastrowid,),
        ).fetchone()

    return _row_to_response(row, cached=False)
