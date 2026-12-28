import json
import logging
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from app.config import Settings, load_news_config
from app.db import get_conn
from app.models import BriefingResponse, BriefingSummary, Citation
from app.services.april_fools import (
    APRIL_FOOLS_RULE_PROMPT,
    APRIL_FOOLS_SQL_DATE_CLAUSE,
    is_april_fools_date,
    is_april_fools_url,
    is_date_window_touching_april_first,
    strip_april_fools_content,
)
from app.services.openrouter import (
    generate_web_search_briefing,
    validate_briefing_output,
)
from app.services.scheduler import resolve_timezone

logger = logging.getLogger("nashboard.news")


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
    rendered = (
        template.replace("[TODAY]", format_briefing_date(current_iso))
        .replace("[DATE]", format_briefing_date(briefing_date))
    )
    if is_date_window_touching_april_first(briefing_date, current_iso):
        rendered = f"{rendered.rstrip()}\n\n**April 1 Exclusion:** {APRIL_FOOLS_RULE_PROMPT}"
    return rendered


def _parse_citations_clean(row) -> tuple[str, list[Citation]]:
    citations = [Citation(**c) for c in json.loads(row["citations_json"] or "[]")]
    content_markdown, citations, _ = strip_april_fools_content(row["content_markdown"], citations)
    return content_markdown, citations


def _count_clean_citations(citations_json: str | None) -> int:
    return sum(
        1
        for c in json.loads(citations_json or "[]")
        if not is_april_fools_url(str(c.get("url", "")))
    )


def _latest_valid_created_at(db_path: Path, table: str, date_col: str) -> str | None:
    with get_conn(db_path) as conn:
        row = conn.execute(
            f"""
            SELECT content_markdown, citations_json, created_at
            FROM {table}
            WHERE {date_col} {APRIL_FOOLS_SQL_DATE_CLAUSE}
            ORDER BY created_at DESC, id DESC
            LIMIT 1
            """
        ).fetchone()
    if not row:
        return None
    citations = [Citation(**c) for c in json.loads(row["citations_json"] or "[]")]
    if validate_briefing_output(row["content_markdown"], citations) is not None:
        return None
    return str(row["created_at"])


def _fetch_dated_row(
    conn,
    table: str,
    date_col: str,
    target_date: str,
    model: str | None = None,
    row_id: int | None = None,
):
    if row_id is not None:
        return conn.execute(
            f"SELECT * FROM {table} WHERE id = ? AND {date_col} = ? AND {date_col} {APRIL_FOOLS_SQL_DATE_CLAUSE}",
            (row_id, target_date),
        ).fetchone()
    if model:
        return conn.execute(
            f"""
            SELECT * FROM {table}
            WHERE {date_col} = ? AND model = ? AND {date_col} {APRIL_FOOLS_SQL_DATE_CLAUSE}
            ORDER BY created_at DESC, id DESC
            LIMIT 1
            """,
            (target_date, model),
        ).fetchone()
    return conn.execute(
        f"""
        SELECT * FROM {table}
        WHERE {date_col} = ? AND {date_col} {APRIL_FOOLS_SQL_DATE_CLAUSE}
        ORDER BY created_at DESC, id DESC
        LIMIT 1
        """,
        (target_date,),
    ).fetchone()


def _row_to_response(row, cached: bool) -> BriefingResponse:
    content_markdown, citations = _parse_citations_clean(row)
    return BriefingResponse(
        id=row["id"],
        briefing_date=row["briefing_date"],
        model=row["model"],
        prompt_rendered=row["prompt_rendered"],
        content_markdown=content_markdown,
        citations=citations,
        created_at=row["created_at"],
        cached=cached,
    )


def list_briefings(settings: Settings) -> list[BriefingSummary]:
    with get_conn(settings.resolved_db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT id, briefing_date, model, created_at, citations_json
            FROM briefings
            WHERE briefing_date {APRIL_FOOLS_SQL_DATE_CLAUSE}
            ORDER BY briefing_date DESC, created_at DESC, id DESC
            """
        ).fetchall()

    return [
        BriefingSummary(
            id=r["id"],
            briefing_date=r["briefing_date"],
            model=r["model"],
            created_at=r["created_at"],
            citation_count=_count_clean_citations(r["citations_json"]),
        )
        for r in rows
    ]


def latest_briefing_created_at(db_path: Path) -> str | None:
    return _latest_valid_created_at(db_path, "briefings", "briefing_date")


def get_briefing(
    settings: Settings,
    briefing_date: str,
    model: str | None = None,
    briefing_id: int | None = None,
) -> BriefingResponse | None:
    if is_april_fools_date(briefing_date):
        return None
    with get_conn(settings.resolved_db_path) as conn:
        row = _fetch_dated_row(conn, "briefings", "briefing_date", briefing_date, model, briefing_id)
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
    if is_april_fools_date(today_date):
        raise ValueError("Briefings dated April 1st are disabled to prevent April Fools' jokes.")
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
    content_markdown, citations, removed_urls = strip_april_fools_content(
        content_markdown, citations
    )
    if removed_urls:
        logger.info(
            "Filtered %d April 1st URL(s) from daily briefing for %s: %s",
            len(removed_urls),
            target_date,
            removed_urls[:5],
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
