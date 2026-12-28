import json
import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.config import Settings, load_conspiracy_config
from app.db import get_conn
from app.models import (
    Citation,
    ConspiracyEditionResponse,
    ConspiracyEditionSummary,
    ConspiracyHistoryResponse,
    ConspiracyStreamPoint,
    ConspiracyStreamSeries,
    ConspiracyTheoryCard,
    ConspiracyTheoryScore,
)
from app.services.april_fools import (
    APRIL_FOOLS_SQL_DATE_CLAUSE,
    is_april_fools_date,
    is_april_fools_url,
    strip_april_fools_content,
)
from app.services.news_list import compute_prompt_date_window, render_news_prompt
from app.services.openrouter import (
    CONSPIRACY_SYSTEM_PROMPT,
    OpenRouterError,
    evaluate_conspiracy_theories,
    generate_web_search_briefing,
    validate_briefing_output,
)
from app.services.scheduler import resolve_timezone

logger = logging.getLogger("nashboard.conspiracy")


def _slugify(text: str, fallback: str = "primary-macro-thesis") -> str:
    slug = re.sub(r"[^a-z0-9-]+", "-", (text or "").lower()).strip("-")[:80]
    return slug or fallback


def _safe_load_json_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except json.JSONDecodeError:
        pass
    return []


def normalize_theory_scores(
    raw_theories: list[dict[str, Any]],
    prev_scores_map: dict[str, dict[str, Any]],
    max_tracked_theories: int = 5,
    primary_theory_slug: str = "",
) -> tuple[list[ConspiracyTheoryScore], str]:
    """Deduplicate, cap at top N, renormalize likelihoods to 100.0%, and compute deterministic deltas."""
    cap = max(1, min(10, int(max_tracked_theories)))
    deduped: dict[str, dict[str, Any]] = {}
    for item in raw_theories:
        slug = _slugify(str(item.get("theory_slug") or item.get("title") or ""), fallback="")
        if not slug:
            continue
        if slug in deduped:
            if float(item.get("likelihood_pct", 0.0)) > float(deduped[slug].get("likelihood_pct", 0.0)):
                deduped[slug] = {**item, "theory_slug": slug}
            continue
        deduped[slug] = {**item, "theory_slug": slug}

    candidates = list(deduped.values())
    if not candidates:
        return [], ""

    # Rank descending by likelihood_pct, keeping primary tie-breaker ahead
    candidates.sort(
        key=lambda t: (
            max(0.0, float(t.get("likelihood_pct", 0.0))),
            1 if t.get("is_primary") or t["theory_slug"] == primary_theory_slug else 0,
        ),
        reverse=True,
    )
    selected = candidates[:cap]

    weights = [max(0.0, float(t.get("likelihood_pct", 0.0))) for t in selected]
    total_w = sum(weights)
    if total_w <= 0.0:
        weights = [1.0] * len(selected)
        total_w = float(len(selected))

    normalized = [round((w / total_w) * 100.0, 1) for w in weights]
    remainder = round(100.0 - sum(normalized), 1)
    if normalized:
        normalized[0] = round(max(0.0, normalized[0] + remainder), 1)

    desired_primary = _slugify(primary_theory_slug, fallback="")
    selected_slugs = {t["theory_slug"] for t in selected}
    if desired_primary not in selected_slugs:
        flagged = next((t["theory_slug"] for t in selected if t.get("is_primary")), "")
        desired_primary = flagged if flagged in selected_slugs else selected[0]["theory_slug"]

    scores: list[ConspiracyTheoryScore] = []
    for idx, (item, pct) in enumerate(zip(selected, normalized, strict=True), start=1):
        slug = item["theory_slug"]
        prev_info = prev_scores_map.get(slug)
        prev_pct = float(prev_info["likelihood_pct"]) if prev_info is not None else None
        delta_pct = round(pct - (prev_pct if prev_pct is not None else 0.0), 1)

        raw_verdict = str(item.get("verdict") or "").strip().lower()
        if prev_pct is None:
            verdict = "emerging"
        elif raw_verdict in ("strengthened", "weakened", "unchanged"):
            verdict = raw_verdict
        elif delta_pct > 0.5:
            verdict = "strengthened"
        elif delta_pct < -0.5:
            verdict = "weakened"
        else:
            verdict = "unchanged"

        # Keep prior endgame/early warnings if omitted on a continuing theory
        endgame = str(item.get("endgame_summary") or "").strip()
        if not endgame and prev_info is not None:
            endgame = str(prev_info.get("endgame_summary") or "").strip()
        warnings = [str(w).strip() for w in (item.get("early_warnings") or []) if str(w).strip()]
        if not warnings and prev_info is not None:
            warnings = list(prev_info.get("early_warnings") or [])

        scores.append(
            ConspiracyTheoryScore(
                theory_slug=slug,
                title=str(item.get("title") or slug).strip()[:80],
                likelihood_pct=pct,
                prev_likelihood_pct=round(prev_pct, 1) if prev_pct is not None else None,
                delta_pct=delta_pct,
                verdict=verdict,  # type: ignore[arg-type]
                evidence_note=str(item.get("evidence_note") or "").strip()[:400],
                endgame_summary=endgame[:400],
                early_warnings=warnings[:5],
                is_primary=(slug == desired_primary),
                rank=idx,
            )
        )

    return scores, desired_primary


def _build_fallback_crosscheck(
    dossier_markdown: str,
    prev_theories: list[dict[str, Any]],
    max_tracked_theories: int,
) -> dict[str, Any]:
    """Preserve Stage-1 dossier when Stage-2 structured cross-check fails transiently."""
    if prev_theories:
        carried = [
            {
                "theory_slug": t["theory_slug"],
                "title": t["title"],
                "likelihood_pct": t["likelihood_pct"],
                "verdict": "unchanged",
                "evidence_note": "Carried forward pending cross-check.",
                "endgame_summary": t.get("endgame_summary", ""),
                "early_warnings": t.get("early_warnings", []),
                "is_primary": idx == 0,
            }
            for idx, t in enumerate(prev_theories[:max_tracked_theories])
        ]
        return {
            "cross_check_summary": "Automated theory cross-check was temporarily unavailable; prior active theories were carried forward unchanged.",
            "primary_theory_slug": carried[0]["theory_slug"],
            "theories": carried,
        }

    # First edition fallback: derive a single thesis card from the dossier text
    title = "Primary Macro-Synthesis Hypothesis"
    summary = ""
    heading_match = re.search(r"(?m)^##\s*4\.\s*([^\n]+)\n+([^\n#]+)", dossier_markdown)
    if heading_match:
        summary = heading_match.group(2).strip()[:300]
    else:
        for line in dossier_markdown.splitlines():
            clean = line.strip().lstrip("#*- ").strip()
            if len(clean) >= 12:
                summary = clean[:300]
                break
    slug = _slugify(title)
    return {
        "cross_check_summary": "Inaugural dossier saved; automated rival-theory scoring was temporarily unavailable.",
        "primary_theory_slug": slug,
        "theories": [
            {
                "theory_slug": slug,
                "title": title,
                "likelihood_pct": 100.0,
                "verdict": "emerging",
                "evidence_note": "Baseline thesis extracted from inaugural dossier.",
                "endgame_summary": summary,
                "early_warnings": [],
                "is_primary": True,
            }
        ],
    }


def _row_to_score(row) -> ConspiracyTheoryScore:
    verdict = str(row["verdict"] or "unchanged")
    if verdict not in ("strengthened", "weakened", "unchanged", "emerging"):
        verdict = "unchanged"
    return ConspiracyTheoryScore(
        theory_slug=row["theory_slug"],
        title=row["title"],
        likelihood_pct=float(row["likelihood_pct"]),
        prev_likelihood_pct=(
            float(row["prev_likelihood_pct"]) if row["prev_likelihood_pct"] is not None else None
        ),
        delta_pct=float(row["delta_pct"]),
        verdict=verdict,  # type: ignore[arg-type]
        evidence_note=row["evidence_note"] or "",
        endgame_summary=row["endgame_summary"] or "",
        early_warnings=_safe_load_json_list(row["early_warnings_json"]),
        is_primary=bool(row["is_primary"]),
        rank=int(row["rank"]),
    )


def _row_to_edition_response(row, score_rows, cached: bool) -> ConspiracyEditionResponse:
    raw_citations = json.loads(row["citations_json"] or "[]")
    citations = [Citation(**c) for c in raw_citations]
    content_markdown, citations, _ = strip_april_fools_content(row["content_markdown"], citations)
    theories = [_row_to_score(sr) for sr in score_rows]
    return ConspiracyEditionResponse(
        id=row["id"],
        edition_date=row["edition_date"],
        model=row["model"],
        prompt_rendered=row["prompt_rendered"],
        content_markdown=content_markdown,
        citations=citations,
        cross_check_summary=row["cross_check_summary"] or "",
        primary_theory_slug=row["primary_theory_slug"] or "",
        theories=theories,
        created_at=row["created_at"],
        cached=cached,
    )


def list_conspiracy_editions(settings: Settings) -> list[ConspiracyEditionSummary]:
    with get_conn(settings.resolved_db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT
                e.id,
                e.edition_date,
                e.model,
                e.created_at,
                e.citations_json,
                e.primary_theory_slug,
                COALESCE(
                    (
                        SELECT s.title FROM conspiracy_theory_scores s
                        WHERE s.edition_id = e.id AND s.theory_slug = e.primary_theory_slug
                        LIMIT 1
                    ),
                    ''
                ) AS primary_theory_title,
                (
                    SELECT COUNT(*) FROM conspiracy_theory_scores s
                    WHERE s.edition_id = e.id
                ) AS theory_count
            FROM conspiracy_editions e
            WHERE e.edition_date {APRIL_FOOLS_SQL_DATE_CLAUSE}
            ORDER BY e.edition_date DESC, e.created_at DESC, e.id DESC
            """
        ).fetchall()

    return [
        ConspiracyEditionSummary(
            id=r["id"],
            edition_date=r["edition_date"],
            model=r["model"],
            created_at=r["created_at"],
            citation_count=sum(
                1
                for c in json.loads(r["citations_json"] or "[]")
                if not is_april_fools_url(str(c.get("url", "")))
            ),
            primary_theory_slug=r["primary_theory_slug"] or "",
            primary_theory_title=r["primary_theory_title"] or "",
            theory_count=int(r["theory_count"] or 0),
        )
        for r in rows
    ]


def latest_conspiracy_created_at(db_path: Path) -> str | None:
    with get_conn(db_path) as conn:
        row = conn.execute(
            f"""
            SELECT content_markdown, citations_json, created_at
            FROM conspiracy_editions
            WHERE edition_date {APRIL_FOOLS_SQL_DATE_CLAUSE}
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


def get_conspiracy_edition(
    settings: Settings,
    edition_date: str,
    model: str | None = None,
    edition_id: int | None = None,
) -> ConspiracyEditionResponse | None:
    if is_april_fools_date(edition_date):
        return None
    with get_conn(settings.resolved_db_path) as conn:
        if edition_id is not None:
            row = conn.execute(
                f"SELECT * FROM conspiracy_editions WHERE id = ? AND edition_date = ? AND edition_date {APRIL_FOOLS_SQL_DATE_CLAUSE}",
                (edition_id, edition_date),
            ).fetchone()
        elif model:
            row = conn.execute(
                f"""
                SELECT * FROM conspiracy_editions
                WHERE edition_date = ? AND model = ? AND edition_date {APRIL_FOOLS_SQL_DATE_CLAUSE}
                ORDER BY created_at DESC, id DESC
                LIMIT 1
                """,
                (edition_date, model),
            ).fetchone()
        else:
            row = conn.execute(
                f"""
                SELECT * FROM conspiracy_editions
                WHERE edition_date = ? AND edition_date {APRIL_FOOLS_SQL_DATE_CLAUSE}
                ORDER BY created_at DESC, id DESC
                LIMIT 1
                """,
                (edition_date,),
            ).fetchone()

        if not row:
            return None

        score_rows = conn.execute(
            """
            SELECT * FROM conspiracy_theory_scores
            WHERE edition_id = ?
            ORDER BY rank ASC, likelihood_pct DESC, id ASC
            """,
            (row["id"],),
        ).fetchall()

    return _row_to_edition_response(row, score_rows, cached=True)


def get_active_theories_for_crosscheck(
    db_path: Path,
    max_tracked_theories: int = 5,
) -> list[dict[str, Any]]:
    """Return the latest edition's top tracked competing theories for Stage-2 cross-checking."""
    cap = max(1, min(10, int(max_tracked_theories)))
    with get_conn(db_path) as conn:
        latest_ed = conn.execute(
            """
            SELECT id FROM conspiracy_editions
            ORDER BY edition_date DESC, created_at DESC, id DESC
            LIMIT 1
            """
        ).fetchone()
        if not latest_ed:
            return []
        rows = conn.execute(
            """
            SELECT theory_slug, title, likelihood_pct, endgame_summary, early_warnings_json, verdict
            FROM conspiracy_theory_scores
            WHERE edition_id = ?
            ORDER BY rank ASC, likelihood_pct DESC, id ASC
            LIMIT ?
            """,
            (latest_ed["id"], cap),
        ).fetchall()

    return [
        {
            "theory_slug": r["theory_slug"],
            "title": r["title"],
            "likelihood_pct": float(r["likelihood_pct"]),
            "endgame_summary": r["endgame_summary"] or "",
            "early_warnings": _safe_load_json_list(r["early_warnings_json"]),
            "last_verdict": r["verdict"] or "unchanged",
        }
        for r in rows
    ]


def get_conspiracy_history(settings: Settings) -> ConspiracyHistoryResponse:
    """Return competing theory streamgraph series plus active and superseded theory cards."""
    cfg = load_conspiracy_config(settings)
    with get_conn(settings.resolved_db_path) as conn:
        editions = conn.execute(
            f"""
            SELECT id, edition_date, created_at
            FROM conspiracy_editions
            WHERE edition_date {APRIL_FOOLS_SQL_DATE_CLAUSE}
            ORDER BY edition_date ASC, created_at ASC, id ASC
            """
        ).fetchall()

        if not editions:
            return ConspiracyHistoryResponse(
                days=[],
                edition_ids=[],
                max_tracked_theories=cfg.max_tracked_theories,
                total_editions=0,
            )

        all_scores = conn.execute(
            """
            SELECT * FROM conspiracy_theory_scores
            ORDER BY edition_id ASC, rank ASC, id ASC
            """
        ).fetchall()

        theory_meta_rows = conn.execute("SELECT * FROM conspiracy_theories").fetchall()

    # Build unique display labels if multiple editions share the same date
    date_counts: dict[str, int] = {}
    for ed in editions:
        date_counts[ed["edition_date"]] = date_counts.get(ed["edition_date"], 0) + 1

    date_seen: dict[str, int] = {}
    days: list[str] = []
    edition_ids: list[int] = []
    for ed in editions:
        d = ed["edition_date"]
        edition_ids.append(int(ed["id"]))
        if date_counts[d] > 1:
            seq = date_seen.get(d, 0) + 1
            date_seen[d] = seq
            days.append(f"{d} #{seq}")
        else:
            days.append(d)

    # Index scores by (edition_id, theory_slug) and track latest/count per theory
    scores_by_ed_slug: dict[tuple[int, str], Any] = {}
    tracked_counts: dict[str, int] = {}
    latest_score_by_slug: dict[str, Any] = {}
    latest_edition_id = edition_ids[-1]

    for sr in all_scores:
        eid = int(sr["edition_id"])
        slug = str(sr["theory_slug"])
        scores_by_ed_slug[(eid, slug)] = sr
        tracked_counts[slug] = tracked_counts.get(slug, 0) + 1
        latest_score_by_slug[slug] = sr

    active_theories: list[ConspiracyTheoryCard] = []
    superseded_theories: list[ConspiracyTheoryCard] = []
    meta_by_slug = {r["slug"]: r for r in theory_meta_rows}

    for slug, meta in meta_by_slug.items():
        latest_sr = latest_score_by_slug.get(slug)
        in_latest = (latest_edition_id, slug) in scores_by_ed_slug
        status = "active" if (in_latest and meta["status"] == "active") else "superseded"
        if latest_sr is not None:
            raw_verdict = str(latest_sr["verdict"] or "unchanged")
            verdict = (
                raw_verdict
                if raw_verdict in ("strengthened", "weakened", "unchanged", "emerging")
                else "unchanged"
            )
            card = ConspiracyTheoryCard(
                theory_slug=slug,
                title=meta["title"],
                endgame_summary=meta["endgame_summary"] or (latest_sr["endgame_summary"] or ""),
                early_warnings=_safe_load_json_list(meta["early_warnings_json"]),
                latest_likelihood_pct=float(latest_sr["likelihood_pct"]) if in_latest else 0.0,
                prev_likelihood_pct=(
                    float(latest_sr["prev_likelihood_pct"])
                    if latest_sr["prev_likelihood_pct"] is not None
                    else None
                ),
                delta_pct=float(latest_sr["delta_pct"]) if in_latest else 0.0,
                verdict=verdict,  # type: ignore[arg-type]
                evidence_note=latest_sr["evidence_note"] or "",
                status=status,  # type: ignore[arg-type]
                first_seen_date=meta["first_seen_date"],
                last_seen_date=meta["last_seen_date"],
                editions_tracked=tracked_counts.get(slug, 1),
                is_primary=bool(latest_sr["is_primary"]) if in_latest else False,
                rank=int(latest_sr["rank"]) if in_latest else None,
            )
        else:
            card = ConspiracyTheoryCard(
                theory_slug=slug,
                title=meta["title"],
                endgame_summary=meta["endgame_summary"] or "",
                early_warnings=_safe_load_json_list(meta["early_warnings_json"]),
                latest_likelihood_pct=float(meta["latest_likelihood"]) if status == "active" else 0.0,
                prev_likelihood_pct=None,
                delta_pct=0.0,
                verdict="unchanged",
                evidence_note="",
                status=status,  # type: ignore[arg-type]
                first_seen_date=meta["first_seen_date"],
                last_seen_date=meta["last_seen_date"],
                editions_tracked=tracked_counts.get(slug, 0),
                is_primary=False,
                rank=None,
            )

        if status == "active":
            active_theories.append(card)
        else:
            superseded_theories.append(card)

    active_theories.sort(key=lambda c: (c.rank or 999, -c.latest_likelihood_pct, c.title))
    superseded_theories.sort(key=lambda c: (c.last_seen_date, c.editions_tracked), reverse=True)

    series_cards = [*active_theories, *superseded_theories]
    series: list[ConspiracyStreamSeries] = []
    for card in series_cards:
        points: list[ConspiracyStreamPoint] = []
        for eid, label in zip(edition_ids, days, strict=True):
            sr = scores_by_ed_slug.get((eid, card.theory_slug))
            if sr is not None:
                points.append(
                    ConspiracyStreamPoint(
                        edition_id=eid,
                        day=label,
                        likelihood_pct=float(sr["likelihood_pct"]),
                        delta_pct=float(sr["delta_pct"]),
                        verdict=str(sr["verdict"] or "unchanged"),
                        evidence_note=sr["evidence_note"] or "",
                        is_primary=bool(sr["is_primary"]),
                    )
                )
            else:
                points.append(
                    ConspiracyStreamPoint(
                        edition_id=eid,
                        day=label,
                        likelihood_pct=0.0,
                        delta_pct=0.0,
                        verdict="unchanged",
                        evidence_note="",
                        is_primary=False,
                    )
                )
        series.append(
            ConspiracyStreamSeries(
                key=card.theory_slug,
                label=card.title,
                status=card.status,
                latest_likelihood_pct=card.latest_likelihood_pct,
                points=points,
            )
        )

    return ConspiracyHistoryResponse(
        days=days,
        edition_ids=edition_ids,
        max_tracked_theories=cfg.max_tracked_theories,
        total_editions=len(edition_ids),
        active_theories=active_theories,
        superseded_theories=superseded_theories,
        series=series,
    )


async def generate_conspiracy_edition(
    settings: Settings,
    edition_date: str | None = None,
    force: bool = False,
) -> ConspiracyEditionResponse:
    cfg = load_conspiracy_config(settings)
    tz = resolve_timezone(cfg.schedule_timezone)
    target_date = edition_date or datetime.now(tz).date().isoformat()
    start_date, today_date = compute_prompt_date_window(
        target_date, lookback_days=cfg.lookback_days
    )
    if is_april_fools_date(today_date):
        raise ValueError(
            "Conspiratorial editions dated April 1st are disabled to prevent April Fools' jokes."
        )
    target_model = cfg.model

    if not force:
        existing = get_conspiracy_edition(settings, target_date, target_model)
        if existing and validate_briefing_output(existing.content_markdown, existing.citations) is None:
            return existing

    rendered = render_news_prompt(
        start_date, settings.resolved_conspiracy_prompt_path, today_date=today_date
    )
    content_markdown, citations = await generate_web_search_briefing(
        api_key=settings.api_key,
        prompt=rendered,
        model=target_model,
        max_results=cfg.web_search_max_results,
        max_total_results=cfg.web_search_max_total_results,
        system_prompt=CONSPIRACY_SYSTEM_PROMPT,
    )
    content_markdown, citations, removed_urls = strip_april_fools_content(
        content_markdown, citations
    )
    if removed_urls:
        logger.info(
            "Filtered %d April 1st URL(s) from conspiratorial edition for %s: %s",
            len(removed_urls),
            target_date,
            removed_urls[:5],
        )

    prev_theories = get_active_theories_for_crosscheck(
        settings.resolved_db_path, max_tracked_theories=cfg.max_tracked_theories
    )
    prev_map = {t["theory_slug"]: t for t in prev_theories}

    try:
        crosscheck = await evaluate_conspiracy_theories(
            api_key=settings.api_key,
            model=target_model,
            edition_date=target_date,
            dossier_markdown=content_markdown,
            existing_theories=prev_theories,
            max_tracked_theories=cfg.max_tracked_theories,
            allow_fallback=True,
        )
    except OpenRouterError as exc:
        logger.warning(
            "Conspiracy Stage-2 theory cross-check failed (%s); preserving Stage-1 dossier with fallback scores",
            exc,
        )
        crosscheck = _build_fallback_crosscheck(
            content_markdown, prev_theories, cfg.max_tracked_theories
        )

    normalized_scores, primary_slug = normalize_theory_scores(
        raw_theories=crosscheck.get("theories") or [],
        prev_scores_map=prev_map,
        max_tracked_theories=cfg.max_tracked_theories,
        primary_theory_slug=str(crosscheck.get("primary_theory_slug") or ""),
    )
    cross_check_summary = str(crosscheck.get("cross_check_summary") or "").strip()
    created_at = datetime.now(UTC).isoformat()
    citations_json = json.dumps([c.model_dump() for c in citations])

    with get_conn(settings.resolved_db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO conspiracy_editions (
                edition_date, model, prompt_rendered, content_markdown,
                citations_json, cross_check_summary, primary_theory_slug, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                target_date,
                target_model,
                rendered,
                content_markdown,
                citations_json,
                cross_check_summary,
                primary_slug,
                created_at,
            ),
        )
        edition_id = int(cur.lastrowid)

        active_slugs = [s.theory_slug for s in normalized_scores]
        if active_slugs:
            placeholders = ",".join("?" for _ in active_slugs)
            conn.execute(
                f"UPDATE conspiracy_theories SET status = 'superseded' WHERE slug NOT IN ({placeholders})",
                tuple(active_slugs),
            )
        else:
            conn.execute("UPDATE conspiracy_theories SET status = 'superseded'")

        for score in normalized_scores:
            warnings_json = json.dumps(score.early_warnings)
            conn.execute(
                """
                INSERT INTO conspiracy_theories (
                    slug, title, endgame_summary, early_warnings_json,
                    first_seen_edition_id, first_seen_date,
                    last_seen_edition_id, last_seen_date,
                    latest_likelihood, status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'active')
                ON CONFLICT(slug) DO UPDATE SET
                    title = excluded.title,
                    endgame_summary = CASE
                        WHEN excluded.endgame_summary != '' THEN excluded.endgame_summary
                        ELSE conspiracy_theories.endgame_summary
                    END,
                    early_warnings_json = CASE
                        WHEN excluded.early_warnings_json != '[]' THEN excluded.early_warnings_json
                        ELSE conspiracy_theories.early_warnings_json
                    END,
                    last_seen_edition_id = excluded.last_seen_edition_id,
                    last_seen_date = excluded.last_seen_date,
                    latest_likelihood = excluded.latest_likelihood,
                    status = 'active'
                """,
                (
                    score.theory_slug,
                    score.title,
                    score.endgame_summary,
                    warnings_json,
                    edition_id,
                    target_date,
                    edition_id,
                    target_date,
                    score.likelihood_pct,
                ),
            )
            conn.execute(
                """
                INSERT INTO conspiracy_theory_scores (
                    edition_id, edition_date, theory_slug, title,
                    likelihood_pct, prev_likelihood_pct, delta_pct,
                    verdict, evidence_note, endgame_summary,
                    early_warnings_json, is_primary, rank
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    edition_id,
                    target_date,
                    score.theory_slug,
                    score.title,
                    score.likelihood_pct,
                    score.prev_likelihood_pct,
                    score.delta_pct,
                    score.verdict,
                    score.evidence_note,
                    score.endgame_summary,
                    warnings_json,
                    1 if score.is_primary else 0,
                    score.rank,
                ),
            )

        row = conn.execute(
            "SELECT * FROM conspiracy_editions WHERE id = ?",
            (edition_id,),
        ).fetchone()
        score_rows = conn.execute(
            """
            SELECT * FROM conspiracy_theory_scores
            WHERE edition_id = ?
            ORDER BY rank ASC, likelihood_pct DESC, id ASC
            """,
            (edition_id,),
        ).fetchall()

    return _row_to_edition_response(row, score_rows, cached=False)
