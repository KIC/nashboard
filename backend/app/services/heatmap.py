import asyncio
import json
import logging
import math
import threading
from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Literal

import feedparser
import httpx

from app.config import Settings, load_heatmap_config
from app.db import get_conn
from app.models import (
    ArticleMention,
    HeatmapCell,
    HeatmapColumn,
    HeatmapHistoryResponse,
    HeatmapMatrixResponse,
    HeatmapTopicRow,
    HistorySeries,
    HistorySeriesPoint,
    OutletInfo,
    SnapshotSummary,
)
from app.services.april_fools import APRIL_FOOLS_SQL_DATE_CLAUSE, is_april_fools_entry
from app.services.http_cache import (
    BoundedPayloadCache,
    CachedJsonPayload,
    encode_json_payload,
)
from app.services.openrouter import (
    OpenRouterError,
    cluster_and_score_headlines,
    discover_story_topics,
)
from app.services.outlets import DEFAULT_OUTLETS

logger = logging.getLogger("nashboard.heatmap")
UNCLASSIFIED_TOPIC_LABEL = "Unclassified"

_HEATMAP_CACHE_LOCK = threading.Lock()
_MATRIX_CACHE: dict[tuple[Any, ...], HeatmapMatrixResponse] = {}
_MATRIX_CACHE_MAX = 32
_HISTORY_CACHE: dict[tuple[Any, ...], HeatmapHistoryResponse] = {}
_HISTORY_CACHE_MAX = 48
_HEATMAP_HTTP_CACHE = BoundedPayloadCache(max_size=64)


def clear_heatmap_caches() -> None:
    """Clear in-memory News Heatmap matrix, history, and HTTP payload caches."""
    with _HEATMAP_CACHE_LOCK:
        _MATRIX_CACHE.clear()
        _HISTORY_CACHE.clear()
    _HEATMAP_HTTP_CACHE.clear()


def _heatmap_data_version(db_path: Path) -> tuple[int, int, int, int]:
    """Return lightweight DB version tuple reflecting snapshots, headlines, and mentions."""
    with get_conn(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                (SELECT COALESCE(MAX(id), 0) FROM heatmap_snapshots) AS snap_max,
                (SELECT COUNT(*) FROM topic_mentions) AS tm_cnt,
                (SELECT COALESCE(MAX(id), 0) FROM topic_mentions) AS tm_max,
                (SELECT COUNT(*) FROM headlines) AS hl_cnt
            """
        ).fetchone()
    return (
        int(row["snap_max"]),
        int(row["tm_cnt"]),
        int(row["tm_max"]),
        int(row["hl_cnt"]),
    )


def _outlets_signature(outlets: list[OutletInfo] | None) -> tuple[tuple[str, str, str], ...]:
    active = DEFAULT_OUTLETS if outlets is None else outlets
    return tuple((o.id, o.name, o.region) for o in active)


def _parse_entry_datetime(entry: Any) -> datetime | None:
    for key in ("published_parsed", "updated_parsed"):
        parsed_struct = entry.get(key)
        if parsed_struct:
            try:
                return datetime(*parsed_struct[:6], tzinfo=UTC)
            except (TypeError, ValueError):
                pass
    for key in ("published", "updated"):
        raw = entry.get(key)
        if raw:
            try:
                dt = parsedate_to_datetime(str(raw))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=UTC)
                return dt.astimezone(UTC)
            except (TypeError, ValueError):
                pass
    return None


def is_fresh_timestamp(
    dt: datetime | None,
    now_dt: datetime,
    max_age_hours: int = 36,
) -> bool:
    """Reject undated, future-dated (>+2h), or stale (>max_age_hours) RSS timestamps."""
    if dt is None:
        return False
    if dt > now_dt + timedelta(hours=2):
        return False
    return dt >= now_dt - timedelta(hours=max_age_hours)


async def _fetch_single_outlet(
    client: httpx.AsyncClient,
    outlet: OutletInfo,
    max_items: int = 8,
    max_age_hours: int = 36,
) -> tuple[str, list[dict[str, Any]], str | None]:
    now_dt = datetime.now(UTC)
    try:
        resp = await client.get(
            outlet.rss_url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; Nashboard/1.0)"},
        )
        resp.raise_for_status()
        parsed = feedparser.parse(resp.text)
        entries = getattr(parsed, "entries", []) or []
        url_filter = (outlet.url_contains or "").strip().lower()
        results: list[dict[str, Any]] = []
        for entry in entries:
            if len(results) >= max_items:
                break
            title = str(entry.get("title", "")).strip()
            url = str(entry.get("link", "")).strip()
            if not title or not url:
                continue
            if url_filter and url_filter not in url.lower():
                continue
            dt = _parse_entry_datetime(entry)
            if not is_fresh_timestamp(dt, now_dt, max_age_hours=max_age_hours):
                continue
            assert dt is not None
            if is_april_fools_entry(entry, dt):
                continue
            results.append(
                {
                    "region": outlet.region,
                    "outlet_id": outlet.id,
                    "outlet_name": outlet.name,
                    "title": title[:260],
                    "url": url,
                    "published_at": dt.isoformat(),
                    "published_day": dt.date().isoformat(),
                }
            )
        if not results:
            return outlet.id, [], "no fresh entries"
        return outlet.id, results, None
    except Exception as exc:  # noqa: BLE001
        return outlet.id, [], str(exc)[:120]


async def fetch_rss_headlines(
    outlets: list[OutletInfo] | None = None,
    max_per_outlet: int = 8,
    max_age_hours: int = 36,
) -> tuple[list[dict[str, Any]], list[str]]:
    target_outlets = DEFAULT_OUTLETS if outlets is None else outlets
    if not target_outlets:
        return [], []
    async with httpx.AsyncClient(timeout=12.0, follow_redirects=True) as client:
        tasks = [
            _fetch_single_outlet(
                client, o, max_items=max_per_outlet, max_age_hours=max_age_hours
            )
            for o in target_outlets
        ]
        results = await asyncio.gather(*tasks)

    headlines: list[dict[str, Any]] = []
    failed_outlets: list[str] = []
    for outlet_id, items, err in results:
        if err:
            failed_outlets.append(outlet_id)
        headlines.extend(items)
    return headlines, failed_outlets


async def collect_snapshot(
    settings: Settings,
    rescore: bool = False,
) -> SnapshotSummary:
    hm_cfg = load_heatmap_config(settings)
    target_model = hm_cfg.model
    max_age_hours = max(1, hm_cfg.max_article_age_hours)
    max_per_outlet = max(1, hm_cfg.max_items_per_outlet)
    max_headlines = max(0, hm_cfg.max_headlines_per_run)
    configured_outlets = hm_cfg.outlets
    raw_headlines, failed_outlets = await fetch_rss_headlines(
        outlets=configured_outlets,
        max_per_outlet=max_per_outlet,
        max_age_hours=max_age_hours,
    )
    succeeded_outlets = max(0, len(configured_outlets) - len(failed_outlets))
    now_dt = datetime.now(UTC)
    collected_at = now_dt.isoformat()
    recent_cutoff = (now_dt - timedelta(hours=max(48, max_age_hours))).isoformat()
    db_path = settings.resolved_db_path

    # Insert snapshot and deduplicated headlines
    with get_conn(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO heatmap_snapshots (collected_at, outlet_count, failed_outlets_json, headline_count, model)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                collected_at,
                succeeded_outlets,
                json.dumps(failed_outlets),
                len(raw_headlines),
                target_model,
            ),
        )
        snapshot_id = int(cur.lastrowid)

        for item in raw_headlines:
            conn.execute(
                """
                INSERT OR IGNORE INTO headlines
                    (snapshot_id, region, outlet_id, outlet_name, title, url, published_at, published_day)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot_id,
                    item["region"],
                    item["outlet_id"],
                    item["outlet_name"],
                    item["title"],
                    item["url"],
                    item["published_at"],
                    item["published_day"],
                ),
            )

        if rescore:
            conn.execute("DELETE FROM topic_mentions")

        # Score only recent non-April-1st headlines that do not yet have topic_mentions (prevents backfilling old days)
        pending_query = f"""
            SELECT h.id, h.region, h.outlet_id, h.outlet_name, h.title, h.published_day
            FROM headlines h
            LEFT JOIN topic_mentions tm ON tm.headline_id = h.id
            WHERE tm.id IS NULL AND h.published_at >= ?
              AND h.published_day {APRIL_FOOLS_SQL_DATE_CLAUSE}
            ORDER BY h.published_at DESC
        """
        pending_params: list[Any] = [recent_cutoff]
        if max_headlines > 0:
            pending_query += " LIMIT ?"
            pending_params.append(max_headlines)
        pending_rows = conn.execute(pending_query, pending_params).fetchall()

        topic_rows = conn.execute(
            """
            SELECT topic_slug, topic_label, COUNT(*) as cnt
            FROM topic_mentions
            WHERE topic_slug != 'other'
            GROUP BY topic_slug
            ORDER BY cnt DESC
            LIMIT 20
            """
        ).fetchall()

    pending = [dict(r) for r in pending_rows]
    known_topics: list[tuple[str, str]] = [
        (r["topic_slug"], r["topic_label"]) for r in topic_rows
    ]
    if pending:
        # Pass 1: Discover specific multi-outlet story taxonomy using pinned model only
        canonical_topics = await discover_story_topics(
            api_key=settings.api_key,
            headlines=pending,
            model=target_model,
            existing_topics=known_topics,
            allow_fallback=False,
        )

        by_id = {h["id"]: h for h in pending}
        saved_count = 0
        last_err: OpenRouterError | None = None

        # Pass 2: Score and assign each 30-headline chunk strictly against canonical_topics (or 'other')
        for idx in range(0, len(pending), 30):
            chunk = pending[idx : idx + 30]
            try:
                scored = await cluster_and_score_headlines(
                    api_key=settings.api_key,
                    headlines=chunk,
                    model=target_model,
                    canonical_topics=canonical_topics,
                    allow_fallback=False,
                )
            except OpenRouterError as exc:
                last_err = exc
                logger.warning("Heatmap chunk %d scoring failed: %s", idx // 30, exc)
                continue

            if not scored:
                continue

            with get_conn(db_path) as conn:
                for item in scored:
                    h = by_id.get(item["id"])
                    if not h:
                        continue
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO topic_mentions
                            (snapshot_id, headline_id, topic_slug, topic_label, region, outlet_id, outlet_name, sentiment, framing_note, published_day)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            snapshot_id,
                            h["id"],
                            item["topic_slug"],
                            item["topic_label"],
                            h["region"],
                            h["outlet_id"],
                            h["outlet_name"],
                            item["sentiment"],
                            item["framing_note"],
                            h["published_day"],
                        ),
                    )
                    saved_count += 1

        if saved_count == 0 and last_err is not None:
            raise last_err

    clear_heatmap_caches()
    try:
        await asyncio.to_thread(warm_heatmap_caches, settings)
    except Exception as warm_exc:  # noqa: BLE001
        logger.warning("Post-collect heatmap cache warm-up skipped: %s", warm_exc)
    return SnapshotSummary(
        id=snapshot_id,
        collected_at=collected_at,
        outlet_count=succeeded_outlets,
        failed_outlets=failed_outlets,
        headline_count=len(raw_headlines),
        model=target_model,
    )


def list_snapshots(db_path: Path, limit: int = 25) -> list[SnapshotSummary]:
    with get_conn(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM heatmap_snapshots ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [
        SnapshotSummary(
            id=r["id"],
            collected_at=r["collected_at"],
            outlet_count=r["outlet_count"],
            failed_outlets=json.loads(r["failed_outlets_json"] or "[]"),
            headline_count=r["headline_count"],
            model=r["model"],
        )
        for r in rows
    ]


def _pop_std(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return math.sqrt(var)


def _cutoff_day(timeframe_days: int, reference_day: date | None = None) -> str | None:
    if timeframe_days <= 0:
        return None
    ref = reference_day or date.today()
    return (ref - timedelta(days=timeframe_days - 1)).isoformat()


def _ordered_regions(
    outlets: list[OutletInfo] | None,
    db_regions: Iterable[str],
) -> list[str]:
    """Return configured regions in YAML order, appending any historical DB regions."""
    active_outlets = DEFAULT_OUTLETS if outlets is None else outlets
    ordered = list(dict.fromkeys(o.region for o in active_outlets))
    known = set(ordered)
    for reg in db_regions:
        if reg and reg not in known:
            known.add(reg)
            ordered.append(reg)
    return ordered


def compute_heatmap_matrix(
    db_path: Path,
    timeframe_days: int = 7,
    group_by: Literal["region", "outlet"] = "region",
    sort_by: Literal["coverage", "disagreement", "sentiment"] = "coverage",
    min_mentions: int = 1,
    min_outlets: int = 1,
    include_other: bool = False,
    reference_day: date | None = None,
    outlets: list[OutletInfo] | None = None,
) -> HeatmapMatrixResponse:
    cutoff = _cutoff_day(timeframe_days, reference_day=reference_day)

    query = f"""
        SELECT tm.headline_id, tm.topic_slug, tm.topic_label, tm.region,
               tm.outlet_id, tm.outlet_name, tm.sentiment, tm.framing_note,
               tm.published_day, h.title, h.url, h.published_at
        FROM topic_mentions tm
        JOIN headlines h ON h.id = tm.headline_id
        WHERE tm.published_day {APRIL_FOOLS_SQL_DATE_CLAUSE}
    """
    params: list[Any] = []
    if cutoff:
        query += " AND tm.published_day >= ?"
        params.append(cutoff)
    if not include_other:
        query += " AND tm.topic_slug != 'other'"
    query += " ORDER BY h.published_at DESC"

    with get_conn(db_path) as conn:
        rows = conn.execute(query, params).fetchall()

    snapshots = list_snapshots(db_path, limit=1)
    latest_snapshot = snapshots[0] if snapshots else None

    if group_by == "region":
        columns = [
            HeatmapColumn(key=reg, label=reg, region=reg)
            for reg in _ordered_regions(outlets, (r["region"] for r in rows))
        ]
    else:
        active_outlets = DEFAULT_OUTLETS if outlets is None else outlets
        seen_outlets = {r["outlet_id"] for r in rows}
        columns = [
            HeatmapColumn(key=o.id, label=o.name, region=o.region)
            for o in active_outlets
            if not seen_outlets or o.id in seen_outlets
        ]
        known_ids = {c.key for c in columns}
        for r in rows:
            oid = r["outlet_id"]
            if oid not in known_ids:
                known_ids.add(oid)
                columns.append(
                    HeatmapColumn(
                        key=oid,
                        label=r["outlet_name"],
                        region=r["region"],
                    )
                )

    col_label_map = {c.key: c.label for c in columns}

    # Group rows by topic_slug
    by_topic: dict[str, list[Any]] = defaultdict(list)
    topic_labels: dict[str, str] = {}
    for r in rows:
        slug = r["topic_slug"]
        by_topic[slug].append(r)
        topic_labels[slug] = UNCLASSIFIED_TOPIC_LABEL if slug == "other" else r["topic_label"]

    topic_rows: list[HeatmapTopicRow] = []
    for slug, t_rows in by_topic.items():
        if len(t_rows) < min_mentions:
            continue
        if len({r["outlet_id"] for r in t_rows}) < min_outlets:
            continue

        all_sentiments = [float(r["sentiment"]) for r in t_rows]
        overall_mean = round(sum(all_sentiments) / len(all_sentiments), 3)
        overall_spread = round(max(all_sentiments) - min(all_sentiments), 3)
        overall_std = round(_pop_std(all_sentiments), 3)

        by_col: dict[str, list[Any]] = defaultdict(list)
        for r in t_rows:
            col_key = r["region"] if group_by == "region" else r["outlet_id"]
            by_col[col_key].append(r)

        cells: dict[str, HeatmapCell] = {}
        for col_key, c_rows in by_col.items():
            sentiments = [float(r["sentiment"]) for r in c_rows]
            mean_s = round(sum(sentiments) / len(sentiments), 3)
            min_s = round(min(sentiments), 3)
            max_s = round(max(sentiments), 3)
            spread = round(max_s - min_s, 3)
            std_dev = round(_pop_std(sentiments), 3)
            outlet_count = len({r["outlet_id"] for r in c_rows})
            has_disagreement = outlet_count >= 2 and (spread >= 0.45 or std_dev >= 0.25)

            articles = [
                ArticleMention(
                    headline_id=r["headline_id"],
                    outlet_id=r["outlet_id"],
                    outlet_name=r["outlet_name"],
                    region=r["region"],
                    title=r["title"],
                    url=r["url"],
                    sentiment=round(float(r["sentiment"]), 3),
                    framing_note=r["framing_note"],
                    published_at=r["published_at"],
                    published_day=r["published_day"],
                )
                for r in c_rows
            ]

            cells[col_key] = HeatmapCell(
                topic_slug=slug,
                topic_label=topic_labels[slug],
                column_key=col_key,
                column_label=col_label_map.get(col_key, col_key),
                mean_sentiment=mean_s,
                min_sentiment=min_s,
                max_sentiment=max_s,
                spread=spread,
                std_dev=std_dev,
                mention_count=len(c_rows),
                outlet_count=outlet_count,
                has_disagreement=has_disagreement,
                articles=articles,
            )

        topic_rows.append(
            HeatmapTopicRow(
                topic_slug=slug,
                topic_label=topic_labels[slug],
                total_mentions=len(t_rows),
                overall_sentiment=overall_mean,
                overall_spread=overall_spread,
                overall_std_dev=overall_std,
                cells=cells,
            )
        )

    if sort_by == "disagreement":
        topic_rows.sort(key=lambda t: (t.overall_spread, t.overall_std_dev, t.total_mentions), reverse=True)
    elif sort_by == "sentiment":
        topic_rows.sort(key=lambda t: abs(t.overall_sentiment), reverse=True)
    else:
        topic_rows.sort(key=lambda t: (t.total_mentions, t.overall_spread), reverse=True)

    return HeatmapMatrixResponse(
        timeframe_days=timeframe_days,
        group_by=group_by,
        sort_by=sort_by,
        columns=columns,
        topics=topic_rows,
        latest_snapshot=latest_snapshot,
    )


def _build_moving_series(
    key: str,
    label: str,
    days: list[str],
    daily_sentiments: dict[str, list[float]],
    window_days: int,
) -> HistorySeries:
    points: list[HistorySeriesPoint] = []
    window_n = max(1, window_days)

    # Precompute per-day (count, sum, min, max) once so sliding windows avoid copying float lists
    day_stats: list[tuple[int, float, float, float] | None] = []
    for d in days:
        vals = daily_sentiments.get(d)
        if vals:
            day_stats.append((len(vals), sum(vals), min(vals), max(vals)))
        else:
            day_stats.append(None)

    for idx, d in enumerate(days):
        cur_stat = day_stats[idx]
        if cur_stat is not None:
            c0, s0, mn0, mx0 = cur_stat
            raw_sent = round(s0 / c0, 3)
            raw_vol = c0
            raw_spread = round(mx0 - mn0, 3) if c0 >= 2 else 0.0
        else:
            raw_sent = None
            raw_vol = 0
            raw_spread = None

        start = max(0, idx - window_n + 1)
        win_len = idx - start + 1
        win_cnt = 0
        win_sum = 0.0
        win_min: float | None = None
        win_max: float | None = None
        for j in range(start, idx + 1):
            st = day_stats[j]
            if st is None:
                continue
            c, s, mn, mx = st
            win_cnt += c
            win_sum += s
            if win_min is None or mn < win_min:
                win_min = mn
            if win_max is None or mx > win_max:
                win_max = mx

        ma_sent = round(win_sum / win_cnt, 3) if win_cnt > 0 else None
        ma_vol = round(win_cnt / win_len, 2)
        if win_cnt >= 2 and win_min is not None and win_max is not None:
            ma_spread = round(win_max - win_min, 3)
        elif win_cnt > 0:
            ma_spread = 0.0
        else:
            ma_spread = None

        points.append(
            HistorySeriesPoint(
                day=d,
                raw_sentiment=raw_sent,
                ma_sentiment=ma_sent,
                raw_volume=raw_vol,
                ma_volume=ma_vol,
                raw_spread=raw_spread,
                ma_spread=ma_spread,
            )
        )

    return HistorySeries(key=key, label=label, points=points)


def compute_heatmap_history(
    db_path: Path,
    timeframe_days: int = 30,
    window_days: int = 3,
    region: str = "ALL",
    topic_slugs: list[str] | None = None,
    include_other: bool = False,
    max_topics: int | None = 8,
    reference_day: date | None = None,
    outlets: list[OutletInfo] | None = None,
) -> HeatmapHistoryResponse:
    cutoff = _cutoff_day(timeframe_days, reference_day=reference_day)

    query = f"""
        SELECT topic_slug, topic_label, region, sentiment, published_day
        FROM topic_mentions
        WHERE published_day {APRIL_FOOLS_SQL_DATE_CLAUSE}
    """
    params: list[Any] = []
    if cutoff:
        query += " AND published_day >= ?"
        params.append(cutoff)
    if not include_other:
        query += " AND topic_slug != 'other'"
    if region and region != "ALL":
        query += " AND region = ?"
        params.append(region)

    with get_conn(db_path) as conn:
        rows = conn.execute(query, params).fetchall()

    if not rows:
        return HeatmapHistoryResponse(
            timeframe_days=timeframe_days,
            window_days=window_days,
            region=region,
            days=[],
            topic_series=[],
            region_series=[],
        )

    all_days_present = sorted({r["published_day"] for r in rows})
    start_d = date.fromisoformat(all_days_present[0])
    end_d = date.fromisoformat(all_days_present[-1])
    days: list[str] = []
    cur = start_d
    while cur <= end_d:
        days.append(cur.isoformat())
        cur += timedelta(days=1)

    # Aggregate per topic and per region
    topic_counts: dict[str, int] = defaultdict(int)
    topic_labels: dict[str, str] = {}
    topic_daily: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    region_daily: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for r in rows:
        slug = r["topic_slug"]
        topic_labels[slug] = UNCLASSIFIED_TOPIC_LABEL if slug == "other" else r["topic_label"]
        topic_counts[slug] += 1
        topic_daily[slug][r["published_day"]].append(float(r["sentiment"]))
        region_daily[r["region"]][r["published_day"]].append(float(r["sentiment"]))

    if topic_slugs:
        selected_slugs = [s for s in topic_slugs if s in topic_daily]
    else:
        ranked_slugs = [
            slug
            for slug, _ in sorted(topic_counts.items(), key=lambda kv: kv[1], reverse=True)
        ]
        if max_topics is not None and max_topics > 0:
            selected_slugs = ranked_slugs[:max_topics]
        else:
            selected_slugs = ranked_slugs

    topic_series = [
        _build_moving_series(
            key=slug,
            label=topic_labels[slug],
            days=days,
            daily_sentiments=topic_daily[slug],
            window_days=window_days,
        )
        for slug in selected_slugs
    ]

    region_series = [
        _build_moving_series(
            key=reg,
            label=reg,
            days=days,
            daily_sentiments=region_daily[reg],
            window_days=window_days,
        )
        for reg in _ordered_regions(outlets, region_daily.keys())
        if reg in region_daily
    ]

    return HeatmapHistoryResponse(
        timeframe_days=timeframe_days,
        window_days=window_days,
        region=region,
        days=days,
        topic_series=topic_series,
        region_series=region_series,
    )


def get_heatmap_matrix_payload(
    db_path: Path,
    *,
    timeframe_days: int = 3,
    group_by: Literal["region", "outlet"] = "region",
    sort_by: Literal["coverage", "disagreement", "sentiment"] = "coverage",
    min_mentions: int = 1,
    min_outlets: int = 1,
    include_other: bool = False,
    reference_day: date | None = None,
    outlets: list[OutletInfo] | None = None,
) -> CachedJsonPayload:
    """Return pre-serialized/gzipped News Heatmap matrix payload from versioned cache."""
    ref_iso = (reference_day or date.today()).isoformat()
    version = _heatmap_data_version(db_path)
    key = (
        "matrix",
        str(db_path),
        version,
        ref_iso,
        _outlets_signature(outlets),
        timeframe_days,
        group_by,
        sort_by,
        min_mentions,
        min_outlets,
        include_other,
    )
    cached = _HEATMAP_HTTP_CACHE.get(key)
    if cached is not None:
        return cached
    resp_model = compute_heatmap_matrix(
        db_path=db_path,
        timeframe_days=timeframe_days,
        group_by=group_by,
        sort_by=sort_by,
        min_mentions=min_mentions,
        min_outlets=min_outlets,
        include_other=include_other,
        reference_day=reference_day,
        outlets=outlets,
    )
    payload = encode_json_payload(resp_model)
    _HEATMAP_HTTP_CACHE.set(key, payload)
    return payload


def get_heatmap_history_payload(
    db_path: Path,
    *,
    timeframe_days: int = 30,
    window_days: int = 3,
    region: str = "ALL",
    topic_slugs: list[str] | None = None,
    include_other: bool = False,
    max_topics: int | None = 8,
    reference_day: date | None = None,
    outlets: list[OutletInfo] | None = None,
) -> CachedJsonPayload:
    """Return pre-serialized/gzipped News Heatmap history payload from versioned cache."""
    ref_iso = (reference_day or date.today()).isoformat()
    version = _heatmap_data_version(db_path)
    key = (
        "history",
        str(db_path),
        version,
        ref_iso,
        _outlets_signature(outlets),
        timeframe_days,
        window_days,
        region,
        tuple(topic_slugs or ()),
        include_other,
        max_topics,
    )
    cached = _HEATMAP_HTTP_CACHE.get(key)
    if cached is not None:
        return cached
    resp_model = compute_heatmap_history(
        db_path=db_path,
        timeframe_days=timeframe_days,
        window_days=window_days,
        region=region,
        topic_slugs=topic_slugs,
        include_other=include_other,
        max_topics=max_topics,
        reference_day=reference_day,
        outlets=outlets,
    )
    payload = encode_json_payload(resp_model)
    _HEATMAP_HTTP_CACHE.set(key, payload)
    return payload


def warm_heatmap_caches(settings: Settings) -> None:
    """Pre-warm default 3D News Heatmap matrix and 30D history caches."""
    cfg = load_heatmap_config(settings)
    db_path = settings.resolved_db_path
    get_heatmap_matrix_payload(
        db_path=db_path,
        timeframe_days=3,
        min_outlets=2,
        outlets=cfg.outlets,
    )
    get_heatmap_history_payload(
        db_path=db_path,
        timeframe_days=30,
        window_days=3,
        max_topics=cfg.history_max_topics,
        outlets=cfg.outlets,
    )
