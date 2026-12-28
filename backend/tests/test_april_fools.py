from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from app.config import Settings
from app.db import get_conn, init_db
from app.models import Citation
from app.services.april_fools import (
    is_april_fools_date,
    is_april_fools_entry,
    is_april_fools_url,
    is_date_window_touching_april_first,
    strip_april_fools_content,
)
from app.services.conspiracy import (
    generate_conspiracy_edition,
    get_conspiracy_edition,
    get_conspiracy_history,
    list_conspiracy_editions,
)
from app.services.heatmap import compute_heatmap_history, compute_heatmap_matrix
from app.services.news_list import (
    generate_briefing,
    get_briefing,
    list_briefings,
    render_news_prompt,
)


def test_is_april_fools_date():
    assert is_april_fools_date(date(2027, 4, 1)) is True
    assert is_april_fools_date(date(2027, 3, 31)) is False
    assert is_april_fools_date(date(2027, 4, 2)) is False
    assert is_april_fools_date("2027-04-01") is True
    assert is_april_fools_date("2027-04-01T12:00:00+00:00") is True
    assert is_april_fools_date("2027-03-31T23:30:00-02:00") is True  # UTC is April 1
    assert is_april_fools_date("2027-04-02T00:30:00+02:00") is True  # UTC is April 1
    assert is_april_fools_date("2027-04-02T08:00:00+00:00") is False


def test_is_april_fools_entry_checks_utc_and_source_local():
    # Source-local April 1st even though UTC is March 31st
    entry_eu = {"published": "Thu, 01 Apr 2027 00:30:00 +0200"}
    assert is_april_fools_entry(entry_eu, datetime(2027, 3, 31, 22, 30, tzinfo=UTC)) is True

    # Source-local April 1st even though UTC is April 2nd
    entry_us = {"published": "Thu, 01 Apr 2027 23:30:00 -0400"}
    assert is_april_fools_entry(entry_us, datetime(2027, 4, 2, 3, 30, tzinfo=UTC)) is True

    # Normal April 2nd entry
    entry_ok = {"published": "Fri, 02 Apr 2027 10:00:00 +0000"}
    assert is_april_fools_entry(entry_ok, datetime(2027, 4, 2, 10, 0, tzinfo=UTC)) is False


def test_is_april_fools_url():
    assert is_april_fools_url("https://example.com/2027/04/01/hoax") is True
    assert is_april_fools_url("https://example.com/2027/4/1/prank") is True
    assert is_april_fools_url("https://example.com/news/story-2027-04-01.html") is True
    assert is_april_fools_url("https://example.com/news?date=2027-04-01&foo=1") is True
    assert is_april_fools_url("https://example.com/20270401/joke") is True
    assert is_april_fools_url("https://www.theguardian.com/world/2027/apr/01/fools") is True
    assert is_april_fools_url("https://example.com/01-apr-2027-story") is True
    assert is_april_fools_url("https://example.com/apr-01-2027-story") is True

    assert is_april_fools_url("https://example.com/2027/04/02/real") is False
    assert is_april_fools_url("https://example.com/2027/04/010/real") is False
    assert is_april_fools_url("https://example.com/202704012/real") is False
    assert is_april_fools_url("https://example.com/2027-04-011") is False


def test_strip_april_fools_content_removes_bullet_and_continuation():
    md = (
        "## 1. Geopolitics\n"
        "- **Real story** — Happened on April 2. [Real](https://example.com/2027/04/02/real)\n"
        "- **Fake hoax** — Published April 1. [Hoax](https://example.com/2027/04/01/hoax)\n"
        "  *Implication / Action:* Ignore this prank.\n"
        "- **Another real story** — Verified. [OK](https://example.com/2027/03/31/ok)\n"
    )
    citations = [
        Citation(url="https://example.com/2027/04/02/real", title="Real"),
        Citation(url="https://example.com/2027/04/01/hoax", title="Hoax"),
        Citation(url="https://example.com/2027/03/31/ok", title="OK"),
    ]
    cleaned_md, cleaned_cites, removed = strip_april_fools_content(md, citations)
    assert "Real story" in cleaned_md
    assert "Another real story" in cleaned_md
    assert "Fake hoax" not in cleaned_md
    assert "Ignore this prank" not in cleaned_md
    assert [c.title for c in cleaned_cites] == ["Real", "OK"]
    assert removed == ["https://example.com/2027/04/01/hoax"]


def test_render_news_prompt_adds_april_fools_rule_when_window_touches_april_1(tmp_path: Path):
    prompt_file = tmp_path / "news.prompt"
    prompt_file.write_text("Cover [DATE] to [TODAY].", encoding="utf-8")

    assert is_date_window_touching_april_first("2027-04-01", "2027-04-02") is True
    assert is_date_window_touching_april_first("2027-04-02", "2027-04-03") is False

    rendered_april = render_news_prompt("2027-04-01", prompt_file, today_date="2027-04-02")
    assert "April 1" in rendered_april
    assert "April Fools" in rendered_april

    rendered_normal = render_news_prompt("2027-04-02", prompt_file, today_date="2027-04-03")
    assert "April 1 Exclusion" not in rendered_normal


def test_heatmap_queries_exclude_april_1_rows(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_db(db_path)

    with get_conn(db_path) as conn:
        snap_id = conn.execute(
            "INSERT INTO heatmap_snapshots (collected_at, outlet_count, failed_outlets_json, headline_count, model) VALUES (?, 1, '[]', 2, 'm')",
            ("2027-04-02T12:00:00+00:00",),
        ).lastrowid
        h1 = conn.execute(
            "INSERT INTO headlines (snapshot_id, region, outlet_id, outlet_name, title, url, published_at, published_day) VALUES (?, 'USA', 'nyt', 'NYT', 'April 1 Hoax', 'https://example.com/1', '2027-04-01T10:00:00+00:00', '2027-04-01')",
            (snap_id,),
        ).lastrowid
        h2 = conn.execute(
            "INSERT INTO headlines (snapshot_id, region, outlet_id, outlet_name, title, url, published_at, published_day) VALUES (?, 'USA', 'nyt', 'NYT', 'April 2 News', 'https://example.com/2', '2027-04-02T10:00:00+00:00', '2027-04-02')",
            (snap_id,),
        ).lastrowid
        conn.execute(
            "INSERT INTO topic_mentions (snapshot_id, headline_id, topic_slug, topic_label, region, outlet_id, outlet_name, sentiment, framing_note, published_day) VALUES (?, ?, 'hoax', 'Hoax', 'USA', 'nyt', 'NYT', 0.5, 'note', '2027-04-01')",
            (snap_id, h1),
        )
        conn.execute(
            "INSERT INTO topic_mentions (snapshot_id, headline_id, topic_slug, topic_label, region, outlet_id, outlet_name, sentiment, framing_note, published_day) VALUES (?, ?, 'real', 'Real', 'USA', 'nyt', 'NYT', 0.1, 'note', '2027-04-02')",
            (snap_id, h2),
        )

    matrix = compute_heatmap_matrix(db_path=db_path, timeframe_days=0)
    assert [t.topic_slug for t in matrix.topics] == ["real"]

    history = compute_heatmap_history(db_path=db_path, timeframe_days=0)
    assert [s.key for s in history.topic_series] == ["real"]


@pytest.mark.asyncio
async def test_briefings_and_conspiracy_block_april_1(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    prompt_file = tmp_path / "news.prompt"
    prompt_file.write_text("Cover [DATE] to [TODAY].", encoding="utf-8")
    settings = Settings(
        or_api_key="test-key",
        db_path=str(db_path),
        news_prompt_path=str(prompt_file),
        conspiracy_prompt_path=str(prompt_file),
        news_config_path=str(tmp_path / "missing_news.yaml"),
        conspiracy_config_path=str(tmp_path / "missing_conspiracy.yaml"),
    )

    with pytest.raises(ValueError, match="April 1st"):
        await generate_briefing(settings, briefing_date="2027-04-01", force=True)

    with pytest.raises(ValueError, match="April 1st"):
        await generate_conspiracy_edition(settings, edition_date="2027-04-01", force=True)

    # Seed pre-existing April 1st rows directly and ensure read APIs hide them
    with get_conn(db_path) as conn:
        conn.execute(
            "INSERT INTO briefings (briefing_date, model, prompt_rendered, content_markdown, citations_json, created_at) VALUES ('2027-04-01', 'm', 'p', 'Hoax', '[]', '2027-04-01T12:00:00+00:00')"
        )
        conn.execute(
            "INSERT INTO conspiracy_editions (edition_date, model, prompt_rendered, content_markdown, citations_json, created_at) VALUES ('2027-04-01', 'm', 'p', 'Hoax', '[]', '2027-04-01T12:00:00+00:00')"
        )

    assert list_briefings(settings) == []
    assert get_briefing(settings, "2027-04-01") is None
    assert list_conspiracy_editions(settings) == []
    assert get_conspiracy_edition(settings, "2027-04-01") is None
    assert get_conspiracy_history(settings).total_editions == 0

    # April 2nd generation strips April 1st bullets/citations
    mock_md = (
        "## 1. Geopolitics\n"
        "- **Real item** — Confirmed. [Real](https://example.com/2027/04/02/real)\n"
        "- **Hoax item** — Prank. [Hoax](https://example.com/2027/04/01/hoax)\n"
    )
    mock_cites = [
        Citation(url="https://example.com/2027/04/02/real", title="Real"),
        Citation(url="https://example.com/2027/04/01/hoax", title="Hoax"),
    ]
    with patch(
        "app.services.news_list.generate_web_search_briefing",
        new=AsyncMock(return_value=(mock_md, mock_cites)),
    ):
        saved = await generate_briefing(settings, briefing_date="2027-04-02", force=True)

    assert "Real item" in saved.content_markdown
    assert "Hoax item" not in saved.content_markdown
    assert [c.title for c in saved.citations] == ["Real"]
    summaries = list_briefings(settings)
    assert len(summaries) == 1
    assert summaries[0].citation_count == 1
