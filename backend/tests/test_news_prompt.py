from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger
from fastapi.testclient import TestClient

from app.config import Settings, load_news_config
from app.db import get_conn, init_db
from app.main import app, is_briefing_stale
from app.models import Citation
from app.services.news_list import (
    compute_prompt_date_window,
    generate_briefing,
    list_briefings,
    render_news_prompt,
)
from app.services.openrouter import (
    BRIEFING_SYSTEM_PROMPT,
    OpenRouterError,
    _parse_assignments_json,
    build_web_search_payload,
    cluster_and_score_headlines,
    discover_story_topics,
    extract_citations,
    generate_web_search_briefing,
    validate_briefing_output,
)
from app.services.scheduler import build_schedule_trigger, compute_schedule_slots


def test_render_news_prompt_substitutes_date(tmp_path: Path):
    prompt_file = tmp_path / "news.prompt"
    prompt_file.write_text("Today is [TODAY]. Cover news since [DATE].", encoding="utf-8")

    rendered = render_news_prompt("2026-12-03", prompt_file, today_date="2026-12-05")
    assert "[DATE]" not in rendered
    assert "[TODAY]" not in rendered
    assert "2026-12-03" in rendered
    assert "Thursday, December 3, 2026" in rendered
    assert "2026-12-05" in rendered
    assert "Saturday, December 5, 2026" in rendered


def test_build_web_search_payload_includes_server_tool():
    payload = build_web_search_payload("Check the news", "openai/gpt-4o-mini")
    assert payload["model"] == "openai/gpt-4o-mini"
    assert payload["messages"][0] == {"role": "system", "content": BRIEFING_SYSTEM_PROMPT}
    assert payload["messages"][1] == {"role": "user", "content": "Check the news"}
    assert payload["tools"][0]["type"] == "openrouter:web_search"
    assert payload["tools"][0]["parameters"]["max_results"] == 10
    assert payload["tools"][0]["parameters"]["max_total_results"] == 100

    custom = build_web_search_payload(
        "Check", "nvidia/nemotron-3.5-super-vl:free", max_results=6, max_total_results=45
    )
    assert custom["tools"][0]["parameters"]["max_results"] == 6
    assert custom["tools"][0]["parameters"]["max_total_results"] == 45


def test_extract_citations_handles_annotations_and_markdown():
    msg = {
        "annotations": [
            {
                "type": "url_citation",
                "url_citation": {
                    "url": "https://example.com/a",
                    "title": "Source A",
                    "content": "Snippet A",
                },
            },
            {
                "type": "url_citation",
                "url": "https://example.com/b",
                "title": "Source B",
            },
        ]
    }
    md = "Read more at [Source A](https://example.com/a) and [Source C](https://example.com/c)."
    citations = extract_citations(msg, md)

    urls = [c.url for c in citations]
    assert urls == ["https://example.com/a", "https://example.com/b", "https://example.com/c"]
    assert citations[0].snippet == "Snippet A"


@pytest.mark.asyncio
async def test_generate_briefing_persists_and_caches(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    prompt_file = tmp_path / "news.prompt"
    prompt_file.write_text("Briefing for [DATE]", encoding="utf-8")

    settings = Settings(
        or_api_key="test-key-not-real",
        or_model="openai/gpt-4o-mini",
        db_path=str(db_path),
        news_prompt_path=str(prompt_file),
        news_config_path=str(tmp_path / "missing_news.yaml"),
    )

    mock_response = {
        "choices": [
            {
                "message": {
                    "content": "## Good news today\n- Solar milestone reached.",
                    "annotations": [
                        {
                            "type": "url_citation",
                            "url_citation": {
                                "url": "https://example.org/solar",
                                "title": "Solar Record",
                            },
                        }
                    ],
                }
            }
        ]
    }

    with patch("app.services.openrouter.call_openrouter", new=AsyncMock(return_value=mock_response)) as mocked:
        first = await generate_briefing(settings, briefing_date="2026-12-04", force=False)
        assert first.cached is False
        assert "Solar milestone" in first.content_markdown
        assert len(first.citations) == 1
        assert mocked.await_count == 1

        # Second call without force=True should return cached DB entry without calling OpenRouter
        second = await generate_briefing(settings, briefing_date="2026-12-04", force=False)
        assert second.cached is True
        assert second.content_markdown == first.content_markdown
        assert mocked.await_count == 1


@pytest.mark.asyncio
async def test_cluster_headlines_retries_without_response_format():
    headlines = [
        {"id": 1, "region": "USA", "outlet_name": "CNN", "title": "Fed holds rates steady"}
    ]
    calls: list[dict] = []

    async def fake_call(*, api_key: str, payload: dict, timeout_seconds: float = 120.0):
        calls.append(payload)
        if "response_format" in payload:
            raise OpenRouterError("OpenRouter HTTP 400: response_format is not supported")
        return {
            "choices": [
                {
                    "message": {
                        "content": (
                            "Sure! Here is the JSON:\n```json\n"
                            '{"assignments": [{"id": 1, "topic_slug": "fed-rates", '
                            '"topic_label": "Fed Rates", "sentiment": 0.15, '
                            '"framing_note": "Neutral coverage"}]}'
                            "\n```"
                        )
                    }
                }
            ]
        }

    with patch("app.services.openrouter.call_openrouter", side_effect=fake_call):
        result = await cluster_and_score_headlines(
            api_key="test-key",
            headlines=headlines,
            model="nvidia/nemotron-3-ultra-550b-a55b:free",
        )

    assert len(calls) == 2
    assert "response_format" in calls[0]
    assert "response_format" not in calls[1]
    assert len(result) == 1
    assert result[0]["topic_slug"] == "fed-rates"
    assert result[0]["sentiment"] == 0.15


def test_parse_assignments_json_salvages_truncated_output():
    truncated = (
        '{"assignments": ['
        '{"id": 10, "topic_slug": "encryption-pqc", "topic_label": "Post-Quantum Encryption", "sentiment": -0.4, "framing_note": "Urgent warning"}, '
        '{"id": 11, "topic_slug": "global-markets", "topic_label": "Global Markets", "sentiment": 0.2, "framing_note": "Steady"}, '
        '{"id": 12, "topic_slug": "broken-tail"'
    )
    items = _parse_assignments_json(truncated)
    assert len(items) == 2
    assert items[0]["id"] == 10
    assert items[1]["topic_slug"] == "global-markets"


@pytest.mark.asyncio
async def test_cluster_headlines_falls_back_on_429_for_free_model():
    headlines = [
        {"id": 5, "region": "Europe", "outlet_name": "El País", "title": "Vulnerable encrypted systems"}
    ]
    models_tried: list[str] = []

    async def fake_call(*, api_key: str, payload: dict, timeout_seconds: float = 120.0):
        models_tried.append(payload["model"])
        if payload["model"] == "google/gemma-4-31b-it:free":
            raise OpenRouterError("OpenRouter HTTP 429: rate-limited upstream")
        return {
            "choices": [
                {
                    "message": {
                        "content": '{"assignments": [{"id": 5, "topic_slug": "encryption-pqc", "topic_label": "Encryption & AI", "sentiment": -0.5, "framing_note": "Cautionary"}]}'
                    }
                }
            ]
        }

    with patch("app.services.openrouter.call_openrouter", side_effect=fake_call):
        result = await cluster_and_score_headlines(
            api_key="test-key",
            headlines=headlines,
            model="google/gemma-4-31b-it:free",
        )

    assert models_tried[0] == "google/gemma-4-31b-it:free"
    assert len(models_tried) == 2
    assert models_tried[1] == "nvidia/nemotron-3.5-super-vl:free"
    assert len(result) == 1
    assert result[0]["topic_slug"] == "encryption-pqc"


@pytest.mark.asyncio
async def test_discover_story_topics_parses_and_filters_other():
    headlines = [
        {"id": 1, "region": "Europe", "outlet_name": "BBC News", "title": "Tunnel fire kills 26 in China"},
        {"id": 2, "region": "Europe", "outlet_name": "Sky News", "title": "Highway tunnel fire in China"},
    ]
    mock_resp = {
        "choices": [
            {
                "message": {
                    "content": (
                        '{"topics": ['
                        '{"topic_slug": "china-tunnel-fire", "topic_label": "China Tunnel Fire", "description": "Deadly highway tunnel fire"},'
                        '{"topic_slug": "other", "topic_label": "Other", "description": "Misc"},'
                        '{"topic_slug": "world-news", "topic_label": "World News", "description": "General"}'
                        "]}"
                    )
                }
            }
        ]
    }
    with patch("app.services.openrouter.call_openrouter", new=AsyncMock(return_value=mock_resp)):
        topics = await discover_story_topics(
            api_key="test-key", headlines=headlines, model="nvidia/nemotron-3.5-super-vl:free"
        )
    assert len(topics) == 1
    assert topics[0]["topic_slug"] == "china-tunnel-fire"


@pytest.mark.asyncio
async def test_cluster_headlines_strict_canonical_coerces_unrelated_to_other():
    headlines = [
        {"id": 1, "region": "Europe", "outlet_name": "BBC News", "title": "China tunnel fire kills 26"},
        {"id": 2, "region": "Rest", "outlet_name": "ABC News AU", "title": "Teen found safe on jet ski"},
    ]
    canonical = [
        {"topic_slug": "china-tunnel-fire", "topic_label": "China Tunnel Fire", "description": "Tunnel fire"}
    ]
    mock_resp = {
        "choices": [
            {
                "message": {
                    "content": (
                        '{"assignments": ['
                        '{"id": 1, "topic_slug": "china-tunnel-fire", "topic_label": "Wrong Label", "sentiment": -0.8, "framing_note": "Deadly fire"},'
                        '{"id": 2, "topic_slug": "asia-crime", "topic_label": "Asia Crime", "sentiment": 0.4, "framing_note": "Rescue"}'
                        "]}"
                    )
                }
            }
        ]
    }
    with patch("app.services.openrouter.call_openrouter", new=AsyncMock(return_value=mock_resp)):
        result = await cluster_and_score_headlines(
            api_key="test-key",
            headlines=headlines,
            model="nvidia/nemotron-3.5-super-vl:free",
            canonical_topics=canonical,
        )
    assert result[0]["topic_slug"] == "china-tunnel-fire"
    assert result[0]["topic_label"] == "China Tunnel Fire"
    # Invented slug outside canonical taxonomy is coerced to 'other'
    assert result[1]["topic_slug"] == "other"
    assert result[1]["topic_label"] == "Unclassified"


@pytest.mark.asyncio
async def test_cluster_headlines_strict_no_fallback_keeps_same_model():
    headlines = [
        {"id": 1, "region": "USA", "outlet_name": "NYT World", "title": "Global market update"}
    ]
    models_tried: list[str] = []

    async def fake_call(*, api_key: str, payload: dict, timeout_seconds: float = 120.0):
        models_tried.append(payload["model"])
        if len(models_tried) == 1:
            raise OpenRouterError("OpenRouter HTTP 429: transient rate limit")
        return {
            "choices": [
                {
                    "message": {
                        "content": '{"assignments": [{"id": 1, "topic_slug": "global-markets", "topic_label": "Global Markets", "sentiment": 0.2, "framing_note": "Steady"}]}'
                    }
                }
            ]
        }

    with (
        patch("app.services.openrouter.call_openrouter", side_effect=fake_call),
        patch("app.services.openrouter.asyncio.sleep", new=AsyncMock()),
    ):
        result = await cluster_and_score_headlines(
            api_key="test-key",
            headlines=headlines,
            model="nvidia/nemotron-3.5-super-vl:free",
            allow_fallback=False,
        )

    assert models_tried == [
        "nvidia/nemotron-3.5-super-vl:free",
        "nvidia/nemotron-3.5-super-vl:free",
    ]
    assert len(result) == 1
    assert result[0]["topic_slug"] == "global-markets"


def test_load_news_config_reads_yaml_file(tmp_path: Path):
    cfg_file = tmp_path / "news.yaml"
    cfg_file.write_text(
        "# Commented YAML news config\n"
        "model: nvidia/nemotron-3.5-super-vl:free\n"
        "refresh_hours: 6\n"
        "lookback_days: 2\n"
        'schedule_reference_time: "07:30"\n'
        "schedule_timezone: Europe/Madrid\n"
        "web_search_max_results: 4\n"
        "web_search_max_total_results: 32\n",
        encoding="utf-8",
    )
    settings = Settings(news_config_path=str(cfg_file))
    cfg = load_news_config(settings)
    assert cfg.model == "nvidia/nemotron-3.5-super-vl:free"
    assert cfg.refresh_hours == 6
    assert cfg.lookback_days == 2
    assert cfg.schedule_reference_time == "07:30"
    assert cfg.schedule_timezone == "Europe/Madrid"
    assert cfg.web_search_max_results == 4
    assert cfg.web_search_max_total_results == 32

    # Unquoted YAML 1.1 sexagesimal time (06:00 -> 360) normalizes cleanly
    sexagesimal_file = tmp_path / "news_unquoted.yaml"
    sexagesimal_file.write_text("schedule_reference_time: 06:00\n", encoding="utf-8")
    cfg2 = load_news_config(Settings(news_config_path=str(sexagesimal_file)))
    assert cfg2.schedule_reference_time == "06:00"


@pytest.mark.asyncio
async def test_generate_briefing_uses_lookback_window_in_prompt(tmp_path: Path):
    db_path = tmp_path / "lookback.db"
    init_db(db_path)
    prompt_file = tmp_path / "news.prompt"
    prompt_file.write_text("Today=[TODAY] WindowStart=[DATE]", encoding="utf-8")
    cfg_file = tmp_path / "news.yaml"
    cfg_file.write_text(
        "model: nvidia/nemotron-3.5-super-vl:free\nlookback_days: 1\n",
        encoding="utf-8",
    )

    settings = Settings(
        or_api_key="test-key-not-real",
        db_path=str(db_path),
        news_prompt_path=str(prompt_file),
        news_config_path=str(cfg_file),
    )
    mock_resp = {"choices": [{"message": {"content": "Headline"}}]}

    start_d, end_d = compute_prompt_date_window("2026-12-06", lookback_days=1)
    assert (start_d, end_d) == ("2026-12-05", "2026-12-06")

    with patch("app.services.openrouter.call_openrouter", new=AsyncMock(return_value=mock_resp)):
        created = await generate_briefing(settings, briefing_date="2026-12-06", force=True)

    assert created.briefing_date == "2026-12-06"
    assert "Today=2026-12-06" in created.prompt_rendered
    assert "WindowStart=2026-12-05" in created.prompt_rendered


def test_reference_time_scheduler_slots_triggers_and_staleness(tmp_path: Path):
    now = datetime(2026, 12, 6, 8, 30, tzinfo=UTC)
    recent_slot, next_slot, labels = compute_schedule_slots(
        refresh_hours=6,
        reference_time="06:00",
        timezone_name="UTC",
        now=now,
    )
    assert labels == ["00:00", "06:00", "12:00", "18:00"]
    assert recent_slot == datetime(2026, 12, 6, 6, 0, tzinfo=UTC)
    assert next_slot == datetime(2026, 12, 6, 12, 0, tzinfo=UTC)

    cron_trig = build_schedule_trigger(6, reference_time="06:00", timezone_name="UTC", now=now)
    assert isinstance(cron_trig, CronTrigger)

    # Custom timezone (Europe/Madrid in Dec is UTC+1 -> 07:30 Madrid == 06:30 UTC)
    _, _, madrid_labels = compute_schedule_slots(
        refresh_hours=6,
        reference_time="07:30",
        timezone_name="Europe/Madrid",
        now=now,
    )
    assert madrid_labels == ["01:30", "07:30", "13:30", "19:30"]

    # Non-divisor cadence falls back cleanly to anchored IntervalTrigger
    interval_trig = build_schedule_trigger(5, reference_time="06:00", timezone_name="UTC", now=now)
    assert isinstance(interval_trig, IntervalTrigger)

    # Slot-aware staleness test
    db_path = tmp_path / "slot_stale.db"
    init_db(db_path)
    from app.db import get_conn

    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO briefings (briefing_date, model, prompt_rendered, content_markdown, citations_json, created_at)
            VALUES ('2026-12-06', 'm', 'p', 'c', '[]', ?)
            """,
            ("2026-12-06T06:05:00+00:00",),
        )
    # Run at 06:05 covers the 06:00 slot -> NOT stale at 08:30
    assert (
        is_briefing_stale(
            db_path,
            refresh_hours=6,
            now=now,
            reference_time="06:00",
            timezone_name="UTC",
        )
        is False
    )

    with get_conn(db_path) as conn:
        conn.execute("UPDATE briefings SET created_at = '2026-12-06T00:05:00+00:00'")
    # Run at 00:05 missed the 06:00 slot -> STALE at 08:30
    assert (
        is_briefing_stale(
            db_path,
            refresh_hours=6,
            now=now,
            reference_time="06:00",
            timezone_name="UTC",
        )
        is True
    )


@pytest.mark.asyncio
async def test_is_briefing_stale(tmp_path: Path):
    db_path = tmp_path / "stale_news.db"
    init_db(db_path)
    prompt_file = tmp_path / "news.prompt"
    prompt_file.write_text("Briefing for [DATE]", encoding="utf-8")

    assert is_briefing_stale(db_path, refresh_hours=6) is True

    settings = Settings(
        or_api_key="test-key-not-real",
        db_path=str(db_path),
        news_prompt_path=str(prompt_file),
        news_config_path=str(tmp_path / "missing.json"),
    )
    mock_resp = {"choices": [{"message": {"content": "Calm news"}}]}
    with patch("app.services.openrouter.call_openrouter", new=AsyncMock(return_value=mock_resp)):
        created = await generate_briefing(settings, briefing_date="2026-12-05", force=True)

    created_dt = datetime.fromisoformat(created.created_at)
    assert is_briefing_stale(db_path, refresh_hours=6, now=created_dt + timedelta(hours=1)) is False
    assert is_briefing_stale(db_path, refresh_hours=6, now=created_dt + timedelta(hours=7)) is True


def test_public_mutation_endpoints_blocked_without_admin_token(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "sec.db"
    init_db(db_path)
    monkeypatch.setattr("app.security.get_settings", lambda: Settings(db_path=str(db_path), admin_api_token=""))

    client = TestClient(app)
    r1 = client.post("/api/news/generate", json={})
    r2 = client.post("/api/heatmap/collect", json={})
    assert r1.status_code == 403
    assert r2.status_code == 403

    monkeypatch.setattr("app.security.get_settings", lambda: Settings(db_path=str(db_path), admin_api_token="secret-123"))
    r3 = client.post("/api/news/generate", json={}, headers={"X-Admin-Token": "wrong"})
    assert r3.status_code == 403


def test_validate_briefing_output_rejects_confirmation_and_accepts_real_briefing():
    deferral = (
        "To deliver a accurate, up-to-date briefing in your exact format, I should pull current "
        "stories from reputable global outlets. Do you want me to go ahead and fetch live news "
        "for 2026-12-07 to 2026-12-08 now? I'll tag items as unconfirmed where needed and include "
        "source links, then format them exactly as you requested."
    )
    assert validate_briefing_output(deferral, []) is not None
    assert validate_briefing_output("   ", []) is not None

    valid_md = "## 1. Good news today (Global)\n- Solar milestone reached."
    assert (
        validate_briefing_output(
            valid_md,
            [Citation(url="https://example.org/solar", title="Solar", snippet="")],
        )
        is None
    )


@pytest.mark.asyncio
async def test_generate_web_search_briefing_retries_deferral_and_fails_if_persistent():
    bad_msg = (
        "Do you want me to go ahead and fetch live news for 2026-12-07 to 2026-12-08 now?"
    )
    calls: list[dict] = []

    async def fake_retry_succeeds(*, api_key: str, payload: dict, timeout_seconds: float = 150.0):
        calls.append(payload)
        if len(calls) == 1:
            return {"choices": [{"message": {"content": bad_msg}}]}
        return {
            "choices": [
                {
                    "message": {
                        "content": "## 1. Good news today\n- Item A ([Source](https://example.com/a))",
                    }
                }
            ]
        }

    with patch("app.services.openrouter.call_openrouter", side_effect=fake_retry_succeeds):
        content, citations = await generate_web_search_briefing(
            api_key="test-key",
            prompt="Briefing for 2026-12-08",
            model="openai/gpt-5-nano",
        )
    assert len(calls) == 2
    assert len(calls[1]["messages"]) == 4
    assert "Good news today" in content
    assert len(citations) == 1

    async def fake_always_defers(*, api_key: str, payload: dict, timeout_seconds: float = 150.0):
        return {"choices": [{"message": {"content": bad_msg}}]}

    with (
        patch("app.services.openrouter.call_openrouter", side_effect=fake_always_defers),
        pytest.raises(OpenRouterError),
    ):
        await generate_web_search_briefing(
            api_key="test-key",
            prompt="Briefing for 2026-12-08",
            model="openai/gpt-5-nano",
        )


@pytest.mark.asyncio
async def test_multi_edition_briefings_preserved_and_deferral_does_not_overwrite(tmp_path: Path):
    db_path = tmp_path / "editions.db"
    init_db(db_path)
    prompt_file = tmp_path / "news.prompt"
    prompt_file.write_text("Briefing [DATE] to [TODAY]", encoding="utf-8")
    cfg_file = tmp_path / "news.yaml"
    cfg_file.write_text("model: openai/gpt-5-nano\n", encoding="utf-8")

    settings = Settings(
        or_api_key="test-key-not-real",
        db_path=str(db_path),
        news_prompt_path=str(prompt_file),
        news_config_path=str(cfg_file),
    )

    morning_resp = {
        "choices": [
            {
                "message": {
                    "content": "## Morning Edition\n- First story ([Src](https://example.com/1))"
                }
            }
        ]
    }
    noon_resp = {
        "choices": [
            {
                "message": {
                    "content": "## Noon Edition\n- Second story ([Src](https://example.com/2))"
                }
            }
        ]
    }

    with patch("app.services.openrouter.call_openrouter", new=AsyncMock(return_value=morning_resp)):
        b1 = await generate_briefing(settings, briefing_date="2026-12-08", force=True)

    with patch("app.services.openrouter.call_openrouter", new=AsyncMock(return_value=noon_resp)):
        b2 = await generate_briefing(settings, briefing_date="2026-12-08", force=True)

    assert b1.id != b2.id
    summaries = list_briefings(settings)
    assert len(summaries) == 2

    # Router ?id= parameter retrieves each distinct same-day edition
    app.dependency_overrides.clear()
    import app.routers.news as news_router

    orig_get_settings = news_router.get_settings
    news_router.get_settings = lambda: settings
    try:
        client = TestClient(app)
        r_first = client.get(f"/api/news/briefings/2026-12-08?id={b1.id}")
        r_second = client.get(f"/api/news/briefings/2026-12-08?id={b2.id}")
        assert r_first.status_code == 200
        assert "Morning Edition" in r_first.json()["content_markdown"]
        assert r_second.status_code == 200
        assert "Noon Edition" in r_second.json()["content_markdown"]
    finally:
        news_router.get_settings = orig_get_settings

    # If a later scheduled run returns persistent deferrals, existing editions stay intact
    defer_resp = {"choices": [{"message": {"content": "Do you want me to fetch live news now?"}}]}
    with (
        patch("app.services.openrouter.call_openrouter", new=AsyncMock(return_value=defer_resp)),
        pytest.raises(OpenRouterError),
    ):
        await generate_briefing(settings, briefing_date="2026-12-08", force=True)

    assert len(list_briefings(settings)) == 2


def test_legacy_briefings_unique_migration_and_stale_deferral_auto_heal(tmp_path: Path):
    db_path = tmp_path / "legacy.db"
    import sqlite3

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE briefings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                briefing_date TEXT NOT NULL,
                model TEXT NOT NULL,
                prompt_rendered TEXT NOT NULL,
                content_markdown TEXT NOT NULL,
                citations_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(briefing_date, model)
            )
            """
        )
        conn.execute(
            """
            INSERT INTO briefings (id, briefing_date, model, prompt_rendered, content_markdown, citations_json, created_at)
            VALUES (7, '2026-12-08', 'openai/gpt-5-nano', 'p', 'Do you want me to go ahead and fetch live news now?', '[]', ?)
            """,
            (datetime.now(UTC).isoformat(),),
        )
        conn.commit()

    # init_db drops the legacy UNIQUE constraint while preserving row id=7
    init_db(db_path)
    with get_conn(db_path) as conn:
        schema_row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'briefings'"
        ).fetchone()
        assert "UNIQUE" not in str(schema_row["sql"]).upper()
        # Inserting a second same-(date, model) row now succeeds
        conn.execute(
            """
            INSERT INTO briefings (briefing_date, model, prompt_rendered, content_markdown, citations_json, created_at)
            VALUES ('2026-12-08', 'openai/gpt-5-nano', 'p2', '## Valid\n- Item', '[]', ?)
            """,
            ((datetime.now(UTC) - timedelta(hours=2)).isoformat(),),
        )
        cnt = conn.execute("SELECT COUNT(*) FROM briefings").fetchone()[0]
        assert cnt == 2

    # Even though row id=7 has a fresh timestamp, its deferral content makes is_briefing_stale True
    assert is_briefing_stale(db_path, refresh_hours=6) is True


def test_repo_news_prompt_and_config_defaults():
    repo_root = Path(__file__).resolve().parents[2]
    prompt_path = repo_root / "prompts" / "news.prompt"
    config_path = repo_root / "config" / "news.yaml"

    text = prompt_path.read_text(encoding="utf-8")
    assert "[DATE]" in text
    assert "[TODAY]" in text
    for forbidden in ("Vigo", "Galicia", "Canary Islands"):
        assert forbidden.lower() not in text.lower()
    assert "## 1." in text
    assert "AT MOST ONCE" in text
    assert "neutral" in text.lower()

    cfg = load_news_config(Settings(news_config_path=str(config_path)))
    assert cfg.web_search_max_results == 10
    assert cfg.web_search_max_total_results == 100
