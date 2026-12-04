from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from app.config import Settings
from app.db import init_db
from app.services.news_list import generate_briefing, render_news_prompt
from app.services.openrouter import (
    OpenRouterError,
    build_web_search_payload,
    cluster_and_score_headlines,
    extract_citations,
)


def test_render_news_prompt_substitutes_date(tmp_path: Path):
    prompt_file = tmp_path / "news.prompt"
    prompt_file.write_text("Today is [DATE], based in Vigo.", encoding="utf-8")

    rendered = render_news_prompt("2026-12-04", prompt_file)
    assert "[DATE]" not in rendered
    assert "2026-12-04" in rendered
    assert "Friday, December 4, 2026" in rendered


def test_build_web_search_payload_includes_server_tool():
    payload = build_web_search_payload("Check the news", "openai/gpt-4o-mini")
    assert payload["model"] == "openai/gpt-4o-mini"
    assert payload["messages"][0]["content"] == "Check the news"
    assert payload["tools"][0]["type"] == "openrouter:web_search"
    assert payload["tools"][0]["parameters"]["max_results"] == 5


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
