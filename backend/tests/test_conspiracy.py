import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from apscheduler.triggers.cron import CronTrigger
from fastapi.testclient import TestClient

import app.routers.conspiracy as conspiracy_router
from app.config import Settings, load_conspiracy_config
from app.db import init_db
from app.main import app, is_conspiracy_stale
from app.services.conspiracy import (
    generate_conspiracy_edition,
    get_conspiracy_history,
    list_conspiracy_editions,
    normalize_theory_scores,
)
from app.services.openrouter import (
    OpenRouterError,
    _parse_conspiracy_crosscheck_json,
)
from app.services.scheduler import build_schedule_trigger, compute_schedule_slots


def test_repo_conspiracy_prompt_and_config_defaults():
    repo_root = Path(__file__).resolve().parents[2]
    prompt_path = repo_root / "prompts" / "conspiracy.prompt"
    config_path = repo_root / "config" / "conspiracy.yaml"

    text = prompt_path.read_text(encoding="utf-8")
    assert "[DATE]" in text
    assert "[TODAY]" in text
    for sector in (
        "Monetary Policy & Financial System",
        "Commodities, Energy & Infrastructure",
        "Technology & AI",
        "Geopolitics & Regulation",
    ):
        assert sector in text
    for heading in (
        "## 1.",
        "## 2.",
        "## 3.",
        "## 4.",
        "## 5.",
    ):
        assert heading in text
    assert "2–3 years" in text
    assert "3–10 years" in text

    cfg = load_conspiracy_config(Settings(conspiracy_config_path=str(config_path)))
    assert cfg.model == "nvidia/nemotron-3.5-super-vl:free"
    assert cfg.refresh_hours == 168
    assert cfg.lookback_days == 3
    assert cfg.schedule_day_of_week == "sun"
    assert cfg.schedule_reference_time == "08:00"
    assert cfg.max_tracked_theories == 5


def test_weekly_scheduler_slots_trigger_and_staleness(tmp_path: Path):
    # Wednesday 2026-12-23 12:00 UTC -> previous Sunday is 2026-12-20 08:00, next is 2026-12-27 08:00
    now = datetime(2026, 12, 23, 12, 0, tzinfo=UTC)
    recent_slot, next_slot, labels = compute_schedule_slots(
        refresh_hours=168,
        reference_time="08:00",
        timezone_name="UTC",
        now=now,
        day_of_week="sun",
    )
    assert labels == ["Sun 08:00"]
    assert recent_slot == datetime(2026, 12, 20, 8, 0, tzinfo=UTC)
    assert next_slot == datetime(2026, 12, 27, 8, 0, tzinfo=UTC)

    trig = build_schedule_trigger(
        168,
        reference_time="08:00",
        timezone_name="UTC",
        now=now,
        day_of_week="sun",
    )
    assert isinstance(trig, CronTrigger)

    db_path = tmp_path / "conspiracy_stale.db"
    init_db(db_path)
    assert (
        is_conspiracy_stale(
            db_path,
            refresh_hours=168,
            now=now,
            reference_time="08:00",
            timezone_name="UTC",
            day_of_week="sun",
        )
        is True
    )

    from app.db import get_conn

    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO conspiracy_editions (
                edition_date, model, prompt_rendered, content_markdown,
                citations_json, cross_check_summary, primary_theory_slug, created_at
            )
            VALUES ('2026-12-20', 'm', 'p', '## 1. Signals\n- Event A ([Src](https://example.com))', '[]', 's', 't1', ?)
            """,
            ("2026-12-20T08:05:00+00:00",),
        )

    assert (
        is_conspiracy_stale(
            db_path,
            refresh_hours=168,
            now=now,
            reference_time="08:00",
            timezone_name="UTC",
            day_of_week="sun",
        )
        is False
    )

    with get_conn(db_path) as conn:
        conn.execute(
            "UPDATE conspiracy_editions SET created_at = '2026-12-13T08:05:00+00:00'"
        )
    assert (
        is_conspiracy_stale(
            db_path,
            refresh_hours=168,
            now=now,
            reference_time="08:00",
            timezone_name="UTC",
            day_of_week="sun",
        )
        is True
    )


def test_parse_conspiracy_crosscheck_json_handles_fenced_and_truncated():
    fenced = (
        "```json\n"
        + json.dumps(
            {
                "cross_check_summary": "Grid scarcity strengthened theory A.",
                "primary_theory_slug": "grid-allocation-regime",
                "theories": [
                    {
                        "theory_slug": "Grid Allocation Regime",
                        "title": "Grid Allocation Regime",
                        "likelihood_pct": 55,
                        "verdict": "strengthened",
                        "evidence_note": "New power caps announced.",
                        "endgame_summary": "Energy rationing.",
                        "early_warnings": ["EU grid directive"],
                        "is_primary": True,
                    },
                    {
                        "theory_slug": "cbdc-settlement-rail",
                        "title": "CBDC Settlement Rail",
                        "likelihood_pct": 45,
                        "verdict": "INVALID_VERDICT",
                        "evidence_note": "Pilot expansion.",
                        "endgame_summary": "Programmable clearing.",
                        "early_warnings": ["BIS project phase 3"],
                    },
                ],
            }
        )
        + "\n```"
    )
    parsed = _parse_conspiracy_crosscheck_json(fenced)
    assert parsed is not None
    assert parsed["primary_theory_slug"] == "grid-allocation-regime"
    assert len(parsed["theories"]) == 2
    assert parsed["theories"][0]["theory_slug"] == "grid-allocation-regime"
    assert parsed["theories"][1]["verdict"] == "unchanged"

    truncated = (
        '{"cross_check_summary": "Partial", "theories": ['
        '{"theory_slug": "alpha", "title": "Alpha Thesis", "likelihood_pct": 60, "verdict": "emerging"}, '
        '{"theory_slug": "beta", "title": "Beta Thesis", "likelihood_pct": 40, "verdict": "weakened"}, '
        '{"theory_slug": "gamma", "title": "Broken'
    )
    salvaged = _parse_conspiracy_crosscheck_json(truncated)
    assert salvaged is not None
    assert len(salvaged["theories"]) == 2
    assert salvaged["theories"][0]["theory_slug"] == "alpha"
    assert salvaged["theories"][1]["theory_slug"] == "beta"


def test_normalize_theory_scores_caps_top5_and_computes_deltas():
    raw = [
        {"theory_slug": f"t{i}", "title": f"Theory {i}", "likelihood_pct": float(30 - i * 3), "verdict": "emerging"}
        for i in range(7)
    ]
    prev_map = {
        "t0": {"likelihood_pct": 20.0, "endgame_summary": "Old summary", "early_warnings": ["W1"]},
        "t1": {"likelihood_pct": 40.0, "endgame_summary": "S1", "early_warnings": []},
        "t2": {"likelihood_pct": 20.0, "endgame_summary": "S2", "early_warnings": []},
    }
    scores, primary = normalize_theory_scores(raw, prev_map, max_tracked_theories=5)
    assert len(scores) == 5
    assert primary == "t0"
    assert round(sum(s.likelihood_pct for s in scores), 1) == 100.0
    assert scores[0].rank == 1
    assert scores[0].prev_likelihood_pct == 20.0
    assert scores[0].delta_pct == round(scores[0].likelihood_pct - 20.0, 1)
    assert scores[0].verdict == "strengthened"
    assert scores[0].early_warnings == ["W1"]
    assert scores[1].verdict == "weakened"
    # t3 and t4 were not in prev_map so must be emerging
    assert scores[3].verdict == "emerging"
    assert scores[4].verdict == "emerging"


@pytest.mark.asyncio
async def test_two_week_lifecycle_history_superseded_and_stage2_fallback(tmp_path: Path):
    db_path = tmp_path / "conspiracy.db"
    init_db(db_path)
    prompt_file = tmp_path / "conspiracy.prompt"
    prompt_file.write_text("Window=[DATE] Today=[TODAY]", encoding="utf-8")
    cfg_file = tmp_path / "conspiracy.yaml"
    cfg_file.write_text(
        "model: nvidia/nemotron-3.5-super-vl:free\n"
        "refresh_hours: 168\n"
        "lookback_days: 3\n"
        "schedule_day_of_week: sun\n"
        "max_tracked_theories: 5\n",
        encoding="utf-8",
    )
    settings = Settings(
        or_api_key="test-key-not-real",
        db_path=str(db_path),
        conspiracy_prompt_path=str(prompt_file),
        conspiracy_config_path=str(cfg_file),
    )

    dossier_w1 = (
        "## 1. The Situation Picture (Collected Signals)\n"
        "- **Monetary**: Central bank pilots settlement rail ([BIS](https://example.com/bis))\n"
        "## 2. The Surface (The Official Narrative)\nRoutine updates.\n"
        "## 3. The Mechanics (The Hidden Linkage)\nA enables B.\n"
        "## 4. The Endgame (The Big Picture)\nDigital control rail.\n"
        "## 5. Early Warning Indicators\n- Watch G7 liquidity memo."
    )
    crosscheck_w1 = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "cross_check_summary": "Baseline week 1 hypotheses established.",
                            "primary_theory_slug": "t1",
                            "theories": [
                                {"theory_slug": "t1", "title": "Digital Settlement", "likelihood_pct": 30, "verdict": "emerging", "is_primary": True, "endgame_summary": "E1", "early_warnings": ["BIS memo"]},
                                {"theory_slug": "t2", "title": "Resource Cartel", "likelihood_pct": 25, "verdict": "emerging", "endgame_summary": "E2", "early_warnings": ["Copper quota"]},
                                {"theory_slug": "t3", "title": "Compute Sovereignty", "likelihood_pct": 20, "verdict": "emerging", "endgame_summary": "E3", "early_warnings": ["Chip rules"]},
                                {"theory_slug": "t4", "title": "Grid Rationing", "likelihood_pct": 15, "verdict": "emerging", "endgame_summary": "E4", "early_warnings": ["Utility caps"]},
                                {"theory_slug": "t5", "title": "Legacy Debt Reset", "likelihood_pct": 10, "verdict": "emerging", "endgame_summary": "E5", "early_warnings": ["Bond swap"]},
                            ],
                        }
                    )
                }
            }
        ]
    }
    search_w1 = {
        "choices": [
            {
                "message": {
                    "content": dossier_w1,
                    "annotations": [
                        {
                            "type": "url_citation",
                            "url_citation": {"url": "https://example.com/bis", "title": "BIS Pilot"},
                        }
                    ],
                }
            }
        ]
    }

    with patch(
        "app.services.openrouter.call_openrouter",
        new=AsyncMock(side_effect=[search_w1, crosscheck_w1]),
    ):
        ed1 = await generate_conspiracy_edition(settings, edition_date="2026-12-13", force=True)

    assert ed1.cached is False
    assert len(ed1.theories) == 5
    assert ed1.primary_theory_slug == "t1"
    assert "Window=2026-12-10" in ed1.prompt_rendered

    # Week 2: t5 is displaced by new theory t6 -> t5 becomes superseded
    seen_week2_payloads: list[dict] = []

    async def fake_w2(*, api_key: str, payload: dict, timeout_seconds: float = 120.0):
        seen_week2_payloads.append(payload)
        if "tools" in payload:
            return {
                "choices": [
                    {
                        "message": {
                            "content": dossier_w1.replace("settlement rail", "copper export quota"),
                        }
                    }
                ]
            }
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "cross_check_summary": "Copper quotas boosted Resource Cartel; Debt Reset displaced.",
                                "primary_theory_slug": "t2",
                                "theories": [
                                    {"theory_slug": "t2", "title": "Resource Cartel", "likelihood_pct": 40, "verdict": "strengthened", "evidence_note": "Quota hit.", "is_primary": True},
                                    {"theory_slug": "t1", "title": "Digital Settlement", "likelihood_pct": 25, "verdict": "weakened", "evidence_note": "Quiet week."},
                                    {"theory_slug": "t3", "title": "Compute Sovereignty", "likelihood_pct": 15, "verdict": "weakened", "evidence_note": "Delayed."},
                                    {"theory_slug": "t4", "title": "Grid Rationing", "likelihood_pct": 12, "verdict": "weakened", "evidence_note": "Mild shift."},
                                    {"theory_slug": "t6", "title": "Maritime Chokepoint", "likelihood_pct": 8, "verdict": "emerging", "evidence_note": "New signal.", "endgame_summary": "Trade tolling."},
                                    {"theory_slug": "t5", "title": "Legacy Debt Reset", "likelihood_pct": 2, "verdict": "weakened"},
                                ],
                            }
                        )
                    }
                }
            ]
        }

    with patch("app.services.openrouter.call_openrouter", side_effect=fake_w2):
        ed2 = await generate_conspiracy_edition(settings, edition_date="2026-12-20", force=True)

    # Confirm Week 1 theories were fed into Week 2 Stage-2 prompt
    stage2_user_msg = seen_week2_payloads[1]["messages"][1]["content"]
    assert "Digital Settlement" in stage2_user_msg
    assert "BIS memo" in stage2_user_msg

    assert len(ed2.theories) == 5
    assert ed2.primary_theory_slug == "t2"
    assert round(sum(t.likelihood_pct for t in ed2.theories), 1) == 100.0

    hist = get_conspiracy_history(settings)
    assert hist.days == ["2026-12-13", "2026-12-20"]
    assert hist.total_editions == 2
    assert len(hist.active_theories) == 5
    assert [t.theory_slug for t in hist.superseded_theories] == ["t5"]

    t5_series = next(s for s in hist.series if s.key == "t5")
    assert t5_series.status == "superseded"
    assert t5_series.points[0].likelihood_pct == 10.0
    assert t5_series.points[1].likelihood_pct == 0.0

    t6_series = next(s for s in hist.series if s.key == "t6")
    assert t6_series.status == "active"
    assert t6_series.points[0].likelihood_pct == 0.0
    assert t6_series.points[1].likelihood_pct == 8.0

    # Week 3: Stage-2 fails -> Stage-1 dossier is preserved with carried-forward theories
    async def fake_w3_stage2_fail(*, api_key: str, payload: dict, timeout_seconds: float = 120.0):
        if "tools" in payload:
            return {"choices": [{"message": {"content": dossier_w1}}]}
        raise OpenRouterError("OpenRouter HTTP 500: boom")

    with (
        patch("app.services.openrouter.call_openrouter", side_effect=fake_w3_stage2_fail),
        patch("app.services.openrouter.asyncio.sleep", new=AsyncMock()),
    ):
        ed3 = await generate_conspiracy_edition(settings, edition_date="2026-12-27", force=True)

    assert len(ed3.theories) == 5
    assert all(t.verdict == "unchanged" for t in ed3.theories)
    assert len(list_conspiracy_editions(settings)) == 3

    # Verify router endpoints & admin token protection
    orig_get_settings = conspiracy_router.get_settings
    conspiracy_router.get_settings = lambda: settings
    try:
        client = TestClient(app)
        assert client.get("/api/conspiracy/config").status_code == 200
        assert client.get("/api/conspiracy/config").json()["schedule_slots"] == ["Sun 08:00"]
        assert len(client.get("/api/conspiracy/editions").json()) == 3
        r_ed = client.get(f"/api/conspiracy/editions/2026-12-20?id={ed2.id}")
        assert r_ed.status_code == 200
        assert r_ed.json()["primary_theory_slug"] == "t2"
        assert client.get("/api/conspiracy/editions/2099-01-01").status_code == 404
        assert client.get("/api/conspiracy/history").json()["total_editions"] == 3
        assert client.post("/api/conspiracy/generate", json={}).status_code == 403
    finally:
        conspiracy_router.get_settings = orig_get_settings
