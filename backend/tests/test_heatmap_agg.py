from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from app.config import Settings, load_heatmap_config
from app.db import get_conn, init_db
from app.main import is_snapshot_stale
from app.routers import heatmap as heatmap_router
from app.services.heatmap import (
    compute_heatmap_history,
    compute_heatmap_matrix,
    is_fresh_timestamp,
)


def _seed_heatmap_db(db_path: Path) -> None:
    init_db(db_path)
    with get_conn(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO heatmap_snapshots (collected_at, outlet_count, failed_outlets_json, headline_count, model)
            VALUES ('2026-12-04T09:00:00Z', 4, '[]', 5, 'test-model')
            """
        )
        snap_id = cur.lastrowid

        rows = [
            # USA outlets disagree strongly on economy on Dec 4
            ("USA", "cnn", "CNN", "Economy surges on strong hiring", "https://cnn.com/1", "2026-12-04T08:00:00Z", "2026-12-04", "us-economy", "US Economy", 0.7),
            ("USA", "fox", "Fox News", "Inflation fears weigh on consumers", "https://fox.com/1", "2026-12-04T08:30:00Z", "2026-12-04", "us-economy", "US Economy", -0.6),
            # Europe outlet positive on Dec 3
            ("Europe", "bbc", "BBC News", "EU markets steady after rate pause", "https://bbc.com/1", "2026-12-03T10:00:00Z", "2026-12-03", "us-economy", "US Economy", 0.4),
            # Asia outlet on Dec 2 (inside 3d? Dec 4 - 2 days = Dec 2)
            ("Asia", "nhk", "NHK World", "Japan exports rebound in Q4", "https://nhk.jp/1", "2026-12-02T10:00:00Z", "2026-12-02", "us-economy", "US Economy", 0.8),
            # Older mention from 20 days ago (outside 7d window)
            ("Rest", "aljazeera", "Al Jazeera", "Global trade talks stall", "https://aj.com/1", "2026-11-10T10:00:00Z", "2026-11-10", "old-trade", "Old Trade", -0.5),
        ]

        for region, oid, oname, title, url, pat, pday, slug, label, sent in rows:
            hcur = conn.execute(
                """
                INSERT INTO headlines (snapshot_id, region, outlet_id, outlet_name, title, url, published_at, published_day)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (snap_id, region, oid, oname, title, url, pat, pday),
            )
            hid = hcur.lastrowid
            conn.execute(
                """
                INSERT INTO topic_mentions (snapshot_id, headline_id, topic_slug, topic_label, region, outlet_id, outlet_name, sentiment, framing_note, published_day)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (snap_id, hid, slug, label, region, oid, oname, sent, "note", pday),
            )


def test_matrix_disagreement_and_timeframe_filtering(tmp_path: Path):
    db_path = tmp_path / "heatmap.db"
    _seed_heatmap_db(db_path)

    ref = date(2026, 12, 4)
    matrix_7d = compute_heatmap_matrix(
        db_path, timeframe_days=7, group_by="region", sort_by="coverage", reference_day=ref
    )

    # old-trade (Nov 10) must be filtered out of 7d window
    slugs = [t.topic_slug for t in matrix_7d.topics]
    assert slugs == ["us-economy"]

    usa_cell = matrix_7d.topics[0].cells["USA"]
    assert usa_cell.outlet_count == 2
    assert usa_cell.min_sentiment == -0.6
    assert usa_cell.max_sentiment == 0.7
    assert usa_cell.spread == 1.3
    assert usa_cell.mean_sentiment == 0.05
    assert usa_cell.has_disagreement is True

    # All-time includes old-trade
    matrix_all = compute_heatmap_matrix(
        db_path, timeframe_days=0, group_by="region", sort_by="coverage", reference_day=ref
    )
    assert len(matrix_all.topics) == 2


def test_history_moving_average_window(tmp_path: Path):
    db_path = tmp_path / "heatmap_ma.db"
    _seed_heatmap_db(db_path)

    ref = date(2026, 12, 4)
    hist_w3 = compute_heatmap_history(
        db_path, timeframe_days=7, window_days=3, region="ALL", reference_day=ref
    )

    assert hist_w3.days == ["2026-12-02", "2026-12-03", "2026-12-04"]
    series = hist_w3.topic_series[0]
    assert series.key == "us-economy"

    # Over 3-day window [Dec 2, Dec 3, Dec 4]: values = [0.8, 0.4, 0.7, -0.6] -> mean = 1.3 / 4 = 0.325
    last_pt = series.points[-1]
    assert last_pt.day == "2026-12-04"
    assert last_pt.raw_sentiment == 0.05
    assert last_pt.ma_sentiment == 0.325
    assert last_pt.raw_volume == 2
    assert last_pt.ma_volume == round(4 / 3, 2)

    # With window_days=1, ma_sentiment == raw_sentiment
    hist_w1 = compute_heatmap_history(
        db_path, timeframe_days=7, window_days=1, region="ALL", reference_day=ref
    )
    assert hist_w1.topic_series[0].points[-1].ma_sentiment == 0.05


def test_matrix_filters_other_and_min_outlets(tmp_path: Path):
    db_path = tmp_path / "heatmap_filter.db"
    _seed_heatmap_db(db_path)
    with get_conn(db_path) as conn:
        snap_id = conn.execute("SELECT id FROM heatmap_snapshots LIMIT 1").fetchone()[0]
        hcur = conn.execute(
            """
            INSERT INTO headlines (snapshot_id, region, outlet_id, outlet_name, title, url, published_at, published_day)
            VALUES (?, 'Rest', 'abc_au', 'ABC News AU', 'Teen found safe', 'https://abc.net.au/1', '2026-12-04T09:00:00Z', '2026-12-04')
            """,
            (snap_id,),
        )
        conn.execute(
            """
            INSERT INTO topic_mentions (snapshot_id, headline_id, topic_slug, topic_label, region, outlet_id, outlet_name, sentiment, framing_note, published_day)
            VALUES (?, ?, 'other', 'Other / One-Off', 'Rest', 'abc_au', 'ABC News AU', 0.4, 'Rescue', '2026-12-04')
            """,
            (snap_id, hcur.lastrowid),
        )
        hcur2 = conn.execute(
            """
            INSERT INTO headlines (snapshot_id, region, outlet_id, outlet_name, title, url, published_at, published_day)
            VALUES (?, 'Asia', 'scmp', 'SCMP', 'Solo Asia story', 'https://scmp.com/solo', '2026-12-04T09:00:00Z', '2026-12-04')
            """,
            (snap_id,),
        )
        conn.execute(
            """
            INSERT INTO topic_mentions (snapshot_id, headline_id, topic_slug, topic_label, region, outlet_id, outlet_name, sentiment, framing_note, published_day)
            VALUES (?, ?, 'solo-story', 'Solo Story', 'Asia', 'scmp', 'SCMP', 0.1, 'Solo', '2026-12-04')
            """,
            (snap_id, hcur2.lastrowid),
        )

    ref = date(2026, 12, 4)
    default_m = compute_heatmap_matrix(db_path, timeframe_days=7, reference_day=ref)
    assert [t.topic_slug for t in default_m.topics] == ["us-economy", "solo-story"]

    multi_m = compute_heatmap_matrix(
        db_path, timeframe_days=7, min_outlets=2, include_other=False, reference_day=ref
    )
    assert [t.topic_slug for t in multi_m.topics] == ["us-economy"]

    with_other = compute_heatmap_matrix(
        db_path, timeframe_days=7, min_outlets=1, include_other=True, reference_day=ref
    )
    other_row = next((t for t in with_other.topics if t.topic_slug == "other"), None)
    assert other_row is not None
    assert other_row.topic_label == "Unclassified"

    history_with_other = compute_heatmap_history(
        db_path, timeframe_days=7, include_other=True, reference_day=ref
    )
    other_series = next((s for s in history_with_other.topic_series if s.key == "other"), None)
    assert other_series is not None
    assert other_series.label == "Unclassified"


def test_is_snapshot_stale(tmp_path: Path):
    db_path = tmp_path / "stale.db"
    init_db(db_path)
    now = datetime(2026, 12, 5, 17, 0, tzinfo=UTC)

    # Empty DB -> stale
    assert is_snapshot_stale(db_path, refresh_hours=6, now=now) is True

    # Snapshot 1h old -> fresh
    recent = (now - timedelta(hours=1)).isoformat()
    with get_conn(db_path) as conn:
        conn.execute(
            "INSERT INTO heatmap_snapshots (collected_at, outlet_count, failed_outlets_json, headline_count, model) VALUES (?, 10, '[]', 50, 'm')",
            (recent,),
        )
    assert is_snapshot_stale(db_path, refresh_hours=6, now=now) is False

    # Snapshot 7h old -> stale
    old = (now - timedelta(hours=7)).isoformat()
    with get_conn(db_path) as conn:
        conn.execute("UPDATE heatmap_snapshots SET collected_at = ?", (old,))
    assert is_snapshot_stale(db_path, refresh_hours=6, now=now) is True


def test_is_fresh_timestamp_blocks_stale_missing_and_future():
    now = datetime(2026, 12, 5, 17, 0, tzinfo=UTC)
    assert is_fresh_timestamp(None, now, max_age_hours=36) is False
    assert is_fresh_timestamp(datetime(2022, 3, 21, 12, 0, tzinfo=UTC), now, max_age_hours=36) is False
    assert is_fresh_timestamp(now - timedelta(days=4), now, max_age_hours=36) is False
    assert is_fresh_timestamp(now + timedelta(hours=5), now, max_age_hours=36) is False
    assert is_fresh_timestamp(now - timedelta(hours=12), now, max_age_hours=36) is True


def test_load_heatmap_config_reads_yaml_file(tmp_path: Path):
    cfg_file = tmp_path / "heatmap.yaml"
    cfg_file.write_text(
        "# Commented YAML heatmap config\n"
        "model: nvidia/nemotron-3.5-super-vl:free\n"
        "refresh_hours: 4\n"
        "schedule_reference_time: 05:15\n"
        "schedule_timezone: Europe/Madrid\n"
        "max_article_age_hours: 24\n"
        "max_items_per_outlet: 12\n"
        "max_headlines_per_run: 150\n"
        "history_max_topics: 14\n",
        encoding="utf-8",
    )
    settings = Settings(heatmap_config_path=str(cfg_file))
    cfg = load_heatmap_config(settings)
    assert cfg.model == "nvidia/nemotron-3.5-super-vl:free"
    assert cfg.refresh_hours == 4
    assert cfg.schedule_reference_time == "05:15"
    assert cfg.schedule_timezone == "Europe/Madrid"
    assert cfg.max_article_age_hours == 24
    assert cfg.max_items_per_outlet == 12
    assert cfg.max_headlines_per_run == 150
    assert cfg.history_max_topics == 14

    # 0 must be preserved (unlimited) for history_max_topics and max_headlines_per_run;
    # max_items_per_outlet clamps to >= 1
    cfg_file.write_text(
        "history_max_topics: 0\nmax_headlines_per_run: 0\nmax_items_per_outlet: 0\n",
        encoding="utf-8",
    )
    zero_cfg = load_heatmap_config(settings)
    assert zero_cfg.history_max_topics == 0
    assert zero_cfg.max_headlines_per_run == 0
    assert zero_cfg.max_items_per_outlet == 1

    # Null / empty key falls back cleanly to defaults
    cfg_file.write_text(
        "history_max_topics:\nmax_headlines_per_run:\nmax_items_per_outlet:\n",
        encoding="utf-8",
    )
    null_cfg = load_heatmap_config(settings)
    assert null_cfg.history_max_topics == 8
    assert null_cfg.max_headlines_per_run == 90
    assert null_cfg.max_items_per_outlet == 8

    # Repo config/heatmap.yaml parses cleanly with valid cap values
    repo_heatmap_yaml = Path(__file__).resolve().parents[2] / "config" / "heatmap.yaml"
    repo_cfg = load_heatmap_config(Settings(heatmap_config_path=str(repo_heatmap_yaml)))
    assert repo_cfg.max_items_per_outlet >= 1
    assert repo_cfg.max_headlines_per_run >= 0
    assert repo_cfg.history_max_topics >= 0


def _seed_many_topics_db(db_path: Path, topic_count: int = 10) -> None:
    init_db(db_path)
    with get_conn(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO heatmap_snapshots (collected_at, outlet_count, failed_outlets_json, headline_count, model)
            VALUES ('2026-12-04T09:00:00Z', 4, '[]', 50, 'test-model')
            """
        )
        snap_id = cur.lastrowid

        for rank in range(1, topic_count + 1):
            slug = f"topic-{rank:02d}"
            label = f"Topic {rank:02d}"
            mentions = topic_count + 1 - rank
            for m in range(mentions):
                hcur = conn.execute(
                    """
                    INSERT INTO headlines (snapshot_id, region, outlet_id, outlet_name, title, url, published_at, published_day)
                    VALUES (?, 'USA', 'cnn', 'CNN', ?, ?, '2026-12-04T08:00:00Z', '2026-12-04')
                    """,
                    (snap_id, f"{label} #{m}", f"https://cnn.com/{slug}/{m}"),
                )
                conn.execute(
                    """
                    INSERT INTO topic_mentions (snapshot_id, headline_id, topic_slug, topic_label, region, outlet_id, outlet_name, sentiment, framing_note, published_day)
                    VALUES (?, ?, ?, ?, 'USA', 'cnn', 'CNN', 0.2, 'note', '2026-12-04')
                    """,
                    (snap_id, hcur.lastrowid, slug, label),
                )


def test_history_max_topics_cap_and_unlimited(tmp_path: Path):
    db_path = tmp_path / "heatmap_many.db"
    _seed_many_topics_db(db_path, topic_count=10)
    ref = date(2026, 12, 4)

    hist_8 = compute_heatmap_history(
        db_path, timeframe_days=7, window_days=1, max_topics=8, reference_day=ref
    )
    assert [s.key for s in hist_8.topic_series] == [f"topic-{i:02d}" for i in range(1, 9)]

    hist_4 = compute_heatmap_history(
        db_path, timeframe_days=7, window_days=1, max_topics=4, reference_day=ref
    )
    assert [s.key for s in hist_4.topic_series] == [f"topic-{i:02d}" for i in range(1, 5)]

    hist_0 = compute_heatmap_history(
        db_path, timeframe_days=7, window_days=1, max_topics=0, reference_day=ref
    )
    assert len(hist_0.topic_series) == 10

    hist_none = compute_heatmap_history(
        db_path, timeframe_days=7, window_days=1, max_topics=None, reference_day=ref
    )
    assert len(hist_none.topic_series) == 10


def test_heatmap_router_uses_yaml_history_max_topics(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "heatmap_router.db"
    _seed_many_topics_db(db_path, topic_count=10)
    cfg_file = tmp_path / "heatmap.yaml"
    cfg_file.write_text("history_max_topics: 5\n", encoding="utf-8")

    monkeypatch.setattr(
        heatmap_router,
        "get_settings",
        lambda: Settings(db_path=str(db_path), heatmap_config_path=str(cfg_file)),
    )

    cfg_resp = heatmap_router.api_heatmap_config()
    assert cfg_resp.history_max_topics == 5

    hist_resp = heatmap_router.api_heatmap_history(
        timeframe_days=0,
        window_days=1,
        region="ALL",
        topics=None,
        include_other=False,
        max_topics=None,
    )
    assert [s.key for s in hist_resp.topic_series] == [f"topic-{i:02d}" for i in range(1, 6)]

    # Explicit query override (0 = all) overrides YAML
    hist_all = heatmap_router.api_heatmap_history(
        timeframe_days=0,
        window_days=1,
        region="ALL",
        topics=None,
        include_other=False,
        max_topics=0,
    )
    assert len(hist_all.topic_series) == 10


def test_load_heatmap_config_outlets_yaml_and_live_reload(tmp_path: Path):
    from app.services.outlets import DEFAULT_OUTLETS

    # Real repo config/heatmap.yaml must load all 36 outlets (22 defaults + ZeroHedge Geo + Arirang TV + Taiwan+ + 11 FX)
    repo_heatmap_yaml = Path(__file__).resolve().parents[2] / "config" / "heatmap.yaml"
    repo_cfg = load_heatmap_config(Settings(heatmap_config_path=str(repo_heatmap_yaml)))
    assert len(repo_cfg.outlets) == 36
    by_id = {o.id: o for o in repo_cfg.outlets}
    for d in DEFAULT_OUTLETS:
        assert d.id in by_id
        assert by_id[d.id].rss_url == d.rss_url
    assert by_id["zerohedge_geo"].url_contains == "/geopolitical/"
    expected_fx_urls = {
        "investinglive": "https://investinglive.com/feed/news",
        "fxstreet": "https://www.fxstreet.com/rss/news",
        "marketwatch": "https://feeds.marketwatch.com/marketwatch/bulletins",
        "investing_com": "https://www.investing.com/rss/news_25.rss",
        "bloomberg_markets": "https://feeds.bloomberg.com/markets/news.rss",
        "cnbc_finance": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664",
        "wsj_markets": "https://feeds.content.dowjones.io/public/rss/RSSMarketsMain",
        "ft": "https://www.ft.com/rss/home/international",
        "economist_finance": "https://www.economist.com/finance-and-economics/rss.xml",
        "bbc_business": "https://feeds.bbci.co.uk/news/business/rss.xml",
        "actionforex": "https://www.actionforex.com/category/action-insight/market-overview/feed/",
    }
    for outlet_id, expected_url in expected_fx_urls.items():
        assert by_id[outlet_id].rss_url == expected_url
        assert by_id[outlet_id].region == "FX"
    assert by_id["arirang"].region == "Asia"
    assert by_id["arirang"].country == "South Korea"
    assert by_id["taiwanplus"].name == "Taiwan+"
    assert by_id["taiwanplus"].region == "Asia"
    assert by_id["taiwanplus"].country == "Taiwan"
    assert repo_cfg.regions == ["USA", "Europe", "Asia", "Rest", "FX"]

    # Omitting `outlets:` falls back to DEFAULT_OUTLETS
    cfg_file = tmp_path / "heatmap.yaml"
    cfg_file.write_text("history_max_topics: 6\n", encoding="utf-8")
    settings = Settings(heatmap_config_path=str(cfg_file))
    assert len(load_heatmap_config(settings).outlets) == len(DEFAULT_OUTLETS)

    # Custom `outlets:` list parses optional fields, auto-IDs, custom regions & case folding, enabled=false
    cfg_file.write_text(
        """
outlets:
  - name: Custom Daily
    region: europe
    rss_url: https://example.com/rss.xml
  - name: Custom Daily
    region: USA
    rss_url: https://example.com/rss2.xml
  - name: FX Desk
    region: FX
    rss_url: https://example.com/fx.xml
  - name: FX Alt
    region: fx
    rss_url: https://example.com/fx2.xml
  - name: Macro Wire
    region: Macro
    rss_url: https://example.com/macro.xml
  - id: disabled_feed
    name: Disabled Feed
    region: Asia
    rss_url: https://example.com/disabled.xml
    enabled: false
  - name: Missing URL
    region: Rest
""",
        encoding="utf-8",
    )
    custom = load_heatmap_config(settings)
    assert [o.id for o in custom.outlets] == [
        "custom_daily",
        "custom_daily-2",
        "fx_desk",
        "fx_alt",
        "macro_wire",
    ]
    assert custom.outlets[0].region == "Europe"
    assert custom.outlets[1].region == "USA"
    assert custom.outlets[2].region == "FX"
    assert custom.outlets[3].region == "FX"
    assert custom.outlets[4].region == "Macro"
    assert custom.regions == ["Europe", "USA", "FX", "Macro"]

    # Explicit empty list disables all outlets without reverting to defaults
    cfg_file.write_text("outlets: []\n", encoding="utf-8")
    assert load_heatmap_config(settings).outlets == []


def test_heatmap_router_outlets_and_matrix_use_yaml_outlets(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "heatmap_outlets.db"
    _seed_heatmap_db(db_path)
    cfg_file = tmp_path / "heatmap.yaml"
    cfg_file.write_text(
        """
outlets:
  - id: cnn
    name: CNN Custom
    region: USA
    rss_url: https://cnn.com/rss.xml
  - id: fresh_only
    name: Fresh Outlet
    region: Europe
    rss_url: https://fresh.example/rss.xml
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        heatmap_router,
        "get_settings",
        lambda: Settings(db_path=str(db_path), heatmap_config_path=str(cfg_file)),
    )

    outlets = heatmap_router.api_list_outlets()
    assert [o.id for o in outlets] == ["cnn", "fresh_only"]
    assert outlets[0].name == "CNN Custom"

    # group_by="outlet" includes configured outlets seen in DB AND historical DB outlets removed from YAML
    matrix = heatmap_router.api_heatmap_matrix(
        timeframe_days=0,
        group_by="outlet",
        sort_by="coverage",
        min_mentions=1,
        min_outlets=1,
        include_other=False,
    )
    col_keys = [c.key for c in matrix.columns]
    assert "cnn" in col_keys
    assert "fox" in col_keys
    assert "bbc" in col_keys
    assert "nhk" in col_keys


def test_fetch_single_outlet_respects_url_contains_filter():
    import asyncio
    from unittest.mock import AsyncMock, MagicMock

    from app.models import OutletInfo
    from app.services.heatmap import _fetch_single_outlet

    now_rfc = datetime.now(UTC).strftime("%a, %d %b %Y %H:%M:%S +0000")
    rss_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>ZeroHedge</title>
  <item>
    <title>Markets Rally</title>
    <link>https://www.zerohedge.com/markets/markets-rally</link>
    <pubDate>{now_rfc}</pubDate>
  </item>
  <item>
    <title>Geopolitical Flashpoint</title>
    <link>https://www.zerohedge.com/geopolitical/flashpoint-update</link>
    <pubDate>{now_rfc}</pubDate>
  </item>
</channel></rss>"""

    mock_resp = MagicMock()
    mock_resp.text = rss_xml
    mock_resp.raise_for_status = MagicMock()
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_resp)

    outlet = OutletInfo(
        id="zerohedge_geo",
        name="ZeroHedge Geopolitical",
        region="USA",
        country="USA",
        rss_url="https://feeds.feedburner.com/zerohedge/feed",
        homepage_url="https://www.zerohedge.com/geopolitical",
        url_contains="/geopolitical/",
    )

    outlet_id, items, err = asyncio.run(_fetch_single_outlet(mock_client, outlet))
    assert outlet_id == "zerohedge_geo"
    assert err is None
    assert len(items) == 1
    assert items[0]["title"] == "Geopolitical Flashpoint"
    assert items[0]["url"] == "https://www.zerohedge.com/geopolitical/flashpoint-update"


def test_custom_yaml_regions_flow_to_config_matrix_and_history(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "heatmap_custom_regions.db"
    init_db(db_path)
    with get_conn(db_path) as conn:
        snap_id = conn.execute(
            """
            INSERT INTO heatmap_snapshots (collected_at, outlet_count, failed_outlets_json, headline_count, model)
            VALUES ('2026-12-06T10:00:00Z', 2, '[]', 2, 'test-model')
            """
        ).lastrowid
        rows = [
            ("FX", "investinglive", "investingLive", "USD/JPY rallies on Fed path", "https://il.com/1", "2026-12-06T08:00:00Z", "2026-12-06", "fed-rates", "Fed Rates", 0.6),
            ("Macro", "macro_wire", "Macro Wire", "US CPI expectations climb", "https://mw.com/1", "2026-12-06T09:00:00Z", "2026-12-06", "fed-rates", "Fed Rates", -0.3),
        ]
        for reg, oid, oname, title, url, pat, pday, slug, label, sent in rows:
            hid = conn.execute(
                """
                INSERT INTO headlines (snapshot_id, region, outlet_id, outlet_name, title, url, published_at, published_day)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (snap_id, reg, oid, oname, title, url, pat, pday),
            ).lastrowid
            conn.execute(
                """
                INSERT INTO topic_mentions (snapshot_id, headline_id, topic_slug, topic_label, region, outlet_id, outlet_name, sentiment, framing_note, published_day)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'note', ?)
                """,
                (snap_id, hid, slug, label, reg, oid, oname, sent, pday),
            )

    cfg_file = tmp_path / "heatmap.yaml"
    cfg_file.write_text(
        """
outlets:
  - id: investinglive
    name: investingLive
    region: FX
    rss_url: https://investinglive.com/feed/news
  - id: macro_wire
    name: Macro Wire
    region: Macro
    rss_url: https://example.com/macro.xml
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        heatmap_router,
        "get_settings",
        lambda: Settings(db_path=str(db_path), heatmap_config_path=str(cfg_file)),
    )

    cfg_resp = heatmap_router.api_heatmap_config()
    assert cfg_resp.regions == ["FX", "Macro"]

    matrix = heatmap_router.api_heatmap_matrix(
        timeframe_days=0,
        group_by="region",
        sort_by="coverage",
        min_mentions=1,
        min_outlets=1,
        include_other=False,
    )
    assert [c.key for c in matrix.columns] == ["FX", "Macro"]
    assert set(matrix.topics[0].cells.keys()) == {"FX", "Macro"}

    hist_all = heatmap_router.api_heatmap_history(
        timeframe_days=0,
        window_days=1,
        region="ALL",
        topics=None,
        include_other=False,
        max_topics=None,
    )
    assert [s.key for s in hist_all.region_series] == ["FX", "Macro"]

    hist_fx = heatmap_router.api_heatmap_history(
        timeframe_days=0,
        window_days=1,
        region="FX",
        topics=None,
        include_other=False,
        max_topics=None,
    )
    assert [s.key for s in hist_fx.region_series] == ["FX"]
    assert hist_fx.region_series[0].points[0].raw_sentiment == 0.6


def test_collect_snapshot_uses_yaml_caps(tmp_path: Path, monkeypatch):
    import asyncio

    from app.services import heatmap as heatmap_service

    db_path = tmp_path / "heatmap_caps.db"
    init_db(db_path)
    cfg_file = tmp_path / "heatmap.yaml"
    cfg_file.write_text(
        """
max_items_per_outlet: 3
max_headlines_per_run: 4
outlets:
  - id: bbc
    name: BBC News
    region: Europe
    rss_url: https://feeds.bbci.co.uk/news/world/rss.xml
""",
        encoding="utf-8",
    )
    settings = Settings(db_path=str(db_path), heatmap_config_path=str(cfg_file))

    now_dt = datetime.now(UTC)
    sample_headlines = [
        {
            "region": "Europe",
            "outlet_id": "bbc",
            "outlet_name": "BBC News",
            "title": f"Headline {i}",
            "url": f"https://bbc.com/{i}",
            "published_at": (now_dt - timedelta(minutes=i)).isoformat(),
            "published_day": now_dt.date().isoformat(),
        }
        for i in range(6)
    ]

    fetch_calls: list[int] = []
    discovered_counts: list[int] = []

    async def fake_fetch(*, outlets=None, max_per_outlet=8, max_age_hours=36):
        fetch_calls.append(max_per_outlet)
        return sample_headlines, []

    async def fake_discover(*, api_key, headlines, model, existing_topics, allow_fallback):
        discovered_counts.append(len(headlines))
        return [("story", "Story")]

    async def fake_score(*, api_key, headlines, model, canonical_topics, allow_fallback):
        return [
            {
                "id": h["id"],
                "topic_slug": "story",
                "topic_label": "Story",
                "sentiment": 0.1,
                "framing_note": "note",
            }
            for h in headlines
        ]

    monkeypatch.setattr(heatmap_service, "fetch_rss_headlines", fake_fetch)
    monkeypatch.setattr(heatmap_service, "discover_story_topics", fake_discover)
    monkeypatch.setattr(heatmap_service, "cluster_and_score_headlines", fake_score)

    asyncio.run(heatmap_service.collect_snapshot(settings))
    assert fetch_calls == [3]
    assert discovered_counts == [4]

    # Setting max_headlines_per_run: 0 removes the LIMIT so remaining unscored headlines are scored
    cfg_file.write_text(
        """
max_items_per_outlet: 5
max_headlines_per_run: 0
outlets:
  - id: bbc
    name: BBC News
    region: Europe
    rss_url: https://feeds.bbci.co.uk/news/world/rss.xml
""",
        encoding="utf-8",
    )
    asyncio.run(heatmap_service.collect_snapshot(settings))
    assert fetch_calls == [3, 5]
    assert discovered_counts == [4, 2]


def test_heatmap_http_gzip_cache_and_invalidation(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import app
    from app.routers import heatmap as heatmap_router

    db_path = tmp_path / "heatmap_http.db"
    init_db(db_path)
    cfg_file = tmp_path / "heatmap.yaml"
    cfg_file.write_text(
        """
history_max_topics: 8
outlets:
  - id: cnn
    name: CNN
    region: USA
    rss_url: https://cnn.com/rss
""",
        encoding="utf-8",
    )

    today = datetime.now(UTC).date().isoformat()
    with get_conn(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO heatmap_snapshots (collected_at, outlet_count, failed_outlets_json, headline_count, model) VALUES (?, 1, '[]', 1, 'm')",
            (datetime.now(UTC).isoformat(),),
        )
        snap_id = cur.lastrowid
        hcur = conn.execute(
            "INSERT INTO headlines (snapshot_id, region, outlet_id, outlet_name, title, url, published_at, published_day) VALUES (?, 'USA', 'cnn', 'CNN', 'Initial Story', 'https://cnn.com/1', ?, ?)",
            (snap_id, datetime.now(UTC).isoformat(), today),
        )
        conn.execute(
            "INSERT INTO topic_mentions (snapshot_id, headline_id, topic_slug, topic_label, region, outlet_id, outlet_name, sentiment, framing_note, published_day) VALUES (?, ?, 'initial-story', 'Initial Story', 'USA', 'cnn', 'CNN', 0.4, 'note', ?)",
            (snap_id, hcur.lastrowid, today),
        )

    monkeypatch.setattr(
        heatmap_router,
        "get_settings",
        lambda: Settings(db_path=str(db_path), heatmap_config_path=str(cfg_file)),
    )
    client = TestClient(app)

    r_mat1 = client.get(
        "/api/heatmap/matrix?timeframe_days=3",
        headers={"Accept-Encoding": "gzip"},
    )
    assert r_mat1.status_code == 200
    assert [t["topic_slug"] for t in r_mat1.json()["topics"]] == ["initial-story"]

    r_hist1 = client.get(
        "/api/heatmap/history?timeframe_days=30&window_days=3",
        headers={"Accept-Encoding": "gzip"},
    )
    assert r_hist1.status_code == 200
    assert [s["key"] for s in r_hist1.json()["topic_series"]] == ["initial-story"]

    # Insert another topic mention directly and confirm DB-versioned HTTP cache invalidates
    with get_conn(db_path) as conn:
        hcur2 = conn.execute(
            "INSERT INTO headlines (snapshot_id, region, outlet_id, outlet_name, title, url, published_at, published_day) VALUES (?, 'USA', 'cnn', 'CNN', 'Second Story', 'https://cnn.com/2', ?, ?)",
            (snap_id, datetime.now(UTC).isoformat(), today),
        )
        conn.execute(
            "INSERT INTO topic_mentions (snapshot_id, headline_id, topic_slug, topic_label, region, outlet_id, outlet_name, sentiment, framing_note, published_day) VALUES (?, ?, 'second-story', 'Second Story', 'USA', 'cnn', 'CNN', -0.5, 'note', ?)",
            (snap_id, hcur2.lastrowid, today),
        )

    r_mat2 = client.get(
        "/api/heatmap/matrix?timeframe_days=3",
        headers={"Accept-Encoding": "gzip"},
    )
    assert r_mat2.status_code == 200
    slugs = {t["topic_slug"] for t in r_mat2.json()["topics"]}
    assert slugs == {"initial-story", "second-story"}

    r_hist2 = client.get(
        "/api/heatmap/history?timeframe_days=30&window_days=3",
        headers={"Accept-Encoding": "gzip"},
    )
    assert r_hist2.status_code == 200
    assert {s["key"] for s in r_hist2.json()["topic_series"]} == {"initial-story", "second-story"}
