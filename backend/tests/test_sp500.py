from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from app.config import DEFAULT_SECTOR_ETFS, Settings, get_settings, load_sp500_config
from app.db import get_conn, init_db
from app.main import app
from app.services.sp500 import (
    compute_sp500_heatmap,
    compute_sp500_history,
    get_sp500_stock_detail,
    parse_constituents_csv,
    parse_wikipedia_constituents_html,
    upsert_constituents,
    upsert_sp500_bars,
)


def _make_settings(tmp_path: Path, **overrides: object) -> Settings:
    db_path = tmp_path / "nashboard.db"
    cfg_path = tmp_path / "sp500.yaml"
    if not cfg_path.exists():
        cfg_path.write_text(
            "refresh_hours: 4\n"
            "schedule_reference_time: 21:30\n"
            "schedule_timezone: UTC\n"
            "stream_max_years: 3\n"
            "history_max_tickers: 2\n"
            "metadata_refresh_hours: 24\n"
            "color_saturation_pct: 3.0\n",
            encoding="utf-8",
        )
    return Settings(
        db_path=str(db_path),
        sp500_config_path=str(cfg_path),
        admin_api_token=str(overrides.get("admin_api_token", "")),
    )


def _seed_sample_sp500(db_path: Path) -> None:
    init_db(db_path)
    upsert_constituents(
        db_path,
        [
            {
                "symbol": "POS",
                "display_symbol": "POS",
                "name": "Positive Corp",
                "sector": "Information Technology",
                "sub_industry": "Software",
            },
            {
                "symbol": "NEG",
                "display_symbol": "NEG",
                "name": "Negative Corp",
                "sector": "Energy",
                "sub_industry": "Oil & Gas",
            },
            {
                "symbol": "CHURN",
                "display_symbol": "CHURN",
                "name": "Churn Corp",
                "sector": "Financials",
                "sub_industry": "Banks",
            },
        ],
    )
    with get_conn(db_path) as conn:
        # Constant shares = 10.0 so mcap on each day = 10.0 * close_t
        conn.executemany(
            "UPDATE sp500_constituents SET market_cap = ?, shares_outstanding = ? WHERE symbol = ?",
            [
                (1000.0, 10.0, "POS"),
                (1000.0, 10.0, "NEG"),
                (1000.0, 10.0, "CHURN"),
            ],
        )

    # Prior day (2026-12-01) + 2 target days (2026-12-02, 2026-12-03)
    # POS:
    #   Dec 02: close 100 -> 105 (+5%), vol 1.0 => dollar=105, mcap=1050 => rel=+10.0%
    #   Dec 03: close 105 -> 107.1 (+2%), vol 0.2 => dollar=21.42, mcap=1071 => rel=+2.0%
    #   net_flow_pct = +12.0%, abs = 12.0%
    # NEG (pure negative days):
    #   Dec 02: close 100 -> 95 (-5%), vol 1.0 => dollar=95, mcap=950 => rel=-10.0%
    #   Dec 03: close 95 -> 90 (-5.263%), vol 0.5 => dollar=45, mcap=900 => rel=-5.0%
    #   net_flow_pct = -15.0%, abs = 15.0% (must rank #1!)
    # CHURN (divergent price vs flow):
    #   Dec 02: close 100 -> 106 (+6%), vol 0.2 => +2.0% flow
    #   Dec 03: close 106 -> 103 (-2.83%), vol 0.8 => -8.0% flow
    #   period_return = +3.0% (positive), net_flow_pct = -6.0% (negative) -> has_divergence=True
    bars = [
        ("POS", "2026-12-01", 100.0, 100.0, 100.0, 100.0, 1.0),
        ("POS", "2026-12-02", 100.0, 105.0, 100.0, 105.0, 1.0),
        ("POS", "2026-12-03", 105.0, 108.0, 105.0, 107.1, 0.2),
        ("NEG", "2026-12-01", 100.0, 100.0, 100.0, 100.0, 1.0),
        ("NEG", "2026-12-02", 100.0, 100.0, 95.0, 95.0, 1.0),
        ("NEG", "2026-12-03", 95.0, 95.0, 90.0, 90.0, 0.5),
        ("CHURN", "2026-12-01", 100.0, 100.0, 100.0, 100.0, 1.0),
        ("CHURN", "2026-12-02", 100.0, 106.0, 100.0, 106.0, 0.2),
        ("CHURN", "2026-12-03", 106.0, 106.0, 103.0, 103.0, 0.8),
    ]
    upsert_sp500_bars(db_path, bars)


def test_flow_math_negative_abs_ranking_and_divergence(tmp_path: Path):
    settings = _make_settings(tmp_path)
    _seed_sample_sp500(settings.resolved_db_path)

    res = compute_sp500_heatmap(settings, timeframe="3d")
    # 3 distinct dates exist; window takes last 3 days (or prior + 2 if 1d)
    # Test 1d first: exact single-day 10% example
    res_1d = compute_sp500_heatmap(settings, timeframe="1d")
    by_sym_1d = {s.symbol: s for s in res_1d.stocks}
    assert round(by_sym_1d["CHURN"].net_flow_pct, 3) == -8.0
    assert round(by_sym_1d["NEG"].net_flow_pct, 3) == -5.0
    assert round(by_sym_1d["POS"].net_flow_pct, 3) == 2.0
    assert res_1d.stocks[0].symbol == "CHURN"

    # Now add a baseline day before Dec 01 so 3d has a prior close for Dec 01,
    # or test 2-day sum directly via Dec 02 + Dec 03 by checking stocks when timeframe=3d
    # On Dec 01 (first day), prev_close == open == 100 so return=0% -> signed_flow=0%
    by_sym = {s.symbol: s for s in res.stocks}
    assert [s.symbol for s in res.stocks] == ["NEG", "POS", "CHURN"]
    assert res.stocks[0].rank == 1
    assert round(by_sym["NEG"].net_flow_pct, 3) == -15.0
    assert round(by_sym["NEG"].abs_flow_pct, 3) == 15.0
    assert by_sym["NEG"].up_days == 0
    assert by_sym["NEG"].down_days == 2

    assert round(by_sym["POS"].net_flow_pct, 3) == 12.0
    assert round(by_sym["POS"].abs_flow_pct, 3) == 12.0
    assert round(by_sym["POS"].period_return_pct, 2) == 7.1

    assert round(by_sym["CHURN"].net_flow_pct, 3) == -6.0
    assert round(by_sym["CHURN"].abs_flow_pct, 3) == 6.0
    assert round(by_sym["CHURN"].period_return_pct, 2) == 3.0
    assert by_sym["CHURN"].has_divergence is True


def test_streamgraph_history_thickness_and_disbelief_weighting(tmp_path: Path):
    settings = _make_settings(tmp_path)
    _seed_sample_sp500(settings.resolved_db_path)

    hist = compute_sp500_history(settings, timeframe="3d", window_days=2)
    # Config caps top tickers to history_max_tickers=2 -> NEG (#1) and POS (#2)
    assert [s.key for s in hist.ticker_series] == ["NEG", "POS"]
    assert len(hist.sector_series) == 3

    neg_pts = {p.day: p for p in hist.ticker_series[0].points}
    assert round(neg_pts["2026-12-02"].raw_rel_vol_pct, 3) == 10.0
    assert round(neg_pts["2026-12-03"].raw_rel_vol_pct, 3) == 5.0
    # 2d rolling MA thickness on Dec 03 = (10 + 5) / 2 = 7.5%
    assert round(neg_pts["2026-12-03"].ma_rel_vol_pct, 3) == 7.5
    # 2d rolling MA signed flow on Dec 03 = (-10 + -5) / 2 = -7.5%
    assert round(neg_pts["2026-12-03"].ma_signed_flow_pct, 3) == -7.5
    assert neg_pts["2026-12-03"].ma_return_pct < 0

    # Focusing CHURN explicitly verifies disbelief churn stays thick (positive ma_rel_vol_pct)
    hist_churn = compute_sp500_history(
        settings, timeframe="3d", window_days=2, tickers=["CHURN"]
    )
    churn_pts = {p.day: p for p in hist_churn.ticker_series[0].points}
    # Dec 02: 2% @ +6%, Dec 03: 8% @ -2.8302% => MA thickness = 5%, MA vol-weighted ret < 0
    assert round(churn_pts["2026-12-03"].ma_rel_vol_pct, 3) == 5.0
    assert churn_pts["2026-12-03"].ma_return_pct < 0

    # Independent history_timeframe decouples Streamgraph span from ranking window
    # and enforces stream_max_years=3 cap ("3y" when max requested)
    hist_1w = compute_sp500_history(
        settings, timeframe="1d", history_timeframe="max", window_days=1
    )
    assert hist_1w.timeframe == "1d"
    assert hist_1w.history_timeframe == "3y"
    assert hist_1w.ticker_series[0].key == "CHURN"
    assert len(hist_1w.days) == 3

    # stream_max_years=0 unlocks "all"
    cfg_path = Path(settings.sp500_config_path)
    cfg_path.write_text(
        "refresh_hours: 4\nstream_max_years: 0\nhistory_max_tickers: 2\n",
        encoding="utf-8",
    )
    hist_all = compute_sp500_history(
        settings, timeframe="1d", history_timeframe="max", window_days=1
    )
    assert hist_all.history_timeframe == "all"
    assert len(hist_all.sector_series) == 3
    neg_sec = next(s for s in hist_all.sector_series if s.key == "Energy")
    assert round(neg_sec.points[-1].ma_rel_vol_pct, 3) == 5.0


def test_production_db_migration_preserves_existing_tables(tmp_path: Path):
    db_path = tmp_path / "prod_copy.db"
    init_db(db_path)

    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO briefings (briefing_date, model, prompt_rendered, content_markdown, citations_json, created_at)
            VALUES ('2026-12-07', 'm', 'p', '# Briefing', '[]', '2026-12-07T06:00:00Z')
            """
        )
        cur = conn.execute(
            """
            INSERT INTO heatmap_snapshots (collected_at, outlet_count, failed_outlets_json, headline_count, model)
            VALUES ('2026-12-07T06:00:00Z', 1, '[]', 1, 'm')
            """
        )
        snap_id = cur.lastrowid
        hcur = conn.execute(
            """
            INSERT INTO headlines (snapshot_id, region, outlet_id, outlet_name, title, url, published_at, published_day)
            VALUES (?, 'USA', 'nyt', 'NYT', 'Headline', 'https://nyt.com/1', '2026-12-07T05:00:00Z', '2026-12-07')
            """,
            (snap_id,),
        )
        conn.execute(
            """
            INSERT INTO topic_mentions (snapshot_id, headline_id, topic_slug, topic_label, region, outlet_id, outlet_name, sentiment, framing_note, published_day)
            VALUES (?, ?, 'fed-rates', 'Fed Rates', 'USA', 'nyt', 'NYT', 0.25, 'note', '2026-12-07')
            """,
            (snap_id, hcur.lastrowid),
        )
        conn.execute(
            """
            INSERT INTO market_bars (symbol, interval, bar_date, open, high, low, close, volume)
            VALUES ('^GSPC', '1d', '2026-12-07', 6000.0, 6010.0, 5990.0, 6005.0, 1000000.0)
            """
        )
        conn.execute(
            """
            INSERT INTO vx_futures_bars (expiry_date, trade_date, contract_label, open, high, low, close, settle, volume, open_interest)
            VALUES ('2026-12-16', '2026-12-07', 'VX Z26', 15.0, 15.5, 14.8, 15.2, 15.2, 1000.0, 5000.0)
            """
        )

    # Re-run init_db and perform S&P 500 writes & reads
    settings = Settings(
        db_path=str(db_path),
        sp500_config_path=str(_make_settings(tmp_path).sp500_config_path),
    )
    _seed_sample_sp500(db_path)
    hm = compute_sp500_heatmap(settings, timeframe="3d")
    assert len(hm.stocks) == 3
    detail = get_sp500_stock_detail(settings, "POS", timeframe="3d")
    assert detail.stock.symbol == "POS"

    with get_conn(db_path) as conn:
        assert conn.execute("SELECT content_markdown FROM briefings").fetchone()[0] == "# Briefing"
        assert conn.execute("SELECT COUNT(*) FROM heatmap_snapshots").fetchone()[0] == 1
        assert conn.execute("SELECT title FROM headlines").fetchone()[0] == "Headline"
        assert conn.execute("SELECT topic_slug FROM topic_mentions").fetchone()[0] == "fed-rates"
        assert conn.execute("SELECT close FROM market_bars WHERE symbol = '^GSPC'").fetchone()[0] == 6005.0
        assert conn.execute("SELECT settle FROM vx_futures_bars").fetchone()[0] == 15.2


def test_config_and_constituent_parsers(tmp_path: Path):
    cfg_file = tmp_path / "sp500.yaml"
    # Unquoted 21:30 becomes YAML 1.1 sexagesimal int 1290
    cfg_file.write_text(
        "refresh_hours: 6\nschedule_reference_time: 21:30\nsteam.max.years: 5\nhistory_max_tickers: 15\n",
        encoding="utf-8",
    )
    settings = Settings(db_path=str(tmp_path / "d.db"), sp500_config_path=str(cfg_file))
    cfg = load_sp500_config(settings)
    assert cfg.refresh_hours == 6
    assert cfg.schedule_reference_time == "21:30"
    assert cfg.stream_max_years == 5
    assert cfg.history_max_tickers == 15

    csv_text = (
        "Symbol,Security,GICS Sector,GICS Sub-Industry\n"
        "BRK.B,Berkshire Hathaway,Financials,Multi-Sector Holdings\n"
        "AAPL,Apple Inc.,Information Technology,Technology Hardware\n"
    )
    parsed_csv = parse_constituents_csv(csv_text)
    assert [r["symbol"] for r in parsed_csv] == ["BRK-B", "AAPL"]
    assert parsed_csv[0]["display_symbol"] == "BRK.B"

    wiki_html = """
    <html><body>
      <table id="constituents">
        <tr><th>Symbol</th><th>Security</th><th>GICS Sector</th><th>GICS Sub-Industry</th></tr>
        <tr><td>BF.B</td><td>Brown-Forman</td><td>Consumer Staples</td><td>Distillers</td></tr>
      </table>
    </body></html>
    """
    parsed_wiki = parse_wikipedia_constituents_html(wiki_html)
    assert len(parsed_wiki) == 1
    assert parsed_wiki[0]["symbol"] == "BF-B"
    assert parsed_wiki[0]["display_symbol"] == "BF.B"


def test_router_security_and_endpoints(tmp_path: Path):
    settings = _make_settings(tmp_path, admin_api_token="secret-token")
    _seed_sample_sp500(settings.resolved_db_path)

    app.dependency_overrides[get_settings] = lambda: settings
    try:
        # Override module-level settings used inside router functions via monkeypatch-like env
        import app.routers.sp500 as sp500_router

        orig_get_settings = sp500_router.get_settings
        sp500_router.get_settings = lambda: settings
        try:
            client = TestClient(app)

            # Public sync must be locked down (403)
            resp_sync = client.post("/api/sp500/sync")
            assert resp_sync.status_code == 403

            # Unknown ticker must return 404
            resp_unknown = client.get("/api/sp500/stock/NOT_IN_SP500")
            assert resp_unknown.status_code == 404

            # Valid constituent returns daily bars
            resp_ok = client.get("/api/sp500/stock/NEG?timeframe=3d")
            assert resp_ok.status_code == 200
            body = resp_ok.json()
            assert body["stock"]["symbol"] == "NEG"
            assert len(body["bars"]) >= 2

            resp_hm = client.get("/api/sp500/heatmap?timeframe=3d")
            assert resp_hm.status_code == 200
            assert resp_hm.json()["stocks"][0]["symbol"] == "NEG"

            # Candlestick + Ichimoku stock history endpoint (whitelisted)
            resp_hist_bad = client.get("/api/sp500/stock/NOT_IN_SP500/history")
            assert resp_hist_bad.status_code == 404

            resp_hist_1d = client.get(
                "/api/sp500/stock/POS/history?period=1y&interval=1d&tenkan=2&kijun=2&senkou_b=2&displacement=1"
            )
            assert resp_hist_1d.status_code == 200
            h1d = resp_hist_1d.json()
            assert h1d["symbol"] == "POS"
            assert h1d["currency"] == "USD"
            assert len(h1d["bars"]) == 3
            assert len(h1d["ichimoku"]["tenkan_sen"]) >= 2
            assert h1d["up_bars"]["total_up_bars"] == 2

            resp_hist_1wk = client.get(
                "/api/sp500/stock/POS/history?period=1y&interval=1wk"
            )
            assert resp_hist_1wk.status_code == 200
            h1wk = resp_hist_1wk.json()
            assert h1wk["interval"] == "1wk"
            assert len(h1wk["bars"]) == 1
            assert h1wk["bars"][0]["close"] == 107.1

            # Sector ETF config mapping + heatmap/history etf_symbol enrichment
            resp_cfg = client.get("/api/sp500/config")
            assert resp_cfg.status_code == 200
            cfg_body = resp_cfg.json()
            assert len(cfg_body["sector_etfs"]) == 11
            assert cfg_body["sector_etfs"]["Information Technology"] == "XLK"

            sec_map = {s["sector"]: s for s in resp_hm.json()["sectors"]}
            assert sec_map["Information Technology"]["etf_symbol"] == "XLK"
            assert sec_map["Energy"]["etf_symbol"] == "XLE"

            resp_stream = client.get("/api/sp500/history?timeframe=3d&include_sectors=true")
            assert resp_stream.status_code == 200
            stream_sec = {s["sector"]: s for s in resp_stream.json()["sector_series"]}
            assert stream_sec["Information Technology"]["etf_symbol"] == "XLK"

            # Whitelisted Sector ETF history endpoint
            resp_sec_bad = client.get("/api/sp500/sector/NOT_A_SECTOR/history")
            assert resp_sec_bad.status_code == 404

            import app.services.sp500 as sp500_service

            async def _fake_get_incremental_bars(*_args, **_kwargs):
                return [
                    {
                        "time": "2026-12-01",
                        "open": 200.0,
                        "high": 202.0,
                        "low": 199.0,
                        "close": 201.0,
                        "volume": 1000000.0,
                    },
                    {
                        "time": "2026-12-02",
                        "open": 201.0,
                        "high": 206.0,
                        "low": 200.5,
                        "close": 205.0,
                        "volume": 1200000.0,
                    },
                    {
                        "time": "2026-12-03",
                        "open": 205.0,
                        "high": 209.0,
                        "low": 204.0,
                        "close": 208.0,
                        "volume": 1300000.0,
                    },
                ]

            orig_inc = sp500_service.get_incremental_bars
            sp500_service.get_incremental_bars = _fake_get_incremental_bars
            try:
                resp_sec_ok = client.get(
                    "/api/sp500/sector/Information%20Technology/history?period=1y&interval=1d&tenkan=2&kijun=2&senkou_b=2&displacement=1"
                )
                assert resp_sec_ok.status_code == 200
                sec_hist = resp_sec_ok.json()
                assert sec_hist["symbol"] == "XLK"
                assert sec_hist["region"] == "Information Technology"
                assert sec_hist["currency"] == "USD"
                assert len(sec_hist["bars"]) == 3
                assert len(sec_hist["ichimoku"]["tenkan_sen"]) >= 2
                assert sec_hist["up_bars"]["return_mode"] == "open_to_close"
                assert sec_hist["up_bars"]["total_up_bars"] == 3
            finally:
                sp500_service.get_incremental_bars = orig_inc
        finally:
            sp500_router.get_settings = orig_get_settings
    finally:
        app.dependency_overrides.clear()


def test_sector_etf_config_defaults_and_overrides(tmp_path: Path):
    settings = _make_settings(tmp_path)
    cfg_default = load_sp500_config(settings)
    assert cfg_default.sector_etfs == DEFAULT_SECTOR_ETFS
    assert len(cfg_default.sector_etfs) == 11

    Path(settings.sp500_config_path).write_text(
        "refresh_hours: 4\n"
        "sector_etfs:\n"
        "  information technology: xlk_custom\n",
        encoding="utf-8",
    )
    cfg_override = load_sp500_config(settings)
    assert cfg_override.sector_etfs["Information Technology"] == "XLK_CUSTOM"
    assert cfg_override.sector_etfs["Energy"] == "XLE"


def test_default_3d_timeframe_index_plan_and_cache_invalidation(tmp_path: Path):
    settings = _make_settings(tmp_path)
    _seed_sample_sp500(settings.resolved_db_path)

    # Default timeframe on compute_sp500_heatmap and router is 3d
    default_hm = compute_sp500_heatmap(settings)
    assert default_hm.timeframe == "3d"
    assert default_hm.trading_days == 3

    import app.routers.sp500 as sp500_router

    orig_get_settings = sp500_router.get_settings
    sp500_router.get_settings = lambda: settings
    try:
        client = TestClient(app)
        resp_default = client.get("/api/sp500/heatmap")
        assert resp_default.status_code == 200
        assert resp_default.json()["timeframe"] == "3d"
    finally:
        sp500_router.get_settings = orig_get_settings

    # Verify _load_constituents_and_bars uses date-indexed SEARCH, not full PK scan
    with get_conn(settings.resolved_db_path) as conn:
        plan_rows = conn.execute(
            """
            EXPLAIN QUERY PLAN
            SELECT symbol, bar_date, open, high, low, close, volume
            FROM sp500_daily_bars
            WHERE bar_date >= ?
            ORDER BY bar_date ASC
            """,
            ("2026-12-01",),
        ).fetchall()
    plan_text = " ".join(str(r[-1]) for r in plan_rows)
    assert "idx_sp500_daily_bars_date" in plan_text
    assert "sqlite_autoindex_sp500_daily_bars_1" not in plan_text

    # Cache hit + invalidation on upsert_sp500_bars & YAML config change
    hist1 = compute_sp500_history(settings, timeframe="3d", window_days=2)
    hist2 = compute_sp500_history(settings, timeframe="3d", window_days=2)
    assert hist1.days == hist2.days
    assert hist1.ticker_series == hist2.ticker_series

    # Upserting a new bar day must invalidate caches immediately
    upsert_sp500_bars(
        settings.resolved_db_path,
        [("POS", "2026-12-04", 107.1, 112.0, 107.0, 110.0, 2.0)],
    )
    updated_hm = compute_sp500_heatmap(settings)
    assert updated_hm.end_date == "2026-12-04"
    updated_detail = get_sp500_stock_detail(settings, "POS")
    assert updated_detail.timeframe == "3d"
    assert updated_detail.bars[0].day == "2026-12-04"
    assert updated_detail.stock.rank == next(
        s.rank for s in updated_hm.stocks if s.symbol == "POS"
    )

    # Config color_saturation_pct change must reflect immediately without stale cache
    Path(settings.sp500_config_path).write_text(
        "refresh_hours: 4\ncolor_saturation_pct: 6.0\nhistory_max_tickers: 2\n",
        encoding="utf-8",
    )
    updated_hist = compute_sp500_history(settings, timeframe="3d", window_days=2)
    assert updated_hist.color_saturation_pct == 6.0
    assert updated_hist.days[-1] == "2026-12-04"


def test_sp500_history_include_tickers_false_and_gzip_payload(tmp_path: Path):
    settings = _make_settings(tmp_path)
    _seed_sample_sp500(settings.resolved_db_path)

    import app.routers.sp500 as sp500_router

    orig_get_settings = sp500_router.get_settings
    sp500_router.get_settings = lambda: settings
    try:
        client = TestClient(app)

        resp_sec = client.get(
            "/api/sp500/history?timeframe=3d&include_sectors=true&include_tickers=false",
            headers={"Accept-Encoding": "gzip"},
        )
        assert resp_sec.status_code == 200
        body = resp_sec.json()
        assert body["ticker_series"] == []
        assert len(body["sector_series"]) == 3

        resp_hm = client.get(
            "/api/sp500/heatmap?timeframe=3d",
            headers={"Accept-Encoding": "gzip"},
        )
        assert resp_hm.status_code == 200
        assert len(resp_hm.json()["stocks"]) == 3
    finally:
        sp500_router.get_settings = orig_get_settings


def test_warm_caches_chunked_upsert_and_sync_state(tmp_path: Path):
    from app.services.sp500 import (
        _SP500_HTTP_CACHE,
        _write_sync_state,
        clear_sp500_caches,
        get_sp500_sync_status,
        warm_sp500_caches,
    )

    settings = _make_settings(tmp_path)
    _seed_sample_sp500(settings.resolved_db_path)

    # Chunked upsert (chunk_size=2 across 3 bars) + _write_sync_state indexed count
    upsert_sp500_bars(
        settings.resolved_db_path,
        [
            ("POS", "2026-12-04", 107.1, 109.0, 107.0, 108.5, 0.5),
            ("NEG", "2026-12-04", 90.0, 91.0, 88.0, 89.0, 0.4),
            ("CHURN", "2026-12-04", 103.0, 104.0, 102.0, 103.5, 0.3),
        ],
        chunk_size=2,
    )
    _write_sync_state(settings.resolved_db_path, bars_synced_at=123456.0, clear_error=True)
    status = get_sp500_sync_status(settings.resolved_db_path)
    assert status.synced_symbol_count == 3
    assert status.total_symbol_count == 3
    assert status.latest_bar_date == "2026-12-04"

    clear_sp500_caches()
    warm_sp500_caches(settings)
    assert len(_SP500_HTTP_CACHE._items) == 3


def test_sp500_chart_1mo_and_3y_periods_with_ichimoku_warmup(tmp_path: Path):
    import app.routers.sp500 as sp500_router
    import app.services.sp500 as sp500_service
    from app.services.market_store import PERIOD_DAYS, compute_period_start_date

    settings = _make_settings(tmp_path)
    db_path = settings.resolved_db_path
    init_db(db_path)
    upsert_constituents(
        db_path,
        [
            {
                "symbol": "POS",
                "display_symbol": "POS",
                "name": "Positive Corp",
                "sector": "Information Technology",
                "sub_industry": "Software",
            }
        ],
    )

    today = date.today()
    bdays = pd.bdate_range(end=today, periods=1100)
    raw_series: list[dict] = []
    db_rows: list[tuple[str, str, float, float, float, float, float]] = []
    price = 100.0
    for i, dt in enumerate(bdays):
        day_str = dt.strftime("%Y-%m-%d")
        step = 0.5 if i % 2 == 0 else -0.2
        o = round(price, 2)
        c = round(price + step, 2)
        h = round(max(o, c) + 0.5, 2)
        low_p = round(min(o, c) - 0.5, 2)
        vol = 1_000_000.0 + i * 100
        db_rows.append(("POS", day_str, o, h, low_p, c, vol))
        raw_series.append(
            {"time": day_str, "open": o, "high": h, "low": low_p, "close": c, "volume": vol}
        )
        price = c

    upsert_sp500_bars(db_path, db_rows)

    async def _fake_get_incremental_bars(
        _db_path,
        symbol: str,
        period: str = "1y",
        interval: str = "1d",
        ttl_seconds: int = 900,
        extra_warmup_days: int = 0,
    ):
        assert symbol == "XLK"
        _, needed_start = compute_period_start_date(
            period, extra_warmup_days=extra_warmup_days, today=today
        )
        if needed_start is None:
            return list(raw_series)
        return [b for b in raw_series if b["time"] >= needed_start]

    orig_get_settings = sp500_router.get_settings
    orig_inc = sp500_service.get_incremental_bars
    sp500_router.get_settings = lambda: settings
    sp500_service.get_incremental_bars = _fake_get_incremental_bars
    try:
        client = TestClient(app)

        for url in (
            "/api/sp500/stock/POS/history?period=1mo&interval=1d",
            "/api/sp500/sector/Information%20Technology/history?period=1mo&interval=1d",
        ):
            resp_1mo = client.get(url)
            assert resp_1mo.status_code == 200
            body_1mo = resp_1mo.json()
            assert body_1mo["period"] == "1mo"
            bars_1mo = body_1mo["bars"]
            assert len(bars_1mo) >= 15
            cutoff_1mo = (today - timedelta(days=PERIOD_DAYS["1mo"] or 32)).isoformat()
            assert bars_1mo[0]["time"] >= cutoff_1mo
            # First displayed bar retains true close-to-close return from warmup bar
            assert bars_1mo[0]["close_to_close_pct"] is not None

            ichi = body_1mo["ichimoku"]
            assert len(ichi["tenkan_sen"]) > 0
            assert len(ichi["kijun_sen"]) > 0
            assert len(ichi["senkou_a"]) > 0
            assert len(ichi["senkou_b_line"]) > 0
            assert len(ichi["cloud"]) > 0
            for series_name in ("tenkan_sen", "kijun_sen", "chikou_span", "senkou_a", "senkou_b_line", "cloud"):
                assert all(pt["time"] >= bars_1mo[0]["time"] for pt in ichi[series_name])

        # "1m" alias normalizes to "1mo"
        resp_1m = client.get("/api/sp500/stock/POS/history?period=1m&interval=1d")
        assert resp_1m.status_code == 200
        assert resp_1m.json()["period"] == "1mo"

        # "3y" period includes ~2.5y ago and excludes ~4y ago
        mid_2_5y = (today - timedelta(days=900)).isoformat()
        old_4y = (today - timedelta(days=1460)).isoformat()
        for url in (
            "/api/sp500/stock/POS/history?period=3y&interval=1d",
            "/api/sp500/sector/Information%20Technology/history?period=3y&interval=1d",
        ):
            resp_3y = client.get(url)
            assert resp_3y.status_code == 200
            body_3y = resp_3y.json()
            assert body_3y["period"] == "3y"
            bars_3y = body_3y["bars"]
            assert bars_3y[0]["time"] <= mid_2_5y
            assert bars_3y[0]["time"] > old_4y
    finally:
        sp500_router.get_settings = orig_get_settings
        sp500_service.get_incremental_bars = orig_inc
