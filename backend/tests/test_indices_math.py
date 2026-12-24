import asyncio
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from app.config import Settings, load_ratios_config
from app.db import get_conn, init_db
from app.main import app
from app.services import market_store
from app.services.indices import compute_ichimoku, compute_ratio_bars, compute_up_bars


def _make_bars(count: int = 70) -> list[dict]:
    dates = pd.bdate_range(start="2026-01-01", periods=count)
    bars: list[dict] = []
    price = 100.0
    for i, dt in enumerate(dates):
        # Create steady uptrend with one sharp spike on bar 40
        step = 10.0 if i == 40 else (1.0 if i % 3 != 0 else -0.5)
        open_p = price
        close_p = price + step
        high_p = max(open_p, close_p) + 1.0
        low_p = min(open_p, close_p) - 1.0
        bars.append(
            {
                "time": dt.strftime("%Y-%m-%d"),
                "open": round(open_p, 2),
                "high": round(high_p, 2),
                "low": round(low_p, 2),
                "close": round(close_p, 2),
                "volume": 1_000_000.0 + i * 1000,
            }
        )
        price = close_p
    return bars


def test_compute_up_bars_percentile_modes():
    bars = _make_bars(60)
    candle_bars, stats_c2c = compute_up_bars(bars, percentile=95.0, return_mode="close_to_close")

    assert len(candle_bars) == 60
    assert stats_c2c.total_up_bars > 0
    assert stats_c2c.flagged_count >= 1
    assert stats_c2c.threshold_pct is not None
    # The +10.0 spike on bar index 40 must be the top flagged up bar
    assert stats_c2c.flagged_bars[0].time == bars[40]["time"]

    # Open-to-close mode also catches bar 40 cleanly and is the default
    _, stats_o2c = compute_up_bars(bars, percentile=90.0, return_mode="open_to_close")
    assert stats_o2c.flagged_bars[0].time == bars[40]["time"]
    assert stats_o2c.flagged_count >= stats_c2c.flagged_count

    _, stats_default = compute_up_bars(bars)
    assert stats_default.return_mode == "open_to_close"


def test_compute_ichimoku_displacements_and_cloud():
    bars = _make_bars(70)
    ichi = compute_ichimoku(
        bars, tenkan=9, kijun=26, senkou_b=52, displacement=26, interval="1d"
    )

    # Tenkan starts at index 8 (9th bar), Kijun at index 25 (26th bar)
    assert len(ichi.tenkan_sen) == 70 - 8
    assert len(ichi.kijun_sen) == 70 - 25

    # Chikou shifts close backward by 26 bars -> 70 - 26 = 44 points
    assert len(ichi.chikou_span) == 70 - 26
    assert ichi.chikou_span[0].time == bars[0]["time"]
    assert ichi.chikou_span[0].value == bars[26]["close"]

    # Senkou Span A & B project 26 periods beyond last bar
    assert ichi.senkou_a[-1].time > bars[-1]["time"]
    assert ichi.senkou_b_line[-1].time > bars[-1]["time"]

    # Cloud aligns Span A and Span B where both exist
    assert len(ichi.cloud) > 0
    assert ichi.cloud[-1].time == ichi.senkou_b_line[-1].time


def test_unknown_index_symbol_returns_404():
    client = TestClient(app)
    resp = client.get("/api/indices/RANDOM_FAKE_TICKER/history")
    assert resp.status_code == 404


def test_incremental_market_bars_only_pulls_delta_after_restart(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "test_market.db"
    init_db(db_path)

    all_bars = _make_bars(40)
    calls: list[dict] = []

    def fake_download(symbol: str, interval: str, *, period=None, start=None, end=None):
        calls.append({"symbol": symbol, "interval": interval, "period": period, "start": start, "end": end})
        if period is not None:
            return all_bars[:38]
        if start is not None:
            return [b for b in all_bars if b["time"] >= start]
        return []

    monkeypatch.setattr(market_store, "_download_yf_bars_sync", fake_download)

    # First run seeds SQLite with initial bars
    first = asyncio.run(
        market_store.get_incremental_bars(db_path, "^GSPC", period="5y", interval="1d", ttl_seconds=900)
    )
    assert len(first) == 38
    assert len(calls) == 1
    assert calls[0]["period"] == "5y"
    assert calls[0]["start"] is None

    # Simulate container restart where TTL has expired
    with get_conn(db_path) as conn:
        conn.execute("UPDATE market_sync_state SET last_synced_at = 0 WHERE symbol = '^GSPC'")

    second = asyncio.run(
        market_store.get_incremental_bars(db_path, "^GSPC", period="5y", interval="1d", ttl_seconds=900)
    )
    assert len(second) == 40
    assert len(calls) == 2
    assert calls[1]["period"] is None
    assert calls[1]["start"] is not None
    # Delta start must be near the latest previously stored date (within ~7d), NOT full 5y
    assert calls[1]["start"] > all_bars[20]["time"]


def test_needs_recent_delta_sync_weekend_and_trading_days():
    sat_noon = datetime(2026, 12, 5, 12, 0, tzinfo=UTC).timestamp()
    sun_noon = datetime(2026, 12, 6, 12, 0, tzinfo=UTC).timestamp()
    mon_noon = datetime(2026, 12, 7, 12, 0, tzinfo=UTC).timestamp()

    # Friday's bar already synced on Saturday -> skip on Sunday even after TTL expires
    assert (
        market_store.needs_recent_delta_sync(
            "2026-12-04",
            sat_noon,
            ttl_seconds=900,
            today=date(2026, 12, 6),
            now=sun_noon,
        )
        is False
    )

    # Missing Friday's bar -> must sync even on Sunday
    assert (
        market_store.needs_recent_delta_sync(
            "2026-12-03",
            sat_noon,
            ttl_seconds=900,
            today=date(2026, 12, 6),
            now=sun_noon,
        )
        is True
    )

    # New trading day (Monday) -> must sync after TTL
    assert (
        market_store.needs_recent_delta_sync(
            "2026-12-04",
            sat_noon,
            ttl_seconds=900,
            today=date(2026, 12, 7),
            now=mon_noon,
        )
        is True
    )


def test_incremental_market_bars_heals_multiweek_downtime(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "test_downtime.db"
    init_db(db_path)

    all_bars = _make_bars(45)
    calls: list[dict] = []

    def fake_download(symbol: str, interval: str, *, period=None, start=None, end=None):
        calls.append({"symbol": symbol, "interval": interval, "period": period, "start": start, "end": end})
        if period is not None:
            return all_bars[:20]
        if start is not None:
            return [b for b in all_bars if b["time"] >= start]
        return []

    monkeypatch.setattr(market_store, "_download_yf_bars_sync", fake_download)

    first = asyncio.run(
        market_store.get_incremental_bars(db_path, "^GSPC", period="5y", interval="1d", ttl_seconds=900)
    )
    assert len(first) == 20
    last_before_downtime = all_bars[19]["time"]

    # Simulate multi-week downtime and expired TTL
    with get_conn(db_path) as conn:
        conn.execute("UPDATE market_sync_state SET last_synced_at = 0 WHERE symbol = '^GSPC'")

    recovered = asyncio.run(
        market_store.get_incremental_bars(db_path, "^GSPC", period="5y", interval="1d", ttl_seconds=900)
    )
    assert len(recovered) == 45
    assert [b["time"] for b in recovered] == [b["time"] for b in all_bars]
    assert len(calls) == 2
    assert calls[1]["period"] is None
    expected_delta_start = (date.fromisoformat(last_before_downtime) - timedelta(days=4)).isoformat()
    assert calls[1]["start"] == expected_delta_start


def test_load_ratios_config_formats_and_live_reload(tmp_path: Path):
    cfg_path = tmp_path / "ratios.yaml"
    settings = Settings(ratios_config_path=str(cfg_path))

    # Missing file falls back to the 4 default ratios
    missing_cfg = load_ratios_config(settings)
    assert [r.expression for r in missing_cfg.ratios] == [
        "GDX/GLD",
        "SPY/GLD",
        "LBR=F/GLD",
        "GLD/SLV",
    ]

    # Supports all 3 entry formats + ID generation + collision deduplication
    cfg_path.write_text(
        """
ratios:
  - name: Gold Miners / Gold
    numerator: GDX
    denominator: GLD
    description: Miners vs Gold ETF
  - expression: LBR=F/GLD
    name: Lumber / Gold
  - GDX/GLD
  - SPY/GLD
""",
        encoding="utf-8",
    )
    loaded = load_ratios_config(settings)
    assert len(loaded.ratios) == 4
    assert loaded.ratios[0].id == "gdx__gld"
    assert loaded.ratios[0].description == "Miners vs Gold ETF"
    assert loaded.ratios[1].id == "lbr-f__gld"
    assert loaded.ratios[1].numerator == "LBR=F"
    assert loaded.ratios[2].id == "gdx__gld-2"
    assert loaded.ratios[2].name == "GDX/GLD"
    assert loaded.ratios[3].id == "spy__gld"

    # Immediate live reload when file changes on disk (including empty list)
    cfg_path.write_text("ratios: []\n", encoding="utf-8")
    reloaded = load_ratios_config(settings)
    assert reloaded.ratios == []


def test_compute_ratio_bars_daily_and_weekly_alignment():
    num_bars = [
        {"time": "2026-01-05", "open": 40.0, "high": 45.0, "low": 38.0, "close": 44.0, "volume": 100.0},
        {"time": "2026-01-06", "open": 44.0, "high": 46.0, "low": 42.0, "close": 43.0, "volume": 100.0},
        {"time": "2026-01-07", "open": 0.0, "high": 46.0, "low": 42.0, "close": 43.0, "volume": 100.0},
        {"time": "2026-01-08", "open": 45.0, "high": 48.0, "low": 44.0, "close": 47.0, "volume": 100.0},
    ]
    den_bars = [
        {"time": "2026-01-05", "open": 200.0, "high": 220.0, "low": 190.0, "close": 210.0, "volume": 500.0},
        # 2026-01-06 missing in denominator -> dropped by inner join
        {"time": "2026-01-07", "open": 200.0, "high": 205.0, "low": 195.0, "close": 200.0, "volume": 500.0},
        {"time": "2026-01-08", "open": 200.0, "high": 205.0, "low": 195.0, "close": 200.0, "volume": 500.0},
    ]

    daily = compute_ratio_bars(num_bars, den_bars, interval="1d")
    assert [b["time"] for b in daily] == ["2026-01-05", "2026-01-08"]
    first = daily[0]
    assert first["open"] == round(40.0 / 200.0, 6)
    assert first["close"] == round(44.0 / 210.0, 6)
    assert first["high"] == round(max(40.0 / 200.0, 44.0 / 210.0, 45.0 / 220.0), 6)
    assert first["low"] == round(min(40.0 / 200.0, 44.0 / 210.0, 38.0 / 190.0), 6)
    assert first["low"] <= min(first["open"], first["close"])
    assert first["high"] >= max(first["open"], first["close"])
    assert first["volume"] == 0.0

    # Weekly alignment: Sunday futures week-open aligns with Monday ETF week-open
    weekly_num = [
        {"time": "2026-01-04", "open": 500.0, "high": 520.0, "low": 490.0, "close": 510.0, "volume": 10.0},
    ]
    weekly_den = [
        {"time": "2026-01-05", "open": 250.0, "high": 255.0, "low": 245.0, "close": 250.0, "volume": 20.0},
    ]
    weekly = compute_ratio_bars(weekly_num, weekly_den, interval="1wk")
    assert len(weekly) == 1
    assert weekly[0]["time"] == "2026-01-05"
    assert weekly[0]["open"] == 2.0


def test_ratio_api_list_history_and_404_whitelist(tmp_path: Path, monkeypatch):
    from app.routers import indices as indices_router

    db_path = tmp_path / "test_ratios.db"
    init_db(db_path)
    cfg_path = tmp_path / "ratios.yaml"
    cfg_path.write_text(
        """
ratios:
  - name: Gold Miners / Gold
    numerator: GDX
    denominator: GLD
    description: Miners vs Gold ETF
""",
        encoding="utf-8",
    )

    test_settings = Settings(
        db_path=str(db_path),
        ratios_config_path=str(cfg_path),
        index_cache_ttl_seconds=900,
    )
    monkeypatch.setattr(indices_router, "get_settings", lambda: test_settings)

    gdx_bars = [
        {
            "time": b["time"],
            "open": round(b["open"] * 0.35, 4),
            "high": round(b["high"] * 0.36, 4),
            "low": round(b["low"] * 0.34, 4),
            "close": round(b["close"] * 0.35, 4),
            "volume": b["volume"],
        }
        for b in _make_bars(70)
    ]
    gld_bars = [
        {
            "time": b["time"],
            "open": round(b["open"] * 2.0, 4),
            "high": round(b["high"] * 2.02, 4),
            "low": round(b["low"] * 1.98, 4),
            "close": round(b["close"] * 2.0, 4),
            "volume": b["volume"],
        }
        for b in _make_bars(70)
    ]

    def fake_download(symbol: str, interval: str, *, period=None, start=None, end=None):
        if symbol == "GDX":
            return gdx_bars
        if symbol == "GLD":
            return gld_bars
        return []

    monkeypatch.setattr(market_store, "_download_yf_bars_sync", fake_download)

    client = TestClient(app)

    list_resp = client.get("/api/indices/ratios")
    assert list_resp.status_code == 200
    items = list_resp.json()
    assert len(items) == 1
    assert items[0]["id"] == "gdx__gld"
    assert items[0]["expression"] == "GDX/GLD"
    assert items[0]["last_close"] is not None
    assert items[0]["last_close"] < 1.0

    hist_resp = client.get("/api/indices/ratios/gdx__gld/history?period=1y&interval=1d")
    assert hist_resp.status_code == 200
    payload = hist_resp.json()
    assert payload["symbol"] == "GDX/GLD"
    assert payload["name"] == "Gold Miners / Gold"
    assert payload["currency"] == "Ratio"
    assert len(payload["bars"]) == 70
    assert len(payload["ichimoku"]["cloud"]) > 0
    assert payload["up_bars"]["total_up_bars"] >= 0

    missing_resp = client.get("/api/indices/ratios/not_configured/history")
    assert missing_resp.status_code == 404


def test_ratios_reuse_incremental_market_store_and_deduplicate_shared_symbols(
    tmp_path: Path, monkeypatch
):
    from app.config import RatioItem
    from app.services.indices import get_ratio_history, list_ratio_quotes

    db_path = tmp_path / "test_ratio_reuse.db"
    init_db(db_path)
    cfg_path = tmp_path / "ratios.yaml"
    cfg_path.write_text(
        """
ratios:
  - GDX/GLD
  - SPY/GLD
""",
        encoding="utf-8",
    )
    settings = Settings(
        db_path=str(db_path),
        ratios_config_path=str(cfg_path),
        index_cache_ttl_seconds=900,
    )

    all_bars = _make_bars(50)
    calls: list[dict] = []

    def fake_download(symbol: str, interval: str, *, period=None, start=None, end=None):
        calls.append({"symbol": symbol, "interval": interval, "period": period, "start": start, "end": end})
        base = all_bars[:48] if period is not None else [b for b in all_bars if start is None or b["time"] >= start]
        mult = {"GDX": 0.35, "GLD": 2.0, "SPY": 5.0}.get(symbol, 1.0)
        return [
            {
                "time": b["time"],
                "open": round(b["open"] * mult, 4),
                "high": round(b["high"] * mult, 4),
                "low": round(b["low"] * mult, 4),
                "close": round(b["close"] * mult, 4),
                "volume": b["volume"],
            }
            for b in base
        ]

    monkeypatch.setattr(market_store, "_download_yf_bars_sync", fake_download)

    # Pre-seed SPY via get_incremental_bars (simulating Volatility already syncing SPY)
    asyncio.run(
        market_store.get_incremental_bars(db_path, "SPY", period="5y", interval="1d", ttl_seconds=900)
    )
    assert [c["symbol"] for c in calls] == ["SPY"]
    calls.clear()

    # list_ratio_quotes deduplicates GLD across GDX/GLD & SPY/GLD and skips fresh SPY
    quotes = asyncio.run(list_ratio_quotes(settings))
    assert len(quotes) == 2
    assert sorted(c["symbol"] for c in calls) == ["GDX", "GLD"]
    assert all(q.last_close is not None for q in quotes)

    # Seed full history for GDX and GLD, then simulate TTL expiration -> only delta fetched
    calls.clear()
    ratio = RatioItem(id="gdx__gld", name="GDX/GLD", numerator="GDX", denominator="GLD")
    hist_initial = asyncio.run(get_ratio_history(settings, ratio, period="5y", interval="1d"))
    assert len(hist_initial.bars) >= 48
    # Note: quote sync already seeded recent bars; verify market_bars stores both symbols
    with get_conn(db_path) as conn:
        syms = {
            r["symbol"]
            for r in conn.execute("SELECT DISTINCT symbol FROM market_bars").fetchall()
        }
        assert {"GDX", "GLD", "SPY"}.issubset(syms)
        conn.execute("UPDATE market_sync_state SET last_synced_at = 0 WHERE symbol IN ('GDX', 'GLD')")

    calls.clear()
    hist_delta = asyncio.run(get_ratio_history(settings, ratio, period="5y", interval="1d"))
    assert len(hist_delta.bars) == 50
    assert len(calls) == 2
    assert {c["symbol"] for c in calls} == {"GDX", "GLD"}
    assert all(c["period"] is None and c["start"] is not None for c in calls)
    assert all(c["start"] > all_bars[30]["time"] for c in calls)
