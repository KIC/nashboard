import asyncio
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from app.db import get_conn, init_db
from app.main import app
from app.services import market_store
from app.services.indices import compute_ichimoku, compute_up_bars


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

    # Open-to-close mode also catches bar 40 cleanly
    _, stats_o2c = compute_up_bars(bars, percentile=90.0, return_mode="open_to_close")
    assert stats_o2c.flagged_bars[0].time == bars[40]["time"]
    assert stats_o2c.flagged_count >= stats_c2c.flagged_count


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
