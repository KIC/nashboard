import asyncio
from datetime import date, timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.config import Settings
from app.db import get_conn, init_db
from app.main import app
from app.models import VolatilityOverviewResponse, VolatilitySummary
from app.routers import volatility as volatility_router
from app.services import volatility as volatility_service
from app.services.market_store import last_expected_trading_day, normalize_period
from app.services.volatility import (
    VX_HISTORY_START_DATE,
    build_continuous_term_structure,
    compute_spy_vix_correlation,
    compute_vvix_series,
    get_volatility_overview,
    parse_vx_csv,
    sync_cboe_vx_futures,
    vx_expiry_candidates,
)


def test_vx_expiry_candidates_known_dates():
    # Dec 2026: Jan 2027 3rd Friday is Jan 15; minus 30 days = Dec 16, 2026
    dec_cands = vx_expiry_candidates(2026, 12)
    assert dec_cands[0] == date(2026, 12, 16)

    # May 2026: Jun 2026 3rd Friday is Jun 19 (Juneteenth holiday -> Tuesday shift)
    may_cands = vx_expiry_candidates(2026, 5)
    assert date(2026, 5, 19) in may_cands


def test_compute_spy_vix_correlation_matches_numpy():
    dates = pd.bdate_range(start="2026-01-01", periods=35)
    spy_bars = []
    vix_bars = []
    spy_p = 500.0
    vix_p = 20.0
    for i, dt in enumerate(dates):
        r = 0.01 * np.sin(i * 0.7) + 0.002
        spy_p = spy_p * (1.0 + r)
        # Inverse noisy relationship between SPY return and VIX change
        dv = -150.0 * r + (0.2 if i % 2 == 0 else -0.15)
        vix_p = max(10.0, vix_p + dv)
        day = dt.strftime("%Y-%m-%d")
        spy_bars.append({"time": day, "open": spy_p, "high": spy_p, "low": spy_p, "close": spy_p, "volume": 100})
        vix_bars.append({"time": day, "open": vix_p, "high": vix_p, "low": vix_p, "close": vix_p, "volume": 0})

    points = compute_spy_vix_correlation(spy_bars, vix_bars, window=10)
    assert len(points) == 35
    # First 10 rows lack 10 full daily return pairs
    assert points[0].rolling_corr is None
    assert points[9].rolling_corr is None
    assert points[10].rolling_corr is not None

    # Compare final point against direct numpy.corrcoef over last 10 pairs
    xs = [p.spy_return_pct for p in points[-10:]]
    ys = [p.vix_change for p in points[-10:]]
    expected_r = round(float(np.corrcoef(xs, ys)[0, 1]), 4)
    assert abs((points[-1].rolling_corr or 0.0) - expected_r) < 1e-4
    assert points[-1].rolling_corr < -0.5

    # Zero-variance guard must return None instead of NaN
    flat_spy = [{"time": dt.strftime("%Y-%m-%d"), "close": 100.0} for dt in dates[:15]]
    flat_vix = [{"time": dt.strftime("%Y-%m-%d"), "close": 20.0} for dt in dates[:15]]
    flat_pts = compute_spy_vix_correlation(flat_spy, flat_vix, window=5)
    assert all(p.rolling_corr is None for p in flat_pts)


def test_parse_vx_csv_and_build_term_structure():
    csv_m1 = (
        "Trade Date,Futures,Open,High,Low,Close,Settle,Change,Total Volume,EFP,Open Interest\n"
        "2026-12-03,Z (Dec 2026),19.0,20.8,18.7,19.0,19.00,0.1,1000,0,5000\n"
        "2026-12-04,Z (Dec 2026),19.1,21.0,18.9,22.0,22.00,3.0,1200,0,5100\n"
    )
    csv_m2 = (
        "Trade Date,Futures,Open,High,Low,Close,Settle,Change,Total Volume,EFP,Open Interest\n"
        "2026-12-03,F (Jan 2027),20.0,21.0,19.8,20.0,20.50,0.1,900,0,4000\n"
        "2026-12-04,F (Jan 2027),20.1,21.2,19.9,20.8,21.00,0.5,950,0,4100\n"
    )
    rows = parse_vx_csv(csv_m1, "2026-12-16") + parse_vx_csv(csv_m2, "2027-01-20")
    # Also include an expired contract on 2026-12-04 to confirm roll filtering (expiry_date > trade_date)
    rows.append(
        {
            "expiry_date": "2026-12-04",
            "trade_date": "2026-12-04",
            "contract_label": "Expired",
            "settle": 15.0,
            "volume": 0.0,
            "open_interest": 0.0,
        }
    )

    history, curve, latest = build_continuous_term_structure(
        rows,
        vix_by_date={"2026-12-03": 18.0, "2026-12-04": 23.0},
        vix3m_by_date={"2026-12-03": 20.0, "2026-12-04": 22.0},
        display_start="2026-12-03",
    )

    assert len(history) == 2
    # 2026-12-03 is contango: 20.50 - 19.00 = +1.50
    assert history[0].contango_pts == 1.5
    assert history[0].contango_pct is not None and history[0].contango_pct > 0
    # 2026-12-04 is backwardation: 21.00 - 22.00 = -1.00
    assert history[1].vx1_label == "Dec 2026"
    assert history[1].contango_pts == -1.0
    assert history[1].contango_pct is not None and history[1].contango_pct < 0

    assert latest["vx1_label"] == "Dec 2026"
    assert [c.label for c in curve] == ["Spot VIX", "Dec 2026", "Jan 2027"]
    assert curve[0].is_spot is True


def test_volatility_overview_endpoint(monkeypatch):
    async def fake_overview(settings, period: str = "1y", window: int = 20):
        return VolatilityOverviewResponse(
            period=period,
            window=window,
            display_start_date="2026-01-01",
            latest_date="2026-12-04",
            summary=VolatilitySummary(
                spy_close=728.08,
                vix_close=21.67,
                current_correlation=-0.81,
                vx1_settle=20.69,
                vx2_settle=21.21,
                vx1_label="Dec 2026",
                vx2_label="Jan 2027",
                contango_pts=0.52,
                contango_pct=2.51,
                regime="contango",
                futures_source="cboe_vx",
            ),
            daily_series=[],
            term_structure_history=[],
            current_curve=[],
        )

    monkeypatch.setattr(volatility_router, "get_volatility_overview", fake_overview)
    client = TestClient(app)
    resp = client.get("/api/volatility/overview?period=1y&window=30")
    assert resp.status_code == 200
    body = resp.json()
    assert body["period"] == "1y"
    assert body["window"] == 30
    assert body["summary"]["regime"] == "contango"
    # Validation bounds on window
    bad = client.get("/api/volatility/overview?window=2")
    assert bad.status_code == 422


def test_volatility_supports_all_world_index_periods(tmp_path: Path, monkeypatch):
    bars = []
    dates = pd.bdate_range(end=date.today(), periods=60)
    for i, dt in enumerate(dates):
        day = dt.strftime("%Y-%m-%d")
        bars.append({"time": day, "open": 400 + i, "high": 401 + i, "low": 399 + i, "close": 400 + i, "volume": 100})

    vx_sync_starts: list[str] = []

    async def fake_get_incremental_bars(db_path, symbol, period="1y", interval="1d", ttl_seconds=900, extra_warmup_days=0):
        if symbol == "SPY":
            return bars
        if symbol == "^VIX":
            return [{**b, "close": 18.0 + (i % 5) * 0.5} for i, b in enumerate(bars)]
        if symbol == "^VVIX":
            return [{**b, "close": 95.0 + (i % 7) * 1.5} for i, b in enumerate(bars)]
        return [{**b, "close": 20.0 + (i % 3) * 0.4} for i, b in enumerate(bars)]

    async def fake_sync_vx(db_path, start_date: str, ttl_seconds: int = 900):
        vx_sync_starts.append(start_date)

    monkeypatch.setattr(volatility_service, "get_incremental_bars", fake_get_incremental_bars)
    monkeypatch.setattr(volatility_service, "sync_cboe_vx_futures", fake_sync_vx)
    monkeypatch.setattr(volatility_service, "load_vx_bars", lambda db_path, start_date=None: [])

    settings = Settings(db_path=str(tmp_path / "vol_periods.db"))
    init_db(settings.resolved_db_path)

    expected = {
        "1m": "1mo",
        "1mo": "1mo",
        "3m": "3mo",
        "3mo": "3mo",
        "6m": "6mo",
        "6mo": "6mo",
        "1y": "1y",
        "2y": "2y",
        "3y": "3y",
        "5y": "5y",
        "max": "max",
    }
    for raw_period, norm in expected.items():
        assert normalize_period(raw_period) == norm
        res = asyncio.run(get_volatility_overview(settings, period=raw_period, window=20))
        assert res.period == norm
        if norm == "max":
            assert res.display_start_date is None
            assert vx_sync_starts[-1] == VX_HISTORY_START_DATE
        else:
            assert res.display_start_date is not None
        assert len(res.vvix_series) > 0
        assert res.summary.vvix_close is not None
        assert res.summary.vvix_avg is not None


def test_compute_vvix_series_preserves_first_change_across_display_start():
    bars = [
        {"time": "2026-12-01", "close": 90.0},
        {"time": "2026-12-02", "close": 99.0},
        {"time": "2026-12-03", "close": 108.9},
    ]
    pts = compute_vvix_series(bars, display_start="2026-12-02")
    assert [p.time for p in pts] == ["2026-12-02", "2026-12-03"]
    assert pts[0].change == 9.0
    assert pts[0].change_pct == 10.0
    assert pts[1].change == 9.9
    assert pts[1].change_pct == 10.0


def test_vx_sync_incremental_caching_and_downtime_recovery(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "vx_sync.db"
    init_db(db_path)

    today = date.today()
    expected_td = last_expected_trading_day(today).isoformat()

    def shift_month(base: date, delta: int) -> tuple[int, int]:
        total = (base.year * 12 + (base.month - 1)) + delta
        return total // 12, (total % 12) + 1

    # Build 4 test months: -3 (404 missing), -2 (expired), -1 (still treated as active then expires), +1 (active)
    m_missing = shift_month(today, -3)
    m_expired = shift_month(today, -2)
    m_active = shift_month(today, 1)

    exp_expired = vx_expiry_candidates(*m_expired)[0].isoformat()
    exp_active = vx_expiry_candidates(*m_active)[0].isoformat()
    start_dt = date(m_missing[0], m_missing[1], 1).isoformat()

    csv_expired = (
        "Trade Date,Futures,Open,High,Low,Close,Settle,Change,Total Volume,EFP,Open Interest\n"
        f"{exp_expired},Z (Old),18.0,18.5,17.5,18.0,18.00,0.0,100,0,500\n"
    )
    csv_active = (
        "Trade Date,Futures,Open,High,Low,Close,Settle,Change,Total Volume,EFP,Open Interest\n"
        f"{expected_td},F (Active),19.0,19.5,18.5,19.2,19.25,0.2,200,0,600\n"
    )

    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requested_urls.append(url)
        if f"VX_{exp_expired}.csv" in url:
            return httpx.Response(200, text=csv_expired)
        if f"VX_{exp_active}.csv" in url:
            return httpx.Response(200, text=csv_active)
        return httpx.Response(404, text="Not Found")

    real_async_client = httpx.AsyncClient

    def mock_async_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(volatility_service.httpx, "AsyncClient", mock_async_client)

    # First sync fetches missing/expired/active contracts
    asyncio.run(sync_cboe_vx_futures(db_path, start_date=start_dt, ttl_seconds=900))
    first_count = len(requested_urls)
    assert first_count > 0

    # Expire TTL on all sync rows; active contract already has expected_td and past months are frozen.
    # Unlisted future months (bar_count == 0, is_expired == 0) only re-check after 1h; none of the
    # expired, confirmed-404 past, or up-to-date active contracts may be re-fetched.
    with get_conn(db_path) as conn:
        conn.execute("UPDATE vx_contracts_sync SET last_synced_at = 0")

    requested_urls.clear()
    asyncio.run(sync_cboe_vx_futures(db_path, start_date=start_dt, ttl_seconds=900))
    exp_missing_prefix = f"VX_{vx_expiry_candidates(*m_missing)[0].isoformat()}"
    assert not any(f"VX_{exp_expired}.csv" in u for u in requested_urls)
    assert not any(f"VX_{exp_active}.csv" in u for u in requested_urls)
    assert not any(exp_missing_prefix in u for u in requested_urls)

    # Without resetting unlisted future months past their 1h cooldown, even expiring TTL on
    # active contracts produces zero HTTP calls on the same trading day.
    with get_conn(db_path) as conn:
        conn.execute(
            "UPDATE vx_contracts_sync SET last_synced_at = 0 WHERE expiry_date = ?",
            (exp_active,),
        )
    requested_urls.clear()
    asyncio.run(sync_cboe_vx_futures(db_path, start_date=start_dt, ttl_seconds=900))
    assert requested_urls == []

    # Simulate downtime where m_expired had been active earlier (is_expired=0) with an older bar
    older_day = (date.fromisoformat(exp_expired) - timedelta(days=5)).isoformat()
    with get_conn(db_path) as conn:
        conn.execute("DELETE FROM vx_futures_bars WHERE expiry_date = ?", (exp_expired,))
        conn.execute(
            """
            INSERT INTO vx_futures_bars (expiry_date, trade_date, contract_label, settle, volume, open_interest)
            VALUES (?, ?, 'Old', 17.5, 10, 100)
            """,
            (exp_expired, older_day),
        )
        conn.execute(
            "UPDATE vx_contracts_sync SET is_expired = 0, last_synced_at = 0 WHERE expiry_date = ?",
            (exp_expired,),
        )

    requested_urls.clear()
    asyncio.run(sync_cboe_vx_futures(db_path, start_date=start_dt, ttl_seconds=900))
    assert requested_urls == [f"https://cdn.cboe.com/data/us/futures/market_statistics/historical_data/VX/VX_{exp_expired}.csv"]

    with get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT is_expired FROM vx_contracts_sync WHERE expiry_date = ?",
            (exp_expired,),
        ).fetchone()
        bars_cnt = conn.execute(
            "SELECT COUNT(*) FROM vx_futures_bars WHERE expiry_date = ?",
            (exp_expired,),
        ).fetchone()[0]
    assert row["is_expired"] == 1
    assert bars_cnt == 2
