from datetime import date

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.models import VolatilityOverviewResponse, VolatilitySummary
from app.routers import volatility as volatility_router
from app.services.volatility import (
    build_continuous_term_structure,
    compute_spy_vix_correlation,
    parse_vx_csv,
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
