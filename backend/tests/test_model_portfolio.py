from datetime import date, timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.db import get_conn, init_db
from app.main import app
from app.services.model_portfolio import (
    build_model_portfolio_response,
    clear_bundle_cache,
    load_raw_bundle,
)


def _make_settings(tmp_path: Path, admin_api_token: str = "") -> Settings:
    return Settings(
        db_path=str(tmp_path / "nashboard.db"),
        admin_api_token=admin_api_token,
    )


def test_build_model_portfolio_fresh_and_stale(tmp_path: Path):
    clear_bundle_cache()
    raw = load_raw_bundle()
    as_of_str = raw["as_of_date"]
    as_of_dt = date.fromisoformat(as_of_str)
    live_bar_str = (as_of_dt + timedelta(days=1)).isoformat()
    fresh_today = as_of_dt + timedelta(days=2)
    stale_today = as_of_dt + timedelta(days=23)

    settings = _make_settings(tmp_path)
    init_db(settings.resolved_db_path)

    # Seed newer live DB bars for SPY, sp500_daily_bars, and vx_futures_bars
    with get_conn(settings.resolved_db_path) as conn:
        conn.execute(
            "INSERT INTO market_bars (symbol, interval, bar_date, open, high, low, close, volume) "
            "VALUES ('SPY', '1d', ?, 600, 605, 599, 604, 1000)",
            (live_bar_str,),
        )
        conn.execute(
            "INSERT INTO sp500_daily_bars (symbol, bar_date, open, high, low, close, volume) "
            "VALUES ('AAPL', ?, 250, 252, 249, 251, 500)",
            (live_bar_str,),
        )
        conn.execute(
            "INSERT INTO vx_futures_bars (expiry_date, trade_date, contract_label, settle) "
            "VALUES ('2027-01-20', ?, 'UXF27', 17.5)",
            (live_bar_str,),
        )
        conn.commit()

    # Fresh evaluation (2 days after bundle as_of_date)
    fresh = build_model_portfolio_response(settings, today=fresh_today)
    assert fresh.universe == ["RSP", "GLD", "TLT", "XLE", "Cash"]
    assert fresh.as_of_date == as_of_str
    assert fresh.as_of_age_days == 2
    assert fresh.staleness_severity in ("fresh", "warning")
    assert fresh.metrics_2008_2026.sortino >= 1.5
    assert len(fresh.history) > 4000
    assert len(fresh.events) > 500
    assert fresh.stop_loss_events_count >= 10
    assert fresh.dd_brake_events_count >= 3
    assert len(fresh.stop_exits) == fresh.stop_loss_events_count
    assert fresh.allocation_gate is not None
    assert fresh.allocation_gate.rule_name == "Pair126_0.10+CPI3Acc"
    assert fresh.allocation_gate.active_mode in ("SINGLE", "TOP2")
    assert isinstance(fresh.allocation_gate.pair_corr_triggered, bool)
    assert isinstance(fresh.allocation_gate.cpi_gate_triggered, bool)
    assert len(fresh.allocation_gate.pair_symbols) == 2
    assert fresh.drift_monitor is not None
    assert fresh.drift_monitor.overall_status in ("healthy", "warning", "critical")
    assert len(fresh.drift_monitor.signals) == 4
    assert len(fresh.drift_monitor.per_asset_metrics) == 4
    assert len(fresh.drift_monitor.series) >= 100
    assert fresh.active_trailing_stops is not None
    assert fresh.active_trailing_stops.stop_loss_pct == 10.0
    assert fresh.active_trailing_stops.dd_brake_release_pct == 8.7
    assert isinstance(fresh.active_trailing_stops.dd_brake_active, bool)
    assert len(fresh.active_trailing_stops.reference_levels) == 4
    assert len(fresh.asset_diagnostics) == 4
    assert fresh.metrics_2008_2026.max_dd_pct >= -25.0
    assert "stage10_single" in fresh.benchmarks_2008_2026
    assert abs(sum(fresh.current_weights_pct.values()) - 100.0) <= 0.2

    by_id = {s.source_id: s for s in fresh.data_sources}
    assert by_id["yf_SPY"].live_db_date == live_bar_str
    assert by_id["yf_SPY"].source_origin == "db_live"
    assert by_id["db_sp500_flow"].live_db_date == live_bar_str
    assert by_id["db_vx_futures"].live_db_date == live_bar_str

    # Simulated stale evaluation (23 days later)
    stale = build_model_portfolio_response(settings, today=stale_today)
    assert stale.has_stale_data is True
    assert stale.staleness_severity == "critical"
    assert stale.stale_count > 0
    assert len(stale.stale_warnings) >= 2


def test_model_portfolio_api_and_admin_lockdown(tmp_path: Path, monkeypatch):
    from app.routers import model_portfolio as mp_router

    settings = _make_settings(tmp_path, admin_api_token="secret-admin-token")
    init_db(settings.resolved_db_path)

    monkeypatch.setattr(mp_router, "get_settings", lambda: settings)
    monkeypatch.setattr("app.security.get_settings", lambda: settings)
    client = TestClient(app)
    resp = client.get("/api/model-portfolio/overview")
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_version"] == "stage13-rsp-pe50-trail10-hyst60-xle-pair126-cpi3acc-dsv75-v1"
    assert body["allocation_gate"]["rule_name"] == "Pair126_0.10+CPI3Acc"
    assert "drift_monitor" in body and len(body["drift_monitor"]["signals"]) == 4
    assert "history" in body and len(body["history"]) > 4000
    assert "events" in body and len(body["events"]) > 100
    assert "data_sources" in body and len(body["data_sources"]) >= 20

    # Public lockdown check: must reject missing or wrong token
    assert client.post("/api/model-portfolio/refresh").status_code == 403
    assert (
        client.post(
            "/api/model-portfolio/refresh",
            headers={"X-Admin-Token": "wrong"},
        ).status_code
        == 403
    )
    ok = client.post(
        "/api/model-portfolio/refresh",
        headers={"X-Admin-Token": "secret-admin-token"},
    )
    assert ok.status_code == 200
    assert ok.json()["status"] == "reloaded"
