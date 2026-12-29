import json
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings
from app.db import get_conn, init_db
from app.main import app
from app.services.model_portfolio import (
    build_model_portfolio_response,
    clear_model_portfolio_cache,
)
from app.services.model_portfolio_np import infer_stage13_day, load_model_weights


def _make_settings(tmp_path: Path, admin_api_token: str = "") -> Settings:
    return Settings(
        db_path=str(tmp_path / "nashboard.db"),
        admin_api_token=admin_api_token,
    )


def _seed_minimal_db(db_path: Path, as_of_str: str = "2026-12-23") -> None:
    init_db(db_path)
    overview = {
        "model_name": "Stage 13 RSP Macro-Factor",
        "universe": ["RSP", "GLD", "TLT", "XLE", "Cash"],
        "valid_from_date": "2026-12-24",
        "last_scheduled_rebalance": "2026-12-01",
        "next_scheduled_rebalance": "2026-12-31",
        "rebalance_rule": "21 trading days + -10% trail stop + DD brake -12.76%/-8.70%",
        "execution_assumptions": "lag=1d, 5 bps cost, 100 bps borrow",
        "current_weights_pct": {"RSP": 50.0, "GLD": 50.0, "TLT": 0.0, "XLE": 0.0, "Cash": 0.0},
        "current_gross_leverage": 1.0,
        "current_borrowed_pct": 0.0,
        "current_rolling_dd_pct": -1.2,
        "current_regime_label": "Neutral",
        "last_event": None,
        "asset_diagnostics": [
            {
                "symbol": sym,
                "target_weight_pct": 50.0 if sym in ("RSP", "GLD") else 0.0,
                "model_score": 0.5,
                "pe50_raw": 0.92,
                "pe50_pct_2y": 40.0,
                "pe50_regime": "neutral",
                "pe50_multiplier": 1.05,
                "pred_downside_vol_pct": 12.0,
            }
            for sym in ("RSP", "GLD", "TLT", "XLE")
        ],
        "allocation_gate": {
            "rule_name": "Pair126_0.10+CPI3Acc",
            "active_mode": "SINGLE",
            "reason": "RSP/GLD 126d corr +0.46 > +0.10",
            "pair_symbols": ["RSP", "GLD"],
            "pair_corr_126": 0.462,
            "pair_corr_threshold": 0.1,
            "pair_corr_triggered": True,
            "cpi_yoy_pct": 3.73,
            "cpi_yoy_threshold_pct": 3.0,
            "cpi_accel_6m_pct": -0.43,
            "cpi_gate_triggered": False,
            "score_power": 2.0,
            "single_mode_pct": 60.5,
            "top2_mode_pct": 39.5,
        },
        "metrics_2008_2026": {
            "cagr_pct": 22.24,
            "ann_vol_pct": 14.0,
            "sharpe": 1.295,
            "sortino": 1.975,
            "max_dd_pct": -17.4,
            "calmar": 1.28,
            "ann_turnover": 19.16,
        },
        "metrics_2015_2026": {
            "cagr_pct": 20.0,
            "ann_vol_pct": 13.5,
            "sharpe": 1.25,
            "sortino": 1.9,
            "max_dd_pct": -16.5,
            "calmar": 1.21,
            "ann_turnover": 18.5,
        },
        "metrics_2008_2016": {
            "cagr_pct": 20.0,
            "ann_vol_pct": 14.0,
            "sharpe": 1.2,
            "sortino": 1.79,
            "max_dd_pct": -17.4,
            "calmar": 1.15,
            "ann_turnover": 19.0,
        },
        "metrics_2017_2026": {
            "cagr_pct": 24.0,
            "ann_vol_pct": 14.0,
            "sharpe": 1.35,
            "sortino": 2.13,
            "max_dd_pct": -16.0,
            "calmar": 1.5,
            "ann_turnover": 19.3,
        },
        "benchmarks_2008_2026": {
            "stage10_single": {
                "cagr_pct": 20.1,
                "ann_vol_pct": 14.5,
                "sharpe": 1.1,
                "sortino": 1.708,
                "max_dd_pct": -20.0,
                "calmar": 1.0,
                "ann_turnover": 19.8,
            }
        },
        "stage8_event_study": [],
        "total_rebalance_events": 1,
        "stop_loss_events_count": 0,
        "dd_brake_events_count": 0,
        "active_trailing_stops": {
            "has_active_position": True,
            "active_asset": "RSP",
            "active_weight_pct": 50.0,
            "entry_date": as_of_str,
            "entry_price": 100.0,
            "peak_price": 105.0,
            "current_price": 100.0,
            "stop_price": 94.5,
            "drawdown_from_peak_pct": -4.76,
            "distance_to_stop_pct": 5.5,
            "stop_loss_pct": 10.0,
            "stop_cooldown_days": 10,
            "stop_cooldown_days_remaining": 0,
            "dd_budget_pct": 14.5,
            "dd_brake_trigger_pct": 12.76,
            "dd_brake_release_pct": 8.7,
            "dd_cooldown_days": 4,
            "dd_brake_active": False,
            "current_rolling_dd_pct": -1.2,
            "reference_levels": [
                {
                    "symbol": sym,
                    "current_price": 100.0,
                    "ref_stop_price": 90.0,
                    "model_score": 0.5,
                    "pe50_pct_2y": 40.0,
                    "status_note": "ok",
                }
                for sym in ("RSP", "GLD", "TLT", "XLE")
            ],
        },
        "stop_exits": [],
        "drift_monitor": {
            "overall_status": "healthy",
            "as_of_date": as_of_str,
            "refit_cadence_note": "Daily SQLite inference; quarterly weight refit via GHA.",
            "signals": [
                {"key": "ic", "label": "252d IC", "value": "+0.137", "healthy_band": "> +0.01", "status": "healthy", "detail": "ok"},
                {"key": "dsv", "label": "DSV Calib", "value": "1.22x", "healthy_band": "0.65-1.35x", "status": "healthy", "detail": "ok"},
                {"key": "cov", "label": "|z|>3", "value": "0.6%", "healthy_band": "< 5%", "status": "healthy", "detail": "ok"},
                {"key": "perf", "label": "2Y Sortino", "value": "1.51", "healthy_band": "> 0.5", "status": "healthy", "detail": "ok"},
            ],
            "per_asset_metrics": [
                {"symbol": sym, "ic_126": 0.1, "ic_252": 0.12, "ic_full": 0.1, "dsv_ratio_252": 1.1, "dsv_status": "healthy"}
                for sym in ("RSP", "GLD", "TLT", "XLE")
            ],
            "extreme_features": [],
            "shadow_252d": {
                "stage12_ret_pct": 12.9,
                "stage10_ret_pct": 11.0,
                "ew3_ret_pct": 8.0,
                "stage12_dd_pct": -10.0,
                "stage10_dd_pct": -12.0,
                "ew3_dd_pct": -14.0,
                "stops_1y": 1,
            },
            "series": [],
        },
    }
    hist_row = {
        "day": as_of_str,
        "equity": 15.0,
        "drawdown_pct": -1.2,
        "eq_rsp": 4.0,
        "eq_spy": 4.5,
        "eq_6040": 3.0,
        "eq_ew3": 3.2,
        "eq_nostop": 14.0,
        "w_rsp": 50.0,
        "w_gld": 50.0,
        "w_tlt": 0.0,
        "w_xle": 0.0,
        "w_cash": 0.0,
        "gross_lev": 1.0,
    }
    evt_row = {
        "date": as_of_str,
        "trigger": "Scheduled",
        "category": "scheduled",
        "prev_asset": "RSP",
        "next_asset": "RSP+GLD",
        "prev_w": {"RSP": 100.0, "GLD": 0.0, "TLT": 0.0, "XLE": 0.0, "Cash": 0.0},
        "next_w": {"RSP": 50.0, "GLD": 50.0, "TLT": 0.0, "XLE": 0.0, "Cash": 0.0},
        "turnover_pct": 50.0,
        "gross_lev": 1.0,
        "rolling_dd_pct": -1.2,
    }
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO model_portfolio_state
                (id, model_version, weights_trained_at, as_of_date, last_updated_at, last_error, overview_json)
            VALUES (1, 'stage13-rsp-pe50-trail10-hyst60-xle-pair126-cpi3acc-dsv75-v1', ?, ?, ?, NULL, ?)
            """,
            (as_of_str, as_of_str, f"{as_of_str}T22:15:00+00:00", json.dumps(overview)),
        )
        conn.execute(
            "INSERT INTO model_portfolio_history (day, equity, drawdown_pct, row_json) VALUES (?, ?, ?, ?)",
            (as_of_str, 15.0, -1.2, json.dumps(hist_row)),
        )
        conn.execute(
            "INSERT INTO model_portfolio_events (event_date, category, event_json) VALUES (?, ?, ?)",
            (as_of_str, "scheduled", json.dumps(evt_row)),
        )
        conn.executemany(
            """
            INSERT INTO model_portfolio_feeds
                (source_id, label, group_name, last_date, max_age_days, live_db_symbol, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ("yf_SPY", "S&P 500 ETF (SPY)", "Equities", as_of_str, 7, "SPY", f"{as_of_str}T22:15:00+00:00"),
                ("db_sp500_flow", "S&P 500 Money Flow", "DB", as_of_str, 7, None, f"{as_of_str}T22:15:00+00:00"),
                ("db_vx_futures", "VX Futures Curve", "DB", as_of_str, 7, None, f"{as_of_str}T22:15:00+00:00"),
            ],
        )


def test_build_model_portfolio_from_sqlite_fresh_and_stale(tmp_path: Path):
    clear_model_portfolio_cache()
    as_of_str = "2026-12-23"
    as_of_dt = date.fromisoformat(as_of_str)
    live_bar_str = (as_of_dt + timedelta(days=1)).isoformat()
    fresh_today = as_of_dt + timedelta(days=2)
    stale_today = as_of_dt + timedelta(days=23)

    settings = _make_settings(tmp_path)
    _seed_minimal_db(settings.resolved_db_path, as_of_str=as_of_str)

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

    fresh = build_model_portfolio_response(settings, today=fresh_today)
    assert fresh.universe == ["RSP", "GLD", "TLT", "XLE", "Cash"]
    assert fresh.as_of_date == as_of_str
    assert fresh.as_of_age_days == 2
    assert fresh.staleness_severity == "fresh"
    assert fresh.allocation_gate is not None
    assert fresh.allocation_gate.rule_name == "Pair126_0.10+CPI3Acc"
    assert abs(sum(fresh.current_weights_pct.values()) - 100.0) <= 0.2

    by_id = {s.source_id: s for s in fresh.data_sources}
    assert by_id["yf_SPY"].live_db_date == live_bar_str
    assert by_id["yf_SPY"].source_origin == "db_live"
    assert by_id["db_sp500_flow"].live_db_date == live_bar_str
    assert by_id["db_vx_futures"].live_db_date == live_bar_str

    stale = build_model_portfolio_response(settings, today=stale_today)
    assert stale.has_stale_data is True
    assert stale.staleness_severity == "critical"
    assert stale.stale_count > 0
    assert len(stale.stale_warnings) >= 2


def test_pure_numpy_weights_inference():
    pack = load_model_weights()
    meta = pack["meta"]
    seq_len = int(meta["ssm_seq_len"])
    out = infer_stage13_day(
        x_full_row=np.zeros(len(meta["full_cols"]), dtype=np.float64),
        x_ns_row=np.zeros(len(meta["ns_cols"]), dtype=np.float64),
        router_row=np.zeros(len(meta["router_cols"]), dtype=np.float64),
        risk_seq=np.zeros((seq_len, len(meta["risk_cols"])), dtype=np.float64),
        xle_row=np.zeros(len(meta["xle_cols"]), dtype=np.float64),
        ewma_dsv_row=np.array([0.15, 0.12, 0.10], dtype=np.float64),
        weights_pack=pack,
    )
    assert set(out.keys()) == {
        "spy_score",
        "gld_score",
        "tlt_score",
        "xle_score",
        "spy_dsv",
        "gld_dsv",
        "tlt_dsv",
    }
    assert all(np.isfinite(v) for v in out.values())
    assert out["spy_dsv"] >= 0.035
    assert out["gld_dsv"] >= 0.035
    assert out["tlt_dsv"] >= 0.035


def test_model_portfolio_api_and_admin_lockdown(tmp_path: Path, monkeypatch):
    from app.routers import model_portfolio as mp_router

    settings = _make_settings(tmp_path, admin_api_token="secret-admin-token")
    _seed_minimal_db(settings.resolved_db_path)

    monkeypatch.setattr(mp_router, "get_settings", lambda: settings)
    monkeypatch.setattr("app.security.get_settings", lambda: settings)
    monkeypatch.setattr(mp_router, "sync_model_portfolio_daily", AsyncMock(return_value={"as_of_date": "2026-12-23"}))

    client = TestClient(app)
    resp = client.get("/api/model-portfolio/overview")
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_version"] == "stage13-rsp-pe50-trail10-hyst60-xle-pair126-cpi3acc-dsv75-v1"
    assert body["allocation_gate"]["rule_name"] == "Pair126_0.10+CPI3Acc"
    assert len(body["history"]) == 1
    assert len(body["events"]) == 1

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

    # Admin-only sync logs endpoint check
    assert client.get("/api/model-portfolio/logs").status_code == 403
    assert (
        client.get(
            "/api/model-portfolio/logs",
            headers={"X-Admin-Token": "wrong"},
        ).status_code
        == 403
    )
    with get_conn(settings.resolved_db_path) as conn:
        conn.execute(
            """
            INSERT INTO model_portfolio_sync_logs (
                started_at, finished_at, trigger, status, duration_ms,
                as_of_date, fetched_points, new_predictions,
                missing_features_count, missing_features_json,
                failed_feeds_json, error_message, traceback
            ) VALUES (
                '2026-12-28T22:15:00+00:00', '2026-12-28T22:15:05+00:00', 'scheduled',
                'partial', 5000, '2026-12-28', 100, 1,
                2, '[\"feat_a\", \"feat_b\"]', '[\"fred:DTB3 (HTTP 503)\"]', NULL, NULL
            )
            """
        )
    logs_resp = client.get(
        "/api/model-portfolio/logs?limit=5",
        headers={"X-Admin-Token": "secret-admin-token"},
    )
    assert logs_resp.status_code == 200
    logs = logs_resp.json()
    assert len(logs) == 1
    assert logs[0]["status"] == "partial"
    assert logs[0]["failed_feeds"] == ["fred:DTB3 (HTTP 503)"]
    assert logs[0]["missing_features_count"] == 2
    assert logs[0]["missing_features"] == ["feat_a", "feat_b"]

    # Overview should surface the partial sync failure inside stale_warnings & sync fields
    ov = client.get("/api/model-portfolio/overview").json()
    assert ov["last_sync_status"] == "partial"
    assert ov["last_failed_feeds"] == ["fred:DTB3 (HTTP 503)"]
    assert ov["last_missing_features_count"] == 2
    assert any("sync completed with issues" in w.lower() for w in ov["stale_warnings"])


def test_model_portfolio_live_drift_monitor_and_benchmarks(tmp_path: Path):
    import pandas as pd

    from app.models import ModelPortfolioDriftMonitor
    from app.services.model_portfolio import model_portfolio_needs_monitor_backfill
    from app.services.model_portfolio_daily import (
        _compute_drift_monitor,
        _compute_metrics_dict,
        _run_stage13_sim,
        _spearman_corr_np,
    )

    # 1. Pure-NumPy Spearman correlation (monotonic, anti-monotonic, ties, constant)
    assert np.isclose(_spearman_corr_np(np.array([1.0, 2.0, 3.0, 4.0]), np.array([10.0, 20.0, 40.0, 80.0])), 1.0)
    assert np.isclose(_spearman_corr_np(np.array([1.0, 2.0, 3.0, 4.0]), np.array([4.0, 3.0, 2.0, 1.0])), -1.0)
    assert np.isnan(_spearman_corr_np(np.array([1.0, 1.0, 1.0]), np.array([1.0, 2.0, 3.0])))
    tie_r = _spearman_corr_np(np.array([1.0, 2.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0, 4.0]))
    assert 0.9 < tie_r < 1.0

    # 2. Startup backfill detector
    db_path = tmp_path / "mp_backfill.db"
    assert model_portfolio_needs_monitor_backfill(db_path) is True
    _seed_minimal_db(db_path)
    assert model_portfolio_needs_monitor_backfill(db_path) is True  # missing monthly_no_stop
    with get_conn(db_path) as conn:
        ov = json.loads(conn.execute("SELECT overview_json FROM model_portfolio_state WHERE id = 1").fetchone()[0])
        ov["drift_monitor"] = None
        ov["benchmarks_2008_2026"]["monthly_no_stop"] = ov["metrics_2008_2026"]
        conn.execute("UPDATE model_portfolio_state SET overview_json = ? WHERE id = 1", (json.dumps(ov),))
    assert model_portfolio_needs_monitor_backfill(db_path) is True  # drift_monitor is None

    # 3. Variant simulator, capture metrics & 4-layer drift monitor schema
    rng = np.random.default_rng(42)
    n = 600
    idx = pd.bdate_range("2024-01-02", periods=n)
    cols = ["RSP", "GLD", "TLT", "XLE"]
    rets_all = pd.DataFrame(rng.normal(0.0004, 0.01, size=(n, 4)), index=idx, columns=cols)
    cash_ret = pd.Series(0.00015, index=idx)
    sc_df = pd.DataFrame(rng.normal(0.3, 0.25, size=(n, 4)), index=idx, columns=cols)
    dsv_df = pd.DataFrame(0.12, index=idx, columns=cols)
    feats = pd.DataFrame(rng.normal(0.0, 1.0, size=(n, 5)), index=idx, columns=[f"f{i}" for i in range(5)])
    feats.iloc[-1, 0] = 4.5  # trigger an extreme feature outlier

    risk_r = rets_all.to_numpy(dtype=np.float64)
    cash_r = cash_ret.to_numpy(dtype=np.float64)
    sc_np = sc_df.to_numpy(dtype=np.float64)
    sv_np = dsv_df.to_numpy(dtype=np.float64)
    cov_np = np.repeat(np.eye(4)[None, :, :] * (0.12 ** 2), n, axis=0)
    corr_np = np.repeat(np.eye(4)[None, :, :], n, axis=0)
    ones = np.ones(n, dtype=np.float64)
    zeros = np.zeros(n, dtype=np.float64)
    sim_s10 = _run_stage13_sim(
        cols=cols, idx=idx, sc_np=sc_np, sv_np=sv_np, risk_r=risk_r, cash_r=cash_r, rv_shock=sv_np,
        pe_m_np=np.ones((n, 4)), cov_np=cov_np, corr_np=corr_np,
        vix_t=ones * 0.06, vx_c=np.full(n, np.nan), vix_l=ones * 18.0,
        kn_vp=ones * 0.5, fl_br=ones * 0.5, cpi_gate=zeros.astype(bool),
        always_single=True, stop_loss_pct=0.10,
    )
    sim_ns = _run_stage13_sim(
        cols=cols, idx=idx, sc_np=sc_np, sv_np=sv_np, risk_r=risk_r, cash_r=cash_r, rv_shock=sv_np,
        pe_m_np=np.ones((n, 4)), cov_np=cov_np, corr_np=corr_np,
        vix_t=ones * 0.06, vx_c=np.full(n, np.nan), vix_l=ones * 18.0,
        kn_vp=ones * 0.5, fl_br=ones * 0.5, cpi_gate=zeros.astype(bool),
        always_single=False, stop_loss_pct=None,
    )
    eq_s10_np, w_s10, turn_s10 = sim_s10["eq_hist"], sim_s10["weights"], sim_s10["ann_turn"]
    eq_ns_np, w_ns, turn_ns = sim_ns["eq_hist"], sim_ns["weights"], sim_ns["ann_turn"]
    assert len(eq_s10_np) == n and len(eq_ns_np) == n
    assert np.all(np.isfinite(eq_s10_np)) and np.all(np.isfinite(eq_ns_np))
    assert turn_s10 >= 0.0 and turn_ns >= 0.0

    eq_s10 = pd.Series(eq_s10_np, index=idx)
    eq_ew3 = (1.0 + rets_all[["RSP", "GLD", "TLT"]].mean(axis=1)).cumprod()
    spy_r = rets_all["RSP"]
    m_s10 = _compute_metrics_dict(eq_s10, cash_ret, turn_s10, bench_ret=spy_r, weights_mat=w_s10)
    assert "upside_capture" in m_s10 and "downside_capture" in m_s10 and "top10_up_capture" in m_s10
    assert "avg_gross" in m_s10 and "pct_levered" in m_s10

    dm_raw = _compute_drift_monitor(
        idx=idx, grid=idx, as_of_dt=idx[-1], sc_s=sc_df, dsv_all=dsv_df,
        rets_all=rets_all, cash_ret=cash_ret, feats=feats,
        eq_ser=pd.Series(eq_ns_np, index=idx), eq_s10=eq_s10, eq_ew3=eq_ew3, stop_exits=[],
    )
    dm = ModelPortfolioDriftMonitor.model_validate(dm_raw)
    assert len(dm.signals) == 4
    assert len(dm.per_asset_metrics) == 4
    assert dm.extreme_features and dm.extreme_features[0].feature == "f0"
    assert len(dm.series) > 20
    assert dm.as_of_date == idx[-1].strftime("%Y-%m-%d")

    # Save populated overview and verify backfill detector flips to False
    with get_conn(db_path) as conn:
        ov["drift_monitor"] = dm_raw
        ov["benchmarks_2008_2026"]["stage10_single"] = m_s10
        ov["benchmarks_2008_2026"]["monthly_no_stop"] = _compute_metrics_dict(
            pd.Series(eq_ns_np, index=idx), cash_ret, turn_ns, bench_ret=spy_r, weights_mat=w_ns
        )
        conn.execute("UPDATE model_portfolio_state SET overview_json = ? WHERE id = 1", (json.dumps(ov),))
    assert model_portfolio_needs_monitor_backfill(db_path) is False


def test_fetch_shiller_prefers_eco3min_cape():
    from app.services.model_portfolio_daily import _fetch_shiller_delta

    class _FakeResp:
        def __init__(self, text: str, status_code: int = 200):
            self.text = text
            self.status_code = status_code

    class _FakeClient:
        def __init__(self, eco_ok: bool):
            self.eco_ok = eco_ok

        def get(self, url: str, timeout: float = 25.0):
            if "eco3min.fr" in url:
                if not self.eco_ok:
                    return _FakeResp("", status_code=503)
                return _FakeResp("date,cape_ratio\n2026-11-01,38.371663\n2026-12-01,38.331392\n")
            return _FakeResp(
                "Date,SP500,Dividend,Earnings,Consumer Price Index,Long Interest Rate,Real Price,Real Dividend,Real Earnings,PE10\n"
                "2026-09-01,7669.4,81.99,295.52,336.94,4.99,7692.16,82.23,296.39,40.34\n"
                "2026-12-01,7405.98,,,337.94,5.07,7405.98,,,38.33\n"
            )

    err, rows = _fetch_shiller_delta(_FakeClient(eco_ok=True), full_history=True)
    assert err is None
    pe10 = [(d, v) for sid, d, v in rows if sid == "misc:shiller_pe10"]
    eps = [(d, v) for sid, d, v in rows if sid == "misc:shiller_earnings"]
    assert pe10 == [("2026-11-01", 38.371663), ("2026-12-01", 38.331392)]
    assert eps == [("2026-09-01", 295.52)]

    # Falls back to Shiller mirror PE10 when eco3min is unavailable
    err_fb, rows_fb = _fetch_shiller_delta(_FakeClient(eco_ok=False), full_history=True)
    assert err_fb is None
    pe10_fb = [(d, v) for sid, d, v in rows_fb if sid == "misc:shiller_pe10"]
    assert ("2026-12-01", 38.33) in pe10_fb
