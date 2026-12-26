from datetime import date, timedelta
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.config import DEFAULT_SECTOR_ETFS, Settings, get_settings
from app.db import get_conn, init_db
from app.main import app
from app.services.sector_rotation import (
    _fit_predict_pls2,
    _fit_predict_ridge,
    clear_sector_rotation_caches,
    compute_sp500_sector_rotation,
)
from app.services.sp500 import (
    clear_sp500_caches,
    upsert_constituents,
    upsert_sp500_bars,
)


def _make_settings(tmp_path: Path) -> Settings:
    db_path = tmp_path / "nashboard.db"
    cfg_path = tmp_path / "sp500.yaml"
    cfg_path.write_text(
        "refresh_hours: 4\n"
        "schedule_reference_time: 21:30\n"
        "schedule_timezone: UTC\n"
        "stream_max_years: 3\n"
        "history_max_tickers: 12\n"
        "metadata_refresh_hours: 24\n"
        "color_saturation_pct: 3.0\n",
        encoding="utf-8",
    )
    return Settings(db_path=str(db_path), sp500_config_path=str(cfg_path))


def _seed_multi_sector_db(
    db_path: Path,
    n_days: int = 750,
    include_partial_last_day: bool = False,
) -> tuple[str, str]:
    init_db(db_path)
    sectors = sorted(DEFAULT_SECTOR_ETFS.keys())
    constituents = []
    for idx, sec in enumerate(sectors):
        sym = f"S{idx:02d}"
        constituents.append(
            {
                "symbol": sym,
                "display_symbol": sym,
                "name": f"{sec} Proxy Corp",
                "sector": sec,
                "sub_industry": sec,
            }
        )
    upsert_constituents(db_path, constituents)
    with get_conn(db_path) as conn:
        conn.executemany(
            "UPDATE sp500_constituents SET market_cap = ?, shares_outstanding = ? WHERE symbol = ?",
            [(1_000_000.0, 10_000.0, f"S{i:02d}") for i in range(len(sectors))],
        )

    rng = np.random.default_rng(123)
    start_dt = date(2023, 1, 2)
    trading_days: list[date] = []
    cur = start_dt
    while len(trading_days) < n_days:
        if cur.weekday() < 5:
            trading_days.append(cur)
        cur += timedelta(days=1)

    bars: list[tuple[str, str, float, float, float, float, float]] = []
    for i in range(len(sectors)):
        sym = f"S{i:02d}"
        px = 100.0
        # Give top-index sectors gentle positive drift & stronger volume
        drift = (i - 5) * 0.00025
        for d_idx, dt in enumerate(trading_days):
            r = drift + float(rng.normal(0.0, 0.012))
            open_p = px
            close_p = max(5.0, px * (1.0 + r))
            high_p = max(open_p, close_p) * 1.005
            low_p = min(open_p, close_p) * 0.995
            vol = 100_000.0 * (1.0 + 0.08 * i) * float(rng.uniform(0.8, 1.25))
            if include_partial_last_day and d_idx == len(trading_days) - 1:
                vol *= 0.15  # < 50% of 20d median -> triggers partial intraday exclusion
            bars.append((sym, dt.isoformat(), open_p, high_p, low_p, close_p, vol))
            px = close_p

    upsert_sp500_bars(db_path, bars)
    last_iso = trading_days[-1].isoformat()
    prev_iso = trading_days[-2].isoformat()
    return prev_iso, last_iso


def test_pure_numpy_ridge_and_pls2_math():
    rng = np.random.default_rng(7)
    X_tr = rng.normal(size=(300, 6))
    # Collinear signal along latent components
    y_tr = 1.5 * X_tr[:, 0] - 0.8 * X_tr[:, 1] + 0.4 * X_tr[:, 2] + rng.normal(scale=0.1, size=300)
    X_te = rng.normal(size=(25, 6))

    p_rdg, b_rdg, _, _ = _fit_predict_ridge(X_tr, y_tr, X_te, alpha=5.0)
    p_pls, b_pls, _, _ = _fit_predict_pls2(X_tr, y_tr, X_te, n_components=2)

    assert p_rdg.shape == (25,)
    assert p_pls.shape == (25,)
    assert b_rdg[0] > 1.0 and b_rdg[1] < -0.5
    assert b_pls[0] > 1.0 and b_pls[1] < -0.5
    assert np.corrcoef(p_rdg, p_pls)[0, 1] > 0.97


def test_empty_db_returns_graceful_response(tmp_path: Path):
    clear_sector_rotation_caches()
    settings = _make_settings(tmp_path)
    init_db(settings.resolved_db_path)

    res = compute_sp500_sector_rotation(settings, horizon="3m")
    assert res.horizon == "3m"
    assert res.horizon_days == 63
    assert res.sectors == []
    assert res.validation is None
    assert res.backtest_curve == []


def test_partial_trailing_bar_excluded_and_api_endpoint(tmp_path: Path):
    clear_sp500_caches()
    settings = _make_settings(tmp_path)
    prev_iso, last_iso = _seed_multi_sector_db(
        settings.resolved_db_path, n_days=750, include_partial_last_day=True
    )

    res = compute_sp500_sector_rotation(settings, horizon="1m")
    assert res.excluded_partial_date == last_iso
    assert res.as_of_date == prev_iso
    assert len(res.sectors) == 11
    assert [s.rank for s in res.sectors] == list(range(1, 12))
    assert sum(1 for s in res.sectors if s.signal == "overweight") == 3
    assert sum(1 for s in res.sectors if s.signal == "neutral") == 5
    assert sum(1 for s in res.sectors if s.signal == "underweight") == 3
    for s in res.sectors:
        assert s.etf_symbol == DEFAULT_SECTOR_ETFS[s.sector]
        assert np.isfinite(s.composite_score)
        assert np.isfinite(s.expected_excess_pct)
        assert np.isfinite(s.flow_score)
        assert np.isfinite(s.price_score)
        assert len(s.top_drivers) > 0
        assert s.pe50 is not None
        assert s.pe50.pe50_regime in {"ordered", "neutral", "random"}
        assert s.pe50.lookback_bars == 504

    assert res.validation is not None
    assert res.validation.oos_years > 0
    assert len(res.backtest_curve) > 5
    assert res.kalman_risk is not None
    assert len(res.kalman_risk.dispersion_history) > 50

    # FastAPI endpoint + invalid horizon normalization + cache clearing
    app.dependency_overrides[get_settings] = lambda: settings
    try:
        # Patch module-level get_settings imported directly inside routers.sp500
        import app.routers.sp500 as sp500_router

        orig_get_settings = sp500_router.get_settings
        sp500_router.get_settings = lambda: settings
        try:
            client = TestClient(app)
            resp = client.get("/api/sp500/sector-rotation?horizon=3m")
            assert resp.status_code == 200
            body = resp.json()
            assert body["horizon"] == "3m"
            assert body["horizon_days"] == 63
            assert len(body["sectors"]) == 11
            assert body["excluded_partial_date"] == last_iso

            resp_bad = client.get("/api/sp500/sector-rotation?horizon=bogus")
            assert resp_bad.status_code == 200
            assert resp_bad.json()["horizon"] == "3m"
        finally:
            sp500_router.get_settings = orig_get_settings
    finally:
        app.dependency_overrides.clear()
        clear_sp500_caches()


def test_kalman_overlay_curves_on_longer_oos_window(tmp_path: Path):
    clear_sp500_caches()
    settings = _make_settings(tmp_path)
    _seed_multi_sector_db(settings.resolved_db_path, n_days=900, include_partial_last_day=False)
    try:
        res = compute_sp500_sector_rotation(settings, horizon="1m")
        assert len(res.backtest_curve) > 5
        assert len(res.backtest_curve_sized) > 5
        assert any(p.ls_equity_kalman is not None for p in res.backtest_curve)
        assert any(p.lo_top3_equity_kalman is not None for p in res.backtest_curve)
        assert all(p.ls_equity_kalman is not None for p in res.backtest_curve_sized)
        assert all(p.lo_top3_equity_kalman is not None for p in res.backtest_curve_sized)
        assert res.kalman_risk is not None
        assert res.kalman_risk.dispersion_history[-1].value == res.kalman_risk.pred_dispersion_ann_pct
    finally:
        clear_sp500_caches()
