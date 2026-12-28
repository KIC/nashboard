"""Unit tests for pure-NumPy Single-Asset Kalman-Net projection cone service."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from app.services.indices import _generate_future_dates
from app.services.kalman_cone import compute_kalman_cone


def _make_bars(count: int = 180, seed: int = 7, scale: float = 100.0, zero_vol: bool = False) -> list[dict]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start="2025-01-01", periods=count)
    bars: list[dict] = []
    px = scale
    for dt in dates:
        r = float(rng.normal(0.0005, 0.015))
        o = px
        c = px * float(np.exp(r))
        h = max(o, c) * (1.0 + abs(float(rng.normal(0.0, 0.006))))
        low_v = min(o, c) * max(0.5, 1.0 - abs(float(rng.normal(0.0, 0.006))))
        bars.append(
            {
                "time": dt.strftime("%Y-%m-%d"),
                "open": round(o, 6),
                "high": round(h, 6),
                "low": round(low_v, 6),
                "close": round(c, 6),
                "volume": 0.0 if zero_vol else 1_000_000.0,
            }
        )
        px = c
    return bars


def test_kalman_cone_anchor_ordering_and_monotonic_width():
    bars = _make_bars(160, seed=11)
    future = _generate_future_dates(bars[-1]["time"], 26, "1d")
    res = compute_kalman_cone(bars, future, interval="1d")

    assert res is not None
    assert len(res.cone) == 27  # anchor k=0 + 26 forward dates
    assert res.cone[0].time == bars[-1]["time"]
    assert res.cone[0].median == bars[-1]["close"]
    assert res.cone[0].upper_1s == bars[-1]["close"]
    assert res.cone[0].lower_1s == bars[-1]["close"]

    prev_w1 = -1.0
    for pt in res.cone:
        assert pt.lower_2s <= pt.lower_1s <= pt.median <= pt.upper_1s <= pt.upper_2s
        # Log-width (1-sigma) must be monotonically non-decreasing
        w1 = np.log(pt.upper_1s / pt.lower_1s) / 2.0
        assert w1 + 1e-6 >= prev_w1
        prev_w1 = w1

    assert res.pred_vol_5bar_ann_pct is not None and res.pred_vol_5bar_ann_pct > 0
    assert res.pred_vol_21bar_ann_pct is not None and res.pred_vol_21bar_ann_pct > 0
    assert len(res.historical_vol_ann_pct) == len(bars)
    assert res.historical_vol_ann_pct[-1].time == bars[-1]["time"]
    assert res.historical_vol_ann_pct[-1].value == res.pred_vol_21bar_ann_pct
    assert all(p.value > 0 for p in res.historical_vol_ann_pct)
    assert res.turning_point_prob is not None and 0.0 <= res.turning_point_prob <= 1.0


def test_kalman_cone_weekly_ratio_and_short_series():
    # Weekly synthetic bars
    wk_bars = _make_bars(100, seed=21, scale=0.25, zero_vol=True)
    wk_fut = _generate_future_dates(wk_bars[-1]["time"], 26, "1wk")
    res_wk = compute_kalman_cone(wk_bars, wk_fut, interval="1wk")
    assert res_wk is not None
    assert len(res_wk.cone) == 27
    assert res_wk.cone[-1].upper_2s > res_wk.cone[-1].median

    # Short series (< 30 bars) returns None cleanly
    short_bars = _make_bars(20, seed=3)
    assert compute_kalman_cone(short_bars, _generate_future_dates(short_bars[-1]["time"], 26, "1d")) is None


def test_kalman_cone_strict_causality():
    from app.services.kalman_cone import (
        _build_static_features_np,
        _load_bundle,
        _run_single_kf_np,
    )

    bars1 = _make_bars(140, seed=55)
    bars2 = [dict(b) for b in bars1]
    t0 = 100
    for i in range(t0 + 1, len(bars2)):
        bars2[i]["open"] *= 3.5
        bars2[i]["high"] *= 4.0
        bars2[i]["low"] *= 3.0
        bars2[i]["close"] *= 3.5

    def _run_raw(bars: list[dict]):
        c = np.array([b["close"] for b in bars], dtype=np.float64)
        h = np.array([b["high"] for b in bars], dtype=np.float64)
        low_a = np.array([b["low"] for b in bars], dtype=np.float64)
        f, v20, _, _ = _build_static_features_np(c, h, low_a)
        bundle = _load_bundle()
        assert bundle is not None
        p = bundle["models"][21][0]
        f_sc = np.clip((f - p["scaler_mean"]) / p["scaler_std"], -6.0, 6.0)
        Q0 = np.diag([1e-4, 1e-6])
        return _run_single_kf_np(np.log(c) - np.log(c[0]), f_sc, v20, Q0, 1e-4, p, L=21, h=21)

    o1 = _run_raw(bars1)
    o2 = _run_raw(bars2)
    for key in ("level", "slope", "trend_z", "logvar", "z_hat", "tp_logit"):
        np.testing.assert_allclose(o1[key][: t0 + 1], o2[key][: t0 + 1], atol=1e-12)


def test_no_pytorch_in_production_backend():
    assert "torch" not in sys.modules
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert "torch" not in pyproject.lower()


def test_compute_single_kalman_h21_features():
    from app.services.kalman_cone import compute_single_kalman_h21_features

    bars = _make_bars(120, seed=17)
    c = np.array([b["close"] for b in bars], dtype=np.float64)
    h = np.array([b["high"] for b in bars], dtype=np.float64)
    low_a = np.array([b["low"] for b in bars], dtype=np.float64)
    out = compute_single_kalman_h21_features(c, h, low_a)
    assert out is not None
    assert set(out.keys()) == {"s2_hat", "trend_z", "z_hat"}
    for k, arr in out.items():
        assert arr.shape == (len(bars),), k
        assert np.all(np.isfinite(arr)), k
    assert np.all(out["s2_hat"] > 0.0)
    assert compute_single_kalman_h21_features(c[:10], h[:10], low_a[:10]) is None
