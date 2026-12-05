import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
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
