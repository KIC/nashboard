from __future__ import annotations

import math
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.config import RatioItem, Settings
from app.db import get_conn, init_db
from app.services.indices import (
    _build_history_response,
    get_index_history,
    get_ratio_history,
)
from app.services.market_store import upsert_market_bars
from app.services.perm_entropy import compute_pe50_regime
from app.services.sp500 import get_sp500_sector_etf_history, get_sp500_stock_history


def _make_bars(closes: list[float], start: str = "2023-01-02") -> list[dict]:
    cur = date.fromisoformat(start)
    out: list[dict] = []
    for c in closes:
        while cur.weekday() >= 5:
            cur += timedelta(days=1)
        out.append(
            {
                "time": cur.isoformat(),
                "open": float(c),
                "high": float(c) * 1.01,
                "low": float(c) * 0.99,
                "close": float(c),
                "volume": 1_000_000.0,
            }
        )
        cur += timedelta(days=1)
    return out


def _reference_pe50(closes: list[float]) -> tuple[float, float, str, float]:
    """Reference implementation matching stage7b_perm_entropy_exact.py + pandas rolling rank."""
    s = pd.Series(closes, dtype=np.float64)

    def ref_pe(x: np.ndarray) -> float:
        pats = [tuple(np.argsort(x[i : i + 3])) for i in range(len(x) - 2)]
        tot = len(pats)
        c = Counter(pats)
        e = -sum((v / tot) * math.log(v / tot) for v in c.values() if v > 0)
        return e / math.log(6.0)

    pe = s.rolling(50).apply(ref_pe, raw=True)
    pe_val = float(pe.iloc[-1])
    pe_pct = float(pe.rolling(504, min_periods=63).rank(pct=True).iloc[-1]) * 100.0
    regime = "ordered" if pe_pct < 33.3 else ("random" if pe_pct > 66.7 else "neutral")
    mult = float(np.clip(1.30 - 0.60 * (pe_pct / 100.0), 0.70, 1.30))
    return pe_val, pe_pct, regime, mult


def test_pe50_exact_match_with_pandas_reference() -> None:
    rng = np.random.default_rng(42)
    closes = (100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, size=620)))).tolist()
    bars = _make_bars(closes)

    got = compute_pe50_regime(bars)
    ref_val, ref_pct, ref_regime, ref_mult = _reference_pe50(closes)

    assert got is not None
    assert got.pe50_raw == round(ref_val, 3)
    assert got.pe50_pct_2y == round(ref_pct, 1)
    assert got.pe50_regime == ref_regime
    assert got.pe50_multiplier == round(ref_mult, 2)
    assert got.lookback_bars == 504
    assert got.as_of_date == bars[-1]["time"]


def test_pe50_detects_ordered_regime_on_strong_trend_after_chop() -> None:
    rng = np.random.default_rng(7)
    chop = (100.0 + rng.normal(0.0, 2.0, size=500)).tolist()
    trend = [chop[-1] + 0.5 * i for i in range(1, 101)]
    bars = _make_bars(chop + trend)

    got = compute_pe50_regime(bars)
    assert got is not None
    assert got.pe50_raw == 0.0
    assert got.pe50_regime == "ordered"
    assert got.pe50_pct_2y < 33.3
    assert got.pe50_multiplier > 1.1


def test_pe50_handles_short_series_and_ties() -> None:
    # 111 bars -> only 62 PE_50 values (< min_rank_periods=63)
    short_bars = _make_bars([100.0 + i for i in range(111)])
    assert compute_pe50_regime(short_bars) is None

    # 112 bars -> exactly 63 PE_50 values, all identical (ties -> avg rank = 50.8% -> neutral)
    flat_bars = _make_bars([100.0 + i for i in range(112)])
    got = compute_pe50_regime(flat_bars)
    assert got is not None
    assert got.pe50_raw == 0.0
    assert got.pe50_pct_2y == round(((0 + 0.5 * (63 + 1)) / 63.0) * 100.0, 1)
    assert got.pe50_regime == "neutral"
    assert got.lookback_bars == 63


def test_pe50_returns_none_when_trailing_prices_non_finite() -> None:
    closes = [100.0 + 0.1 * i for i in range(200)]
    closes[-40:] = [float("nan")] * 40
    bars = _make_bars(closes)
    assert compute_pe50_regime(bars) is None


def test_build_history_response_uses_pe50_override_for_weekly() -> None:
    rng = np.random.default_rng(123)
    closes = (100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=200)))).tolist()
    daily_bars = _make_bars(closes)

    resp_no_daily = _build_history_response(
        daily_bars[-40:],
        symbol="SPY",
        name="SPDR S&P 500",
        region="Americas",
        currency="USD",
        period="1y",
        interval="1wk",
        percentile=95.0,
        return_mode="open_to_close",
        tenkan=9,
        kijun=26,
        senkou_b=52,
        displacement=26,
    )
    assert resp_no_daily.pe50 is None

    resp_with_daily = _build_history_response(
        daily_bars[-40:],
        symbol="SPY",
        name="SPDR S&P 500",
        region="Americas",
        currency="USD",
        period="1y",
        interval="1wk",
        percentile=95.0,
        return_mode="open_to_close",
        tenkan=9,
        kijun=26,
        senkou_b=52,
        displacement=26,
        pe50_bars=daily_bars,
    )
    expected = compute_pe50_regime(daily_bars)
    assert resp_with_daily.pe50 == expected


@pytest.mark.asyncio
async def test_history_endpoints_compute_pe50_on_short_period_and_weekly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "test.db"
    init_db(db_path)
    settings = Settings(db_path=str(db_path), index_cache_ttl_seconds=999_999)

    rng = np.random.default_rng(99)
    end_day = date.today()
    dates: list[str] = []
    cur = end_day
    while len(dates) < 600:
        if cur.weekday() < 5:
            dates.append(cur.isoformat())
        cur -= timedelta(days=1)
    dates.reverse()

    def _bars_from_closes(closes: np.ndarray) -> list[dict]:
        return [
            {
                "time": d,
                "open": float(c),
                "high": float(c) * 1.01,
                "low": float(c) * 0.99,
                "close": float(c),
                "volume": 1_000_000.0,
            }
            for d, c in zip(dates, closes, strict=True)
        ]

    spy_closes = 400.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, size=600)))
    gld_closes = 200.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.010, size=600)))
    xlk_closes = 180.0 * np.exp(np.cumsum(rng.normal(0.0006, 0.014, size=600)))
    aapl_closes = 170.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.016, size=600)))

    spy_bars = _bars_from_closes(spy_closes)
    gld_bars = _bars_from_closes(gld_closes)
    xlk_bars = _bars_from_closes(xlk_closes)
    aapl_bars = _bars_from_closes(aapl_closes)

    upsert_market_bars(db_path, "^GSPC", "1d", spy_bars)
    upsert_market_bars(db_path, "SPY", "1d", spy_bars)
    upsert_market_bars(db_path, "GLD", "1d", gld_bars)
    upsert_market_bars(db_path, "XLK", "1d", xlk_bars)

    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO sp500_constituents
                (symbol, display_symbol, name, sector, sub_industry, is_active, updated_at)
            VALUES ('AAPL', 'AAPL', 'Apple Inc.', 'Information Technology', 'Hardware', 1, '2026-01-01')
            """
        )
        conn.executemany(
            """
            INSERT INTO sp500_daily_bars (symbol, bar_date, open, high, low, close, volume)
            VALUES ('AAPL', ?, ?, ?, ?, ?, ?)
            """,
            [(b["time"], b["open"], b["high"], b["low"], b["close"], b["volume"]) for b in aapl_bars],
        )

    async def _fake_get_incremental_bars(
        _db_path: Path,
        symbol: str,
        period: str = "1y",
        interval: str = "1d",
        ttl_seconds: int = 900,
        extra_warmup_days: int = 0,
    ) -> list[dict]:
        src = {"^GSPC": spy_bars, "SPY": spy_bars, "GLD": gld_bars, "XLK": xlk_bars}[symbol]
        if interval == "1wk":
            return src[-60::5]
        return src[-40:] if period == "1mo" else src[-252:]

    monkeypatch.setattr("app.services.indices.get_incremental_bars", _fake_get_incremental_bars)
    monkeypatch.setattr("app.services.sp500.get_incremental_bars", _fake_get_incremental_bars)

    # 1. World Index on short 1mo period still gets full 504d PE_50 from SQLite daily bars
    idx_resp = await get_index_history(settings, "^GSPC", period="1mo", interval="1d")
    assert idx_resp.pe50 == compute_pe50_regime(spy_bars)
    assert idx_resp.pe50 is not None and idx_resp.pe50.lookback_bars == 504

    # 2. World Index on 1wk still gets daily PE_50
    idx_wk = await get_index_history(settings, "^GSPC", period="1y", interval="1wk")
    assert idx_wk.pe50 == idx_resp.pe50

    # 3. Ratio on 1mo gets full 504d PE_50 computed on aligned daily ratio closes
    ratio = RatioItem(id="spy_gld", name="SPY/GLD", numerator="SPY", denominator="GLD")
    ratio_resp = await get_ratio_history(settings, ratio, period="1mo", interval="1d")
    assert ratio_resp.pe50 is not None
    assert ratio_resp.pe50.lookback_bars == 504

    # 4. S&P 500 single stock on 1mo & 1wk gets full 504d PE_50 from sp500_daily_bars
    stock_1m = await get_sp500_stock_history(settings, "AAPL", period="1mo", interval="1d")
    stock_wk = await get_sp500_stock_history(settings, "AAPL", period="1y", interval="1wk")
    assert stock_1m.pe50 == compute_pe50_regime(aapl_bars)
    assert stock_wk.pe50 == stock_1m.pe50

    # 5. S&P 500 sector ETF on 1mo & 1wk gets full 504d PE_50 from market_bars
    etf_1m = await get_sp500_sector_etf_history(
        settings, "Information Technology", period="1mo", interval="1d"
    )
    etf_wk = await get_sp500_sector_etf_history(
        settings, "Information Technology", period="1y", interval="1wk"
    )
    assert etf_1m.pe50 == compute_pe50_regime(xlk_bars)
    assert etf_wk.pe50 == etf_1m.pe50
