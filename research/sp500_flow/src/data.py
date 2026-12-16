"""Read-only SQLite data loader, quality auditor, and target builder."""

from __future__ import annotations

import logging
import pickle
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger("sp500_flow.data")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DB_PATH = PROJECT_ROOT / "data" / "nashboard.db"
RESEARCH_DIR = Path(__file__).resolve().parents[1]
CACHE_DIR = RESEARCH_DIR / "cache"
RESULTS_DIR = RESEARCH_DIR / "results"
FIGURES_DIR = RESEARCH_DIR / "figures"

PRIMARY_HORIZONS = [5, 10, 21, 63, 126, 252]
ALL_DECAY_HORIZONS = [1, 3, 5, 10, 21, 42, 63, 90, 126, 189, 252, 378]


@dataclass
class MarketPanel:
    dates: pd.DatetimeIndex
    symbols: list[str]
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame  # NaN where raw volume <= 0
    raw_volume: pd.DataFrame
    constituents: pd.DataFrame  # indexed by symbol
    sector_series: pd.Series  # indexed by symbol
    aux_bars: dict[str, pd.DataFrame]
    vx_term: pd.DataFrame
    audit_info: dict[str, Any]


def _connect_ro(db_path: Path = DB_PATH) -> sqlite3.Connection:
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found at {db_path}")
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)


def _load_vx_term_structure(conn: sqlite3.Connection) -> pd.DataFrame:
    """Replicate Nashboard's continuous M1/M2 CBOE VX futures contango series."""
    rows = conn.execute(
        """
        SELECT expiry_date, trade_date, contract_label, settle, volume, open_interest
        FROM vx_futures_bars
        ORDER BY trade_date ASC, expiry_date ASC
        """
    ).fetchall()
    by_td: dict[str, list[tuple[str, float]]] = {}
    for exp, td, _lbl, settle, _vol, _oi in rows:
        if exp > td and settle is not None and settle > 0:
            by_td.setdefault(td, []).append((exp, float(settle)))
    records = []
    for td in sorted(by_td):
        contracts = sorted(by_td[td], key=lambda x: x[0])
        if len(contracts) >= 2:
            m1 = contracts[0][1]
            m2 = contracts[1][1]
            records.append(
                {
                    "date": pd.Timestamp(td),
                    "vx1": m1,
                    "vx2": m2,
                    "vx_contango_pts": m2 - m1,
                    "vx_contango_pct": ((m2 - m1) / m1) * 100.0 if m1 > 0 else np.nan,
                }
            )
    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records).set_index("date").sort_index()


def _load_aux_market_bars(conn: sqlite3.Connection) -> dict[str, pd.DataFrame]:
    symbols = [
        "SPY",
        "^GSPC",
        "^VIX",
        "^VIX3M",
        "^VVIX",
        "GLD",
        "GDX",
        "SLV",
        "XLC",
        "XLK",
    ]
    out: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        df = pd.read_sql_query(
            """
            SELECT bar_date, open, high, low, close, volume
            FROM market_bars
            WHERE symbol = ? AND interval = '1d'
            ORDER BY bar_date ASC
            """,
            conn,
            params=(sym,),
        )
        if not df.empty:
            df["bar_date"] = pd.to_datetime(df["bar_date"])
            df = df.set_index("bar_date").sort_index()
            out[sym] = df
    return out


def load_panel(use_cache: bool = True) -> MarketPanel:
    """Load clean, aligned S&P 500 OHLCV panel and auxiliary market/volatility data."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / "market_panel.pkl"
    if use_cache and cache_file.exists():
        logger.info("Loading cached MarketPanel from %s", cache_file)
        with cache_file.open("rb") as fh:
            return pickle.load(fh)

    logger.info("Reading S&P 500 panel read-only from %s", DB_PATH)
    with _connect_ro(DB_PATH) as conn:
        const_df = pd.read_sql_query(
            """
            SELECT symbol, display_symbol, name, sector, sub_industry,
                   market_cap, shares_outstanding, is_active, bars_covered_since
            FROM sp500_constituents
            WHERE is_active = 1
              AND market_cap IS NOT NULL AND market_cap > 0
              AND shares_outstanding IS NOT NULL AND shares_outstanding > 0
            ORDER BY symbol ASC
            """,
            conn,
        ).set_index("symbol")

        bars_df = pd.read_sql_query(
            """
            SELECT b.symbol, b.bar_date, b.open, b.high, b.low, b.close, b.volume
            FROM sp500_daily_bars b
            JOIN sp500_constituents c ON c.symbol = b.symbol
            WHERE c.is_active = 1
              AND c.market_cap IS NOT NULL AND c.market_cap > 0
              AND c.shares_outstanding IS NOT NULL AND c.shares_outstanding > 0
            ORDER BY b.bar_date ASC, b.symbol ASC
            """,
            conn,
        )
        aux_bars = _load_aux_market_bars(conn)
        vx_term = _load_vx_term_structure(conn)

    bars_df["bar_date"] = pd.to_datetime(bars_df["bar_date"])
    raw_rows = len(bars_df)

    # Pivot into wide aligned float32 matrices
    symbols = list(const_df.index)
    open_df = bars_df.pivot(index="bar_date", columns="symbol", values="open").reindex(columns=symbols).astype(np.float32)
    high_df = bars_df.pivot(index="bar_date", columns="symbol", values="high").reindex(columns=symbols).astype(np.float32)
    low_df = bars_df.pivot(index="bar_date", columns="symbol", values="low").reindex(columns=symbols).astype(np.float32)
    close_df = bars_df.pivot(index="bar_date", columns="symbol", values="close").reindex(columns=symbols).astype(np.float32)
    raw_vol_df = bars_df.pivot(index="bar_date", columns="symbol", values="volume").reindex(columns=symbols).astype(np.float32)

    # Detect and drop partial trailing intraday bars (< 50% of trailing 20d median total volume)
    daily_tot_vol = raw_vol_df.sum(axis=1)
    dropped_dates: list[str] = []
    while len(daily_tot_vol) > 25:
        trailing_med = float(daily_tot_vol.iloc[-21:-1].median())
        last_vol = float(daily_tot_vol.iloc[-1])
        if trailing_med > 0 and last_vol < 0.5 * trailing_med:
            bad_dt = daily_tot_vol.index[-1]
            dropped_dates.append(f"{bad_dt.strftime('%Y-%m-%d')} (vol={last_vol:,.0f} vs med20={trailing_med:,.0f})")
            daily_tot_vol = daily_tot_vol.iloc[:-1]
            open_df = open_df.iloc[:-1]
            high_df = high_df.iloc[:-1]
            low_df = low_df.iloc[:-1]
            close_df = close_df.iloc[:-1]
            raw_vol_df = raw_vol_df.iloc[:-1]
        else:
            break

    # Clean zero/negative volume for ratio features while keeping close prices intact
    zero_vol_count = int((raw_vol_df <= 0).sum().sum())
    vol_clean = raw_vol_df.where(raw_vol_df > 0, np.nan)
    close_df = close_df.where(close_df > 0, np.nan)

    # Extreme 1-day return audit (> 50% move)
    ret1 = close_df.pct_change(fill_method=None)
    extreme_moves = int((ret1.abs() > 0.50).sum().sum())

    audit_info = {
        "raw_bar_rows": raw_rows,
        "clean_trading_days": len(close_df),
        "n_constituents": len(symbols),
        "start_date": close_df.index[0].strftime("%Y-%m-%d"),
        "end_date": close_df.index[-1].strftime("%Y-%m-%d"),
        "dropped_partial_dates": dropped_dates,
        "zero_volume_bars_masked": zero_vol_count,
        "extreme_1d_moves_gt_50pct": extreme_moves,
        "aux_symbols": {k: (v.index[0].strftime("%Y-%m-%d"), v.index[-1].strftime("%Y-%m-%d"), len(v)) for k, v in aux_bars.items()},
        "vx_term_range": (
            vx_term.index[0].strftime("%Y-%m-%d") if not vx_term.empty else None,
            vx_term.index[-1].strftime("%Y-%m-%d") if not vx_term.empty else None,
            len(vx_term),
        ),
    }
    logger.info("Data Audit: %s", audit_info)

    panel = MarketPanel(
        dates=close_df.index,
        symbols=symbols,
        open=open_df,
        high=high_df,
        low=low_df,
        close=close_df,
        volume=vol_clean,
        raw_volume=raw_vol_df,
        constituents=const_df,
        sector_series=const_df["sector"],
        aux_bars=aux_bars,
        vx_term=vx_term,
        audit_info=audit_info,
    )
    with cache_file.open("wb") as fh:
        pickle.dump(panel, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return panel


def compute_forward_targets(
    close_df: pd.DataFrame,
    sector_series: pd.Series,
    horizons: list[int] | None = None,
    lag_days: int = 1,
) -> dict[int, dict[str, pd.DataFrame]]:
    """Compute strictly future forward return targets with execution lag.

    For signal at close[t], with lag_days=1, entry is close[t+1] and exit is close[t+1+H].
    We also return unlagged raw_close_to_close close[t+H]/close[t]-1 for comparison.
    """
    if horizons is None:
        horizons = PRIMARY_HORIZONS

    close64 = close_df.astype(np.float64)
    trailing_vol_63 = close64.pct_change(fill_method=None).rolling(63, min_periods=30).std() * np.sqrt(252.0)
    trailing_vol_63 = trailing_vol_63.clip(lower=0.05)

    targets: dict[int, dict[str, pd.DataFrame]] = {}
    for h in horizons:
        entry = close64.shift(-lag_days)
        exit_px = close64.shift(-(lag_days + h))
        fwd_ret = (exit_px / entry - 1.0).astype(np.float32)

        fwd_ret_nolag = (close64.shift(-h) / close64 - 1.0).astype(np.float32)

        # Cross-sectional excess return (market neutral)
        xsec_mean = fwd_ret.mean(axis=1)
        fwd_excess = fwd_ret.sub(xsec_mean, axis=0).astype(np.float32)

        # Sector-neutral forward return
        sec_means = fwd_ret.T.groupby(sector_series).transform("mean").T
        fwd_sec_neutral = (fwd_ret - sec_means).astype(np.float32)

        # Vol-adjusted excess return (for stable ML training loss)
        fwd_vol_adj = (fwd_excess / trailing_vol_63).astype(np.float32)

        targets[h] = {
            "fwd_ret": fwd_ret,
            "fwd_ret_nolag": fwd_ret_nolag,
            "fwd_excess": fwd_excess,
            "fwd_sec_neutral": fwd_sec_neutral,
            "fwd_vol_adj": fwd_vol_adj,
        }
    return targets
