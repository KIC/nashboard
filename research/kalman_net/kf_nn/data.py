"""Read-only SQLite data loader, quality auditor, and causal sector index builder."""

from __future__ import annotations

import logging
import pickle
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import CACHE_DIR, RESEARCH_DIR, load_config

logger = logging.getLogger("kf_nn.data")


@dataclass
class ResearchData:
    dates: pd.DatetimeIndex
    symbols: list[str]
    sectors: list[str]
    sector_map: pd.Series  # symbol -> sector
    constituents: pd.DataFrame
    # Stock-level float64 panels (T x N_stocks)
    close: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    volume: pd.DataFrame  # NaN where raw volume <= 0
    log_price: pd.DataFrame
    log_ret: pd.DataFrame
    # Causal 11 GICS sector indices (T x 11)
    sec_log_ret_ew: pd.DataFrame
    sec_log_price_ew: pd.DataFrame
    sec_log_ret_dvw: pd.DataFrame
    sec_log_price_dvw: pd.DataFrame
    # Lagged sector dollar-volume share (T x 11, sums to 1, strictly causal shift(1))
    sec_dvol_weights: pd.DataFrame
    # Equal-weight & DVW aggregate market log-return (T,)
    mkt_log_ret_ew: pd.Series
    mkt_log_ret_dvw: pd.Series
    # Auxiliary market bars (SPY, ^GSPC, ^VIX, ^VIX3M, ^VVIX, XLC, XLK)
    aux_bars: dict[str, pd.DataFrame]
    vx_term: pd.DataFrame
    # Trailing causal 63d average dollar volume per stock (for Top-200 large-cap eval)
    stock_dvol_63_lag: pd.DataFrame
    audit_info: dict[str, Any]


def _connect_ro(db_path: Path) -> sqlite3.Connection:
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found at {db_path}")
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)


def _load_vx_term_structure(conn: sqlite3.Connection) -> pd.DataFrame:
    rows = conn.execute(
        """
        SELECT expiry_date, trade_date, settle
        FROM vx_futures_bars
        ORDER BY trade_date ASC, expiry_date ASC
        """
    ).fetchall()
    by_td: dict[str, list[tuple[str, float]]] = {}
    for exp, td, settle in rows:
        if exp > td and settle is not None and settle > 0:
            by_td.setdefault(td, []).append((exp, float(settle)))
    records = []
    for td in sorted(by_td):
        contracts = sorted(by_td[td], key=lambda x: x[0])
        if len(contracts) >= 2:
            m1, m2 = contracts[0][1], contracts[1][1]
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


def _load_aux_market_bars(conn: sqlite3.Connection, symbols: list[str]) -> dict[str, pd.DataFrame]:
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
            for col in ("open", "high", "low", "close", "volume"):
                df[col] = df[col].astype(np.float64)
            out[sym] = df
    return out


def causal_ewma_var_1d(r: np.ndarray, halflife: float, floor: float = 1e-10) -> np.ndarray:
    """Strictly causal EWMA of squared returns (second moment proxy, zero mean assumption).

    Uses lambda = 0.5**(1/halflife) with causal initialization from first valid obs.
    NaNs carry forward the last variance state without leaking future data.
    """
    n = len(r)
    out = np.full(n, np.nan, dtype=np.float64)
    lam = 0.5 ** (1.0 / halflife)
    alpha = 1.0 - lam
    state = np.nan
    for t in range(n):
        val = r[t]
        if np.isfinite(val):
            r2 = val * val
            if not np.isfinite(state):
                state = max(r2, floor)
            else:
                state = lam * state + alpha * r2
        if np.isfinite(state):
            out[t] = max(state, floor)
    return out


def causal_ewma_var_2d(r: np.ndarray, halflife: float, floor: float = 1e-10) -> np.ndarray:
    """Vectorized across columns (axis=1) strictly causal EWMA of squared returns."""
    t_len, n_col = r.shape
    out = np.full((t_len, n_col), np.nan, dtype=np.float64)
    lam = 0.5 ** (1.0 / halflife)
    alpha = 1.0 - lam
    state = np.full(n_col, np.nan, dtype=np.float64)
    for t in range(t_len):
        row = r[t]
        fin = np.isfinite(row)
        r2 = np.where(fin, row * row, 0.0)
        init_mask = fin & ~np.isfinite(state)
        upd_mask = fin & np.isfinite(state)
        state = np.where(init_mask, np.maximum(r2, floor), state)
        state = np.where(upd_mask, lam * state + alpha * r2, state)
        out[t] = np.where(np.isfinite(state), np.maximum(state, floor), np.nan)
    return out


def load_research_data(use_cache: bool = True, cfg: dict | None = None) -> ResearchData:
    """Load and audit SQLite market data strictly read-only."""
    if cfg is None:
        cfg = load_config()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / "research_data_v1.pkl"
    if use_cache and cache_file.exists():
        logger.info("Loading cached ResearchData from %s", cache_file)
        with cache_file.open("rb") as fh:
            return pickle.load(fh)

    db_path = (RESEARCH_DIR / cfg["data"]["db_path"]).resolve()
    logger.info("Opening database read-only: %s", db_path)
    with _connect_ro(db_path) as conn:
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
            SELECT b.symbol, b.bar_date, b.high, b.low, b.close, b.volume
            FROM sp500_daily_bars b
            JOIN sp500_constituents c ON c.symbol = b.symbol
            WHERE c.is_active = 1
              AND c.market_cap IS NOT NULL AND c.market_cap > 0
              AND c.shares_outstanding IS NOT NULL AND c.shares_outstanding > 0
            ORDER BY b.bar_date ASC, b.symbol ASC
            """,
            conn,
        )
        aux_bars = _load_aux_market_bars(conn, cfg["data"]["aux_symbols"])
        vx_term = _load_vx_term_structure(conn)

    bars_df["bar_date"] = pd.to_datetime(bars_df["bar_date"])
    raw_rows = len(bars_df)
    symbols = list(const_df.index)

    high_df = bars_df.pivot(index="bar_date", columns="symbol", values="high").reindex(columns=symbols).astype(np.float64)
    low_df = bars_df.pivot(index="bar_date", columns="symbol", values="low").reindex(columns=symbols).astype(np.float64)
    close_df = bars_df.pivot(index="bar_date", columns="symbol", values="close").reindex(columns=symbols).astype(np.float64)
    raw_vol_df = bars_df.pivot(index="bar_date", columns="symbol", values="volume").reindex(columns=symbols).astype(np.float64)

    # Drop partial trailing intraday bars (< 50% of trailing 20d median total volume)
    daily_tot_vol = raw_vol_df.sum(axis=1)
    dropped_dates: list[str] = []
    while len(daily_tot_vol) > 25:
        trailing_med = float(daily_tot_vol.iloc[-21:-1].median())
        last_vol = float(daily_tot_vol.iloc[-1])
        if trailing_med > 0 and last_vol < 0.5 * trailing_med:
            bad_dt = daily_tot_vol.index[-1]
            dropped_dates.append(f"{bad_dt.strftime('%Y-%m-%d')} (vol={last_vol:,.0f} vs med20={trailing_med:,.0f})")
            daily_tot_vol = daily_tot_vol.iloc[:-1]
            high_df = high_df.iloc[:-1]
            low_df = low_df.iloc[:-1]
            close_df = close_df.iloc[:-1]
            raw_vol_df = raw_vol_df.iloc[:-1]
        else:
            break

    zero_vol_count = int((raw_vol_df <= 0).sum().sum())
    vol_clean = raw_vol_df.where(raw_vol_df > 0, np.nan)
    close_df = close_df.where(close_df > 0, np.nan)
    high_df = high_df.where(high_df > 0, np.nan)
    low_df = low_df.where(low_df > 0, np.nan)

    # Log-prices & log-returns in float64 (R3)
    log_price_df = np.log(close_df)
    log_ret_df = log_price_df.diff()
    # Simple returns for exact portfolio aggregation (clipped only for NaN/inf hygiene)
    simple_ret_df = np.expm1(log_ret_df.clip(lower=-0.95, upper=3.0))
    extreme_moves = int((simple_ret_df.abs() > 0.50).sum().sum())

    # Causal lagged 63d average dollar volume (zero static-shares lookahead!)
    dollar_vol = close_df * vol_clean
    stock_dvol_63_lag = dollar_vol.rolling(63, min_periods=20).mean().shift(1)

    # Build 11 causal GICS sector indices
    sector_map = const_df["sector"]
    sectors = sorted(sector_map.unique().tolist())
    dates = close_df.index

    sec_log_ret_ew = pd.DataFrame(index=dates, columns=sectors, dtype=np.float64)
    sec_log_ret_dvw = pd.DataFrame(index=dates, columns=sectors, dtype=np.float64)
    sec_dvol_sum_lag = pd.DataFrame(index=dates, columns=sectors, dtype=np.float64)

    for sec in sectors:
        cols = sector_map[sector_map == sec].index.tolist()
        r_sub = simple_ret_df[cols]
        # Equal-weight daily portfolio return
        ew_simple = r_sub.mean(axis=1)
        sec_log_ret_ew[sec] = np.log1p(ew_simple.clip(lower=-0.99))

        # Causally lagged 63d dollar-volume-weighted daily portfolio return
        w_sub = stock_dvol_63_lag[cols]
        w_valid = w_sub.where(r_sub.notna())
        w_sum = w_valid.sum(axis=1).replace(0.0, np.nan)
        dvw_simple = (r_sub * w_valid).sum(axis=1) / w_sum
        sec_log_ret_dvw[sec] = np.log1p(dvw_simple.clip(lower=-0.99))
        sec_dvol_sum_lag[sec] = w_sub.sum(axis=1)

    # Sector lagged dollar-volume weights (SPY proxy, sums to 1 across 11 sectors)
    tot_dvol_lag = sec_dvol_sum_lag.sum(axis=1).replace(0.0, np.nan)
    sec_dvol_weights = sec_dvol_sum_lag.div(tot_dvol_lag, axis=0).fillna(1.0 / len(sectors))

    # Cumulative log-prices (zero-anchored at start)
    sec_log_price_ew = sec_log_ret_ew.fillna(0.0).cumsum()
    sec_log_price_dvw = sec_log_ret_dvw.fillna(0.0).cumsum()

    # Aggregate equal-weight & DVW market log-return
    mkt_ew_simple = simple_ret_df.mean(axis=1)
    mkt_log_ret_ew = np.log1p(mkt_ew_simple.clip(lower=-0.99))
    w_all_valid = stock_dvol_63_lag.where(simple_ret_df.notna())
    mkt_dvw_simple = (simple_ret_df * w_all_valid).sum(axis=1) / w_all_valid.sum(axis=1).replace(0.0, np.nan)
    mkt_log_ret_dvw = np.log1p(mkt_dvw_simple.clip(lower=-0.99))

    # Check correlation of aggregate proxies vs SPY
    spy_corr_info: dict[str, float] = {}
    if "SPY" in aux_bars:
        spy_lr = np.log(aux_bars["SPY"]["close"]).diff()
        aligned = pd.concat(
            [spy_lr.rename("spy"), mkt_log_ret_ew.rename("ew"), mkt_log_ret_dvw.rename("dvw")],
            axis=1,
        ).dropna()
        if len(aligned) > 10:
            spy_corr_info["n_days"] = int(len(aligned))
            spy_corr_info["corr_ew_spy"] = float(aligned["spy"].corr(aligned["ew"]))
            spy_corr_info["corr_dvw_spy"] = float(aligned["spy"].corr(aligned["dvw"]))
            spy_corr_info["ratio_vol_dvw_to_spy"] = float(aligned["dvw"].std() / aligned["spy"].std())
            spy_corr_info["ratio_vol_ew_to_spy"] = float(aligned["ew"].std() / aligned["spy"].std())
            # Also check weighted sector portfolio vs SPY
            sec_w_ret = (sec_log_ret_dvw.apply(np.expm1) * sec_dvol_weights).sum(axis=1)
            sec_w_lr = np.log1p(sec_w_ret.clip(lower=-0.99))
            al2 = pd.concat([spy_lr.rename("spy"), sec_w_lr.rename("sec_dvw_port")], axis=1).dropna()
            spy_corr_info["corr_sec_dvw_port_spy"] = float(al2["spy"].corr(al2["sec_dvw_port"]))
            spy_corr_info["vol_ann_spy"] = float(aligned["spy"].std() * np.sqrt(252.0))
            spy_corr_info["vol_ann_dvw"] = float(aligned["dvw"].std() * np.sqrt(252.0))

    audit_info = {
        "raw_bar_rows": raw_rows,
        "clean_trading_days": int(len(dates)),
        "n_stocks": int(len(symbols)),
        "n_sectors": int(len(sectors)),
        "start_date": dates[0].strftime("%Y-%m-%d"),
        "end_date": dates[-1].strftime("%Y-%m-%d"),
        "dropped_partial_dates": dropped_dates,
        "zero_volume_bars_masked": zero_vol_count,
        "extreme_1d_moves_gt_50pct": extreme_moves,
        "aux_ranges": {
            k: (v.index[0].strftime("%Y-%m-%d"), v.index[-1].strftime("%Y-%m-%d"), int(len(v)))
            for k, v in aux_bars.items()
        },
        "vx_term_range": (
            vx_term.index[0].strftime("%Y-%m-%d") if not vx_term.empty else None,
            vx_term.index[-1].strftime("%Y-%m-%d") if not vx_term.empty else None,
            int(len(vx_term)),
        ),
        "spy_proxy_check": spy_corr_info,
    }
    logger.info("Data Audit: %s", audit_info)

    data = ResearchData(
        dates=dates,
        symbols=symbols,
        sectors=sectors,
        sector_map=sector_map,
        constituents=const_df,
        close=close_df,
        high=high_df,
        low=low_df,
        volume=vol_clean,
        log_price=log_price_df,
        log_ret=log_ret_df,
        sec_log_ret_ew=sec_log_ret_ew,
        sec_log_price_ew=sec_log_price_ew,
        sec_log_ret_dvw=sec_log_ret_dvw,
        sec_log_price_dvw=sec_log_price_dvw,
        sec_dvol_weights=sec_dvol_weights,
        mkt_log_ret_ew=mkt_log_ret_ew,
        mkt_log_ret_dvw=mkt_log_ret_dvw,
        aux_bars=aux_bars,
        vx_term=vx_term,
        stock_dvol_63_lag=stock_dvol_63_lag,
        audit_info=audit_info,
    )
    with cache_file.open("wb") as fh:
        pickle.dump(data, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return data


def compute_single_targets(
    y: np.ndarray,
    r: np.ndarray,
    ewma_var20: np.ndarray,
    h: int,
) -> dict[str, np.ndarray]:
    """Compute strictly future single-asset targets for loss/evaluation ONLY (R1).

    At index t, targets depend strictly on t+1..t+h.
    """
    n = len(y)
    rv_fwd = np.full(n, np.nan, dtype=np.float64)
    z_fwd = np.full(n, np.nan, dtype=np.float64)
    valid = np.zeros(n, dtype=bool)

    r2 = np.where(np.isfinite(r), r * r, np.nan)
    # Cumulative sums for O(T) window sums using NaN-safe check
    r_ok = np.isfinite(r).astype(np.int64)
    cs_ok = np.concatenate([[0], np.cumsum(r_ok)])
    cs_r2 = np.concatenate([[0.0], np.cumsum(np.where(np.isfinite(r2), r2, 0.0))])

    # For t, future window is [t+1, t+h] inclusive => slice [t+1 : t+h+1]
    if n > h:
        idx = np.arange(0, n - h)
        cnt = cs_ok[idx + h + 1] - cs_ok[idx + 1]
        ok = (cnt == h) & np.isfinite(ewma_var20[idx]) & np.isfinite(y[idx]) & np.isfinite(y[idx + h])
        rv_val = cs_r2[idx + h + 1] - cs_r2[idx + 1]
        denom = np.sqrt(h * np.maximum(ewma_var20[idx], 1e-10))
        z_val = np.clip((y[idx + h] - y[idx]) / denom, -5.0, 5.0)
        rv_fwd[idx[ok]] = np.maximum(rv_val[ok], 1e-10)
        z_fwd[idx[ok]] = z_val[ok]
        valid[idx[ok]] = True

    return {"rv_fwd": rv_fwd, "z_fwd": z_fwd, "valid": valid}


def compute_flip_labels(slope: np.ndarray, z_fwd: np.ndarray, h: int) -> np.ndarray:
    """Vectorized turning-point label: 1 if sign(slope) flips in (t, t+h] AND |z_fwd[t]| > 0.5.

    Strictly a target (never a feature). Computed using baseline/causal slope series.
    """
    n = len(slope)
    labels = np.full(n, np.nan, dtype=np.float64)
    if n <= h:
        return labels
    sgn = np.sign(np.where(np.isfinite(slope), slope, 0.0))
    fin = np.isfinite(slope).astype(np.int64)
    pos = (sgn > 0).astype(np.int64)
    neg = (sgn < 0).astype(np.int64)

    cs_fin = np.concatenate([[0], np.cumsum(fin)])
    cs_pos = np.concatenate([[0], np.cumsum(pos)])
    cs_neg = np.concatenate([[0], np.cumsum(neg)])

    idx = np.arange(0, n - h)
    all_fin = (cs_fin[idx + h + 1] - cs_fin[idx + 1]) == h
    has_pos = (cs_pos[idx + h + 1] - cs_pos[idx + 1]) > 0
    has_neg = (cs_neg[idx + h + 1] - cs_neg[idx + 1]) > 0

    cur_s = sgn[idx]
    valid = all_fin & np.isfinite(z_fwd[idx]) & (cur_s != 0)
    flipped = ((cur_s > 0) & has_neg) | ((cur_s < 0) & has_pos)
    lbl = np.where(flipped & (np.abs(z_fwd[idx]) > 0.5), 1.0, 0.0)
    labels[idx[valid]] = lbl[valid]
    return labels


def compute_multi_dispersion_targets(r_mat: np.ndarray, h: int) -> dict[str, np.ndarray]:
    """Compute strictly future cross-sectional dispersion targets for N assets (R1).

    disp_fwd[t]     = mean_{k=1..h} std_i(r_i[t+k])
    disp_cum_fwd[t] = std_i(sum_{k=1..h} r_i[t+k]) / sqrt(h)
    """
    t_len, _ = r_mat.shape
    disp_fwd = np.full(t_len, np.nan, dtype=np.float64)
    disp_cum = np.full(t_len, np.nan, dtype=np.float64)

    daily_std = np.nanstd(r_mat, axis=1, ddof=1)
    for t in range(t_len - h):
        win = r_mat[t + 1 : t + h + 1]
        if not np.all(np.isfinite(win)):
            continue
        disp_fwd[t] = max(float(np.mean(daily_std[t + 1 : t + h + 1])), 1e-8)
        cum_r = np.sum(win, axis=0)
        disp_cum[t] = max(float(np.std(cum_r, ddof=1)) / np.sqrt(h), 1e-8)
    return {"disp_fwd": disp_fwd, "disp_cum_fwd": disp_cum}
