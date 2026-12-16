"""Experiment 4: Aggregate Market Timing, Tail-Risk & Volatility/VX-Futures Fusion."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.mixture import GaussianMixture

from .data import PRIMARY_HORIZONS, RESULTS_DIR, load_panel
from .features import build_feature_bundle
from .validation import (
    benjamini_hochberg,
    deflated_sharpe_ratio,
    newey_west_tstat,
)

logger = logging.getLogger("sp500_flow.exp4")


def _block_bootstrap_sharpe_diff_pval(
    strat_ret: np.ndarray,
    bench_ret: np.ndarray,
    block_len: int = 21,
    n_boot: int = 1000,
    seed: int = 42,
) -> float:
    """Stationary/moving block bootstrap p-value for H0: Sharpe(strat) <= Sharpe(bench)."""
    n = len(strat_ret)
    if n < block_len * 3:
        return np.nan
    obs_diff = (np.mean(strat_ret) / (np.std(strat_ret, ddof=1) + 1e-12) - np.mean(bench_ret) / (np.std(bench_ret, ddof=1) + 1e-12)) * np.sqrt(252.0)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_len))
    # Center both series under null? Better: bootstrap paired blocks and compute centered diff
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, n - block_len + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_len) for s in starts])[:n]
        rs = strat_ret[idx]
        rb = bench_ret[idx]
        d_b = (np.mean(rs) / (np.std(rs, ddof=1) + 1e-12) - np.mean(rb) / (np.std(rb, ddof=1) + 1e-12)) * np.sqrt(252.0)
        diffs[b] = d_b - obs_diff
    return float(np.mean(diffs >= obs_diff))


def _build_aggregate_market_features(panel, bundle) -> tuple[pd.Series, pd.DataFrame]:
    """Construct strictly causal market-wide flow, breadth, spectral, and price features."""
    close = panel.close.astype(np.float64)
    vol = panel.volume.astype(np.float64)
    ret_1d = close.pct_change(fill_method=None)
    dollar_vol = close * vol

    # Causal equal-weight & dollar-vol-weighted S&P 500 index
    mkt_ret_ew = ret_1d.mean(axis=1).fillna(0.0)
    mkt_close_ew = (1.0 + mkt_ret_ew).cumprod()

    sample_dates = next(iter(bundle.features.values())).index
    agg = pd.DataFrame(index=sample_dates, dtype=np.float64)

    for w in (5, 21, 63, 126, 252):
        ntg = bundle.features[f"f1_net_to_gross_{w}"]
        agg[f"mkt_ntg_mean_{w}"] = ntg.mean(axis=1)
        agg[f"mkt_ntg_breadth_{w}"] = (ntg > 0).sum(axis=1) / ntg.notna().sum(axis=1).replace(0, np.nan)
        agg[f"mkt_ntg_disp_{w}"] = ntg.std(axis=1)
        agg[f"mkt_ntg_skew_{w}"] = ntg.skew(axis=1)

    for w in (5, 21, 63):
        agg[f"mkt_vol_ratio_{w}"] = bundle.features[f"f1_rel_vol_ratio_{w}"].mean(axis=1)

    # Flow TRIN analog & Flow concentration (top-25 dollar volume share)
    tot_dvol = dollar_vol.sum(axis=1).replace(0.0, np.nan)
    top25_share = dollar_vol.apply(lambda r: r.nlargest(25).sum(), axis=1) / tot_dvol
    agg["mkt_flow_conc_21"] = top25_share.rolling(21, min_periods=10).mean().loc[sample_dates]
    agg["mkt_flow_conc_63"] = top25_share.rolling(63, min_periods=30).mean().loc[sample_dates]

    # Divergence breadth: bearish (ret > 0 & ntg < 0) vs bullish (ret < 0 & ntg > 0)
    ntg21 = bundle.features["f1_net_to_gross_21"]
    ret21 = bundle.features["f4_ret_21"]
    valid21 = ntg21.notna() & ret21.notna()
    n_val = valid21.sum(axis=1).replace(0, np.nan)
    agg["mkt_div_bear_21"] = ((ret21 > 0.01) & (ntg21 < -0.05)).sum(axis=1) / n_val
    agg["mkt_div_bull_21"] = ((ret21 < -0.01) & (ntg21 > 0.05)).sum(axis=1) / n_val

    # VWAP breadth & CMF breadth
    agg["mkt_vwap_breadth_126"] = (bundle.features["f2_vwap_dist_126"] > 0).sum(axis=1) / bundle.features["f2_vwap_dist_126"].notna().sum(axis=1).replace(0, np.nan)
    agg["mkt_cmf_mean_63"] = bundle.features["f2_cmf_63"].mean(axis=1)
    agg["mkt_bvc_mean_63"] = bundle.features["f2_bvc_ntg_63"].mean(axis=1)
    agg["mkt_amihud_mean_63"] = bundle.features["f2_amihud_63"].mean(axis=1)
    agg["mkt_amihud_delta"] = bundle.features["f2_amihud_delta_21_126"].mean(axis=1)

    # Spectral Flow Absorption Ratio
    spec = bundle.mkt_spectral.reindex(sample_dates)
    agg["mkt_absorption_pc1"] = spec["flow_absorption_pc1"]
    agg["mkt_absorption_pc1_3"] = spec["flow_absorption_pc1_3"]
    agg["mkt_abs_pc1_chg_63"] = spec["flow_absorption_pc1"] - bundle.mkt_spectral["flow_absorption_pc1"].shift(63).reindex(sample_dates)

    # Pure Price & Volatility controls on market proxy
    for w in (21, 63, 126, 252):
        agg[f"mkt_px_ret_{w}"] = (mkt_close_ew / mkt_close_ew.shift(w) - 1.0).loc[sample_dates]
        agg[f"mkt_px_vol_{w}"] = (mkt_ret_ew.rolling(w, min_periods=10).std() * np.sqrt(252.0)).loc[sample_dates]
    agg["mkt_px_dd_252"] = (mkt_close_ew / mkt_close_ew.rolling(252, min_periods=100).max() - 1.0).loc[sample_dates]

    return mkt_close_ew, agg


def _eval_timing_strategy(
    daily_pos: pd.Series,
    daily_mkt_ret: pd.Series,
    cost_bps: float = 5.0,
) -> dict[str, float]:
    """Evaluate daily-lagged market timing strategy with transaction costs."""
    common = daily_pos.index.intersection(daily_mkt_ret.index)
    pos = daily_pos.loc[common].fillna(1.0).clip(0.0, 1.5)
    mkt = daily_mkt_ret.loc[common].fillna(0.0)
    # Apply 1-day execution lag
    pos_lag = pos.shift(1).fillna(1.0)
    turnover = pos_lag.diff().abs().fillna(0.0)
    strat = pos_lag * mkt - (cost_bps / 10000.0) * turnover

    def _stats(r: pd.Series) -> dict[str, float]:
        arr = r.values
        ann_ret = float((np.prod(1.0 + np.clip(arr, -0.95, 5.0)) ** (252.0 / len(arr))) - 1.0)
        ann_vol = float(np.std(arr, ddof=1) * np.sqrt(252.0))
        sharpe = float((np.mean(arr) / np.std(arr, ddof=1)) * np.sqrt(252.0)) if np.std(arr, ddof=1) > 1e-12 else 0.0
        eq = np.cumprod(1.0 + np.clip(arr, -0.95, 5.0))
        max_dd = float(np.min(eq / np.maximum.accumulate(eq) - 1.0))
        calmar = ann_ret / abs(max_dd) if max_dd < -1e-6 else 0.0
        return {"ann_ret_pct": ann_ret * 100.0, "ann_vol_pct": ann_vol * 100.0, "sharpe": sharpe, "max_dd_pct": max_dd * 100.0, "calmar": calmar}

    st_s = _stats(strat)
    st_b = _stats(mkt)
    pval_boot = _block_bootstrap_sharpe_diff_pval(strat.values, mkt.values, block_len=21, n_boot=800)
    return {
        "strat_ann_ret_pct": st_s["ann_ret_pct"],
        "strat_ann_vol_pct": st_s["ann_vol_pct"],
        "strat_sharpe": st_s["sharpe"],
        "strat_max_dd_pct": st_s["max_dd_pct"],
        "strat_calmar": st_s["calmar"],
        "bench_ann_ret_pct": st_b["ann_ret_pct"],
        "bench_sharpe": st_b["sharpe"],
        "bench_max_dd_pct": st_b["max_dd_pct"],
        "sharpe_diff": st_s["sharpe"] - st_b["sharpe"],
        "boot_pval": pval_boot,
        "dsr": deflated_sharpe_ratio(strat.values, n_trials=12),
        "avg_exposure": float(pos_lag.mean()),
    }


def run_exp4(use_cache: bool = True) -> dict[str, Any]:
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_panel(use_cache=use_cache)
    bundle = build_feature_bundle(panel, use_cache=use_cache)

    mkt_close, agg = _build_aggregate_market_features(panel, bundle)
    mkt_ret_1d = mkt_close.pct_change(fill_method=None).fillna(0.0)
    sample_dates = agg.index
    valid_dates = sample_dates[sample_dates >= "1997-06-01"]
    agg_v = agg.loc[valid_dates]

    flow_cols = [c for c in agg_v.columns if not c.startswith("mkt_px_")]
    price_cols = [c for c in agg_v.columns if c.startswith("mkt_px_")]

    # 1. Univariate Market-Wide Timing & Tail-Risk Correlation Audit
    uni_rows: list[dict[str, Any]] = []
    for h in PRIMARY_HORIZONS:
        # Forward market return & forward realized volatility & forward max drawdown (with 1d lag)
        fwd_ret = (mkt_close.shift(-(1 + h)) / mkt_close.shift(-1) - 1.0).reindex(valid_dates)
        # Forward min return (drawdown inside [t+1, t+1+h])
        fwd_min_dd = pd.Series(np.nan, index=valid_dates)
        fwd_rvol = pd.Series(np.nan, index=valid_dates)
        px_vals = mkt_close.values
        r_vals = mkt_ret_1d.values
        d_to_pos = {d: i for i, d in enumerate(mkt_close.index)}
        for dt in valid_dates:
            p = d_to_pos[dt] + 1
            if p + h < len(px_vals):
                win_px = px_vals[p + 1 : p + 1 + h] / px_vals[p] - 1.0
                fwd_min_dd.loc[dt] = float(np.min(win_px))
                fwd_rvol.loc[dt] = float(np.std(r_vals[p + 1 : p + 1 + h], ddof=1) * np.sqrt(252.0))

        max_lag = max(1, int(np.ceil(h / 5.0)))
        for col in sorted(agg_v.columns):
            x = agg_v[col]
            ok = x.notna() & fwd_ret.notna()
            if ok.sum() < 100:
                continue
            xv = x[ok].values
            yv = fwd_ret[ok].values
            dv = fwd_min_dd[ok].values
            vv = fwd_rvol[ok].values

            # Standardized product for HAC t-stat of correlation
            xz = (xv - xv.mean()) / (xv.std() + 1e-12)
            yz = (yv - yv.mean()) / (yv.std() + 1e-12)
            dz = (dv - dv.mean()) / (dv.std() + 1e-12)
            vz = (vv - vv.mean()) / (vv.std() + 1e-12)

            nw_ret = newey_west_tstat(xz * yz, max_lag=max_lag)
            nw_dd = newey_west_tstat(xz * dz, max_lag=max_lag)
            nw_vol = newey_west_tstat(xz * vz, max_lag=max_lag)
            uni_rows.append(
                {
                    "horizon": h,
                    "feature": col,
                    "group": "Price_Vol" if col in price_cols else "Flow_Spectral",
                    "corr_fwd_ret": nw_ret["mean"],
                    "hac_t_ret": nw_ret["t_stat"],
                    "p_ret": nw_ret["p_value"],
                    "corr_fwd_max_dd": nw_dd["mean"],
                    "hac_t_dd": nw_dd["t_stat"],
                    "corr_fwd_vol": nw_vol["mean"],
                    "hac_t_vol": nw_vol["t_stat"],
                }
            )
    uni_df = pd.DataFrame(uni_rows)
    uni_df["fdr_q_ret"] = benjamini_hochberg(uni_df["p_ret"].values)
    uni_df.to_csv(RESULTS_DIR / "exp4_macro_univariate.csv", index=False)

    # 2. Purged Walk-Forward Market Timing Strategies (2003-2026)
    timing_rows: list[dict[str, Any]] = []
    timing_series: dict[str, pd.Series] = {"Market_EW": mkt_ret_1d.loc["2003-01-01":]}

    date_to_pos = {d: i for i, d in enumerate(mkt_close.index)}
    v_pos = np.array([date_to_pos[d] for d in valid_dates])

    # Volatility-targeted baseline (12% target ann vol, capped [0.25, 1.25], strictly causal)
    vol_target_pos = (0.12 / agg_v["mkt_px_vol_21"].clip(lower=0.06)).clip(0.25, 1.25)
    vol_target_daily = vol_target_pos.reindex(mkt_close.index).ffill().loc["2003-01-01":]
    bt_vt = _eval_timing_strategy(vol_target_daily, mkt_ret_1d.loc["2003-01-01":], cost_bps=5.0)
    timing_rows.append({"horizon": 0, "strategy": "Vol_Target_12pct_Only", **bt_vt})

    for h in (21, 63, 126, 252):
        fwd_ret = (mkt_close.shift(-(1 + h)) / mkt_close.shift(-1) - 1.0).reindex(valid_dates)
        # Forward Sharpe proxy = fwd_ret / trailing_vol
        fwd_sharpe_y = fwd_ret / agg_v["mkt_px_vol_21"].clip(lower=0.06)

        for label, cols in [("Price_Vol_Only", price_cols), ("Flow_Only", flow_cols), ("Flow_Plus_Price", flow_cols + price_cols)]:
            X_all = agg_v[cols].copy()
            oos_pred = pd.Series(np.nan, index=valid_dates)
            purge_days = h + 3

            for yr in range(2003, 2027):
                te_mask = valid_dates.year == yr
                if not te_mask.any():
                    continue
                first_te_pos = int(v_pos[np.where(te_mask)[0][0]])
                tr_mask = (v_pos <= first_te_pos - purge_days) & X_all.notna().all(axis=1).values & fwd_sharpe_y.notna().values
                if tr_mask.sum() < 80:
                    continue
                X_tr = X_all.values[tr_mask]
                y_tr = fwd_sharpe_y.values[tr_mask]
                mu = X_tr.mean(axis=0)
                sd = np.where(X_tr.std(axis=0) < 1e-8, 1.0, X_tr.std(axis=0))
                X_tr_z = np.clip((X_tr - mu) / sd, -4.0, 4.0)

                X_te = X_all.values[te_mask]
                X_te_z = np.clip((np.nan_to_num(X_te, nan=0.0) - mu) / sd, -4.0, 4.0)

                reg = Ridge(alpha=100.0).fit(X_tr_z, y_tr)
                oos_pred.loc[valid_dates[te_mask]] = reg.predict(X_te_z)

            # Map OOS predicted score to exposure weight [0.25, 1.25] using causal expanding percentile
            oos_valid = oos_pred.dropna()
            exp_rank = oos_valid.expanding(min_periods=20).rank(pct=True)
            pos_weekly = (0.25 + exp_rank).clip(0.25, 1.25)
            pos_daily = pos_weekly.reindex(mkt_close.index).ffill().loc["2003-01-01":].fillna(1.0)
            bt = _eval_timing_strategy(pos_daily, mkt_ret_1d.loc["2003-01-01":], cost_bps=5.0)
            timing_rows.append({"horizon": h, "strategy": f"Ridge_{label}", **bt})

            # Also save daily strategy return for H=63 & H=126 plotting
            if h in (63, 126):
                pos_lag = pos_daily.shift(1).fillna(1.0)
                to = pos_lag.diff().abs().fillna(0.0)
                timing_series[f"H{h}_{label}"] = pos_lag * mkt_ret_1d.loc["2003-01-01":] - 0.0005 * to

    # Also test Causal 3-State Flow-Vol GMM Defensive Regime Filter (reduce exposure to 0.35 in crisis regime)
    gmm_cols = ["mkt_absorption_pc1", "mkt_ntg_breadth_63", "mkt_px_vol_21", "mkt_amihud_mean_63"]
    gmm_pos_weekly = pd.Series(1.0, index=valid_dates)
    for yr in range(2003, 2027):
        te_mask = valid_dates.year == yr
        if not te_mask.any():
            continue
        first_te_pos = int(v_pos[np.where(te_mask)[0][0]])
        tr_mask = (v_pos <= first_te_pos - 25) & agg_v[gmm_cols].notna().all(axis=1).values
        if tr_mask.sum() < 80:
            continue
        X_tr = agg_v[gmm_cols].values[tr_mask]
        mu = X_tr.mean(axis=0)
        sd = np.where(X_tr.std(axis=0) < 1e-8, 1.0, X_tr.std(axis=0))
        gmm = GaussianMixture(n_components=3, covariance_type="diag", reg_covar=1e-2, random_state=42).fit((X_tr - mu) / sd)
        # Identify highest-volatility regime causally on training set
        tr_states = gmm.predict((X_tr - mu) / sd)
        vol_idx = gmm_cols.index("mkt_px_vol_21")
        state_vols = [X_tr[tr_states == k, vol_idx].mean() if np.any(tr_states == k) else 0.0 for k in range(3)]
        high_vol_k = int(np.argmax(state_vols))
        X_te = np.nan_to_num(agg_v[gmm_cols].values[te_mask], nan=0.0)
        prob_crisis = gmm.predict_proba((X_te - mu) / sd)[:, high_vol_k]
        gmm_pos_weekly.loc[valid_dates[te_mask]] = 1.0 - 0.65 * prob_crisis

    gmm_daily = gmm_pos_weekly.reindex(mkt_close.index).ffill().loc["2003-01-01":].fillna(1.0)
    bt_gmm = _eval_timing_strategy(gmm_daily, mkt_ret_1d.loc["2003-01-01":], cost_bps=5.0)
    timing_rows.append({"horizon": 63, "strategy": "GMM_FlowVol_Defensive", **bt_gmm})
    pos_lag_g = gmm_daily.shift(1).fillna(1.0)
    timing_series["GMM_Defensive"] = pos_lag_g * mkt_ret_1d.loc["2003-01-01":] - 0.0005 * pos_lag_g.diff().abs().fillna(0.0)

    timing_df = pd.DataFrame(timing_rows)
    timing_df.to_csv(RESULTS_DIR / "exp4_market_timing.csv", index=False)
    pd.DataFrame(timing_series).to_csv(RESULTS_DIR / "exp4_timing_series.csv")
    agg_v[["mkt_absorption_pc1", "mkt_ntg_breadth_63", "mkt_px_dd_252", "mkt_px_vol_21"]].to_csv(
        RESULTS_DIR / "exp4_macro_indicators.csv"
    )

    # 3. 2021-2026 Zero-Survivorship Live Fusion Test on SPY + VIX/VX-Futures
    spy_live_rows: list[dict[str, Any]] = []
    if "SPY" in panel.aux_bars and "^VIX" in panel.aux_bars and "^VIX3M" in panel.aux_bars and "^VVIX" in panel.aux_bars:
        spy_c = panel.aux_bars["SPY"]["close"]
        vix_c = panel.aux_bars["^VIX"]["close"]
        vix3m_c = panel.aux_bars["^VIX3M"]["close"]
        vvix_c = panel.aux_bars["^VVIX"]["close"]
        gld_c = panel.aux_bars.get("GLD", pd.DataFrame()).get("close", pd.Series(dtype=float))

        spy_r = spy_c.pct_change()
        vix_d = vix_c.diff()
        spy_vix_corr_20 = spy_r.rolling(20, min_periods=12).corr(vix_d)
        vix_spread_pct = ((vix3m_c - vix_c) / vix_c) * 100.0
        vx_c = panel.vx_term["vx_contango_pct"] if not panel.vx_term.empty else pd.Series(dtype=float)

        live_df = pd.DataFrame(
            {
                "vix_level": vix_c,
                "vix_spread_pct": vix_spread_pct,
                "vvix_level": vvix_c,
                "spy_vix_corr_20": spy_vix_corr_20,
                "vx_contango_pct": vx_c,
                "spy_ret_21": spy_c.pct_change(21),
                "spy_vol_21": spy_r.rolling(21).std() * np.sqrt(252.0),
            }
        )
        if not gld_c.empty:
            live_df["gld_spy_63"] = gld_c.pct_change(63) - spy_c.pct_change(63)

        # Merge S&P 500 flow indicators (forward-fill weekly to daily, strictly causal)
        flow_live = agg[["mkt_ntg_breadth_63", "mkt_ntg_mean_63", "mkt_absorption_pc1", "mkt_div_bear_21", "mkt_amihud_mean_63"]].reindex(live_df.index).ffill()
        live_all = pd.concat([live_df, flow_live], axis=1).loc["2021-11-01":"2026-12-14"].dropna()

        vol_cols_l = [c for c in live_df.columns if c in live_all.columns]
        flow_cols_l = [c for c in flow_live.columns if c in live_all.columns]

        for h in (5, 21, 63):
            fwd_spy = (spy_c.shift(-(1 + h)) / spy_c.shift(-1) - 1.0).reindex(live_all.index)
            # Univariate correlations in 2021-2026 zero-survivorship sample
            for col in live_all.columns:
                ok = fwd_spy.notna() & live_all[col].notna()
                if ok.sum() < 100:
                    continue
                xv = live_all.loc[ok, col].values
                yv = fwd_spy.loc[ok].values
                xz = (xv - xv.mean()) / (xv.std() + 1e-12)
                yz = (yv - yv.mean()) / (yv.std() + 1e-12)
                nw = newey_west_tstat(xz * yz, max_lag=h)
                spy_live_rows.append(
                    {
                        "mode": "univariate_corr",
                        "horizon": h,
                        "feature_or_model": col,
                        "corr_or_sharpe": nw["mean"],
                        "hac_t": nw["t_stat"],
                        "p_value": nw["p_value"],
                        "n_obs": int(ok.sum()),
                    }
                )

            # Purged walk-forward Ridge on SPY (start OOS at 2023-07-01 after ~1.6y warmup)
            split_dt = pd.Timestamp("2023-07-01")
            for tag, cols in [("VolMacro_Only", vol_cols_l), ("Flow_Only", flow_cols_l), ("Fusion_Flow_VolMacro", vol_cols_l + flow_cols_l)]:
                oos_p = pd.Series(np.nan, index=live_all.index)
                eval_dates = live_all.index[live_all.index >= split_dt]
                # Refit every 21 trading days with strict purge gap h+2
                for i in range(0, len(eval_dates), 21):
                    dt_start = eval_dates[i]
                    dt_end = eval_dates[min(len(eval_dates) - 1, i + 20)]
                    pos_start = live_all.index.get_loc(dt_start)
                    tr_end = pos_start - (h + 2)
                    if tr_end < 150:
                        continue
                    X_tr = live_all[cols].iloc[:tr_end].values
                    y_tr = fwd_spy.iloc[:tr_end].values
                    ok = np.isfinite(y_tr)
                    if ok.sum() < 100:
                        continue
                    mu = X_tr[ok].mean(axis=0)
                    sd = np.where(X_tr[ok].std(axis=0) < 1e-8, 1.0, X_tr[ok].std(axis=0))
                    m = Ridge(alpha=50.0).fit(np.clip((X_tr[ok] - mu) / sd, -4, 4), y_tr[ok])
                    te_slice = live_all.loc[dt_start:dt_end, cols].values
                    oos_p.loc[dt_start:dt_end] = m.predict(np.clip((te_slice - mu) / sd, -4, 4))

                oos_v = oos_p.dropna()
                if len(oos_v) > 100:
                    exp_rk = oos_v.expanding(min_periods=20).rank(pct=True)
                    pos_spy = (0.25 + exp_rk).clip(0.25, 1.25)
                    bt_spy = _eval_timing_strategy(pos_spy, spy_r.reindex(pos_spy.index), cost_bps=3.0)
                    spy_live_rows.append(
                        {
                            "mode": "walk_forward_spy",
                            "horizon": h,
                            "feature_or_model": tag,
                            "corr_or_sharpe": bt_spy["strat_sharpe"],
                            "hac_t": bt_spy["sharpe_diff"],  # store Sharpe diff vs SPY B&H
                            "p_value": bt_spy["boot_pval"],
                            "n_obs": len(oos_v),
                            "bench_sharpe": bt_spy["bench_sharpe"],
                            "strat_max_dd_pct": bt_spy["strat_max_dd_pct"],
                            "bench_max_dd_pct": bt_spy["bench_max_dd_pct"],
                        }
                    )

    spy_live_df = pd.DataFrame(spy_live_rows)
    spy_live_df.to_csv(RESULTS_DIR / "exp4_spy_vx_fusion.csv", index=False)

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "top_macro_signals": uni_df.sort_values("hac_t_ret", key=lambda s: s.abs(), ascending=False)
        .head(12)[["horizon", "feature", "corr_fwd_ret", "hac_t_ret", "fdr_q_ret", "corr_fwd_max_dd", "hac_t_dd"]]
        .to_dict(orient="records"),
        "timing_strategies": timing_df[
            ["horizon", "strategy", "strat_sharpe", "bench_sharpe", "sharpe_diff", "strat_max_dd_pct", "bench_max_dd_pct", "boot_pval", "dsr"]
        ].to_dict(orient="records"),
        "spy_vx_fusion": spy_live_df[spy_live_df["mode"] == "walk_forward_spy"].to_dict(orient="records") if not spy_live_df.empty else [],
    }
    with (RESULTS_DIR / "exp4_summary.json").open("w") as fh:
        json.dump(summary, fh, indent=2, default=str)

    logger.info("Experiment 4 completed in %.1fs", time.time() - t0)
    return summary
