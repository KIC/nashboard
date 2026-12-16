"""Experiment 3: GICS Sector Rotation Forecasting using Sector Flow & Breadth."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge

from .data import RESULTS_DIR, load_panel
from .features import build_feature_bundle
from .validation import (
    benjamini_hochberg,
    compute_rank_ic_series,
    deflated_sharpe_ratio,
    newey_west_tstat,
    purged_expanding_splits,
    summarize_ic_series,
)

logger = logging.getLogger("sp500_flow.exp3")

SECTOR_HORIZONS = [10, 21, 63, 126, 252]


def _build_sector_indices_and_features(panel, bundle) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame], dict[str, str]]:
    """Build equal-weighted & dollar-vol-weighted 11 GICS sector indices and sector features."""
    close = panel.close.astype(np.float64)
    vol = panel.volume.astype(np.float64)
    ret_1d = close.pct_change(fill_method=None)
    dollar_vol = close * vol
    # Causal 63d average dollar volume lagged 1 day for sector value-weighting proxy
    dvol_lag = dollar_vol.rolling(63, min_periods=20).mean().shift(1)

    sectors = sorted(panel.sector_series.unique())
    sec_ret_ew = pd.DataFrame(index=panel.dates, columns=sectors, dtype=np.float64)
    sec_ret_vw = pd.DataFrame(index=panel.dates, columns=sectors, dtype=np.float64)
    sec_dvol_share = pd.DataFrame(index=panel.dates, columns=sectors, dtype=np.float64)

    tot_dvol = dollar_vol.sum(axis=1).replace(0.0, np.nan)
    for sec in sectors:
        cols = panel.sector_series[panel.sector_series == sec].index.tolist()
        r_sub = ret_1d[cols]
        sec_ret_ew[sec] = r_sub.mean(axis=1)
        w_sub = dvol_lag[cols]
        w_sum = w_sub.where(r_sub.notna()).sum(axis=1).replace(0.0, np.nan)
        sec_ret_vw[sec] = (r_sub * w_sub).sum(axis=1) / w_sum
        sec_dvol_share[sec] = dollar_vol[cols].sum(axis=1) / tot_dvol

    sec_close_ew = (1.0 + sec_ret_ew.fillna(0.0)).cumprod()
    sec_close_vw = (1.0 + sec_ret_vw.fillna(0.0)).cumprod()

    # Aggregate stock-level weekly features by sector
    sample_dates = next(iter(bundle.features.values())).index
    sec_feats: dict[str, pd.DataFrame] = {}
    sec_fgroup: dict[str, str] = {}

    def _agg_mean(feat_name: str, out_name: str, grp: str) -> None:
        fdf = bundle.features[feat_name]
        agg = pd.DataFrame(index=sample_dates, columns=sectors, dtype=np.float64)
        for sec in sectors:
            cols = panel.sector_series[panel.sector_series == sec].index.tolist()
            agg[sec] = fdf[cols].mean(axis=1)
        sec_feats[out_name] = agg
        sec_fgroup[out_name] = grp

    for w in (5, 10, 21, 63, 126, 252):
        _agg_mean(f"f1_net_to_gross_{w}", f"sec_ntg_{w}", "Flow")
        if f"f1_vol_wret_{w}" in bundle.features:
            _agg_mean(f"f1_vol_wret_{w}", f"sec_vwret_{w}", "Flow")
        if f"f1_rel_vol_ratio_{w}" in bundle.features:
            _agg_mean(f"f1_rel_vol_ratio_{w}", f"sec_vol_ratio_{w}", "Flow")

    for w in (21, 63, 126):
        _agg_mean(f"f2_cmf_{w}", f"sec_cmf_{w}", "Flow")
        _agg_mean(f"f2_bvc_ntg_{w}", f"sec_bvc_{w}", "Flow")
        _agg_mean(f"f2_vwap_dist_{w}", f"sec_vwap_dist_{w}", "Flow")
        _agg_mean(f"f1_up_down_vol_asym_{w}", f"sec_updn_asym_{w}", "Flow")

        # Intra-sector flow breadth (% stocks with positive ntg) & dispersion
        ntg_df = bundle.features[f"f1_net_to_gross_{w}"]
        brd = pd.DataFrame(index=sample_dates, columns=sectors, dtype=np.float64)
        disp = pd.DataFrame(index=sample_dates, columns=sectors, dtype=np.float64)
        for sec in sectors:
            cols = panel.sector_series[panel.sector_series == sec].index.tolist()
            sub = ntg_df[cols]
            brd[sec] = (sub > 0).sum(axis=1) / sub.notna().sum(axis=1).replace(0, np.nan)
            disp[sec] = sub.std(axis=1)
        sec_feats[f"sec_flow_breadth_{w}"] = brd
        sec_fgroup[f"sec_flow_breadth_{w}"] = "Flow"
        sec_feats[f"sec_flow_disp_{w}"] = disp
        sec_fgroup[f"sec_flow_disp_{w}"] = "Flow"

    # Sector dollar-volume market share & share rotation changes
    for w in (21, 63, 126):
        sh_ma = sec_dvol_share.rolling(w, min_periods=max(10, w // 2)).mean().loc[sample_dates]
        sec_feats[f"sec_dvol_share_{w}"] = sh_ma
        sec_fgroup[f"sec_dvol_share_{w}"] = "Flow"
        sec_feats[f"sec_dvol_share_chg_{w}"] = sh_ma - sec_dvol_share.rolling(252, min_periods=100).mean().loc[sample_dates]
        sec_fgroup[f"sec_dvol_share_chg_{w}"] = "Flow"

    # Sector flow-price divergence
    for w in (21, 63, 126):
        _agg_mean(f"f1_flow_price_div_{w}", f"sec_flow_div_{w}", "Flow")

    # Pure price & volatility controls on sector index
    for w in (5, 21, 63, 126, 252):
        sec_feats[f"sec_px_ret_{w}"] = (sec_close_ew / sec_close_ew.shift(w) - 1.0).loc[sample_dates]
        sec_fgroup[f"sec_px_ret_{w}"] = "Price"
    sec_feats["sec_px_mom_12_1"] = (sec_close_ew.shift(21) / sec_close_ew.shift(252) - 1.0).loc[sample_dates]
    sec_fgroup["sec_px_mom_12_1"] = "Price"
    for w in (21, 63):
        sec_feats[f"sec_px_vol_{w}"] = (sec_ret_ew.rolling(w, min_periods=10).std() * np.sqrt(252.0)).loc[sample_dates]
        sec_fgroup[f"sec_px_vol_{w}"] = "Price"

    return sec_close_ew, sec_close_vw, sec_feats, sec_fgroup


def _simulate_sector_rotation(
    scores_df: pd.DataFrame,
    sec_close: pd.DataFrame,
    horizon_days: int,
    rebalance_step: int = 20,
    top_k: int = 3,
    long_only: bool = False,
    cost_bps: float = 5.0,
    lag_days: int = 1,
) -> dict[str, Any]:
    """Simulate overlapping-tranche Top-K vs Bottom-K (or Top-K Long-Only) sector ETF strategy."""
    secs = list(scores_df.columns)
    close_mat = sec_close[secs].values.astype(np.float64)
    all_dates = sec_close.index
    ret_mat = np.zeros_like(close_mat)
    ret_mat[1:] = close_mat[1:] / close_mat[:-1] - 1.0
    ret_mat[~np.isfinite(ret_mat)] = 0.0
    bench_ret = ret_mat.mean(axis=1)

    date_to_pos = {d: i for i, d in enumerate(all_dates)}
    sig_dates = scores_df.index.intersection(all_dates)
    start_pos = date_to_pos[sig_dates[0]] + lag_days
    end_pos = min(len(all_dates) - 1, date_to_pos[sig_dates[-1]] + lag_days + horizon_days)

    exec_weights: dict[int, np.ndarray] = {}
    for dt in sig_dates:
        t_exec = date_to_pos[dt] + lag_days
        if t_exec >= len(all_dates) - 1:
            continue
        row = scores_df.loc[dt].values.astype(np.float64)
        valid = np.isfinite(row)
        if valid.sum() < 2 * top_k:
            continue
        order = np.argsort(np.where(valid, row, np.nan))
        valid_order = [idx for idx in order if valid[idx]]
        w = np.zeros(len(secs), dtype=np.float64)
        w[valid_order[-top_k:]] = 1.0 / top_k
        if not long_only:
            w[valid_order[:top_k]] = -1.0 / top_k
        exec_weights[t_exec] = w

    n_tranches = max(1, int(round(horizon_days / max(1, rebalance_step))))
    active: list[tuple[int, np.ndarray]] = []
    prev_w = np.zeros(len(secs), dtype=np.float64)

    out_dates, net_rets, gross_rets, bench_out = [], [], [], []
    for t in range(start_pos, end_pos + 1):
        if t > start_pos and active:
            port_r = float(np.dot(prev_w, ret_mat[t]))
            new_act = []
            for exp_t, tw in active:
                tr_r = float(np.dot(tw, ret_mat[t]))
                scale = 1.0 + tr_r
                new_act.append((exp_t, (tw * (1.0 + ret_mat[t])) / (scale if scale > 0.05 else 1.0)))
            active = new_act
            pre_w = np.mean([tw for _, tw in active], axis=0)
        else:
            port_r = 0.0
            pre_w = prev_w

        active = [(exp_t, tw) for exp_t, tw in active if exp_t > t]
        if t in exec_weights:
            if len(active) >= n_tranches:
                active = active[-(n_tranches - 1) :] if n_tranches > 1 else []
            active.append((t + horizon_days, exec_weights[t]))

        cur_w = np.mean([tw for _, tw in active], axis=0) if active else np.zeros(len(secs))
        turnover = float(np.sum(np.abs(cur_w - pre_w)))
        cost = (cost_bps / 10000.0) * turnover
        prev_w = cur_w

        if t > start_pos and active:
            out_dates.append(all_dates[t])
            gross_rets.append(port_r)
            net_rets.append(port_r - cost)
            bench_out.append(float(bench_ret[t]))

    idx = pd.DatetimeIndex(out_dates)
    n_ser = pd.Series(net_rets, index=idx)
    b_ser = pd.Series(bench_out, index=idx)
    ann_ret = float((np.prod(1.0 + n_ser.values) ** (252.0 / len(n_ser))) - 1.0)
    sharpe = float((n_ser.mean() / n_ser.std(ddof=1)) * np.sqrt(252.0)) if n_ser.std(ddof=1) > 1e-12 else 0.0
    eq = (1.0 + n_ser).cumprod()
    max_dd = float((eq / eq.cummax() - 1.0).min())
    ex = n_ser - b_ser
    ir = float((ex.mean() / ex.std(ddof=1)) * np.sqrt(252.0)) if ex.std(ddof=1) > 1e-12 else 0.0
    nw = newey_west_tstat(n_ser.values, max_lag=5)
    sub20 = n_ser[n_ser.index.year >= 2020]
    sh20 = float((sub20.mean() / sub20.std(ddof=1)) * np.sqrt(252.0)) if len(sub20) > 40 and sub20.std(ddof=1) > 1e-12 else np.nan
    return {
        "daily_net": n_ser,
        "daily_bench": b_ser,
        "net_sharpe": sharpe,
        "net_ann_ret_pct": ann_ret * 100.0,
        "net_max_dd_pct": max_dd * 100.0,
        "info_ratio": ir,
        "hac_t": nw["t_stat"],
        "dsr": deflated_sharpe_ratio(n_ser.values, n_trials=15),
        "sharpe_2020_2026": sh20,
    }


def run_exp3(use_cache: bool = True) -> dict[str, Any]:
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_panel(use_cache=use_cache)
    bundle = build_feature_bundle(panel, use_cache=use_cache)
    sec_close_ew, sec_close_vw, sec_feats, sec_fgroup = _build_sector_indices_and_features(panel, bundle)

    sample_dates = next(iter(sec_feats.values())).index
    valid_dates = sample_dates[sample_dates >= "1997-01-01"]
    sectors = list(sec_close_ew.columns)

    # Cross-sectionally z-score each sector feature per date across the 11 sectors
    sec_z: dict[str, pd.DataFrame] = {}
    for fn, df in sec_feats.items():
        sub = df.loc[valid_dates]
        mu = sub.mean(axis=1)
        sd = sub.std(axis=1).replace(0.0, np.nan)
        sec_z[fn] = sub.sub(mu, axis=0).div(sd, axis=0).clip(-3.0, 3.0)

    # 1. Univariate Sector IC Audit
    uni_rows: list[dict[str, Any]] = []
    for h in SECTOR_HORIZONS:
        fwd = (sec_close_ew.shift(-(1 + h)) / sec_close_ew.shift(-1) - 1.0).reindex(valid_dates)
        for fn, fdf in sorted(sec_feats.items()):
            ic_s = compute_rank_ic_series(fdf.loc[valid_dates], fwd, min_obs=11)
            st = summarize_ic_series(ic_s, horizon_days=h, step_days=5)
            uni_rows.append({"horizon": h, "feature": fn, "group": sec_fgroup[fn], **st})
    uni_df = pd.DataFrame(uni_rows)
    uni_df["fdr_q"] = benjamini_hochberg(uni_df["p_value"].values)
    uni_df.to_csv(RESULTS_DIR / "exp3_sector_univariate.csv", index=False)

    # 2. Purged Walk-Forward Sector ML Ablation (Price vs Flow vs Combined)
    fsets = {
        "Price_Only": sorted([k for k, g in sec_fgroup.items() if g == "Price"]),
        "Flow_Only": sorted([k for k, g in sec_fgroup.items() if g == "Flow"]),
        "Price_Plus_Flow": sorted(sec_fgroup.keys()),
    }
    ml_rows: list[dict[str, Any]] = []
    eq_store: dict[tuple[int, str, str], pd.Series] = {}

    for h in SECTOR_HORIZONS:
        fwd = (sec_close_ew.shift(-(1 + h)) / sec_close_ew.shift(-1) - 1.0).reindex(valid_dates)
        fwd_ex = fwd.sub(fwd.mean(axis=1), axis=0)
        folds = purged_expanding_splits(valid_dates, panel.dates, horizon_days=h, lag_days=1, first_test_year=2003, last_test_year=2026)
        oos_dates = valid_dates[np.concatenate([f.test_indices for f in folds])]

        for fset_name, cols in fsets.items():
            X_stack = np.stack([sec_z[c].values for c in cols], axis=-1)
            X_stack = np.nan_to_num(X_stack, nan=0.0)
            y_mat = fwd_ex.values

            preds_ridge = np.full((len(valid_dates), len(sectors)), np.nan)
            preds_pls = np.full((len(valid_dates), len(sectors)), np.nan)
            preds_lgb = np.full((len(valid_dates), len(sectors)), np.nan)

            for fold in folds:
                tr_d, te_d = fold.train_indices, fold.test_indices
                X_tr = X_stack[tr_d].reshape(-1, len(cols))
                y_tr = y_mat[tr_d].reshape(-1)
                ok_tr = np.isfinite(y_tr)
                X_tr, y_tr = X_tr[ok_tr], y_tr[ok_tr]
                X_te = X_stack[te_d].reshape(-1, len(cols))

                m_r = Ridge(alpha=50.0).fit(X_tr, y_tr)
                preds_ridge[te_d] = m_r.predict(X_te).reshape(len(te_d), len(sectors))

                m_p = PLSRegression(n_components=min(2, len(cols)), scale=False).fit(X_tr, y_tr)
                preds_pls[te_d] = m_p.predict(X_te).reshape(len(te_d), len(sectors))

                m_l = lgb.LGBMRegressor(
                    n_estimators=80,
                    learning_rate=0.03,
                    max_depth=3,
                    num_leaves=7,
                    min_child_samples=60,
                    subsample=0.7,
                    colsample_bytree=0.6,
                    reg_lambda=20.0,
                    random_state=42 + fold.fold_id,
                    n_jobs=8,
                    verbose=-1,
                ).fit(X_tr, y_tr)
                preds_lgb[te_d] = m_l.predict(X_te).reshape(len(te_d), len(sectors))

            for mn, pmat in [("Ridge", preds_ridge), ("PLS", preds_pls), ("LGBM", preds_lgb)]:
                pdf = pd.DataFrame(pmat, index=valid_dates, columns=sectors).loc[oos_dates]
                ic_s = compute_rank_ic_series(pdf, fwd.loc[oos_dates], min_obs=11)
                ic_st = summarize_ic_series(ic_s, horizon_days=h, step_days=5)

                reb_step = 10 if h == 10 else 20
                sub_p = pdf.iloc[:: (2 if reb_step == 10 else 4)]
                bt_ls = _simulate_sector_rotation(sub_p, sec_close_ew, horizon_days=h, rebalance_step=reb_step, top_k=3, long_only=False, cost_bps=5.0)
                bt_lo = _simulate_sector_rotation(sub_p, sec_close_ew, horizon_days=h, rebalance_step=reb_step, top_k=3, long_only=True, cost_bps=5.0)

                ml_rows.append(
                    {
                        "horizon": h,
                        "feature_set": fset_name,
                        "model": mn,
                        "ic_mean": ic_st["ic_mean"],
                        "ic_hac_t": ic_st["hac_t"],
                        "ic_p_value": ic_st["p_value"],
                        "ls_top3_net_sharpe": bt_ls["net_sharpe"],
                        "ls_top3_net_ret_pct": bt_ls["net_ann_ret_pct"],
                        "ls_top3_max_dd_pct": bt_ls["net_max_dd_pct"],
                        "ls_top3_hac_t": bt_ls["hac_t"],
                        "ls_sharpe_2020_2026": bt_ls["sharpe_2020_2026"],
                        "lo_top3_info_ratio": bt_lo["info_ratio"],
                        "lo_top3_net_ret_pct": bt_lo["net_ann_ret_pct"],
                    }
                )
                if mn == "Ridge":
                    eq_store[(h, fset_name, "ls")] = bt_ls["daily_net"]

    ml_df = pd.DataFrame(ml_rows)
    ml_df.to_csv(RESULTS_DIR / "exp3_sector_ml.csv", index=False)

    # Save top univariate & equity curves
    if eq_store:
        eq_df = pd.DataFrame({f"H{h}_{fs}": ser for (h, fs, _), ser in eq_store.items()})
        eq_df.to_csv(RESULTS_DIR / "exp3_sector_equities.csv")

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "top_univariate": uni_df.sort_values("hac_t", key=lambda s: s.abs(), ascending=False)
        .head(15)[["horizon", "feature", "group", "ic_mean", "hac_t", "fdr_q"]]
        .to_dict(orient="records"),
        "ml_results": ml_df.to_dict(orient="records"),
    }
    with (RESULTS_DIR / "exp3_summary.json").open("w") as fh:
        json.dump(summary, fh, indent=2, default=str)

    logger.info("Experiment 3 completed in %.1fs", time.time() - t0)
    return summary
