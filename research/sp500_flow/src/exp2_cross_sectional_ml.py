"""Experiment 2: Cross-Sectional Multi-Horizon ML / DL / Regime Ablation Shootout."""

from __future__ import annotations

import json
import logging
import pickle
import time
import warnings
from typing import Any

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.mixture import GaussianMixture

from .data import (
    CACHE_DIR,
    PRIMARY_HORIZONS,
    RESULTS_DIR,
    compute_forward_targets,
    load_panel,
)
from .exp1_univariate_audit import _orthogonalize_against_controls, rank_gaussianize_df
from .features import build_feature_bundle, get_feature_sets
from .models import (
    fit_predict_grn_icnet,
    fit_predict_lgb_rank,
    fit_predict_lgb_reg,
    fit_predict_pls,
    fit_predict_ridge,
)
from .validation import (
    compute_rank_ic_series,
    purged_expanding_splits,
    simulate_tranche_portfolio,
    summarize_ic_series,
)

logger = logging.getLogger("sp500_flow.exp2")


def _fit_regime_meta_ensemble(
    pred_dict_oos: dict[str, pd.DataFrame],
    target_df: pd.DataFrame,
    regime_raw: pd.DataFrame,
    horizon_days: int,
    lag_days: int = 1,
) -> pd.DataFrame:
    """Strictly causal GMM-regime-conditioned meta-ensemble over base OOS models."""
    model_names = sorted(pred_dict_oos.keys())
    m_cnt = len(model_names)
    common_dates = pred_dict_oos[model_names[0]].index
    for mn in model_names[1:]:
        common_dates = common_dates.intersection(pred_dict_oos[mn].index)
    common_dates = common_dates.intersection(regime_raw.index).sort_values()

    # Cross-sectionally standardize each base model prediction per date so scales match
    std_preds: dict[str, pd.DataFrame] = {}
    for mn in model_names:
        df = pred_dict_oos[mn].loc[common_dates]
        mu = df.mean(axis=1)
        sd = df.std(axis=1).replace(0.0, np.nan)
        std_preds[mn] = df.sub(mu, axis=0).div(sd, axis=0).clip(-4.0, 4.0)

    # Precompute daily IC matrix (dates x models)
    ic_mat = np.zeros((len(common_dates), m_cnt), dtype=np.float64)
    for j, mn in enumerate(model_names):
        ic_s = compute_rank_ic_series(std_preds[mn], target_df.reindex(common_dates), min_obs=80)
        ic_mat[:, j] = ic_s.reindex(common_dates).fillna(0.0).values

    reg_clean = regime_raw.reindex(common_dates).ffill().fillna(0.0)
    years = sorted(set(common_dates.year))
    out_df = pd.DataFrame(np.nan, index=common_dates, columns=std_preds[model_names[0]].columns, dtype=np.float32)

    purge_steps = max(2, int(np.ceil((horizon_days + lag_days + 2) / 5.0)))

    for yr in years:
        te_idx = np.where(common_dates.year == yr)[0]
        if len(te_idx) == 0:
            continue
        first_te = int(te_idx[0])
        tr_end = first_te - purge_steps
        if tr_end < 40:
            # Cold-start: equal weights
            blend = sum(std_preds[mn].iloc[te_idx] for mn in model_names) / m_cnt
            out_df.iloc[te_idx] = blend.astype(np.float32)
            continue

        # Standardize regime indicators strictly on [0:tr_end]
        r_tr = reg_clean.iloc[:tr_end].values
        r_mu = r_tr.mean(axis=0, keepdims=True)
        r_sd = np.where(r_tr.std(axis=0, keepdims=True) < 1e-8, 1.0, r_tr.std(axis=0, keepdims=True))
        r_tr_z = (r_tr - r_mu) / r_sd
        r_te_z = (reg_clean.iloc[te_idx].values - r_mu) / r_sd

        gmm = GaussianMixture(n_components=3, covariance_type="diag", reg_covar=1e-3, random_state=42)
        gmm.fit(r_tr_z)
        prob_tr = gmm.predict_proba(r_tr_z)  # (tr_end, 3)
        prob_te = gmm.predict_proba(r_te_z)  # (len(te), 3)

        # Learn regime-specific simplex weights shrunk toward uniform 1/M
        ic_tr = ic_mat[:tr_end]
        w_regime = np.full((3, m_cnt), 1.0 / m_cnt, dtype=np.float64)
        for k in range(3):
            pk = prob_tr[:, k]
            if pk.sum() < 10.0:
                continue
            def _obj(w: np.ndarray) -> float:
                # Maximize regime-weighted mean IC with L2 shrinkage to uniform
                blend_ic = float(np.sum(pk * (ic_tr @ w)) / pk.sum())
                shrink = 0.05 * float(np.sum((w - 1.0 / m_cnt) ** 2))
                return -blend_ic + shrink
            res = minimize(
                _obj,
                np.full(m_cnt, 1.0 / m_cnt),
                bounds=[(0.0, 1.0)] * m_cnt,
                constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
                method="SLSQP",
            )
            if res.success:
                w_regime[k] = res.x

        # Apply regime-blended weights to test dates
        w_te = prob_te @ w_regime  # (len(te), M)
        for local_i, global_i in enumerate(te_idx):
            dt = common_dates[global_i]
            row_blend = np.zeros(out_df.shape[1], dtype=np.float64)
            for j, mn in enumerate(model_names):
                vals = std_preds[mn].loc[dt].values.astype(np.float64)
                row_blend += w_te[local_i, j] * np.nan_to_num(vals, nan=0.0)
            out_df.iloc[global_i] = row_blend.astype(np.float32)

    return out_df


def run_exp2(use_cache: bool = True) -> dict[str, Any]:
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    panel = load_panel(use_cache=use_cache)
    bundle = build_feature_bundle(panel, use_cache=use_cache)
    fsets = get_feature_sets(bundle.group_map)
    targets = compute_forward_targets(panel.close, panel.sector_series, horizons=PRIMARY_HORIZONS, lag_days=1)

    sample_dates = next(iter(bundle.features.values())).index
    valid_dates = sample_dates[sample_dates >= "1997-01-01"]
    symbols = panel.symbols

    # Rank-Gaussianize all F1..F4 features once (strictly causal per date)
    all_needed_feats = sorted(set(fsets["E_full_engineered"]))
    logger.info("Rank-Gaussianizing %d features across %d weekly dates...", len(all_needed_feats), len(valid_dates))
    z_feats: dict[str, np.ndarray] = {}
    for fname in all_needed_feats:
        z_df = rank_gaussianize_df(bundle.features[fname].loc[valid_dates])
        z_feats[fname] = z_df.values  # (T, N) float32

    # Size/Vol controls & Top-200 Large-Cap mask (for survivorship-bias-controlled evaluation)
    sv_controls_z = [
        rank_gaussianize_df(bundle.features["f4_log_dvol_63"].loc[valid_dates]),
        rank_gaussianize_df(bundle.features["f4_vol_63"].loc[valid_dates]),
    ]
    top200_mask = bundle.features["f4_log_dvol_63"].loc[valid_dates].rank(axis=1, ascending=False) <= 200

    # Build causal market regime indicators for GMM meta-ensemble
    ret1 = panel.close.astype(np.float64).pct_change(fill_method=None)
    ew_vol_21 = (ret1.mean(axis=1).rolling(21, min_periods=10).std() * np.sqrt(252.0)).reindex(valid_dates)
    flow_disp_63 = bundle.features["f1_net_to_gross_63"].loc[valid_dates].std(axis=1)
    abs_pc1 = bundle.mkt_spectral["flow_absorption_pc1"].reindex(valid_dates)
    regime_raw = pd.DataFrame(
        {"ew_vol_21": ew_vol_21, "flow_absorption_pc1": abs_pc1, "flow_disp_63": flow_disp_63},
        index=valid_dates,
    )

    ablation_order = [
        "A_price_only",
        "B_clean_flow_only",
        "C_all_flow_only",
        "D_price_plus_clean_flow",
        "E_full_engineered",
    ]
    # Run LightGBM-Rank and GRN-ICNet on the 3 core comparative sets; Ridge/PLS/LGB-Reg on all 5
    deep_fsets = {"A_price_only", "C_all_flow_only", "E_full_engineered"}

    results_rows: list[dict[str, Any]] = []
    importance_rows: list[dict[str, Any]] = []
    oos_pred_store: dict[tuple[int, str, str], pd.DataFrame] = {}
    equity_store: dict[tuple[int, str, str], dict[str, Any]] = {}

    n_trials_est = len(PRIMARY_HORIZONS) * len(ablation_order) * 6

    for h in PRIMARY_HORIZONS:
        t_h = time.time()
        logger.info("=== Horizon H=%d trading days ===", h)
        tgt_train_df = targets[h]["fwd_vol_adj"].reindex(valid_dates)
        tgt_raw_df = targets[h]["fwd_ret"].reindex(valid_dates)
        tgt_sec_df = targets[h]["fwd_sec_neutral"].reindex(valid_dates)

        # Rank-Gaussianize training target per date for ultra-clean regression/IC loss
        tgt_train_z = rank_gaussianize_df(tgt_train_df).values  # (T, N) float32
        tgt_mask = np.isfinite(tgt_train_z)

        folds = purged_expanding_splits(
            valid_dates,
            panel.dates,
            horizon_days=h,
            lag_days=1,
            first_test_year=2003,
            last_test_year=2026,
            fold_years=3,
        )
        tr_stride = 4 if h >= 126 else 2
        purge_steps = max(2, int(np.ceil((h + 3) / (5.0 * tr_stride))))
        oos_dates = valid_dates[np.concatenate([f.test_indices for f in folds])]

        for fset_name in ablation_order:
            t_fs = time.time()
            feat_cols = fsets[fset_name]
            X_stack = np.stack([z_feats[fn] for fn in feat_cols], axis=-1)  # (T, N, F)
            # Require target finite & at least 75% features finite per (t, i)
            feat_ok = np.isfinite(X_stack).mean(axis=-1) >= 0.75
            valid_cell = tgt_mask & feat_ok
            X_filled = np.nan_to_num(X_stack, nan=0.0).astype(np.float32)

            # Collect OOS prediction matrices per model
            model_names = ["Ridge", "PLS", "LGBM_Reg"]
            if fset_name in deep_fsets:
                model_names.extend(["LGBM_Rank", "GRN_ICNet"])

            preds_mats: dict[str, np.ndarray] = {
                mn: np.full((len(valid_dates), len(symbols)), np.nan, dtype=np.float32)
                for mn in model_names
            }
            lgb_gain_accum = np.zeros(len(feat_cols), dtype=np.float64)
            lgb_gain_folds = 0

            for fold in folds:
                tr_d = fold.train_indices[::tr_stride]
                te_d = fold.test_indices

                # Flatten valid cells in train & test
                tr_mask_2d = valid_cell[tr_d]
                te_feat_2d = feat_ok[te_d]

                X_tr = X_filled[tr_d][tr_mask_2d]
                y_tr = tgt_train_z[tr_d][tr_mask_2d]
                d_tr_grid = np.repeat(tr_d[:, None], len(symbols), axis=1)
                d_tr = d_tr_grid[tr_mask_2d]

                X_te = X_filled[te_d][te_feat_2d]
                if len(X_tr) < 1000 or len(X_te) < 50:
                    continue

                p_ridge, _ = fit_predict_ridge(X_tr, y_tr, d_tr, X_te, purge_steps=purge_steps)
                p_pls, _ = fit_predict_pls(X_tr, y_tr, d_tr, X_te, purge_steps=purge_steps)
                p_lgb, gain_imp = fit_predict_lgb_reg(X_tr, y_tr, d_tr, X_te, purge_steps=purge_steps, seed=42 + fold.fold_id)
                lgb_gain_accum += gain_imp
                lgb_gain_folds += 1

                te_r, te_c = np.where(te_feat_2d)
                te_global_r = te_d[te_r]
                preds_mats["Ridge"][te_global_r, te_c] = p_ridge.astype(np.float32)
                preds_mats["PLS"][te_global_r, te_c] = p_pls.astype(np.float32)
                preds_mats["LGBM_Reg"][te_global_r, te_c] = p_lgb.astype(np.float32)

                if fset_name in deep_fsets:
                    p_rank = fit_predict_lgb_rank(X_tr, y_tr, d_tr, X_te, purge_steps=purge_steps, seed=42 + fold.fold_id)
                    p_grn = fit_predict_grn_icnet(X_tr, y_tr, d_tr, X_te, purge_steps=purge_steps, seed=42 + fold.fold_id, max_epochs=10)
                    preds_mats["LGBM_Rank"][te_global_r, te_c] = p_rank.astype(np.float32)
                    preds_mats["GRN_ICNet"][te_global_r, te_c] = p_grn.astype(np.float32)

            # Save feature gain importance
            if lgb_gain_folds > 0 and fset_name == "E_full_engineered":
                mean_gain = lgb_gain_accum / lgb_gain_folds
                tot_g = mean_gain.sum() if mean_gain.sum() > 0 else 1.0
                for fn, gval in zip(feat_cols, mean_gain):
                    importance_rows.append(
                        {
                            "horizon": h,
                            "feature": fn,
                            "family": bundle.group_map[fn],
                            "lgbm_gain": float(gval),
                            "lgbm_gain_share_pct": float(gval / tot_g * 100.0),
                        }
                    )

            # Convert to OOS DataFrames and add Regime-Conditioned Meta-Ensemble
            oos_dfs: dict[str, pd.DataFrame] = {
                mn: pd.DataFrame(preds_mats[mn], index=valid_dates, columns=symbols).loc[oos_dates]
                for mn in model_names
            }
            if len(model_names) >= 3:
                oos_dfs["Regime_Ensemble"] = _fit_regime_meta_ensemble(
                    oos_dfs, tgt_raw_df.loc[oos_dates], regime_raw.loc[oos_dates], horizon_days=h, lag_days=1
                )

            # Evaluate every model's OOS IC & Realistic Tranche Portfolio Backtests
            for mn, pred_df in oos_dfs.items():
                ic_ser = compute_rank_ic_series(pred_df, tgt_raw_df.loc[oos_dates], min_obs=100)
                ic_sec_ser = compute_rank_ic_series(pred_df, tgt_sec_df.loc[oos_dates], min_obs=100)
                # Size & Vol neutralized Rank IC (strips out index-entry survivorship bias)
                pred_z = rank_gaussianize_df(pred_df)
                sv_oos = [c.loc[oos_dates] for c in sv_controls_z]
                pred_sv_resid = _orthogonalize_against_controls(pred_z, sv_oos, min_obs=100)
                ic_sv_ser = compute_rank_ic_series(pred_sv_resid, tgt_raw_df.loc[oos_dates], min_obs=100)
                # Top-200 largest dollar-volume stocks only (low survivorship bias)
                pred_top200 = pred_df.where(top200_mask.loc[oos_dates], np.nan)
                ic_t200_ser = compute_rank_ic_series(pred_top200, tgt_raw_df.loc[oos_dates], min_obs=80)

                ic_st = summarize_ic_series(ic_ser, horizon_days=h, step_days=5)
                ic_sec_st = summarize_ic_series(ic_sec_ser, horizon_days=h, step_days=5)
                ic_sv_st = summarize_ic_series(ic_sv_ser, horizon_days=h, step_days=5)
                ic_t200_st = summarize_ic_series(ic_t200_ser, horizon_days=h, step_days=5)
                ic_20_26 = ic_ser[(ic_ser.index.year >= 2020) & (ic_ser.index.year <= 2026)]

                # Unconstrained D10-D1 L/S (10 bps cost, 1d lag)
                reb_step = 5 if h <= 21 else 20
                sub_scores = pred_df.iloc[:: (1 if reb_step == 5 else 4)]  # every 5 or 20 trading days
                bt_ls = simulate_tranche_portfolio(
                    sub_scores,
                    panel.close,
                    panel.sector_series,
                    horizon_days=h,
                    rebalance_step=reb_step,
                    top_q=0.10,
                    bottom_q=0.10,
                    sector_neutral=False,
                    long_only=False,
                    cost_bps=10.0,
                    lag_days=1,
                    n_trials_dsr=n_trials_est,
                )
                bt_sec = simulate_tranche_portfolio(
                    sub_scores,
                    panel.close,
                    panel.sector_series,
                    horizon_days=h,
                    rebalance_step=reb_step,
                    top_q=0.10,
                    bottom_q=0.10,
                    sector_neutral=True,
                    long_only=False,
                    cost_bps=10.0,
                    lag_days=1,
                    n_trials_dsr=n_trials_est,
                )
                bt_lo = simulate_tranche_portfolio(
                    sub_scores,
                    panel.close,
                    panel.sector_series,
                    horizon_days=h,
                    rebalance_step=reb_step,
                    top_q=0.20,
                    bottom_q=0.0,
                    sector_neutral=False,
                    long_only=True,
                    cost_bps=10.0,
                    lag_days=1,
                    n_trials_dsr=n_trials_est,
                )

                row_res = {
                    "horizon": h,
                    "feature_set": fset_name,
                    "n_features": len(feat_cols),
                    "model": mn,
                    "ic_mean": ic_st["ic_mean"],
                    "icir_ann": ic_st["icir_ann"],
                    "ic_hac_t": ic_st["hac_t"],
                    "ic_p_value": ic_st["p_value"],
                    "ic_pct_pos_years": ic_st["pct_pos_years"],
                    "sec_neutral_ic": ic_sec_st["ic_mean"],
                    "size_vol_neutral_ic": ic_sv_st["ic_mean"],
                    "size_vol_neutral_hac_t": ic_sv_st["hac_t"],
                    "ic_top200_largecap": ic_t200_st["ic_mean"],
                    "ic_top200_hac_t": ic_t200_st["hac_t"],
                    "ic_2020_2026": float(ic_20_26.mean()) if len(ic_20_26) > 5 else np.nan,
                    "ls_gross_sharpe": bt_ls.get("gross_sharpe", np.nan),
                    "ls_net_sharpe": bt_ls.get("net_sharpe", np.nan),
                    "ls_net_ann_ret_pct": bt_ls.get("net_ann_ret_pct", np.nan),
                    "ls_net_max_dd_pct": bt_ls.get("net_max_dd_pct", np.nan),
                    "ls_net_hac_t": bt_ls.get("net_hac_t", np.nan),
                    "ls_ann_turnover": bt_ls.get("ann_turnover", np.nan),
                    "ls_dsr": bt_ls.get("dsr", np.nan),
                    "ls_sharpe_2003_2009": bt_ls.get("sharpe_2003_2009", np.nan),
                    "ls_sharpe_2010_2019": bt_ls.get("sharpe_2010_2019", np.nan),
                    "ls_sharpe_2020_2026": bt_ls.get("sharpe_2020_2026", np.nan),
                    "sec_ls_net_sharpe": bt_sec.get("net_sharpe", np.nan),
                    "sec_ls_net_ret_pct": bt_sec.get("net_ann_ret_pct", np.nan),
                    "lo_q5_net_sharpe": bt_lo.get("net_sharpe", np.nan),
                    "lo_q5_info_ratio": bt_lo.get("info_ratio", np.nan),
                    "lo_q5_net_ret_pct": bt_lo.get("net_ann_ret_pct", np.nan),
                    "bench_ann_ret_pct": bt_lo.get("bench_ann_ret_pct", np.nan),
                }
                results_rows.append(row_res)

                # Store key OOS predictions & equity curves for plotting and Exp 5
                if mn in ("Ridge", "LGBM_Reg", "GRN_ICNet", "Regime_Ensemble") and fset_name in (
                    "A_price_only",
                    "C_all_flow_only",
                    "E_full_engineered",
                ):
                    oos_pred_store[(h, fset_name, mn)] = pred_df
                    equity_store[(h, fset_name, mn)] = {
                        "ls_gross": bt_ls.get("daily_gross"),
                        "ls_net": bt_ls.get("daily_net"),
                        "sec_ls_net": bt_sec.get("daily_net"),
                        "lo_net": bt_lo.get("daily_net"),
                        "bench": bt_lo.get("daily_bench"),
                    }
            logger.info("  H=%d %s done in %.1fs", h, fset_name, time.time() - t_fs)

        logger.info("Finished H=%d in %.1fs", h, time.time() - t_h)

    res_df = pd.DataFrame(results_rows)
    res_df.to_csv(RESULTS_DIR / "exp2_ml_ablation.csv", index=False)
    imp_df = pd.DataFrame(importance_rows)
    imp_df.to_csv(RESULTS_DIR / "exp2_feature_importance.csv", index=False)

    with (CACHE_DIR / "exp2_oos_artifacts.pkl").open("wb") as fh:
        pickle.dump({"preds": oos_pred_store, "equities": equity_store}, fh, protocol=pickle.HIGHEST_PROTOCOL)

    # Summarize incremental lift of Flow over Price-Only
    best_by_hf = res_df.sort_values("ls_net_sharpe", ascending=False).groupby(["horizon", "feature_set"]).first().reset_index()
    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "n_models_evaluated": len(res_df),
        "best_by_horizon_and_fset": best_by_hf[
            ["horizon", "feature_set", "model", "ic_mean", "ic_hac_t", "ls_net_sharpe", "sec_ls_net_sharpe", "lo_q5_info_ratio", "ls_sharpe_2020_2026"]
        ].to_dict(orient="records"),
    }
    with (RESULTS_DIR / "exp2_summary.json").open("w") as fh:
        json.dump(summary, fh, indent=2, default=str)

    logger.info("Experiment 2 completed in %.1fs", time.time() - t0)
    return summary
