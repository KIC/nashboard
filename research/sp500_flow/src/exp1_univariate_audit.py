"""Experiment 1: Univariate IC audit, Static-Shares Leakage Proof, & Orthogonalized Flow IC."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .data import (
    PRIMARY_HORIZONS,
    RESULTS_DIR,
    compute_forward_targets,
    load_panel,
)
from .features import build_feature_bundle
from .validation import (
    benjamini_hochberg,
    compute_rank_ic_series,
    newey_west_tstat,
    summarize_ic_series,
)

logger = logging.getLogger("sp500_flow.exp1")


def rank_gaussianize_df(df: pd.DataFrame) -> pd.DataFrame:
    """Point-in-time cross-sectional rank-Gaussianization (strictly causal per row)."""
    arr = df.values.astype(np.float64)
    out = np.full_like(arr, np.nan)
    for i in range(arr.shape[0]):
        row = arr[i]
        valid = np.isfinite(row)
        cnt = int(valid.sum())
        if cnt < 30:
            continue
        ranks = stats.rankdata(row[valid], method="average")
        u = np.clip((ranks - 0.5) / cnt, 0.002, 0.998)
        out[i, valid] = stats.norm.ppf(u)
    return pd.DataFrame(out, index=df.index, columns=df.columns, dtype=np.float32)


def _orthogonalize_against_controls(
    flow_z: pd.DataFrame,
    controls_z: list[pd.DataFrame],
    min_obs: int = 100,
) -> pd.DataFrame:
    """Cross-sectionally regress flow feature on price/vol/size controls per date."""
    dates = flow_z.index
    cols = flow_z.columns
    y_mat = flow_z.values.astype(np.float64)
    c_mats = [c.reindex(index=dates, columns=cols).values.astype(np.float64) for c in controls_z]
    k = len(c_mats)
    resid_mat = np.full_like(y_mat, np.nan)

    for i in range(len(dates)):
        y = y_mat[i]
        valid = np.isfinite(y)
        X_cols = []
        for cm in c_mats:
            col_i = cm[i]
            valid &= np.isfinite(col_i)
            X_cols.append(col_i)
        n_ok = int(valid.sum())
        if n_ok < min_obs:
            continue
        yv = y[valid]
        Xv = np.column_stack([np.ones(n_ok)] + [xc[valid] for xc in X_cols])
        try:
            beta, _, _, _ = np.linalg.lstsq(Xv, yv, rcond=None)
            resid_mat[i, valid] = yv - Xv @ beta
        except np.linalg.LinAlgError:
            continue

    return pd.DataFrame(resid_mat, index=dates, columns=cols, dtype=np.float32)


def run_static_shares_leakage_audit(
    panel_close: pd.DataFrame,
    features: dict[str, pd.DataFrame],
    targets: dict[int, dict[str, pd.DataFrame]],
) -> pd.DataFrame:
    """Quantify lookahead bias in F0 (uses static S_T) vs S_T-invariant F1 features."""
    logger.info("Running Static-Shares (S_T) Leakage Diagnostic...")
    final_close = panel_close.iloc[-1]
    future_mult_to_2026 = np.log(panel_close.loc[features["f0_gross_turn_63"].index].rdiv(final_close, axis=1).clip(lower=1e-4))

    pairs = [
        ("f0_gross_turn_63", "F0_raw_nashboard (static S_T)"),
        ("f0_abs_flow_63", "F0_raw_nashboard (static S_T)"),
        ("f0_net_flow_63", "F0_raw_nashboard (static S_T)"),
        ("f1_rel_vol_ratio_63", "F1_clean_flow (S_T-free)"),
        ("f1_net_to_gross_63", "F1_clean_flow (S_T-free)"),
        ("f1_vol_wret_63", "F1_clean_flow (S_T-free)"),
        ("f2_bvc_ntg_63", "F2_microstructure (S_T-free)"),
    ]
    eras = [
        ("1997_2006", 1997, 2006),
        ("2007_2016", 2007, 2016),
        ("2017_2026", 2017, 2026),
        ("2020_2026", 2020, 2026),
    ]
    rows: list[dict[str, Any]] = []
    for feat_name, label in pairs:
        sig = features[feat_name]
        # Correlation with future multi-decade appreciation to 2026 (buyback/dilution proxy)
        ic_to_end = compute_rank_ic_series(sig, future_mult_to_2026)
        # Predictive IC for 63d & 252d returns across eras
        ic_63 = compute_rank_ic_series(sig, targets[63]["fwd_ret"].reindex(sig.index))
        ic_252 = compute_rank_ic_series(sig, targets[252]["fwd_ret"].reindex(sig.index))
        row: dict[str, Any] = {
            "feature": feat_name,
            "family": label,
            "ic_future_apprec_1997_2010": float(ic_to_end[(ic_to_end.index.year >= 1997) & (ic_to_end.index.year <= 2010)].mean()),
            "ic_63_full": float(ic_63.mean()),
            "ic_252_full": float(ic_252.mean()),
        }
        for era_name, y0, y1 in eras:
            s63 = ic_63[(ic_63.index.year >= y0) & (ic_63.index.year <= y1)]
            s252 = ic_252[(ic_252.index.year >= y0) & (ic_252.index.year <= y1)]
            row[f"ic63_{era_name}"] = float(s63.mean()) if len(s63) > 5 else np.nan
            row[f"ic252_{era_name}"] = float(s252.mean()) if len(s252) > 5 else np.nan
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp1_static_shares_leakage.csv", index=False)
    return df


def run_exp1(use_cache: bool = True) -> dict[str, Any]:
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_panel(use_cache=use_cache)
    bundle = build_feature_bundle(panel, use_cache=use_cache)
    targets = compute_forward_targets(panel.close, panel.sector_series, horizons=PRIMARY_HORIZONS, lag_days=1)

    sample_dates = next(iter(bundle.features.values())).index
    # Restrict audit to >= 1997-01-01 so 252d warmup features are well-populated
    valid_dates = sample_dates[sample_dates >= "1997-01-01"]

    # 1. Static shares leakage diagnostic
    leak_df = run_static_shares_leakage_audit(
        panel.close,
        {k: v.loc[valid_dates] for k, v in bundle.features.items()},
        targets,
    )

    # 2. Full Univariate IC Matrix across all features x all 6 horizons
    logger.info("Computing full univariate Rank IC matrix (%d features x %d horizons)...", len(bundle.features), len(PRIMARY_HORIZONS))
    uni_rows: list[dict[str, Any]] = []
    for fname, fdf in sorted(bundle.features.items()):
        sig = fdf.loc[valid_dates]
        fam = bundle.group_map[fname]
        for h in PRIMARY_HORIZONS:
            tgt = targets[h]["fwd_ret"].reindex(valid_dates)
            ic_ser = compute_rank_ic_series(sig, tgt, min_obs=100)
            stats_full = summarize_ic_series(ic_ser, horizon_days=h, step_days=5)
            # Era splits
            ic_03_09 = ic_ser[(ic_ser.index.year >= 2003) & (ic_ser.index.year <= 2009)]
            ic_10_19 = ic_ser[(ic_ser.index.year >= 2010) & (ic_ser.index.year <= 2019)]
            ic_20_26 = ic_ser[(ic_ser.index.year >= 2020) & (ic_ser.index.year <= 2026)]
            uni_rows.append(
                {
                    "feature": fname,
                    "family": fam,
                    "horizon": h,
                    **stats_full,
                    "ic_2003_2009": float(ic_03_09.mean()) if len(ic_03_09) > 10 else np.nan,
                    "ic_2010_2019": float(ic_10_19.mean()) if len(ic_10_19) > 10 else np.nan,
                    "ic_2020_2026": float(ic_20_26.mean()) if len(ic_20_26) > 10 else np.nan,
                }
            )
    uni_df = pd.DataFrame(uni_rows)
    uni_df["fdr_q"] = benjamini_hochberg(uni_df["p_value"].values)
    uni_df.to_csv(RESULTS_DIR / "exp1_univariate_ic.csv", index=False)

    # 3. Orthogonalized Flow IC (regress out F4 price/mom/vol/size controls)
    logger.info("Computing Orthogonalized Flow Rank IC (controlling for mom_12_1, ret_21, ret_5, vol_63, log_dvol_63)...")
    control_names = ["f4_mom_12_1", "f4_ret_21", "f4_ret_5", "f4_vol_63", "f4_log_dvol_63"]
    controls_z = [rank_gaussianize_df(bundle.features[c].loc[valid_dates]) for c in control_names]

    flow_feats = [
        k for k, g in bundle.group_map.items()
        if g in ("F1_clean_flow", "F2_microstructure_flow", "F3_network_spectral_flow")
    ]
    ortho_rows: list[dict[str, Any]] = []
    ortho_signals: dict[str, pd.DataFrame] = {}
    for fname in sorted(flow_feats):
        fz = rank_gaussianize_df(bundle.features[fname].loc[valid_dates])
        resid = _orthogonalize_against_controls(fz, controls_z, min_obs=100)
        ortho_signals[fname] = resid
        fam = bundle.group_map[fname]
        for h in PRIMARY_HORIZONS:
            tgt = targets[h]["fwd_ret"].reindex(valid_dates)
            tgt_sec = targets[h]["fwd_sec_neutral"].reindex(valid_dates)
            ic_ser = compute_rank_ic_series(resid, tgt, min_obs=100)
            ic_sec_ser = compute_rank_ic_series(resid, tgt_sec, min_obs=100)
            st = summarize_ic_series(ic_ser, horizon_days=h, step_days=5)
            st_sec = summarize_ic_series(ic_sec_ser, horizon_days=h, step_days=5)
            ic_20_26 = ic_ser[(ic_ser.index.year >= 2020) & (ic_ser.index.year <= 2026)]
            ortho_rows.append(
                {
                    "feature": fname,
                    "family": fam,
                    "horizon": h,
                    **st,
                    "sec_neutral_ic_mean": st_sec["ic_mean"],
                    "sec_neutral_hac_t": st_sec["hac_t"],
                    "ic_2020_2026": float(ic_20_26.mean()) if len(ic_20_26) > 10 else np.nan,
                }
            )
    ortho_df = pd.DataFrame(ortho_rows)
    ortho_df["fdr_q"] = benjamini_hochberg(ortho_df["p_value"].values)
    ortho_df.to_csv(RESULTS_DIR / "exp1_orthogonalized_ic.csv", index=False)

    # 4. Decile Monotonicity for top orthogonalized flow signals at H=63 and H=126 and H=252
    logger.info("Computing Decile Monotonicity tables for top flow signals...")
    decile_rows: list[dict[str, Any]] = []
    for h in (21, 63, 126, 252):
        sub = ortho_df[ortho_df["horizon"] == h].copy()
        sub["abs_t"] = sub["hac_t"].abs()
        top_feats = sub.sort_values("abs_t", ascending=False).head(4)["feature"].tolist()
        # Also include core clean Nashboard flow f1_net_to_gross_63
        if "f1_net_to_gross_63" not in top_feats:
            top_feats.append("f1_net_to_gross_63")
        tgt = targets[h]["fwd_excess"].reindex(valid_dates)
        # Sample non-overlapping or semi-overlapping dates for clean decile spread
        step = max(1, h // 5)
        eval_dates = valid_dates[::step]
        for fname in top_feats:
            # Use raw (un-orthogonalized) feature direction signed by its IC sign, and also residual
            for kind, sig_mat in [("raw_feature", bundle.features[fname].loc[eval_dates]), ("ortho_resid", ortho_signals[fname].loc[eval_dates])]:
                q_means = {q: [] for q in range(1, 11)}
                for dt in eval_dates:
                    s_row = sig_mat.loc[dt]
                    t_row = tgt.loc[dt]
                    valid = s_row.notna() & t_row.notna()
                    if valid.sum() < 100:
                        continue
                    ranks = pd.qcut(s_row[valid].rank(method="first"), 10, labels=range(1, 11))
                    for q in range(1, 11):
                        q_means[q].append(float(t_row[valid][ranks == q].mean()))
                row_d: dict[str, Any] = {"horizon": h, "feature": fname, "kind": kind}
                for q in range(1, 11):
                    # Annualized excess return %
                    mean_q = float(np.mean(q_means[q])) if q_means[q] else np.nan
                    row_d[f"Q{q}_ann_pct"] = mean_q * (252.0 / h) * 100.0
                spread_series = np.array(q_means[10]) - np.array(q_means[1])
                nw_sp = newey_west_tstat(spread_series, max_lag=2)
                row_d["Q10_minus_Q1_ann_pct"] = nw_sp["mean"] * (252.0 / h) * 100.0
                row_d["Q10_Q1_hac_t"] = nw_sp["t_stat"]
                decile_rows.append(row_d)

    decile_df = pd.DataFrame(decile_rows)
    decile_df.to_csv(RESULTS_DIR / "exp1_deciles.csv", index=False)

    summary = {
        "audit_info": panel.audit_info,
        "elapsed_sec": round(time.time() - t0, 2),
        "n_features_total": len(bundle.features),
        "n_flow_features_ortho": len(flow_feats),
        "n_fdr_sig_univariate_q05": int((uni_df["fdr_q"] < 0.05).sum()),
        "n_fdr_sig_ortho_q05": int((ortho_df["fdr_q"] < 0.05).sum()),
        "top_ortho_by_horizon": {
            str(h): ortho_df[ortho_df["horizon"] == h]
            .sort_values("hac_t", key=lambda s: s.abs(), ascending=False)
            .head(5)[["feature", "family", "ic_mean", "icir_ann", "hac_t", "fdr_q", "sec_neutral_ic_mean", "ic_2020_2026"]]
            .to_dict(orient="records")
            for h in PRIMARY_HORIZONS
        },
        "leakage_audit_rows": leak_df.to_dict(orient="records"),
    }
    with (RESULTS_DIR / "exp1_summary.json").open("w") as fh:
        json.dump(summary, fh, indent=2, default=str)

    logger.info("Experiment 1 completed in %.1fs. FDR-sig univariate=%d, ortho=%d",
                time.time() - t0, summary["n_fdr_sig_univariate_q05"], summary["n_fdr_sig_ortho_q05"])
    return summary
