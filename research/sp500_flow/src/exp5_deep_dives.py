"""Experiment 5: Fine-grained Horizon Decay, Regime Conditioning, & Robustness Stress Tests."""

from __future__ import annotations

import json
import logging
import pickle
import time
from typing import Any

import numpy as np
import pandas as pd

from .data import (
    ALL_DECAY_HORIZONS,
    CACHE_DIR,
    RESULTS_DIR,
    compute_forward_targets,
    load_panel,
)
from .exp1_univariate_audit import _orthogonalize_against_controls, rank_gaussianize_df
from .features import build_feature_bundle
from .validation import (
    compute_rank_ic_series,
    simulate_tranche_portfolio,
    summarize_ic_series,
)

logger = logging.getLogger("sp500_flow.exp5")


def _block_bootstrap_ci(
    daily_ret: pd.Series,
    block_len: int = 21,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    r = daily_ret.dropna().values
    n = len(r)
    if n < block_len * 3:
        return {"sharpe_p05": np.nan, "sharpe_median": np.nan, "sharpe_p95": np.nan, "prob_gt_0": np.nan}
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_len))
    sharpes = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, n - block_len + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_len) for s in starts])[:n]
        rb = r[idx]
        sd = np.std(rb, ddof=1)
        sharpes[b] = (np.mean(rb) / sd) * np.sqrt(252.0) if sd > 1e-12 else 0.0
    return {
        "sharpe_p05": float(np.percentile(sharpes, 5)),
        "sharpe_median": float(np.percentile(sharpes, 50)),
        "sharpe_p95": float(np.percentile(sharpes, 95)),
        "prob_gt_0": float(np.mean(sharpes > 0.0)),
    }


def run_exp5(use_cache: bool = True) -> dict[str, Any]:
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_panel(use_cache=use_cache)
    bundle = build_feature_bundle(panel, use_cache=use_cache)

    # Load Exp1 top ortho signals & Exp2 OOS predictions
    exp1_ortho = pd.read_csv(RESULTS_DIR / "exp1_orthogonalized_ic.csv")
    exp2_res = pd.read_csv(RESULTS_DIR / "exp2_ml_ablation.csv")
    with (CACHE_DIR / "exp2_oos_artifacts.pkl").open("rb") as fh:
        artifacts = pickle.load(fh)
    oos_preds: dict[tuple[int, str, str], pd.DataFrame] = artifacts["preds"]

    sample_dates = next(iter(bundle.features.values())).index
    valid_dates = sample_dates[sample_dates >= "1997-01-01"]

    # 1. Fine-grained Horizon Decay Curve (H = 1 .. 378 trading days)
    logger.info("Computing 12-horizon signal decay curve (1d -> 378d)...")
    decay_targets = compute_forward_targets(panel.close, panel.sector_series, horizons=ALL_DECAY_HORIZONS, lag_days=1)

    # Pick key representative flow features + best long-horizon ML models
    # Top 4 orthogonalized features at H=126 + core Nashboard clean flow + price momentum benchmark
    top_ortho_126 = (
        exp1_ortho[exp1_ortho["horizon"] == 126]
        .sort_values("hac_t", key=lambda s: s.abs(), ascending=False)
        .head(4)["feature"]
        .tolist()
    )
    decay_signals: dict[str, pd.DataFrame] = {
        "f1_net_to_gross_21": bundle.features["f1_net_to_gross_21"].loc[valid_dates],
        "f1_net_to_gross_63": bundle.features["f1_net_to_gross_63"].loc[valid_dates],
        "f1_up_down_vol_asym_63": bundle.features["f1_up_down_vol_asym_63"].loc[valid_dates],
        "f4_mom_12_1": bundle.features["f4_mom_12_1"].loc[valid_dates],
    }
    for fn in top_ortho_126:
        if fn not in decay_signals:
            decay_signals[fn] = bundle.features[fn].loc[valid_dates]

    # Add OOS ML predictions trained at H=63 or H=126 (testing horizon generalization across 1..378d!)
    for tag, key in [
        ("ML_Price_Only_H126", (126, "A_price_only", "LGBM_Reg")),
        ("ML_Flow_Only_H126", (126, "C_all_flow_only", "LGBM_Reg")),
        ("ML_Full_Engineered_H126", (126, "E_full_engineered", "Regime_Ensemble")),
    ]:
        if key in oos_preds:
            decay_signals[tag] = oos_preds[key]

    decay_rows: list[dict[str, Any]] = []
    for h in ALL_DECAY_HORIZONS:
        tgt = decay_targets[h]["fwd_ret"]
        for sname, sig in decay_signals.items():
            ic_s = compute_rank_ic_series(sig, tgt.reindex(sig.index), min_obs=100)
            st = summarize_ic_series(ic_s, horizon_days=h, step_days=5)
            decay_rows.append({"horizon": h, "signal": sname, **st})
    decay_df = pd.DataFrame(decay_rows)
    decay_df.to_csv(RESULTS_DIR / "exp5_horizon_decay.csv", index=False)

    # 2. Identify winning long/medium-horizon Full Engineered strategy from Exp 2 (H >= 21)
    med_long = exp2_res[(exp2_res["horizon"] >= 21) & (exp2_res["feature_set"] == "E_full_engineered")]
    best_row = med_long.sort_values("ls_net_sharpe", ascending=False).iloc[0]
    best_h = int(best_row["horizon"])
    best_model = str(best_row["model"])
    if (best_h, "E_full_engineered", best_model) not in oos_preds:
        # fallback to Regime_Ensemble or LGBM_Reg
        for cand in ("Regime_Ensemble", "LGBM_Reg", "GRN_ICNet", "Ridge"):
            if (best_h, "E_full_engineered", cand) in oos_preds:
                best_model = cand
                break

    win_scores = oos_preds[(best_h, "E_full_engineered", best_model)]
    price_scores = oos_preds.get((best_h, "A_price_only", best_model), oos_preds.get((best_h, "A_price_only", "LGBM_Reg")))
    flow_scores = oos_preds.get((best_h, "C_all_flow_only", best_model), oos_preds.get((best_h, "C_all_flow_only", "LGBM_Reg")))
    reb_step = 5 if best_h <= 21 else 20
    step_idx = 1 if reb_step == 5 else 4
    sub_win = win_scores.iloc[::step_idx]

    logger.info("Running Stress Tests on Winning Model: H=%d, model=%s (E_full_engineered)", best_h, best_model)

    # 3. Cost Sweep (0, 5, 10, 15, 25, 50 bps) & Execution Lag Sensitivity (0d, 1d, 2d)
    stress_rows: list[dict[str, Any]] = []
    for bps in (0.0, 5.0, 10.0, 15.0, 25.0, 50.0):
        for sec_neut in (False, True):
            bt = simulate_tranche_portfolio(
                sub_win,
                panel.close,
                panel.sector_series,
                horizon_days=best_h,
                rebalance_step=reb_step,
                top_q=0.10,
                bottom_q=0.10,
                sector_neutral=sec_neut,
                long_only=False,
                cost_bps=bps,
                lag_days=1,
            )
            stress_rows.append(
                {
                    "test_type": "cost_sweep",
                    "variant": f"{'SecNeut' if sec_neut else 'Unconst'}_{int(bps)}bps",
                    "param": bps,
                    "net_sharpe": bt["net_sharpe"],
                    "net_ann_ret_pct": bt["net_ann_ret_pct"],
                    "net_max_dd_pct": bt["net_max_dd_pct"],
                    "sharpe_2020_2026": bt["sharpe_2020_2026"],
                }
            )

    for lag in (0, 1, 2, 5):
        bt = simulate_tranche_portfolio(
            sub_win,
            panel.close,
            panel.sector_series,
            horizon_days=best_h,
            rebalance_step=reb_step,
            top_q=0.10,
            bottom_q=0.10,
            sector_neutral=False,
            long_only=False,
            cost_bps=10.0,
            lag_days=lag,
        )
        stress_rows.append(
            {
                "test_type": "execution_lag",
                "variant": f"lag_{lag}d",
                "param": float(lag),
                "net_sharpe": bt["net_sharpe"],
                "net_ann_ret_pct": bt["net_ann_ret_pct"],
                "net_max_dd_pct": bt["net_max_dd_pct"],
                "sharpe_2020_2026": bt["sharpe_2020_2026"],
            }
        )

    # 4. Rebalance Schedule Perturbation (shifted offsets 0..3 when step_idx == 4)
    if step_idx > 1:
        for off in range(step_idx):
            bt = simulate_tranche_portfolio(
                win_scores.iloc[off::step_idx],
                panel.close,
                panel.sector_series,
                horizon_days=best_h,
                rebalance_step=reb_step,
                top_q=0.10,
                bottom_q=0.10,
                sector_neutral=False,
                long_only=False,
                cost_bps=10.0,
                lag_days=1,
            )
            stress_rows.append(
                {
                    "test_type": "schedule_offset",
                    "variant": f"offset_{off}",
                    "param": float(off),
                    "net_sharpe": bt["net_sharpe"],
                    "net_ann_ret_pct": bt["net_ann_ret_pct"],
                    "net_max_dd_pct": bt["net_max_dd_pct"],
                    "sharpe_2020_2026": bt["sharpe_2020_2026"],
                }
            )

    # 5. Mega-Cap Top-50 Exclusion & Liquidity Conditioning (causal trailing 63d dollar-vol)
    dvol_63 = bundle.features["f4_log_dvol_63"].reindex(win_scores.index)
    dvol_rank = dvol_63.rank(axis=1, ascending=False)
    no_mega_scores = win_scores.where(dvol_rank > 50, np.nan)
    bt_no_mega = simulate_tranche_portfolio(
        no_mega_scores.iloc[::step_idx],
        panel.close,
        panel.sector_series,
        horizon_days=best_h,
        rebalance_step=reb_step,
        top_q=0.10,
        bottom_q=0.10,
        sector_neutral=False,
        long_only=False,
        cost_bps=10.0,
        lag_days=1,
    )
    stress_rows.append(
        {
            "test_type": "universe_slice",
            "variant": "Excl_Top50_DollarVol",
            "param": 50.0,
            "net_sharpe": bt_no_mega["net_sharpe"],
            "net_ann_ret_pct": bt_no_mega["net_ann_ret_pct"],
            "net_max_dd_pct": bt_no_mega["net_max_dd_pct"],
            "sharpe_2020_2026": bt_no_mega["sharpe_2020_2026"],
        }
    )

    # High vs Low Liquidity halves + Top-200 Large-Cap & Size/Vol-Neutralized (survivorship control)
    med_dv = dvol_63.median(axis=1)
    top_liq = win_scores.where(dvol_63.ge(med_dv, axis=0), np.nan)
    bot_liq = win_scores.where(dvol_63.lt(med_dv, axis=0), np.nan)
    top200_full = win_scores.where(dvol_rank <= 200, np.nan)
    top200_price = price_scores.where(dvol_rank <= 200, np.nan) if price_scores is not None else None
    top200_flow = flow_scores.where(dvol_rank <= 200, np.nan) if flow_scores is not None else None

    sv_ctrls = [
        rank_gaussianize_df(bundle.features["f4_log_dvol_63"].reindex(win_scores.index)),
        rank_gaussianize_df(bundle.features["f4_vol_63"].reindex(win_scores.index)),
    ]
    sv_neut_full = _orthogonalize_against_controls(rank_gaussianize_df(win_scores), sv_ctrls, min_obs=100)
    sv_neut_price = (
        _orthogonalize_against_controls(rank_gaussianize_df(price_scores), sv_ctrls, min_obs=100)
        if price_scores is not None
        else None
    )
    sv_neut_flow = (
        _orthogonalize_against_controls(rank_gaussianize_df(flow_scores), sv_ctrls, min_obs=100)
        if flow_scores is not None
        else None
    )

    slice_candidates = [
        ("TopHalf_Liquidity", top_liq),
        ("BottomHalf_Liquidity", bot_liq),
        ("Top200_LargeCap_FullEng", top200_full),
        ("Top200_LargeCap_PriceOnly", top200_price),
        ("Top200_LargeCap_FlowOnly", top200_flow),
        ("SizeVolNeut_FullEng", sv_neut_full),
        ("SizeVolNeut_PriceOnly", sv_neut_price),
        ("SizeVolNeut_FlowOnly", sv_neut_flow),
    ]
    for tag, s_sub in slice_candidates:
        if s_sub is None:
            continue
        bt_l = simulate_tranche_portfolio(
            s_sub.iloc[::step_idx],
            panel.close,
            panel.sector_series,
            horizon_days=best_h,
            rebalance_step=reb_step,
            top_q=0.10,
            bottom_q=0.10,
            sector_neutral=False,
            long_only=False,
            cost_bps=10.0,
            lag_days=1,
        )
        stress_rows.append(
            {
                "test_type": "universe_slice",
                "variant": tag,
                "param": 0.5,
                "net_sharpe": bt_l["net_sharpe"],
                "net_ann_ret_pct": bt_l["net_ann_ret_pct"],
                "net_max_dd_pct": bt_l["net_max_dd_pct"],
                "sharpe_2020_2026": bt_l["sharpe_2020_2026"],
            }
        )

    # 6. Regime Conditioning & Block-Bootstrap 95% CI on Baseline Winning Strategy
    bt_base = simulate_tranche_portfolio(
        sub_win,
        panel.close,
        panel.sector_series,
        horizon_days=best_h,
        rebalance_step=reb_step,
        top_q=0.10,
        bottom_q=0.10,
        sector_neutral=False,
        long_only=False,
        cost_bps=10.0,
        lag_days=1,
    )
    boot_ci = _block_bootstrap_ci(bt_base["daily_net"], block_len=21, n_boot=1000)

    # Outlier-day trimming (drop top/bottom 1% days)
    dn = bt_base["daily_net"]
    q01, q99 = dn.quantile(0.01), dn.quantile(0.99)
    dn_trim = dn[(dn >= q01) & (dn <= q99)]
    trim_sharpe = float((dn_trim.mean() / dn_trim.std(ddof=1)) * np.sqrt(252.0))
    stress_rows.append(
        {
            "test_type": "outlier_trim",
            "variant": "Trim_1pct_Tails",
            "param": 0.01,
            "net_sharpe": trim_sharpe,
            "net_ann_ret_pct": float(dn_trim.mean() * 252.0 * 100.0),
            "net_max_dd_pct": np.nan,
            "sharpe_2020_2026": np.nan,
        }
    )

    # Regime breakdown of winning strategy IC & Net Sharpe (High vs Low Vol; High vs Low Flow Absorption)
    ret1 = panel.close.astype(np.float64).pct_change(fill_method=None)
    mkt_vol_21 = (ret1.mean(axis=1).rolling(21).std() * np.sqrt(252.0)).reindex(dn.index).ffill()
    abs_pc1 = bundle.mkt_spectral["flow_absorption_pc1"].reindex(dn.index).ffill()
    regime_rows: list[dict[str, Any]] = []
    for rname, ser in [("MarketVol_21d", mkt_vol_21), ("FlowAbsorption_PC1", abs_pc1)]:
        med_val = ser.median()
        for bucket, mask in [("High", ser >= med_val), ("Low", ser < med_val)]:
            sub_r = dn[mask]
            sh = float((sub_r.mean() / sub_r.std(ddof=1)) * np.sqrt(252.0)) if len(sub_r) > 60 else np.nan
            regime_rows.append(
                {
                    "regime_var": rname,
                    "bucket": bucket,
                    "n_days": int(len(sub_r)),
                    "net_sharpe": sh,
                    "ann_ret_pct": float(sub_r.mean() * 252.0 * 100.0),
                }
            )

    stress_df = pd.DataFrame(stress_rows)
    stress_df.to_csv(RESULTS_DIR / "exp5_stress_tests.csv", index=False)
    regime_df = pd.DataFrame(regime_rows)
    regime_df.to_csv(RESULTS_DIR / "exp5_regime_conditioning.csv", index=False)

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "winning_horizon": best_h,
        "winning_model": best_model,
        "base_net_sharpe": bt_base["net_sharpe"],
        "bootstrap_ci": boot_ci,
        "stress_tests": stress_rows,
        "regime_conditioning": regime_rows,
    }
    with (RESULTS_DIR / "exp5_summary.json").open("w") as fh:
        json.dump(summary, fh, indent=2, default=str)

    logger.info("Experiment 5 completed in %.1fs", time.time() - t0)
    return summary
