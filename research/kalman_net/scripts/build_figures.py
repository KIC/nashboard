"""Generate 8 publication-grade diagnostic figures for the Kalman-Net research report."""

from __future__ import annotations

import os
import pickle

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from kf_nn import CACHE_DIR, FIGURES_DIR, RESULTS_DIR


def _style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
    })


def main() -> None:
    _style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Load CSVs & bundles
    sa_abl = pd.read_csv(RESULTS_DIR / "single_ablation_h21.csv")
    sa_smooth = pd.read_csv(RESULTS_DIR / "single_smoothness_frontier.csv")
    sa_shoot = pd.read_csv(RESULTS_DIR / "single_multi_horizon_shootout.csv")
    mv_abl = pd.read_csv(RESULTS_DIR / "multi_ablation_h21.csv")
    mv_shoot = pd.read_csv(RESULTS_DIR / "multi_covariance_shootout.csv")
    mv_rets = pd.read_csv(RESULTS_DIR / "multi_minvar_daily_returns.csv", index_col=0, parse_dates=True)
    enc = pd.read_csv(RESULTS_DIR / "options_encompassing_spy.csv")
    vrp = pd.read_csv(RESULTS_DIR / "options_vrp_quantiles.csv")
    tail = pd.read_csv(RESULTS_DIR / "options_trend_tail_asymmetry.csv")
    strat = pd.read_csv(RESULTS_DIR / "options_strategy_backtest.csv")
    slip = pd.read_csv(RESULTS_DIR / "options_slippage_sensitivity.csv")
    vm = pd.read_csv(RESULTS_DIR / "long_sample_vol_managed.csv")
    vm_c = pd.read_csv(RESULTS_DIR / "long_sample_vol_managed_curves.csv", index_col=0, parse_dates=True)
    spy_ts = pd.read_csv(RESULTS_DIR / "options_spy_timeseries_h21.csv", index_col=0, parse_dates=True)
    eq_dh = pd.read_csv(RESULTS_DIR / "options_equity_dh_skew_21d.csv", index_col=0, parse_dates=True)

    with (CACHE_DIR / "single_asset_oos_bundle.pkl").open("rb") as fh:
        sa_b = pickle.load(fh)
    with (CACHE_DIR / "multivariate_oos_bundle.pkl").open("rb") as fh:
        mv_b = pickle.load(fh)

    # ---- Figure 1: Filter Calibration & Ablation Ladder ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    x = np.arange(len(sa_abl))
    axes[0].bar(x, sa_abl["qlike"], color="#2563eb", alpha=0.85, label="All 503 stocks")
    axes[0].bar(x, sa_abl["qlike_top200"], color="#0f766e", alpha=0.6, width=0.5, label="Top-200")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(sa_abl["label"], rotation=30, ha="right")
    axes[0].set_ylabel("Mean Daily CS QLIKE (lower = better)")
    axes[0].set_title("Single-Asset Ablation Ladder (h=21)")
    axes[0].legend(fontsize=8)

    axes[1].plot(x, sa_abl["mean_nis"], "o-", color="#dc2626", lw=2, label="Single-Asset NIS")
    axes[1].axhline(1.0, color="black", ls="--", lw=1, label="Ideal calibrated = 1.0")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(sa_abl["label"], rotation=30, ha="right")
    axes[1].set_ylabel("Mean NIS")
    axes[1].set_title("Single-Asset Filter Calibration (NIS)")
    axes[1].legend(fontsize=8)

    xm = np.arange(len(mv_abl))
    axes[2].bar(xm, mv_abl["qlike_1000p"], color="#7c3aed", alpha=0.85)
    axes[2].set_xticks(xm)
    axes[2].set_xticklabels(mv_abl["label"], rotation=30, ha="right")
    axes[2].set_ylabel("QLIKE over 1,000 Random Portfolios")
    axes[2].set_title("Multivariate 11-Sector Ablation (h=21)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_filter_calibration_and_ablation.png", dpi=150)
    plt.close(fig)

    # ---- Figure 2: Single-Asset Volatility Shootout ----
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    sub2008 = sa_shoot[(sa_shoot["era"] == "2008-2026") & (~sa_shoot["model"].isin(["KalmanNet_TrendZ"]))]
    hs = [5, 21, 63]
    models_p = ["KalmanNet_Single", "EM_KF_Static", "EWMA_94", "EWMA_97", "GARCH_11", "GJR_GARCH_11", "HAR_RV"]
    w = 0.11
    colors = ["#1d4ed8", "#64748b", "#f59e0b", "#d97706", "#059669", "#047857", "#dc2626"]
    for i, m in enumerate(models_p):
        vals = [sub2008[(sub2008["h"] == h) & (sub2008["model"] == m)]["qlike"].values[0] for h in hs]
        axes[0].bar(np.arange(len(hs)) + (i - 3) * w, vals, width=w, color=colors[i], label=m)
    axes[0].set_xticks(np.arange(len(hs)))
    axes[0].set_xticklabels([f"h={h}d" for h in hs])
    axes[0].set_ylabel("Mean Daily CS QLIKE (lower = better)")
    axes[0].set_title("503-Stock OOS Variance QLIKE (2008–2026)")
    axes[0].legend(fontsize=7.5, ncol=2)

    ql_df = sa_b["daily_cs_qlike_h21"].dropna().rolling(63).mean()
    for col, c in [("KalmanNet", "#1d4ed8"), ("EWMA_94", "#f59e0b"), ("GJR_GARCH", "#047857"), ("HAR_RV", "#dc2626")]:
        if col in ql_df.columns:
            axes[1].plot(ql_df.index, ql_df[col], lw=1.3, color=c, label=col)
    axes[1].set_title("63d Rolling Daily CS QLIKE (h=21)")
    axes[1].set_ylabel("QLIKE")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_single_asset_vol_shootout.png", dpi=150)
    plt.close(fig)

    # ---- Figure 3: Multivariate Sector Covariance & Dispersion ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    mv_h21 = mv_shoot[mv_shoot["h"] == 21]
    axes[0].bar(np.arange(len(mv_h21)), mv_h21["qlike_1000p"], color=["#1d4ed8"] + ["#64748b"] * (len(mv_h21) - 1))
    axes[0].set_xticks(np.arange(len(mv_h21)))
    axes[0].set_xticklabels(mv_h21["model"], rotation=30, ha="right")
    axes[0].set_ylabel("1,000-Portfolio QLIKE (lower = better)")
    axes[0].set_title("11-Sector Covariance Shootout (h=21)")

    # Min-Var Equity Curves
    for col, c in [("EqualWeight", "#94a3b8"), ("EWMA_Cov_94", "#f59e0b"), ("Ledoit_Wolf", "#059669"), ("KalmanNet_Multi", "#1d4ed8")]:
        if col in mv_rets.columns:
            eq = (1.0 + mv_rets[col].fillna(0.0)).cumprod()
            axes[1].plot(eq.index, eq, lw=1.4, color=c, label=col)
    axes[1].set_title("Long-Only Sector Min-Var Portfolio (5 bps)")
    axes[1].set_ylabel("Growth of $1")
    axes[1].legend(fontsize=8)

    # Dispersion forecast vs realized
    ev_m = mv_b["eval_mask_h21"]
    d_dates = mv_b["dates"][ev_m]
    axes[2].plot(d_dates, mv_b["disp_fwd_h21"][ev_m] * np.sqrt(252) * 100, color="#64748b", alpha=0.65, lw=1.0, label="Realized 21d Dispersion")
    axes[2].plot(d_dates, mv_b["disp_hat_h21"][ev_m] * np.sqrt(252) * 100, color="#7c3aed", lw=1.2, label="KalmanNet disp_hat")
    axes[2].set_title("Cross-Sectional Sector Dispersion (ann. %)")
    axes[2].set_ylabel("Dispersion (%)")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_multivariate_sector_cov_dispersion.png", dpi=150)
    plt.close(fig)

    # ---- Figure 4: Trend Strength, Turning Points & Smoothness Tradeoff ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    axes[0].plot(sa_smooth["smoothness"], sa_smooth["tracking_rmse"], "o-", color="#1d4ed8", lw=2)
    for _, rw in sa_smooth.iterrows():
        axes[0].annotate(f"w={rw['w_smooth']}", (rw["smoothness"], rw["tracking_rmse"]), fontsize=7.5, xytext=(4, 4), textcoords="offset points")
    axes[0].set_xlabel("Slope Smoothness std(Δslope)/std(r)")
    axes[0].set_ylabel("Level Tracking RMSE")
    axes[0].set_title("Smoothness vs Tracking Tradeoff")

    sub_tr = sa_shoot[(sa_shoot["era"] == "2008-2026") & (sa_shoot["h"] == 21) & (sa_shoot["rank_ic_trend"].notna())]
    axes[1].bar(np.arange(len(sub_tr)), sub_tr["rank_ic_trend"], color="#0f766e", alpha=0.85)
    axes[1].axhline(0.0, color="black", lw=0.8)
    axes[1].set_xticks(np.arange(len(sub_tr)))
    axes[1].set_xticklabels(sub_tr["model"], rotation=30, ha="right")
    axes[1].set_ylabel("OOS Rank IC vs z_fwd (h=21)")
    axes[1].set_title("Single-Asset Trend Strength IC")

    axes[2].bar(np.arange(len(tail)), tail["ic_fwd_21d_ret"], color="#2563eb", alpha=0.8, label="IC vs SPY 21d ret")
    axes[2].bar(np.arange(len(tail)) + 0.35, tail["ic_short_put_minus_call"], width=0.35, color="#dc2626", alpha=0.7, label="IC vs Short Put–Call")
    axes[2].axhline(0.0, color="black", lw=0.8)
    axes[2].set_xticks(np.arange(len(tail)) + 0.17)
    axes[2].set_xticklabels(tail["signal"], rotation=35, ha="right", fontsize=7.5)
    axes[2].set_title("SPY Tail-Asymmetry & Trend IC (2021–26)")
    axes[2].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_trend_strength_and_turning_points.png", dpi=150)
    plt.close(fig)

    # ---- Figure 5: SPY Predicted Vol vs VIX vs Realized Vol ----
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 6.8), sharex=True)
    axes[0].plot(spy_ts.index, spy_ts["vix_ann"] * 100, color="#dc2626", lw=1.2, label="^VIX (Implied Vol %)")
    axes[0].plot(spy_ts.index, spy_ts["rv21_ann"] * 100, color="#0f172a", lw=1.0, alpha=0.75, label="Realized 21d Vol (%)")
    axes[0].plot(spy_ts.index, spy_ts["kf_single_vol21"] * 100, color="#1d4ed8", lw=1.2, label="KalmanNet Single Vol (%)")
    axes[0].plot(spy_ts.index, spy_ts["kf_multi_vol21"] * 100, color="#7c3aed", lw=1.1, ls="--", label="KalmanNet Multi Proxy (%)")
    axes[0].set_ylabel("Annualized Vol (%)")
    axes[0].set_title("SPY Implied Vol (^VIX) vs Kalman-Net Predicted Vol vs Realized 21d Vol (2021–2026)")
    axes[0].legend(ncol=4, fontsize=8)

    spread_kf = (spy_ts["vix_ann"] - spy_ts["kf_single_vol21"]) * 100
    axes[1].fill_between(spy_ts.index, 0, spread_kf, where=spread_kf >= 0, color="#16a34a", alpha=0.35, label="VIX > KF Pred (sell vol signal)")
    axes[1].fill_between(spy_ts.index, 0, spread_kf, where=spread_kf < 0, color="#dc2626", alpha=0.45, label="VIX < KF Pred (buy vol signal)")
    axes[1].axhline(0.0, color="black", lw=0.8)
    axes[1].set_ylabel("VIX − KF Pred (vol pts)")
    axes[1].set_title("Predicted Variance Risk Premium Spread (^VIX − KalmanNet Single)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_spy_predicted_vol_vs_vix_and_rv.png", dpi=150)
    plt.close(fig)

    # ---- Figure 6: VRP Quintile Stratification & Encompassing ----
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    q_order = ["Q1_Low", "Q2", "Q3", "Q4", "Q5_High"]
    w = 0.2
    for i, (m, c) in enumerate([("KF_Single_Q", "#1d4ed8"), ("KF_Multi_Proxy", "#7c3aed"), ("HAR_RV", "#dc2626"), ("GJR_GARCH", "#059669")]):
        sub_q = vrp[(vrp["model"] == m) & (vrp["quintile"].isin(q_order))]
        vals = [sub_q[sub_q["quintile"] == q]["mean_realized_vrp"].values[0] * 100 for q in q_order]
        axes[0].bar(np.arange(5) + (i - 1.5) * w, vals, width=w, color=c, label=m)
    axes[0].axhline(0.0, color="black", lw=0.8)
    axes[0].set_xticks(np.arange(5))
    axes[0].set_xticklabels(q_order)
    axes[0].set_ylabel("Realized VRP = VIX − RV_fwd (vol pts)")
    axes[0].set_title("Realized VRP by Quintile of (VIX − Pred Vol)")
    axes[0].legend(fontsize=8)

    enc21 = enc[(enc["h"] == 21) & (~enc["model"].str.contains("VIX"))]
    axes[1].barh(enc21["model"], enc21["enc_t_pred"], color="#2563eb", alpha=0.85)
    axes[1].axvline(1.96, color="#dc2626", ls="--", lw=1, label="t = +1.96")
    axes[1].axvline(-1.96, color="#dc2626", ls="--", lw=1)
    axes[1].set_xlabel("Encompassing HAC t-stat on log(pred_var) given log(^VIX)")
    axes[1].set_title("Incremental Info Beyond ^VIX (h=21)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "06_options_vrp_quantile_and_encompassing.png", dpi=150)
    plt.close(fig)

    # ---- Figure 7: SPY Options Strategy Backtest (Delta-Hedged, Skew, 1% slippage) ----
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))
    show_cols = [
        ("Bench_Always_Short_Strangle", "#0f172a", "Always Short 30d Strangle"),
        ("RawVol_KF_Single_Q", "#1d4ed8", "RawVol KF Single"),
        ("VRPAdj_KF_Single_Q", "#3b82f6", "VRPAdj KF Single"),
        ("RawVol_HAR_RV", "#dc2626", "RawVol HAR-RV"),
        ("DirVol_KF_Single_tz_0.5", "#059669", "DirVol KF Single (τ=0.5)"),
        ("DirShield_KF_Single_tz_0.5", "#10b981", "DirShield KF Single (τ=0.5)"),
        ("RawVX_Contango_Sign", "#f59e0b", "VX Contango Sign"),
    ]
    for col, c, lbl in show_cols:
        if col in eq_dh.columns:
            eq = (1.0 + eq_dh[col].fillna(0.0)).cumprod()
            axes[0].plot(eq.index, eq, lw=1.4, color=c, label=lbl)
    axes[0].set_title("SPY 30Δ Options Cumulative Return (DH, Skew, 1% slip)")
    axes[0].set_ylabel("Growth of $1 Notional")
    axes[0].legend(fontsize=7.5)

    sub_s = strat[strat["regime"] == "DH_Skew_21d"].sort_values("sharpe", ascending=True).tail(14)
    bars_c = ["#dc2626" if "Bench" in s else ("#1d4ed8" if "KF" in s else "#64748b") for s in sub_s["strategy"]]
    axes[1].barh(sub_s["strategy"], sub_s["sharpe"], color=bars_c, alpha=0.85)
    axes[1].axvline(0.0, color="black", lw=0.8)
    axes[1].set_xlabel("Annualized Sharpe Ratio (2021–2026, lag=1)")
    axes[1].set_title("Top Options Strategies Sharpe Comparison")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "07_options_strategy_backtest.png", dpi=150)
    plt.close(fig)

    # ---- Figure 8: Slippage Sensitivity & 20-Year Long-Sample Vol-Managed ----
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    for st_name, c in [("Always_Short", "#0f172a"), ("RawVol_KF_Single", "#1d4ed8"), ("RawVol_HAR_RV", "#dc2626")]:
        ss = slip[slip["strategy"] == st_name]
        axes[0].plot(ss["slippage_pct"] * 100, ss["sharpe"], "o-", color=c, lw=2, label=st_name)
    axes[0].axhline(0.0, color="black", lw=0.8)
    axes[0].set_xlabel("Round-Trip Slippage (% of Option Premium)")
    axes[0].set_ylabel("Sharpe Ratio (DH_Skew_21d)")
    axes[0].set_title("Options Cost / Slippage Sensitivity")
    axes[0].legend(fontsize=8)

    for col, c in [("Buy_and_Hold_EW", "#94a3b8"), ("VolMgmt_EWMA94", "#f59e0b"), ("VolMgmt_GJR_GARCH", "#059669"), ("VolMgmt_HAR_RV", "#dc2626"), ("VolMgmt_KF_Single", "#1d4ed8"), ("VolMgmt_KF_Multi", "#7c3aed")]:
        if col in vm_c.columns:
            eq = (1.0 + vm_c[col].fillna(0.0)).cumprod()
            axes[1].plot(eq.index, eq, lw=1.3, color=c, label=col)
    axes[1].set_title("2008–2026 Vol-Managed Portfolio (Target 15%, 5 bps)")
    axes[1].set_ylabel("Growth of $1")
    axes[1].set_yscale("log")
    axes[1].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "08_cost_skew_sensitivity_and_long_sample_vol_mgmt.png", dpi=150)
    plt.close(fig)

    print("Generated all 8 figures in", FIGURES_DIR)


if __name__ == "__main__":
    main()
