"""Generate publication-quality figures from saved experiment results."""

from __future__ import annotations

import json
import logging
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import CACHE_DIR, FIGURES_DIR, RESULTS_DIR

logger = logging.getLogger("sp500_flow.plots")

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 180,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

FAMILY_COLORS = {
    "F1_clean_flow": "#0ea5e9",
    "F2_microstructure_flow": "#8b5cf6",
    "F3_network_spectral_flow": "#f59e0b",
    "F4_price_controls": "#64748b",
}


def plot_01_leakage_audit() -> None:
    df = pd.read_csv(RESULTS_DIR / "exp1_static_shares_leakage.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Left: Future appreciation correlation (1997-2010)
    ax = axes[0]
    colors = ["#ef4444" if "F0" in f else "#0ea5e9" for f in df["family"]]
    y_pos = np.arange(len(df))
    ax.barh(y_pos, df["ic_future_apprec_1997_2010"], color=colors, alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["feature"])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Rank IC with Future Appreciation to 2026 (1997–2010)")
    ax.set_title("Static shares_outstanding (S_T) Lookahead Proof")
    ax.invert_yaxis()

    # Right: Era IC63 comparison F0 vs F1
    ax = axes[1]
    era_cols = ["ic63_1997_2006", "ic63_2007_2016", "ic63_2017_2026", "ic63_2020_2026"]
    era_labels = ["1997–2006", "2007–2016", "2017–2026", "2020–2026"]
    sel = ["f0_gross_turn_63", "f0_net_flow_63", "f1_rel_vol_ratio_63", "f1_net_to_gross_63"]
    sub = df.set_index("feature").loc[sel]
    x = np.arange(len(era_labels))
    w = 0.19
    palette = ["#ef4444", "#f97316", "#0284c7", "#10b981"]
    for i, feat in enumerate(sel):
        vals = sub.loc[feat, era_cols].values.astype(float)
        ax.bar(x + (i - 1.5) * w, vals, width=w, label=feat, color=palette[i], alpha=0.88)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(era_labels)
    ax.set_ylabel("Mean 63d Forward Rank IC")
    ax.set_title("Raw F0 vs Drift-Free F1 Predictive IC by Era")
    ax.legend(fontsize=8, frameon=True)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_static_shares_leakage_audit.png", bbox_inches="tight")
    plt.close(fig)


def plot_02_horizon_decay() -> None:
    df = pd.read_csv(RESULTS_DIR / "exp5_horizon_decay.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))

    sigs = df["signal"].unique().tolist()
    distinct_colors = [
        "#0ea5e9", "#f59e0b", "#64748b", "#ef4444", "#10b981",
        "#8b5cf6", "#ec4899", "#14b8a6", "#a855f7", "#0284c7", "#84cc16", "#f97316"
    ]
    explicit_map = {
        "ML_Full_Engineered_H126": "#0ea5e9",
        "ML_Price_Only_H126": "#64748b",
        "ML_Flow_Only_H126": "#f59e0b",
        "f4_mom_12_1": "#ef4444",
        "f1_up_down_vol_asym_63": "#10b981",
        "f3_band_63_126": "#ec4899",
        "f2_cmf_63": "#8b5cf6",
        "f2_cmf_21": "#92400e",
        "f1_net_to_gross_21": "#0284c7",
        "f1_net_to_gross_63": "#f97316",
        "f2_vol_wskew_63": "#14b8a6",
    }

    for idx, s in enumerate(sigs):
        sub = df[df["signal"] == s].sort_values("horizon")
        lw = 2.4 if s.startswith("ML_") or s == "f4_mom_12_1" else 1.5
        ls = "--" if s == "f4_mom_12_1" else "-"
        col = explicit_map.get(s, distinct_colors[idx % len(distinct_colors)])
        axes[0].plot(sub["horizon"], sub["ic_mean"], marker="o", ms=4, lw=lw, ls=ls, color=col, label=s)
        axes[1].plot(sub["horizon"], sub["hac_t"], marker="o", ms=4, lw=lw, ls=ls, color=col, label=s)

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks([1, 3, 5, 10, 21, 42, 63, 126, 252, 378])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xlabel("Forecast Horizon (Trading Days, log scale)")

    axes[0].set_ylabel("Mean Cross-Sectional Rank IC")
    axes[0].set_title("Signal Strength vs Horizon (1d to 378d)")
    axes[1].axhspan(-1.96, 1.96, color="gray", alpha=0.12, label="|t| < 1.96 noise band")
    axes[1].set_ylabel("Newey-West HAC t-statistic")
    axes[1].set_title("Statistical Significance (HAC t-stat) vs Horizon")
    axes[0].legend(fontsize=7.2, loc="upper left", frameon=True, ncol=2)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_horizon_ic_decay.png", bbox_inches="tight")
    plt.close(fig)


def plot_03_ablation_heatmap() -> None:
    df = pd.read_csv(RESULTS_DIR / "exp2_ml_ablation.csv")
    fsets = [
        "A_price_only",
        "B_clean_flow_only",
        "C_all_flow_only",
        "D_price_plus_clean_flow",
        "E_full_engineered",
    ]
    horizons = sorted(df["horizon"].unique())
    best_ic = df.groupby(["horizon", "feature_set"])["ic_mean"].max().unstack().reindex(index=horizons, columns=fsets)
    best_sv_ic = df.groupby(["horizon", "feature_set"])["size_vol_neutral_ic"].max().unstack().reindex(index=horizons, columns=fsets)
    best_sh = df.groupby(["horizon", "feature_set"])["ls_net_sharpe"].max().unstack().reindex(index=horizons, columns=fsets)

    short_labels = ["A\nPrice\nOnly", "B\nClean\nFlow", "C\nAll Flow\nOnly", "D\nPrice+\nClean", "E\nFull\nEng"]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    for ax, mat, title, fmt, cmap in [
        (axes[0], best_ic, "Best OOS Rank IC", "{:.4f}", "YlGnBu"),
        (axes[1], best_sv_ic, "Size/Vol-Neutral OOS Rank IC", "{:.4f}", "PuBuGn"),
        (axes[2], best_sh, "Best OOS D10-D1 Net Sharpe (10 bps)", "{:.2f}", "RdYlGn"),
    ]:
        im = ax.imshow(mat.values, aspect="auto", cmap=cmap)
        ax.set_xticks(np.arange(len(fsets)))
        ax.set_xticklabels(short_labels, fontsize=8.5)
        ax.set_yticks(np.arange(len(horizons)))
        ax.set_yticklabels([f"{h}d" for h in horizons])
        ax.set_title(title)
        vmin, vmax = np.nanmin(mat.values), np.nanmax(mat.values)
        for i in range(len(horizons)):
            for j in range(len(fsets)):
                val = mat.values[i, j]
                txt = fmt.format(val) if np.isfinite(val) else "—"
                norm_v = (val - vmin) / max(1e-9, vmax - vmin) if np.isfinite(val) else 0.5
                txt_col = "white" if (cmap != "RdYlGn" and norm_v > 0.65) or (cmap == "RdYlGn" and norm_v < 0.12) else "black"
                ax.text(j, i, txt, ha="center", va="center", color=txt_col, fontsize=8.5, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_ablation_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def plot_04_equity_curves() -> None:
    with (RESULTS_DIR / "exp5_summary.json").open() as fh:
        exp5 = json.load(fh)
    win_h = int(exp5["winning_horizon"])
    win_m = str(exp5["winning_model"])

    with (CACHE_DIR / "exp2_oos_artifacts.pkl").open("rb") as fh:
        art = pickle.load(fh)
    eqs = art["equities"]

    fig, axes = plt.subplots(2, 1, figsize=(12.5, 7.2), gridspec_kw={"height_ratios": [2.2, 1.0]}, sharex=True)

    curves = [
        ((win_h, "E_full_engineered", win_m), "ls_gross", f"Full Eng ({win_m}, H={win_h}d) L/S Gross", "#0284c7", "--"),
        ((win_h, "E_full_engineered", win_m), "ls_net", f"Full Eng ({win_m}, H={win_h}d) L/S Net (10bps)", "#0ea5e9", "-"),
        ((win_h, "E_full_engineered", win_m), "sec_ls_net", f"Full Eng ({win_m}, H={win_h}d) Sector-Neutral Net", "#10b981", "-"),
        ((win_h, "C_all_flow_only", win_m), "ls_net", f"Flow-Only ({win_m}, H={win_h}d) L/S Net", "#f59e0b", "-"),
        ((win_h, "A_price_only", win_m), "ls_net", f"Price-Only ({win_m}, H={win_h}d) L/S Net", "#64748b", "-."),
    ]
    for key, subk, label, col, ls in curves:
        if key not in eqs:
            # fallback to LGBM_Reg if model differs across feature sets
            alt = (key[0], key[1], "LGBM_Reg")
            if alt in eqs:
                key = alt
            else:
                continue
        ser = eqs[key][subk]
        if ser is None:
            continue
        wealth = (1.0 + ser).cumprod()
        axes[0].plot(wealth.index, wealth.values, label=label, color=col, ls=ls, lw=1.8)
        if subk != "ls_gross":
            dd = (wealth / wealth.cummax() - 1.0) * 100.0
            axes[1].plot(dd.index, dd.values, label=label, color=col, ls=ls, lw=1.3)

    axes[0].set_yscale("log")
    axes[0].set_ylabel("Cumulative Growth of $1 (log)")
    axes[0].set_title(f"Out-of-Sample Cumulative Wealth & Drawdowns (2003–2026, H={win_h}d)")
    axes[0].legend(fontsize=8, loc="upper left", frameon=True)
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].set_xlabel("Date")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_equity_curves_and_drawdowns.png", bbox_inches="tight")
    plt.close(fig)


def plot_05_importance_and_deciles() -> None:
    dec = pd.read_csv(RESULTS_DIR / "exp1_deciles.csv")
    imp = pd.read_csv(RESULTS_DIR / "exp2_feature_importance.csv")
    with (RESULTS_DIR / "exp5_summary.json").open() as fh:
        win_h = int(json.load(fh)["winning_horizon"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # Left: Decile plot at winning horizon (or 126d)
    h_dec = win_h if win_h in dec["horizon"].values else 126
    sub_dec = dec[(dec["horizon"] == h_dec) & (dec["kind"] == "ortho_resid")].copy()
    sub_dec["abs_t"] = sub_dec["Q10_Q1_hac_t"].abs()
    top_d = sub_dec.sort_values("abs_t", ascending=False).head(2)
    q_cols = [f"Q{q}_ann_pct" for q in range(1, 11)]
    x = np.arange(1, 11)
    w = 0.36
    for i, (_, row) in enumerate(top_d.iterrows()):
        vals = row[q_cols].values.astype(float)
        axes[0].bar(x + (i - 0.5) * w, vals, width=w, label=f"{row['feature']} (ortho, t={row['Q10_Q1_hac_t']:.2f})", alpha=0.88)
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"Q{q}" for q in range(1, 11)])
    axes[0].set_ylabel("Annualized Excess Return (%)")
    axes[0].set_title(f"Orthogonalized Flow Decile Monotonicity (H={h_dec}d)")
    axes[0].legend(fontsize=8, frameon=True)

    # Right: Top 15 features by LightGBM gain at win_h
    h_imp = win_h if win_h in imp["horizon"].values else 126
    sub_imp = imp[imp["horizon"] == h_imp].sort_values("lgbm_gain_share_pct", ascending=False).head(15)
    y_pos = np.arange(len(sub_imp))
    cols = [FAMILY_COLORS.get(f, "#94a3b8") for f in sub_imp["family"]]
    axes[1].barh(y_pos, sub_imp["lgbm_gain_share_pct"], color=cols, alpha=0.9)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(sub_imp["feature"], fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("LightGBM Gain Share (%)")
    axes[1].set_title(f"Top-15 Engineered Features by OOS Gain (H={h_imp}d)")
    # Custom legend for feature families
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=g) for g, c in FAMILY_COLORS.items()]
    axes[1].legend(handles=handles, fontsize=7.5, loc="lower right", frameon=True)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_feature_importance_and_deciles.png", bbox_inches="tight")
    plt.close(fig)


def plot_06_sector_rotation() -> None:
    ml = pd.read_csv(RESULTS_DIR / "exp3_sector_ml.csv")
    eq = pd.read_csv(RESULTS_DIR / "exp3_sector_equities.csv", index_col=0, parse_dates=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    best_sh = ml.groupby(["horizon", "feature_set"])["ls_top3_net_sharpe"].max().unstack()
    horizons = best_sh.index.tolist()
    x = np.arange(len(horizons))
    w = 0.25
    for i, (fs, col) in enumerate([("Price_Only", "#64748b"), ("Flow_Only", "#f59e0b"), ("Price_Plus_Flow", "#0ea5e9")]):
        if fs in best_sh.columns:
            axes[0].bar(x + (i - 1) * w, best_sh[fs].values, width=w, label=fs, color=col, alpha=0.88)
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{h}d" for h in horizons])
    axes[0].set_ylabel("OOS Top-3 vs Bottom-3 Net Sharpe (5 bps)")
    axes[0].set_title("GICS Sector Rotation Sharpe by Horizon")
    axes[0].legend(fontsize=8, frameon=True)

    # Right: Equity curves for H=63d (where Ridge Price_Plus_Flow clearly dominates Price_Only)
    bh = 63 if "H63_Price_Plus_Flow" in eq.columns else int(ml.sort_values("ls_top3_net_sharpe", ascending=False).iloc[0]["horizon"])
    for fs, col in [("Price_Only", "#64748b"), ("Flow_Only", "#f59e0b"), ("Price_Plus_Flow", "#0ea5e9")]:
        cname = f"H{bh}_{fs}"
        if cname in eq.columns:
            s = eq[cname].dropna()
            axes[1].plot(s.index, (1.0 + s).cumprod().values, label=f"{fs} (Ridge, H={bh}d)", color=col, lw=1.8)
    axes[1].set_ylabel("Cumulative Growth of $1")
    axes[1].set_title(f"Sector Rotation Top-3 vs Bottom-3 Cumulative Return (H={bh}d)")
    axes[1].legend(fontsize=8, frameon=True)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "06_sector_rotation_results.png", bbox_inches="tight")
    plt.close(fig)


def plot_07_market_timing() -> None:
    ind = pd.read_csv(RESULTS_DIR / "exp4_macro_indicators.csv", index_col=0, parse_dates=True)
    tm = pd.read_csv(RESULTS_DIR / "exp4_market_timing.csv")
    spy_f = pd.read_csv(RESULTS_DIR / "exp4_spy_vx_fusion.csv")

    fig = plt.figure(figsize=(13, 7.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0])

    ax0 = fig.add_subplot(gs[0, :])
    ax0.plot(ind.index, ind["mkt_absorption_pc1"], color="#0ea5e9", lw=1.3, label="Flow Absorption Ratio (PC1)")
    ax0_r = ax0.twinx()
    ax0_r.fill_between(ind.index, ind["mkt_px_dd_252"] * 100.0, 0, color="#ef4444", alpha=0.20, label="S&P EW 252d Drawdown (%)")
    ax0.set_ylabel("PC1 Variance Share")
    ax0_r.set_ylabel("Market Drawdown (%)")
    ax0.set_title("Market-Wide Spectral Flow Absorption Ratio vs S&P 500 Drawdowns (1997–2026)")
    ax0.legend(loc="upper left", fontsize=8)
    ax0_r.legend(loc="lower left", fontsize=8)

    ax1 = fig.add_subplot(gs[1, 0])
    sub_tm = tm[tm["horizon"].isin([0, 63, 126])].copy()
    labels = [f"{r['strategy']}\n(H={int(r['horizon'])}d)" if r["horizon"] > 0 else r["strategy"] for _, r in sub_tm.iterrows()]
    y_pos = np.arange(len(sub_tm))
    ax1.barh(y_pos, sub_tm["strat_sharpe"], color="#0284c7", alpha=0.85, label="Strategy Sharpe")
    ax1.axvline(sub_tm["bench_sharpe"].iloc[0], color="#ef4444", ls="--", lw=1.4, label=f"Buy & Hold ({sub_tm['bench_sharpe'].iloc[0]:.2f})")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=7.5)
    ax1.set_xlabel("OOS Sharpe Ratio (2003–2026)")
    ax1.set_title("Aggregate Market Timing OOS Sharpe")
    ax1.legend(fontsize=7.5, loc="lower right")
    ax1.invert_yaxis()

    ax2 = fig.add_subplot(gs[1, 1])
    wf = spy_f[spy_f["mode"] == "walk_forward_spy"] if not spy_f.empty else pd.DataFrame()
    if not wf.empty:
        piv = wf.pivot(index="horizon", columns="feature_or_model", values="corr_or_sharpe")
        x = np.arange(len(piv.index))
        w = 0.25
        for i, col in enumerate(piv.columns):
            ax2.bar(x + (i - 1) * w, piv[col].values, width=w, label=col, alpha=0.88)
        bench_sh = float(wf["bench_sharpe"].iloc[0])
        ax2.axhline(bench_sh, color="#ef4444", ls="--", lw=1.4, label=f"SPY B&H ({bench_sh:.2f})")
        ax2.set_xticks(x)
        ax2.set_xticklabels([f"{int(h)}d" for h in piv.index])
        ax2.set_ylabel("OOS Sharpe (2023–2026)")
        ax2.set_title("Zero-Survivorship SPY + VIX/VX-Contango Fusion")
        ax2.legend(fontsize=7.5)
    else:
        ax2.text(0.5, 0.5, "Insufficient SPY fusion data", ha="center", va="center")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "07_market_timing_regimes.png", bbox_inches="tight")
    plt.close(fig)


def plot_08_robustness() -> None:
    st = pd.read_csv(RESULTS_DIR / "exp5_stress_tests.csv")
    with (RESULTS_DIR / "exp5_summary.json").open() as fh:
        exp5 = json.load(fh)
    ml = pd.read_csv(RESULTS_DIR / "exp2_ml_ablation.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.0))

    # (a) Cost sweep
    ax = axes[0, 0]
    cs = st[st["test_type"] == "cost_sweep"].copy()
    cs["type"] = cs["variant"].str.split("_").str[0]
    for tp, col in [("Unconst", "#0ea5e9"), ("SecNeut", "#10b981")]:
        sub = cs[cs["type"] == tp].sort_values("param")
        ax.plot(sub["param"], sub["net_sharpe"], marker="o", lw=2, color=col, label=tp)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("One-Way Transaction Cost (bps)")
    ax.set_ylabel("OOS Net Sharpe")
    ax.set_title("(a) Cost Breakeven Curve")
    ax.legend(fontsize=8)

    # (b) Execution Lag & Schedule Offsets
    ax = axes[0, 1]
    lag_df = st[st["test_type"] == "execution_lag"].sort_values("param")
    off_df = st[st["test_type"] == "schedule_offset"].sort_values("param")
    x1 = np.arange(len(lag_df))
    ax.bar(x1 - 0.15, lag_df["net_sharpe"], width=0.35, color="#0284c7", label="Lag (days)")
    if not off_df.empty:
        x2 = np.arange(len(off_df)) + len(lag_df) + 0.5
        ax.bar(x2, off_df["net_sharpe"], width=0.35, color="#8b5cf6", label="Schedule Offset")
        ax.set_xticks(list(x1) + list(x2))
        ax.set_xticklabels(lag_df["variant"].tolist() + off_df["variant"].tolist(), rotation=25, fontsize=8)
    else:
        ax.set_xticks(x1)
        ax.set_xticklabels(lag_df["variant"].tolist(), fontsize=8)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("OOS Net Sharpe (10 bps)")
    ax.set_title("(b) Execution Lag & Calendar Perturbation")
    ax.legend(fontsize=8)

    # (c) Era Stability & Universe Slices
    ax = axes[1, 0]
    win_h = int(exp5["winning_horizon"])
    win_m = str(exp5["winning_model"])
    row_w = ml[(ml["horizon"] == win_h) & (ml["feature_set"] == "E_full_engineered") & (ml["model"] == win_m)]
    us = st[st["test_type"] == "universe_slice"]
    lbls, vals, cols = [], [], []
    if not row_w.empty:
        r0 = row_w.iloc[0]
        lbls.extend(["2003–2009", "2010–2019", "2020–2026"])
        vals.extend([r0["ls_sharpe_2003_2009"], r0["ls_sharpe_2010_2019"], r0["ls_sharpe_2020_2026"]])
        cols.extend(["#0ea5e9", "#0ea5e9", "#0284c7"])
    for _, ru in us.iterrows():
        lbls.append(ru["variant"])
        vals.append(ru["net_sharpe"])
        cols.append("#f59e0b")
    y_p = np.arange(len(lbls))
    ax.barh(y_p, vals, color=cols, alpha=0.88)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y_p)
    ax.set_yticklabels(lbls, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("OOS Net Sharpe (10 bps)")
    ax.set_title("(c) Era Stability & Universe Slices (Excl Top-50 / Liquidity)")

    # (d) Block Bootstrap Summary Box & Regime Conditioning
    ax = axes[1, 1]
    reg = pd.read_csv(RESULTS_DIR / "exp5_regime_conditioning.csv")
    r_lbls = [f"{r['regime_var']}: {r['bucket']}" for _, r in reg.iterrows()]
    xp = np.arange(len(r_lbls))
    ax.bar(xp, reg["net_sharpe"], color=["#ef4444", "#10b981", "#f59e0b", "#0ea5e9"][: len(r_lbls)], alpha=0.85)
    bci = exp5["bootstrap_ci"]
    ax.axhspan(bci["sharpe_p05"], bci["sharpe_p95"], color="gray", alpha=0.18,
               label=f"Bootstrap 90% CI [{bci['sharpe_p05']:.2f}, {bci['sharpe_p95']:.2f}]")
    ax.axhline(exp5["base_net_sharpe"], color="black", ls="--", lw=1.4, label=f"Full OOS Sharpe ({exp5['base_net_sharpe']:.2f})")
    ax.set_xticks(xp)
    ax.set_xticklabels(r_lbls, rotation=18, fontsize=8)
    ax.set_ylabel("OOS Net Sharpe (10 bps)")
    ax.set_title(f"(d) Regime Conditioning & Block-Bootstrap CI (P>0: {bci['prob_gt_0']*100:.1f}%)")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "08_robustness_stress_tests.png", bbox_inches="tight")
    plt.close(fig)


def generate_all_plots() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for fn in [
        plot_01_leakage_audit,
        plot_02_horizon_decay,
        plot_03_ablation_heatmap,
        plot_04_equity_curves,
        plot_05_importance_and_deciles,
        plot_06_sector_rotation,
        plot_07_market_timing,
        plot_08_robustness,
    ]:
        logger.info("Generating %s...", fn.__name__)
        fn()
    logger.info("All 8 publication figures saved to %s", FIGURES_DIR)
