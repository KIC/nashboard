"""Generate all 7 final publication-quality figures for research/macro_factor_alloc/REPORT.md."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-nashboard")

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from backtest import BacktestConfig, RISK_ASSETS, run_backtest
from stage5_final_champion import allocate_strict_dd_single

ROOT = SRC_DIR.parents[0]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 9.3,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
})


def build_champions() -> dict:
    ds = pd.read_pickle(DATA_DIR / "feature_dataset.pkl")
    s4 = pd.read_pickle(DATA_DIR / "stage4_outputs.pkl")
    cache = pd.read_pickle(DATA_DIR / "wf_preds_cache.pkl")
    rets, cash_ret, X_full = ds["returns"], ds["cash_ret"], ds["features"]
    ap, p21, pred_dsv = s4["alpha_preds"], cache["preds_21"], s4["pred_dsv"]
    spy_full = (
        0.30 * p21["ridge"].fillna(0.0)
        + 0.30 * p21["enet"].fillna(0.0)
        + 0.25 * p21["pls"].fillna(0.0)
        + 0.15 * p21["ridge_hi"].fillna(0.0)
    )["SPY"]
    sig_ns = pd.DataFrame({"SPY": spy_full, "GLD": ap["noseas_ens"]["GLD"], "TLT": ap["noseas_ens"]["TLT"]}, index=rets.index)
    cfg = BacktestConfig(cost_bps=5.0, borrow_spread_bps=100.0, max_gross=2.0, max_single=2.0, execution_lag=1)
    idx08 = rets.loc["2008-01-02":].index

    champs = {
        "Champion_Weekly_2x": run_backtest(
            allocate_strict_dd_single(sig_ns, pred_dsv, rets, cash_ret, X_full, entry_thr=0.08, high_thr=0.48, target_dvol=0.075, gap_vol_cap=0.30, max_weight=2.0, dd_budget=0.145, smooth_span=5, rebal_every=5, conv_exp=1.35, use_vol_regime=True, start_date="2008-01-02"),
            rets, cash_ret, cfg,
        ),
        "Champion_Monthly_2x": run_backtest(
            allocate_strict_dd_single(sig_ns, pred_dsv, rets, cash_ret, X_full, entry_thr=0.08, high_thr=0.48, target_dvol=0.075, gap_vol_cap=0.30, max_weight=2.0, dd_budget=0.145, smooth_span=10, rebal_every=21, conv_exp=1.35, use_vol_regime=True, start_date="2008-01-02"),
            rets, cash_ret, cfg,
        ),
        "Champion_Aggr_2x": run_backtest(
            allocate_strict_dd_single(sig_ns, pred_dsv, rets, cash_ret, X_full, entry_thr=0.08, high_thr=0.48, target_dvol=0.075, gap_vol_cap=0.35, max_weight=2.0, dd_budget=None, smooth_span=10, rebal_every=21, conv_exp=1.35, use_vol_regime=True, start_date="2008-01-02"),
            rets, cash_ret, cfg,
        ),
        "Bench_EW_3": run_backtest(pd.DataFrame({"SPY": 1/3, "GLD": 1/3, "TLT": 1/3}, index=idx08), rets, cash_ret, cfg),
        "Bench_SPY_BH": run_backtest(pd.DataFrame({"SPY": 1.0, "GLD": 0.0, "TLT": 0.0}, index=idx08), rets, cash_ret, cfg),
    }
    w6040 = pd.DataFrame(np.nan, index=idx08, columns=RISK_ASSETS); w6040.loc[idx08[::21], RISK_ASSETS] = [0.6, 0.0, 0.4]
    champs["Bench_60_40"] = run_backtest(w6040.ffill().fillna(0.0), rets, cash_ret, cfg)
    rv21_spy = rets["SPY"].fillna(0.0).ewm(span=21, min_periods=10).std() * np.sqrt(252.0)
    wvt = pd.DataFrame(np.nan, index=idx08, columns=RISK_ASSETS)
    wvt.loc[idx08[::5], "SPY"] = (0.12 / rv21_spy.reindex(idx08[::5]).clip(lower=0.05)).clip(0.0, 2.0)
    wvt.loc[idx08[::5], ["GLD", "TLT"]] = 0.0
    champs["Bench_VolTgt_SPY_12"] = run_backtest(wvt.ffill().fillna(0.0), rets, cash_ret, cfg)
    return champs


def plot_01_granger() -> None:
    df = pd.read_csv(RES_DIR / "granger_lead_lag_table.csv")
    sig = df[df["fdr_q"] < 0.08].head(18).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0), gridspec_kw={"width_ratios": [1.35, 1.0]})
    colors = ["#059669" if q < 0.01 else ("#0284c7" if q < 0.05 else "#94a3b8") for q in sig["fdr_q"]]
    labels = [f"{r.hypothesis} (L={int(r.lag_months)}m)" for r in sig.itertuples()]
    axes[0].barh(labels, sig["f_stat"], color=colors, height=0.72)
    axes[0].set_title("Top Granger Lead-Lag F-Statistics (Monthly, 1995–2026)")
    axes[0].set_xlabel("Granger F-Stat (green: FDR q<0.01, blue: q<0.05, grey: q<0.08)")
    axes[1].barh(labels, sig["delta_r2"] * 100.0, color=colors, height=0.72)
    axes[1].set_title("Incremental Explanatory Power (ΔR² %)")
    axes[1].set_xlabel("ΔR² added beyond target's own lags (%)")
    axes[1].set_yticklabels([])
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_granger_lead_lag_matrix.png", bbox_inches="tight")
    plt.close(fig)


def plot_02_equity(champs: dict) -> None:
    pick = [
        ("Champion_Weekly_2x",  "Champion Weekly 2x (NoSeas, DD14)",  "#059669", 2.2, "-"),
        ("Champion_Monthly_2x", "Champion Monthly 2x (NoSeas, DD14)", "#2563eb", 2.0, "-"),
        ("Champion_Aggr_2x",    "Champion Aggr 2x (No DD Brake)",     "#7c3aed", 1.7, "-"),
        ("Bench_EW_3",          "Bench: EW-3 (SPY/GLD/TLT)",          "#0f172a", 1.3, "--"),
        ("Bench_60_40",         "Bench: 60/40 SPY/TLT",               "#64748b", 1.2, "--"),
        ("Bench_SPY_BH",        "Bench: SPY Buy & Hold",              "#dc2626", 1.3, ":"),
    ]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.8, 7.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    for k, lbl, col, lw, ls in pick:
        eq = champs[k]["equity"]
        m = champs[k]["metrics"]
        ax1.plot(eq.index, eq.values, label=f"{lbl}  [SRt={m['sortino']:.2f}, CAGR={m['cagr']*100:.1f}%, DD={m['max_dd']*100:.1f}%]", color=col, linewidth=lw, linestyle=ls)
        dd = (eq / eq.cummax() - 1.0) * 100.0
        ax2.plot(dd.index, dd.values, color=col, linewidth=max(1.0, lw - 0.4), linestyle=ls)
    ax1.set_yscale("log")
    ax1.set_ylabel("Cumulative Growth of $1 (log scale, net)")
    ax1.set_title("Out-of-Sample Equity Curves & Drawdowns (2008–2026, lag=1d, 5bps + 100bps borrow)")
    ax1.legend(loc="upper left", fontsize=8.0)
    ax2.axhline(-15.0, color="#dc2626", linestyle="--", linewidth=1.2, label="-15% Target DD")
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_ylim(-60, 2)
    ax2.legend(loc="lower left", fontsize=8.2)
    ax2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_equity_curves_and_drawdowns.png", bbox_inches="tight")
    plt.close(fig)


def plot_03_weights(champs: dict) -> None:
    w = champs["Champion_Monthly_2x"]["weights"][RISK_ASSETS].resample("W").mean()
    cash = (1.0 - w.sum(axis=1)).clip(lower=0.0)
    borrowed = (w.sum(axis=1) - 1.0).clip(lower=0.0)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.8, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.0, 1.0]})
    ax1.stackplot(w.index, w["SPY"], w["GLD"], w["TLT"], labels=["SPY", "GLD", "TLT"], colors=["#2563eb", "#d97706", "#0d9488"], alpha=0.88)
    ax1.axhline(1.0, color="#0f172a", linestyle="--", linewidth=0.9, label="1.0x Unlevered")
    ax1.axhline(2.0, color="#dc2626", linestyle=":", linewidth=0.9, label="2.0x Max Cap")
    ax1.set_ylim(0, 2.12)
    ax1.set_ylabel("Asset Weight (x)")
    ax1.set_title("Single-Asset Leveraged Allocation Timeline — Champion Monthly 2x (NoSeas, 2008–2026)")
    ax1.legend(loc="upper left", ncol=5, fontsize=8.5)
    ax2.fill_between(cash.index, 0, cash.values * 100.0, color="#94a3b8", alpha=0.72, label="Cash Held (%)")
    ax2.fill_between(borrowed.index, 0, -borrowed.values * 100.0, color="#e11d48", alpha=0.68, label="Margin Borrowed (%)")
    ax2.axhline(0, color="#0f172a", linewidth=0.8)
    ax2.set_ylabel("Cash / Margin (%)")
    ax2.legend(loc="lower left", ncol=2, fontsize=8.5)
    ax2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_sparse_allocation_timeline.png", bbox_inches="tight")
    plt.close(fig)


def plot_04_ablation() -> None:
    abl = pd.read_csv(RES_DIR / "feature_block_ablation.csv")
    fi = pd.read_csv(RES_DIR / "lgbm_feature_importance.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4))
    lobo = abl[abl["step_type"] == "leave_one_out"].sort_values("sortino_2008")
    base = 0.921
    colors = ["#dc2626" if v < base - 0.05 else ("#f59e0b" if v < base else "#059669") for v in lobo["sortino_2008"]]
    axes[0].barh(lobo["block"], lobo["sortino_2008"], color=colors, height=0.72)
    axes[0].axvline(base, color="#0f172a", linestyle="--", linewidth=1.3, label=f"Full 12-Block Baseline ({base:.3f})")
    axes[0].set_xlabel("OOS Sortino When Block Is Dropped (2008–2026)")
    axes[0].set_title("Leave-One-Block-Out Ablation (Red = Dropping Hurts Most)")
    axes[0].legend(fontsize=8.2)
    blk_gain = fi.groupby("block")["gain_pct"].sum().div(3.0).sort_values()
    axes[1].barh(blk_gain.index, blk_gain.values, color="#475569", height=0.7)
    axes[1].set_xlabel("Mean LightGBM Split Gain Share (%, 2015–2026)")
    axes[1].set_title("Feature-Family Importance (SPY / GLD / TLT Avg)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_feature_ablation_and_importance.png", bbox_inches="tight")
    plt.close(fig)


def plot_05_sparsity_and_frontier() -> None:
    df = pd.read_csv(RES_DIR / "sparsity_leverage_frontier.csv")
    sub = df[df["score_model"] == "ens_lin_21"]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))
    # Left: Mode comparison bars (Sortino & CAGR)
    keep = sub[sub["risk_control"] == "hybrid_regime"].copy()
    lbls = [f"{r.mode}\n({r.max_w:.1f}x)" for r in keep.itertuples()]
    x = np.arange(len(keep))
    axes[0].bar(x - 0.18, keep["sortino"], width=0.36, color="#059669", label="Sortino")
    axes[0].bar(x + 0.18, keep["sharpe"], width=0.36, color="#2563eb", label="Sharpe")
    axes[0].axhline(0.956, color="#0f172a", linestyle="--", linewidth=1.0, label="Bench EW-3 (0.956)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(lbls, fontsize=7.0, rotation=28)
    axes[0].set_ylabel("Risk-Adjusted Ratio (2008–2026)")
    axes[0].set_title("Sparsity & Leverage Comparison (ens_lin_21, hybrid_regime)")
    axes[0].legend(fontsize=8.0)

    # Right: Risk-control comparison (none vs alltime_cppi vs rolling_252 vs hybrid_regime)
    rc_sub = sub[(sub["mode"] == "single_2x") & (sub["max_w"] == 2.0) & (sub["target_dvol"] == 0.115)].copy()
    x2 = np.arange(len(rc_sub))
    axes[1].bar(x2 - 0.18, rc_sub["sortino"], width=0.36, color="#059669", label="Sortino")
    axes[1].bar(x2 + 0.18, rc_sub["max_dd"].abs() * 100.0 / 30.0, width=0.36, color="#e11d48", alpha=0.8, label="MaxDD / 30% (scaled)")
    for i, r in enumerate(rc_sub.itertuples()):
        axes[1].text(i + 0.18, abs(r.max_dd) * 100.0 / 30.0 + 0.03, f"{r.max_dd*100:.0f}%", ha="center", fontsize=7.5)
    axes[1].set_xticks(x2); axes[1].set_xticklabels(rc_sub["risk_control"], fontsize=8.5)
    axes[1].set_title("Risk-Control Architecture (Single-Asset 2.0x)")
    axes[1].legend(fontsize=8.0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_sparsity_and_risk_control.png", bbox_inches="tight")
    plt.close(fig)


def plot_06_plateau() -> None:
    pl = pd.read_csv(RES_DIR / "stage5_plateau_heatmap.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9))
    for ax, col, title in [
        (axes[0], "sortino_08", "2008–2026 Sortino Plateau (matched_noseas, 100% ≥ 1.0)"),
        (axes[1], "sortino_15", "2015–2026 Sortino Plateau (matched_noseas, 100% ≥ 1.0)"),
    ]:
        sub = pl[(pl["model"] == "matched_noseas") & (pl["thr"] == 0.08)]
        piv = sub.pivot(index="dvol", columns="gap_vol_cap", values=col)
        im = ax.imshow(piv.values, cmap="YlGn", vmin=0.95, vmax=1.38, aspect="auto")
        ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels([f"{c:.2f}" for c in piv.columns])
        ax.set_yticks(range(len(piv.index))); ax.set_yticklabels([f"{r:.3f}" for r in piv.index])
        ax.set_xlabel("Daily Gap-Safe Vol Cap")
        ax.set_ylabel("Base Target Downside Vol")
        ax.set_title(title, fontsize=9.8)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                ax.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", color="#0f172a", fontsize=9.5, fontweight="bold")
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_parameter_plateau_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def plot_07_stress_and_yearly(champs: dict) -> None:
    st = pd.read_csv(RES_DIR / "stage5_stress_tests.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))
    for strat, col, mk in [
        ("Final_MatchedNS_2x_Bal", "#059669", "o"),
        ("Final_Matched_2x_Balanced", "#2563eb", "s"),
        ("Final_Matched_2x_Aggr", "#7c3aed", "^"),
    ]:
        sub = st[(st["strategy"] == strat) & (st["cost_bps"] == 5) & (st["lag_d"] == 1)].sort_values("borrow_spread_bps")
        axes[0].plot(sub["borrow_spread_bps"], sub["sortino"], marker=mk, color=col, linewidth=2.0, label=strat)
    axes[0].axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.1, label="Sortino = 1.0 Target")
    axes[0].set_xlabel("Margin Borrow Spread over T-Bill (bps/yr)")
    axes[0].set_ylabel("OOS Sortino (2008–2026)")
    axes[0].set_title("Borrow-Spread Cost Resilience (5 bps ETF cost, lag=1d)")
    axes[0].legend(fontsize=8.0)

    # Right: Year-by-year net returns Champion Monthly vs SPY
    yrs = list(range(2008, 2027))
    r_c, r_s = [], []
    for y in yrs:
        sc = champs["Champion_Monthly_2x"]["daily_ret"].loc[f"{y}-01-01":f"{y}-12-31"]
        ss = champs["Bench_SPY_BH"]["daily_ret"].loc[f"{y}-01-01":f"{y}-12-31"]
        r_c.append(float((1.0 + sc).prod() - 1.0) * 100.0)
        r_s.append(float((1.0 + ss).prod() - 1.0) * 100.0)
    x = np.arange(len(yrs))
    axes[1].bar(x - 0.2, r_c, width=0.4, color="#059669", label="Champion Monthly 2x")
    axes[1].bar(x + 0.2, r_s, width=0.4, color="#94a3b8", label="SPY Buy & Hold")
    axes[1].axhline(0, color="#0f172a", linewidth=0.8)
    axes[1].set_xticks(x); axes[1].set_xticklabels([str(y)[2:] for y in yrs], fontsize=8.0)
    axes[1].set_ylabel("Annual Net Return (%)")
    axes[1].set_title("Year-by-Year Net Returns (2008–2026)")
    axes[1].legend(fontsize=8.2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_stress_tests_and_yearly.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    champs = build_champions()
    plot_01_granger()
    plot_02_equity(champs)
    plot_03_weights(champs)
    plot_04_ablation()
    plot_05_sparsity_and_frontier()
    plot_06_plateau()
    plot_07_stress_and_yearly(champs)
    print(f"[PLOTS] Generated 7 figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
