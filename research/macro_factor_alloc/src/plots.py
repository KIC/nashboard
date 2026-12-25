"""Generate publication-quality diagnostic figures for the Sparse Sortino Macro-Factor Study."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-nashboard")

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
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
    "font.size": 9.5,
    "legend.frameon": True,
    "legend.framealpha": 0.9,
})


def plot_granger() -> None:
    df = pd.read_csv(RES_DIR / "granger_lead_lag_table.csv")
    sig = df[df["fdr_q"] < 0.08].head(20).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    colors = ["#059669" if q < 0.01 else ("#0284c7" if q < 0.05 else "#94a3b8") for q in sig["fdr_q"]]
    labels = [f"{r.hypothesis} (L={int(r.lag_months)}m)" for r in sig.itertuples()]
    axes[0].barh(labels, sig["f_stat"], color=colors, edgecolor="none", height=0.72)
    axes[0].set_title("Top Granger Lead-Lag F-Statistics (Monthly, 1995–2026)")
    axes[0].set_xlabel("Granger F-Stat (green: FDR q<0.01, blue: q<0.05, grey: q<0.08)")

    axes[1].barh(labels, sig["delta_r2"] * 100.0, color=colors, edgecolor="none", height=0.72)
    axes[1].set_title("Incremental Explanatory Power (ΔR² %)")
    axes[1].set_xlabel("ΔR² added beyond target's own lags (%)")
    axes[1].set_yticklabels([])

    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_granger_lead_lag_matrix.png", bbox_inches="tight")
    plt.close(fig)


def plot_equity_and_dd(out: dict) -> None:
    res = out["results"]
    pick = [
        ("Single2xDD_macro_regime_noCrashGate", "Macro Regime 1-Asset 2x (DD Brake)", "#059669", 2.2, "-"),
        ("Single2xDD_ens_meta", "Meta Ensemble 1-Asset 2x (DD Brake)", "#2563eb", 2.0, "-"),
        ("Single2xDD_ens_pure_ml_mh", "Pure ML Multi-Horizon 1-Asset 2x", "#7c3aed", 1.7, "-"),
        ("Bench_VolTgt_SPY_12", "Bench: SPY 12% Vol-Target (2x)", "#f59e0b", 1.4, "--"),
        ("Bench_60_40", "Bench: 60/40 SPY/TLT", "#64748b", 1.3, "--"),
        ("Bench_SPY_BH", "Bench: SPY Buy & Hold", "#dc2626", 1.4, ":"),
    ]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.8, 7.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})

    for key, label, col, lw, ls in pick:
        if key not in res:
            continue
        eq = res[key]["equity"]
        m = res[key]["metrics"]
        lbl = f"{label}  [SRt={m['sortino']:.2f}, CAGR={m['cagr']*100:.1f}%, DD={m['max_dd']*100:.1f}%]"
        ax1.plot(eq.index, eq.values, label=lbl, color=col, linewidth=lw, linestyle=ls)
        peaks = eq.cummax()
        dd = (eq / peaks - 1.0) * 100.0
        ax2.plot(dd.index, dd.values, color=col, linewidth=max(1.0, lw - 0.4), linestyle=ls)

    ax1.set_yscale("log")
    ax1.set_ylabel("Cumulative Growth of $1 (log scale, net)")
    ax1.set_title("Out-of-Sample Equity Curves & Drawdowns (2008–2026, lag=1d, 5bps + 100bps borrow)")
    ax1.legend(loc="upper left", fontsize=8.2)

    ax2.axhline(-15.0, color="#dc2626", linestyle="--", linewidth=1.2, label="-15% MaxDD Target")
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_ylim(-60, 2)
    ax2.legend(loc="lower left", fontsize=8.2)
    ax2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_equity_curves_and_drawdowns.png", bbox_inches="tight")
    plt.close(fig)


def plot_weights_timeline(out: dict) -> None:
    res = out["results"]
    key = "Single2xDD_ens_meta" if "Single2xDD_ens_meta" in res else "Single2xDD_macro_regime_noCrashGate"
    w = res[key]["weights"][["SPY", "GLD", "TLT"]].resample("W").mean()
    cash = (1.0 - w.sum(axis=1)).clip(lower=0.0)
    borrowed = (w.sum(axis=1) - 1.0).clip(lower=0.0)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.8, 6.4), sharex=True, gridspec_kw={"height_ratios": [2.0, 1.0]})
    ax1.stackplot(
        w.index, w["SPY"], w["GLD"], w["TLT"],
        labels=["SPY", "GLD", "TLT"],
        colors=["#2563eb", "#d97706", "#0d9488"], alpha=0.88,
    )
    ax1.axhline(1.0, color="#0f172a", linestyle="--", linewidth=0.9, label="1.0x Unlevered")
    ax1.axhline(2.0, color="#dc2626", linestyle=":", linewidth=0.9, label="2.0x Max Cap")
    ax1.set_ylim(0, 2.1)
    ax1.set_ylabel("Asset Weight (x)")
    ax1.set_title(f"Sparse Single-Asset Leveraged Allocation Timeline — {key} (2008–2026)")
    ax1.legend(loc="upper left", ncol=5, fontsize=8.5)

    ax2.fill_between(cash.index, 0, cash.values * 100.0, color="#94a3b8", alpha=0.7, label="Cash Held (%)")
    ax2.fill_between(borrowed.index, 0, -borrowed.values * 100.0, color="#e11d48", alpha=0.65, label="Margin Borrowed (%)")
    ax2.axhline(0, color="#0f172a", linewidth=0.8)
    ax2.set_ylabel("Cash / Margin (%)")
    ax2.legend(loc="lower left", ncol=2, fontsize=8.5)
    ax2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_sparse_allocation_timeline.png", bbox_inches="tight")
    plt.close(fig)


def plot_sparsity_frontier() -> None:
    df = pd.read_csv(RES_DIR / "sparsity_leverage_frontier.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2))

    for sm, col, mk in [("macro_regime", "#059669", "o"), ("ens_meta", "#2563eb", "s")]:
        sub = df[df["score_model"] == sm]
        axes[0].scatter(sub["max_dd"].abs() * 100.0, sub["sortino"], s=55 + sub["pct_single_asset"] * 75, c=col, marker=mk, alpha=0.8, label=sm)
        for r in sub.itertuples():
            if r.mode in ("dense_soft", "single_1x", "single_2x", "single_2x_dd") and r.target_dvol in (0.11, 0.12, 0.16):
                axes[0].annotate(f"{r.mode} ({r.max_w:.1f}x)", (abs(r.max_dd) * 100, r.sortino), fontsize=6.8, xytext=(4, 2), textcoords="offset points")
    axes[0].axvline(15.0, color="#dc2626", linestyle="--", linewidth=1.2, label="15% MaxDD Limit")
    axes[0].set_xlabel("Max Drawdown Magnitude (%)")
    axes[0].set_ylabel("OOS Sortino Ratio")
    axes[0].set_title("Sortino vs MaxDD (bubble size = Single-Asset %)")
    axes[0].legend(fontsize=8.2)

    sub_m = df[(df["score_model"] == "macro_regime") & (df["dd_brake"] == True) & (df["trend_guard"] == True)]
    labels = [f"{r.mode}\n{r.max_w:.1f}x" for r in sub_m.itertuples()]
    x = np.arange(len(sub_m))
    w = 0.36
    axes[1].bar(x - w / 2, sub_m["pct_single_asset"] * 100.0, width=w, color="#059669", label="Single-Asset %")
    axes[1].bar(x + w / 2, sub_m["top10pct_up_capture"] * 100.0, width=w, color="#2563eb", label="Top-10% Up-Month Capture %")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=7.2, rotation=25)
    axes[1].set_title("Sparsity & Top-Decile Upside Capture (Macro Regime)")
    axes[1].set_ylabel("Percent (%)")
    axes[1].legend(fontsize=8.2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_sparsity_leverage_frontier.png", bbox_inches="tight")
    plt.close(fig)


def plot_ablation_and_importance() -> None:
    abl = pd.read_csv(RES_DIR / "feature_block_ablation.csv")
    fi = pd.read_csv(RES_DIR / "lgbm_feature_importance.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.4))

    cum = abl[abl["step_type"] == "cumulative"]
    x = np.arange(len(cum))
    axes[0].plot(x, cum["sortino_2008"], marker="o", color="#059669", linewidth=2.0, label="2008–2026 Sortino")
    axes[0].plot(x, cum["sortino_2015"], marker="s", color="#2563eb", linewidth=2.0, label="2015–2026 Sortino")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cum["block"], rotation=40, ha="right", fontsize=7.8)
    axes[0].set_ylabel("OOS Sortino (Single-Asset 2x DD)")
    axes[0].set_title("Cumulative Feature-Block Ablation (PLS Walk-Forward)")
    axes[0].legend(fontsize=8.5)

    blk_gain = fi.groupby("block")["gain_pct"].sum().div(3.0).sort_values()
    axes[1].barh(blk_gain.index, blk_gain.values, color="#475569", height=0.7)
    axes[1].set_xlabel("Mean LightGBM Split Gain Share (%, 2015–2026)")
    axes[1].set_title("Feature-Family Importance (SPY / GLD / TLT Avg)")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_feature_ablation_and_importance.png", bbox_inches="tight")
    plt.close(fig)


def plot_stress_and_regimes() -> None:
    st = pd.read_csv(RES_DIR / "stress_tests.csv")
    reg = pd.read_csv(RES_DIR / "regime_breakdown.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.2))

    # Left: Borrow spread sensitivity (at cost=5bps, lag=1)
    for strat, col, mk in [
        ("Single2xDD_macro_regime_noCrashGate", "#059669", "o"),
        ("Single2xDD_ens_meta", "#2563eb", "s"),
        ("Single2xDD_ens_pure_ml_mh", "#7c3aed", "^"),
    ]:
        sub = st[(st["strategy"] == strat) & (st["cost_bps"] == 5) & (st["lag_d"] == 1)].sort_values("borrow_spread_bps")
        if len(sub):
            axes[0].plot(sub["borrow_spread_bps"], sub["sortino"], marker=mk, color=col, linewidth=2.0, label=strat.replace("Single2xDD_", ""))
    axes[0].set_xlabel("Margin Borrow Spread over T-Bill (bps/yr)")
    axes[0].set_ylabel("OOS Sortino (2008–2026)")
    axes[0].set_title("Leverage Financing Cost Sensitivity (5 bps ETF cost, lag=1d)")
    axes[0].legend(fontsize=8.2)

    # Right: Regime Sortino grouped bars
    piv = reg.pivot(index="regime", columns="strategy", values="sortino")
    keep = [c for c in ["Single2xDD_macro_regime_noCrashGate", "Single2xDD_ens_meta", "Bench_VolTgt_SPY_12", "Bench_60_40", "Bench_SPY_BH"] if c in piv.columns]
    piv = piv[keep]
    piv.columns = [c.replace("Single2xDD_", "").replace("Bench_", "B:") for c in piv.columns]
    piv.plot(kind="bar", ax=axes[1], width=0.78, color=["#059669", "#2563eb", "#f59e0b", "#64748b", "#dc2626"][:len(keep)])
    axes[1].axhline(0, color="#0f172a", linewidth=0.8)
    axes[1].set_ylabel("Subperiod Sortino")
    axes[1].set_title("Performance Across Macro Regimes (2008–2026)")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].legend(fontsize=7.2, loc="best")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_stress_tests_and_regimes.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out = pd.read_pickle(DATA_DIR / "experiment_outputs.pkl")
    plot_granger()
    plot_equity_and_dd(out)
    plot_weights_timeline(out)
    plot_sparsity_frontier()
    plot_ablation_and_importance()
    plot_stress_and_regimes()
    print(f"[PLOTS] Generated 6 figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
