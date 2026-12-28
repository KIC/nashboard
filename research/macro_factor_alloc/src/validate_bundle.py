"""Automated sanity gate & Old-vs-New PR summary generator for Model Portfolio bundles.

Exits non-zero (preventing a PR from being opened) if any safety invariant fails.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
import subprocess
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BUNDLE_PATH = REPO_ROOT / "backend" / "app" / "assets" / "model_portfolio_bundle.json.gz"


def _load_gz_json(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rb") as fh:
        return json.loads(fh.read().decode("utf-8"))


def _load_git_head_bundle(rel_path: str) -> dict[str, Any] | None:
    try:
        raw = subprocess.check_output(
            ["git", "show", f"HEAD:{rel_path}"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return json.loads(gzip.decompress(raw).decode("utf-8"))


def _parse_iso(val: str | None) -> date | None:
    if not val:
        return None
    try:
        return date.fromisoformat(val[:10])
    except ValueError:
        return None


def _parse_signal_float(b: dict[str, Any] | None, key: str) -> float | None:
    if not b:
        return None
    for s in (b.get("drift_monitor") or {}).get("signals", []):
        if s.get("key") == key:
            raw = str(s.get("value", ""))
            m = re.search(r"[-+]?\d+(?:\.\d+)?", raw)
            if m:
                return float(m.group(0))
    return None


def _check_bundle(
    new_b: dict[str, Any],
    old_b: dict[str, Any] | None,
    *,
    ref_today: date,
    force: bool = False,
    allow_regression: bool = False,
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    # 1. Newer as_of_date
    new_dt = _parse_iso(new_b.get("as_of_date"))
    old_dt = _parse_iso(old_b.get("as_of_date")) if old_b else None
    if new_dt is None:
        errors.append(f"Invalid new as_of_date: {new_b.get('as_of_date')!r}")
    elif old_dt is not None and new_dt <= old_dt:
        msg = f"as_of_date ({new_dt}) is not strictly newer than previous ({old_dt})"
        if force:
            warnings.append(f"{msg} (allowed because force=true)")
        else:
            errors.append(msg)

    # 2. Freshness & upstream data_sources
    sources = new_b.get("data_sources", [])
    if len(sources) < 20:
        errors.append(f"Expected >= 20 data_sources, got {len(sources)}")
    stale_feeds = []
    for src in sources:
        dt_s = _parse_iso(src.get("last_date"))
        max_age = int(src.get("max_age_days", 7))
        age = (ref_today - dt_s).days if dt_s else 9999
        if age > max_age:
            stale_feeds.append(f"{src.get('label', src.get('source_id'))} ({age}d > {max_age}d)")
    if new_dt is not None and (ref_today - new_dt).days > 5:
        errors.append(
            f"Bundle as_of_date {new_dt} is {(ref_today - new_dt).days}d old (> 5d threshold)"
        )
    if stale_feeds:
        errors.append(f"Stale upstream feed(s): {', '.join(stale_feeds[:6])}")

    # 3. Weights sanity
    weights = new_b.get("current_weights_pct", {})
    if not weights:
        errors.append("current_weights_pct is empty")
    else:
        vals = list(weights.values())
        if any((not isinstance(v, (int, float))) or not math.isfinite(float(v)) for v in vals):
            errors.append(f"current_weights_pct contains NaN/inf: {weights}")
        else:
            total = sum(float(v) for v in vals)
            if abs(total - 100.0) > 0.2:
                errors.append(f"current_weights_pct sums to {total:.2f} (expected 100.0 ± 0.2)")

    # 4. History / events / backtest metric guardrails
    hist_len = len(new_b.get("history", []))
    evt_len = len(new_b.get("events", []))
    m = new_b.get("metrics_2008_2026", {})
    sortino = float(m.get("sortino", float("nan")))
    max_dd = float(m.get("max_dd_pct", float("nan")))
    if hist_len <= 4500:
        errors.append(f"history length {hist_len} <= 4500")
    if evt_len <= 500:
        errors.append(f"events length {evt_len} <= 500")
    if not math.isfinite(sortino) or sortino < 1.50:
        errors.append(f"metrics_2008_2026.sortino={sortino} < 1.50")
    if not math.isfinite(max_dd) or max_dd < -25.0:
        errors.append(f"metrics_2008_2026.max_dd_pct={max_dd} < -25.0")

    # 5. Drift monitor check
    dm = new_b.get("drift_monitor") or {}
    dm_status = dm.get("overall_status", "unknown")
    if dm_status == "critical":
        errors.append("drift_monitor.overall_status == 'critical'")
    elif dm_status == "warning":
        warnings.append("drift_monitor.overall_status == 'warning' — review signals carefully before merging.")
    elif dm_status != "healthy":
        errors.append(f"Unexpected drift_monitor.overall_status: {dm_status!r}")

    # 6. Relative-delta guardrails vs HEAD (protects against silent model regressions)
    if old_b is not None:
        om = old_b.get("metrics_2008_2026") or {}
        old_sortino = float(om.get("sortino", float("nan")))
        old_sharpe = float(om.get("sharpe", float("nan")))
        old_max_dd = float(om.get("max_dd_pct", float("nan")))
        old_turn = float(om.get("ann_turnover", float("nan")))
        new_sharpe = float(m.get("sharpe", float("nan")))
        new_turn = float(m.get("ann_turnover", float("nan")))

        rel_errors: list[str] = []
        if math.isfinite(old_sortino) and math.isfinite(sortino):
            ds_val = sortino - old_sortino
            if ds_val < -0.25:
                rel_errors.append(f"Sortino dropped {ds_val:+.3f} vs HEAD ({old_sortino:.3f} -> {sortino:.3f}, max drop -0.25)")
            elif ds_val < -0.10:
                warnings.append(f"Sortino shifted {ds_val:+.3f} vs HEAD ({old_sortino:.3f} -> {sortino:.3f})")

        if math.isfinite(old_sharpe) and math.isfinite(new_sharpe):
            dsh = new_sharpe - old_sharpe
            if dsh < -0.20:
                rel_errors.append(f"Sharpe dropped {dsh:+.3f} vs HEAD ({old_sharpe:.3f} -> {new_sharpe:.3f}, max drop -0.20)")

        if math.isfinite(old_max_dd) and math.isfinite(max_dd):
            ddd = max_dd - old_max_dd
            if ddd < -5.0:
                rel_errors.append(f"MaxDD worsened {ddd:+.2f}pp vs HEAD ({old_max_dd:.2f}% -> {max_dd:.2f}%, max worsening -5.0pp)")

        if math.isfinite(old_turn) and old_turn > 0 and math.isfinite(new_turn):
            if new_turn > old_turn * 1.50:
                rel_errors.append(f"Turnover spiked {new_turn / old_turn:.2f}× vs HEAD ({old_turn:.2f}× -> {new_turn:.2f}×, max 1.50×)")

        old_ic = _parse_signal_float(old_b, "alpha_ic")
        new_ic = _parse_signal_float(new_b, "alpha_ic")
        if new_ic is not None and new_ic < -0.02:
            rel_errors.append(f"252d Rank IC is negative ({new_ic:+.3f} < -0.020)")
        elif old_ic is not None and new_ic is not None:
            dic = new_ic - old_ic
            if dic < -0.15:
                rel_errors.append(f"252d Rank IC dropped {dic:+.3f} vs HEAD ({old_ic:+.3f} -> {new_ic:+.3f}, max drop -0.15)")
            elif dic < -0.08:
                warnings.append(f"252d Rank IC shifted {dic:+.3f} vs HEAD ({old_ic:+.3f} -> {new_ic:+.3f})")

        new_dsv = _parse_signal_float(new_b, "dsv_calib")
        if new_dsv is not None and (new_dsv < 0.40 or new_dsv > 1.60):
            rel_errors.append(f"DSV Calibration {new_dsv:.2f}× outside safe band [0.40×, 1.60×]")

        if allow_regression:
            warnings.extend(f"{msg} (allowed via --allow-regression)" for msg in rel_errors)
        else:
            errors.extend(rel_errors)

    return errors, warnings


def _fmt_weights(w: dict[str, Any] | None) -> str:
    if not w:
        return "—"
    return ", ".join(f"{k} {float(v):.1f}%" for k, v in w.items())


def _fmt_gate(b: dict[str, Any] | None) -> str:
    if not b:
        return "—"
    g = b.get("allocation_gate") or {}
    if not g:
        return "—"
    syms = "/".join(g.get("pair_symbols", []))
    return (
        f"`{g.get('active_mode')}` ({syms} 126d corr {g.get('pair_corr_126', 0):+.2f}, "
        f"CPI {g.get('cpi_yoy_pct', 0):.2f}% / 6m {g.get('cpi_accel_6m_pct', 0):+.2f}%)"
    )


def _fmt_metrics(b: dict[str, Any] | None) -> str:
    if not b:
        return "—"
    m = b.get("metrics_2008_2026") or {}
    return (
        f"Sortino `{m.get('sortino')}` · Sharpe `{m.get('sharpe')}` · "
        f"CAGR `{m.get('cagr_pct')}%` · MaxDD `{m.get('max_dd_pct')}%`"
    )


def _sig_val(b: dict[str, Any] | None, key: str) -> str:
    if not b:
        return "—"
    for s in (b.get("drift_monitor") or {}).get("signals", []):
        if s.get("key") == key:
            return f"`{s.get('value')}` ({s.get('status')})"
    return "—"


def _fmt_delta(new_b: dict[str, Any], old_b: dict[str, Any] | None, path: str, fmt: str = "+.3f", suffix: str = "") -> str:
    if not old_b:
        return "—"
    if path.startswith("sig:"):
        key = path[4:]
        nv = _parse_signal_float(new_b, key)
        ov = _parse_signal_float(old_b, key)
    else:
        nv = (new_b.get("metrics_2008_2026") or {}).get(path)
        ov = (old_b.get("metrics_2008_2026") or {}).get(path)
    if nv is None or ov is None:
        return "—"
    return f"`{format(float(nv) - float(ov), fmt)}{suffix}`"


def _render_markdown(
    new_b: dict[str, Any],
    old_b: dict[str, Any] | None,
    errors: list[str],
    warnings: list[str],
) -> str:
    status_badge = "PASS" if not errors else "FAIL"
    lines = [
        f"## Model Portfolio Quarterly Retrain Summary ({status_badge})",
        "",
        f"- **Model**: `{new_b.get('model_version')}`",
        f"- **History / Events / Feeds**: `{len(new_b.get('history', []))}` days · "
        f"`{len(new_b.get('events', []))}` events · `{len(new_b.get('data_sources', []))}` feeds",
        "",
    ]
    if errors:
        lines.append("### Sanity Gate Failures")
        lines.extend(f"- ❌ {e}" for e in errors)
        lines.append("")
    if warnings:
        lines.append("### Warnings")
        lines.extend(f"- ⚠️ {w}" for w in warnings)
        lines.append("")

    lines.extend([
        "| Metric | Previous (`HEAD`) | New Retrain | Delta |",
        "| :--- | :--- | :--- | :--- |",
        f"| **As-of Date** | `{old_b.get('as_of_date') if old_b else '—'}` | `{new_b.get('as_of_date')}` | — |",
        f"| **Next Scheduled Rebalance** | `{old_b.get('next_scheduled_rebalance') if old_b else '—'}` | `{new_b.get('next_scheduled_rebalance')}` | — |",
        f"| **Target Weights** | {_fmt_weights(old_b.get('current_weights_pct') if old_b else None)} | {_fmt_weights(new_b.get('current_weights_pct'))} | — |",
        f"| **Gross Leverage** | `{old_b.get('current_gross_leverage') if old_b else '—'}×` | `{new_b.get('current_gross_leverage')}×` | — |",
        f"| **Allocation Gate** | {_fmt_gate(old_b)} | {_fmt_gate(new_b)} | — |",
        f"| **2008–Present Backtest** | {_fmt_metrics(old_b)} | {_fmt_metrics(new_b)} | Sortino {_fmt_delta(new_b, old_b, 'sortino')} · MaxDD {_fmt_delta(new_b, old_b, 'max_dd_pct', '+.2f', 'pp')} |",
        f"| **Ann. Turnover** | `{(old_b.get('metrics_2008_2026') or {}).get('ann_turnover') if old_b else '—'}×` | `{(new_b.get('metrics_2008_2026') or {}).get('ann_turnover')}×` | {_fmt_delta(new_b, old_b, 'ann_turnover', '+.2f', '×')} |",
        f"| **Stops / DD Brakes** | `{old_b.get('stop_loss_events_count') if old_b else '—'}` / `{old_b.get('dd_brake_events_count') if old_b else '—'}` | `{new_b.get('stop_loss_events_count')}` / `{new_b.get('dd_brake_events_count')}` | — |",
        f"| **Drift Monitor Status** | `{(old_b.get('drift_monitor') or {}).get('overall_status', '—') if old_b else '—'}` | `{(new_b.get('drift_monitor') or {}).get('overall_status', '—')}` | — |",
        f"| **252d Rank IC** | {_sig_val(old_b, 'alpha_ic')} | {_sig_val(new_b, 'alpha_ic')} | {_fmt_delta(new_b, old_b, 'sig:alpha_ic')} |",
        f"| **DSV Calibration** | {_sig_val(old_b, 'dsv_calib')} | {_sig_val(new_b, 'dsv_calib')} | {_fmt_delta(new_b, old_b, 'sig:dsv_calib', '+.2f', '×')} |",
        f"| **Feature Shift (`\\|z\\|>3`)** | {_sig_val(old_b, 'feature_shift')} | {_sig_val(new_b, 'feature_shift')} | {_fmt_delta(new_b, old_b, 'sig:feature_shift', '+.1f', 'pp')} |",
        f"| **Realized 2Y Sortino** | {_sig_val(old_b, 'realized_pnl')} | {_sig_val(new_b, 'realized_pnl')} | {_fmt_delta(new_b, old_b, 'sig:realized_pnl', '+.2f')} |",
        "",
        "> Relative gates vs `HEAD`: Sortino drop ≤ `0.25`, Sharpe drop ≤ `0.20`, MaxDD worsening ≤ `5.0pp`, turnover ≤ `1.50×`, 252d IC drop ≤ `0.15` (and ≥ `-0.02`), DSV calib in `[0.40×, 1.60×]`.",
        "> Merging this PR triggers `ci.yml` checks and `docker-publish.yml` to rebuild `ghcr.io/kic/nashboard:latest`.",
    ])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a newly exported model_portfolio_bundle.json.gz.")
    parser.add_argument("--new-bundle", type=Path, default=DEFAULT_BUNDLE_PATH)
    parser.add_argument("--old-bundle", type=Path, default=None, help="Optional explicit baseline bundle path (defaults to git HEAD).")
    parser.add_argument("--ref-date", type=str, default=None, help="Reference ISO date for freshness check (defaults to UTC today).")
    parser.add_argument("--force", action="store_true", help="Allow as_of_date equal to previous bundle.")
    parser.add_argument("--allow-regression", action="store_true", help="Downgrade relative-delta regressions vs HEAD to warnings.")
    parser.add_argument("--summary-out", type=Path, default=None, help="Write Markdown PR body summary to this path.")
    parser.add_argument("--skip-freshness", action="store_true", help="Skip age check against today (useful for offline smoke tests on older snapshots).")
    args = parser.parse_args()

    new_b = _load_gz_json(args.new_bundle)
    if args.old_bundle is not None:
        old_b = _load_gz_json(args.old_bundle)
    else:
        old_b = _load_git_head_bundle("backend/app/assets/model_portfolio_bundle.json.gz")

    ref_today = date.fromisoformat(args.ref_date) if args.ref_date else datetime.now(UTC).date()
    if args.skip_freshness:
        ref_today = _parse_iso(new_b.get("as_of_date")) or ref_today

    errors, warnings = _check_bundle(
        new_b, old_b, ref_today=ref_today, force=args.force, allow_regression=args.allow_regression
    )
    md = _render_markdown(new_b, old_b, errors, warnings)
    print(md)

    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(md, encoding="utf-8")

    gh_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if gh_summary:
        with open(gh_summary, "a", encoding="utf-8") as fh:
            fh.write(md)

    if errors:
        print(f"[VALIDATE] FAILED with {len(errors)} error(s).", file=sys.stderr)
        return 1
    print("[VALIDATE] PASSED all sanity checks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
