import { useEffect, useMemo, useState } from "react";
import { Activity, ArrowDownRight, ArrowUpRight, Loader2, Sliders } from "lucide-react";
import { api } from "../api/client";
import type { VolatilityDailyPoint, VolatilityOverviewResponse } from "../types";
import { LoadingOverlay, LoadingSpinner } from "./LoadingState";
import { UnifiedVolatilityChart } from "./VolatilityCharts";

const VOL_PERIODS = [
  { label: "3M", value: "3mo" },
  { label: "6M", value: "6mo" },
  { label: "1Y", value: "1y" },
  { label: "2Y", value: "2y" },
  { label: "5Y", value: "5y" },
  { label: "MAX", value: "max" },
];

const WINDOW_PRESETS = [10, 20, 30, 60, 120];

function computeRollingCorrelationClient(
  dailySeries: VolatilityDailyPoint[],
  windowDays: number,
  displayStartDate: string | null
): {
  displayed: VolatilityDailyPoint[];
  current: number | null;
  avg: number | null;
  min: number | null;
  max: number | null;
} {
  const win = Math.max(5, Math.min(252, Math.round(windowDays)));
  const computed: VolatilityDailyPoint[] = dailySeries.map((pt, i) => {
    let rCorr: number | null = null;
    if (i >= win) {
      let sumX = 0;
      let sumY = 0;
      let valid = true;
      for (let k = i - win + 1; k <= i; k++) {
        const rx = dailySeries[k].spy_return_pct;
        const dy = dailySeries[k].vix_change;
        if (rx === null || dy === null) {
          valid = false;
          break;
        }
        sumX += rx;
        sumY += dy;
      }
      if (valid) {
        const meanX = sumX / win;
        const meanY = sumY / win;
        let num = 0;
        let ssX = 0;
        let ssY = 0;
        for (let k = i - win + 1; k <= i; k++) {
          const dx = (dailySeries[k].spy_return_pct as number) - meanX;
          const dy = (dailySeries[k].vix_change as number) - meanY;
          num += dx * dy;
          ssX += dx * dx;
          ssY += dy * dy;
        }
        const denom = Math.sqrt(ssX * ssY);
        if (denom > 1e-12) {
          const raw = Math.max(-1, Math.min(1, num / denom));
          rCorr = Math.round(raw * 10000) / 10000;
        }
      }
    }
    return { ...pt, rolling_corr: rCorr };
  });

  const displayed = displayStartDate
    ? computed.filter((p) => p.time >= displayStartDate)
    : computed;

  const validCorrs = displayed
    .map((p) => p.rolling_corr)
    .filter((v): v is number => v !== null);

  const current = validCorrs.length > 0 ? validCorrs[validCorrs.length - 1] : null;
  const avg =
    validCorrs.length > 0
      ? validCorrs.reduce((acc, v) => acc + v, 0) / validCorrs.length
      : null;
  const min = validCorrs.length > 0 ? Math.min(...validCorrs) : null;
  const max = validCorrs.length > 0 ? Math.max(...validCorrs) : null;

  return { displayed, current, avg, min, max };
}

export default function VolatilityTab() {
  const [period, setPeriod] = useState<string>("1y");
  const [windowDays, setWindowDays] = useState<number>(20);
  const [showVixOverlay, setShowVixOverlay] = useState<boolean>(false);
  const [showCorrSpyOverlay, setShowCorrSpyOverlay] = useState<boolean>(false);

  const [metricSource, setMetricSource] = useState<"vx" | "vix3m">("vx");
  const [unit, setUnit] = useState<"pct" | "pts">("pct");
  const [showLegsOverlay, setShowLegsOverlay] = useState<boolean>(false);
  const [showTermSpyOverlay, setShowTermSpyOverlay] = useState<boolean>(false);
  const [showVvixVixOverlay, setShowVvixVixOverlay] = useState<boolean>(false);

  const [data, setData] = useState<VolatilityOverviewResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);

    api
      .getVolatilityOverview({ period, window: 20 })
      .then((res) => {
        if (!cancelled) {
          setData(res);
          if (res.summary.futures_source === "vix3m_fallback") {
            setMetricSource("vix3m");
          }
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to load volatility data");
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [period]);

  const liveCorr = useMemo(() => {
    if (!data) {
      return {
        displayed: [] as VolatilityDailyPoint[],
        current: null,
        avg: null,
        min: null,
        max: null,
      };
    }
    return computeRollingCorrelationClient(
      data.daily_series,
      windowDays,
      data.display_start_date
    );
  }, [data, windowDays]);

  const regimeStats = useMemo(() => {
    if (!data) return { contangoPct: null, backwardationPct: null };
    const vals = data.term_structure_history
      .map((p) => (metricSource === "vx" ? p.contango_pct : p.vix3m_spread_pct))
      .filter((v): v is number => v !== null);
    if (vals.length === 0) return { contangoPct: null, backwardationPct: null };
    const cCount = vals.filter((v) => v > 0).length;
    const bCount = vals.filter((v) => v < 0).length;
    return {
      contangoPct: Math.round((cCount / vals.length) * 1000) / 10,
      backwardationPct: Math.round((bCount / vals.length) * 1000) / 10,
    };
  }, [data, metricSource]);

  const spyByTime = useMemo(() => {
    return new Map((data?.daily_series ?? []).map((p) => [p.time, p.spy_close]));
  }, [data]);

  const alignedDates = useMemo(() => {
    const dates = new Set<string>();
    for (const p of liveCorr.displayed) {
      if (p.rolling_corr !== null) {
        dates.add(p.time);
      }
    }
    for (const p of data?.term_structure_history ?? []) {
      const value =
        metricSource === "vx"
          ? unit === "pct"
            ? p.contango_pct
            : p.contango_pts
          : unit === "pct"
            ? p.vix3m_spread_pct
            : p.vix3m_spread_pts;
      if (value !== null) {
        dates.add(p.time);
      }
    }
    for (const p of data?.vvix_series ?? []) {
      dates.add(p.time);
    }
    return Array.from(dates).sort();
  }, [liveCorr.displayed, data, metricSource, unit]);

  const syncResetKey = `${period}:${alignedDates[0] ?? ""}:${
    alignedDates[alignedDates.length - 1] ?? ""
  }:${alignedDates.length}`;

  const activePeriodLabel =
    VOL_PERIODS.find((p) => p.value === period)?.label ?? period.toUpperCase();

  const summary = data?.summary;
  const activeSpreadPct =
    metricSource === "vx" ? summary?.contango_pct ?? null : summary?.vix3m_spread_pct ?? null;
  const activeSpreadPts =
    metricSource === "vx" ? summary?.contango_pts ?? null : summary?.vix3m_spread_pts ?? null;
  const activeRegime =
    activeSpreadPct === null
      ? "unknown"
      : activeSpreadPct > 0.05
        ? "contango"
        : activeSpreadPct < -0.05
          ? "backwardation"
          : "flat";

  return (
    <div className="space-y-6">
      {/* Top Toolbar */}
      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] px-4 py-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-slate-100">
            <Activity className="h-4 w-4 text-sky-600 dark:text-sky-400" />
            <span>Volatility &amp; VIX Term Structure</span>
          </div>

          <div className="inline-flex rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-100 dark:bg-[#0b0f19] p-0.5">
            {VOL_PERIODS.map((p) => (
              <button
                key={p.value}
                onClick={() => setPeriod(p.value)}
                className={`px-2.5 py-1 text-xs font-medium rounded-md transition ${
                  period === p.value
                    ? "bg-sky-600 text-white"
                    : "text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200"
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>

        <div className="flex items-center gap-3 text-xs text-slate-600 dark:text-slate-400">
          {loading && (
            <span className="inline-flex items-center gap-1.5 text-sky-600 dark:text-sky-400">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              Loading volatility data...
            </span>
          )}
          {data?.latest_date && (
            <span>
              Through <span className="font-mono text-slate-800 dark:text-slate-200">{data.latest_date}</span>
            </span>
          )}
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-700 dark:text-rose-200">
          {error}
        </div>
      )}

      {/* 5 Summary KPI Cards */}
      <div className={`grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4 transition-opacity ${loading ? "opacity-60" : ""}`}>
        {/* Card 1: SPY & VIX */}
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-4 space-y-2">
          <div className="text-xs text-slate-500 dark:text-slate-400">SPY &amp; Spot VIX</div>
          <div className="flex items-baseline justify-between gap-2">
            <div>
              <div className="text-lg font-bold font-mono text-slate-900 dark:text-slate-100">
                {summary?.spy_close !== null && summary?.spy_close !== undefined
                  ? `$${summary.spy_close.toFixed(2)}`
                  : "—"}
              </div>
              {summary?.spy_return_pct !== null && summary?.spy_return_pct !== undefined && (
                <div
                  className={`text-xs font-mono ${
                    summary.spy_return_pct >= 0 ? "text-emerald-600 dark:text-emerald-400" : "text-rose-600 dark:text-rose-400"
                  }`}
                >
                  SPY {summary.spy_return_pct >= 0 ? "+" : ""}
                  {summary.spy_return_pct.toFixed(2)}%
                </div>
              )}
            </div>
            <div className="text-right">
              <div className="text-lg font-bold font-mono text-pink-600 dark:text-pink-300">
                {summary?.vix_close !== null && summary?.vix_close !== undefined
                  ? summary.vix_close.toFixed(2)
                  : "—"}
              </div>
              {summary?.vix_change !== null && summary?.vix_change !== undefined && (
                <div
                  className={`text-xs font-mono ${
                    summary.vix_change >= 0 ? "text-rose-600 dark:text-rose-400" : "text-emerald-600 dark:text-emerald-400"
                  }`}
                >
                  VIX {summary.vix_change >= 0 ? "+" : ""}
                  {summary.vix_change.toFixed(2)} pts
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Card 2: Rolling Correlation */}
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-4 space-y-2">
          <div className="text-xs text-slate-500 dark:text-slate-400">
            SPY / ΔVIX Correlation ({windowDays}D)
          </div>
          <div
            className={`text-2xl font-bold font-mono ${
              liveCorr.current === null
                ? "text-slate-500 dark:text-slate-400"
                : liveCorr.current <= 0
                  ? "text-sky-600 dark:text-sky-400"
                  : "text-amber-600 dark:text-amber-400"
            }`}
          >
            {liveCorr.current !== null ? liveCorr.current.toFixed(3) : "—"}
          </div>
          <div className="flex items-center gap-3 text-[11px] font-mono text-slate-500 dark:text-slate-400">
            <span>Avg {liveCorr.avg !== null ? liveCorr.avg.toFixed(2) : "—"}</span>
            <span>Min {liveCorr.min !== null ? liveCorr.min.toFixed(2) : "—"}</span>
            <span>Max {liveCorr.max !== null ? liveCorr.max.toFixed(2) : "—"}</span>
          </div>
        </div>

        {/* Card 3: Futures Term Structure Regime */}
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-4 space-y-2">
          <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
            <span>
              {metricSource === "vx" ? "VX Futures (M2 vs M1)" : "VIX3M vs Spot VIX"}
            </span>
            <span
              className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase ${
                activeRegime === "contango"
                  ? "bg-emerald-500/20 text-emerald-700 dark:text-emerald-300 border border-emerald-500/30"
                  : activeRegime === "backwardation"
                    ? "bg-rose-500/20 text-rose-700 dark:text-rose-300 border border-rose-500/30"
                    : "bg-slate-200 dark:bg-slate-700/60 text-slate-700 dark:text-slate-300"
              }`}
            >
              {activeRegime === "contango" && <ArrowUpRight className="h-3 w-3" />}
              {activeRegime === "backwardation" && <ArrowDownRight className="h-3 w-3" />}
              {activeRegime}
            </span>
          </div>

          <div className="flex items-baseline gap-2.5">
            <span
              className={`text-2xl font-bold font-mono ${
                activeSpreadPct === null
                  ? "text-slate-500 dark:text-slate-400"
                  : activeSpreadPct >= 0
                    ? "text-emerald-600 dark:text-emerald-400"
                    : "text-rose-600 dark:text-rose-400"
              }`}
            >
              {activeSpreadPct !== null
                ? `${activeSpreadPct >= 0 ? "+" : ""}${activeSpreadPct.toFixed(2)}%`
                : "—"}
            </span>
            {activeSpreadPts !== null && (
              <span className="text-xs font-mono text-slate-500 dark:text-slate-400">
                ({activeSpreadPts >= 0 ? "+" : ""}
                {activeSpreadPts.toFixed(2)} pts)
              </span>
            )}
          </div>

          <div className="text-[11px] font-mono text-slate-500 dark:text-slate-400 truncate">
            {metricSource === "vx" && summary?.vx1_settle && summary?.vx2_settle
              ? `${summary.vx1_label}: ${summary.vx1_settle.toFixed(2)} → ${summary.vx2_label}: ${summary.vx2_settle.toFixed(2)}`
              : summary?.vix_close && summary?.vix3m_close
                ? `VIX: ${summary.vix_close.toFixed(2)} → VIX3M: ${summary.vix3m_close.toFixed(2)}`
                : "Awaiting futures data"}
          </div>
        </div>

        {/* Card 4: Historical Regime Split */}
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-4 space-y-2.5">
          <div className="text-xs text-slate-500 dark:text-slate-400">
            Regime Split ({activePeriodLabel})
          </div>
          <div className="flex items-baseline justify-between text-xs font-mono">
            <span className="text-emerald-600 dark:text-emerald-400 font-semibold">
              Contango{" "}
              {regimeStats.contangoPct !== null ? `${regimeStats.contangoPct.toFixed(1)}%` : "—"}
            </span>
            <span className="text-rose-600 dark:text-rose-400 font-semibold">
              Backw.{" "}
              {regimeStats.backwardationPct !== null
                ? `${regimeStats.backwardationPct.toFixed(1)}%`
                : "—"}
            </span>
          </div>
          <div className="h-2.5 w-full rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden flex">
            {regimeStats.contangoPct !== null && (
              <div
                className="bg-emerald-500 transition-all"
                style={{ width: `${regimeStats.contangoPct}%` }}
              />
            )}
            {regimeStats.backwardationPct !== null && (
              <div
                className="bg-rose-500 transition-all"
                style={{ width: `${regimeStats.backwardationPct}%` }}
              />
            )}
          </div>
          <div className="text-[11px] text-slate-500">
            Positive spread = calm / carry; negative = stress / spike
          </div>
        </div>

        {/* Card 5: VVIX (Vol of VIX) */}
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-4 space-y-2">
          <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
            <span>VVIX (Vol of VIX)</span>
            {summary?.vvix_close !== null && summary?.vvix_close !== undefined && (
              <span
                className={`rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase ${
                  summary.vvix_close > 100
                    ? "bg-rose-500/20 text-rose-700 dark:text-rose-300 border border-rose-500/30"
                    : "bg-violet-500/20 text-violet-700 dark:text-violet-300 border border-violet-500/30"
                }`}
              >
                {summary.vvix_close > 100 ? "Elevated" : "Normal"}
              </span>
            )}
          </div>
          <div
            className={`text-2xl font-bold font-mono ${
              summary?.vvix_close === null || summary?.vvix_close === undefined
                ? "text-slate-500 dark:text-slate-400"
                : summary.vvix_close > 100
                  ? "text-rose-600 dark:text-rose-400"
                  : "text-violet-700 dark:text-violet-300"
            }`}
          >
            {summary?.vvix_close !== null && summary?.vvix_close !== undefined
              ? summary.vvix_close.toFixed(2)
              : "—"}
          </div>
          <div className="flex items-center justify-between text-[11px] font-mono text-slate-500 dark:text-slate-400">
            <span>
              {summary?.vvix_change !== null && summary?.vvix_change !== undefined ? (
                <span
                  className={
                    summary.vvix_change >= 0 ? "text-rose-600 dark:text-rose-400" : "text-emerald-600 dark:text-emerald-400"
                  }
                >
                  {summary.vvix_change >= 0 ? "+" : ""}
                  {summary.vvix_change.toFixed(2)} pts
                </span>
              ) : (
                "—"
              )}
            </span>
            <span>
              Avg{" "}
              {summary?.vvix_avg !== null && summary?.vvix_avg !== undefined
                ? summary.vvix_avg.toFixed(1)
                : "—"}
            </span>
          </div>
        </div>
      </div>

      {/* Unified Multi-Panel Volatility Chart */}
      <section className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-4 sm:p-5 space-y-4">
        <div className="space-y-3">
          {/* Panel 1 Controls: Rolling Correlation */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                Multi-Panel Volatility Workspace
              </h2>
              <p className="text-xs text-slate-600 dark:text-slate-400 mt-0.5">
                Shared timeline &amp; crosshair across Rolling {windowDays}D SPY/ΔVIX Correlation,
                VIX Term Structure, and VVIX
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <div className="inline-flex items-center rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-100 dark:bg-[#0b0f19] p-0.5">
                {WINDOW_PRESETS.map((w) => (
                  <button
                    key={w}
                    onClick={() => setWindowDays(w)}
                    className={`px-2 py-1 text-xs font-mono rounded-md transition ${
                      windowDays === w
                        ? "bg-sky-600 text-white"
                        : "text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200"
                    }`}
                  >
                    {w}D
                  </button>
                ))}
              </div>

              <div className="flex items-center gap-2 rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-100 dark:bg-[#0b0f19] px-3 py-1.5">
                <Sliders className="h-3.5 w-3.5 text-slate-500 dark:text-slate-400" />
                <input
                  type="range"
                  min={5}
                  max={252}
                  step={1}
                  value={windowDays}
                  onChange={(e) => setWindowDays(Number(e.target.value))}
                  className="w-28 sm:w-36 accent-sky-600 dark:accent-sky-400 cursor-pointer"
                  aria-label="Rolling correlation window in trading days"
                />
                <input
                  type="number"
                  min={5}
                  max={252}
                  value={windowDays}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    if (!Number.isNaN(v)) {
                      setWindowDays(Math.max(5, Math.min(252, Math.round(v))));
                    }
                  }}
                  className="w-14 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-[#131722] px-1.5 py-0.5 text-right text-xs font-mono text-slate-900 dark:text-slate-100 focus:border-sky-500 dark:focus:border-sky-400 focus:outline-none"
                  aria-label="Rolling correlation window days"
                />
              </div>

              <label className="inline-flex items-center gap-1.5 text-xs text-slate-700 dark:text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showVixOverlay}
                  onChange={(e) => setShowVixOverlay(e.target.checked)}
                  className="accent-pink-600 dark:accent-pink-400 rounded"
                />
                <span>Corr: VIX</span>
              </label>

              <label className="inline-flex items-center gap-1.5 text-xs text-slate-700 dark:text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showCorrSpyOverlay}
                  onChange={(e) => setShowCorrSpyOverlay(e.target.checked)}
                  className="accent-slate-700 dark:accent-slate-200 rounded"
                />
                <span>Corr: SPY</span>
              </label>
            </div>
          </div>

          {/* Panel 2 & 3 Controls */}
          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-200 dark:border-slate-800/80 pt-3">
            <div className="flex flex-wrap items-center gap-3">
              <div className="inline-flex rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-100 dark:bg-[#0b0f19] p-0.5 text-xs">
                <button
                  onClick={() => setMetricSource("vx")}
                  disabled={summary?.futures_source === "vix3m_fallback"}
                  className={`px-2.5 py-1 rounded-md transition disabled:opacity-40 ${
                    metricSource === "vx"
                      ? "bg-sky-600 text-white"
                      : "text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200"
                  }`}
                >
                  VX Futures (M2−M1)
                </button>
                <button
                  onClick={() => setMetricSource("vix3m")}
                  className={`px-2.5 py-1 rounded-md transition ${
                    metricSource === "vix3m"
                      ? "bg-sky-600 text-white"
                      : "text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200"
                  }`}
                >
                  VIX3M−VIX
                </button>
              </div>

              <div className="inline-flex rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-100 dark:bg-[#0b0f19] p-0.5 text-xs">
                <button
                  onClick={() => setUnit("pct")}
                  className={`px-2.5 py-1 rounded-md transition ${
                    unit === "pct"
                      ? "bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-white dark:shadow-none"
                      : "text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200"
                  }`}
                >
                  % Spread
                </button>
                <button
                  onClick={() => setUnit("pts")}
                  className={`px-2.5 py-1 rounded-md transition ${
                    unit === "pts"
                      ? "bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-white dark:shadow-none"
                      : "text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200"
                  }`}
                >
                  Pts Spread
                </button>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <label className="inline-flex items-center gap-1.5 text-xs text-slate-700 dark:text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showLegsOverlay}
                  onChange={(e) => setShowLegsOverlay(e.target.checked)}
                  className="accent-sky-600 dark:accent-sky-400 rounded"
                />
                <span>Term: {metricSource === "vx" ? "M1 / M2" : "VIX / VIX3M"}</span>
              </label>

              <label className="inline-flex items-center gap-1.5 text-xs text-slate-700 dark:text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showTermSpyOverlay}
                  onChange={(e) => setShowTermSpyOverlay(e.target.checked)}
                  className="accent-slate-700 dark:accent-slate-200 rounded"
                />
                <span>Term: SPY</span>
              </label>

              <label className="inline-flex items-center gap-1.5 text-xs text-slate-700 dark:text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showVvixVixOverlay}
                  onChange={(e) => setShowVvixVixOverlay(e.target.checked)}
                  className="accent-pink-600 dark:accent-pink-400 rounded"
                />
                <span>VVIX: VIX</span>
              </label>
            </div>
          </div>
        </div>

        {alignedDates.length > 0 ? (
          <LoadingOverlay
            loading={loading}
            label="Updating volatility charts..."
            className="space-y-4 rounded-xl"
          >
            <UnifiedVolatilityChart
              alignedDates={alignedDates}
              resetKey={syncResetKey}
              corrPoints={liveCorr.displayed}
              termPoints={data?.term_structure_history ?? []}
              vvixPoints={data?.vvix_series ?? []}
              spyByTime={spyByTime}
              windowDays={windowDays}
              showCorrVixOverlay={showVixOverlay}
              showCorrSpyOverlay={showCorrSpyOverlay}
              metricSource={metricSource}
              unit={unit}
              showTermLegsOverlay={showLegsOverlay}
              showTermSpyOverlay={showTermSpyOverlay}
              showVvixVixOverlay={showVvixVixOverlay}
            />

            {/* Current Futures Forward Curve Strip */}
            {data && data.current_curve.length > 0 && (
              <div className="border-t border-slate-200 dark:border-slate-800 pt-4 space-y-2.5">
                <div className="flex items-center justify-between text-xs text-slate-600 dark:text-slate-400">
                  <span className="font-semibold uppercase tracking-wider text-slate-700 dark:text-slate-300">
                    Latest VIX Futures Term Curve
                  </span>
                  <span>Source: CBOE Settlement Prices</span>
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-2.5">
                  {data.current_curve.map((pt, idx) => {
                    const prev = idx > 0 ? data.current_curve[idx - 1] : null;
                    const stepDiff = prev ? pt.price - prev.price : null;
                    const hasSpotFirst = data.current_curve[0]?.is_spot;
                    const legIndex = hasSpotFirst ? idx : idx + 1;
                    return (
                      <div
                        key={`${pt.label}-${pt.expiry_date ?? "spot"}`}
                        className={`rounded-lg border p-3 ${
                          pt.is_spot
                            ? "border-pink-500/30 bg-pink-500/5"
                            : "border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19]/70"
                        }`}
                      >
                        <div className="flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400">
                          <span className="font-medium text-slate-800 dark:text-slate-200">{pt.label}</span>
                          {!pt.is_spot && (
                            <span className="text-[10px] font-mono text-slate-500">
                              M{legIndex}
                            </span>
                          )}
                        </div>
                        <div className="text-lg font-bold font-mono text-slate-900 dark:text-slate-100 mt-1">
                          {pt.price.toFixed(2)}
                        </div>
                        <div className="flex items-center justify-between text-[11px] mt-1">
                          <span className="text-slate-500 font-mono">
                            {pt.expiry_date ?? "Index"}
                          </span>
                          {stepDiff !== null && (
                            <span
                              className={`font-mono font-medium ${
                                stepDiff >= 0 ? "text-emerald-600 dark:text-emerald-400" : "text-rose-600 dark:text-rose-400"
                              }`}
                            >
                              {stepDiff >= 0 ? "+" : ""}
                              {stepDiff.toFixed(2)}
                            </span>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </LoadingOverlay>
        ) : (
          <div className="h-[620px] rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0f1420] flex items-center justify-center text-sm text-slate-500">
            {loading ? (
              <LoadingSpinner
                size="md"
                label="Loading SPY, VIX, VX futures, and VVIX panels..."
              />
            ) : (
              "No volatility data available."
            )}
          </div>
        )}
      </section>
    </div>
  );
}
