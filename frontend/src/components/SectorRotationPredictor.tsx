import { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowDownRight,
  ArrowUpRight,
  Compass,
  LineChart,
  Minus,
  ShieldCheck,
} from "lucide-react";
import { api } from "../api/client";
import type {
  SectorRotationBacktestPoint,
  SectorRotationDispersionPoint,
  SectorRotationItem,
  Sp500SectorRotationResponse,
} from "../types";
import { LoadingOverlay, LoadingSpinner } from "./LoadingState";
import PeRegimeBadge from "./PeRegimeBadge";
import SegmentedControl from "./SegmentedControl";

type RotationHorizon = "1m" | "3m" | "6m" | "1y";
type DispersionPeriod = "1m" | "3m" | "6m" | "1y" | "2y" | "3y" | "5y" | "max";

const HORIZON_OPTIONS: Array<{ id: RotationHorizon; label: string }> = [
  { id: "1m", label: "1M" },
  { id: "3m", label: "3M" },
  { id: "6m", label: "6M" },
  { id: "1y", label: "1Y" },
];

const EXTREME_DISP_PCT = 20;

const DISPERSION_PERIOD_OPTIONS: Array<{ id: DispersionPeriod; label: string }> = [
  { id: "1m", label: "1M" },
  { id: "3m", label: "3M" },
  { id: "6m", label: "6M" },
  { id: "1y", label: "1Y" },
  { id: "2y", label: "2Y" },
  { id: "3y", label: "3Y" },
  { id: "5y", label: "5Y" },
  { id: "max", label: "MAX" },
];

function subtractPeriodIso(anchorIso: string, period: DispersionPeriod): string | null {
  if (period === "max") return null;
  const parts = anchorIso.split("-").map(Number);
  if (parts.length !== 3 || parts.some((n) => !Number.isFinite(n))) return null;
  const dt = new Date(Date.UTC(parts[0], parts[1] - 1, parts[2]));
  if (period === "1m") dt.setUTCMonth(dt.getUTCMonth() - 1);
  else if (period === "3m") dt.setUTCMonth(dt.getUTCMonth() - 3);
  else if (period === "6m") dt.setUTCMonth(dt.getUTCMonth() - 6);
  else if (period === "1y") dt.setUTCFullYear(dt.getUTCFullYear() - 1);
  else if (period === "2y") dt.setUTCFullYear(dt.getUTCFullYear() - 2);
  else if (period === "3y") dt.setUTCFullYear(dt.getUTCFullYear() - 3);
  else if (period === "5y") dt.setUTCFullYear(dt.getUTCFullYear() - 5);
  return dt.toISOString().slice(0, 10);
}

interface SectorRotationPredictorProps {
  selectedSector: string | null;
  onSelectSector: (sector: string, scrollIntoView?: boolean) => void;
}

function fmtSigned(val: number, digits = 2, suffix = ""): string {
  return `${val >= 0 ? "+" : ""}${val.toFixed(digits)}${suffix}`;
}

function signalBadgeClass(sig: SectorRotationItem["signal"]): string {
  if (sig === "overweight") {
    return "border-emerald-500/40 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300";
  }
  if (sig === "underweight") {
    return "border-rose-500/40 bg-rose-500/15 text-rose-700 dark:text-rose-300";
  }
  return "border-slate-300 dark:border-slate-700 bg-slate-100 dark:bg-slate-800/70 text-slate-600 dark:text-slate-300";
}

function signalLabel(sig: SectorRotationItem["signal"]): string {
  if (sig === "overweight") return "Overweight";
  if (sig === "underweight") return "Underweight";
  return "Neutral";
}

function RankDeltaBadge({ delta }: { delta?: number | null }) {
  if (delta === undefined || delta === null) {
    return <span className="text-[10px] text-slate-400">—</span>;
  }
  if (delta > 0) {
    return (
      <span
        title={`Up ${delta} rank(s) vs 1M ago`}
        className="inline-flex items-center gap-0.5 text-[10px] font-mono font-semibold text-emerald-600 dark:text-emerald-400"
      >
        <ArrowUpRight className="h-3 w-3" />
        {delta}
      </span>
    );
  }
  if (delta < 0) {
    return (
      <span
        title={`Down ${Math.abs(delta)} rank(s) vs 1M ago`}
        className="inline-flex items-center gap-0.5 text-[10px] font-mono font-semibold text-rose-600 dark:text-rose-400"
      >
        <ArrowDownRight className="h-3 w-3" />
        {Math.abs(delta)}
      </span>
    );
  }
  return (
    <span
      title="Unchanged vs 1M ago"
      className="inline-flex items-center text-[10px] text-slate-400"
    >
      <Minus className="h-2.5 w-2.5" />
    </span>
  );
}

function OosBacktestChart({
  points,
  highlightKalman = false,
}: {
  points: SectorRotationBacktestPoint[];
  highlightKalman?: boolean;
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const width = 920;
  const height = 220;
  const padL = 46;
  const padR = 16;
  const padT = 16;
  const padB = 26;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const {
    minVal,
    maxVal,
    lsPath,
    loPath,
    bmPath,
    lsKalmanPath,
    loKalmanPath,
    hasKalman,
    kalmanStartIdx,
    yTicks,
    xTicks,
  } = useMemo(() => {
    if (points.length < 2) {
      return {
        minVal: 0.8,
        maxVal: 1.5,
        lsPath: "",
        loPath: "",
        bmPath: "",
        lsKalmanPath: "",
        loKalmanPath: "",
        hasKalman: false,
        kalmanStartIdx: -1,
        yTicks: [] as number[],
        xTicks: [] as Array<{ idx: number; label: string }>,
      };
    }
    let mn = Infinity;
    let mx = -Infinity;
    let kStart = -1;
    for (let i = 0; i < points.length; i++) {
      const pt = points[i];
      mn = Math.min(mn, pt.ls_equity, pt.lo_top3_equity, pt.ew_bench_equity);
      mx = Math.max(mx, pt.ls_equity, pt.lo_top3_equity, pt.ew_bench_equity);
      if (pt.ls_equity_kalman !== null && pt.ls_equity_kalman !== undefined) {
        mn = Math.min(mn, pt.ls_equity_kalman);
        mx = Math.max(mx, pt.ls_equity_kalman);
        if (kStart === -1) kStart = i;
      }
      if (pt.lo_top3_equity_kalman !== null && pt.lo_top3_equity_kalman !== undefined) {
        mn = Math.min(mn, pt.lo_top3_equity_kalman);
        mx = Math.max(mx, pt.lo_top3_equity_kalman);
        if (kStart === -1) kStart = i;
      }
    }
    const padSpan = Math.max(0.1, (mx - mn) * 0.08);
    const y0 = Math.max(0.1, mn - padSpan);
    const y1 = mx + padSpan;

    const toX = (i: number) => padL + (i / (points.length - 1)) * innerW;
    const toY = (v: number) => padT + innerH - ((v - y0) / (y1 - y0)) * innerH;

    const buildPath = (getter: (p: SectorRotationBacktestPoint) => number | null | undefined) => {
      let started = false;
      const cmds: string[] = [];
      for (let i = 0; i < points.length; i++) {
        const v = getter(points[i]);
        if (v === null || v === undefined || !Number.isFinite(v)) continue;
        cmds.push(`${started ? "L" : "M"}${toX(i).toFixed(1)},${toY(v).toFixed(1)}`);
        started = true;
      }
      return cmds.join(" ");
    };

    const yt = [y0, (y0 + y1) / 2, y1];
    const xtCount = 5;
    const xt = Array.from({ length: xtCount }, (_, k) => {
      const idx = Math.round((k / (xtCount - 1)) * (points.length - 1));
      return { idx, label: points[idx].day.slice(0, 7) };
    });

    const lsK = buildPath((p) => p.ls_equity_kalman);
    const loK = buildPath((p) => p.lo_top3_equity_kalman);

    return {
      minVal: y0,
      maxVal: y1,
      lsPath: buildPath((p) => p.ls_equity),
      loPath: buildPath((p) => p.lo_top3_equity),
      bmPath: buildPath((p) => p.ew_bench_equity),
      lsKalmanPath: lsK,
      loKalmanPath: loK,
      hasKalman: lsK.length > 0 || loK.length > 0,
      kalmanStartIdx: kStart,
      yTicks: yt,
      xTicks: xt,
    };
  }, [points, innerW, innerH]);

  if (points.length < 2) return null;

  const toX = (i: number) => padL + (i / (points.length - 1)) * innerW;
  const toY = (v: number) => padT + innerH - ((v - minVal) / (maxVal - minVal)) * innerH;
  const safeHoverIdx = hoverIdx !== null && hoverIdx < points.length ? hoverIdx : null;
  const activePt = safeHoverIdx !== null ? points[safeHoverIdx] : points[points.length - 1];
  const kalmanIsRebased = kalmanStartIdx > 0;

  return (
    <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-[#0b0f19] p-3 space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
          <span className="inline-flex items-center gap-1.5 text-slate-700 dark:text-slate-300">
            <span
              className={`inline-block w-4 ${
                highlightKalman
                  ? "h-0.5 border-t-2 border-dashed border-sky-500"
                  : "h-2 rounded-sm bg-sky-500"
              }`}
            />
            <span>L/S EW (5 bps)</span>
          </span>
          {hasKalman && (
            <span className="inline-flex items-center gap-1.5 text-slate-700 dark:text-slate-300">
              <span className="inline-block h-2 w-4 rounded-sm bg-violet-500" />
              <span>
                L/S Kalman InvVol+Disp.
                {kalmanIsRebased ? ` (from ${points[kalmanStartIdx].day.slice(0, 7)})` : ""}
              </span>
            </span>
          )}
          <span className="inline-flex items-center gap-1.5 text-slate-700 dark:text-slate-300">
            <span
              className={`inline-block w-4 ${
                highlightKalman
                  ? "h-0.5 border-t-2 border-dashed border-emerald-500"
                  : "h-2 rounded-sm bg-emerald-500"
              }`}
            />
            <span>Top-3 LO EW</span>
          </span>
          {hasKalman && (
            <span className="inline-flex items-center gap-1.5 text-slate-700 dark:text-slate-300">
              <span className="inline-block h-2 w-4 rounded-sm bg-amber-500" />
              <span>Top-3 LO Kalman</span>
            </span>
          )}
          <span className="inline-flex items-center gap-1.5 text-slate-600 dark:text-slate-400">
            <span className="inline-block h-0.5 w-4 border-t-2 border-dashed border-slate-400" />
            <span>EW 11 Sectors</span>
          </span>
        </div>
        <div className="font-mono text-slate-700 dark:text-slate-300 flex flex-wrap items-center gap-x-3 gap-y-0.5">
          <span>{activePt.day}</span>
          <span className="text-sky-600 dark:text-sky-400">
            L/S EW: {activePt.ls_equity.toFixed(2)}x
          </span>
          {activePt.ls_equity_kalman !== null && activePt.ls_equity_kalman !== undefined && (
            <span className="text-violet-600 dark:text-violet-400">
              L/S KF: {activePt.ls_equity_kalman.toFixed(2)}x
            </span>
          )}
          <span className="text-emerald-600 dark:text-emerald-400">
            LO EW: {activePt.lo_top3_equity.toFixed(2)}x
          </span>
          {activePt.lo_top3_equity_kalman !== null && activePt.lo_top3_equity_kalman !== undefined && (
            <span className="text-amber-600 dark:text-amber-400">
              LO KF: {activePt.lo_top3_equity_kalman.toFixed(2)}x
            </span>
          )}
          <span className="text-slate-500 dark:text-slate-400">
            EW11: {activePt.ew_bench_equity.toFixed(2)}x
          </span>
        </div>
      </div>

      <svg
        ref={svgRef}
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-44 select-none overflow-visible"
        onMouseMove={(e) => {
          const rect = svgRef.current?.getBoundingClientRect();
          if (!rect) return;
          const relX = ((e.clientX - rect.left) / rect.width) * width;
          const frac = Math.max(0, Math.min(1, (relX - padL) / innerW));
          setHoverIdx(Math.round(frac * (points.length - 1)));
        }}
        onMouseLeave={() => setHoverIdx(null)}
      >
        {yTicks.map((val, i) => {
          const y = toY(val);
          return (
            <g key={i}>
              <line
                x1={padL}
                x2={width - padR}
                y1={y}
                y2={y}
                stroke="currentColor"
                className="text-slate-200 dark:text-slate-800"
                strokeDasharray="3 3"
              />
              <text
                x={padL - 6}
                y={y + 3}
                textAnchor="end"
                className="fill-slate-500 dark:fill-slate-400 text-[10px] font-mono"
              >
                {val.toFixed(1)}x
              </text>
            </g>
          );
        })}

        {xTicks.map((xt) => (
          <text
            key={xt.idx}
            x={toX(xt.idx)}
            y={height - 6}
            textAnchor="middle"
            className="fill-slate-500 dark:fill-slate-400 text-[10px] font-mono"
          >
            {xt.label}
          </text>
        ))}

        {kalmanIsRebased && (
          <line
            x1={toX(kalmanStartIdx)}
            x2={toX(kalmanStartIdx)}
            y1={padT}
            y2={padT + innerH}
            stroke="#8b5cf6"
            strokeOpacity={0.35}
            strokeWidth={1}
            strokeDasharray="2 3"
          />
        )}

        <path
          d={bmPath}
          fill="none"
          stroke="currentColor"
          className="text-slate-400 dark:text-slate-500"
          strokeWidth={1.3}
          strokeDasharray="4 3"
        />
        <path
          d={loPath}
          fill="none"
          stroke="#10b981"
          strokeWidth={highlightKalman ? 1.35 : 1.7}
          strokeDasharray={highlightKalman ? "4 3" : undefined}
          strokeOpacity={highlightKalman ? 0.85 : 1}
        />
        {loKalmanPath && (
          <path
            d={loKalmanPath}
            fill="none"
            stroke="#f59e0b"
            strokeWidth={highlightKalman ? 1.9 : 1.55}
          />
        )}
        <path
          d={lsPath}
          fill="none"
          stroke="#0ea5e9"
          strokeWidth={highlightKalman ? 1.45 : 2.0}
          strokeDasharray={highlightKalman ? "4 3" : undefined}
          strokeOpacity={highlightKalman ? 0.85 : 1}
        />
        {lsKalmanPath && (
          <path
            d={lsKalmanPath}
            fill="none"
            stroke="#8b5cf6"
            strokeWidth={highlightKalman ? 2.1 : 1.8}
          />
        )}

        {safeHoverIdx !== null && (
          <line
            x1={toX(safeHoverIdx)}
            x2={toX(safeHoverIdx)}
            y1={padT}
            y2={padT + innerH}
            stroke="currentColor"
            className="text-slate-400 dark:text-slate-600"
            strokeWidth={1}
            strokeDasharray="3 3"
          />
        )}
      </svg>
    </div>
  );
}

function DispersionOscillatorChart({
  history,
  p33,
  p67,
}: {
  history: SectorRotationDispersionPoint[];
  p33?: number | null;
  p67?: number | null;
}) {
  const [period, setPeriod] = useState<DispersionPeriod>("3y");
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [chartWidth, setChartWidth] = useState<number>(920);
  const chartBoxRef = useRef<HTMLDivElement | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  useEffect(() => {
    const el = chartBoxRef.current;
    if (!el) return;
    const measure = () => {
      const next = Math.round(el.getBoundingClientRect().width);
      if (next > 0) setChartWidth(next);
    };
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const visiblePoints = useMemo(() => {
    if (history.length === 0) return [];
    const anchor = history[history.length - 1].day;
    const cutoff = subtractPeriodIso(anchor, period);
    if (!cutoff) return history;
    const filtered = history.filter((pt) => pt.day >= cutoff);
    return filtered.length >= 2 ? filtered : history.slice(-Math.min(history.length, 30));
  }, [history, period]);

  const width = Math.max(240, chartWidth);
  const height = 96;
  const padL = 38;
  const padR = 12;
  const padT = 8;
  const padB = 18;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const { minVal, maxVal, linePath, areaPath, yTicks, xTicks } = useMemo(() => {
    if (visiblePoints.length < 2) {
      return {
        minVal: 0,
        maxVal: 20,
        linePath: "",
        areaPath: "",
        yTicks: [] as number[],
        xTicks: [] as Array<{ idx: number; label: string }>,
      };
    }
    let mn = Infinity;
    let mx = -Infinity;
    for (const pt of visiblePoints) {
      mn = Math.min(mn, pt.value);
      mx = Math.max(mx, pt.value);
    }
    if (p33 !== null && p33 !== undefined && Number.isFinite(p33)) {
      mn = Math.min(mn, p33);
      mx = Math.max(mx, p33);
    }
    if (p67 !== null && p67 !== undefined && Number.isFinite(p67)) {
      mn = Math.min(mn, p67);
      mx = Math.max(mx, p67);
    }
    const padSpan = Math.max(0.5, (mx - mn) * 0.12);
    const y0 = Math.max(0, mn - padSpan);
    const y1 = mx + padSpan;

    const toX = (i: number) => padL + (i / (visiblePoints.length - 1)) * innerW;
    const toY = (v: number) => padT + innerH - ((v - y0) / (y1 - y0)) * innerH;

    const lp = visiblePoints
      .map((p, i) => `${i === 0 ? "M" : "L"}${toX(i).toFixed(1)},${toY(p.value).toFixed(1)}`)
      .join(" ");
    const baseY = (padT + innerH).toFixed(1);
    const ap = `${lp} L${toX(visiblePoints.length - 1).toFixed(1)},${baseY} L${toX(0).toFixed(1)},${baseY} Z`;

    const yt = [y0, (y0 + y1) / 2, y1];
    const xtCount = width >= 900 ? 7 : 5;
    const xt = Array.from({ length: xtCount }, (_, k) => {
      const idx = Math.round((k / (xtCount - 1)) * (visiblePoints.length - 1));
      const d = visiblePoints[idx].day;
      return { idx, label: period === "1m" || period === "3m" ? d.slice(5) : d.slice(0, 7) };
    });

    return {
      minVal: y0,
      maxVal: y1,
      linePath: lp,
      areaPath: ap,
      yTicks: yt,
      xTicks: xt,
    };
  }, [visiblePoints, p33, p67, width, innerW, innerH, period]);

  useEffect(() => {
    setHoverIdx(null);
  }, [period]);

  if (visiblePoints.length < 2) return null;

  const toX = (i: number) => padL + (i / (visiblePoints.length - 1)) * innerW;
  const toY = (v: number) => padT + innerH - ((v - minVal) / (maxVal - minVal)) * innerH;
  const safeHoverIdx = hoverIdx !== null && hoverIdx < visiblePoints.length ? hoverIdx : null;
  const activePt = safeHoverIdx !== null ? visiblePoints[safeHoverIdx] : visiblePoints[visiblePoints.length - 1];

  const hasThresholds =
    p33 !== null && p33 !== undefined && p67 !== null && p67 !== undefined;
  const activeRegime =
    activePt.value > EXTREME_DISP_PCT
      ? "extreme"
      : hasThresholds
        ? activePt.value < p33
          ? "compressed"
          : activePt.value < p67
            ? "normal"
            : "wide"
        : null;
  const showExtremeLine = minVal <= EXTREME_DISP_PCT && maxVal >= EXTREME_DISP_PCT;
  const regimeClass =
    activeRegime === "extreme"
      ? "text-rose-700 dark:text-rose-300 border-rose-500/40 bg-rose-500/15"
      : activeRegime === "wide"
        ? "text-emerald-700 dark:text-emerald-300 border-emerald-500/35 bg-emerald-500/10"
        : activeRegime === "compressed"
          ? "text-amber-700 dark:text-amber-300 border-amber-500/35 bg-amber-500/10"
          : "text-sky-700 dark:text-sky-300 border-sky-500/35 bg-sky-500/10";

  return (
    <div className="w-full rounded-lg border border-violet-500/25 bg-slate-50/70 dark:bg-[#0b0f19] px-3 py-2 space-y-2">
      <div className="flex w-full flex-wrap items-center justify-between gap-2 border-b border-violet-500/15 pb-1.5 text-[11px]">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <span className="inline-flex items-center gap-1.5 font-semibold text-slate-700 dark:text-slate-200">
            <span className="h-2 w-2 rounded-full bg-violet-500 dark:bg-violet-400" />
            <span>Historic 21d Dispersion</span>
          </span>
          <span className="font-mono text-slate-600 dark:text-slate-300">
            {activePt.day} ·{" "}
            <strong className="text-violet-700 dark:text-violet-300">
              {activePt.value.toFixed(1)}%
            </strong>
          </span>
          {activeRegime && (
            <span
              title="Regime relative to trailing 3Y P33 / P67 thresholds (>20% = extreme)"
              className={`rounded border px-1.5 py-0 text-[9.5px] font-semibold uppercase tracking-wide ${regimeClass}`}
            >
              {activeRegime}
            </span>
          )}
          {hasThresholds && (
            <span className="hidden sm:inline-flex items-center gap-2 text-[10px] font-mono text-slate-500 dark:text-slate-400">
              <span className="inline-flex items-center gap-1">
                <span className="inline-block w-2.5 border-t border-dashed border-amber-500" />
                P33 {p33.toFixed(1)}%
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="inline-block w-2.5 border-t border-dashed border-emerald-500" />
                P67 {p67.toFixed(1)}%
              </span>
            </span>
          )}
        </div>

        <SegmentedControl
          value={period}
          onChange={setPeriod}
          options={DISPERSION_PERIOD_OPTIONS}
          variant="subtle"
        />
      </div>

      <div ref={chartBoxRef} className="w-full">
      <svg
        ref={svgRef}
        viewBox={`0 0 ${width} ${height}`}
        className="block w-full h-24 select-none overflow-hidden"
        onMouseMove={(e) => {
          const rect = svgRef.current?.getBoundingClientRect();
          if (!rect) return;
          const relX = ((e.clientX - rect.left) / rect.width) * width;
          const frac = Math.max(0, Math.min(1, (relX - padL) / innerW));
          setHoverIdx(Math.round(frac * (visiblePoints.length - 1)));
        }}
        onMouseLeave={() => setHoverIdx(null)}
      >
        <defs>
          <linearGradient id="dispOscGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#8b5cf6" stopOpacity={0.28} />
            <stop offset="100%" stopColor="#8b5cf6" stopOpacity={0.02} />
          </linearGradient>
        </defs>

        {yTicks.map((val, i) => {
          const y = toY(val);
          return (
            <g key={i}>
              <line
                x1={padL}
                x2={width - padR}
                y1={y}
                y2={y}
                stroke="currentColor"
                className="text-slate-200 dark:text-slate-800"
                strokeDasharray="2 3"
              />
              <text
                x={padL - 5}
                y={y + 3}
                textAnchor="end"
                className="fill-slate-500 dark:fill-slate-400 text-[9px] font-mono"
              >
                {val.toFixed(0)}%
              </text>
            </g>
          );
        })}

        {p33 !== null && p33 !== undefined && Number.isFinite(p33) && (
          <line
            x1={padL}
            x2={width - padR}
            y1={toY(p33)}
            y2={toY(p33)}
            stroke="#f59e0b"
            strokeOpacity={0.7}
            strokeWidth={1}
            strokeDasharray="3 3"
          />
        )}
        {p67 !== null && p67 !== undefined && Number.isFinite(p67) && (
          <line
            x1={padL}
            x2={width - padR}
            y1={toY(p67)}
            y2={toY(p67)}
            stroke="#10b981"
            strokeOpacity={0.7}
            strokeWidth={1}
            strokeDasharray="3 3"
          />
        )}
        {showExtremeLine && (
          <line
            x1={padL}
            x2={width - padR}
            y1={toY(EXTREME_DISP_PCT)}
            y2={toY(EXTREME_DISP_PCT)}
            stroke="#f43f5e"
            strokeOpacity={0.75}
            strokeWidth={1}
            strokeDasharray="3 3"
          />
        )}

        {xTicks.map((xt) => (
          <text
            key={xt.idx}
            x={toX(xt.idx)}
            y={height - 3}
            textAnchor="middle"
            className="fill-slate-500 dark:fill-slate-400 text-[9px] font-mono"
          >
            {xt.label}
          </text>
        ))}

        <path d={areaPath} fill="url(#dispOscGrad)" />
        <path d={linePath} fill="none" stroke="#8b5cf6" strokeWidth={1.5} />

        {safeHoverIdx !== null && (
          <>
            <line
              x1={toX(safeHoverIdx)}
              x2={toX(safeHoverIdx)}
              y1={padT}
              y2={padT + innerH}
              stroke="currentColor"
              className="text-slate-400 dark:text-slate-600"
              strokeWidth={1}
              strokeDasharray="2 2"
            />
            <circle
              cx={toX(safeHoverIdx)}
              cy={toY(activePt.value)}
              r={3}
              fill="#8b5cf6"
              stroke="white"
              strokeWidth={1.2}
            />
          </>
        )}
      </svg>
      </div>
    </div>
  );
}

export default function SectorRotationPredictor({
  selectedSector,
  onSelectSector,
}: SectorRotationPredictorProps) {
  const [horizon, setHorizon] = useState<RotationHorizon>("3m");
  const [data, setData] = useState<Sp500SectorRotationResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [showCurve, setShowCurve] = useState<boolean>(false);
  const [showKalmanRisk, setShowKalmanRisk] = useState<boolean>(true);
  const [useDispSizing, setUseDispSizing] = useState<boolean>(false);
  const reqIdRef = useRef(0);

  useEffect(() => {
    const reqId = ++reqIdRef.current;
    setError(null);
    setLoading(true);
    api
      .getSp500SectorRotation(horizon)
      .then((res) => {
        if (reqId === reqIdRef.current) setData(res);
      })
      .catch((err) => {
        if (reqId === reqIdRef.current) {
          setError(
            err instanceof Error ? err.message : "Failed to compute sector rotation predictions"
          );
        }
      })
      .finally(() => {
        if (reqId === reqIdRef.current) setLoading(false);
      });
    return () => {
      reqIdRef.current++;
    };
  }, [horizon]);

  const overweight = useMemo(
    () => (data?.sectors ?? []).filter((s) => s.signal === "overweight"),
    [data]
  );
  const underweight = useMemo(
    () => (data?.sectors ?? []).filter((s) => s.signal === "underweight"),
    [data]
  );

  const val = useDispSizing && data?.validation_sized ? data.validation_sized : (data?.validation ?? null);
  const isSizedVal = Boolean(useDispSizing && data?.validation_sized);
  const activeCurve =
    useDispSizing && data?.backtest_curve_sized && data.backtest_curve_sized.length > 1
      ? data.backtest_curve_sized
      : (data?.backtest_curve ?? []);
  const kRisk = data?.kalman_risk ?? null;
  const maxAbsScore = useMemo(() => {
    const vals = (data?.sectors ?? []).map((s) => Math.abs(s.composite_score));
    return Math.max(1.5, ...vals);
  }, [data]);

  return (
    <section className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-3.5 sm:p-5 space-y-4">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <Compass className="h-4 w-4 text-sky-600 dark:text-sky-400" />
            <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              GICS Sector Rotation Predictor
            </h3>
            <span className="rounded-md border border-sky-500/30 bg-sky-500/10 px-1.5 py-0.5 text-[10px] font-medium text-sky-700 dark:text-sky-300">
              {data?.model_name ?? "PLS(2) + Ridge(α=50) · Price+Flow"}
            </span>
          </div>
          <p className="text-xs text-slate-600 dark:text-slate-400">
            Strictly share-drift-free sector $ flow share, CMF, breadth, &amp; momentum forecasts
            with purged walk-forward out-of-sample validation. Click any sector or ETF to inspect
            its chart above.{" "}
            <span className="text-slate-500 dark:text-slate-500">
              Statistical research model only — not financial advice; see disclaimer below.
            </span>
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 text-xs">
          {data?.as_of_date && (
            <span
              title={
                data.excluded_partial_date
                  ? `Excluded partial intraday bar ${data.excluded_partial_date}`
                  : `Trained causally on ${data.train_start_date} → ${data.train_end_date} (${data.train_samples.toLocaleString()} sector-dates)`
              }
              className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19] px-2.5 py-1 text-[11px] font-mono text-slate-600 dark:text-slate-400"
            >
              As of {data.as_of_date}
              {data.excluded_partial_date ? " · EOD clean" : ""}
            </span>
          )}

          <button
            type="button"
            onClick={() => setShowKalmanRisk((v) => !v)}
            title="Toggle Kalman-Net Multi DCC 21d volatility, implied beta & dispersion regime overlay (pure NumPy)"
            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition cursor-pointer ${
              showKalmanRisk
                ? "border-violet-500/50 bg-violet-500/15 text-violet-700 dark:text-violet-300"
                : "border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-[#0b0f19] text-slate-600 dark:text-slate-400 hover:border-slate-300 dark:hover:border-slate-600"
            }`}
          >
            <span
              className={`h-2 w-2 rounded-full ${
                showKalmanRisk
                  ? "bg-violet-500 dark:bg-violet-400"
                  : "bg-slate-400 dark:bg-slate-600"
              }`}
            />
            Kalman Risk
          </button>

          {kRisk && (
            <button
              type="button"
              onClick={() => setUseDispSizing((v) => !v)}
              title="Toggle individual inverse-vol (1/σ_21d) × dispersion-scaled target sizing (0.50× compressed / 1.00× normal / 1.35× wide)"
              className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition cursor-pointer ${
                useDispSizing
                  ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                  : "border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-[#0b0f19] text-slate-600 dark:text-slate-400 hover:border-slate-300 dark:hover:border-slate-600"
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  useDispSizing
                    ? "bg-emerald-500 dark:bg-emerald-400"
                    : "bg-slate-400 dark:bg-slate-600"
                }`}
              />
              Disp. Sizing
            </button>
          )}

          <SegmentedControl
            value={horizon}
            onChange={setHorizon}
            options={HORIZON_OPTIONS}
          />
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-700 dark:text-rose-200">
          {error}
        </div>
      )}

      {loading && !data ? (
        <LoadingSpinner
          size="md"
          label="Training causal sector rotation model..."
          className="h-[220px]"
        />
      ) : (
        <LoadingOverlay
          loading={loading}
          label="Updating sector rotation forecast..."
          className="space-y-4"
        >
          {!data || data.sectors.length === 0 ? (
            <div className="rounded-xl border border-dashed border-slate-300 dark:border-slate-700 p-8 text-center text-xs text-slate-500 dark:text-slate-400">
              Insufficient S&amp;P 500 historical bar depth yet to train the{" "}
              {horizon.toUpperCase()} sector rotation model (requires ≥ 1 year of multi-sector daily
              bars).
            </div>
          ) : (
            <>
              {/* Walk-forward OOS Validation Strip */}
              {val && (
                <div className="grid grid-cols-2 lg:grid-cols-4 gap-2.5">
                  <div className={`rounded-lg border p-3 ${isSizedVal ? "border-emerald-500/35 bg-emerald-500/5 dark:bg-emerald-950/15" : "border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19]"}`}>
                    <div className="flex items-center justify-between gap-1 text-[10px] uppercase tracking-wider text-slate-500">
                      <span>OOS Top-3 vs Bot-3 Sharpe / Sortino</span>
                      {isSizedVal ? (
                        <span className="rounded border border-emerald-500/35 bg-emerald-500/10 px-1 py-0.5 text-[9px] font-mono font-semibold text-emerald-700 dark:text-emerald-300">
                          InvVol+Disp
                        </span>
                      ) : (
                        <ShieldCheck className="h-3.5 w-3.5 text-emerald-500" />
                      )}
                    </div>
                    <div className="mt-1 flex items-baseline gap-2">
                      <span className="text-lg font-bold font-mono text-slate-900 dark:text-slate-100">
                        {val.ls_top3_net_sharpe.toFixed(2)}
                      </span>
                      {val.ls_top3_net_sortino !== null && val.ls_top3_net_sortino !== undefined && (
                        <span
                          title="Annualized Sortino ratio (MAR=0 downside deviation)"
                          className="text-xs font-mono font-semibold text-slate-600 dark:text-slate-300"
                        >
                          / {val.ls_top3_net_sortino.toFixed(2)}
                        </span>
                      )}
                      <span className="text-[11px] font-mono text-emerald-600 dark:text-emerald-400">
                        {fmtSigned(val.ls_top3_ann_ret_pct, 1, "%/yr")}
                      </span>
                    </div>
                    <div className="mt-0.5 text-[10.5px] text-slate-500 dark:text-slate-400 font-mono">
                      {isSizedVal && val.compare_ls_sharpe !== null && val.compare_ls_sharpe !== undefined
                        ? `vs EW ${val.compare_ls_sharpe.toFixed(2)} / ${val.compare_ls_sortino?.toFixed(2) ?? "—"} (same OOS)`
                        : `vs Price ${val.price_only_ls_sharpe.toFixed(2)} · Flow ${val.flow_only_ls_sharpe.toFixed(2)} (5 bps)`}
                    </div>
                  </div>

                  <div className={`rounded-lg border p-3 ${isSizedVal ? "border-emerald-500/35 bg-emerald-500/5 dark:bg-emerald-950/15" : "border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19]"}`}>
                    <div className="flex items-center justify-between gap-1 text-[10px] uppercase tracking-wider text-slate-500">
                      <span>Long-Only Top-3 Info Ratio</span>
                      {isSizedVal && (
                        <span className="rounded border border-emerald-500/35 bg-emerald-500/10 px-1 py-0.5 text-[9px] font-mono font-semibold text-emerald-700 dark:text-emerald-300">
                          InvVol+Disp
                        </span>
                      )}
                    </div>
                    <div className="mt-1 flex items-baseline gap-2">
                      <span className="text-lg font-bold font-mono text-slate-900 dark:text-slate-100">
                        {val.lo_top3_info_ratio.toFixed(2)}
                      </span>
                      <span className="text-[11px] font-mono text-sky-600 dark:text-sky-400">
                        {val.lo_top3_ann_ret_pct.toFixed(1)}% vs {val.ew_bench_ann_ret_pct.toFixed(1)}%
                      </span>
                    </div>
                    <div className="mt-0.5 text-[10.5px] text-slate-500 dark:text-slate-400 font-mono">
                      {val.lo_top3_sortino !== null && val.lo_top3_sortino !== undefined
                        ? isSizedVal && val.compare_lo_sortino !== null && val.compare_lo_sortino !== undefined
                          ? `Sortino ${val.lo_top3_sortino.toFixed(2)} vs EW ${val.compare_lo_sortino.toFixed(2)}`
                          : `Sortino ${val.lo_top3_sortino.toFixed(2)} · Top-3 vs EW 11`
                        : "Top-3 ETFs vs Equal-Weight 11 Sectors"}
                    </div>
                  </div>

                  <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19] p-3">
                    <div className="text-[10px] uppercase tracking-wider text-slate-500">
                      Purged OOS Rank IC
                    </div>
                    <div className="mt-1 flex items-baseline gap-2">
                      <span className="text-lg font-bold font-mono text-slate-900 dark:text-slate-100">
                        {fmtSigned(val.mean_rank_ic, 3)}
                      </span>
                      <span className="text-[11px] font-mono text-slate-600 dark:text-slate-300">
                        HAC t = {val.ic_t_stat.toFixed(2)}
                      </span>
                    </div>
                    <div className="mt-0.5 text-[10.5px] text-slate-500 dark:text-slate-400">
                      {val.oos_years}y purged OOS ({val.oos_start_date?.slice(0, 4)}–
                      {val.oos_end_date?.slice(0, 4)})
                    </div>
                  </div>

                  <div className={`rounded-lg border p-3 ${isSizedVal ? "border-emerald-500/35 bg-emerald-500/5 dark:bg-emerald-950/15" : "border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19]"}`}>
                    <div className="flex items-center justify-between gap-1 text-[10px] uppercase tracking-wider text-slate-500">
                      <span>2020+ Sharpe / Sortino &amp; DD</span>
                      {isSizedVal && (
                        <span className="rounded border border-emerald-500/35 bg-emerald-500/10 px-1 py-0.5 text-[9px] font-mono font-semibold text-emerald-700 dark:text-emerald-300">
                          InvVol+Disp
                        </span>
                      )}
                    </div>
                    <div className="mt-1 flex items-baseline gap-2">
                      <span className="text-lg font-bold font-mono text-slate-900 dark:text-slate-100">
                        {val.ls_sharpe_recent !== null && val.ls_sharpe_recent !== undefined
                          ? val.ls_sharpe_recent.toFixed(2)
                          : "—"}
                      </span>
                      {val.ls_sortino_recent !== null && val.ls_sortino_recent !== undefined && (
                        <span
                          title="2020+ annualized Sortino ratio (MAR=0)"
                          className="text-xs font-mono font-semibold text-slate-600 dark:text-slate-300"
                        >
                          / {val.ls_sortino_recent.toFixed(2)}
                        </span>
                      )}
                      <span className="text-[11px] font-mono text-rose-600 dark:text-rose-400">
                        DD {val.ls_top3_max_dd_pct.toFixed(1)}%
                      </span>
                    </div>
                    <div className="mt-0.5 text-[10.5px] text-slate-500 dark:text-slate-400 font-mono">
                      {isSizedVal && val.compare_ls_sharpe_recent !== null && val.compare_ls_sharpe_recent !== undefined
                        ? `vs EW ${val.compare_ls_sharpe_recent.toFixed(2)} / ${val.compare_ls_sortino_recent?.toFixed(2) ?? "—"} · DD ${val.compare_max_dd_pct?.toFixed(1) ?? "—"}%`
                        : "1d execution lag · 20d overlapping tranches"}
                    </div>
                  </div>
                </div>
              )}

              {/* Kalman-Net Multi DCC 21d Risk & Dispersion Regime Strip (Path A) */}
              {showKalmanRisk && kRisk && (() => {
                const dispSpan = Math.max(
                  kRisk.dispersion_max_3y_pct - kRisk.dispersion_min_3y_pct,
                  1e-6
                );
                const dispPosPct = Math.min(
                  100,
                  Math.max(
                    0,
                    ((kRisk.pred_dispersion_ann_pct - kRisk.dispersion_min_3y_pct) / dispSpan) * 100
                  )
                );
                const dispFillClass =
                  kRisk.dispersion_regime === "extreme"
                    ? "bg-rose-500/75"
                    : kRisk.dispersion_regime === "wide"
                      ? "bg-emerald-500/70"
                      : kRisk.dispersion_regime === "compressed"
                        ? "bg-amber-500/70"
                        : "bg-sky-500/70";
                const dispDotClass =
                  kRisk.dispersion_regime === "extreme"
                    ? "bg-rose-500 dark:bg-rose-400"
                    : kRisk.dispersion_regime === "wide"
                      ? "bg-emerald-500 dark:bg-emerald-400"
                      : kRisk.dispersion_regime === "compressed"
                        ? "bg-amber-500 dark:bg-amber-400"
                        : "bg-sky-500 dark:bg-sky-400";
                const dispTooltip =
                  kRisk.dispersion_regime === "extreme"
                    ? "Extreme regime (> 20% ann.): crisis-level cross-sector spread; historically rare stress environment."
                    : kRisk.dispersion_regime === "wide"
                      ? "Wide regime: cross-sector spread is elevated vs trailing 3Y range, favoring sector selection."
                      : kRisk.dispersion_regime === "compressed"
                        ? "Compressed regime: tight cross-sector spread vs trailing 3Y range; sectors move closely together."
                        : "Normal regime: cross-sector spread is near the middle of its trailing 3Y range.";
                return (
                <div className="grid grid-cols-2 lg:grid-cols-4 gap-2.5">
                  <div
                    title={dispTooltip}
                    className="rounded-lg border border-violet-500/25 bg-violet-500/5 dark:bg-violet-950/15 p-3"
                  >
                    <div className="flex items-center justify-between gap-1 text-[10px] uppercase tracking-wider text-slate-500 dark:text-slate-400">
                      <span>21d Dispersion Regime</span>
                      <span
                        className={`rounded border px-1.5 py-0.5 text-[9.5px] font-semibold uppercase tracking-wide ${
                          kRisk.dispersion_regime === "extreme"
                            ? "border-rose-500/40 bg-rose-500/15 text-rose-700 dark:text-rose-300"
                            : kRisk.dispersion_regime === "wide"
                              ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                              : kRisk.dispersion_regime === "compressed"
                                ? "border-amber-500/40 bg-amber-500/15 text-amber-700 dark:text-amber-300"
                                : "border-sky-500/40 bg-sky-500/15 text-sky-700 dark:text-sky-300"
                        }`}
                      >
                        {kRisk.dispersion_regime}
                      </span>
                    </div>
                    <div className="mt-1 flex items-baseline gap-2">
                      <span className="text-lg font-bold font-mono text-slate-900 dark:text-slate-100">
                        {kRisk.pred_dispersion_ann_pct.toFixed(1)}%
                      </span>
                      <span className="text-[11px] font-mono text-violet-700 dark:text-violet-300">
                        P{kRisk.dispersion_percentile_3y.toFixed(0)}
                      </span>
                    </div>
                    <div className="mt-2 space-y-1">
                      <div className="relative h-1.5 w-full rounded-full bg-slate-200 dark:bg-slate-800">
                        <div
                          className={`absolute left-0 top-0 bottom-0 rounded-full ${dispFillClass}`}
                          style={{ width: `${dispPosPct}%` }}
                        />
                        <div
                          className={`absolute top-1/2 h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-white dark:ring-[#131722] ${dispDotClass}`}
                          style={{ left: `${dispPosPct}%` }}
                        />
                      </div>
                      <div className="flex items-center justify-between text-[10px] font-mono text-slate-500 dark:text-slate-400">
                        <span>3Y Low {kRisk.dispersion_min_3y_pct.toFixed(1)}%</span>
                        <span>3Y High {kRisk.dispersion_max_3y_pct.toFixed(1)}%</span>
                      </div>
                    </div>
                  </div>

                  <div className="rounded-lg border border-violet-500/25 bg-violet-500/5 dark:bg-violet-950/15 p-3">
                    <div className="flex items-center justify-between gap-1 text-[10px] uppercase tracking-wider text-slate-500 dark:text-slate-400">
                      <span>Top-3 Long-Only 21d Vol</span>
                      {useDispSizing && (
                        <span className="rounded bg-emerald-500/15 border border-emerald-500/30 px-1 py-0.5 text-[9.5px] font-mono font-semibold text-emerald-700 dark:text-emerald-300">
                          {kRisk.disp_scale_multiplier.toFixed(2)}×
                        </span>
                      )}
                    </div>
                    <div className="mt-1 flex items-baseline gap-2">
                      <span className="text-lg font-bold font-mono text-slate-900 dark:text-slate-100">
                        {(useDispSizing
                          ? kRisk.scaled_lo_top3_pred_vol_ann_pct
                          : kRisk.lo_top3_pred_vol_ann_pct
                        ).toFixed(1)}%
                      </span>
                      <span className="text-[11px] font-mono text-slate-600 dark:text-slate-300">
                        β {(useDispSizing
                          ? kRisk.scaled_lo_top3_implied_beta
                          : kRisk.lo_top3_implied_beta
                        ).toFixed(2)}
                      </span>
                    </div>
                    <div className="mt-0.5 text-[10.5px] text-slate-500 dark:text-slate-400 font-mono">
                      {useDispSizing
                        ? `EW 1.00×: ${kRisk.lo_top3_pred_vol_ann_pct.toFixed(1)}% (β ${kRisk.lo_top3_implied_beta.toFixed(2)})`
                        : `vs EW Mkt ${kRisk.ew_market_pred_vol_ann_pct.toFixed(1)}% ann.`}
                    </div>
                  </div>

                  <div className="rounded-lg border border-violet-500/25 bg-violet-500/5 dark:bg-violet-950/15 p-3">
                    <div className="flex items-center justify-between gap-1 text-[10px] uppercase tracking-wider text-slate-500 dark:text-slate-400">
                      <span>Top-3 vs Bot-3 L/S 21d Vol</span>
                      {useDispSizing && (
                        <span className="rounded bg-emerald-500/15 border border-emerald-500/30 px-1 py-0.5 text-[9.5px] font-mono font-semibold text-emerald-700 dark:text-emerald-300">
                          {kRisk.disp_scale_multiplier.toFixed(2)}×
                        </span>
                      )}
                    </div>
                    <div className="mt-1 flex items-baseline gap-2">
                      <span className="text-lg font-bold font-mono text-slate-900 dark:text-slate-100">
                        {(useDispSizing
                          ? kRisk.scaled_ls_top3_pred_vol_ann_pct
                          : kRisk.ls_top3_pred_vol_ann_pct
                        ).toFixed(1)}%
                      </span>
                      <span
                        className={`text-[11px] font-mono font-semibold ${
                          Math.abs(
                            useDispSizing ? kRisk.scaled_ls_top3_implied_beta : kRisk.ls_top3_implied_beta
                          ) >= 0.25
                            ? "text-amber-600 dark:text-amber-400"
                            : "text-slate-600 dark:text-slate-300"
                        }`}
                      >
                        β {fmtSigned(
                          useDispSizing ? kRisk.scaled_ls_top3_implied_beta : kRisk.ls_top3_implied_beta,
                          2
                        )}
                      </span>
                    </div>
                    <div className="mt-0.5 text-[10.5px] text-slate-500 dark:text-slate-400 font-mono">
                      {useDispSizing
                        ? `EW 1.00×: ${kRisk.ls_top3_pred_vol_ann_pct.toFixed(1)}% (β ${fmtSigned(kRisk.ls_top3_implied_beta, 2)})`
                        : "Implied net market beta (unhedged book)"}
                    </div>
                  </div>

                  <div className="rounded-lg border border-violet-500/25 bg-violet-500/5 dark:bg-violet-950/15 p-3">
                    <div className="text-[10px] uppercase tracking-wider text-slate-500 dark:text-slate-400">
                      Implied Avg Sector Corr
                    </div>
                    <div className="mt-1 flex items-baseline gap-2">
                      <span className="text-lg font-bold font-mono text-slate-900 dark:text-slate-100">
                        {kRisk.avg_pairwise_corr.toFixed(2)}
                      </span>
                      <span className="text-[10.5px] font-mono text-slate-500 dark:text-slate-400">
                        {kRisk.horizon_days}d DCC
                      </span>
                    </div>
                    <div className="mt-0.5 text-[10.5px] text-slate-500 dark:text-slate-400 truncate">
                      {kRisk.model_name}
                    </div>
                  </div>
                </div>
                );
              })()}

              {/* Optional Path B Dispersion-Scaled Sizing Banner */}
              {useDispSizing && kRisk && (
                <div className="rounded-lg border border-emerald-500/35 bg-emerald-500/5 dark:bg-emerald-950/20 px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-[11px]">
                  <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-slate-700 dark:text-slate-300">
                    <span className="inline-flex items-center gap-1.5 font-semibold text-emerald-700 dark:text-emerald-300">
                      <span>InvVol + Disp. Sizing {kRisk.disp_scale_multiplier.toFixed(2)}×</span>
                      <span className="uppercase text-[10px] rounded border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5">
                        {kRisk.dispersion_regime}
                      </span>
                    </span>
                    <span className="font-mono">
                      1/σ₂₁d within leg
                    </span>
                    <span className="font-mono">
                      L/S: +{(kRisk.disp_scale_multiplier * 100).toFixed(0)}% / -{(kRisk.disp_scale_multiplier * 100).toFixed(0)}%
                    </span>
                    <span className="font-mono">
                      LO Levered: {(kRisk.disp_scale_multiplier * 100).toFixed(0)}%
                    </span>
                    <span className="font-mono text-slate-600 dark:text-slate-400">
                      LO Cash Mode: {(kRisk.disp_cash_multiplier * 100).toFixed(0)}% eq / {((1 - kRisk.disp_cash_multiplier) * 100).toFixed(0)}% cash
                    </span>
                  </div>
                  {horizon === "6m" || horizon === "1y" ? (
                    <span className="rounded border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 text-[10px] font-medium text-amber-700 dark:text-amber-300">
                      21d signal calibrated for 1M–3M
                    </span>
                  ) : (
                    <span className="text-[10.5px] text-slate-500 dark:text-slate-400">
                      OOS cards &amp; equity curve above/below reflect InvVol + Disp. Sizing (2008–2026 purged)
                    </span>
                  )}
                </div>
              )}

              {/* Top 3 Overweight vs Bottom 3 Underweight Basket Cards */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/5 p-3 space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-emerald-700 dark:text-emerald-300">
                      Top 3 Overweight ({data.horizon.toUpperCase()} / {data.horizon_days}d)
                    </span>
                    <span className="text-[11px] text-slate-500 dark:text-slate-400">
                      Click to inspect ETF chart
                    </span>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                    {overweight.map((item) => (
                      <button
                        key={item.sector}
                        type="button"
                        onClick={() => onSelectSector(item.sector, true)}
                        className={`text-left rounded-lg border p-2.5 transition ${
                          selectedSector === item.sector
                            ? "border-sky-500 bg-sky-500/10"
                            : "border-emerald-500/25 bg-white/80 dark:bg-[#0b0f19]/90 hover:border-emerald-500/60"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-1">
                          <span className="font-mono text-xs font-bold text-slate-900 dark:text-slate-100">
                            #{item.rank} {item.etf_symbol ?? ""}
                          </span>
                          <div className="flex items-center gap-1.5">
                            {useDispSizing && kRisk && (
                              <span
                                title={
                                  item.cash_weight_pct !== null && item.cash_weight_pct !== undefined
                                    ? `InvVol × disp_scale (LO cash mode: +${item.cash_weight_pct.toFixed(1)}%)`
                                    : "InvVol × disp_scale"
                                }
                                className="rounded bg-emerald-500/15 border border-emerald-500/30 px-1 py-0.5 font-mono text-[9.5px] font-semibold text-emerald-700 dark:text-emerald-300"
                              >
                                {fmtSigned(item.target_weight_pct ?? kRisk.scaled_leg_weight_pct, 1, "%")}
                              </span>
                            )}
                            <span className="font-mono text-[11px] font-semibold text-emerald-600 dark:text-emerald-400">
                              {fmtSigned(item.expected_excess_pct, 2, "%")}
                            </span>
                          </div>
                        </div>
                        <div className="text-[11px] text-slate-600 dark:text-slate-400 truncate mt-0.5">
                          {item.sector}
                        </div>
                        <div className="mt-1.5 flex items-center justify-between text-[10px] font-mono text-slate-500">
                          <span>Flow {fmtSigned(item.flow_score, 1)}</span>
                          <span>Px {fmtSigned(item.price_score, 1)}</span>
                        </div>
                        {showKalmanRisk && item.pred_vol_21d_pct !== null && item.pred_vol_21d_pct !== undefined && (
                          <div className="mt-1 flex items-center justify-between text-[10px] font-mono text-violet-700/80 dark:text-violet-300/80 border-t border-emerald-500/15 pt-1">
                            <span>Vol 21d {item.pred_vol_21d_pct.toFixed(1)}%</span>
                            {item.implied_beta !== null && item.implied_beta !== undefined && (
                              <span>β {item.implied_beta.toFixed(2)}</span>
                            )}
                          </div>
                        )}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="rounded-xl border border-rose-500/30 bg-rose-500/5 p-3 space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-rose-700 dark:text-rose-300">
                      Bottom 3 Underweight ({data.horizon.toUpperCase()} / {data.horizon_days}d)
                    </span>
                    <span className="text-[11px] text-slate-500 dark:text-slate-400">
                      Short leg / underweight candidates
                    </span>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                    {underweight.map((item) => (
                      <button
                        key={item.sector}
                        type="button"
                        onClick={() => onSelectSector(item.sector, true)}
                        className={`text-left rounded-lg border p-2.5 transition ${
                          selectedSector === item.sector
                            ? "border-sky-500 bg-sky-500/10"
                            : "border-rose-500/25 bg-white/80 dark:bg-[#0b0f19]/90 hover:border-rose-500/60"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-1">
                          <span className="font-mono text-xs font-bold text-slate-900 dark:text-slate-100">
                            #{item.rank} {item.etf_symbol ?? ""}
                          </span>
                          <div className="flex items-center gap-1.5">
                            {useDispSizing && kRisk && (
                              <span
                                title="InvVol × disp_scale (short leg)"
                                className="rounded bg-rose-500/15 border border-rose-500/30 px-1 py-0.5 font-mono text-[9.5px] font-semibold text-rose-700 dark:text-rose-300"
                              >
                                {fmtSigned(item.target_weight_pct ?? -kRisk.scaled_leg_weight_pct, 1, "%")}
                              </span>
                            )}
                            <span className="font-mono text-[11px] font-semibold text-rose-600 dark:text-rose-400">
                              {fmtSigned(item.expected_excess_pct, 2, "%")}
                            </span>
                          </div>
                        </div>
                        <div className="text-[11px] text-slate-600 dark:text-slate-400 truncate mt-0.5">
                          {item.sector}
                        </div>
                        <div className="mt-1.5 flex items-center justify-between text-[10px] font-mono text-slate-500">
                          <span>Flow {fmtSigned(item.flow_score, 1)}</span>
                          <span>Px {fmtSigned(item.price_score, 1)}</span>
                        </div>
                        {showKalmanRisk && item.pred_vol_21d_pct !== null && item.pred_vol_21d_pct !== undefined && (
                          <div className="mt-1 flex items-center justify-between text-[10px] font-mono text-violet-700/80 dark:text-violet-300/80 border-t border-rose-500/15 pt-1">
                            <span>Vol 21d {item.pred_vol_21d_pct.toFixed(1)}%</span>
                            {item.implied_beta !== null && item.implied_beta !== undefined && (
                              <span>β {item.implied_beta.toFixed(2)}</span>
                            )}
                          </div>
                        )}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              {/* Historic 21d Dispersion Oscillator (below Top/Bottom cards, above ranking table) */}
              {showKalmanRisk && kRisk && (kRisk.dispersion_history?.length ?? 0) > 1 && (
                <DispersionOscillatorChart
                  history={kRisk.dispersion_history ?? []}
                  p33={kRisk.dispersion_p33_3y_pct}
                  p67={kRisk.dispersion_p67_3y_pct}
                />
              )}

              {/* Full 11-Sector Ranking Table */}
              <div className="overflow-x-auto rounded-xl border border-slate-200 dark:border-slate-800">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="bg-slate-100 dark:bg-[#0b0f19] border-b border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-400 whitespace-nowrap">
                      <th className="px-3 py-2 font-semibold w-16">Rank</th>
                      <th className="px-3 py-2 font-semibold min-w-[180px]">GICS Sector / ETF</th>
                      <th className="px-3 py-2 font-semibold">Signal</th>
                      <th className="px-3 py-2 font-semibold whitespace-nowrap">PE_50 Regime</th>
                      {useDispSizing && kRisk && (
                        <th className="px-3 py-2 font-semibold text-right whitespace-nowrap text-emerald-700 dark:text-emerald-300">
                          Target Wt
                        </th>
                      )}
                      <th className="px-3 py-2 font-semibold min-w-[140px]">Score (z)</th>
                      <th className="px-3 py-2 font-semibold text-right">Est. Excess</th>
                      <th className="px-3 py-2 font-semibold text-right">Flow / Px</th>
                      <th className="px-3 py-2 font-semibold text-right">63d $ Share</th>
                      <th className="px-3 py-2 font-semibold text-right">Net Flow</th>
                      <th className="px-3 py-2 font-semibold text-right">CMF 63d</th>
                      {showKalmanRisk && kRisk && (
                        <th className="px-3 py-2 font-semibold text-right whitespace-nowrap text-violet-700 dark:text-violet-300">
                          Pred 21d Vol / β
                        </th>
                      )}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200/80 dark:divide-slate-800/70">
                    {data.sectors.map((item) => {
                      const barPct = Math.min(100, (Math.abs(item.composite_score) / maxAbsScore) * 100);
                      const isSelected = selectedSector === item.sector;
                      return (
                        <tr
                          key={item.sector}
                          onClick={() => onSelectSector(item.sector, true)}
                          className={`cursor-pointer transition whitespace-nowrap ${
                            isSelected
                              ? "bg-sky-500/10"
                              : "hover:bg-slate-50 dark:hover:bg-slate-800/40"
                          }`}
                        >
                          <td className="px-3 py-2">
                            <div className="flex items-center gap-1.5 font-mono">
                              <span className="font-semibold text-slate-700 dark:text-slate-300">
                                #{item.rank}
                              </span>
                              <RankDeltaBadge delta={item.rank_change_1m} />
                            </div>
                          </td>
                          <td className="px-3 py-2">
                            <div className="flex items-center gap-2">
                              {item.etf_symbol && (
                                <span className="rounded bg-slate-100 dark:bg-slate-800 px-1.5 py-0.5 font-mono text-[10.5px] font-semibold text-sky-700 dark:text-sky-300">
                                  {item.etf_symbol}
                                </span>
                              )}
                              <span className="font-medium text-slate-900 dark:text-slate-100">
                                {item.sector}
                              </span>
                            </div>
                          </td>
                          <td className="px-3 py-2">
                            <span
                              title={
                                item.top_drivers.length > 0
                                  ? `${signalLabel(item.signal)} — Top Drivers:\n${item.top_drivers
                                      .map(
                                        (d) =>
                                          `• ${d.label}: ${fmtSigned(
                                            d.contribution,
                                            2,
                                            "%"
                                          )} (z=${fmtSigned(d.z_score, 2)})`
                                      )
                                      .join("\n")}`
                                  : signalLabel(item.signal)
                              }
                              className={`inline-block rounded-md border px-1.5 py-0.5 text-[10.5px] font-medium cursor-help ${signalBadgeClass(
                                item.signal
                              )}`}
                            >
                              {signalLabel(item.signal)}
                            </span>
                          </td>
                          <td className="px-3 py-2 whitespace-nowrap">
                            {item.pe50 ? (
                              <PeRegimeBadge
                                regime={item.pe50.pe50_regime}
                                pe50Raw={item.pe50.pe50_raw}
                                pe50Pct2y={item.pe50.pe50_pct_2y}
                                pe50Multiplier={item.pe50.pe50_multiplier}
                                asOfDate={item.pe50.as_of_date}
                                lookbackBars={item.pe50.lookback_bars}
                                showPct
                              />
                            ) : (
                              <span className="text-slate-400">—</span>
                            )}
                          </td>
                          {useDispSizing && kRisk && (
                            <td
                              title={
                                item.signal === "overweight" && item.cash_weight_pct !== null && item.cash_weight_pct !== undefined
                                  ? `1/σ_21d × ${kRisk.disp_scale_multiplier.toFixed(2)} (LO cash mode: +${item.cash_weight_pct.toFixed(1)}%)`
                                  : item.signal === "underweight"
                                    ? `1/σ_21d × ${kRisk.disp_scale_multiplier.toFixed(2)} (short leg)`
                                    : undefined
                              }
                              className="px-3 py-2 text-right font-mono text-[11px] font-semibold whitespace-nowrap"
                            >
                              {item.signal === "overweight" ? (
                                <span className="text-emerald-600 dark:text-emerald-400">
                                  {fmtSigned(item.target_weight_pct ?? kRisk.scaled_leg_weight_pct, 1, "%")}
                                </span>
                              ) : item.signal === "underweight" ? (
                                <span className="text-rose-600 dark:text-rose-400">
                                  {fmtSigned(item.target_weight_pct ?? -kRisk.scaled_leg_weight_pct, 1, "%")}
                                </span>
                              ) : (
                                <span className="text-slate-400">0.0%</span>
                              )}
                            </td>
                          )}
                          <td className="px-3 py-2">
                            <div className="flex items-center gap-2">
                              <div className="relative h-2 w-20 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                                <div className="absolute left-1/2 top-0 bottom-0 w-px bg-slate-400/60" />
                                <div
                                  className={`absolute top-0 bottom-0 rounded-full ${
                                    item.composite_score >= 0 ? "bg-emerald-500" : "bg-rose-500"
                                  }`}
                                  style={
                                    item.composite_score >= 0
                                      ? { left: "50%", width: `${barPct / 2}%` }
                                      : { right: "50%", width: `${barPct / 2}%` }
                                  }
                                />
                              </div>
                              <span className="font-mono text-[11px] text-slate-700 dark:text-slate-300 w-10 text-right">
                                {fmtSigned(item.composite_score, 2)}
                              </span>
                            </div>
                          </td>
                          <td
                            className={`px-3 py-2 text-right font-mono font-semibold ${
                              item.expected_excess_pct >= 0
                                ? "text-emerald-600 dark:text-emerald-400"
                                : "text-rose-600 dark:text-rose-400"
                            }`}
                          >
                            {fmtSigned(item.expected_excess_pct, 2, "%")}
                          </td>
                          <td className="px-3 py-2 text-right font-mono text-[11px] text-slate-600 dark:text-slate-400">
                            <span
                              className={
                                item.flow_score >= 0
                                  ? "text-emerald-600 dark:text-emerald-400"
                                  : "text-rose-600 dark:text-rose-400"
                              }
                            >
                              {fmtSigned(item.flow_score, 1)}
                            </span>
                            {" / "}
                            <span
                              className={
                                item.price_score >= 0
                                  ? "text-emerald-600 dark:text-emerald-400"
                                  : "text-rose-600 dark:text-rose-400"
                              }
                            >
                              {fmtSigned(item.price_score, 1)}
                            </span>
                          </td>
                          <td className="px-3 py-2 text-right font-mono text-[11px]">
                            <span className="text-slate-800 dark:text-slate-200">
                              {item.dollar_flow_share_pct.toFixed(1)}%
                            </span>{" "}
                            <span
                              className={
                                item.dollar_flow_share_delta_pct >= 0
                                  ? "text-emerald-600 dark:text-emerald-400"
                                  : "text-rose-600 dark:text-rose-400"
                              }
                            >
                              ({fmtSigned(item.dollar_flow_share_delta_pct, 2)})
                            </span>
                          </td>
                          <td
                            className={`px-3 py-2 text-right font-mono text-[11px] ${
                              item.net_to_gross_flow_pct >= 0
                                ? "text-emerald-600 dark:text-emerald-400"
                                : "text-rose-600 dark:text-rose-400"
                            }`}
                          >
                            {fmtSigned(item.net_to_gross_flow_pct, 1, "%")}
                          </td>
                          <td className="px-3 py-2 text-right font-mono text-[11px] text-slate-600 dark:text-slate-400">
                            {fmtSigned(item.cmf_63, 2)}
                          </td>
                          {showKalmanRisk && kRisk && (
                            <td className="px-3 py-2 text-right font-mono text-[11px] whitespace-nowrap">
                              {item.pred_vol_21d_pct !== null && item.pred_vol_21d_pct !== undefined ? (
                                <span className="text-violet-700 dark:text-violet-300">
                                  {item.pred_vol_21d_pct.toFixed(1)}%
                                  {item.implied_beta !== null && item.implied_beta !== undefined && (
                                    <span className="text-slate-500 dark:text-slate-400">
                                      {" "}· β {item.implied_beta.toFixed(2)}
                                    </span>
                                  )}
                                </span>
                              ) : (
                                <span className="text-slate-400">—</span>
                              )}
                            </td>
                          )}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {/* Optional Purged OOS Backtest Curve Toggle */}
              {activeCurve.length > 1 && (
                <div className="space-y-2.5">
                  <button
                    type="button"
                    onClick={() => setShowCurve((v) => !v)}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-[#0b0f19] px-3 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-300 hover:border-slate-400 dark:hover:border-slate-600 transition"
                  >
                    <LineChart className="h-3.5 w-3.5 text-sky-600 dark:text-sky-400" />
                    <span>
                      {showCurve
                        ? "Hide Walk-Forward OOS Equity Curve"
                        : "Show Walk-Forward OOS Equity Curve"}
                      {isSizedVal ? " (InvVol + Disp.)" : ""}
                    </span>
                  </button>
                  {showCurve && (
                    <OosBacktestChart points={activeCurve} highlightKalman={isSizedVal} />
                  )}
                </div>
              )}
            </>
          )}
        </LoadingOverlay>
      )}

    </section>
  );
}
