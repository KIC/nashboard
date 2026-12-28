import { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Clock,
  Database,
  Scale,
  ShieldAlert,
  ShieldCheck,
  TrendingDown,
} from "lucide-react";
import { api } from "../api/client";
import { usePrefersDark } from "../hooks/useTheme";
import type {
  DriftStatus,
  ModelPortfolioDriftPoint,
  ModelPortfolioEvent,
  ModelPortfolioEventCategory,
  ModelPortfolioForwardCone,
  ModelPortfolioHistoryPoint,
  ModelPortfolioResponse,
} from "../types";
import ChartGuideCard from "./ChartGuideCard";
import { LoadingSpinner } from "./LoadingState";
import PeRegimeBadge from "./PeRegimeBadge";
import SegmentedControl from "./SegmentedControl";

type RangeId = "YTD" | "1Y" | "3Y" | "5Y" | "10Y" | "MAX";
type EventFilterId = "all" | ModelPortfolioEventCategory;

const RANGE_OPTIONS: Array<{ id: RangeId; label: string }> = [
  { id: "YTD", label: "YTD" },
  { id: "1Y", label: "1Y" },
  { id: "3Y", label: "3Y" },
  { id: "5Y", label: "5Y" },
  { id: "10Y", label: "10Y" },
  { id: "MAX", label: "MAX" },
];

const SCALE_OPTIONS = [
  { id: "log", label: "Log" },
  { id: "linear", label: "Linear" },
] as const;

const RANGE_DAYS: Record<RangeId, number> = {
  YTD: 252,
  "1Y": 252,
  "3Y": 756,
  "5Y": 1260,
  "10Y": 2520,
  MAX: Number.MAX_SAFE_INTEGER,
};

const ASSET_META: Record<
  string,
  { label: string; color: string; bgBar: string; pill: string }
> = {
  RSP: {
    label: "S&P 500 Equal-Weight",
    color: "#0ea5e9",
    bgBar: "bg-sky-500",
    pill: "border-sky-500/30 bg-sky-500/10 text-sky-700 dark:text-sky-300",
  },
  GLD: {
    label: "Gold ETF",
    color: "#f59e0b",
    bgBar: "bg-amber-500",
    pill: "border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-300",
  },
  TLT: {
    label: "20+Y Treasury ETF",
    color: "#8b5cf6",
    bgBar: "bg-violet-500",
    pill: "border-violet-500/30 bg-violet-500/10 text-violet-700 dark:text-violet-300",
  },
  XLE: {
    label: "Energy ETF",
    color: "#f97316",
    bgBar: "bg-orange-500",
    pill: "border-orange-500/30 bg-orange-500/10 text-orange-700 dark:text-orange-300",
  },
  Cash: {
    label: "3M T-Bills / Cash",
    color: "#64748b",
    bgBar: "bg-slate-400 dark:bg-slate-500",
    pill: "border-slate-400/30 bg-slate-500/10 text-slate-700 dark:text-slate-300",
  },
};

const EVENT_CAT_STYLE: Record<
  ModelPortfolioEventCategory,
  { label: string; dot: string; badge: string }
> = {
  stop_loss: {
    label: "Stop Loss",
    dot: "#f43f5e",
    badge:
      "border-rose-500/30 bg-rose-500/10 text-rose-700 dark:text-rose-300",
  },
  dd_brake: {
    label: "DD Brake",
    dot: "#f59e0b",
    badge:
      "border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-300",
  },
  scheduled: {
    label: "Scheduled",
    dot: "#0ea5e9",
    badge: "border-sky-500/30 bg-sky-500/10 text-sky-700 dark:text-sky-300",
  },
  risk_adj: {
    label: "Risk Adj",
    dot: "#94a3b8",
    badge:
      "border-slate-400/30 bg-slate-500/10 text-slate-600 dark:text-slate-300",
  },
  event: {
    label: "Event",
    dot: "#a855f7",
    badge:
      "border-purple-500/30 bg-purple-500/10 text-purple-700 dark:text-purple-300",
  },
};

function fmtWeightsShort(w: Record<string, number>): string {
  const parts: string[] = [];
  for (const k of ["RSP", "GLD", "TLT", "XLE", "Cash"]) {
    const v = w[k] ?? 0;
    if (v >= 0.5) parts.push(`${k} ${v.toFixed(0)}%`);
  }
  return parts.length > 0 ? parts.join(" · ") : "Cash 100%";
}

function fmtSignedPct(v: number, digits = 1): string {
  return `${v >= 0 ? "+" : ""}${v.toFixed(digits)}%`;
}

function MiniPieSlice({
  pct,
  totalPct,
  color,
  isDark,
}: {
  pct: number;
  totalPct: number;
  color: string;
  isDark: boolean;
}) {
  const size = 24;
  const cx = size / 2;
  const cy = size / 2;
  const r = 9;
  const denom = Math.max(100, totalPct);
  const frac = Math.max(0, Math.min(1, pct / denom));
  const isLevered = pct > 100.5;
  const track = isDark ? "rgba(148,163,184,0.18)" : "rgba(100,116,139,0.16)";

  let slicePath: string | null = null;
  if (frac > 0 && frac < 0.999) {
    const angle = frac * Math.PI * 2 - Math.PI / 2;
    const x = cx + r * Math.cos(angle);
    const y = cy + r * Math.sin(angle);
    const largeArc = frac > 0.5 ? 1 : 0;
    slicePath = `M${cx},${cy} L${cx},${cy - r} A${r},${r} 0 ${largeArc},1 ${x.toFixed(2)},${y.toFixed(2)} Z`;
  }

  return (
    <svg
      width={size}
      height={size}
      viewBox={`0 0 ${size} ${size}`}
      className="shrink-0"
      aria-label={`${pct.toFixed(1)}% weight`}
    >
      {isLevered && (
        <circle
          cx={cx}
          cy={cy}
          r={11}
          fill="none"
          stroke="#f43f5e"
          strokeWidth="1.2"
          strokeOpacity="0.65"
        />
      )}
      <circle cx={cx} cy={cy} r={r} fill={track} />
      {frac >= 0.999 && <circle cx={cx} cy={cy} r={r} fill={color} />}
      {slicePath && <path d={slicePath} fill={color} />}
    </svg>
  );
}

interface ChartProps {
  history: ModelPortfolioHistoryPoint[];
  eventsByDay: Map<string, ModelPortfolioEvent[]>;
  scaleMode: "log" | "linear";
  showBenchmarks: Record<string, boolean>;
  showMarkers: Record<ModelPortfolioEventCategory, boolean>;
  forwardCone?: ModelPortfolioForwardCone | null;
  showCone?: boolean;
  isDark: boolean;
}

function ModelPortfolioChart({
  history,
  eventsByDay,
  scaleMode,
  showBenchmarks,
  showMarkers,
  forwardCone,
  showCone = false,
  isDark,
}: ChartProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const W = 1120;
  const H_EQ = 310;
  const H_WT = 76;
  const H_DD = 74;
  const GAP = 16;
  const PAD_L = 56;
  const PAD_R = 16;
  const PAD_T = 18;
  const PLOT_W = W - PAD_L - PAD_R;
  const TOTAL_H = PAD_T + H_EQ + GAP + H_WT + GAP + H_DD + 28;

  const computed = useMemo(() => {
    if (history.length < 2) return null;
    const base = history[0];
    const baseEq = Math.max(base.equity, 1e-9);
    const n = history.length;

    const conePts =
      showCone && forwardCone && forwardCone.points.length > 1
        ? forwardCone.points
        : null;
    const coneFwd = conePts ? conePts.length - 1 : 0;
    const totalSlots = Math.max(n - 1 + coneFwd, 1);

    const eqModel = history.map((d) => d.equity / baseEq);
    const eqNostop = history.map((d) => d.eq_nostop / Math.max(base.eq_nostop, 1e-9));
    const eqRsp = history.map((d) => d.eq_rsp / Math.max(base.eq_rsp, 1e-9));
    const eqSpy = history.map((d) => d.eq_spy / Math.max(base.eq_spy, 1e-9));
    const eq6040 = history.map((d) => d.eq_6040 / Math.max(base.eq_6040, 1e-9));
    const eqEw3 = history.map((d) => d.eq_ew3 / Math.max(base.eq_ew3, 1e-9));

    const vals: number[] = [...eqModel];
    if (showBenchmarks.nostop) vals.push(...eqNostop);
    if (showBenchmarks.rsp) vals.push(...eqRsp);
    if (showBenchmarks.spy) vals.push(...eqSpy);
    if (showBenchmarks.b6040) vals.push(...eq6040);
    if (showBenchmarks.ew3) vals.push(...eqEw3);
    if (conePts) {
      for (const p of conePts) {
        vals.push(p.lower_2s / baseEq, p.upper_2s / baseEq);
        if (p.unbraked_lower_1s !== null) vals.push(p.unbraked_lower_1s / baseEq);
        if (p.unbraked_upper_1s !== null) vals.push(p.unbraked_upper_1s / baseEq);
      }
    }

    const rawMin = Math.max(0.05, Math.min(...vals));
    const rawMax = Math.max(rawMin * 1.1, Math.max(...vals));
    const tx = (v: number) => (scaleMode === "log" ? Math.log(Math.max(v, 0.05)) : v);
    const yMinT = tx(rawMin);
    const yMaxT = tx(rawMax);
    const ySpan = Math.max(yMaxT - yMinT, 1e-6);

    const xOf = (i: number) => PAD_L + (i / totalSlots) * PLOT_W;
    const yEq = (v: number) => PAD_T + H_EQ - ((tx(v) - yMinT) / ySpan) * H_EQ;

    // Cone SVG paths (anchored at history[n - 1])
    let coneBand2s = "";
    let coneBand1s = "";
    let coneMedian = "";
    let coneUnbraked1s = "";
    let coneUnbrakedUpper = "";
    let coneUnbrakedLower = "";
    let ddStopY: number | null = null;
    let ddRelY: number | null = null;
    if (conePts && forwardCone) {
      const m = conePts.length;
      const fwdX = (k: number) => xOf(n - 1 + k);
      const poly = (loKey: "lower_1s" | "lower_2s", hiKey: "upper_1s" | "upper_2s") => {
        let d = `M${fwdX(0).toFixed(1)},${yEq(conePts[0][hiKey] / baseEq).toFixed(1)}`;
        for (let k = 1; k < m; k++) {
          d += `L${fwdX(k).toFixed(1)},${yEq(conePts[k][hiKey] / baseEq).toFixed(1)}`;
        }
        for (let k = m - 1; k >= 0; k--) {
          d += `L${fwdX(k).toFixed(1)},${yEq(conePts[k][loKey] / baseEq).toFixed(1)}`;
        }
        return d + "Z";
      };
      coneBand2s = poly("lower_2s", "upper_2s");
      coneBand1s = poly("lower_1s", "upper_1s");
      coneMedian = conePts
        .map((p, k) => `${k === 0 ? "M" : "L"}${fwdX(k).toFixed(1)},${yEq(p.median / baseEq).toFixed(1)}`)
        .join("");
      const hasUnbraked = conePts.every(
        (p) => p.unbraked_lower_1s !== null && p.unbraked_upper_1s !== null
      );
      if (hasUnbraked) {
        let du = `M${fwdX(0).toFixed(1)},${yEq((conePts[0].unbraked_upper_1s as number) / baseEq).toFixed(1)}`;
        let uTop = du;
        let uBot = `M${fwdX(0).toFixed(1)},${yEq((conePts[0].unbraked_lower_1s as number) / baseEq).toFixed(1)}`;
        for (let k = 1; k < m; k++) {
          const ux = fwdX(k).toFixed(1);
          const uy = yEq((conePts[k].unbraked_upper_1s as number) / baseEq).toFixed(1);
          const ly = yEq((conePts[k].unbraked_lower_1s as number) / baseEq).toFixed(1);
          du += `L${ux},${uy}`;
          uTop += `L${ux},${uy}`;
          uBot += `L${ux},${ly}`;
        }
        for (let k = m - 1; k >= 0; k--) {
          du += `L${fwdX(k).toFixed(1)},${yEq((conePts[k].unbraked_lower_1s as number) / baseEq).toFixed(1)}`;
        }
        coneUnbraked1s = du + "Z";
        coneUnbrakedUpper = uTop;
        coneUnbrakedLower = uBot;
      }
      const sY = yEq(forwardCone.dd_brake_stop_equity / baseEq);
      if (sY >= PAD_T && sY <= PAD_T + H_EQ) ddStopY = sY;
      const rY = yEq(forwardCone.dd_brake_release_equity / baseEq);
      if (rY >= PAD_T && rY <= PAD_T + H_EQ) ddRelY = rY;
    }

    // Downsample polyline points slightly for very long MAX windows (keeps SVG ultra crisp)
    const step = n > 1600 ? Math.floor(n / 900) : 1;
    const makePath = (arr: number[]) => {
      let d = "";
      for (let i = 0; i < n; i += step) {
        d += `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yEq(arr[i]).toFixed(1)}`;
      }
      if ((n - 1) % step !== 0) {
        d += `L${xOf(n - 1).toFixed(1)},${yEq(arr[n - 1]).toFixed(1)}`;
      }
      return d;
    };

    // Y ticks
    const yTicks: Array<{ val: number; y: number }> = [];
    for (let k = 0; k <= 4; k++) {
      const frac = k / 4;
      const tVal = yMinT + frac * ySpan;
      const val = scaleMode === "log" ? Math.exp(tVal) : tVal;
      yTicks.push({ val, y: PAD_T + H_EQ - frac * H_EQ });
    }

    // Weight strip coordinates
    const wtTop = PAD_T + H_EQ + GAP;
    const maxGross = Math.max(
      1.2,
      ...history.map((d) => Math.max(1.0, d.w_rsp + d.w_gld + d.w_tlt + (d.w_xle ?? 0)))
    );
    const wtStep = n > 900 ? Math.ceil(n / 450) : 1;
    const barW = Math.max(1.2, (PLOT_W / n) * wtStep + 0.4);

    // Drawdown strip coordinates
    const ddTop = wtTop + H_WT + GAP;
    const minDd = Math.min(-10, ...history.map((d) => d.drawdown_pct));
    const yDd = (pct: number) => ddTop + (Math.min(0, pct) / minDd) * H_DD;
    let ddPath = `M${xOf(0).toFixed(1)},${ddTop.toFixed(1)}`;
    for (let i = 0; i < n; i += step) {
      ddPath += `L${xOf(i).toFixed(1)},${yDd(history[i].drawdown_pct).toFixed(1)}`;
    }
    if ((n - 1) % step !== 0) {
      ddPath += `L${xOf(n - 1).toFixed(1)},${yDd(history[n - 1].drawdown_pct).toFixed(1)}`;
    }
    ddPath += `L${xOf(n - 1).toFixed(1)},${ddTop.toFixed(1)}Z`;

    // Rebalance markers on curve
    const markers: Array<{
      idx: number;
      x: number;
      y: number;
      category: ModelPortfolioEventCategory;
      ev: ModelPortfolioEvent;
    }> = [];
    for (let i = 0; i < n; i++) {
      const evs = eventsByDay.get(history[i].day);
      if (!evs || evs.length === 0) continue;
      // Pick highest priority event on that day
      const prio: ModelPortfolioEventCategory[] = [
        "stop_loss",
        "dd_brake",
        "event",
        "scheduled",
        "risk_adj",
      ];
      let chosen: ModelPortfolioEvent | null = null;
      for (const cat of prio) {
        if (!showMarkers[cat]) continue;
        const found = evs.find((e) => e.category === cat);
        if (found) {
          chosen = found;
          break;
        }
      }
      if (chosen) {
        markers.push({
          idx: i,
          x: xOf(i),
          y: yEq(eqModel[i]),
          category: chosen.category,
          ev: chosen,
        });
      }
    }

    // X date ticks
    const xTicks: Array<{ label: string; x: number }> = [];
    const tickCount = 6;
    for (let k = 0; k <= tickCount; k++) {
      const i = Math.round((k / tickCount) * (n - 1));
      xTicks.push({
        label: history[i].day.slice(0, n > 800 ? 4 : 7),
        x: xOf(i),
      });
    }

    return {
      n,
      baseEq,
      conePts,
      coneFwd,
      totalSlots,
      coneBand2s,
      coneBand1s,
      coneMedian,
      coneUnbraked1s,
      coneUnbrakedUpper,
      coneUnbrakedLower,
      ddStopY,
      ddRelY,
      eqModel,
      eqNostop,
      eqRsp,
      eqSpy,
      eq6040,
      eqEw3,
      pModel: makePath(eqModel),
      pNostop: makePath(eqNostop),
      pRsp: makePath(eqRsp),
      pSpy: makePath(eqSpy),
      p6040: makePath(eq6040),
      pEw3: makePath(eqEw3),
      yTicks,
      xTicks,
      wtTop,
      wtStep,
      barW,
      maxGross,
      ddTop,
      minDd,
      yDd,
      ddPath,
      markers,
      xOf,
      yEq,
    };
  }, [history, eventsByDay, scaleMode, showBenchmarks, showMarkers, forwardCone, showCone]);

  if (!computed) {
    return (
      <div className="h-64 flex items-center justify-center text-sm text-slate-500">
        Not enough history to plot.
      </div>
    );
  }

  const handleMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * W;
    const clamped = Math.max(0, Math.min(PLOT_W, relX - PAD_L));
    const idx = Math.round((clamped / PLOT_W) * computed.totalSlots);
    setHoverIdx(Math.min(computed.totalSlots, Math.max(0, idx)));
  };

  const gridColor = isDark ? "rgba(148,163,184,0.12)" : "rgba(100,116,139,0.14)";
  const textColor = isDark ? "#94a3b8" : "#64748b";
  const modelColor = isDark ? "#34d399" : "#059669";
  const coneAccent =
    forwardCone?.basis === "active_weights" ? modelColor : isDark ? "#38bdf8" : "#0284c7";
  const unbrakedStroke = isDark ? "#fbbf24" : "#d97706";

  const hoverIsCone =
    hoverIdx !== null && computed.conePts !== null && hoverIdx >= computed.n;
  const hoverConePt =
    hoverIsCone && computed.conePts
      ? computed.conePts[Math.min(computed.conePts.length - 1, hoverIdx - computed.n + 1)]
      : null;
  const hoverPt = hoverIdx !== null && hoverIdx < computed.n ? history[hoverIdx] : null;
  const hoverEvs = hoverPt ? eventsByDay.get(hoverPt.day) ?? [] : [];
  const hoverX = hoverIdx !== null ? computed.xOf(hoverIdx) : 0;
  const tooltipOnRight = hoverIdx !== null && hoverIdx < computed.totalSlots * 0.6;

  return (
    <div ref={containerRef} className="relative select-none">
      <svg
        viewBox={`0 0 ${W} ${TOTAL_H}`}
        className="w-full h-auto block"
        onMouseMove={handleMove}
        onMouseLeave={() => setHoverIdx(null)}
      >
        {/* Horizontal gridlines + Y labels for equity curve */}
        {computed.yTicks.map((t, i) => (
          <g key={i}>
            <line
              x1={PAD_L}
              x2={W - PAD_R}
              y1={t.y}
              y2={t.y}
              stroke={gridColor}
              strokeDasharray="3 3"
            />
            <text
              x={PAD_L - 8}
              y={t.y + 4}
              textAnchor="end"
              fontSize="10.5"
              fill={textColor}
            >
              {t.val >= 10 ? `${t.val.toFixed(1)}×` : `${t.val.toFixed(2)}×`}
            </text>
          </g>
        ))}

        {/* Benchmark lines */}
        {showBenchmarks.ew3 && (
          <path
            d={computed.pEw3}
            fill="none"
            stroke="#a855f7"
            strokeWidth="1.25"
            strokeOpacity="0.65"
            strokeDasharray="4 3"
          />
        )}
        {showBenchmarks.b6040 && (
          <path
            d={computed.p6040}
            fill="none"
            stroke="#64748b"
            strokeWidth="1.25"
            strokeOpacity="0.7"
            strokeDasharray="4 3"
          />
        )}
        {showBenchmarks.rsp && (
          <path
            d={computed.pRsp}
            fill="none"
            stroke="#0ea5e9"
            strokeWidth="1.4"
            strokeOpacity="0.8"
          />
        )}
        {showBenchmarks.spy && (
          <path
            d={computed.pSpy}
            fill="none"
            stroke="#f59e0b"
            strokeWidth="1.4"
            strokeOpacity="0.85"
          />
        )}
        {showBenchmarks.nostop && (
          <path
            d={computed.pNostop}
            fill="none"
            stroke={isDark ? "#94a3b8" : "#475569"}
            strokeWidth="1.35"
            strokeOpacity="0.75"
            strokeDasharray="2 2"
          />
        )}

        {/* Active Model equity curve */}
        <path
          d={computed.pModel}
          fill="none"
          stroke={modelColor}
          strokeWidth="2.2"
        />

        {/* Bottom-up 21d Forward Portfolio Cone */}
        {computed.conePts && forwardCone && (
          <g>
            {/* Today divider */}
            <line
              x1={computed.xOf(computed.n - 1)}
              x2={computed.xOf(computed.n - 1)}
              y1={PAD_T}
              y2={computed.ddTop + H_DD}
              stroke={isDark ? "rgba(148,163,184,0.38)" : "rgba(71,85,105,0.32)"}
              strokeDasharray="3 3"
            />
            <text
              x={computed.xOf(computed.n - 1) + 4}
              y={PAD_T + 10}
              fontSize="9"
              fontWeight="600"
              fill={textColor}
            >
              +{forwardCone.horizon_days}d CONE
            </text>

            {/* Unbraked signal ±1σ ghost band when Cash due to DD brake / cooldown */}
            {computed.coneUnbraked1s && (
              <>
                <path d={computed.coneUnbraked1s} fill={unbrakedStroke} fillOpacity={isDark ? 0.11 : 0.1} />
                <path d={computed.coneUnbrakedUpper} fill="none" stroke={unbrakedStroke} strokeWidth="1" strokeDasharray="3 2" strokeOpacity="0.8" />
                <path d={computed.coneUnbrakedLower} fill="none" stroke={unbrakedStroke} strokeWidth="1" strokeDasharray="3 2" strokeOpacity="0.8" />
              </>
            )}

            {/* Active portfolio ±2σ & ±1σ fans */}
            <path d={computed.coneBand2s} fill={coneAccent} fillOpacity={isDark ? 0.12 : 0.1} />
            <path d={computed.coneBand1s} fill={coneAccent} fillOpacity={isDark ? 0.22 : 0.19} />
            <path
              d={computed.coneMedian}
              fill="none"
              stroke={coneAccent}
              strokeWidth="1.8"
              strokeDasharray="4 2"
            />

            {/* DD-brake guardrail levels inside forward cone window */}
            {computed.ddRelY !== null && (
              <line
                x1={computed.xOf(computed.n - 1)}
                x2={W - PAD_R}
                y1={computed.ddRelY}
                y2={computed.ddRelY}
                stroke="#10b981"
                strokeOpacity="0.55"
                strokeDasharray="3 3"
              />
            )}
            {computed.ddStopY !== null && (
              <line
                x1={computed.xOf(computed.n - 1)}
                x2={W - PAD_R}
                y1={computed.ddStopY}
                y2={computed.ddStopY}
                stroke="#f43f5e"
                strokeOpacity="0.6"
                strokeDasharray="3 2"
              />
            )}
          </g>
        )}

        {/* DD Brake & Stop-loss vertical exit lines */}
        {computed.markers
          .filter((m) => m.category === "dd_brake")
          .map((m) => (
            <line
              key={`vl-dd-${m.idx}`}
              x1={m.x}
              x2={m.x}
              y1={PAD_T}
              y2={computed.ddTop + H_DD}
              stroke="#f59e0b"
              strokeOpacity="0.16"
              strokeDasharray="2 3"
            />
          ))}
        {computed.markers
          .filter((m) => m.category === "stop_loss")
          .map((m) => (
            <line
              key={`vl-${m.idx}`}
              x1={m.x}
              x2={m.x}
              y1={PAD_T}
              y2={computed.ddTop + H_DD}
              stroke="#f43f5e"
              strokeOpacity="0.4"
              strokeDasharray="3 2"
            />
          ))}

        {/* Rebalance event markers on equity curve */}
        {computed.markers.map((m, mIdx) => {
          const dotColor = EVENT_CAT_STYLE[m.category].dot;
          if (m.category === "stop_loss") {
            const labelUp = mIdx % 2 === 0;
            const ly = labelUp ? Math.max(PAD_T + 10, m.y - 11) : Math.min(PAD_T + H_EQ - 6, m.y + 16);
            return (
              <g key={`mk-${m.idx}`}>
                <polygon
                  points={`${m.x},${m.y - 6.5} ${m.x + 6},${m.y} ${m.x},${m.y + 6.5} ${m.x - 6},${m.y}`}
                  fill={dotColor}
                  stroke={isDark ? "#131722" : "#ffffff"}
                  strokeWidth="1.4"
                />
                <text
                  x={m.x}
                  y={ly}
                  textAnchor="middle"
                  fontSize="9"
                  fontWeight="700"
                  fill={isDark ? "#fda4af" : "#be123c"}
                >
                  {`STOP ${m.ev.prev_asset}`}
                </text>
              </g>
            );
          }
          if (m.category === "dd_brake") {
            return (
              <polygon
                key={`mk-${m.idx}`}
                points={`${m.x},${m.y - 4.5} ${m.x + 4.5},${m.y + 3.5} ${m.x - 4.5},${m.y + 3.5}`}
                fill={dotColor}
                stroke={isDark ? "#131722" : "#ffffff"}
                strokeWidth="0.9"
              />
            );
          }
          return (
            <circle
              key={`mk-${m.idx}`}
              cx={m.x}
              cy={m.y}
              r={m.category === "scheduled" ? 2.6 : 1.7}
              fill={dotColor}
              fillOpacity={m.category === "scheduled" ? 0.85 : 0.45}
            />
          );
        })}

        {/* Strip 2: Stacked Allocation Timeline (up to 2.0x gross) */}
        <text
          x={PAD_L - 8}
          y={computed.wtTop + 12}
          textAnchor="end"
          fontSize="10"
          fill={textColor}
        >
          {computed.maxGross.toFixed(1)}×
        </text>
        <text
          x={PAD_L - 8}
          y={computed.wtTop + H_WT - 2}
          textAnchor="end"
          fontSize="10"
          fill={textColor}
        >
          0×
        </text>
        <rect
          x={PAD_L}
          y={computed.wtTop}
          width={PLOT_W}
          height={H_WT}
          fill={isDark ? "rgba(15,23,42,0.5)" : "rgba(241,245,249,0.7)"}
        />
        {history.map((d, i) => {
          if (i % computed.wtStep !== 0) return null;
          const x = computed.xOf(i);
          const scale = H_WT / computed.maxGross;
          let yCur = computed.wtTop + H_WT;
          const segs: Array<[string, number, string]> = [
            ["rsp", Math.max(0, d.w_rsp), ASSET_META.RSP.color],
            ["gld", Math.max(0, d.w_gld), ASSET_META.GLD.color],
            ["tlt", Math.max(0, d.w_tlt), ASSET_META.TLT.color],
            ["xle", Math.max(0, d.w_xle ?? 0), ASSET_META.XLE.color],
          ];
          return (
            <g key={`wt-${i}`}>
              {segs.map(([k, w, col]) => {
                if (w <= 0.01) return null;
                const h = w * scale;
                yCur -= h;
                return (
                  <rect
                    key={k}
                    x={x}
                    y={yCur}
                    width={computed.barW}
                    height={h}
                    fill={col}
                    fillOpacity="0.82"
                  />
                );
              })}
            </g>
          );
        })}
        {/* 1.0x reference line in allocation strip */}
        <line
          x1={PAD_L}
          x2={W - PAD_R}
          y1={computed.wtTop + H_WT - (1.0 / computed.maxGross) * H_WT}
          y2={computed.wtTop + H_WT - (1.0 / computed.maxGross) * H_WT}
          stroke={isDark ? "rgba(255,255,255,0.35)" : "rgba(15,23,42,0.3)"}
          strokeDasharray="3 3"
        />
        <text
          x={PAD_L + 6}
          y={computed.wtTop + 12}
          fontSize="9.5"
          fill={textColor}
        >
          ALLOCATION (GROSS LEVERAGE · DASHED = 1.0×)
        </text>

        {/* Strip 3: Drawdown % */}
        <line
          x1={PAD_L}
          x2={W - PAD_R}
          y1={computed.ddTop}
          y2={computed.ddTop}
          stroke={gridColor}
        />
        <line
          x1={PAD_L}
          x2={W - PAD_R}
          y1={computed.yDd(-8.7)}
          y2={computed.yDd(-8.7)}
          stroke="#10b981"
          strokeOpacity="0.45"
          strokeDasharray="3 3"
        />
        <line
          x1={PAD_L}
          x2={W - PAD_R}
          y1={computed.yDd(-12.76)}
          y2={computed.yDd(-12.76)}
          stroke="#f43f5e"
          strokeOpacity="0.55"
          strokeDasharray="4 2"
        />
        <line
          x1={PAD_L}
          x2={W - PAD_R}
          y1={computed.yDd(-15)}
          y2={computed.yDd(-15)}
          stroke="#f59e0b"
          strokeOpacity="0.3"
          strokeDasharray="2 3"
        />
        <path
          d={computed.ddPath}
          fill="#f43f5e"
          fillOpacity={isDark ? "0.28" : "0.22"}
          stroke="#f43f5e"
          strokeWidth="1.2"
        />
        <text
          x={PAD_L - 8}
          y={computed.ddTop + 9}
          textAnchor="end"
          fontSize="10"
          fill={textColor}
        >
          0%
        </text>
        <text
          x={PAD_L - 8}
          y={computed.ddTop + H_DD}
          textAnchor="end"
          fontSize="10"
          fill={textColor}
        >
          {computed.minDd.toFixed(0)}%
        </text>
        <text
          x={PAD_L + 6}
          y={computed.ddTop + H_DD - 6}
          fontSize="9.5"
          fill={textColor}
        >
          DRAWDOWN (ROSE = -12.76% STOP · GREEN = -8.70% RELEASE · AMBER = -15%)
        </text>

        {/* X axis ticks */}
        {computed.xTicks.map((t, i) => (
          <text
            key={i}
            x={t.x}
            y={computed.ddTop + H_DD + 18}
            textAnchor={i === 0 ? "start" : i === computed.xTicks.length - 1 ? "end" : "middle"}
            fontSize="10.5"
            fill={textColor}
          >
            {t.label}
          </text>
        ))}

        {/* Hover crosshair */}
        {hoverIdx !== null && (
          <g>
            <line
              x1={hoverX}
              x2={hoverX}
              y1={PAD_T}
              y2={computed.ddTop + H_DD}
              stroke={isDark ? "rgba(226,232,240,0.45)" : "rgba(30,41,59,0.35)"}
              strokeWidth="1"
            />
            <circle
              cx={hoverX}
              cy={computed.yEq(
                hoverConePt
                  ? hoverConePt.median / computed.baseEq
                  : computed.eqModel[Math.min(computed.n - 1, hoverIdx)]
              )}
              r={4.2}
              fill={hoverConePt ? coneAccent : modelColor}
              stroke={isDark ? "#131722" : "#ffffff"}
              strokeWidth="1.5"
            />
          </g>
        )}
      </svg>

      {/* Floating hover tooltip */}
      {hoverConePt && forwardCone && (
        <div
          className={`pointer-events-none absolute top-3 z-20 w-64 rounded-lg border border-slate-200 dark:border-slate-700 bg-white/95 dark:bg-[#0f1420]/95 p-3 shadow-lg backdrop-blur text-xs space-y-1.5 ${
            tooltipOnRight ? "right-4" : "left-16"
          }`}
        >
          <div className="flex items-center justify-between font-semibold text-slate-900 dark:text-slate-100">
            <span>{hoverConePt.day} (est.)</span>
            <span className="text-sky-600 dark:text-sky-400">
              {(hoverConePt.median / computed.baseEq).toFixed(2)}×
            </span>
          </div>
          <div className="text-[10.5px] text-slate-500 dark:text-slate-400">
            {forwardCone.basis_label} · {forwardCone.ann_vol_pct.toFixed(1)}% ann vol
          </div>
          <div className="grid grid-cols-2 gap-x-3 gap-y-0.5 text-[11px] text-slate-600 dark:text-slate-300">
            <span>±1σ range:</span>
            <span className="text-right font-mono">
              {(hoverConePt.lower_1s / computed.baseEq).toFixed(2)}–{(hoverConePt.upper_1s / computed.baseEq).toFixed(2)}×
            </span>
            <span>±2σ range:</span>
            <span className="text-right font-mono">
              {(hoverConePt.lower_2s / computed.baseEq).toFixed(2)}–{(hoverConePt.upper_2s / computed.baseEq).toFixed(2)}×
            </span>
            {hoverConePt.unbraked_lower_1s !== null && hoverConePt.unbraked_upper_1s !== null && (
              <>
                <span className="text-amber-600 dark:text-amber-400">If re-entered ±1σ:</span>
                <span className="text-right font-mono text-amber-600 dark:text-amber-400">
                  {(hoverConePt.unbraked_lower_1s / computed.baseEq).toFixed(2)}–{(hoverConePt.unbraked_upper_1s / computed.baseEq).toFixed(2)}×
                </span>
              </>
            )}
          </div>
        </div>
      )}

      {hoverPt && hoverIdx !== null && (
        <div
          className={`pointer-events-none absolute top-3 z-20 w-64 rounded-lg border border-slate-200 dark:border-slate-700 bg-white/95 dark:bg-[#0f1420]/95 p-3 shadow-lg backdrop-blur text-xs space-y-1.5 ${
            tooltipOnRight ? "right-4" : "left-16"
          }`}
        >
          <div className="flex items-center justify-between font-semibold text-slate-900 dark:text-slate-100">
            <span>{hoverPt.day}</span>
            <span className="text-emerald-600 dark:text-emerald-400">
              {computed.eqModel[hoverIdx].toFixed(2)}×
            </span>
          </div>
          <div className="grid grid-cols-2 gap-x-3 gap-y-0.5 text-[11px] text-slate-600 dark:text-slate-300">
            <span>Drawdown:</span>
            <span className="text-right font-mono text-rose-600 dark:text-rose-400">
              {hoverPt.drawdown_pct.toFixed(1)}%
            </span>
            <span>RSP B&amp;H:</span>
            <span className="text-right font-mono">
              {computed.eqRsp[hoverIdx].toFixed(2)}×
            </span>
            <span>SPY B&amp;H:</span>
            <span className="text-right font-mono">
              {computed.eqSpy[hoverIdx].toFixed(2)}×
            </span>
            <span>Monthly No-Stop:</span>
            <span className="text-right font-mono">
              {computed.eqNostop[hoverIdx].toFixed(2)}×
            </span>
            <span>PE_50 (RSP 2Y):</span>
            <span className="text-right font-mono">
              {hoverPt.pe50_rsp_pct !== null ? `${hoverPt.pe50_rsp_pct.toFixed(0)}th pct` : "—"}
            </span>
          </div>
          <div className="pt-1 border-t border-slate-200 dark:border-slate-800 text-[11px] text-slate-700 dark:text-slate-200 font-mono">
            {fmtWeightsShort({
              RSP: hoverPt.w_rsp * 100,
              GLD: hoverPt.w_gld * 100,
              TLT: hoverPt.w_tlt * 100,
              XLE: (hoverPt.w_xle ?? 0) * 100,
              Cash: hoverPt.w_cash * 100,
            })}
          </div>
          {hoverEvs.length > 0 && (
            <div className="pt-1 border-t border-slate-200 dark:border-slate-800 space-y-1">
              {hoverEvs.slice(0, 2).map((ev, i) => (
                <div key={i} className="text-[11px] flex flex-col">
                  <span className="font-semibold text-slate-900 dark:text-slate-100">
                    Rebalance: {ev.trigger}
                  </span>
                  <span className="text-slate-500 dark:text-slate-400">
                    {ev.prev_asset} → {ev.next_asset} ({ev.turnover_pct.toFixed(0)}% turn)
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function DriftSparkline({
  points,
  getVal,
  title,
  refLines,
  color,
  isDark,
  fmt,
}: {
  points: ModelPortfolioDriftPoint[];
  getVal: (p: ModelPortfolioDriftPoint) => number | null;
  title: string;
  refLines: Array<{ y: number; color: string; label: string }>;
  color: string;
  isDark: boolean;
  fmt: (v: number) => string;
}) {
  const valid = points
    .map((p, idx) => ({ idx, day: p.day, v: getVal(p) }))
    .filter((d): d is { idx: number; day: string; v: number } => d.v !== null);
  if (valid.length < 2) {
    return (
      <div className="h-28 flex items-center justify-center text-[11px] text-slate-400">
        Insufficient history
      </div>
    );
  }
  const W = 440;
  const H = 104;
  const PL = 36;
  const PR = 10;
  const PT = 14;
  const PB = 18;
  const PW = W - PL - PR;
  const PH = H - PT - PB;
  const allY = [...valid.map((d) => d.v), ...refLines.map((r) => r.y)];
  const yMin = Math.min(...allY);
  const yMax = Math.max(...allY);
  const pad = Math.max((yMax - yMin) * 0.12, 1e-4);
  const lo = yMin - pad;
  const hi = yMax + pad;
  const xOf = (i: number) => PL + (i / Math.max(points.length - 1, 1)) * PW;
  const yOf = (v: number) => PT + PH - ((v - lo) / Math.max(hi - lo, 1e-6)) * PH;
  const path = valid
    .map((d, k) => `${k === 0 ? "M" : "L"}${xOf(d.idx).toFixed(1)},${yOf(d.v).toFixed(1)}`)
    .join("");
  const last = valid[valid.length - 1];
  const txtCol = isDark ? "#94a3b8" : "#64748b";

  return (
    <div className="rounded-lg border border-slate-200/80 dark:border-slate-800 bg-slate-50/50 dark:bg-[#0f1420] p-2.5">
      <div className="flex items-center justify-between text-[11px] mb-1">
        <span className="font-medium text-slate-700 dark:text-slate-200">{title}</span>
        <span className="font-mono font-semibold" style={{ color }}>
          {fmt(last.v)}
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto block">
        {refLines.map((r, i) => (
          <g key={i}>
            <line
              x1={PL}
              x2={W - PR}
              y1={yOf(r.y)}
              y2={yOf(r.y)}
              stroke={r.color}
              strokeOpacity="0.55"
              strokeDasharray="3 3"
            />
            <text
              x={PL - 4}
              y={yOf(r.y) + 3}
              textAnchor="end"
              fontSize="8.5"
              fill={r.color}
            >
              {r.label}
            </text>
          </g>
        ))}
        <path d={path} fill="none" stroke={color} strokeWidth="1.6" />
        <circle cx={xOf(last.idx)} cy={yOf(last.v)} r={2.8} fill={color} />
        <text x={PL} y={H - 4} fontSize="8.5" fill={txtCol}>
          {valid[0].day.slice(0, 7)}
        </text>
        <text x={W - PR} y={H - 4} textAnchor="end" fontSize="8.5" fill={txtCol}>
          {last.day.slice(0, 7)}
        </text>
      </svg>
    </div>
  );
}

const DRIFT_BADGE_STYLE: Record<DriftStatus, { label: string; cls: string }> = {
  healthy: {
    label: "Healthy",
    cls: "border-emerald-500/35 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300",
  },
  warning: {
    label: "Watch",
    cls: "border-amber-500/40 bg-amber-500/15 text-amber-700 dark:text-amber-300",
  },
  critical: {
    label: "Review",
    cls: "border-rose-500/40 bg-rose-500/15 text-rose-700 dark:text-rose-300",
  },
};

export default function ModelPortfolioTab() {
  const isDark = usePrefersDark();
  const [data, setData] = useState<ModelPortfolioResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [range, setRange] = useState<RangeId>("MAX");
  const [scaleMode, setScaleMode] = useState<"log" | "linear">("log");
  const [showCone, setShowCone] = useState(true);
  const [showSources, setShowSources] = useState(false);
  const [showDrift, setShowDrift] = useState(false);
  const [eventFilter, setEventFilter] = useState<EventFilterId>("all");

  const [showBenchmarks, setShowBenchmarks] = useState<Record<string, boolean>>({
    nostop: true,
    rsp: true,
    spy: true,
    b6040: false,
    ew3: false,
  });

  const [showMarkers, setShowMarkers] = useState<
    Record<ModelPortfolioEventCategory, boolean>
  >({
    stop_loss: true,
    dd_brake: true,
    scheduled: true,
    risk_adj: false,
    event: true,
  });

  useEffect(() => {
    let active = true;
    setLoading(true);
    api
      .getModelPortfolioOverview()
      .then((res) => {
        if (active) {
          setData(res);
          setError(null);
        }
      })
      .catch((err) => {
        if (active) {
          setError(err instanceof Error ? err.message : "Failed to load Model Portfolio");
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const visibleHistory = useMemo(() => {
    if (!data || data.history.length === 0) return [];
    if (range === "YTD") {
      const yearPrefix = data.history[data.history.length - 1].day.slice(0, 4);
      const ytd = data.history.filter((p) => p.day.startsWith(yearPrefix));
      return ytd.length >= 2 ? ytd : data.history.slice(-2);
    }
    const n = RANGE_DAYS[range];
    if (n >= data.history.length) return data.history;
    return data.history.slice(data.history.length - n);
  }, [data, range]);

  const coneAllowed = range === "YTD" || range === "1Y" || range === "3Y";

  const eventsByDay = useMemo(() => {
    const map = new Map<string, ModelPortfolioEvent[]>();
    if (!data) return map;
    for (const ev of data.events) {
      const list = map.get(ev.date);
      if (list) list.push(ev);
      else map.set(ev.date, [ev]);
    }
    return map;
  }, [data]);

  const eventCounts = useMemo(() => {
    const counts: Record<EventFilterId, number> = {
      all: 0,
      stop_loss: 0,
      dd_brake: 0,
      scheduled: 0,
      risk_adj: 0,
      event: 0,
    };
    if (!data) return counts;
    counts.all = data.events.length;
    for (const ev of data.events) {
      counts[ev.category] = (counts[ev.category] ?? 0) + 1;
    }
    return counts;
  }, [data]);

  const filteredEvents = useMemo(() => {
    if (!data) return [];
    const list =
      eventFilter === "all"
        ? data.events
        : data.events.filter((e) => e.category === eventFilter);
    return [...list].reverse().slice(0, 200);
  }, [data, eventFilter]);

  if (loading) {
    return (
      <div className="py-24 flex justify-center">
        <LoadingSpinner label="Loading Model Portfolio…" />
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-6 text-sm text-rose-700 dark:text-rose-300">
        {error ?? "Model Portfolio data unavailable."}
      </div>
    );
  }

  const mAll = data.metrics_2008_2026;
  const m15 = data.metrics_2015_2026;
  const m08 = data.metrics_2008_2016;
  const m17 = data.metrics_2017_2026;
  const bNoStop = data.benchmarks_2008_2026.monthly_no_stop;
  const bRsp = data.benchmarks_2008_2026.rsp_bh;
  const bSpy = data.benchmarks_2008_2026.spy_bh;

  const isCritical = data.staleness_severity === "critical";
  const bannerClasses = data.has_stale_data
    ? isCritical
      ? "border-rose-500/40 bg-rose-500/10 text-rose-800 dark:text-rose-200"
      : "border-amber-500/40 bg-amber-500/10 text-amber-800 dark:text-amber-200"
    : "border-emerald-500/30 bg-emerald-500/10 text-emerald-800 dark:text-emerald-200";

  return (
    <div className="space-y-5">
      {/* Header */}
      <div>
        <div className="flex flex-wrap items-center gap-2">
          <h1 className="text-xl font-bold tracking-tight text-slate-900 dark:text-slate-100">
            Model Portfolio
          </h1>
          <span className="inline-flex items-center gap-1 rounded-full border border-sky-500/30 bg-sky-500/10 px-2.5 py-0.5 text-[11px] font-medium text-sky-700 dark:text-sky-300">
            <Clock className="h-3 w-3 text-sky-500" />
            <span>
              Valid as of <strong className="font-mono">{data.valid_from_date}</strong>
            </span>
          </span>
          <span className="inline-flex items-center gap-1 rounded-full border border-slate-300 dark:border-slate-700 bg-slate-100 dark:bg-slate-800/70 px-2.5 py-0.5 text-[11px] font-medium text-slate-700 dark:text-slate-300">
            <Database className="h-3 w-3 text-slate-400" />
            <span>
              Next sched: <strong className="font-mono">{data.next_scheduled_rebalance}</strong>
            </span>
          </span>
          {data.allocation_gate && (
            <span
              className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${
                data.allocation_gate.active_mode === "TOP2"
                  ? "border-sky-500/35 bg-sky-500/10 text-sky-700 dark:text-sky-300"
                  : "border-amber-500/35 bg-amber-500/10 text-amber-700 dark:text-amber-300"
              }`}
            >
              Gate: {data.allocation_gate.active_mode}
            </span>
          )}
          <span className="rounded-full border border-rose-500/30 bg-rose-500/10 px-2.5 py-0.5 text-[11px] font-semibold text-rose-700 dark:text-rose-300">
            Trail -10% Stop Active
          </span>
          <span className="rounded-full border border-slate-300 dark:border-slate-700 bg-slate-100 dark:bg-slate-800/70 px-2.5 py-0.5 text-[11px] font-mono text-slate-600 dark:text-slate-300">
            {data.model_version}
          </span>
        </div>
        <p className="text-sm text-slate-500 dark:text-slate-400 mt-1">
          {data.rebalance_rule}. Equal-weight S&amp;P 500 (RSP) version for simple 3-ETF execution.
        </p>
      </div>

      {/* Prominent Educational / Legal Disclaimer */}
      <section className="rounded-xl border border-slate-300/80 dark:border-slate-700/80 bg-slate-100/80 dark:bg-[#0f1420] px-3.5 py-2.5 text-[11px] leading-relaxed text-slate-600 dark:text-slate-400 flex items-start gap-2.5">
        <Scale className="h-4 w-4 text-slate-500 dark:text-slate-400 shrink-0 mt-0.5" />
        <p>
          <strong className="text-slate-800 dark:text-slate-200">
            Educational &amp; Research Disclaimer — Not Investment Advice:
          </strong>{" "}
          This page is a personal quantitative research experiment provided strictly for
          informational and educational purposes. Nothing here constitutes financial,
          investment, trading, tax, or legal advice, nor a recommendation or solicitation to
          buy, sell, or hold any security. All backtest figures are hypothetical, subject to
          selection bias, and do not guarantee future results. Leveraged ETF/margin exposure
          (up to 2.0×) carries substantial risk of loss, including losses exceeding initial
          capital. Market data may be delayed, inaccurate, or stale. Always consult a
          licensed financial advisor before making investment decisions; you assume full
          responsibility for your own trades.
        </p>
      </section>

      {/* Stale-Data Warning / Data Freshness Banner */}
      <section className={`rounded-xl border p-3.5 ${bannerClasses}`}>
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div className="flex items-start gap-2.5">
            {data.has_stale_data ? (
              isCritical ? (
                <ShieldAlert className="h-4.5 w-4.5 shrink-0 mt-0.5" />
              ) : (
                <AlertTriangle className="h-4.5 w-4.5 shrink-0 mt-0.5" />
              )
            ) : (
              <CheckCircle2 className="h-4.5 w-4.5 shrink-0 mt-0.5" />
            )}
            <div className="text-xs space-y-1">
              <div className="font-semibold">
                {data.has_stale_data
                  ? data.last_sync_status === "error"
                    ? "Daily Sync Error & Data Warning"
                    : data.stale_count > 0
                      ? `Stale Data Warning (${data.stale_count} overdue feed${data.stale_count === 1 ? "" : "s"})`
                      : data.last_sync_status === "partial"
                        ? "Data & Sync Health Warning"
                        : `Stale Data Warning`
                  : `All ${data.data_sources.length} upstream data feeds fresh`}
                <span className="ml-2 font-normal opacity-80">
                  As of {data.as_of_date} ({data.as_of_age_days}d old)
                </span>
              </div>
              {data.stale_warnings.length > 0 && (
                <ul className="list-disc pl-4 space-y-0.5 opacity-95">
                  {data.stale_warnings.map((w, i) => (
                    <li key={i}>{w}</li>
                  ))}
                </ul>
              )}
            </div>
          </div>

          <button
            type="button"
            onClick={() => setShowSources((s) => !s)}
            className="inline-flex items-center gap-1 self-start sm:self-center rounded-lg border border-current/25 px-2.5 py-1 text-[11px] font-medium hover:bg-black/5 dark:hover:bg-white/5 transition shrink-0"
          >
            {showSources ? (
              <ChevronDown className="h-3.5 w-3.5" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5" />
            )}
            <span>Feed health ({data.data_sources.length})</span>
          </button>
        </div>

        {showSources && (
          <div className="mt-3 pt-3 border-t border-current/15 space-y-3 overflow-x-auto">
            {/* Daily sync health diagnostics */}
            <div className="rounded-lg border border-current/15 bg-black/5 dark:bg-white/5 p-2.5 text-xs space-y-1.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="font-semibold">
                  Daily Inference Sync Status:{" "}
                  <span
                    className={
                      data.last_sync_status === "error"
                        ? "text-rose-700 dark:text-rose-300 uppercase"
                        : data.last_sync_status === "partial"
                          ? "text-amber-700 dark:text-amber-300 uppercase"
                          : "text-emerald-700 dark:text-emerald-300 uppercase"
                    }
                  >
                    {data.last_sync_status ?? "unknown"}
                  </span>
                </div>
                {data.last_sync_at && (
                  <span className="font-mono text-[11px] opacity-75">
                    Last run: {new Date(data.last_sync_at).toLocaleString()}
                  </span>
                )}
              </div>
              {data.last_sync_error && (
                <div className="rounded bg-rose-500/15 border border-rose-500/30 px-2.5 py-1.5 font-mono text-[11px] text-rose-900 dark:text-rose-200 break-words">
                  {data.last_sync_error}
                </div>
              )}
              {(data.last_failed_feeds?.length ?? 0) > 0 && (
                <div className="text-[11px] space-y-0.5">
                  <div className="font-medium opacity-90">
                    Failed feed fetches ({data.last_failed_feeds!.length}):
                  </div>
                  <div className="font-mono text-[10.5px] opacity-80 break-words">
                    {data.last_failed_feeds!.join(" · ")}
                  </div>
                </div>
              )}
              {(data.last_missing_features_count ?? 0) > 0 && (
                <div className="text-[11px] opacity-90">
                  Missing features on latest day:{" "}
                  <span className="font-mono font-semibold">{data.last_missing_features_count}</span>
                </div>
              )}
            </div>

            <table className="w-full text-xs">
              <thead>
                <tr className="text-left opacity-75 border-b border-current/10">
                  <th className="py-1.5 pr-3 font-medium">Group</th>
                  <th className="py-1.5 pr-3 font-medium">Data Source</th>
                  <th className="py-1.5 pr-3 font-medium">Snapshot Date</th>
                  <th className="py-1.5 pr-3 font-medium">Live DB Date</th>
                  <th className="py-1.5 pr-3 font-medium text-right">Age / Max</th>
                  <th className="py-1.5 font-medium text-right">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-current/10">
                {data.data_sources.map((s) => (
                  <tr key={s.source_id}>
                    <td className="py-1.5 pr-3 opacity-80 whitespace-nowrap">{s.group}</td>
                    <td className="py-1.5 pr-3 font-medium">{s.label}</td>
                    <td className="py-1.5 pr-3 font-mono whitespace-nowrap">{s.last_date}</td>
                    <td className="py-1.5 pr-3 font-mono whitespace-nowrap">
                      {s.live_db_date ? (
                        <span className="text-sky-700 dark:text-sky-300">{s.live_db_date}</span>
                      ) : (
                        <span className="opacity-50">—</span>
                      )}
                    </td>
                    <td className="py-1.5 pr-3 font-mono text-right whitespace-nowrap">
                      {s.age_days}d / {s.max_age_days}d
                    </td>
                    <td className="py-1.5 text-right whitespace-nowrap">
                      <span
                        className={`inline-flex rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide ${
                          s.is_stale
                            ? "bg-rose-500/20 text-rose-800 dark:text-rose-200"
                            : "bg-emerald-500/20 text-emerald-800 dark:text-emerald-200"
                        }`}
                      >
                        {s.status}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Unified Target Allocation, Signals & Trailing Stops Table */}
      {(() => {
        const ts = data.active_trailing_stops;
        const totalPct = Math.max(
          100,
          Object.values(data.current_weights_pct).reduce((acc, v) => acc + Math.max(0, v), 0)
        );
        const refBySym = new Map(
          (ts?.reference_levels ?? []).map((r) => [r.symbol, r])
        );
        const diagBySym = new Map(
          data.asset_diagnostics.map((d) => [d.symbol, d])
        );

        return (
          <section className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-4 space-y-3.5">
            {/* Header & compact risk/portfolio summary pills */}
            <div className="flex flex-col lg:flex-row lg:items-start lg:justify-between gap-3">
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <ShieldCheck className="h-4.5 w-4.5 text-rose-500 shrink-0" />
                  <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                    Target Allocation, Signals &amp; Trailing Stops ({data.as_of_date})
                  </h2>
                  <span className="inline-flex items-center rounded-full border border-slate-300 dark:border-slate-700 bg-slate-100 dark:bg-slate-800 px-2.5 py-0.5 text-[11px] font-semibold text-slate-700 dark:text-slate-200">
                    {data.current_regime_label}
                  </span>
                </div>
                <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
                  Valid from <span className="font-mono font-medium">{data.valid_from_date}</span>{" "}
                  (executed next open). Gated Top-2 holds top 2 positive core ETFs when their 126d
                  corr ≤ +0.10 and CPI isn&apos;t &gt;3% &amp; rising; otherwise concentrates in #1.
                  Low PE_50 boosts sizing up to 1.30×; high PE_50 cuts to 0.70×. Trailing stop:{" "}
                  <strong>-{ts ? ts.stop_loss_pct.toFixed(0) : 10}%</strong> from highest close
                  since entry ({ts ? ts.stop_cooldown_days : 10}d cooldown).
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-1.5 text-[11px] shrink-0">
                <span className="inline-flex items-center gap-1 rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0f1420] px-2.5 py-1">
                  <span className="text-slate-500 dark:text-slate-400">Gross</span>
                  <strong className="font-mono text-slate-900 dark:text-slate-100">
                    {data.current_gross_leverage.toFixed(2)}×
                  </strong>
                </span>
                <span className="inline-flex items-center gap-1 rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0f1420] px-2.5 py-1">
                  <span className="text-slate-500 dark:text-slate-400">Margin</span>
                  <strong className="font-mono text-slate-900 dark:text-slate-100">
                    {data.current_borrowed_pct.toFixed(1)}%
                  </strong>
                </span>
                <span className="inline-flex items-center gap-1 rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0f1420] px-2.5 py-1">
                  <span className="text-slate-500 dark:text-slate-400">252d DD</span>
                  <strong className="font-mono text-rose-600 dark:text-rose-400">
                    {data.current_rolling_dd_pct.toFixed(2)}%
                  </strong>
                </span>
                {ts && (
                  <>
                    <span
                      className={`inline-flex items-center rounded-full border px-2.5 py-1 font-semibold ${
                        ts.dd_brake_active
                          ? "border-amber-500/40 bg-amber-500/15 text-amber-700 dark:text-amber-300"
                          : "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                      }`}
                    >
                      DD Brake: {ts.dd_brake_active ? "ACTIVE" : "Standby"} (
                      -{ts.dd_brake_trigger_pct.toFixed(2)}%
                      {ts.dd_brake_release_pct !== null
                        ? ` / rel -${ts.dd_brake_release_pct.toFixed(2)}%`
                        : ""}
                      )
                    </span>
                    <span
                      className={`inline-flex items-center rounded-full border px-2.5 py-1 font-semibold ${
                        ts.stop_cooldown_days_remaining > 0
                          ? "border-rose-500/40 bg-rose-500/15 text-rose-700 dark:text-rose-300"
                          : "border-slate-300 dark:border-slate-700 bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300"
                      }`}
                    >
                      Cooldown:{" "}
                      {ts.stop_cooldown_days_remaining > 0
                        ? `${ts.stop_cooldown_days_remaining}d left`
                        : "Clear"}
                    </span>
                  </>
                )}
              </div>
            </div>

            {/* Stage 12 Gated Top-2 Status Strip */}
            {data.allocation_gate && (
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-[#0f1420] px-3 py-2 text-[11px]">
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                  <span className="font-semibold text-slate-800 dark:text-slate-200">
                    Stage 12 Gate ({data.allocation_gate.rule_name}):
                  </span>
                  <span
                    className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[10px] font-bold ${
                      data.allocation_gate.active_mode === "TOP2"
                        ? "border-sky-500/35 bg-sky-500/15 text-sky-700 dark:text-sky-300"
                        : "border-amber-500/40 bg-amber-500/15 text-amber-700 dark:text-amber-300"
                    }`}
                  >
                    {data.allocation_gate.active_mode === "TOP2"
                      ? "TOP-2 DIVERSIFY"
                      : "SINGLE FOCUS"}
                  </span>
                  <span className="font-mono text-slate-600 dark:text-slate-300">
                    {data.allocation_gate.pair_symbols.join("/")} 126d corr{" "}
                    <strong
                      className={
                        data.allocation_gate.pair_corr_triggered
                          ? "text-amber-700 dark:text-amber-300"
                          : "text-emerald-600 dark:text-emerald-400"
                      }
                    >
                      {data.allocation_gate.pair_corr_126 >= 0 ? "+" : ""}
                      {data.allocation_gate.pair_corr_126.toFixed(3)}
                    </strong>{" "}
                    (max +{data.allocation_gate.pair_corr_threshold.toFixed(2)})
                  </span>
                  <span className="font-mono text-slate-600 dark:text-slate-300">
                    CPI{" "}
                    <strong
                      className={
                        data.allocation_gate.cpi_gate_triggered
                          ? "text-amber-700 dark:text-amber-300"
                          : "text-emerald-600 dark:text-emerald-400"
                      }
                    >
                      {data.allocation_gate.cpi_yoy_pct.toFixed(1)}%
                    </strong>{" "}
                    (6m accel {data.allocation_gate.cpi_accel_6m_pct >= 0 ? "+" : ""}
                    {data.allocation_gate.cpi_accel_6m_pct.toFixed(1)}%)
                  </span>
                </div>
                <span className="font-mono text-[10.5px] text-slate-500 dark:text-slate-400">
                  History: {data.allocation_gate.single_mode_pct.toFixed(1)}% SINGLE /{" "}
                  {data.allocation_gate.top2_mode_pct.toFixed(1)}% TOP-2
                </span>
              </div>
            )}

            {/* Unified table */}
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="text-left text-slate-500 dark:text-slate-400 border-b border-slate-200 dark:border-slate-800">
                    <th className="py-2 pr-3 font-medium">Asset</th>
                    <th className="py-2 pr-3 font-medium">Target Weight</th>
                    <th className="py-2 pr-3 font-medium text-right">Last Close</th>
                    <th className="py-2 pr-3 font-medium text-right">Trail Stop (-10%)</th>
                    <th className="py-2 pr-3 font-medium text-right">Model Score</th>
                    <th className="py-2 pr-3 font-medium text-right">PE_50 Raw</th>
                    <th className="py-2 pr-3 font-medium text-right">2Y Pct</th>
                    <th className="py-2 pr-3 font-medium">Regime</th>
                    <th className="py-2 pr-3 font-medium text-right">PE Mult</th>
                    <th className="py-2 pr-3 font-medium text-right">Pred DSV</th>
                    <th className="py-2 font-medium">Guardrail Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                  {(["RSP", "GLD", "TLT", "XLE", "Cash"] as const).map((sym) => {
                    const pct = data.current_weights_pct[sym] ?? 0;
                    const meta = ASSET_META[sym];
                    const diag = diagBySym.get(sym);
                    const ref = refBySym.get(sym);
                    const isHeldStop = Boolean(
                      ts &&
                        ts.has_active_position &&
                        pct >= 5.0 &&
                        sym !== "Cash" &&
                        (ref?.status_note.startsWith("ACTIVE stop") ||
                          ts.active_asset === sym)
                    );
                    const rowStopMatch = ref?.status_note.match(/\$([0-9.]+)/);
                    const rowPeakMatch = ref?.status_note.match(/peak \$([0-9.]+)/);
                    const rowStopPx = rowStopMatch ? Number(rowStopMatch[1]) : ts?.stop_price ?? null;
                    const rowPeakPx = rowPeakMatch ? Number(rowPeakMatch[1]) : ts?.peak_price ?? null;

                    return (
                      <tr
                        key={sym}
                        className={pct >= 0.5 ? "bg-slate-50/60 dark:bg-slate-800/25" : ""}
                      >
                        <td className="py-2.5 pr-3 whitespace-nowrap">
                          <div className="flex items-center gap-2">
                            <span
                              className={`inline-flex rounded border px-1.5 py-0.5 font-mono text-[11px] font-semibold ${meta.pill}`}
                            >
                              {sym}
                            </span>
                            <span className="text-slate-600 dark:text-slate-400 text-[11px] hidden sm:inline">
                              {meta.label}
                            </span>
                          </div>
                        </td>
                        <td className="py-2.5 pr-3 whitespace-nowrap">
                          <div className="flex items-center gap-2">
                            <MiniPieSlice
                              pct={pct}
                              totalPct={totalPct}
                              color={meta.color}
                              isDark={isDark}
                            />
                            <span className="font-mono font-semibold text-slate-900 dark:text-slate-100">
                              {pct.toFixed(1)}%
                            </span>
                          </div>
                        </td>
                        <td className="py-2.5 pr-3 text-right font-mono text-slate-800 dark:text-slate-200 whitespace-nowrap">
                          {ref ? `$${ref.current_price.toFixed(2)}` : "—"}
                        </td>
                        <td className="py-2.5 pr-3 text-right font-mono whitespace-nowrap">
                          {isHeldStop && rowStopPx !== null ? (
                            <span
                              className="inline-flex items-center rounded-full border border-rose-500/35 bg-rose-500/10 px-2 py-0.5 text-[11px] font-bold text-rose-700 dark:text-rose-300"
                              title="Active -10% trailing stop from highest regular-session close since entry"
                            >
                              Active ${rowStopPx.toFixed(2)}
                              {rowPeakPx !== null ? ` ($${rowPeakPx.toFixed(2)})` : ""}
                            </span>
                          ) : (
                            <span className="text-slate-400">—</span>
                          )}
                        </td>
                        <td
                          className={`py-2.5 pr-3 text-right font-mono font-medium whitespace-nowrap ${
                            !diag
                              ? "text-slate-400"
                              : diag.model_score > 0
                              ? "text-emerald-600 dark:text-emerald-400"
                              : "text-rose-600 dark:text-rose-400"
                          }`}
                        >
                          {diag
                            ? `${diag.model_score >= 0 ? "+" : ""}${diag.model_score.toFixed(3)}`
                            : "—"}
                        </td>
                        <td className="py-2.5 pr-3 text-right font-mono text-slate-700 dark:text-slate-300 whitespace-nowrap">
                          {diag ? diag.pe50_raw.toFixed(3) : "—"}
                        </td>
                        <td className="py-2.5 pr-3 text-right font-mono text-slate-700 dark:text-slate-300 whitespace-nowrap">
                          {diag ? `${diag.pe50_pct_2y.toFixed(1)}%` : "—"}
                        </td>
                        <td className="py-2.5 pr-3 whitespace-nowrap">
                          {diag ? (
                            <PeRegimeBadge regime={diag.pe50_regime} />
                          ) : (
                            <span className="text-slate-400">—</span>
                          )}
                        </td>
                        <td className="py-2.5 pr-3 text-right font-mono font-medium text-slate-800 dark:text-slate-200 whitespace-nowrap">
                          {diag ? `${diag.pe50_multiplier.toFixed(2)}×` : "—"}
                        </td>
                        <td className="py-2.5 pr-3 text-right font-mono text-slate-700 dark:text-slate-300 whitespace-nowrap">
                          {diag ? `${diag.pred_downside_vol_pct.toFixed(1)}%` : "—"}
                        </td>
                        <td className="py-2.5 text-[11px] whitespace-nowrap text-slate-600 dark:text-slate-300">
                          {sym === "Cash" ? (
                            ts?.dd_brake_active ? (
                              <span className="inline-flex items-center rounded-full border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 text-[10px] font-semibold text-amber-700 dark:text-amber-300">
                                DD Brake Active ({ts.current_rolling_dd_pct.toFixed(2)}%)
                              </span>
                            ) : pct >= 0.5 ? (
                              "Defensive cash sleeve (3M T-bills)"
                            ) : (
                              "Standby"
                            )
                          ) : isHeldStop && ts ? (
                            <span className="font-mono text-rose-700 dark:text-rose-300 font-medium">
                              Entry ${ts.entry_price?.toFixed(2)} · Peak $
                              {ts.peak_price?.toFixed(2)} · Buffer +
                              {ts.distance_to_stop_pct?.toFixed(2)}%
                            </span>
                          ) : (
                            ref?.status_note ?? "—"
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {/* Active stop detail / Last exits / Schedule footer */}
            <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-2 pt-2.5 border-t border-slate-100 dark:border-slate-800 text-[11px] text-slate-500 dark:text-slate-400">
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
                {data.last_event && (
                  <span className="inline-flex items-center gap-1.5">
                    <span
                      className={`rounded-full border px-2 py-0.5 text-[10px] font-medium ${
                        EVENT_CAT_STYLE[data.last_event.category].badge
                      }`}
                    >
                      Last: {data.last_event.trigger}
                    </span>
                    <span className="font-mono text-slate-600 dark:text-slate-300">
                      {data.last_event.date} ({data.last_event.prev_asset} →{" "}
                      {data.last_event.next_asset})
                    </span>
                  </span>
                )}
                {ts?.last_stop_exit && (
                  <span className="font-mono text-rose-700 dark:text-rose-300">
                    Last TrailStop: {ts.last_stop_exit.date} {ts.last_stop_exit.asset} @ $
                    {ts.last_stop_exit.exit_price?.toFixed(2) ?? "—"} (
                    {ts.last_stop_exit.trigger})
                  </span>
                )}
                {ts?.last_dd_brake_exit && (
                  <span className="font-mono text-amber-700 dark:text-amber-300">
                    Last DD Brake: {ts.last_dd_brake_exit.date}{" "}
                    {ts.last_dd_brake_exit.prev_asset} → Cash
                  </span>
                )}
              </div>
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono shrink-0">
                <span>
                  Last sched: {data.last_scheduled_rebalance} · Next:{" "}
                  {data.next_scheduled_rebalance}
                </span>
              </div>
            </div>
            <div className="text-[10.5px] text-slate-400 dark:text-slate-500">
              {data.execution_assumptions} · Outer rose ring on pie slice indicates leveraged
              allocation (&gt;100% gross).
            </div>
          </section>
        );
      })()}

      {/* KPI Summary Cards */}
      <section className="grid grid-cols-2 lg:grid-cols-5 gap-3">
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-slate-500 dark:text-slate-400 font-medium">
            OOS Sortino (08–26)
          </div>
          <div className="text-2xl font-bold font-mono text-emerald-600 dark:text-emerald-400 mt-1">
            {mAll.sortino.toFixed(3)}
          </div>
          <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-1 font-mono">
            15–26: {m15.sortino.toFixed(2)} · 08–16: {m08.sortino.toFixed(2)} · 17–26: {m17.sortino.toFixed(2)}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-slate-500 dark:text-slate-400 font-medium">
            Sharpe Ratio
          </div>
          <div className="text-2xl font-bold font-mono text-slate-900 dark:text-slate-100 mt-1">
            {mAll.sharpe.toFixed(3)}
          </div>
          <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-1 font-mono">
            No-stop: {bNoStop.sharpe.toFixed(2)} · SPY: {bSpy.sharpe.toFixed(2)}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-slate-500 dark:text-slate-400 font-medium">
            CAGR (Net Costs)
          </div>
          <div className="text-2xl font-bold font-mono text-sky-600 dark:text-sky-400 mt-1">
            {fmtSignedPct(mAll.cagr_pct, 1)}
          </div>
          <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-1 font-mono">
            RSP: {bRsp.cagr_pct.toFixed(1)}% · SPY: {bSpy.cagr_pct.toFixed(1)}%
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-slate-500 dark:text-slate-400 font-medium flex items-center gap-1">
            <TrendingDown className="h-3.5 w-3.5 text-rose-500" />
            Max Drawdown
          </div>
          <div className="text-2xl font-bold font-mono text-rose-600 dark:text-rose-400 mt-1">
            {mAll.max_dd_pct.toFixed(1)}%
          </div>
          <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-1 font-mono">
            RSP: {bRsp.max_dd_pct.toFixed(1)}% · SPY: {bSpy.max_dd_pct.toFixed(1)}%
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-3.5 col-span-2 lg:col-span-1">
          <div className="text-[11px] uppercase tracking-wider text-slate-500 dark:text-slate-400 font-medium">
            Turnover &amp; Stops
          </div>
          <div className="text-2xl font-bold font-mono text-slate-900 dark:text-slate-100 mt-1">
            {mAll.ann_turnover.toFixed(1)}×
          </div>
          <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-1 font-mono">
            {data.stop_loss_events_count} stops / {data.total_rebalance_events} trades
          </div>
        </div>
      </section>

      {/* Interactive Historical Chart */}
      <section className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-4 space-y-3">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Historical Growth, Allocation &amp; Rebalance Markers
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Normalized to 1.0× at window start. Hover for weights, PE_50, and rebalance trigger details.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <SegmentedControl
              options={RANGE_OPTIONS}
              value={range}
              onChange={(v) => setRange(v as RangeId)}
            />
            <SegmentedControl
              options={SCALE_OPTIONS}
              value={scaleMode}
              onChange={(v) => setScaleMode(v as "log" | "linear")}
            />
          </div>
        </div>

        {/* Overlay & Marker Toggles */}
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-slate-500 dark:text-slate-400 mr-1 font-medium">
              Benchmarks:
            </span>
            {[
              { id: "nostop", label: "Monthly (No Stop)", color: "#64748b" },
              { id: "rsp", label: "RSP B&H", color: "#0ea5e9" },
              { id: "spy", label: "SPY B&H", color: "#f59e0b" },
              { id: "b6040", label: "60/40", color: "#64748b" },
              { id: "ew3", label: "EW-3", color: "#a855f7" },
            ].map((b) => {
              const on = showBenchmarks[b.id];
              return (
                <button
                  key={b.id}
                  type="button"
                  onClick={() =>
                    setShowBenchmarks((prev) => ({ ...prev, [b.id]: !prev[b.id] }))
                  }
                  className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 transition ${
                    on
                      ? "border-slate-400 dark:border-slate-600 bg-slate-100 dark:bg-slate-800 text-slate-800 dark:text-slate-100 font-medium"
                      : "border-slate-200 dark:border-slate-800 text-slate-400 dark:text-slate-500"
                  }`}
                >
                  <span
                    className="h-2 w-2 rounded-full"
                    style={{ backgroundColor: b.color, opacity: on ? 1 : 0.35 }}
                  />
                  {b.label}
                </button>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {data.forward_cone && coneAllowed && (
              <button
                type="button"
                onClick={() => setShowCone((prev) => !prev)}
                className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 transition mr-1 ${
                  showCone
                    ? "border-sky-500/40 bg-sky-500/10 text-sky-700 dark:text-sky-300 font-medium"
                    : "border-slate-200 dark:border-slate-800 text-slate-400 dark:text-slate-500"
                }`}
              >
                <span className="h-2 w-2 rounded-full bg-sky-500" style={{ opacity: showCone ? 1 : 0.35 }} />
                21d Cone
              </button>
            )}
            <span className="text-slate-500 dark:text-slate-400 mr-1 font-medium">
              Markers:
            </span>
            {(["stop_loss", "dd_brake", "scheduled", "risk_adj"] as const).map(
              (cat) => {
                const on = showMarkers[cat];
                const meta = EVENT_CAT_STYLE[cat];
                return (
                  <button
                    key={cat}
                    type="button"
                    onClick={() =>
                      setShowMarkers((prev) => ({ ...prev, [cat]: !prev[cat] }))
                    }
                    className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 transition ${
                      on
                        ? meta.badge + " font-medium"
                        : "border-slate-200 dark:border-slate-800 text-slate-400 dark:text-slate-500"
                    }`}
                  >
                    <span
                      className="h-2 w-2 rounded-full"
                      style={{ backgroundColor: meta.dot, opacity: on ? 1 : 0.3 }}
                    />
                    {meta.label}
                  </button>
                );
              }
            )}
          </div>
        </div>

        <ModelPortfolioChart
          history={visibleHistory}
          eventsByDay={eventsByDay}
          scaleMode={scaleMode}
          showBenchmarks={showBenchmarks}
          showMarkers={showMarkers}
          forwardCone={data.forward_cone}
          showCone={showCone && coneAllowed}
          isDark={isDark}
        />

        {data.forward_cone && showCone && coneAllowed && (
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] rounded-lg border border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-[#0f1420] px-3 py-1.5 text-slate-600 dark:text-slate-300">
            <span className="font-semibold text-slate-800 dark:text-slate-100">
              21d Cone (EWMA-126 cov · T-bill drift):
            </span>
            <span>
              {data.forward_cone.basis_label} · <strong className="font-mono">{data.forward_cone.ann_vol_pct.toFixed(1)}%</strong> ann vol · drift <strong className="font-mono">{data.forward_cone.daily_drift_ann_pct >= 0 ? "+" : ""}{data.forward_cone.daily_drift_ann_pct.toFixed(1)}%</strong>
            </span>
            {data.forward_cone.unbraked_label && data.forward_cone.unbraked_ann_vol_pct !== null && (
              <span className="inline-flex items-center gap-1.5 text-amber-700 dark:text-amber-300">
                <span className="h-0.5 w-3 border-t border-dashed border-amber-500 inline-block" />
                If re-entered ({data.forward_cone.unbraked_label}): <strong className="font-mono">{data.forward_cone.unbraked_ann_vol_pct.toFixed(1)}%</strong> ann vol (±1σ)
              </span>
            )}
          </div>
        )}
        {data.forward_cone && !coneAllowed && (
          <div className="text-[11px] text-slate-400 dark:text-slate-500">
            Switch to <strong>YTD</strong>, <strong>1Y</strong>, or <strong>3Y</strong> to view the bottom-up 21d forward portfolio cone.
          </div>
        )}

        {/* Asset Legend */}
        <div className="flex flex-wrap items-center gap-4 text-[11px] text-slate-500 dark:text-slate-400 pt-1 border-t border-slate-100 dark:border-slate-800">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-4 bg-emerald-500 inline-block" /> Model Portfolio (Stage 13 Gated Top-2 + DSV Floor)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rotate-45 bg-rose-500 inline-block" /> Trailing -10% Stop Exit ({data.stop_loss_events_count})
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 bg-amber-500 inline-block rounded-sm" /> DD Brake Exit ({data.dd_brake_events_count})
          </span>
          {(["RSP", "GLD", "TLT", "XLE"] as const).map((k) => (
            <span key={k} className="inline-flex items-center gap-1.5">
              <span
                className="h-2.5 w-2.5 rounded-sm inline-block"
                style={{ backgroundColor: ASSET_META[k].color }}
              />
              {k}
            </span>
          ))}
        </div>

        {/* All Historical Trailing-Stop Exits Strip */}
        {data.stop_exits && data.stop_exits.length > 0 && (
          <div className="pt-2 border-t border-slate-100 dark:border-slate-800 space-y-2">
            <div className="text-[11px] font-semibold uppercase tracking-wide text-rose-700 dark:text-rose-300">
              All {data.stop_exits.length} Historical -10% Trailing Stop Exits (2008–2026)
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2">
              {[...data.stop_exits]
                .sort((a, b) => b.date.localeCompare(a.date))
                .map((sx) => (
                <div
                  key={`${sx.date}-${sx.asset}`}
                  className="rounded-lg border border-rose-500/25 bg-rose-500/5 px-2.5 py-1.5 text-[11px] space-y-0.5"
                >
                  <div className="flex items-center justify-between font-mono font-semibold">
                    <span className="text-slate-800 dark:text-slate-100">{sx.date}</span>
                    <span className="text-rose-600 dark:text-rose-400">{sx.asset} → Cash</span>
                  </div>
                  <div className="flex items-center justify-between font-mono text-[10px] text-slate-600 dark:text-slate-400">
                    <span>{sx.trigger}</span>
                    <span>
                      {sx.exit_price !== null ? `$${sx.exit_price.toFixed(0)} · ` : ""}
                      {sx.prev_weight_pct.toFixed(0)}%
                    </span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </section>

      {/* Rebalancing Events Log */}
      <section className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Rebalancing Events Log
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Showing latest 200 matching events (newest first).
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-1">
            {(["all", "stop_loss", "dd_brake", "scheduled", "risk_adj"] as const).map(
              (f) => (
                <button
                  key={f}
                  type="button"
                  onClick={() => setEventFilter(f)}
                  className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium border transition ${
                    eventFilter === f
                      ? "border-sky-500/40 bg-sky-500/15 text-sky-700 dark:text-sky-300"
                      : "border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200"
                  }`}
                >
                  {f === "all" ? "All" : EVENT_CAT_STYLE[f].label} ({eventCounts[f]})
                </button>
              )
            )}
          </div>
        </div>

        <div className="max-h-[420px] overflow-y-auto overflow-x-auto">
          <table className="w-full text-xs">
            <thead className="sticky top-0 bg-white dark:bg-[#131722] border-b border-slate-200 dark:border-slate-800 text-left text-slate-500 dark:text-slate-400">
              <tr>
                <th className="py-2 pr-3 font-medium">Date</th>
                <th className="py-2 pr-3 font-medium">Trigger</th>
                <th className="py-2 pr-3 font-medium">Shift</th>
                <th className="py-2 pr-3 font-medium">New Weights</th>
                <th className="py-2 font-medium text-right">Turn</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60">
              {filteredEvents.map((ev, i) => (
                <tr key={`${ev.date}-${ev.trigger}-${i}`}>
                  <td className="py-1.5 pr-3 font-mono whitespace-nowrap text-slate-700 dark:text-slate-300">
                    {ev.date}
                  </td>
                  <td className="py-1.5 pr-3 whitespace-nowrap">
                    <span
                      className={`inline-flex rounded-full border px-2 py-0.5 text-[10px] font-medium ${
                        EVENT_CAT_STYLE[ev.category].badge
                      }`}
                    >
                      {ev.trigger}
                    </span>
                  </td>
                  <td className="py-1.5 pr-3 whitespace-nowrap font-mono text-slate-700 dark:text-slate-300">
                    {ev.prev_asset} → {ev.next_asset}
                  </td>
                  <td className="py-1.5 pr-3 whitespace-nowrap font-mono text-[11px] text-slate-600 dark:text-slate-400">
                    {fmtWeightsShort(ev.next_w)}
                  </td>
                  <td className="py-1.5 text-right font-mono text-slate-700 dark:text-slate-300">
                    {ev.turnover_pct.toFixed(0)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* How to Implement This Portfolio */}
      <section className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-4 space-y-3">
        <div className="flex items-center gap-2">
          <BookOpen className="h-4.5 w-4.5 text-sky-500 shrink-0" />
          <div>
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              How to Implement This Model Portfolio (Educational Walkthrough)
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Practical checklist describing the simulated ruleset. Always verify data freshness
              above before taking any action in your own account.
            </p>
          </div>
        </div>

        <ol className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-3 text-xs">
          <li className="rounded-lg border border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-[#0f1420] p-3 space-y-1">
            <div className="font-semibold text-slate-900 dark:text-slate-100">
              1. Pick Liquid ETFs
            </div>
            <p className="text-[11px] leading-relaxed text-slate-600 dark:text-slate-400">
              Use <strong>RSP</strong> (equal-weight S&amp;P 500), <strong>GLD</strong> (gold),{" "}
              <strong>TLT</strong> (20+Y Treasuries), <strong>XLE</strong> (Energy fallback when all 3 core ETFs are weak, capped at 1.5×), and <strong>SGOV / SHV</strong> or broker
              money-market cash for the Cash sleeve.
            </p>
          </li>
          <li className="rounded-lg border border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-[#0f1420] p-3 space-y-1">
            <div className="font-semibold text-slate-900 dark:text-slate-100">
              2. Cap Leverage Safely
            </div>
            <p className="text-[11px] leading-relaxed text-slate-600 dark:text-slate-400">
              Backtest allows up to <strong>2.0× gross</strong> via Reg-T margin (100 bps spread
              assumed). Consider starting unlevered (<strong>1.0× max</strong>) while testing
              real fills, borrow rates, and slippage.
            </p>
          </li>
          <li className="rounded-lg border border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-[#0f1420] p-3 space-y-1">
            <div className="font-semibold text-slate-900 dark:text-slate-100">
              3. Monthly + Gated Top-2
            </div>
            <p className="text-[11px] leading-relaxed text-slate-600 dark:text-slate-400">
              Re-check every <strong>21 trading days</strong> (next:{" "}
              <span className="font-mono font-semibold">{data.next_scheduled_rebalance}</span>).
              Hold <strong>Top-2</strong> (score²-weighted, corr-scaled) only when 126d corr{" "}
              <strong>≤ +0.10</strong> and CPI isn&apos;t <strong>&gt;3% &amp; rising</strong>;
              otherwise hold <strong>#1 only</strong>. Ignore drifts under <strong>8%</strong>.
            </p>
          </li>
          <li className="rounded-lg border border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-[#0f1420] p-3 space-y-1">
            <div className="font-semibold text-slate-900 dark:text-slate-100">
              4. Enforce Trailing Stops
            </div>
            <p className="text-[11px] leading-relaxed text-slate-600 dark:text-slate-400">
              Track the <strong>highest regular-session close</strong> since entry and exit to
              Cash if close falls <strong>≥ 10.0%</strong> below that peak (wait{" "}
              <strong>10 trading days</strong>). Exit to Cash if rolling 252d DD hits{" "}
              <strong>-12.76%</strong>, and stay in Cash until drawdown heals above{" "}
              <strong>-8.70%</strong> (hysteresis band prevents dead-cat flicker).
            </p>
          </li>
          <li className="rounded-lg border border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-[#0f1420] p-3 space-y-1">
            <div className="font-semibold text-slate-900 dark:text-slate-100">
              5. Execute at Next Open
            </div>
            <p className="text-[11px] leading-relaxed text-slate-600 dark:text-slate-400">
              Evaluate signals after US market close; execute orders at the{" "}
              <strong>next regular session open</strong> using limit orders (avoid illiquid
              extended-hours stop-market orders). Track tax lots and wash sales separately.
            </p>
          </li>
        </ol>
      </section>

      {/* Collapsible 4-Layer Drift & Refit Monitor (collapsed by default) */}
      {data.drift_monitor && (() => {
        const dm = data.drift_monitor;
        const badge = DRIFT_BADGE_STYLE[dm.overall_status];
        const sigMap = new Map(dm.signals.map((s) => [s.key, s]));
        return (
          <section className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] overflow-hidden">
            <button
              type="button"
              onClick={() => setShowDrift((v) => !v)}
              className="w-full flex flex-wrap items-center justify-between gap-2 px-4 py-3 text-left hover:bg-slate-50/70 dark:hover:bg-slate-800/30 transition"
            >
              <div className="flex flex-wrap items-center gap-2">
                {showDrift ? (
                  <ChevronDown className="h-4 w-4 text-slate-500 shrink-0" />
                ) : (
                  <ChevronRight className="h-4 w-4 text-slate-500 shrink-0" />
                )}
                <Activity className="h-4 w-4 text-sky-500 shrink-0" />
                <span className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                  Model Drift &amp; Refit Monitor
                </span>
                <span
                  className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[10px] font-bold uppercase tracking-wide ${badge.cls}`}
                >
                  {badge.label}
                </span>
                <span className="text-[11px] text-slate-500 dark:text-slate-400 font-mono">
                  as of {dm.as_of_date}
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono text-slate-600 dark:text-slate-300">
                <span>
                  252d IC:{" "}
                  <strong>{sigMap.get("alpha_ic")?.value ?? "—"}</strong>
                </span>
                <span className="opacity-40">·</span>
                <span>
                  DSV:{" "}
                  <strong>{sigMap.get("dsv_calib")?.value ?? "—"}</strong>
                </span>
                <span className="opacity-40">·</span>
                <span>
                  |z|&gt;3:{" "}
                  <strong>{sigMap.get("feature_shift")?.value ?? "—"}</strong>
                </span>
                <span className="opacity-40">·</span>
                <span>
                  2Y SRt:{" "}
                  <strong>{sigMap.get("realized_pnl")?.value ?? "—"}</strong>
                </span>
              </div>
            </button>

            {showDrift && (
              <div className="border-t border-slate-200 dark:border-slate-800 p-4 space-y-4">
                <p className="text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
                  {dm.refit_cadence_note}
                </p>

                {/* 4-Layer Drift Scorecard */}
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
                  {dm.signals.map((sig) => {
                    const st = DRIFT_BADGE_STYLE[sig.status];
                    return (
                      <div
                        key={sig.key}
                        className="rounded-lg border border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-[#0f1420] p-3 space-y-1"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-[11px] font-medium text-slate-600 dark:text-slate-300">
                            {sig.label}
                          </span>
                          <span
                            className={`rounded-full border px-1.5 py-0.5 text-[9.5px] font-bold uppercase ${st.cls}`}
                          >
                            {st.label}
                          </span>
                        </div>
                        <div className="text-xl font-bold font-mono text-slate-900 dark:text-slate-100">
                          {sig.value}
                        </div>
                        <div className="text-[10.5px] text-slate-500 dark:text-slate-400">
                          {sig.detail}
                        </div>
                        <div className="text-[10px] font-mono text-slate-400 dark:text-slate-500">
                          Healthy: {sig.healthy_band}
                        </div>
                      </div>
                    );
                  })}
                </div>

                {/* Historical Drift Sparklines */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  <DriftSparkline
                    points={dm.series}
                    getVal={(p) => p.ic_252_mean}
                    title="Matured 252d OOS Rank IC (Core Mean)"
                    refLines={[
                      { y: 0.03, color: "#10b981", label: "+.03" },
                      { y: 0.0, color: "#f43f5e", label: "0.00" },
                    ]}
                    color={isDark ? "#38bdf8" : "#0284c7"}
                    isDark={isDark}
                    fmt={(v) => `${v >= 0 ? "+" : ""}${v.toFixed(3)}`}
                  />
                  <DriftSparkline
                    points={dm.series}
                    getVal={(p) => p.sortino_504}
                    title="Rolling 2Y (504d) Net Sortino"
                    refLines={[
                      { y: 1.0, color: "#10b981", label: "1.0" },
                      { y: 0.0, color: "#f43f5e", label: "0.0" },
                    ]}
                    color={isDark ? "#34d399" : "#059669"}
                    isDark={isDark}
                    fmt={(v) => v.toFixed(2)}
                  />
                </div>

                {/* Per-Asset IC/DSV + 1Y Shadow Comparison */}
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
                  <div className="rounded-lg border border-slate-200/80 dark:border-slate-800 bg-slate-50/50 dark:bg-[#0f1420] p-3 overflow-x-auto">
                    <div className="text-[11px] font-semibold text-slate-800 dark:text-slate-200 mb-2">
                      Per-Asset Alpha IC &amp; DSV Calibration
                    </div>
                    <table className="w-full text-[11px] font-mono">
                      <thead>
                        <tr className="text-left text-slate-500 dark:text-slate-400 border-b border-slate-200 dark:border-slate-800">
                          <th className="py-1 pr-2 font-medium">Asset</th>
                          <th className="py-1 pr-2 font-medium text-right">126d IC</th>
                          <th className="py-1 pr-2 font-medium text-right">252d IC</th>
                          <th className="py-1 pr-2 font-medium text-right">Full IC</th>
                          <th className="py-1 font-medium text-right">DSV Ratio</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60">
                        {dm.per_asset_metrics.map((row) => (
                          <tr key={row.symbol}>
                            <td className="py-1.5 pr-2 font-semibold text-slate-800 dark:text-slate-200">
                              {row.symbol}
                            </td>
                            <td className="py-1.5 pr-2 text-right text-slate-700 dark:text-slate-300">
                              {row.ic_126 !== null ? `${row.ic_126 >= 0 ? "+" : ""}${row.ic_126.toFixed(3)}` : "—"}
                            </td>
                            <td
                              className={`py-1.5 pr-2 text-right font-semibold ${
                                row.ic_252 === null
                                  ? "text-slate-400"
                                  : row.ic_252 >= 0
                                  ? "text-emerald-600 dark:text-emerald-400"
                                  : "text-rose-600 dark:text-rose-400"
                              }`}
                            >
                              {row.ic_252 !== null ? `${row.ic_252 >= 0 ? "+" : ""}${row.ic_252.toFixed(3)}` : "—"}
                            </td>
                            <td className="py-1.5 pr-2 text-right text-slate-500 dark:text-slate-400">
                              {row.ic_full !== null ? `${row.ic_full >= 0 ? "+" : ""}${row.ic_full.toFixed(3)}` : "—"}
                            </td>
                            <td
                              className={`py-1.5 text-right font-semibold ${
                                row.dsv_status === "healthy"
                                  ? "text-emerald-600 dark:text-emerald-400"
                                  : row.dsv_status === "warning"
                                  ? "text-amber-600 dark:text-amber-400"
                                  : "text-rose-600 dark:text-rose-400"
                              }`}
                            >
                              {row.dsv_ratio_252.toFixed(2)}×
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  <div className="rounded-lg border border-slate-200/80 dark:border-slate-800 bg-slate-50/50 dark:bg-[#0f1420] p-3 space-y-3">
                    <div>
                      <div className="text-[11px] font-semibold text-slate-800 dark:text-slate-200 mb-1.5">
                        Trailing 252d Shadow Comparison
                      </div>
                      <div className="grid grid-cols-3 gap-2 text-[11px] font-mono">
                        <div className="rounded border border-slate-200 dark:border-slate-800 px-2 py-1.5">
                          <div className="text-[10px] text-slate-500 font-sans">Stage 13 (Live)</div>
                          <div className="font-bold text-emerald-600 dark:text-emerald-400">
                            {fmtSignedPct(dm.shadow_252d.stage12_ret_pct, 1)}
                          </div>
                          <div className="text-[10px] text-slate-400">DD {dm.shadow_252d.stage12_dd_pct.toFixed(1)}%</div>
                        </div>
                        <div className="rounded border border-slate-200 dark:border-slate-800 px-2 py-1.5">
                          <div className="text-[10px] text-slate-500 font-sans">Stage 10 (Single)</div>
                          <div className="font-bold text-slate-800 dark:text-slate-200">
                            {fmtSignedPct(dm.shadow_252d.stage10_ret_pct, 1)}
                          </div>
                          <div className="text-[10px] text-slate-400">DD {dm.shadow_252d.stage10_dd_pct.toFixed(1)}%</div>
                        </div>
                        <div className="rounded border border-slate-200 dark:border-slate-800 px-2 py-1.5">
                          <div className="text-[10px] text-slate-500 font-sans">EW-3 Bench</div>
                          <div className="font-bold text-slate-800 dark:text-slate-200">
                            {fmtSignedPct(dm.shadow_252d.ew3_ret_pct, 1)}
                          </div>
                          <div className="text-[10px] text-slate-400">DD {dm.shadow_252d.ew3_dd_pct.toFixed(1)}%</div>
                        </div>
                      </div>
                    </div>

                    {dm.extreme_features.length > 0 && (
                      <div>
                        <div className="text-[11px] font-semibold text-slate-800 dark:text-slate-200 mb-1.5">
                          Largest Current Feature Outliers (vs 5Y rolling)
                        </div>
                        <div className="flex flex-wrap gap-1.5">
                          {dm.extreme_features.map((ef) => (
                            <span
                              key={ef.feature}
                              className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-mono ${
                                Math.abs(ef.z_score) > 3
                                  ? "border-rose-500/35 bg-rose-500/10 text-rose-700 dark:text-rose-300"
                                  : "border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-600 dark:text-slate-300"
                              }`}
                            >
                              {ef.feature}: {ef.z_score >= 0 ? "+" : ""}
                              {ef.z_score.toFixed(2)}σ
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}
          </section>
        );
      })()}

      <ChartGuideCard
        sections={[
          {
            title: "Model Architecture & Permutation Entropy",
            body: (
              <>
                Combines Ridge/ElasticNet/PLS macro factor scores with a 3-expert Soft-MoE
                and Mamba-Lite downside-volatility blend across{" "}
                <strong>RSP, GLD, TLT, XLE (Cash-only fallback), and Cash</strong>. Exact Bandt-Pompe Normalized
                Permutation Entropy (m=3, win=50 on closing prices) scales sizing between{" "}
                <strong>0.70×</strong> (choppy/random) and <strong>1.30×</strong>{" "}
                (ordered/predictable), capped at 2.0× gross leverage.
              </>
            ),
          },
          {
            title: "Stage 12–13: Gated Top-2 + 0.75× DSV Floor",
            body: (
              <>
                On top of the Stage 10 stack (<strong>RSP/GLD/TLT + XLE Cash-only fallback</strong>,
                PE_50, <strong>-10%</strong> trailing stop, DD brake{" "}
                <strong>-12.76% / -8.70%</strong>), Stage 12 shares risk across the{" "}
                <strong>top 2 positive core ETFs</strong> (weighted by <code>(score − 0.08)²</code>,
                correlation-adjusted vol target) whenever their <strong>126d EWMA correlation ≤ +0.10</strong>{" "}
                and inflation isn&apos;t both <strong>&gt;3% YoY &amp; accelerating</strong> (6m change &gt; 0).
                Stage 13 adds a zero-refit downside-vol seatbelt:{" "}
                <code>dsv = max(pred_dsv, 0.75 × max(rdsv_21, rdsv_63))</code>, lifting Sortino
                to <strong>1.975</strong> (<code>1.295</code> Sharpe, MaxDD{" "}
                <strong>-17.4%</strong>, <strong>2022 +20.5%</strong>,{" "}
                <strong>2026 +12.9%</strong>) while cutting turnover to <strong>19.2×</strong>.
              </>
            ),
          },
          {
            title: "Honest Backtest Caveat (Not Financial Advice)",
            body: (
              <>
                Every step is strictly causal (lag=1d, PIT macro lags, 5 bps cost + 100 bps margin
                spread), but selecting rules across 13 stages on 2008–2026 creates selection bias.
                In <strong>SINGLE</strong> mode the portfolio still carries single-asset gap risk
                (<code>-14.71%</code> worst day on Jan 30, 2026 vs <code>-8.03%</code> always-Top-2),
                and adding 21d extra CPI lag trims Sortino slightly. Treat{" "}
                <strong>~1.0–1.4 Sortino</strong> and <strong>-20% to -26% MaxDD</strong> as realistic
                live expectations.
              </>
            ),
          },
          {
            title: "How to Read the Drift & Refit Monitor",
            body: (
              <>
                Checks 4 layers before acting on a drawdown: <strong>252d Rank IC</strong>{" "}
                (leading signal check — healthy <code>&gt; +0.01</code>; watch if flat; review
                if negative for 1–2Y), <strong>DSV Calib</strong> (realized ÷ predicted
                downside vol — healthy <code>0.65×–1.35×</code>; above <code>1.35×</code>{" "}
                means the risk model under-estimates vol),{" "}
                <strong>|z| &gt; 3</strong> (% of macro features in 5Y extremes —{" "}
                <code>&lt; 5%</code> normal), and <strong>2Y Sortino / Shadow P&amp;L</strong>{" "}
                (compare live vs Stage 10 &amp; EW-3). Offline ML weights refit quarterly
                (~63d); the 0.75× DSV floor needs no refit.
              </>
            ),
          },
        ]}
      />
    </div>
  );
}
