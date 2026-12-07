import { useEffect, useMemo, useRef, useState } from "react";
import type { HistorySeries } from "../types";
import { sentimentColor } from "../utils/sentiment";
import { usePrefersDark } from "../hooks/useTheme";

interface TopicStreamgraphProps {
  days: string[];
  series: HistorySeries[];
  colorMode: "sentiment" | "topic";
  focusedKeys: string[];
  onToggleKey?: (key: string) => void;
  palette: string[];
}

interface RibbonLayout {
  key: string;
  label: string;
  color: string;
  gradId: string;
  path: string;
  stops: Array<{ offset: string; color: string }>;
  labelX: number;
  labelY: number;
  peakPx: number;
  points: HistorySeries["points"];
}

function insideOutOrder(series: HistorySeries[]): HistorySeries[] {
  const ranked = [...series].sort((a, b) => {
    const sumA = a.points.reduce((s, p) => s + (p.ma_volume ?? 0), 0);
    const sumB = b.points.reduce((s, p) => s + (p.ma_volume ?? 0), 0);
    return sumB - sumA;
  });

  // Largest ribbons in the center, smaller ones alternating above/below
  const topHalf: HistorySeries[] = [];
  const bottomHalf: HistorySeries[] = [];
  ranked.forEach((s, idx) => {
    if (idx % 2 === 0) {
      topHalf.push(s);
    } else {
      bottomHalf.unshift(s);
    }
  });
  return [...bottomHalf, ...topHalf];
}

function buildSmoothRibbonPath(
  xs: number[],
  yTops: number[],
  yBots: number[]
): string {
  const n = xs.length;
  if (n === 0) return "";
  if (n === 1) {
    // Symmetric capsule around single day
    const x0 = xs[0] - 80;
    const x1 = xs[0] + 80;
    const yt = yTops[0];
    const yb = yBots[0];
    const r = Math.min(8, Math.abs(yb - yt) / 2);
    return `M ${x0 + r} ${yt} L ${x1 - r} ${yt} Q ${x1} ${yt} ${x1} ${yt + r} L ${x1} ${yb - r} Q ${x1} ${yb} ${x1 - r} ${yb} L ${x0 + r} ${yb} Q ${x0} ${yb} ${x0} ${yb - r} L ${x0} ${yt + r} Q ${x0} ${yt} ${x0 + r} ${yt} Z`;
  }

  const parts: string[] = [`M ${xs[0].toFixed(2)} ${yTops[0].toFixed(2)}`];
  for (let i = 0; i < n - 1; i++) {
    const cx = ((xs[i] + xs[i + 1]) / 2).toFixed(2);
    parts.push(
      `C ${cx} ${yTops[i].toFixed(2)}, ${cx} ${yTops[i + 1].toFixed(2)}, ${xs[i + 1].toFixed(2)} ${yTops[i + 1].toFixed(2)}`
    );
  }
  parts.push(`L ${xs[n - 1].toFixed(2)} ${yBots[n - 1].toFixed(2)}`);
  for (let i = n - 1; i > 0; i--) {
    const cx = ((xs[i] + xs[i - 1]) / 2).toFixed(2);
    parts.push(
      `C ${cx} ${yBots[i].toFixed(2)}, ${cx} ${yBots[i - 1].toFixed(2)}, ${xs[i - 1].toFixed(2)} ${yBots[i - 1].toFixed(2)}`
    );
  }
  parts.push("Z");
  return parts.join(" ");
}

export default function TopicStreamgraph({
  days,
  series,
  colorMode,
  focusedKeys,
  onToggleKey,
  palette,
}: TopicStreamgraphProps) {
  const isDark = usePrefersDark();
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const [width, setWidth] = useState<number>(960);
  const [hoverDayIdx, setHoverDayIdx] = useState<number | null>(null);
  const [hoveredKey, setHoveredKey] = useState<string | null>(null);
  const [pointerPos, setPointerPos] = useState<{ x: number; y: number }>({ x: 0, y: 0 });

  const svgHeight = 543;
  const padL = 24;
  const padR = 24;
  const padT = 16;
  const padB = 34;

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const update = () => {
      if (el.clientWidth > 0) setWidth(el.clientWidth);
    };
    update();
    const obs = new ResizeObserver(update);
    obs.observe(el);
    return () => obs.disconnect();
  }, []);

  const ordered = useMemo(() => insideOutOrder(series), [series]);

  const { xs, ribbons } = useMemo(() => {
    if (days.length === 0 || ordered.length === 0) {
      return { xs: [] as number[], ribbons: [] as RibbonLayout[] };
    }

    const plotW = Math.max(120, width - padL - padR);
    const plotH = svgHeight - padT - padB;
    const midY = padT + plotH / 2;

    const xCoords =
      days.length === 1
        ? [padL + plotW / 2]
        : days.map((_, t) => padL + (t / (days.length - 1)) * plotW);

    const totals = days.map((_, t) =>
      ordered.reduce((sum, s) => sum + Math.max(0, s.points[t]?.ma_volume ?? 0), 0)
    );
    const maxTotal = Math.max(1e-6, ...totals);
    const yScale = (plotH * 0.88) / maxTotal;

    // Stack symmetrically around center baseline
    const runningBottom = totals.map((tot) => -(tot / 2));

    const layouts: RibbonLayout[] = ordered.map((s, idx) => {
      const yTops: number[] = [];
      const yBots: number[] = [];
      let peakThickness = 0;
      let peakDay = 0;

      for (let t = 0; t < days.length; t++) {
        const val = Math.max(0, s.points[t]?.ma_volume ?? 0);
        const y0 = runningBottom[t];
        const y1 = y0 + val;
        runningBottom[t] = y1;

        const pxBot = midY + y1 * yScale;
        const pxTop = midY + y0 * yScale;
        yTops.push(pxTop);
        yBots.push(pxBot);

        const thick = Math.abs(pxBot - pxTop);
        if (thick > peakThickness) {
          peakThickness = thick;
          peakDay = t;
        }
      }

      const stops =
        days.length === 1
          ? [
              {
                offset: "0%",
                color: sentimentColor(s.points[0]?.ma_sentiment ?? 0, 0.9),
              },
              {
                offset: "100%",
                color: sentimentColor(s.points[0]?.ma_sentiment ?? 0, 0.9),
              },
            ]
          : days.map((_, t) => ({
              offset: `${((t / (days.length - 1)) * 100).toFixed(1)}%`,
              color: sentimentColor(s.points[t]?.ma_sentiment ?? 0, 0.9),
            }));

      const labelX = xCoords[peakDay];
      const labelY = (yTops[peakDay] + yBots[peakDay]) / 2;

      return {
        key: s.key,
        label: s.label,
        color: palette[idx % palette.length],
        gradId: `sg-grad-${s.key.replace(/[^a-zA-Z0-9_-]/g, "_")}-${idx}`,
        path: buildSmoothRibbonPath(xCoords, yTops, yBots),
        stops,
        labelX,
        labelY,
        peakPx: peakThickness,
        points: s.points,
      };
    });

    return { xs: xCoords, ribbons: layouts };
  }, [days, ordered, width, palette]);

  if (days.length === 0 || series.length === 0) {
    return (
      <div
        style={{ height: svgHeight }}
        className="flex items-center justify-center text-xs text-slate-500"
      >
        Collect snapshots to view historical moving-average trends across days.
      </div>
    );
  }

  const handleSvgMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = e.clientX - rect.left;
    const relY = e.clientY - rect.top;
    setPointerPos({ x: relX, y: relY });

    if (xs.length === 0) return;
    let bestIdx = 0;
    let bestDist = Infinity;
    for (let i = 0; i < xs.length; i++) {
      const d = Math.abs(xs[i] - relX);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = i;
      }
    }
    setHoverDayIdx(bestIdx);
  };

  // Pick at most ~7 evenly spaced x-axis labels
  const labelStep = Math.max(1, Math.ceil(days.length / 7));

  const activeDayIdx = hoverDayIdx ?? days.length - 1;
  const tooltipItems =
    hoverDayIdx !== null
      ? [...ribbons]
          .map((r) => ({
            key: r.key,
            label: r.label,
            color: r.color,
            pt: r.points[hoverDayIdx],
          }))
          .filter((item) => item.pt && (item.pt.ma_volume ?? 0) > 0)
          .sort((a, b) => (b.pt?.ma_volume ?? 0) - (a.pt?.ma_volume ?? 0))
      : [];

  const maxTooltipItems = 14;
  let visibleTooltipItems = tooltipItems.slice(0, maxTooltipItems);
  if (
    hoveredKey !== null &&
    !visibleTooltipItems.some((item) => item.key === hoveredKey)
  ) {
    const hoveredItem = tooltipItems.find((item) => item.key === hoveredKey);
    if (hoveredItem) {
      visibleTooltipItems = [
        ...visibleTooltipItems.slice(0, maxTooltipItems - 1),
        hoveredItem,
      ];
    }
  }
  const hiddenTooltipCount = Math.max(0, tooltipItems.length - visibleTooltipItems.length);
  const estimatedTooltipH =
    44 + visibleTooltipItems.length * 22 + (hiddenTooltipCount > 0 ? 20 : 0);

  const tooltipW = 290;
  const tooltipLeft = Math.min(
    Math.max(8, pointerPos.x + 14),
    Math.max(8, width - tooltipW - 8)
  );
  const tooltipTop = Math.max(
    8,
    Math.min(pointerPos.y - 20, svgHeight - estimatedTooltipH - 8)
  );

  return (
    <div ref={wrapRef} className="relative space-y-3 select-none">
      <div className="relative">
        <svg
          width={width}
          height={svgHeight}
          onMouseMove={handleSvgMouseMove}
          onMouseLeave={() => {
            setHoverDayIdx(null);
            setHoveredKey(null);
          }}
          className="block w-full overflow-visible"
        >
          <defs>
            {ribbons.map((r) => (
              <linearGradient key={r.gradId} id={r.gradId} x1="0%" y1="0%" x2="100%" y2="0%">
                {r.stops.map((st, sIdx) => (
                  <stop key={sIdx} offset={st.offset} stopColor={st.color} />
                ))}
              </linearGradient>
            ))}
          </defs>

          {/* Subtle horizontal center baseline */}
          <line
            x1={padL}
            y1={padT + (svgHeight - padT - padB) / 2}
            x2={width - padR}
            y2={padT + (svgHeight - padT - padB) / 2}
            stroke={isDark ? "#1e293b" : "#cbd5e1"}
            strokeDasharray="3 4"
          />

          {/* Ribbons */}
          {ribbons.map((r) => {
            const isDimmed = hoveredKey !== null && hoveredKey !== r.key;
            const isFocused = focusedKeys.includes(r.key);
            return (
              <g
                key={r.key}
                onMouseEnter={() => setHoveredKey(r.key)}
                onMouseLeave={() => setHoveredKey(null)}
                onClick={() => onToggleKey?.(r.key)}
                className={onToggleKey ? "cursor-pointer" : "cursor-default"}
                style={{
                  opacity: isDimmed ? 0.28 : 1,
                  transition: "opacity 140ms ease",
                }}
              >
                <path
                  d={r.path}
                  fill={colorMode === "sentiment" ? `url(#${r.gradId})` : r.color}
                  fillOpacity={colorMode === "sentiment" ? 0.92 : 0.8}
                  stroke={
                    isFocused || hoveredKey === r.key
                      ? isDark
                        ? "#f8fafc"
                        : "#0f172a"
                      : isDark
                        ? "rgba(11, 15, 25, 0.85)"
                        : "rgba(255, 255, 255, 0.9)"
                  }
                  strokeWidth={isFocused || hoveredKey === r.key ? 1.6 : 1}
                />
                {r.peakPx >= 22 && (
                  <text
                    x={r.labelX}
                    y={r.labelY}
                    textAnchor="middle"
                    dominantBaseline="central"
                    className="pointer-events-none fill-white text-[11px] font-semibold"
                    style={{
                      textShadow: "0 1px 3px rgba(0,0,0,0.85)",
                    }}
                  >
                    {r.label}
                  </text>
                )}
              </g>
            );
          })}

          {/* Hover vertical day crosshair */}
          {hoverDayIdx !== null && xs[hoverDayIdx] !== undefined && (
            <line
              x1={xs[hoverDayIdx]}
              y1={padT}
              x2={xs[hoverDayIdx]}
              y2={svgHeight - padB}
              stroke={isDark ? "#94a3b8" : "#64748b"}
              strokeWidth={1}
              strokeDasharray="4 3"
              className="pointer-events-none"
            />
          )}

          {/* X-axis ticks */}
          {days.map((d, t) => {
            if (t % labelStep !== 0 && t !== days.length - 1) return null;
            return (
              <text
                key={d}
                x={xs[t]}
                y={svgHeight - 10}
                textAnchor="middle"
                className={`text-[11px] font-mono ${
                  t === activeDayIdx && hoverDayIdx !== null
                    ? "fill-sky-600 dark:fill-sky-300 font-semibold"
                    : "fill-slate-500"
                }`}
              >
                {d}
              </text>
            );
          })}
        </svg>

        {days.length === 1 && (
          <div className="pointer-events-none absolute top-2 right-3 rounded-md border border-slate-200 dark:border-slate-800 bg-white/90 dark:bg-[#0b0f19]/85 px-2.5 py-1 text-[11px] text-slate-600 dark:text-slate-400">
            Single day so far — future scheduled snapshots will flow across days
          </div>
        )}

        {/* Hover day tooltip */}
        {hoverDayIdx !== null && tooltipItems.length > 0 && (
          <div
            style={{ left: tooltipLeft, top: tooltipTop, width: tooltipW }}
            className="pointer-events-none absolute z-20 rounded-lg border border-slate-200 dark:border-slate-700 bg-white/95 dark:bg-[#0b0f19]/95 p-3 shadow-xl dark:shadow-2xl backdrop-blur text-xs space-y-1.5"
          >
            <div className="flex items-center justify-between border-b border-slate-200 dark:border-slate-800 pb-1.5">
              <span className="font-mono font-semibold text-slate-900 dark:text-slate-100">
                {days[hoverDayIdx]}
              </span>
              <span className="text-[10px] text-slate-500 dark:text-slate-400">MA Vol · Sentiment</span>
            </div>
            <div className="space-y-1">
              {visibleTooltipItems.map((item) => {
                const sent = item.pt?.ma_sentiment ?? 0;
                const vol = item.pt?.ma_volume ?? 0;
                const spread = item.pt?.ma_spread ?? 0;
                const isHov = hoveredKey === item.key;
                return (
                  <div
                    key={item.key}
                    className={`flex items-center justify-between gap-2 rounded px-1 py-0.5 ${
                      isHov ? "bg-slate-100 dark:bg-slate-800/80" : ""
                    }`}
                  >
                    <span className="flex items-center gap-1.5 text-slate-800 dark:text-slate-200 truncate">
                      <span
                        className="inline-block h-2 w-2 rounded-full shrink-0"
                        style={{
                          backgroundColor:
                            colorMode === "sentiment"
                              ? sentimentColor(sent, 0.95)
                              : item.color,
                        }}
                      />
                      <span className="truncate">{item.label}</span>
                    </span>
                    <span className="flex items-center gap-1.5 font-mono text-[11px] shrink-0">
                      <span className="text-slate-700 dark:text-slate-300">{vol.toFixed(1)}</span>
                      <span
                        style={{ backgroundColor: sentimentColor(sent, 0.9) }}
                        className="rounded px-1 py-0.2 text-[10px] text-white"
                      >
                        {sent >= 0 ? "+" : ""}
                        {sent.toFixed(2)}
                      </span>
                      <span className="text-[10px] text-amber-600 dark:text-amber-300">
                        Δ{spread.toFixed(1)}
                      </span>
                    </span>
                  </div>
                );
              })}
              {hiddenTooltipCount > 0 && (
                <div className="pt-0.5 text-center text-[10px] text-slate-500">
                  +{hiddenTooltipCount} more topics
                </div>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Interactive Legend Pills */}
      <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
        {ribbons.map((r) => {
          const lastPt = r.points[r.points.length - 1];
          const sent = lastPt?.ma_sentiment ?? 0;
          const isFocused = focusedKeys.includes(r.key);
          return (
            <button
              key={r.key}
              type="button"
              onMouseEnter={() => setHoveredKey(r.key)}
              onMouseLeave={() => setHoveredKey(null)}
              onClick={() => onToggleKey?.(r.key)}
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] transition ${
                isFocused
                  ? "border-sky-500/70 bg-sky-500/15 text-sky-700 dark:text-sky-200"
                  : "border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19] text-slate-700 dark:text-slate-300 hover:border-slate-300 dark:hover:border-slate-700"
              }`}
            >
              <span
                className="h-2 w-2 rounded-full"
                style={{
                  backgroundColor:
                    colorMode === "sentiment"
                      ? sentimentColor(sent, 0.95)
                      : r.color,
                }}
              />
              <span>{r.label}</span>
              <span className="font-mono text-[10px] text-slate-500 dark:text-slate-400">
                {(lastPt?.ma_volume ?? 0).toFixed(1)}
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
