import { memo, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { divergingColor } from "../utils/sentiment";
import { usePrefersDark } from "../hooks/useTheme";

export interface StreamgraphPoint<TMeta = unknown> {
  day: string;
  thickness: number;
  colorScore: number;
  meta: TMeta;
}

export interface StreamgraphSeries<TMeta = unknown> {
  key: string;
  label: string;
  color?: string;
  points: StreamgraphPoint<TMeta>[];
}

interface StreamgraphProps<TMeta> {
  days: string[];
  series: StreamgraphSeries<TMeta>[];
  colorMode: "signal" | "series";
  focusedKeys: string[];
  onToggleKey?: (key: string) => void;
  palette: string[];
  emptyMessage: string;
  singleDayMessage: string;
  tooltipHeaderRight: string;
  moreLabel: string;
  renderTooltipRow: (params: {
    seriesKey: string;
    label: string;
    seriesColor: string;
    point: StreamgraphPoint<TMeta>;
    colorMode: "signal" | "series";
  }) => ReactNode;
  renderLegendMetric: (lastPoint: StreamgraphPoint<TMeta> | undefined) => ReactNode;
}

interface RibbonLayout<TMeta> {
  key: string;
  label: string;
  color: string;
  gradId: string;
  path: string;
  stops: Array<{ offset: string; color: string }>;
  labelX: number;
  labelY: number;
  peakPx: number;
  points: StreamgraphPoint<TMeta>[];
}

function insideOutOrder<TMeta>(
  series: StreamgraphSeries<TMeta>[]
): StreamgraphSeries<TMeta>[] {
  const ranked = [...series].sort((a, b) => {
    const sumA = a.points.reduce((s, p) => s + Math.max(0, p.thickness), 0);
    const sumB = b.points.reduce((s, p) => s + Math.max(0, p.thickness), 0);
    return sumB - sumA;
  });

  const topHalf: StreamgraphSeries<TMeta>[] = [];
  const bottomHalf: StreamgraphSeries<TMeta>[] = [];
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
    const x0 = xs[0] - 80;
    const x1 = xs[0] + 80;
    const yt = yTops[0];
    const yb = yBots[0];
    const r = Math.min(8, Math.abs(yb - yt) / 2);
    return `M ${x0 + r} ${yt} L ${x1 - r} ${yt} Q ${x1} ${yt} ${x1} ${yt + r} L ${x1} ${yb - r} Q ${x1} ${yb} ${x1 - r} ${yb} L ${x0 + r} ${yb} Q ${x0} ${yb} ${x0} ${yb - r} L ${x0} ${yt + r} Q ${x0} ${yt} ${x0 + r} ${yt} Z`;
  }

  let sampleIndices: number[];
  const maxVertices = 240;
  if (n > 260) {
    sampleIndices = [];
    for (let k = 0; k < maxVertices; k++) {
      const idx = Math.round((k / (maxVertices - 1)) * (n - 1));
      if (sampleIndices.length === 0 || sampleIndices[sampleIndices.length - 1] !== idx) {
        sampleIndices.push(idx);
      }
    }
  } else {
    sampleIndices = Array.from({ length: n }, (_, i) => i);
  }

  const m = sampleIndices.length;
  const first = sampleIndices[0];
  const last = sampleIndices[m - 1];
  const parts: string[] = [`M ${xs[first].toFixed(2)} ${yTops[first].toFixed(2)}`];
  for (let i = 0; i < m - 1; i++) {
    const a = sampleIndices[i];
    const b = sampleIndices[i + 1];
    const cx = ((xs[a] + xs[b]) / 2).toFixed(2);
    parts.push(
      `C ${cx} ${yTops[a].toFixed(2)}, ${cx} ${yTops[b].toFixed(2)}, ${xs[b].toFixed(2)} ${yTops[b].toFixed(2)}`
    );
  }
  parts.push(`L ${xs[last].toFixed(2)} ${yBots[last].toFixed(2)}`);
  for (let i = m - 1; i > 0; i--) {
    const a = sampleIndices[i];
    const b = sampleIndices[i - 1];
    const cx = ((xs[a] + xs[b]) / 2).toFixed(2);
    parts.push(
      `C ${cx} ${yBots[a].toFixed(2)}, ${cx} ${yBots[b].toFixed(2)}, ${xs[b].toFixed(2)} ${yBots[b].toFixed(2)}`
    );
  }
  parts.push("Z");
  return parts.join(" ");
}

const StreamgraphDefs = memo(function StreamgraphDefs({
  ribbons,
}: {
  ribbons: RibbonLayout<unknown>[];
}) {
  return (
    <defs>
      {ribbons.map((r) => (
        <linearGradient key={r.gradId} id={r.gradId} x1="0%" y1="0%" x2="100%" y2="0%">
          {r.stops.map((st, sIdx) => (
            <stop key={sIdx} offset={st.offset} stopColor={st.color} />
          ))}
        </linearGradient>
      ))}
    </defs>
  );
});

const StreamgraphRibbons = memo(function StreamgraphRibbons({
  ribbons,
  colorMode,
  focusedKeys,
  hoveredKey,
  isDark,
  onHoverKey,
  onToggleKey,
}: {
  ribbons: RibbonLayout<unknown>[];
  colorMode: "signal" | "series";
  focusedKeys: string[];
  hoveredKey: string | null;
  isDark: boolean;
  onHoverKey: (key: string | null) => void;
  onToggleKey?: (key: string) => void;
}) {
  return (
    <>
      {ribbons.map((r) => {
        const isDimmed = hoveredKey !== null && hoveredKey !== r.key;
        const isFocused = focusedKeys.includes(r.key);
        return (
          <g
            key={r.key}
            onMouseEnter={() => onHoverKey(r.key)}
            onMouseLeave={() => onHoverKey(null)}
            onClick={() => onToggleKey?.(r.key)}
            className={onToggleKey ? "cursor-pointer" : "cursor-default"}
            style={{
              opacity: isDimmed ? 0.28 : 1,
              transition: "opacity 140ms ease",
            }}
          >
            <path
              d={r.path}
              fill={colorMode === "signal" ? `url(#${r.gradId})` : r.color}
              fillOpacity={colorMode === "signal" ? 0.92 : 0.8}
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
                className="pointer-events-none fill-white text-[9.5px] sm:text-[11px] font-semibold"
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
    </>
  );
});

export default function Streamgraph<TMeta>({
  days,
  series,
  colorMode,
  focusedKeys,
  onToggleKey,
  palette,
  emptyMessage,
  singleDayMessage,
  tooltipHeaderRight,
  moreLabel,
  renderTooltipRow,
  renderLegendMetric,
}: StreamgraphProps<TMeta>) {
  const isDark = usePrefersDark();
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const pointerRafRef = useRef<number | null>(null);
  const [width, setWidth] = useState<number>(960);
  const [hoverDayIdx, setHoverDayIdx] = useState<number | null>(null);
  const [hoveredKey, setHoveredKey] = useState<string | null>(null);
  const [pointerPos, setPointerPos] = useState<{ x: number; y: number }>({ x: 0, y: 0 });

  const isCompact = width < 640;
  const svgHeight = width < 480 ? 320 : width < 768 ? 420 : 543;
  const padL = isCompact ? 10 : 24;
  const padR = isCompact ? 10 : 24;
  const padT = 16;
  const padB = isCompact ? 28 : 34;

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const update = () => {
      const next = Math.floor(el.getBoundingClientRect().width) || el.clientWidth;
      if (next > 0) setWidth(next);
    };
    update();
    const obs = new ResizeObserver(update);
    obs.observe(el);
    return () => obs.disconnect();
  }, []);

  const ordered = useMemo(() => insideOutOrder(series), [series]);

  const { xs, ribbons } = useMemo(() => {
    if (days.length === 0 || ordered.length === 0) {
      return { xs: [] as number[], ribbons: [] as RibbonLayout<TMeta>[] };
    }

    const plotW = Math.max(120, width - padL - padR);
    const plotH = svgHeight - padT - padB;
    const midY = padT + plotH / 2;

    const xCoords =
      days.length === 1
        ? [padL + plotW / 2]
        : days.map((_, t) => padL + (t / (days.length - 1)) * plotW);

    const totals = days.map((_, t) =>
      ordered.reduce((sum, s) => sum + Math.max(0, s.points[t]?.thickness ?? 0), 0)
    );
    const maxTotal = Math.max(1e-6, ...totals);
    const yScale = (plotH * 0.88) / maxTotal;

    const runningBottom = totals.map((tot) => -(tot / 2));

    const layouts: RibbonLayout<TMeta>[] = ordered.map((s, idx) => {
      const yTops: number[] = [];
      const yBots: number[] = [];
      let peakThickness = 0;
      let peakDay = 0;

      for (let t = 0; t < days.length; t++) {
        const val = Math.max(0, s.points[t]?.thickness ?? 0);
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

      let stops: Array<{ offset: string; color: string }>;
      if (days.length === 1) {
        stops = [
          {
            offset: "0%",
            color: divergingColor(s.points[0]?.colorScore ?? 0, 0.9),
          },
          {
            offset: "100%",
            color: divergingColor(s.points[0]?.colorScore ?? 0, 0.9),
          },
        ];
      } else {
        const maxStops = 96;
        if (days.length <= maxStops) {
          stops = days.map((_, t) => ({
            offset: `${((t / (days.length - 1)) * 100).toFixed(1)}%`,
            color: divergingColor(s.points[t]?.colorScore ?? 0, 0.9),
          }));
        } else {
          stops = [];
          for (let k = 0; k < maxStops; k++) {
            const t = Math.round((k / (maxStops - 1)) * (days.length - 1));
            stops.push({
              offset: `${((t / (days.length - 1)) * 100).toFixed(1)}%`,
              color: divergingColor(s.points[t]?.colorScore ?? 0, 0.9),
            });
          }
        }
      }

      const rawLabelX = xCoords[peakDay];
      const edgePad = isCompact ? 26 : 34;
      const labelX =
        width > padL + padR + edgePad * 2
          ? Math.min(Math.max(rawLabelX, padL + edgePad), width - padR - edgePad)
          : rawLabelX;
      const labelY = (yTops[peakDay] + yBots[peakDay]) / 2;

      return {
        key: s.key,
        label: s.label,
        color: s.color ?? palette[idx % palette.length],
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
  }, [days, ordered, width, svgHeight, padL, padR, padT, padB, isCompact, palette]);

  const isEmpty = days.length === 0 || series.length === 0;

  const plotW = Math.max(120, width - padL - padR);

  const updatePointerAt = useCallback(
    (clientX: number, clientY: number, rect: DOMRect) => {
      const relX = clientX - rect.left;
      const relY = clientY - rect.top;
      if (pointerRafRef.current !== null) {
        window.cancelAnimationFrame(pointerRafRef.current);
      }
      pointerRafRef.current = window.requestAnimationFrame(() => {
        pointerRafRef.current = null;
        setPointerPos({ x: relX, y: relY });
        if (days.length === 0) return;
        const bestIdx =
          days.length === 1
            ? 0
            : Math.min(
                days.length - 1,
                Math.max(0, Math.round(((relX - padL) / plotW) * (days.length - 1)))
              );
        setHoverDayIdx(bestIdx);
      });
    },
    [days.length, padL, plotW]
  );

  useEffect(() => {
    return () => {
      if (pointerRafRef.current !== null) {
        window.cancelAnimationFrame(pointerRafRef.current);
      }
    };
  }, []);

  const handleSvgMouseMove = useCallback(
    (e: React.MouseEvent<SVGSVGElement>) => {
      updatePointerAt(e.clientX, e.clientY, e.currentTarget.getBoundingClientRect());
    },
    [updatePointerAt]
  );

  const handleSvgTouch = useCallback(
    (e: React.TouchEvent<SVGSVGElement>) => {
      const touch = e.touches[0];
      if (!touch) return;
      updatePointerAt(touch.clientX, touch.clientY, e.currentTarget.getBoundingClientRect());
    },
    [updatePointerAt]
  );

  const handleSvgMouseLeave = useCallback(() => {
    if (pointerRafRef.current !== null) {
      window.cancelAnimationFrame(pointerRafRef.current);
      pointerRafRef.current = null;
    }
    setHoverDayIdx(null);
    setHoveredKey(null);
  }, []);

  const maxLabels = Math.max(3, Math.floor(plotW / (isCompact ? 68 : 96)));
  const labelStep = Math.max(1, Math.ceil(days.length / maxLabels));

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
          .filter((item) => item.pt && item.pt.thickness > 0)
          .sort((a, b) => (b.pt?.thickness ?? 0) - (a.pt?.thickness ?? 0))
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

  const tooltipW = Math.min(300, Math.max(200, width - 16));
  const tooltipLeft = Math.min(
    Math.max(8, pointerPos.x + 14),
    Math.max(8, width - tooltipW - 8)
  );
  const tooltipTop = Math.max(
    8,
    Math.min(pointerPos.y - 20, svgHeight - estimatedTooltipH - 8)
  );

  return (
    <div ref={wrapRef} className="relative w-full space-y-3 select-none">
      {isEmpty ? (
        <div
          style={{ height: svgHeight }}
          className="flex items-center justify-center text-xs text-slate-500"
        >
          {emptyMessage}
        </div>
      ) : (
        <>
          <div className="relative">
            <svg
              width={width}
              height={svgHeight}
              onMouseMove={handleSvgMouseMove}
              onTouchStart={handleSvgTouch}
              onTouchMove={handleSvgTouch}
              onMouseLeave={handleSvgMouseLeave}
              className="block w-full overflow-hidden touch-pan-y"
            >
          <StreamgraphDefs ribbons={ribbons as RibbonLayout<unknown>[]} />

          <line
            x1={padL}
            y1={padT + (svgHeight - padT - padB) / 2}
            x2={width - padR}
            y2={padT + (svgHeight - padT - padB) / 2}
            stroke={isDark ? "#1e293b" : "#cbd5e1"}
            strokeDasharray="3 4"
          />

          <StreamgraphRibbons
            ribbons={ribbons as RibbonLayout<unknown>[]}
            colorMode={colorMode}
            focusedKeys={focusedKeys}
            hoveredKey={hoveredKey}
            isDark={isDark}
            onHoverKey={setHoveredKey}
            onToggleKey={onToggleKey}
          />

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

          {days.map((d, t) => {
            const isLast = t === days.length - 1;
            const tooCloseToLast = !isLast && days.length - 1 - t < labelStep * 0.55;
            if ((t % labelStep !== 0 || tooCloseToLast) && !isLast) return null;
            const tickLabel = isCompact
              ? days.length > 140
                ? d.slice(2, 7)
                : d.slice(5)
              : d;
            return (
              <text
                key={d}
                x={xs[t]}
                y={svgHeight - 8}
                textAnchor={t === 0 ? "start" : isLast ? "end" : "middle"}
                className={`text-[10px] sm:text-[11px] font-mono ${
                  t === activeDayIdx && hoverDayIdx !== null
                    ? "fill-sky-600 dark:fill-sky-300 font-semibold"
                    : "fill-slate-500"
                }`}
              >
                {tickLabel}
              </text>
            );
          })}
        </svg>

        {days.length === 1 && (
          <div className="pointer-events-none absolute top-2 right-3 rounded-md border border-slate-200 dark:border-slate-800 bg-white/90 dark:bg-[#0b0f19]/85 px-2.5 py-1 text-[11px] text-slate-600 dark:text-slate-400">
            {singleDayMessage}
          </div>
        )}

        {hoverDayIdx !== null && tooltipItems.length > 0 && (
          <div
            style={{ left: tooltipLeft, top: tooltipTop, width: tooltipW }}
            className="pointer-events-none absolute z-20 rounded-lg border border-slate-200 dark:border-slate-700 bg-white/95 dark:bg-[#0b0f19]/95 p-3 shadow-xl dark:shadow-2xl backdrop-blur text-xs space-y-1.5"
          >
            <div className="flex items-center justify-between border-b border-slate-200 dark:border-slate-800 pb-1.5">
              <span className="font-mono font-semibold text-slate-900 dark:text-slate-100">
                {days[hoverDayIdx]}
              </span>
              <span className="text-[10px] text-slate-500 dark:text-slate-400">
                {tooltipHeaderRight}
              </span>
            </div>
            <div className="space-y-1">
              {visibleTooltipItems.map((item) => {
                const isHov = hoveredKey === item.key;
                return (
                  <div
                    key={item.key}
                    className={`flex items-center justify-between gap-2 rounded px-1 py-0.5 ${
                      isHov ? "bg-slate-100 dark:bg-slate-800/80" : ""
                    }`}
                  >
                    {renderTooltipRow({
                      seriesKey: item.key,
                      label: item.label,
                      seriesColor: item.color,
                      point: item.pt,
                      colorMode,
                    })}
                  </div>
                );
              })}
              {hiddenTooltipCount > 0 && (
                <div className="pt-0.5 text-center text-[10px] text-slate-500">
                  +{hiddenTooltipCount} {moreLabel}
                </div>
              )}
            </div>
          </div>
        )}
      </div>

      <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
        {ribbons.map((r) => {
          const lastPt = r.points[r.points.length - 1];
          const score = lastPt?.colorScore ?? 0;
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
                    colorMode === "signal" ? divergingColor(score, 0.95) : r.color,
                }}
              />
              <span>{r.label}</span>
              {renderLegendMetric(lastPt)}
            </button>
          );
        })}
      </div>
        </>
      )}
    </div>
  );
}
