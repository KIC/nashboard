import { useEffect, useMemo, useRef, useState } from "react";
import {
  BaselineSeries,
  ColorType,
  CrosshairMode,
  LineSeries,
  LineStyle,
  createChart,
  type IChartApi,
  type IPaneApi,
  type LogicalRange,
  type SingleValueData,
  type Time,
  type WhitespaceData,
} from "lightweight-charts";
import type {
  TermStructurePoint,
  VolatilityDailyPoint,
  VvixPoint,
} from "../types";
import { usePrefersDark } from "../hooks/useTheme";

export interface UnifiedVolatilityChartProps {
  alignedDates: string[];
  resetKey: string;
  corrPoints: VolatilityDailyPoint[];
  termPoints: TermStructurePoint[];
  vvixPoints: VvixPoint[];
  spyByTime: Map<string, number>;
  windowDays: number;
  showCorrVixOverlay: boolean;
  showCorrSpyOverlay: boolean;
  metricSource: "vx" | "vix3m";
  unit: "pct" | "pts";
  showTermLegsOverlay: boolean;
  showTermSpyOverlay: boolean;
  showVvixVixOverlay: boolean;
}

function buildAlignedData(
  dates: string[],
  getValue: (day: string) => number | null | undefined
): Array<SingleValueData<Time> | WhitespaceData<Time>> {
  return dates.map((day) => {
    const value = getValue(day);
    if (value === null || value === undefined || Number.isNaN(value)) {
      return { time: day as Time };
    }
    return { time: day as Time, value };
  });
}

function addSpyOverlayToPane(
  pane: IPaneApi<Time>,
  data: Array<SingleValueData<Time> | WhitespaceData<Time>>,
  dedicatedScale: boolean,
  isDark: boolean
): void {
  const priceScaleId = dedicatedScale ? "spy-overlay" : "left";
  const spySeries = pane.addSeries(LineSeries, {
    color: isDark ? "rgba(226, 232, 240, 0.9)" : "rgba(30, 41, 59, 0.85)",
    lineWidth: 1,
    priceScaleId,
    priceLineVisible: false,
    lastValueVisible: true,
    title: "SPY",
  });
  if (dedicatedScale) {
    pane.priceScale(priceScaleId).applyOptions({
      visible: false,
      scaleMargins: { top: 0.12, bottom: 0.1 },
    });
  }
  spySeries.setData(data);
}

export function UnifiedVolatilityChart({
  alignedDates,
  resetKey,
  corrPoints,
  termPoints,
  vvixPoints,
  spyByTime,
  windowDays,
  showCorrVixOverlay,
  showCorrSpyOverlay,
  metricSource,
  unit,
  showTermLegsOverlay,
  showTermSpyOverlay,
  showVvixVixOverlay,
}: UnifiedVolatilityChartProps) {
  const isDark = usePrefersDark();
  const [isCompact, setIsCompact] = useState<boolean>(() =>
    typeof window !== "undefined" ? window.matchMedia("(max-width: 639px)").matches : false
  );
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const savedRangeRef = useRef<LogicalRange | null>(null);
  const [hoveredTime, setHoveredTime] = useState<string | null>(null);

  useEffect(() => {
    const mq = window.matchMedia("(max-width: 639px)");
    const onChange = (e: MediaQueryListEvent) => setIsCompact(e.matches);
    setIsCompact(mq.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  useEffect(() => {
    savedRangeRef.current = null;
    setHoveredTime(null);
  }, [resetKey]);

  const corrByTime = useMemo(() => {
    const m = new Map<string, VolatilityDailyPoint>();
    for (const p of corrPoints) m.set(p.time, p);
    return m;
  }, [corrPoints]);

  const termByTime = useMemo(() => {
    const m = new Map<string, TermStructurePoint>();
    for (const p of termPoints) m.set(p.time, p);
    return m;
  }, [termPoints]);

  const termValueByTime = useMemo(() => {
    const m = new Map<string, number>();
    for (const p of termPoints) {
      const value =
        metricSource === "vx"
          ? unit === "pct"
            ? p.contango_pct
            : p.contango_pts
          : unit === "pct"
            ? p.vix3m_spread_pct
            : p.vix3m_spread_pts;
      if (value !== null) {
        m.set(p.time, value);
      }
    }
    return m;
  }, [termPoints, metricSource, unit]);

  const vvixByTime = useMemo(() => {
    const m = new Map<string, VvixPoint>();
    for (const p of vvixPoints) m.set(p.time, p);
    return m;
  }, [vvixPoints]);

  const lastValidCorr = useMemo(() => {
    for (let i = corrPoints.length - 1; i >= 0; i--) {
      if (corrPoints[i].rolling_corr !== null) return corrPoints[i];
    }
    return undefined;
  }, [corrPoints]);

  const lastValidTerm = useMemo(() => {
    for (let i = termPoints.length - 1; i >= 0; i--) {
      if (termValueByTime.has(termPoints[i].time)) return termPoints[i];
    }
    return undefined;
  }, [termPoints, termValueByTime]);

  const lastValidVvix = useMemo(
    () => (vvixPoints.length > 0 ? vvixPoints[vvixPoints.length - 1] : undefined),
    [vvixPoints]
  );

  const hasVvix = vvixPoints.length > 0;
  const chartHeight = hasVvix ? (isCompact ? 620 : 840) : isCompact ? 440 : 620;
  const anyLeftOverlay =
    showCorrVixOverlay ||
    showCorrSpyOverlay ||
    showTermLegsOverlay ||
    showTermSpyOverlay ||
    (hasVvix && showVvixVixOverlay);

  useEffect(() => {
    const container = containerRef.current;
    if (!container || alignedDates.length === 0) return;

    const borderColor = isDark ? "#1e293b" : "#e2e8f0";
    const vixColor = isDark ? "rgba(244, 114, 182, 0.85)" : "rgba(219, 39, 119, 0.85)";

    const chart = createChart(container, {
      width: container.clientWidth,
      height: chartHeight,
      layout: {
        background: { type: ColorType.Solid, color: isDark ? "#0f1420" : "#ffffff" },
        textColor: isDark ? "#94a3b8" : "#475569",
        fontFamily: "Inter, ui-sans-serif, system-ui, sans-serif",
        panes: {
          enableResize: true,
          separatorColor: isDark ? "#1e293b" : "#cbd5e1",
          separatorHoverColor: isDark
            ? "rgba(56, 189, 248, 0.45)"
            : "rgba(2, 132, 199, 0.45)",
        },
      },
      grid: {
        vertLines: { color: isDark ? "rgba(30, 41, 59, 0.65)" : "rgba(226, 232, 240, 0.9)" },
        horzLines: { color: isDark ? "rgba(30, 41, 59, 0.65)" : "rgba(226, 232, 240, 0.9)" },
      },
      crosshair: {
        mode: CrosshairMode.Normal,
        vertLine: {
          visible: true,
          color: isDark ? "rgba(148, 163, 184, 0.75)" : "rgba(100, 116, 139, 0.7)",
          width: 1,
          style: LineStyle.Dashed,
          labelVisible: true,
          labelBackgroundColor: "#0284c7",
        },
        horzLine: {
          visible: true,
          color: isDark ? "rgba(148, 163, 184, 0.75)" : "rgba(100, 116, 139, 0.7)",
          width: 1,
          style: LineStyle.Dashed,
          labelVisible: true,
          labelBackgroundColor: "#0284c7",
        },
      },
      rightPriceScale: {
        borderColor,
        scaleMargins: { top: 0.12, bottom: 0.1 },
      },
      leftPriceScale: {
        visible: anyLeftOverlay,
        borderColor,
        scaleMargins: { top: 0.12, bottom: 0.1 },
      },
      timeScale: {
        borderColor,
        timeVisible: false,
        rightOffset: 6,
      },
    });
    chartRef.current = chart;

    // --- Panel 0: Rolling Correlation ---
    const pane0 = chart.panes()[0];
    pane0.setStretchFactor(1.15);

    const corrSeries = pane0.addSeries(BaselineSeries, {
      baseValue: { type: "price", price: 0 },
      topLineColor: isDark ? "#f59e0b" : "#d97706",
      topFillColor1: "rgba(245, 158, 11, 0.28)",
      topFillColor2: "rgba(245, 158, 11, 0.04)",
      bottomLineColor: isDark ? "#38bdf8" : "#0284c7",
      bottomFillColor1: isDark ? "rgba(56, 189, 248, 0.04)" : "rgba(2, 132, 199, 0.04)",
      bottomFillColor2: isDark ? "rgba(56, 189, 248, 0.28)" : "rgba(2, 132, 199, 0.22)",
      lineWidth: 2,
      priceFormat: { type: "price", precision: 2, minMove: 0.01 },
      lastValueVisible: true,
      priceLineVisible: false,
      title: "Corr",
    });
    corrSeries.setData(
      buildAlignedData(alignedDates, (d) => corrByTime.get(d)?.rolling_corr)
    );
    corrSeries.createPriceLine({
      price: 0,
      color: isDark ? "rgba(148, 163, 184, 0.45)" : "rgba(100, 116, 139, 0.55)",
      lineWidth: 1,
      lineStyle: LineStyle.Dashed,
      axisLabelVisible: true,
      title: "0.00",
    });
    corrSeries.createPriceLine({
      price: -0.7,
      color: isDark ? "rgba(56, 189, 248, 0.25)" : "rgba(2, 132, 199, 0.3)",
      lineWidth: 1,
      lineStyle: LineStyle.Dotted,
      axisLabelVisible: false,
      title: "-0.70",
    });

    if (showCorrVixOverlay) {
      const vixSeries = pane0.addSeries(LineSeries, {
        color: vixColor,
        lineWidth: 1,
        priceScaleId: "left",
        priceLineVisible: false,
        lastValueVisible: true,
        title: "VIX",
      });
      vixSeries.setData(
        buildAlignedData(alignedDates, (d) => corrByTime.get(d)?.vix_close)
      );
    }

    if (showCorrSpyOverlay) {
      addSpyOverlayToPane(
        pane0,
        buildAlignedData(alignedDates, (d) => corrByTime.get(d)?.spy_close),
        showCorrVixOverlay,
        isDark
      );
    }

    // --- Panel 1: VIX Term Structure (Contango vs Backwardation) ---
    const pane1 = chart.addPane();
    pane1.setStretchFactor(1.25);

    const spreadSeries = pane1.addSeries(BaselineSeries, {
      baseValue: { type: "price", price: 0 },
      topLineColor: isDark ? "#10b981" : "#059669",
      topFillColor1: "rgba(16, 185, 129, 0.32)",
      topFillColor2: "rgba(16, 185, 129, 0.04)",
      bottomLineColor: isDark ? "#ef4444" : "#dc2626",
      bottomFillColor1: "rgba(239, 68, 68, 0.05)",
      bottomFillColor2: "rgba(239, 68, 68, 0.34)",
      lineWidth: 2,
      priceFormat: { type: "price", precision: 2, minMove: 0.01 },
      lastValueVisible: true,
      priceLineVisible: false,
      title: metricSource === "vx" ? "M2-M1" : "VIX3M-VIX",
    });
    spreadSeries.setData(
      buildAlignedData(alignedDates, (d) => termValueByTime.get(d))
    );
    spreadSeries.createPriceLine({
      price: 0,
      color: isDark ? "rgba(148, 163, 184, 0.55)" : "rgba(100, 116, 139, 0.6)",
      lineWidth: 1,
      lineStyle: LineStyle.Dashed,
      axisLabelVisible: true,
      title: unit === "pct" ? "0.00%" : "0.00",
    });

    if (showTermLegsOverlay) {
      const frontSeries = pane1.addSeries(LineSeries, {
        color: isDark ? "#38bdf8" : "#0284c7",
        lineWidth: 1,
        priceScaleId: "left",
        priceLineVisible: false,
        lastValueVisible: true,
        title: metricSource === "vx" ? "M1" : "VIX",
      });
      const backSeries = pane1.addSeries(LineSeries, {
        color: isDark ? "#a78bfa" : "#7c3aed",
        lineWidth: 1,
        priceScaleId: "left",
        priceLineVisible: false,
        lastValueVisible: true,
        title: metricSource === "vx" ? "M2" : "VIX3M",
      });
      frontSeries.setData(
        buildAlignedData(alignedDates, (d) => {
          if (!termValueByTime.has(d)) return null;
          const pt = termByTime.get(d);
          return pt ? (metricSource === "vx" ? pt.vx1_settle : pt.vix_close) : null;
        })
      );
      backSeries.setData(
        buildAlignedData(alignedDates, (d) => {
          if (!termValueByTime.has(d)) return null;
          const pt = termByTime.get(d);
          return pt ? (metricSource === "vx" ? pt.vx2_settle : pt.vix3m_close) : null;
        })
      );
    }

    if (showTermSpyOverlay) {
      addSpyOverlayToPane(
        pane1,
        buildAlignedData(alignedDates, (d) => spyByTime.get(d)),
        showTermLegsOverlay,
        isDark
      );
    }

    // --- Panel 2: VVIX (Vol of VIX) ---
    if (hasVvix) {
      const pane2 = chart.addPane();
      pane2.setStretchFactor(0.95);

      const vvixSeries = pane2.addSeries(BaselineSeries, {
        baseValue: { type: "price", price: 100 },
        topLineColor: isDark ? "#fb7185" : "#e11d48",
        topFillColor1: "rgba(251, 113, 133, 0.30)",
        topFillColor2: "rgba(251, 113, 133, 0.04)",
        bottomLineColor: isDark ? "#a78bfa" : "#7c3aed",
        bottomFillColor1: "rgba(167, 139, 250, 0.04)",
        bottomFillColor2: "rgba(167, 139, 250, 0.24)",
        lineWidth: 2,
        priceFormat: { type: "price", precision: 2, minMove: 0.01 },
        lastValueVisible: true,
        priceLineVisible: false,
        title: "VVIX",
      });
      vvixSeries.setData(
        buildAlignedData(alignedDates, (d) => vvixByTime.get(d)?.close)
      );
      vvixSeries.createPriceLine({
        price: 100,
        color: isDark ? "rgba(148, 163, 184, 0.5)" : "rgba(100, 116, 139, 0.55)",
        lineWidth: 1,
        lineStyle: LineStyle.Dashed,
        axisLabelVisible: true,
        title: "100",
      });
      vvixSeries.createPriceLine({
        price: 110,
        color: isDark ? "rgba(251, 113, 133, 0.25)" : "rgba(225, 29, 72, 0.3)",
        lineWidth: 1,
        lineStyle: LineStyle.Dotted,
        axisLabelVisible: false,
        title: "110",
      });
      vvixSeries.createPriceLine({
        price: 80,
        color: isDark ? "rgba(167, 139, 250, 0.25)" : "rgba(124, 58, 237, 0.3)",
        lineWidth: 1,
        lineStyle: LineStyle.Dotted,
        axisLabelVisible: false,
        title: "80",
      });

      if (showVvixVixOverlay) {
        const vvixVixSeries = pane2.addSeries(LineSeries, {
          color: vixColor,
          lineWidth: 1,
          priceScaleId: "left",
          priceLineVisible: false,
          lastValueVisible: true,
          title: "VIX",
        });
        vvixVixSeries.setData(
          buildAlignedData(
            alignedDates,
            (d) => corrByTime.get(d)?.vix_close ?? termByTime.get(d)?.vix_close
          )
        );
      }
    }

    const timeScale = chart.timeScale();
    if (savedRangeRef.current) {
      try {
        timeScale.setVisibleLogicalRange(savedRangeRef.current);
      } catch {
        timeScale.fitContent();
      }
    } else {
      timeScale.fitContent();
    }

    const handleLogicalRangeChange = (range: LogicalRange | null) => {
      if (range) {
        savedRangeRef.current = range;
      }
    };
    const handleCrosshairMove = (param: { time?: Time }) => {
      setHoveredTime(param.time ? String(param.time) : null);
    };

    timeScale.subscribeVisibleLogicalRangeChange(handleLogicalRangeChange);
    chart.subscribeCrosshairMove(handleCrosshairMove);

    const resizeObserver = new ResizeObserver((entries) => {
      for (const entry of entries) {
        if (entry.contentRect.width > 0) {
          chart.applyOptions({ width: Math.floor(entry.contentRect.width) });
        }
      }
    });
    resizeObserver.observe(container);

    return () => {
      timeScale.unsubscribeVisibleLogicalRangeChange(handleLogicalRangeChange);
      chart.unsubscribeCrosshairMove(handleCrosshairMove);
      resizeObserver.disconnect();
      chartRef.current = null;
      chart.remove();
    };
  }, [
    alignedDates,
    chartHeight,
    anyLeftOverlay,
    corrByTime,
    termByTime,
    termValueByTime,
    vvixByTime,
    spyByTime,
    hasVvix,
    showCorrVixOverlay,
    showCorrSpyOverlay,
    metricSource,
    unit,
    showTermLegsOverlay,
    showTermSpyOverlay,
    showVvixVixOverlay,
    isDark,
  ]);

  const activeDate =
    hoveredTime ??
    lastValidCorr?.time ??
    lastValidTerm?.time ??
    lastValidVvix?.time ??
    null;

  const activeCorr =
    (hoveredTime ? corrByTime.get(hoveredTime) : undefined) ?? lastValidCorr;
  const activeTerm =
    (hoveredTime ? termByTime.get(hoveredTime) : undefined) ?? lastValidTerm;
  const activeVvix =
    (hoveredTime ? vvixByTime.get(hoveredTime) : undefined) ?? lastValidVvix;

  const activeTermVal = activeTerm
    ? termValueByTime.get(activeTerm.time) ?? null
    : null;
  const isContango = activeTermVal !== null && activeTermVal > 0.05;
  const isBackwardation = activeTermVal !== null && activeTermVal < -0.05;

  return (
    <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1420] overflow-hidden">
      {/* Unified 3-Panel Live Readout Header */}
      <div className="border-b border-slate-200 dark:border-slate-800 bg-slate-50/90 dark:bg-[#0b0f19]/90 px-3.5 py-2.5 space-y-1.5 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="font-semibold text-slate-900 dark:text-slate-100">
              Synchronized Volatility Panels
            </span>
            {activeDate && (
              <span className="rounded bg-slate-200 dark:bg-slate-800/80 px-2 py-0.5 font-mono text-[11px] text-sky-700 dark:text-sky-300">
                {activeDate}
              </span>
            )}
          </div>
          <span className="text-[11px] text-slate-500">
            Drag horizontal dividers to resize panels
          </span>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-2 pt-0.5">
          {/* Panel 1 Readout */}
          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-0.5 rounded-lg border border-slate-200 dark:border-slate-800/80 bg-white/90 dark:bg-[#0f1420]/80 px-2.5 py-1.5">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              1 · Corr ({windowDays}D)
            </span>
            {activeCorr ? (
              <>
                {activeCorr.rolling_corr !== null && (
                  <span
                    className={`font-mono font-semibold ${
                      activeCorr.rolling_corr <= 0
                        ? "text-sky-600 dark:text-sky-400"
                        : "text-amber-600 dark:text-amber-400"
                    }`}
                  >
                    r={activeCorr.rolling_corr.toFixed(3)}
                  </span>
                )}
                <span className="font-mono text-slate-800 dark:text-slate-200">
                  SPY ${activeCorr.spy_close.toFixed(2)}
                </span>
                {activeCorr.spy_return_pct !== null && (
                  <span
                    className={`font-mono ${
                      activeCorr.spy_return_pct >= 0
                        ? "text-emerald-600 dark:text-emerald-400"
                        : "text-rose-600 dark:text-rose-400"
                    }`}
                  >
                    {activeCorr.spy_return_pct >= 0 ? "+" : ""}
                    {activeCorr.spy_return_pct.toFixed(2)}%
                  </span>
                )}
                {activeCorr.vix_change !== null && (
                  <span
                    className={`font-mono ${
                      activeCorr.vix_change >= 0
                        ? "text-rose-600 dark:text-rose-400"
                        : "text-emerald-600 dark:text-emerald-400"
                    }`}
                  >
                    ΔVIX {activeCorr.vix_change >= 0 ? "+" : ""}
                    {activeCorr.vix_change.toFixed(2)}
                  </span>
                )}
                <span className="font-mono text-pink-600 dark:text-pink-300">
                  VIX {activeCorr.vix_close.toFixed(2)}
                </span>
              </>
            ) : (
              <span className="text-slate-500">—</span>
            )}
          </div>

          {/* Panel 2 Readout */}
          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-0.5 rounded-lg border border-slate-200 dark:border-slate-800/80 bg-white/90 dark:bg-[#0f1420]/80 px-2.5 py-1.5">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              2 · {metricSource === "vx" ? "VX (M2−M1)" : "VIX3M−VIX"}
            </span>
            {activeTerm && activeTermVal !== null ? (
              <>
                <span
                  className={`rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase ${
                    isContango
                      ? "bg-emerald-500/20 text-emerald-700 dark:text-emerald-300"
                      : isBackwardation
                        ? "bg-rose-500/20 text-rose-700 dark:text-rose-300"
                        : "bg-slate-200 dark:bg-slate-700/60 text-slate-700 dark:text-slate-300"
                  }`}
                >
                  {isContango ? "Contango" : isBackwardation ? "Backw." : "Flat"}
                </span>
                <span
                  className={`font-mono font-semibold ${
                    activeTermVal >= 0
                      ? "text-emerald-600 dark:text-emerald-400"
                      : "text-rose-600 dark:text-rose-400"
                  }`}
                >
                  {activeTermVal >= 0 ? "+" : ""}
                  {activeTermVal.toFixed(2)}
                  {unit === "pct" ? "%" : " pts"}
                </span>
                {metricSource === "vx" &&
                  activeTerm.vx1_settle !== null &&
                  activeTerm.vx2_settle !== null && (
                    <span className="font-mono text-slate-700 dark:text-slate-300">
                      <span className="text-sky-600 dark:text-sky-400">
                        {activeTerm.vx1_settle.toFixed(2)}
                      </span>
                      →
                      <span className="text-violet-600 dark:text-violet-400">
                        {activeTerm.vx2_settle.toFixed(2)}
                      </span>
                    </span>
                  )}
              </>
            ) : (
              <span className="text-slate-500">—</span>
            )}
          </div>

          {/* Panel 3 Readout */}
          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-0.5 rounded-lg border border-slate-200 dark:border-slate-800/80 bg-white/90 dark:bg-[#0f1420]/80 px-2.5 py-1.5">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              3 · VVIX
            </span>
            {activeVvix ? (
              <>
                <span
                  className={`font-mono font-semibold ${
                    activeVvix.close > 100
                      ? "text-rose-600 dark:text-rose-400"
                      : "text-violet-700 dark:text-violet-300"
                  }`}
                >
                  {activeVvix.close.toFixed(2)}
                </span>
                {activeVvix.change !== null && (
                  <span
                    className={`font-mono ${
                      activeVvix.change >= 0
                        ? "text-rose-600 dark:text-rose-400"
                        : "text-emerald-600 dark:text-emerald-400"
                    }`}
                  >
                    {activeVvix.change >= 0 ? "+" : ""}
                    {activeVvix.change.toFixed(2)}
                    {activeVvix.change_pct !== null &&
                      ` (${activeVvix.change_pct >= 0 ? "+" : ""}${activeVvix.change_pct.toFixed(2)}%)`}
                  </span>
                )}
                <span
                  className={`rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase ${
                    activeVvix.close > 100
                      ? "bg-rose-500/20 text-rose-700 dark:text-rose-300"
                      : "bg-violet-500/20 text-violet-700 dark:text-violet-300"
                  }`}
                >
                  {activeVvix.close > 100 ? "Elevated" : "Normal"}
                </span>
              </>
            ) : (
              <span className="text-slate-500">Unavailable</span>
            )}
          </div>
        </div>
      </div>

      <div
        ref={containerRef}
        className="w-full cursor-crosshair"
        style={{ height: `${chartHeight}px` }}
      />
    </div>
  );
}
