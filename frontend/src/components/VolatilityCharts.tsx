import { useEffect, useMemo, useRef, useState } from "react";
import {
  BaselineSeries,
  ColorType,
  CrosshairMode,
  LineSeries,
  LineStyle,
  createChart,
  type DeepPartial,
  type ChartOptions,
  type IChartApi,
  type Time,
} from "lightweight-charts";
import type { TermStructurePoint, VolatilityDailyPoint } from "../types";

function buildBaseChartOptions(
  width: number,
  height: number,
  leftScaleVisible: boolean
): DeepPartial<ChartOptions> {
  return {
    width,
    height,
    layout: {
      background: { type: ColorType.Solid, color: "#0f1420" },
      textColor: "#94a3b8",
      fontFamily: "Inter, ui-sans-serif, system-ui, sans-serif",
    },
    grid: {
      vertLines: { color: "rgba(30, 41, 59, 0.65)" },
      horzLines: { color: "rgba(30, 41, 59, 0.65)" },
    },
    crosshair: {
      mode: CrosshairMode.Normal,
      vertLine: { color: "#475569", labelBackgroundColor: "#1e293b" },
      horzLine: { color: "#475569", labelBackgroundColor: "#1e293b" },
    },
    rightPriceScale: {
      borderColor: "#1e293b",
      scaleMargins: { top: 0.14, bottom: 0.1 },
    },
    leftPriceScale: {
      visible: leftScaleVisible,
      borderColor: "#1e293b",
      scaleMargins: { top: 0.14, bottom: 0.1 },
    },
    timeScale: {
      borderColor: "#1e293b",
      timeVisible: false,
      rightOffset: 6,
    },
  };
}

function addSpyOverlaySeries(
  chart: IChartApi,
  data: Array<{ time: Time; value: number }>,
  dedicatedScale: boolean
): void {
  const priceScaleId = dedicatedScale ? "spy-overlay" : "left";
  const spySeries = chart.addSeries(LineSeries, {
    color: "rgba(226, 232, 240, 0.9)",
    lineWidth: 1,
    priceScaleId,
    priceLineVisible: false,
    lastValueVisible: true,
    title: "SPY",
  });
  if (dedicatedScale) {
    chart.priceScale(priceScaleId).applyOptions({
      visible: false,
      scaleMargins: { top: 0.14, bottom: 0.1 },
    });
  }
  spySeries.setData(data);
}

interface RollingCorrelationChartProps {
  points: VolatilityDailyPoint[];
  windowDays: number;
  showVixOverlay: boolean;
  showSpyOverlay: boolean;
}

export function RollingCorrelationChart({
  points,
  windowDays,
  showVixOverlay,
  showSpyOverlay,
}: RollingCorrelationChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const [hoverTime, setHoverTime] = useState<string | null>(null);

  const byTime = useMemo(() => {
    const m = new Map<string, VolatilityDailyPoint>();
    for (const p of points) m.set(p.time, p);
    return m;
  }, [points]);

  const corrPoints = useMemo(
    () => points.filter((p) => p.rolling_corr !== null),
    [points]
  );

  useEffect(() => {
    const container = containerRef.current;
    if (!container || corrPoints.length === 0) return;

    const chart = createChart(
      container,
      buildBaseChartOptions(container.clientWidth, 360, showVixOverlay || showSpyOverlay)
    );
    chartRef.current = chart;

    const corrSeries = chart.addSeries(BaselineSeries, {
      baseValue: { type: "price", price: 0 },
      topLineColor: "#f59e0b",
      topFillColor1: "rgba(245, 158, 11, 0.28)",
      topFillColor2: "rgba(245, 158, 11, 0.04)",
      bottomLineColor: "#38bdf8",
      bottomFillColor1: "rgba(56, 189, 248, 0.04)",
      bottomFillColor2: "rgba(56, 189, 248, 0.28)",
      lineWidth: 2,
      priceFormat: { type: "price", precision: 2, minMove: 0.01 },
      lastValueVisible: true,
      priceLineVisible: false,
    });

    corrSeries.setData(
      corrPoints.map((p) => ({
        time: p.time as Time,
        value: p.rolling_corr as number,
      }))
    );

    corrSeries.createPriceLine({
      price: 0,
      color: "rgba(148, 163, 184, 0.45)",
      lineWidth: 1,
      lineStyle: LineStyle.Dashed,
      axisLabelVisible: true,
      title: "0.00",
    });

    corrSeries.createPriceLine({
      price: -0.7,
      color: "rgba(56, 189, 248, 0.25)",
      lineWidth: 1,
      lineStyle: LineStyle.Dotted,
      axisLabelVisible: false,
      title: "-0.70",
    });

    if (showVixOverlay) {
      const vixSeries = chart.addSeries(LineSeries, {
        color: "rgba(244, 114, 182, 0.85)",
        lineWidth: 1,
        priceScaleId: "left",
        priceLineVisible: false,
        lastValueVisible: true,
        title: "VIX",
      });
      vixSeries.setData(
        corrPoints.map((p) => ({
          time: p.time as Time,
          value: p.vix_close,
        }))
      );
    }

    if (showSpyOverlay) {
      addSpyOverlaySeries(
        chart,
        corrPoints.map((p) => ({ time: p.time as Time, value: p.spy_close })),
        showVixOverlay
      );
    }

    chart.timeScale().fitContent();

    chart.subscribeCrosshairMove((param) => {
      setHoverTime(param.time ? String(param.time) : null);
    });

    const resizeObserver = new ResizeObserver((entries) => {
      for (const entry of entries) {
        if (entry.contentRect.width > 0) {
          chart.applyOptions({ width: Math.floor(entry.contentRect.width) });
        }
      }
    });
    resizeObserver.observe(container);

    return () => {
      resizeObserver.disconnect();
      chartRef.current = null;
      chart.remove();
    };
  }, [corrPoints, showVixOverlay, showSpyOverlay]);

  const active = (hoverTime ? byTime.get(hoverTime) : undefined) ?? corrPoints[corrPoints.length - 1];

  return (
    <div className="relative rounded-xl border border-slate-800 bg-[#0f1420] overflow-hidden">
      <div className="pointer-events-none absolute top-3 left-3 z-10 flex flex-wrap items-center gap-x-4 gap-y-1 rounded-lg bg-[#0b0f19]/90 px-3 py-1.5 text-xs backdrop-blur border border-slate-800/80">
        <span className="font-semibold text-slate-100">
          Corr(SPY %, ΔVIX) · {windowDays}D
        </span>
        {active && (
          <>
            <span className="text-slate-400">{active.time}</span>
            {active.rolling_corr !== null && (
              <span
                className={`font-mono font-semibold ${
                  active.rolling_corr <= 0 ? "text-sky-400" : "text-amber-400"
                }`}
              >
                r = {active.rolling_corr.toFixed(3)}
              </span>
            )}
            <span className="text-slate-200 font-mono">
              SPY ${active.spy_close.toFixed(2)}
            </span>
            {active.spy_return_pct !== null && (
              <span className="text-slate-300 font-mono">
                (
                <strong
                  className={
                    active.spy_return_pct >= 0 ? "text-emerald-400" : "text-rose-400"
                  }
                >
                  {active.spy_return_pct >= 0 ? "+" : ""}
                  {active.spy_return_pct.toFixed(2)}%
                </strong>
                )
              </span>
            )}
            {active.vix_change !== null && (
              <span className="text-slate-300 font-mono">
                ΔVIX{" "}
                <strong
                  className={
                    active.vix_change >= 0 ? "text-rose-400" : "text-emerald-400"
                  }
                >
                  {active.vix_change >= 0 ? "+" : ""}
                  {active.vix_change.toFixed(2)}
                </strong>
              </span>
            )}
            <span className="text-pink-300 font-mono">
              VIX {active.vix_close.toFixed(2)}
            </span>
          </>
        )}
      </div>

      <div ref={containerRef} className="w-full h-[360px]" />
    </div>
  );
}

interface ContangoHistoryChartProps {
  points: TermStructurePoint[];
  metricSource: "vx" | "vix3m";
  unit: "pct" | "pts";
  showLegsOverlay: boolean;
  showSpyOverlay: boolean;
  spyByTime: Map<string, number>;
}

export function ContangoHistoryChart({
  points,
  metricSource,
  unit,
  showLegsOverlay,
  showSpyOverlay,
  spyByTime,
}: ContangoHistoryChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [hoverTime, setHoverTime] = useState<string | null>(null);

  const byTime = useMemo(() => {
    const m = new Map<string, TermStructurePoint>();
    for (const p of points) m.set(p.time, p);
    return m;
  }, [points]);

  const seriesPoints = useMemo(() => {
    return points
      .map((p) => {
        const value =
          metricSource === "vx"
            ? unit === "pct"
              ? p.contango_pct
              : p.contango_pts
            : unit === "pct"
              ? p.vix3m_spread_pct
              : p.vix3m_spread_pts;
        return { point: p, value };
      })
      .filter((item): item is { point: TermStructurePoint; value: number } => item.value !== null);
  }, [points, metricSource, unit]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container || seriesPoints.length === 0) return;

    const chart = createChart(
      container,
      buildBaseChartOptions(container.clientWidth, 380, showLegsOverlay || showSpyOverlay)
    );

    const spreadSeries = chart.addSeries(BaselineSeries, {
      baseValue: { type: "price", price: 0 },
      topLineColor: "#10b981",
      topFillColor1: "rgba(16, 185, 129, 0.32)",
      topFillColor2: "rgba(16, 185, 129, 0.04)",
      bottomLineColor: "#ef4444",
      bottomFillColor1: "rgba(239, 68, 68, 0.05)",
      bottomFillColor2: "rgba(239, 68, 68, 0.34)",
      lineWidth: 2,
      priceFormat: { type: "price", precision: 2, minMove: 0.01 },
      lastValueVisible: true,
      priceLineVisible: false,
    });

    spreadSeries.setData(
      seriesPoints.map(({ point, value }) => ({
        time: point.time as Time,
        value,
      }))
    );

    spreadSeries.createPriceLine({
      price: 0,
      color: "rgba(148, 163, 184, 0.55)",
      lineWidth: 1,
      lineStyle: LineStyle.Dashed,
      axisLabelVisible: true,
      title: unit === "pct" ? "0.00%" : "0.00",
    });

    if (showLegsOverlay) {
      const frontSeries = chart.addSeries(LineSeries, {
        color: "#38bdf8",
        lineWidth: 1,
        priceScaleId: "left",
        priceLineVisible: false,
        lastValueVisible: true,
        title: metricSource === "vx" ? "M1" : "VIX",
      });
      const backSeries = chart.addSeries(LineSeries, {
        color: "#a78bfa",
        lineWidth: 1,
        priceScaleId: "left",
        priceLineVisible: false,
        lastValueVisible: true,
        title: metricSource === "vx" ? "M2" : "VIX3M",
      });

      const frontData = seriesPoints
        .map(({ point }) => ({
          time: point.time as Time,
          value: metricSource === "vx" ? point.vx1_settle : point.vix_close,
        }))
        .filter((d): d is { time: Time; value: number } => d.value !== null);

      const backData = seriesPoints
        .map(({ point }) => ({
          time: point.time as Time,
          value: metricSource === "vx" ? point.vx2_settle : point.vix3m_close,
        }))
        .filter((d): d is { time: Time; value: number } => d.value !== null);

      frontSeries.setData(frontData);
      backSeries.setData(backData);
    }

    if (showSpyOverlay) {
      const spyData = seriesPoints
        .map(({ point }) => {
          const val = spyByTime.get(point.time);
          return val !== undefined ? { time: point.time as Time, value: val } : null;
        })
        .filter((d): d is { time: Time; value: number } => d !== null);
      addSpyOverlaySeries(chart, spyData, showLegsOverlay);
    }

    chart.timeScale().fitContent();

    chart.subscribeCrosshairMove((param) => {
      setHoverTime(param.time ? String(param.time) : null);
    });

    const resizeObserver = new ResizeObserver((entries) => {
      for (const entry of entries) {
        if (entry.contentRect.width > 0) {
          chart.applyOptions({ width: Math.floor(entry.contentRect.width) });
        }
      }
    });
    resizeObserver.observe(container);

    return () => {
      resizeObserver.disconnect();
      chart.remove();
    };
  }, [seriesPoints, metricSource, unit, showLegsOverlay, showSpyOverlay, spyByTime]);

  const activeItem =
    (hoverTime ? byTime.get(hoverTime) : undefined) ??
    seriesPoints[seriesPoints.length - 1]?.point;

  const activeSpy = activeItem ? spyByTime.get(activeItem.time) : undefined;

  const activeVal = activeItem
    ? metricSource === "vx"
      ? unit === "pct"
        ? activeItem.contango_pct
        : activeItem.contango_pts
      : unit === "pct"
        ? activeItem.vix3m_spread_pct
        : activeItem.vix3m_spread_pts
    : null;

  const isContango = activeVal !== null && activeVal > 0.05;
  const isBackwardation = activeVal !== null && activeVal < -0.05;

  return (
    <div className="relative rounded-xl border border-slate-800 bg-[#0f1420] overflow-hidden">
      <div className="pointer-events-none absolute top-3 left-3 z-10 flex flex-wrap items-center gap-x-3.5 gap-y-1 rounded-lg bg-[#0b0f19]/90 px-3 py-1.5 text-xs backdrop-blur border border-slate-800/80">
        <span className="font-semibold text-slate-100">
          {metricSource === "vx" ? "VX Futures (M2 − M1)" : "VIX3M − Spot VIX"}
        </span>
        {activeItem && (
          <>
            <span className="text-slate-400">{activeItem.time}</span>
            {activeVal !== null && (
              <>
                <span
                  className={`rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide ${
                    isContango
                      ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30"
                      : isBackwardation
                        ? "bg-rose-500/20 text-rose-300 border border-rose-500/30"
                        : "bg-slate-700/60 text-slate-300"
                  }`}
                >
                  {isContango ? "Contango" : isBackwardation ? "Backwardation" : "Flat"}
                </span>
                <span
                  className={`font-mono font-semibold ${
                    activeVal >= 0 ? "text-emerald-400" : "text-rose-400"
                  }`}
                >
                  {activeVal >= 0 ? "+" : ""}
                  {activeVal.toFixed(2)}
                  {unit === "pct" ? "%" : " pts"}
                </span>
              </>
            )}
            {metricSource === "vx" &&
              activeItem.vx1_settle !== null &&
              activeItem.vx2_settle !== null && (
                <span className="text-slate-300 font-mono">
                  <span className="text-sky-400">
                    M1({activeItem.vx1_label}): {activeItem.vx1_settle.toFixed(2)}
                  </span>{" "}
                  ·{" "}
                  <span className="text-violet-400">
                    M2({activeItem.vx2_label}): {activeItem.vx2_settle.toFixed(2)}
                  </span>
                </span>
              )}
            {activeItem.vix_close !== null && (
              <span className="text-slate-400 font-mono">
                Spot VIX {activeItem.vix_close.toFixed(2)}
              </span>
            )}
            {activeSpy !== undefined && (
              <span className="text-slate-200 font-mono">
                SPY ${activeSpy.toFixed(2)}
              </span>
            )}
          </>
        )}
      </div>

      <div ref={containerRef} className="w-full h-[380px]" />
    </div>
  );
}
