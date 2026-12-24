import { useEffect, useMemo, useRef, useState } from "react";
import {
  CandlestickSeries,
  ColorType,
  CrosshairMode,
  HistogramSeries,
  LineSeries,
  LineStyle,
  createChart,
  createSeriesMarkers,
  type IChartApi,
  type ISeriesApi,
  type ISeriesMarkersPluginApi,
  type SeriesMarker,
  type SeriesOptionsCommon,
  type Time,
  type WhitespaceData,
  type DeepPartial,
} from "lightweight-charts";
import type { CandleBar, FlaggedUpBar, IchimokuPayload, KalmanConePayload, KalmanConePoint } from "../types";
import { usePrefersDark } from "../hooks/useTheme";
import { formatPrice, getBarsPricePrecision } from "../utils/format";
import { IchimokuCloudSeries } from "./ichimokuSeries";
import { KalmanConeSeries, type KalmanConeData, type KalmanConeOptions } from "./kalmanConeSeries";

function getConeThemeOptions(isDark: boolean): Partial<KalmanConeOptions> {
  return isDark
    ? {
        outerFillColor: "rgba(56, 189, 248, 0.10)",
        innerFillColor: "rgba(56, 189, 248, 0.22)",
        outerStrokeColor: "rgba(56, 189, 248, 0.42)",
        innerStrokeColor: "rgba(56, 189, 248, 0.65)",
      }
    : {
        outerFillColor: "rgba(2, 132, 199, 0.08)",
        innerFillColor: "rgba(2, 132, 199, 0.18)",
        outerStrokeColor: "rgba(2, 132, 199, 0.35)",
        innerStrokeColor: "rgba(2, 132, 199, 0.58)",
      };
}

function getChartThemeOptions(isDark: boolean) {
  return {
    layout: {
      background: { type: ColorType.Solid, color: isDark ? "#0f1420" : "#ffffff" },
      textColor: isDark ? "#94a3b8" : "#475569",
      fontFamily: "Inter, ui-sans-serif, system-ui, sans-serif",
    },
    grid: {
      vertLines: { color: isDark ? "rgba(30, 41, 59, 0.7)" : "rgba(226, 232, 240, 0.9)" },
      horzLines: { color: isDark ? "rgba(30, 41, 59, 0.7)" : "rgba(226, 232, 240, 0.9)" },
    },
    crosshair: {
      mode: CrosshairMode.Normal,
      vertLine: {
        visible: true,
        color: isDark ? "rgba(148, 163, 184, 0.75)" : "rgba(100, 116, 139, 0.7)",
        width: 1 as const,
        style: LineStyle.Dashed,
        labelVisible: true,
        labelBackgroundColor: "#0284c7",
      },
      horzLine: {
        visible: true,
        color: isDark ? "rgba(148, 163, 184, 0.75)" : "rgba(100, 116, 139, 0.7)",
        width: 1 as const,
        style: LineStyle.Dashed,
        labelVisible: true,
        labelBackgroundColor: "#0284c7",
      },
    },
    rightPriceScale: {
      borderColor: isDark ? "#1e293b" : "#e2e8f0",
    },
    timeScale: {
      borderColor: isDark ? "#1e293b" : "#e2e8f0",
    },
  };
}

interface TradingChartProps {
  symbol: string;
  name: string;
  currency: string;
  bars: CandleBar[];
  ichimoku: IchimokuPayload;
  kalmanCone?: KalmanConePayload | null;
  flaggedBars: FlaggedUpBar[];
  returnMode: "close_to_close" | "open_to_close";
  showIchimoku: boolean;
  showCloud: boolean;
  showTenkanKijun: boolean;
  showChikou: boolean;
  showKalmanCone?: boolean;
  showKalmanLevel?: boolean;
  focusDate: string | null;
}

interface HoverReadout {
  time: string;
  open: number;
  high: number;
  low: number;
  close: number;
  pct: number | null;
  volume: number;
  tenkan?: number;
  kijun?: number;
  spanA?: number;
  spanB?: number;
  ev?: number;
}

interface ConeHoverReadout {
  step: number;
  point: KalmanConePoint;
}

export default function TradingChart({
  symbol,
  name,
  currency,
  bars,
  ichimoku,
  kalmanCone,
  flaggedBars,
  returnMode,
  showIchimoku,
  showCloud,
  showTenkanKijun,
  showChikou,
  showKalmanCone = true,
  showKalmanLevel = false,
  focusDate,
}: TradingChartProps) {
  const isDark = usePrefersDark();
  const isDarkRef = useRef<boolean>(isDark);
  isDarkRef.current = isDark;

  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const candleSeriesRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const tenkanSeriesRef = useRef<ISeriesApi<"Line"> | null>(null);
  const kijunSeriesRef = useRef<ISeriesApi<"Line"> | null>(null);
  const chikouSeriesRef = useRef<ISeriesApi<"Line"> | null>(null);
  const coneSeriesRef = useRef<ISeriesApi<
    "Custom",
    Time,
    KalmanConeData | WhitespaceData<Time>,
    KalmanConeOptions,
    DeepPartial<KalmanConeOptions & SeriesOptionsCommon>
  > | null>(null);
  const coneMedianRef = useRef<ISeriesApi<"Line"> | null>(null);
  const kalmanLevelRef = useRef<ISeriesApi<"Line"> | null>(null);
  const markersApiRef = useRef<ISeriesMarkersPluginApi<Time> | null>(null);

  const [hover, setHover] = useState<HoverReadout | null>(null);
  const [coneHover, setConeHover] = useState<ConeHoverReadout | null>(null);

  const barByTime = useMemo(() => {
    const map = new Map<string, CandleBar>();
    for (const b of bars) map.set(b.time, b);
    return map;
  }, [bars]);

  const coneByTime = useMemo(() => {
    const map = new Map<string, ConeHoverReadout>();
    if (!kalmanCone) return map;
    kalmanCone.cone.forEach((pt, idx) => {
      map.set(pt.time, { step: idx, point: pt });
    });
    return map;
  }, [kalmanCone]);

  const evByTime = useMemo(() => {
    const map = new Map<string, number>();
    if (!kalmanCone) return map;
    for (const p of kalmanCone.historical_vol_ann_pct ?? []) {
      map.set(p.time, p.value);
    }
    return map;
  }, [kalmanCone]);

  const ichimokuByTime = useMemo(() => {
    const map = new Map<
      string,
      { tenkan?: number; kijun?: number; spanA?: number; spanB?: number }
    >();
    for (const p of ichimoku.tenkan_sen) {
      map.set(p.time, { ...(map.get(p.time) ?? {}), tenkan: p.value });
    }
    for (const p of ichimoku.kijun_sen) {
      map.set(p.time, { ...(map.get(p.time) ?? {}), kijun: p.value });
    }
    for (const p of ichimoku.cloud) {
      map.set(p.time, { ...(map.get(p.time) ?? {}), spanA: p.spanA, spanB: p.spanB });
    }
    return map;
  }, [ichimoku]);

  const chartPrecision = useMemo(() => getBarsPricePrecision(bars), [bars]);

  const hasVolume = useMemo(() => bars.some((b) => b.volume > 0), [bars]);

  // Build chart & series when bars or Ichimoku lines/toggles change
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const dark = isDarkRef.current;
    const themeOptions = getChartThemeOptions(dark);
    const chart = createChart(container, {
      width: container.clientWidth,
      height: container.clientHeight || 420,
      ...themeOptions,
      rightPriceScale: {
        ...themeOptions.rightPriceScale,
        scaleMargins: { top: 0.08, bottom: hasVolume ? 0.2 : 0.08 },
      },
      timeScale: {
        ...themeOptions.timeScale,
        timeVisible: false,
        rightOffset: 10,
      },
    });
    chartRef.current = chart;

    const priceFormat = {
      type: "price" as const,
      precision: chartPrecision,
      minMove: Number((10 ** -chartPrecision).toFixed(chartPrecision)),
    };

    // 1. Ichimoku Kumo Cloud (under candlesticks)
    if (showIchimoku && showCloud && ichimoku.cloud.length > 0) {
      const cloudSeries = chart.addCustomSeries(new IchimokuCloudSeries(), {
        priceLineVisible: false,
        lastValueVisible: false,
        priceFormat,
      });
      cloudSeries.setData(
        ichimoku.cloud.map((c) => ({
          time: c.time as Time,
          spanA: c.spanA,
          spanB: c.spanB,
        }))
      );

      const spanASeries = chart.addSeries(LineSeries, {
        color: "rgba(38, 166, 154, 0.75)",
        lineWidth: 1,
        priceLineVisible: false,
        lastValueVisible: false,
        crosshairMarkerVisible: false,
        priceFormat,
      });
      spanASeries.setData(
        ichimoku.senkou_a.map((p) => ({ time: p.time as Time, value: p.value }))
      );

      const spanBSeries = chart.addSeries(LineSeries, {
        color: "rgba(239, 83, 80, 0.75)",
        lineWidth: 1,
        priceLineVisible: false,
        lastValueVisible: false,
        crosshairMarkerVisible: false,
        priceFormat,
      });
      spanBSeries.setData(
        ichimoku.senkou_b_line.map((p) => ({ time: p.time as Time, value: p.value }))
      );
    }

    // 1b. Kalman-Net Forward Volatility Projection Cone (under candlesticks, above Kumo)
    if (showKalmanCone && kalmanCone && kalmanCone.cone.length > 1) {
      const coneSeries = chart.addCustomSeries(new KalmanConeSeries(), {
        ...getConeThemeOptions(dark),
        priceLineVisible: false,
        lastValueVisible: false,
        priceFormat,
      });
      coneSeries.setData(
        kalmanCone.cone.map((pt) => ({
          time: pt.time as Time,
          median: pt.median,
          upper1s: pt.upper_1s,
          lower1s: pt.lower_1s,
          upper2s: pt.upper_2s,
          lower2s: pt.lower_2s,
        }))
      );
      coneSeriesRef.current = coneSeries;

      const coneMedian = chart.addSeries(LineSeries, {
        color: dark ? "#38bdf8" : "#0284c7",
        lineWidth: 2,
        lineStyle: LineStyle.Dashed,
        priceLineVisible: false,
        lastValueVisible: false,
        crosshairMarkerVisible: true,
        priceFormat,
      });
      coneMedian.setData(
        kalmanCone.cone.map((pt) => ({ time: pt.time as Time, value: pt.median }))
      );
      coneMedianRef.current = coneMedian;
    }

    // 2. Volume Histogram on bottom overlay (omitted for synthetic ratios with 0 volume)
    if (hasVolume) {
      const volumeSeries = chart.addSeries(HistogramSeries, {
        priceFormat: { type: "volume" },
        priceScaleId: "volume",
        priceLineVisible: false,
        lastValueVisible: false,
      });
      chart.priceScale("volume").applyOptions({
        scaleMargins: { top: 0.82, bottom: 0 },
      });
      volumeSeries.setData(
        bars.map((b) => ({
          time: b.time as Time,
          value: b.volume,
          color:
            b.close >= b.open ? "rgba(38, 166, 154, 0.32)" : "rgba(239, 83, 80, 0.32)",
        }))
      );
    }

    // 3. Candlesticks
    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: "#26a69a",
      downColor: "#ef5350",
      borderUpColor: "#26a69a",
      borderDownColor: "#ef5350",
      wickUpColor: "#26a69a",
      wickDownColor: "#ef5350",
      priceFormat,
    });
    candleSeries.setData(
      bars.map((b) => ({
        time: b.time as Time,
        open: b.open,
        high: b.high,
        low: b.low,
        close: b.close,
      }))
    );
    candleSeriesRef.current = candleSeries;

    // 4. Tenkan-sen, Kijun-sen, Chikou Span
    if (showIchimoku && showTenkanKijun) {
      const tenkanSeries = chart.addSeries(LineSeries, {
        color: dark ? "#38bdf8" : "#0284c7",
        lineWidth: 1,
        priceLineVisible: false,
        lastValueVisible: false,
        priceFormat,
      });
      tenkanSeries.setData(
        ichimoku.tenkan_sen.map((p) => ({ time: p.time as Time, value: p.value }))
      );
      tenkanSeriesRef.current = tenkanSeries;

      const kijunSeries = chart.addSeries(LineSeries, {
        color: dark ? "#f97316" : "#ea580c",
        lineWidth: 1,
        priceLineVisible: false,
        lastValueVisible: false,
        priceFormat,
      });
      kijunSeries.setData(
        ichimoku.kijun_sen.map((p) => ({ time: p.time as Time, value: p.value }))
      );
      kijunSeriesRef.current = kijunSeries;
    }

    if (showIchimoku && showChikou) {
      const chikouSeries = chart.addSeries(LineSeries, {
        color: dark ? "#c084fc" : "#9333ea",
        lineWidth: 1,
        lineStyle: LineStyle.Dotted,
        priceLineVisible: false,
        lastValueVisible: false,
        priceFormat,
      });
      chikouSeries.setData(
        ichimoku.chikou_span.map((p) => ({ time: p.time as Time, value: p.value }))
      );
      chikouSeriesRef.current = chikouSeries;
    }

    if (showKalmanLevel && kalmanCone && kalmanCone.historical_level.length > 0) {
      const lvlSeries = chart.addSeries(LineSeries, {
        color: dark ? "rgba(125, 211, 252, 0.72)" : "rgba(3, 105, 161, 0.70)",
        lineWidth: 1,
        lineStyle: LineStyle.Solid,
        priceLineVisible: false,
        lastValueVisible: false,
        priceFormat,
      });
      lvlSeries.setData(
        kalmanCone.historical_level.map((p) => ({ time: p.time as Time, value: p.value }))
      );
      kalmanLevelRef.current = lvlSeries;
    }

    // 5. Markers plugin (v5 createSeriesMarkers)
    const markersApi = createSeriesMarkers(candleSeries, []);
    markersApiRef.current = markersApi;

    chart.timeScale().fitContent();

    chart.subscribeCrosshairMove((param) => {
      if (!param.time) {
        setHover(null);
        setConeHover(null);
        return;
      }
      const key = String(param.time);
      const bar = barByTime.get(key);
      if (!bar) {
        setHover(null);
        setConeHover(showKalmanCone ? (coneByTime.get(key) ?? null) : null);
        return;
      }
      setConeHover(null);
      const ichi = ichimokuByTime.get(key);
      setHover({
        time: bar.time,
        open: bar.open,
        high: bar.high,
        low: bar.low,
        close: bar.close,
        pct:
          returnMode === "close_to_close"
            ? bar.close_to_close_pct
            : bar.open_to_close_pct,
        volume: bar.volume,
        tenkan: ichi?.tenkan,
        kijun: ichi?.kijun,
        spanA: ichi?.spanA,
        spanB: ichi?.spanB,
        ev: evByTime.get(key),
      });
    });

    const resizeObserver = new ResizeObserver((entries) => {
      for (const entry of entries) {
        if (entry.contentRect.width > 0) {
          chart.applyOptions({
            width: Math.floor(entry.contentRect.width),
            ...(entry.contentRect.height > 0
              ? { height: Math.floor(entry.contentRect.height) }
              : {}),
          });
        }
      }
    });
    resizeObserver.observe(container);

    return () => {
      resizeObserver.disconnect();
      markersApiRef.current = null;
      candleSeriesRef.current = null;
      tenkanSeriesRef.current = null;
      kijunSeriesRef.current = null;
      chikouSeriesRef.current = null;
      coneSeriesRef.current = null;
      coneMedianRef.current = null;
      kalmanLevelRef.current = null;
      chartRef.current = null;
      chart.remove();
    };
  }, [
    bars,
    ichimoku,
    kalmanCone,
    showIchimoku,
    showCloud,
    showTenkanKijun,
    showChikou,
    showKalmanCone,
    showKalmanLevel,
    barByTime,
    coneByTime,
    evByTime,
    ichimokuByTime,
    returnMode,
    chartPrecision,
    hasVolume,
  ]);

  // Apply light/dark chart theme updates in place without resetting zoom/pan
  useEffect(() => {
    const chart = chartRef.current;
    if (!chart) return;
    chart.applyOptions(getChartThemeOptions(isDark));
    tenkanSeriesRef.current?.applyOptions({ color: isDark ? "#38bdf8" : "#0284c7" });
    kijunSeriesRef.current?.applyOptions({ color: isDark ? "#f97316" : "#ea580c" });
    chikouSeriesRef.current?.applyOptions({ color: isDark ? "#c084fc" : "#9333ea" });
    coneSeriesRef.current?.applyOptions(getConeThemeOptions(isDark));
    coneMedianRef.current?.applyOptions({ color: isDark ? "#38bdf8" : "#0284c7" });
    kalmanLevelRef.current?.applyOptions({
      color: isDark ? "rgba(125, 211, 252, 0.72)" : "rgba(3, 105, 161, 0.70)",
    });
  }, [isDark]);

  // Dynamically update up-bar percentile markers without tearing down the chart
  useEffect(() => {
    const markersApi = markersApiRef.current;
    if (!markersApi) return;

    const sorted = [...flaggedBars].sort((a, b) => a.time.localeCompare(b.time));
    const markers: SeriesMarker<Time>[] = sorted.map((b) => ({
      time: b.time as Time,
      position: "belowBar",
      shape: "arrowUp",
      color: isDark ? "#facc15" : "#d97706",
      text: `+${b.return_pct.toFixed(1)}%`,
    }));
    markersApi.setMarkers(markers);
  }, [flaggedBars, isDark]);

  // Center chart on focusDate when user clicks a flagged up bar
  useEffect(() => {
    const chart = chartRef.current;
    if (!chart || !focusDate || bars.length === 0) return;
    const idx = bars.findIndex((b) => b.time === focusDate);
    if (idx === -1) return;
    const from = Math.max(0, idx - 25);
    const to = Math.min(bars.length - 1, idx + 25);
    chart.timeScale().setVisibleLogicalRange({ from, to });
  }, [focusDate, bars]);

  const latestBar = bars[bars.length - 1];
  const active = hover ?? (latestBar
    ? {
        time: latestBar.time,
        open: latestBar.open,
        high: latestBar.high,
        low: latestBar.low,
        close: latestBar.close,
        pct:
          returnMode === "close_to_close"
            ? latestBar.close_to_close_pct
            : latestBar.open_to_close_pct,
        volume: latestBar.volume,
        ...(ichimokuByTime.get(latestBar.time) ?? {}),
        ev: evByTime.get(latestBar.time) ?? kalmanCone?.pred_vol_21bar_ann_pct ?? undefined,
      }
    : null);

  return (
    <div className="relative rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1420] overflow-hidden">
      {/* Live TradingView-style OHLC & Ichimoku overlay legend */}
      <div className="border-b border-slate-200 dark:border-slate-800/80 bg-white/95 dark:bg-[#0b0f19]/90 px-3 py-2 text-[11px] sm:text-xs text-slate-600 dark:text-slate-300 flex flex-wrap items-center gap-x-3 sm:gap-x-4 gap-y-1 sm:pointer-events-none sm:absolute sm:top-3 sm:left-3 sm:z-10 sm:rounded-lg sm:border sm:py-1.5 sm:backdrop-blur">
        <span className="font-semibold text-slate-900 dark:text-slate-100">
          {name} <span className="text-slate-500 dark:text-slate-400 font-normal">({symbol})</span>
        </span>
        {currency && <span className="text-slate-500">{currency}</span>}
        {coneHover ? (
          <>
            <span className="text-sky-600 dark:text-sky-400 font-medium">
              Kalman +{coneHover.step} · {coneHover.point.time}
            </span>
            <span>
              Med{" "}
              <strong className="text-slate-900 dark:text-slate-200">
                {formatPrice(coneHover.point.median, chartPrecision)}
              </strong>
            </span>
            <span className="text-sky-700 dark:text-sky-300">
              ±1σ [{formatPrice(coneHover.point.lower_1s, chartPrecision)}–
              {formatPrice(coneHover.point.upper_1s, chartPrecision)}]
            </span>
            <span className="text-slate-500 dark:text-slate-400">
              ±2σ [{formatPrice(coneHover.point.lower_2s, chartPrecision)}–
              {formatPrice(coneHover.point.upper_2s, chartPrecision)}]
            </span>
          </>
        ) : (
          active && (
            <>
              <span className="text-slate-500 dark:text-slate-400">{active.time}</span>
              <span>
                O <strong className="text-slate-900 dark:text-slate-200">{formatPrice(active.open, chartPrecision)}</strong>
              </span>
              <span>
                H <strong className="text-slate-900 dark:text-slate-200">{formatPrice(active.high, chartPrecision)}</strong>
              </span>
              <span>
                L <strong className="text-slate-900 dark:text-slate-200">{formatPrice(active.low, chartPrecision)}</strong>
              </span>
              <span>
                C <strong className="text-slate-900 dark:text-slate-200">{formatPrice(active.close, chartPrecision)}</strong>
              </span>
              {active.pct !== null && (
                <span
                  className={
                    active.pct >= 0
                      ? "font-medium text-emerald-600 dark:text-emerald-400"
                      : "font-medium text-rose-600 dark:text-rose-400"
                  }
                >
                  {active.pct >= 0 ? "+" : ""}
                  {active.pct.toFixed(2)}%
                </span>
              )}
              {showIchimoku && active.tenkan !== undefined && (
                <span className="text-sky-600 dark:text-sky-400">
                  T:{formatPrice(active.tenkan, chartPrecision)}
                </span>
              )}
              {showIchimoku && active.kijun !== undefined && (
                <span className="text-orange-600 dark:text-orange-400">
                  K:{formatPrice(active.kijun, chartPrecision)}
                </span>
              )}
              {active.ev !== undefined && (
                <span className="text-teal-600 dark:text-teal-400">
                  EV:{active.ev.toFixed(1)}%
                </span>
              )}
            </>
          )
        )}
      </div>

      {/* Legend chips */}
      <div className="pointer-events-none absolute top-3 right-16 z-10 hidden xl:flex items-center gap-3 rounded-lg bg-white/90 dark:bg-[#0b0f19]/80 px-2.5 py-1 text-[11px] text-slate-700 dark:text-slate-300 border border-slate-200 dark:border-slate-800/80">
        <span className="flex items-center gap-1">
          <span className="inline-block h-2 w-2 rounded-full bg-amber-500 dark:bg-yellow-400" />
          Top Up-Bar
        </span>
        {showIchimoku && showTenkanKijun && (
          <>
            <span className="flex items-center gap-1">
              <span className="inline-block h-0.5 w-3 bg-sky-600 dark:bg-sky-400" /> Tenkan
            </span>
            <span className="flex items-center gap-1">
              <span className="inline-block h-0.5 w-3 bg-orange-600 dark:bg-orange-500" /> Kijun
            </span>
          </>
        )}
        {showIchimoku && showChikou && (
          <span className="flex items-center gap-1">
            <span className="inline-block h-0.5 w-3 bg-purple-600 dark:bg-purple-400" /> Chikou
          </span>
        )}
        {showIchimoku && showCloud && (
          <span className="flex items-center gap-1">
            <span className="inline-block h-2.5 w-2.5 rounded-sm bg-emerald-500/40 border border-emerald-500/60 dark:border-emerald-400/60" />
            Kumo
          </span>
        )}
        {showKalmanCone && kalmanCone && kalmanCone.cone.length > 1 && (
          <span className="flex items-center gap-1">
            <span className="inline-block h-2.5 w-2.5 rounded-sm bg-sky-500/25 border border-sky-500/60" />
            Kalman ±1σ/±2σ
          </span>
        )}
      </div>

      <div ref={containerRef} className="w-full h-[360px] sm:h-[460px] lg:h-[520px] cursor-crosshair" />
    </div>
  );
}
