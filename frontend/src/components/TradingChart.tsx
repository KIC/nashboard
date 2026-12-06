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
  type Time,
} from "lightweight-charts";
import type { CandleBar, FlaggedUpBar, IchimokuPayload } from "../types";
import { formatPrice, getBarsPricePrecision } from "../utils/format";
import { IchimokuCloudSeries } from "./ichimokuSeries";

interface TradingChartProps {
  symbol: string;
  name: string;
  currency: string;
  bars: CandleBar[];
  ichimoku: IchimokuPayload;
  flaggedBars: FlaggedUpBar[];
  returnMode: "close_to_close" | "open_to_close";
  showIchimoku: boolean;
  showCloud: boolean;
  showTenkanKijun: boolean;
  showChikou: boolean;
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
}

export default function TradingChart({
  symbol,
  name,
  currency,
  bars,
  ichimoku,
  flaggedBars,
  returnMode,
  showIchimoku,
  showCloud,
  showTenkanKijun,
  showChikou,
  focusDate,
}: TradingChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const candleSeriesRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const markersApiRef = useRef<ISeriesMarkersPluginApi<Time> | null>(null);

  const [hover, setHover] = useState<HoverReadout | null>(null);

  const barByTime = useMemo(() => {
    const map = new Map<string, CandleBar>();
    for (const b of bars) map.set(b.time, b);
    return map;
  }, [bars]);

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

    const chart = createChart(container, {
      width: container.clientWidth,
      height: 520,
      layout: {
        background: { type: ColorType.Solid, color: "#0f1420" },
        textColor: "#94a3b8",
        fontFamily: "Inter, ui-sans-serif, system-ui, sans-serif",
      },
      grid: {
        vertLines: { color: "rgba(30, 41, 59, 0.7)" },
        horzLines: { color: "rgba(30, 41, 59, 0.7)" },
      },
      crosshair: {
        mode: CrosshairMode.Normal,
        vertLine: {
          visible: true,
          color: "rgba(148, 163, 184, 0.75)",
          width: 1,
          style: LineStyle.Dashed,
          labelVisible: true,
          labelBackgroundColor: "#0284c7",
        },
        horzLine: {
          visible: true,
          color: "rgba(148, 163, 184, 0.75)",
          width: 1,
          style: LineStyle.Dashed,
          labelVisible: true,
          labelBackgroundColor: "#0284c7",
        },
      },
      rightPriceScale: {
        borderColor: "#1e293b",
        scaleMargins: { top: 0.08, bottom: hasVolume ? 0.2 : 0.08 },
      },
      timeScale: {
        borderColor: "#1e293b",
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
        color: "#38bdf8",
        lineWidth: 1,
        priceLineVisible: false,
        lastValueVisible: false,
        priceFormat,
      });
      tenkanSeries.setData(
        ichimoku.tenkan_sen.map((p) => ({ time: p.time as Time, value: p.value }))
      );

      const kijunSeries = chart.addSeries(LineSeries, {
        color: "#f97316",
        lineWidth: 1,
        priceLineVisible: false,
        lastValueVisible: false,
        priceFormat,
      });
      kijunSeries.setData(
        ichimoku.kijun_sen.map((p) => ({ time: p.time as Time, value: p.value }))
      );
    }

    if (showIchimoku && showChikou) {
      const chikouSeries = chart.addSeries(LineSeries, {
        color: "#c084fc",
        lineWidth: 1,
        lineStyle: LineStyle.Dotted,
        priceLineVisible: false,
        lastValueVisible: false,
        priceFormat,
      });
      chikouSeries.setData(
        ichimoku.chikou_span.map((p) => ({ time: p.time as Time, value: p.value }))
      );
    }

    // 5. Markers plugin (v5 createSeriesMarkers)
    const markersApi = createSeriesMarkers(candleSeries, []);
    markersApiRef.current = markersApi;

    chart.timeScale().fitContent();

    chart.subscribeCrosshairMove((param) => {
      if (!param.time) {
        setHover(null);
        return;
      }
      const key = String(param.time);
      const bar = barByTime.get(key);
      if (!bar) {
        setHover(null);
        return;
      }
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
      });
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
      markersApiRef.current = null;
      candleSeriesRef.current = null;
      chartRef.current = null;
      chart.remove();
    };
  }, [
    bars,
    ichimoku,
    showIchimoku,
    showCloud,
    showTenkanKijun,
    showChikou,
    barByTime,
    ichimokuByTime,
    returnMode,
    chartPrecision,
    hasVolume,
  ]);

  // Dynamically update up-bar percentile markers without tearing down the chart
  useEffect(() => {
    const markersApi = markersApiRef.current;
    if (!markersApi) return;

    const sorted = [...flaggedBars].sort((a, b) => a.time.localeCompare(b.time));
    const markers: SeriesMarker<Time>[] = sorted.map((b) => ({
      time: b.time as Time,
      position: "belowBar",
      shape: "arrowUp",
      color: "#facc15",
      text: `+${b.return_pct.toFixed(1)}%`,
    }));
    markersApi.setMarkers(markers);
  }, [flaggedBars]);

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
      }
    : null);

  return (
    <div className="relative rounded-xl border border-slate-800 bg-[#0f1420] overflow-hidden">
      {/* Live TradingView-style OHLC & Ichimoku overlay legend */}
      <div className="pointer-events-none absolute top-3 left-3 z-10 flex flex-wrap items-center gap-x-4 gap-y-1 rounded-lg bg-[#0b0f19]/85 px-3 py-1.5 text-xs backdrop-blur border border-slate-800/80">
        <span className="font-semibold text-slate-100">
          {name} <span className="text-slate-400 font-normal">({symbol})</span>
        </span>
        {currency && <span className="text-slate-500">{currency}</span>}
        {active && (
          <>
            <span className="text-slate-400">{active.time}</span>
            <span>
              O <strong className="text-slate-200">{formatPrice(active.open, chartPrecision)}</strong>
            </span>
            <span>
              H <strong className="text-slate-200">{formatPrice(active.high, chartPrecision)}</strong>
            </span>
            <span>
              L <strong className="text-slate-200">{formatPrice(active.low, chartPrecision)}</strong>
            </span>
            <span>
              C <strong className="text-slate-200">{formatPrice(active.close, chartPrecision)}</strong>
            </span>
            {active.pct !== null && (
              <span
                className={
                  active.pct >= 0
                    ? "font-medium text-emerald-400"
                    : "font-medium text-rose-400"
                }
              >
                {active.pct >= 0 ? "+" : ""}
                {active.pct.toFixed(2)}%
              </span>
            )}
            {showIchimoku && active.tenkan !== undefined && (
              <span className="text-sky-400">
                T:{formatPrice(active.tenkan, chartPrecision)}
              </span>
            )}
            {showIchimoku && active.kijun !== undefined && (
              <span className="text-orange-400">
                K:{formatPrice(active.kijun, chartPrecision)}
              </span>
            )}
          </>
        )}
      </div>

      {/* Legend chips */}
      <div className="pointer-events-none absolute top-3 right-16 z-10 hidden xl:flex items-center gap-3 rounded-lg bg-[#0b0f19]/80 px-2.5 py-1 text-[11px] text-slate-300 border border-slate-800/80">
        <span className="flex items-center gap-1">
          <span className="inline-block h-2 w-2 rounded-full bg-yellow-400" />
          Top Up-Bar
        </span>
        {showIchimoku && showTenkanKijun && (
          <>
            <span className="flex items-center gap-1">
              <span className="inline-block h-0.5 w-3 bg-sky-400" /> Tenkan
            </span>
            <span className="flex items-center gap-1">
              <span className="inline-block h-0.5 w-3 bg-orange-500" /> Kijun
            </span>
          </>
        )}
        {showIchimoku && showChikou && (
          <span className="flex items-center gap-1">
            <span className="inline-block h-0.5 w-3 bg-purple-400" /> Chikou
          </span>
        )}
        {showIchimoku && showCloud && (
          <span className="flex items-center gap-1">
            <span className="inline-block h-2.5 w-2.5 rounded-sm bg-emerald-500/40 border border-emerald-400/60" />
            Kumo
          </span>
        )}
      </div>

      <div ref={containerRef} className="w-full h-[520px] cursor-crosshair" />
    </div>
  );
}
