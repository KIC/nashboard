import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  CandlestickChart,
  Clock,
  Grid2x2,
  LayoutGrid,
  ListChecks,
  RefreshCw,
  Search,
  SlidersHorizontal,
  Table2,
  Waves,
  X,
} from "lucide-react";
import { api, type HistoryQueryParams } from "../api/client";
import type {
  Sp500ConfigResponse,
  Sp500HeatmapResponse,
  Sp500HistoryResponse,
  Sp500StockDetailResponse,
  Sp500StockMetric,
  Sp500StreamPoint,
} from "../types";
import { formatCompactUsd, formatPrice } from "../utils/format";
import {
  divergingColor,
  returnToColorScore,
  STREAM_PALETTE_DARK,
  STREAM_PALETTE_LIGHT,
} from "../utils/sentiment";
import { usePrefersDark } from "../hooks/useTheme";
import CandlestickIchimokuPanel, { type PeriodOption } from "./CandlestickIchimokuPanel";
import ChartGuideCard from "./ChartGuideCard";
import { LoadingOverlay, LoadingSpinner } from "./LoadingState";
import SectorRotationPredictor from "./SectorRotationPredictor";
import SegmentedControl from "./SegmentedControl";
import Sp500Treemap from "./Sp500Treemap";
import Streamgraph, { type StreamgraphSeries } from "./Streamgraph";

const TIMEFRAME_OPTIONS = [
  { label: "1D", value: "1d" },
  { label: "3D", value: "3d" },
  { label: "1W", value: "1w" },
  { label: "2W", value: "2w" },
  { label: "1M", value: "1m" },
  { label: "3M", value: "3m" },
  { label: "6M", value: "6m" },
  { label: "1Y", value: "1y" },
];

type StreamTimeframeId = "1m" | "3m" | "6m" | "1y" | "max";

const SP500_CHART_PERIODS: readonly PeriodOption[] = [
  { id: "1mo", label: "1M" },
  { id: "3mo", label: "3M" },
  { id: "6mo", label: "6M" },
  { id: "1y", label: "1Y" },
  { id: "2y", label: "2Y" },
  { id: "3y", label: "3Y" },
  { id: "5y", label: "5Y" },
  { id: "max", label: "MAX" },
];

type TableSortKey =
  | "rank"
  | "abs_flow_pct"
  | "net_flow_pct"
  | "period_return_pct"
  | "gross_turnover_pct"
  | "market_cap"
  | "net_dollar_volume";

type ChartTarget =
  | { kind: "stock"; symbol: string }
  | { kind: "sector"; sector: string };

function fmtSignedPct(val: number, digits = 2): string {
  return `${val >= 0 ? "+" : ""}${val.toFixed(digits)}%`;
}

export default function Sp500Tab() {
  const isDark = usePrefersDark();
  const [config, setConfig] = useState<Sp500ConfigResponse | null>(null);
  const [configLoading, setConfigLoading] = useState<boolean>(true);
  const [timeframe, setTimeframe] = useState<string>("3d");
  const [historyTimeframe, setHistoryTimeframe] = useState<StreamTimeframeId>("3m");
  const [windowDays, setWindowDays] = useState<number>(5);
  const [debouncedWindowDays, setDebouncedWindowDays] = useState<number>(5);
  const [viewMode, setViewMode] = useState<"treemap" | "table">("treemap");
  const [treemapGroup, setTreemapGroup] = useState<"sector" | "global">("sector");
  const [sectorFilter, setSectorFilter] = useState<string>("ALL");
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [tableSort, setTableSort] = useState<TableSortKey>("rank");

  const [historyMode, setHistoryMode] = useState<"stocks" | "sectors">("stocks");
  const [streamColorMode, setStreamColorMode] = useState<"signal" | "series">("signal");
  const [focusedSymbols, setFocusedSymbols] = useState<string[]>([]);

  const [heatmap, setHeatmap] = useState<Sp500HeatmapResponse | null>(null);
  const [history, setHistory] = useState<Sp500HistoryResponse | null>(null);
  const [chartTarget, setChartTarget] = useState<ChartTarget | null>(null);
  const [activeStock, setActiveStock] = useState<Sp500StockMetric | null>(null);
  const [stockDetail, setStockDetail] = useState<Sp500StockDetailResponse | null>(null);
  const [detailLoading, setDetailLoading] = useState<boolean>(false);

  const chartSectionRef = useRef<HTMLDivElement | null>(null);
  const heatmapReqIdRef = useRef(0);
  const historyReqIdRef = useRef(0);

  const [heatmapLoading, setHeatmapLoading] = useState<boolean>(true);
  const [historyLoading, setHistoryLoading] = useState<boolean>(true);
  const [heatmapError, setHeatmapError] = useState<string | null>(null);
  const [historyError, setHistoryError] = useState<string | null>(null);

  const fetchHeatmap = useCallback(
    async (silent = false) => {
      const reqId = ++heatmapReqIdRef.current;
      if (!silent) {
        setHeatmapError(null);
        setHeatmapLoading(true);
      }
      try {
        const hmRes = await api.getSp500Heatmap({ timeframe, sector: sectorFilter });
        if (reqId === heatmapReqIdRef.current) {
          setHeatmap(hmRes);
        }
      } catch (err) {
        if (!silent && reqId === heatmapReqIdRef.current) {
          setHeatmapError(
            err instanceof Error ? err.message : "Failed to load S&P 500 heatmap data"
          );
        }
      } finally {
        if (!silent && reqId === heatmapReqIdRef.current) {
          setHeatmapLoading(false);
        }
      }
    },
    [timeframe, sectorFilter]
  );

  useEffect(() => {
    const timer = window.setTimeout(() => {
      setDebouncedWindowDays(windowDays);
    }, 150);
    return () => window.clearTimeout(timer);
  }, [windowDays]);

  const fetchHistory = useCallback(
    async (silent = false) => {
      const reqId = ++historyReqIdRef.current;
      if (!silent) {
        setHistoryError(null);
        setHistoryLoading(true);
      }
      try {
        const histRes = await api.getSp500History({
          timeframe,
          history_timeframe: historyTimeframe,
          window_days: debouncedWindowDays,
          sector: sectorFilter,
          tickers: focusedSymbols.length > 0 ? focusedSymbols : undefined,
          include_sectors: historyMode === "sectors",
          include_tickers: historyMode === "stocks",
        });
        if (reqId === historyReqIdRef.current) {
          setHistory(histRes);
        }
      } catch (err) {
        if (!silent && reqId === historyReqIdRef.current) {
          setHistoryError(
            err instanceof Error ? err.message : "Failed to load S&P 500 flow history"
          );
        }
      } finally {
        if (!silent && reqId === historyReqIdRef.current) {
          setHistoryLoading(false);
        }
      }
    },
    [timeframe, historyTimeframe, debouncedWindowDays, sectorFilter, focusedSymbols, historyMode]
  );

  useEffect(() => {
    let cancelled = false;
    setConfigLoading(true);
    api
      .getSp500Config()
      .then((res) => {
        if (!cancelled) setConfig(res);
      })
      .catch(() => {})
      .finally(() => {
        if (!cancelled) setConfigLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    void fetchHeatmap(false);
    return () => {
      heatmapReqIdRef.current++;
    };
  }, [fetchHeatmap]);

  useEffect(() => {
    void fetchHistory(false);
    return () => {
      historyReqIdRef.current++;
    };
  }, [fetchHistory]);

  // Poll gently while background sync is running (5s while empty, 15s once populated)
  const hasHeatmapStocks = (heatmap?.stocks.length ?? 0) > 0;
  useEffect(() => {
    if (heatmap?.sync_status.status !== "syncing") return;
    const intervalMs = hasHeatmapStocks ? 15000 : 5000;
    const timer = window.setInterval(() => {
      void fetchHeatmap(true);
      if (!hasHeatmapStocks) {
        void fetchHistory(true);
      }
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [heatmap?.sync_status.status, hasHeatmapStocks, fetchHeatmap, fetchHistory]);

  useEffect(() => {
    if (!activeStock) {
      setStockDetail(null);
      return;
    }
    let cancelled = false;
    setDetailLoading(true);
    api
      .getSp500StockDetail(activeStock.symbol, timeframe)
      .then((res) => {
        if (!cancelled) setStockDetail(res);
      })
      .catch(() => {
        if (!cancelled) setStockDetail(null);
      })
      .finally(() => {
        if (!cancelled) setDetailLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeStock, timeframe]);

  const toggleTickerFocus = (symbol: string) => {
    const cap = config?.history_max_tickers ?? 12;
    setFocusedSymbols((prev) => {
      if (prev.includes(symbol)) return prev.filter((s) => s !== symbol);
      const next = [...prev, symbol];
      return cap > 0 ? next.slice(0, cap) : next;
    });
  };

  useEffect(() => {
    const stocks = heatmap?.stocks ?? [];
    if (stocks.length === 0) return;
    setChartTarget((prev) => {
      if (prev?.kind === "sector") return prev;
      if (prev?.kind === "stock" && stocks.some((s) => s.symbol === prev.symbol)) {
        return prev;
      }
      return { kind: "stock", symbol: stocks[0].symbol };
    });
  }, [heatmap?.stocks]);

  const selectedStockMeta = useMemo(() => {
    if (chartTarget?.kind !== "stock" || !heatmap?.stocks) return null;
    return heatmap.stocks.find((s) => s.symbol === chartTarget.symbol) ?? null;
  }, [chartTarget, heatmap?.stocks]);

  const selectedSectorMeta = useMemo(() => {
    if (chartTarget?.kind !== "sector" || !heatmap?.sectors) return null;
    return heatmap.sectors.find((s) => s.sector === chartTarget.sector) ?? null;
  }, [chartTarget, heatmap?.sectors]);

  const selectedSectorEtf = useMemo(() => {
    if (chartTarget?.kind !== "sector") return null;
    return (
      selectedSectorMeta?.etf_symbol ??
      config?.sector_etfs?.[chartTarget.sector] ??
      null
    );
  }, [chartTarget, selectedSectorMeta, config?.sector_etfs]);

  const highlightedSymbols = useMemo(() => {
    const set = new Set(focusedSymbols);
    if (chartTarget?.kind === "stock") set.add(chartTarget.symbol);
    return Array.from(set);
  }, [focusedSymbols, chartTarget]);

  const scrollToChart = useCallback(() => {
    window.requestAnimationFrame(() => {
      chartSectionRef.current?.scrollIntoView({
        behavior: "smooth",
        block: "nearest",
      });
    });
  }, []);

  const handleSelectSymbolForChart = useCallback(
    (symbol: string, scrollIntoView = false) => {
      setChartTarget({ kind: "stock", symbol });
      if (scrollIntoView) scrollToChart();
    },
    [scrollToChart]
  );

  const handleSelectSectorForChart = useCallback(
    (sector: string, scrollIntoView = false) => {
      setChartTarget({ kind: "sector", sector });
      if (scrollIntoView) scrollToChart();
    },
    [scrollToChart]
  );

  const fetchSelectedChartHistory = useCallback(
    (params: HistoryQueryParams) => {
      if (!chartTarget) {
        return Promise.reject(new Error("No chart target selected"));
      }
      if (chartTarget.kind === "sector") {
        return api.getSp500SectorHistory({ ...params, sector: chartTarget.sector });
      }
      return api.getSp500StockHistory({ ...params, symbol: chartTarget.symbol });
    },
    [chartTarget]
  );

  const streamMaxYears = config?.stream_max_years ?? 3;

  const streamTimeframeOptions = useMemo<
    Array<{ id: StreamTimeframeId; label: string }>
  >(() => {
    const opts: Array<{ id: StreamTimeframeId; label: string }> = [
      { id: "1m", label: "1M" },
      { id: "3m", label: "3M" },
      { id: "6m", label: "6M" },
    ];
    if (streamMaxYears === 0 || streamMaxYears > 1) {
      opts.push({ id: "1y", label: "1Y" });
    }
    opts.push({
      id: "max",
      label: streamMaxYears > 0 ? `${streamMaxYears}Y` : "ALL",
    });
    return opts;
  }, [streamMaxYears]);

  useEffect(() => {
    if (streamMaxYears === 1 && historyTimeframe === "1y") {
      setHistoryTimeframe("max");
    }
  }, [streamMaxYears, historyTimeframe]);

  const activeStreamTimeframeLabel =
    streamTimeframeOptions.find((opt) => opt.id === historyTimeframe)?.label ??
    historyTimeframe.toUpperCase();

  const availableSectors = useMemo(
    () => (heatmap?.sectors ?? []).map((s) => s.sector),
    [heatmap]
  );

  const filteredTableStocks = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const list = (heatmap?.stocks ?? []).filter((s) => {
      if (!q) return true;
      return (
        s.display_symbol.toLowerCase().includes(q) ||
        s.name.toLowerCase().includes(q) ||
        s.sector.toLowerCase().includes(q)
      );
    });
    const sorted = [...list];
    sorted.sort((a, b) => {
      if (tableSort === "rank") return a.rank - b.rank;
      if (tableSort === "abs_flow_pct") return b.abs_flow_pct - a.abs_flow_pct;
      if (tableSort === "net_flow_pct") return b.net_flow_pct - a.net_flow_pct;
      if (tableSort === "period_return_pct") return b.period_return_pct - a.period_return_pct;
      if (tableSort === "gross_turnover_pct") return b.gross_turnover_pct - a.gross_turnover_pct;
      if (tableSort === "market_cap") return b.market_cap - a.market_cap;
      return b.net_dollar_volume - a.net_dollar_volume;
    });
    return sorted;
  }, [heatmap, searchQuery, tableSort]);

  const dailySatPct = history?.color_saturation_pct ?? config?.color_saturation_pct ?? 3.0;
  const treemapSatPct = heatmap?.color_saturation_pct ?? dailySatPct;

  const streamSeries = useMemo<StreamgraphSeries<Sp500StreamPoint>[]>(() => {
    if (!history) return [];
    const source = historyMode === "stocks" ? history.ticker_series : history.sector_series;
    return source.map((s) => ({
      key: s.key,
      label:
        historyMode === "stocks"
          ? s.rank
            ? `${s.label} #${s.rank}`
            : s.label
          : s.etf_symbol
            ? `${s.label} (${s.etf_symbol})`
            : s.label,
      points: s.points.map((pt) => ({
        day: pt.day,
        thickness: Math.max(0, pt.ma_rel_vol_pct),
        colorScore: returnToColorScore(pt.ma_return_pct, dailySatPct),
        meta: pt,
      })),
    }));
  }, [history, historyMode, dailySatPct]);

  const syncStatus = heatmap?.sync_status;

  return (
    <div className="space-y-6">
      {/* Top Controls */}
      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-4">
          {/* Timeframe */}
          <div className="space-y-1 max-w-full">
            <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Timeframe
            </div>
            <div className="inline-flex max-w-full overflow-x-auto rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-100 dark:bg-[#0b0f19] p-0.5">
              {TIMEFRAME_OPTIONS.map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() => setTimeframe(opt.value)}
                  className={`shrink-0 whitespace-nowrap px-2 sm:px-2.5 py-1 text-xs font-medium rounded-md transition ${
                    timeframe === opt.value
                      ? "bg-sky-600 text-white"
                      : "text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          {/* View Mode */}
          <div className="space-y-1">
            <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500 dark:text-slate-400">
              View
            </div>
            <SegmentedControl
              value={viewMode}
              onChange={setViewMode}
              options={[
                { id: "treemap", label: "Treemap", icon: <LayoutGrid className="h-3.5 w-3.5" /> },
                { id: "table", label: "Table", icon: <Table2 className="h-3.5 w-3.5" /> },
              ]}
            />
          </div>

          {/* Grouping or Table Sort */}
          {viewMode === "treemap" ? (
            <div className="space-y-1">
              <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500 dark:text-slate-400">
                Grouping
              </div>
              <SegmentedControl
                value={treemapGroup}
                onChange={setTreemapGroup}
                variant="subtle"
                options={[
                  { id: "sector", label: "By Sector" },
                  { id: "global", label: "Global" },
                ]}
              />
            </div>
          ) : (
            <div className="space-y-1">
              <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500 dark:text-slate-400">
                Sort
              </div>
              <select
                value={tableSort}
                onChange={(e) => setTableSort(e.target.value as TableSortKey)}
                className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19] px-2.5 py-1.5 text-xs text-slate-800 dark:text-slate-200 focus:border-sky-500 focus:outline-none"
              >
                <option value="rank">Rank (|Net Flow %|)</option>
                <option value="net_flow_pct">Highest Net Flow %</option>
                <option value="period_return_pct">Highest Return %</option>
                <option value="gross_turnover_pct">Gross Turnover %</option>
                <option value="net_dollar_volume">Net $ Volume</option>
                <option value="market_cap">Market Cap</option>
              </select>
            </div>
          )}

          {/* Sector Filter */}
          <div className="space-y-1">
            <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Sector
            </div>
            <div className="flex items-center gap-1.5">
              <SlidersHorizontal className="h-3.5 w-3.5 text-slate-500 dark:text-slate-400" />
              <select
                value={sectorFilter}
                onChange={(e) => setSectorFilter(e.target.value)}
                className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19] px-2.5 py-1.5 text-xs text-slate-800 dark:text-slate-200 focus:border-sky-500 focus:outline-none"
              >
                <option value="ALL">All Sectors</option>
                {availableSectors.map((sec) => (
                  <option key={sec} value={sec}>
                    {sec}
                  </option>
                ))}
              </select>
            </div>
          </div>
        </div>

        {/* Read-only sync status & schedule */}
        <div className="flex flex-wrap items-center gap-3">
          {syncStatus && (
            <div className="text-right text-[11px] text-slate-600 dark:text-slate-400 hidden sm:block">
              <div className="flex items-center justify-end gap-1.5">
                {syncStatus.status === "syncing" && (
                  <RefreshCw className="h-3 w-3 animate-spin text-sky-500" />
                )}
                <span>
                  {syncStatus.synced_symbol_count}/{syncStatus.total_symbol_count} stocks
                  {syncStatus.latest_bar_date ? (
                    <>
                      {" "}
                      · Latest:{" "}
                      <span className="font-mono text-slate-800 dark:text-slate-200">
                        {syncStatus.latest_bar_date}
                      </span>
                    </>
                  ) : null}
                </span>
              </div>
              {heatmap?.start_date && heatmap?.end_date && (
                <div>
                  Window: {heatmap.start_date} → {heatmap.end_date} ({heatmap.trading_days}d)
                </div>
              )}
            </div>
          )}

          {config ? (
            <div
              title="Configured in config/sp500.yaml"
              className="inline-flex items-center gap-2 rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19] px-3 py-1.5 text-[11px] text-slate-600 dark:text-slate-400"
            >
              <Clock className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
              <span>
                Every {config.refresh_hours}h (ref {config.schedule_reference_time}{" "}
                {config.schedule_timezone})
              </span>
              <span className="text-slate-300 dark:text-slate-700">·</span>
              <span className="font-mono text-sky-700 dark:text-sky-300">
                Top {config.history_max_tickers || "All"}
              </span>
            </div>
          ) : configLoading ? (
            <div className="inline-flex items-center rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19] px-3 py-1.5">
              <LoadingSpinner inline size="xs" label="Loading schedule..." />
            </div>
          ) : null}
        </div>
      </div>

      {heatmapError && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-700 dark:text-rose-200">
          {heatmapError}
        </div>
      )}

      {/* Legend Strip */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-1 text-xs text-slate-600 dark:text-slate-400">
        <div className="flex flex-wrap items-center gap-4">
          <span className="text-slate-700 dark:text-slate-300 font-medium">
            Tile size = |Σ Signed $ Volume / Market Cap|
          </span>
          <span className="flex items-center gap-2">
            <span
              className="inline-block h-3 w-24 rounded"
              style={{
                background:
                  "linear-gradient(90deg, rgba(220,38,38,0.92) 0%, rgba(51,65,85,0.88) 50%, rgba(22,163,74,0.92) 100%)",
              }}
            />
            <span>
              Red (Down) → 0% → Green (Up), full at ±{treemapSatPct.toFixed(1)}%
            </span>
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block rounded bg-amber-500/20 border border-amber-500/50 dark:border-amber-400/50 px-1.5 py-0.5 text-[10px] font-semibold text-amber-700 dark:text-amber-300">
              ⚡
            </span>
            <span>Flow/price sign divergence (click tile to inspect daily flows)</span>
          </span>
        </div>

        <div className="flex items-center gap-3">
          {viewMode === "table" && (
            <div className="relative">
              <Search className="h-3.5 w-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Filter ticker or company..."
                className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] pl-8 pr-3 py-1 text-xs text-slate-800 dark:text-slate-200 focus:border-sky-500 focus:outline-none"
              />
            </div>
          )}

          {focusedSymbols.length > 0 && (
            <button
              type="button"
              onClick={() => setFocusedSymbols([])}
              className="text-sky-600 dark:text-sky-400 hover:underline"
            >
              Clear focused tickers ({focusedSymbols.length})
            </button>
          )}
        </div>
      </div>

      {/* Main Heatmap / Table */}
      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] overflow-hidden">
        {heatmapLoading && !heatmap ? (
          <LoadingSpinner
            size="md"
            label="Loading S&P 500 relative dollar-volume heatmap..."
            className="min-h-[380px] p-12"
          />
        ) : (
          <LoadingOverlay
            loading={heatmapLoading}
            label="Updating S&P 500 heatmap..."
            align={viewMode === "table" ? "top" : "center"}
          >
            {!heatmap || heatmap.stocks.length === 0 ? (
              <div className="p-12 text-center space-y-3">
                {syncStatus?.status === "syncing" ? (
                  <RefreshCw className="h-10 w-10 text-sky-500 animate-spin mx-auto" />
                ) : (
                  <Grid2x2 className="h-10 w-10 text-slate-400 dark:text-slate-600 mx-auto" />
                )}
                <h3 className="text-base font-semibold text-slate-800 dark:text-slate-200">
                  {syncStatus?.status === "syncing"
                    ? "Syncing S&P 500 Constituents & Daily Bars..."
                    : "No S&P 500 Flow Data Available Yet"}
                </h3>
                <p className="text-sm text-slate-600 dark:text-slate-400 max-w-md mx-auto">
                  {syncStatus?.status === "syncing"
                    ? "Initial seed downloads ~500 constituents and daily OHLCV bars since 1995 in the background. This view refreshes automatically."
                    : syncStatus?.last_error ||
                      "Scheduled background sync populates constituent market caps and daily bars automatically."}
                </p>
              </div>
            ) : viewMode === "treemap" ? (
              <Sp500Treemap
                stocks={heatmap.stocks}
                sectors={heatmap.sectors}
                grouping={treemapGroup}
                colorSaturationPct={treemapSatPct}
                focusedSymbols={highlightedSymbols}
                onSelectStock={(st) => handleSelectSymbolForChart(st.symbol, true)}
                onSelectSector={(sec) => handleSelectSectorForChart(sec, true)}
              />
            ) : (
              <div className="overflow-x-auto max-h-[600px]">
                <table className="w-full border-collapse text-left text-xs">
                  <thead className="sticky top-0 z-10 bg-slate-100 dark:bg-[#0f1420] text-slate-700 dark:text-slate-300 border-b border-slate-200 dark:border-slate-800">
                    <tr>
                      <th className="px-3 py-2.5 font-semibold w-14">Rank</th>
                      <th className="px-3 py-2.5 font-semibold min-w-[180px]">Ticker / Company</th>
                      <th className="px-3 py-2.5 font-semibold">Sector</th>
                      <th className="px-3 py-2.5 font-semibold text-right">Price</th>
                      <th className="px-3 py-2.5 font-semibold text-right">Mkt Cap</th>
                      <th className="px-3 py-2.5 font-semibold text-right">Return</th>
                      <th className="px-3 py-2.5 font-semibold text-right">Net Flow %</th>
                      <th className="px-3 py-2.5 font-semibold text-right">|Flow| %</th>
                      <th className="px-3 py-2.5 font-semibold text-right">Gross Turn %</th>
                      <th className="px-3 py-2.5 font-semibold text-right">Net $ Flow</th>
                      <th className="px-3 py-2.5 font-semibold text-center">Up / Dn</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200/80 dark:divide-slate-800/70">
                    {filteredTableStocks.map((st) => {
                      const isFocused = highlightedSymbols.includes(st.symbol);
                      const retScore = returnToColorScore(st.period_return_pct, treemapSatPct);
                      return (
                        <tr
                          key={st.symbol}
                          onClick={() => handleSelectSymbolForChart(st.symbol, true)}
                          className={`cursor-pointer hover:bg-slate-50 dark:hover:bg-slate-800/40 transition ${
                            isFocused ? "bg-sky-500/5" : ""
                          }`}
                        >
                          <td className="px-3 py-2 font-mono text-slate-500">#{st.rank}</td>
                          <td className="px-3 py-2">
                            <div className="flex items-center gap-1.5 font-semibold text-slate-900 dark:text-slate-100">
                              <span>{st.display_symbol}</span>
                              {st.has_divergence && (
                                <span
                                  title="Net flow opposes period return"
                                  className="rounded bg-amber-500/20 px-1 text-[10px] text-amber-700 dark:text-amber-300"
                                >
                                  ⚡
                                </span>
                              )}
                            </div>
                            <div className="text-[11px] text-slate-500 truncate max-w-[220px]">
                              {st.name}
                            </div>
                          </td>
                          <td className="px-3 py-2 text-slate-600 dark:text-slate-400">
                            {st.sector}
                          </td>
                          <td className="px-3 py-2 text-right font-mono text-slate-800 dark:text-slate-200">
                            ${formatPrice(st.last_close)}
                          </td>
                          <td className="px-3 py-2 text-right font-mono text-slate-700 dark:text-slate-300">
                            {formatCompactUsd(st.market_cap)}
                          </td>
                          <td className="px-3 py-2 text-right font-mono">
                            <span
                              style={{ backgroundColor: divergingColor(retScore, 0.9) }}
                              className="inline-block rounded px-1.5 py-0.5 text-[11px] font-semibold text-white"
                            >
                              {fmtSignedPct(st.period_return_pct)}
                            </span>
                          </td>
                          <td
                            className={`px-3 py-2 text-right font-mono font-semibold ${
                              st.net_flow_pct >= 0
                                ? "text-emerald-600 dark:text-emerald-400"
                                : "text-rose-600 dark:text-rose-400"
                            }`}
                          >
                            {fmtSignedPct(st.net_flow_pct)}
                          </td>
                          <td className="px-3 py-2 text-right font-mono text-slate-800 dark:text-slate-200">
                            {st.abs_flow_pct.toFixed(2)}%
                          </td>
                          <td className="px-3 py-2 text-right font-mono text-slate-600 dark:text-slate-400">
                            {st.gross_turnover_pct.toFixed(2)}%
                          </td>
                          <td className="px-3 py-2 text-right font-mono text-slate-700 dark:text-slate-300">
                            {formatCompactUsd(st.net_dollar_volume, true)}
                          </td>
                          <td className="px-3 py-2 text-center font-mono text-slate-600 dark:text-slate-400">
                            {st.up_days}G/{st.down_days}R
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </LoadingOverlay>
        )}
      </div>

      {/* Historic Evolution Flow Streamgraph */}
      <section className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-3.5 sm:p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Waves className="h-4 w-4 text-sky-600 dark:text-sky-400" />
            <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Flow Evolution ({activeStreamTimeframeLabel} · {windowDays}-Day Moving Avg ·{" "}
              {historyMode === "stocks"
                ? focusedSymbols.length > 0
                  ? `${focusedSymbols.length} Focused`
                  : `Top ${config?.history_max_tickers || "All"} Ranked by ${timeframe.toUpperCase()}`
                : "All GICS Sectors"}
              )
            </h3>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            <SegmentedControl
              value={historyTimeframe}
              onChange={setHistoryTimeframe}
              options={streamTimeframeOptions}
            />

            <div
              title="Moving average window in trading days"
              className="inline-flex items-center gap-2 rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-100 dark:bg-[#0b0f19] px-2.5 py-1 text-xs"
            >
              <span className="text-[11px] font-medium uppercase tracking-wider text-slate-500 dark:text-slate-400 whitespace-nowrap">
                MA Window
              </span>
              <input
                type="range"
                min={1}
                max={30}
                step={1}
                aria-label="Moving average window in days"
                value={windowDays}
                onChange={(e) => setWindowDays(Number(e.target.value))}
                className="w-24 sm:w-28 accent-sky-600 dark:accent-sky-500 cursor-pointer"
              />
              <span className="font-mono text-sky-600 dark:text-sky-400 font-semibold w-7 text-right">
                {windowDays}d
              </span>
            </div>

            <SegmentedControl
              value={historyMode}
              onChange={setHistoryMode}
              options={[
                { id: "stocks", label: "By Stocks" },
                { id: "sectors", label: "By Sectors" },
              ]}
            />

            <SegmentedControl
              value={streamColorMode}
              onChange={setStreamColorMode}
              variant="subtle"
              options={[
                { id: "signal", label: "Color: Flow/Price" },
                { id: "series", label: "Color: Ticker" },
              ]}
            />
          </div>
        </div>

        {historyError && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-700 dark:text-rose-200">
            {historyError}
          </div>
        )}

        {historyLoading && !history ? (
          <LoadingSpinner
            size="md"
            label="Loading flow evolution streamgraph..."
            className="h-[340px]"
          />
        ) : (
          <LoadingOverlay
            loading={historyLoading}
            label="Updating flow streamgraph..."
            className="rounded-xl"
          >
            <Streamgraph
              days={history?.days ?? []}
              series={streamSeries}
              colorMode={streamColorMode}
              focusedKeys={
                historyMode === "stocks"
                  ? highlightedSymbols
                  : chartTarget?.kind === "sector"
                    ? [chartTarget.sector]
                    : []
              }
              onToggleKey={
                historyMode === "stocks"
                  ? (sym) => handleSelectSymbolForChart(sym, false)
                  : (sec) => handleSelectSectorForChart(sec, false)
              }
              palette={isDark ? STREAM_PALETTE_DARK : STREAM_PALETTE_LIGHT}
              emptyMessage="Waiting for S&P 500 daily bars to render flow streamgraph."
              singleDayMessage="Single trading day stored so far — subsequent sessions will stream across days"
              tooltipHeaderRight="MA Vol %/d · Net Flow · MA Ret"
              moreLabel="more series"
              renderTooltipRow={({ label, seriesColor, point, colorMode: mode }) => {
                const relVol = point.meta.ma_rel_vol_pct;
                const netFlow = point.meta.ma_signed_flow_pct;
                const ret = point.meta.ma_return_pct;
                const badgeColor = divergingColor(returnToColorScore(ret, dailySatPct), 0.92);
                return (
                  <>
                    <span className="flex items-center gap-1.5 text-slate-800 dark:text-slate-200 truncate">
                      <span
                        className="inline-block h-2 w-2 rounded-full shrink-0"
                        style={{
                          backgroundColor:
                            mode === "signal" ? badgeColor : seriesColor,
                        }}
                      />
                      <span className="truncate">{label}</span>
                    </span>
                    <span className="flex items-center gap-1.5 font-mono text-[10.5px] shrink-0">
                      <span className="text-slate-700 dark:text-slate-300">
                        {relVol.toFixed(2)}%
                      </span>
                      <span
                        className={
                          netFlow >= 0
                            ? "text-emerald-600 dark:text-emerald-400"
                            : "text-rose-600 dark:text-rose-400"
                        }
                      >
                        {fmtSignedPct(netFlow)}
                      </span>
                      <span
                        style={{ backgroundColor: badgeColor }}
                        className="rounded px-1 py-0.2 text-[10px] text-white"
                      >
                        {fmtSignedPct(ret, 1)}
                      </span>
                    </span>
                  </>
                );
              }}
              renderLegendMetric={(lastPt) => (
                <span className="font-mono text-[10px] text-slate-500 dark:text-slate-400">
                  {(lastPt?.meta.ma_rel_vol_pct ?? 0).toFixed(2)}%/d
                </span>
              )}
            />
          </LoadingOverlay>
        )}
      </section>

      {/* Selected Symbol or Sector ETF Candlestick + Ichimoku Chart */}
      {chartTarget && (
        <section ref={chartSectionRef} className="space-y-4">
          <CandlestickIchimokuPanel
            selectionKey={
              chartTarget.kind === "sector"
                ? `sp500:sector:${chartTarget.sector}`
                : `sp500:stock:${chartTarget.symbol}`
            }
            fetchHistory={fetchSelectedChartHistory}
            periods={SP500_CHART_PERIODS}
            headerLeft={
              chartTarget.kind === "sector" ? (
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1 min-w-0">
                  <div className="flex items-center gap-2">
                    <CandlestickChart className="h-4 w-4 text-sky-600 dark:text-sky-400 shrink-0" />
                    <span className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                      {selectedSectorEtf
                        ? `${selectedSectorEtf} · ${chartTarget.sector} Sector ETF`
                        : `${chartTarget.sector} Sector ETF`}
                    </span>
                  </div>
                  <div className="flex flex-wrap items-center gap-2 text-xs text-slate-600 dark:text-slate-400">
                    <span className="rounded bg-sky-500/10 border border-sky-500/30 px-1.5 py-0.5 font-mono text-[11px] font-medium text-sky-700 dark:text-sky-300">
                      Sector ETF
                      {selectedSectorMeta ? ` · ${selectedSectorMeta.stock_count} stocks` : ""}
                    </span>
                    {selectedSectorMeta && (
                      <>
                        <span
                          className={`font-mono font-semibold ${
                            selectedSectorMeta.avg_return_pct >= 0
                              ? "text-emerald-600 dark:text-emerald-400"
                              : "text-rose-600 dark:text-rose-400"
                          }`}
                        >
                          {fmtSignedPct(selectedSectorMeta.avg_return_pct)}
                        </span>
                        <span className="font-mono">
                          Avg Flow{" "}
                          <strong
                            className={
                              selectedSectorMeta.avg_net_flow_pct >= 0
                                ? "text-emerald-600 dark:text-emerald-400"
                                : "text-rose-600 dark:text-rose-400"
                            }
                          >
                            {fmtSignedPct(selectedSectorMeta.avg_net_flow_pct)}
                          </strong>
                        </span>
                      </>
                    )}
                  </div>
                </div>
              ) : (
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1 min-w-0">
                  <div className="flex items-center gap-2">
                    <CandlestickChart className="h-4 w-4 text-sky-600 dark:text-sky-400 shrink-0" />
                    <span className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                      {selectedStockMeta
                        ? `${selectedStockMeta.display_symbol} · ${selectedStockMeta.name}`
                        : chartTarget.symbol}
                    </span>
                  </div>
                  {selectedStockMeta && (
                    <div className="flex flex-wrap items-center gap-2 text-xs text-slate-600 dark:text-slate-400">
                      <span className="rounded bg-slate-100 dark:bg-slate-800 px-1.5 py-0.5 font-mono text-[11px] text-slate-700 dark:text-slate-300">
                        #{selectedStockMeta.rank} · {selectedStockMeta.sector}
                      </span>
                      <span
                        className={`font-mono font-semibold ${
                          selectedStockMeta.period_return_pct >= 0
                            ? "text-emerald-600 dark:text-emerald-400"
                            : "text-rose-600 dark:text-rose-400"
                        }`}
                      >
                        {fmtSignedPct(selectedStockMeta.period_return_pct)}
                      </span>
                      <span className="font-mono">
                        Flow{" "}
                        <strong
                          className={
                            selectedStockMeta.net_flow_pct >= 0
                              ? "text-emerald-600 dark:text-emerald-400"
                              : "text-rose-600 dark:text-rose-400"
                          }
                        >
                          {fmtSignedPct(selectedStockMeta.net_flow_pct)}
                        </strong>
                      </span>
                    </div>
                  )}
                </div>
              )
            }
            headerRight={
              chartTarget.kind === "sector" ? (
                <button
                  type="button"
                  onClick={() =>
                    setSectorFilter((prev) =>
                      prev === chartTarget.sector ? "ALL" : chartTarget.sector
                    )
                  }
                  className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
                    sectorFilter === chartTarget.sector
                      ? "border-sky-500/60 bg-sky-500/15 text-sky-700 dark:text-sky-300"
                      : "border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-[#0b0f19] text-slate-700 dark:text-slate-300 hover:border-slate-400 dark:hover:border-slate-600"
                  }`}
                >
                  <SlidersHorizontal className="h-3.5 w-3.5" />
                  <span>
                    {sectorFilter === chartTarget.sector
                      ? "Show All Sectors"
                      : "Filter Heatmap to Sector"}
                  </span>
                </button>
              ) : selectedStockMeta ? (
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => toggleTickerFocus(selectedStockMeta.symbol)}
                    className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
                      focusedSymbols.includes(selectedStockMeta.symbol)
                        ? "border-sky-500/60 bg-sky-500/15 text-sky-700 dark:text-sky-300"
                        : "border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-[#0b0f19] text-slate-700 dark:text-slate-300 hover:border-slate-400 dark:hover:border-slate-600"
                    }`}
                  >
                    <Activity className="h-3.5 w-3.5" />
                    <span>
                      {focusedSymbols.includes(selectedStockMeta.symbol)
                        ? "Pinned in Streamgraph"
                        : "Pin in Streamgraph"}
                    </span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setActiveStock(selectedStockMeta)}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-[#0b0f19] px-2.5 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-300 hover:border-slate-400 dark:hover:border-slate-600 transition"
                  >
                    <ListChecks className="h-3.5 w-3.5" />
                    <span>Daily Flow Breakdown</span>
                  </button>
                </div>
              ) : null
            }
          />
        </section>
      )}

      {/* GICS Sector Rotation Predictor */}
      <SectorRotationPredictor
        selectedSector={chartTarget?.kind === "sector" ? chartTarget.sector : null}
        onSelectSector={handleSelectSectorForChart}
      />

      <ChartGuideCard
        sections={[
          {
            title: "S&P 500 Flow Heatmap & Ranked Table",
            body: (
              <>
                Measures each company&apos;s <strong className="text-slate-800 dark:text-slate-200">relative dollar turnover</strong>{" "}
                (<code className="font-mono text-[11px]">price × volume / market cap</code>), signed positive on up days and negative on down days.{" "}
                <strong className="text-slate-800 dark:text-slate-200">Tile size</strong> reflects{" "}
                <code className="font-mono text-[11px]">|Net Flow %|</code> so both heavy accumulation and heavy selling rank large;{" "}
                <strong className="text-slate-800 dark:text-slate-200">color &amp; intensity</strong> show cumulative price return (deeper green/red = larger move);{" "}
                <strong className="text-slate-800 dark:text-slate-200">⚡</strong> flags when net flow sign opposes price direction. Click any tile (or sector header in grouped view) to inspect its Candlestick &amp; Ichimoku chart below.
              </>
            ),
          },
          {
            title: "Flow Evolution Streamgraph",
            body: (
              <>
                Plots the top-ranked (or pinned) tickers or GICS sectors over the chosen chart timeframe and moving-average window.{" "}
                <strong className="text-slate-800 dark:text-slate-200">Ribbon thickness</strong> = rolling MA of daily $ volume as % of market cap;{" "}
                <strong className="text-slate-800 dark:text-slate-200">color</strong> = volume-weighted daily return. Steady green indicates persistent supportive inflows, steady red indicates sustained distribution, and wide mixed red/slate/green bands highlight heavy two-way churn (&ldquo;disbelief&rdquo;). Click any ribbon or legend pill (including in <strong className="text-slate-800 dark:text-slate-200">By Sectors</strong> mode) to load that stock or Select Sector SPDR ETF&apos;s Candlestick &amp; Ichimoku chart below.
              </>
            ),
          },
          {
            title: "GICS Sector Rotation Predictor",
            body: (
              <>
                Combines <strong className="text-slate-800 dark:text-slate-200">PLS(2) + Ridge(α=50)</strong> over share-drift-free sector $ flow share, Chaikin Money Flow, flow breadth, and sector momentum across <code className="font-mono text-[11px]">1M–1Y</code> horizons. All out-of-sample metrics use purged expanding-window walk-forward folds with a 1-day execution lag and 5 bps ETF transaction costs. Click any sector row or Overweight/Underweight card to load its Sector SPDR ETF Candlestick &amp; Ichimoku chart.
              </>
            ),
          },
          {
            title: "Disclaimer — Not Financial or Trading Advice",
            body: (
              <>
                All S&amp;P 500 flow metrics and the sector rotation model are automated statistical
                outputs based solely on historical market data, provided strictly for informational
                and research purposes. Nothing here constitutes investment advice, a recommendation,
                or a solicitation to buy, sell, or hold any security or ETF. Historical and
                walk-forward backtested results do not guarantee future performance; you are solely
                responsible for your own investment decisions.
              </>
            ),
          },
        ]}
      />

      {/* Slide-over Stock Flow Inspector Drawer */}
      {activeStock && (
        <div className="fixed inset-0 z-50 flex justify-end bg-slate-900/40 dark:bg-black/60 backdrop-blur-xs">
          <div className="w-full max-w-xl bg-white dark:bg-[#131722] border-l border-slate-200 dark:border-slate-800 h-full overflow-y-auto p-6 space-y-5 shadow-2xl">
            <div className="flex items-start justify-between gap-4 border-b border-slate-200 dark:border-slate-800 pb-4">
              <div>
                <div className="text-xs font-medium uppercase tracking-wider text-sky-600 dark:text-sky-400">
                  Rank #{activeStock.rank} · {activeStock.sector}
                  {activeStock.sub_industry ? ` — ${activeStock.sub_industry}` : ""}
                </div>
                <h3 className="text-lg font-bold text-slate-900 dark:text-slate-100 mt-0.5">
                  {activeStock.display_symbol} · {activeStock.name}
                </h3>

                <div className="flex flex-wrap items-center gap-3 mt-2 text-xs text-slate-600 dark:text-slate-400">
                  <span>
                    Close:{" "}
                    <strong className="font-mono text-slate-900 dark:text-slate-100">
                      ${formatPrice(activeStock.last_close)}
                    </strong>
                  </span>
                  <span>
                    Return:{" "}
                    <strong
                      className={`font-mono ${
                        activeStock.period_return_pct >= 0
                          ? "text-emerald-600 dark:text-emerald-400"
                          : "text-rose-600 dark:text-rose-400"
                      }`}
                    >
                      {fmtSignedPct(activeStock.period_return_pct)}
                    </strong>
                  </span>
                  <span>
                    Net Flow:{" "}
                    <strong
                      className={`font-mono ${
                        activeStock.net_flow_pct >= 0
                          ? "text-emerald-600 dark:text-emerald-400"
                          : "text-rose-600 dark:text-rose-400"
                      }`}
                    >
                      {fmtSignedPct(activeStock.net_flow_pct)}
                    </strong>
                  </span>
                </div>

                <button
                  type="button"
                  onClick={() => toggleTickerFocus(activeStock.symbol)}
                  className={`mt-2.5 inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-[11px] font-medium transition ${
                    focusedSymbols.includes(activeStock.symbol)
                      ? "border-sky-500/60 bg-sky-500/15 text-sky-700 dark:text-sky-300"
                      : "border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-[#0b0f19] text-slate-700 dark:text-slate-300 hover:border-slate-400 dark:hover:border-slate-600"
                  }`}
                >
                  <Activity className="h-3 w-3" />
                  <span>
                    {focusedSymbols.includes(activeStock.symbol)
                      ? "Focused in Flow Streamgraph"
                      : "Focus Ticker in Streamgraph"}
                  </span>
                </button>
              </div>
              <button
                type="button"
                onClick={() => setActiveStock(null)}
                className="rounded-lg border border-slate-300 dark:border-slate-700 p-1.5 text-slate-500 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-xs">
              <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19] p-2.5">
                <div className="text-[10px] uppercase text-slate-500">Market Cap</div>
                <div className="font-mono font-semibold text-slate-900 dark:text-slate-100 mt-0.5">
                  {formatCompactUsd(activeStock.market_cap)}
                </div>
              </div>
              <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19] p-2.5">
                <div className="text-[10px] uppercase text-slate-500">Net $ Flow</div>
                <div className="font-mono font-semibold text-slate-900 dark:text-slate-100 mt-0.5">
                  {formatCompactUsd(activeStock.net_dollar_volume, true)}
                </div>
              </div>
              <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19] p-2.5">
                <div className="text-[10px] uppercase text-slate-500">Gross Turnover</div>
                <div className="font-mono font-semibold text-slate-900 dark:text-slate-100 mt-0.5">
                  {activeStock.gross_turnover_pct.toFixed(2)}%
                </div>
              </div>
              <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19] p-2.5">
                <div className="text-[10px] uppercase text-slate-500">Sessions</div>
                <div className="font-mono font-semibold text-slate-900 dark:text-slate-100 mt-0.5">
                  {activeStock.up_days}G / {activeStock.down_days}R
                </div>
              </div>
            </div>

            <div className="space-y-2">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                Daily Flow Breakdown ({timeframe.toUpperCase()})
              </h4>
              {detailLoading ? (
                <LoadingSpinner size="sm" label="Loading daily bars..." className="py-8" />
              ) : !stockDetail || stockDetail.bars.length === 0 ? (
                <div className="py-8 text-center text-xs text-slate-500">
                  No daily bars in selected timeframe.
                </div>
              ) : (
                <div className="overflow-x-auto rounded-xl border border-slate-200 dark:border-slate-800">
                  <table className="w-full border-collapse text-xs">
                    <thead>
                      <tr className="bg-slate-100 dark:bg-[#0b0f19] border-b border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-400">
                        <th className="px-3 py-2 text-left font-medium">Date</th>
                        <th className="px-3 py-2 text-right font-medium">Close</th>
                        <th className="px-3 py-2 text-right font-medium">Ret %</th>
                        <th className="px-3 py-2 text-right font-medium">$ Volume</th>
                        <th className="px-3 py-2 text-right font-medium">Rel Vol %</th>
                        <th className="px-3 py-2 text-right font-medium">Signed %</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200/80 dark:divide-slate-800/70">
                      {stockDetail.bars.map((b) => (
                        <tr key={b.day} className="hover:bg-slate-50 dark:hover:bg-slate-800/30">
                          <td className="px-3 py-1.5 font-mono text-slate-700 dark:text-slate-300">
                            {b.day}
                          </td>
                          <td className="px-3 py-1.5 text-right font-mono text-slate-900 dark:text-slate-100">
                            ${formatPrice(b.close)}
                          </td>
                          <td
                            className={`px-3 py-1.5 text-right font-mono font-medium ${
                              b.return_pct > 0
                                ? "text-emerald-600 dark:text-emerald-400"
                                : b.return_pct < 0
                                  ? "text-rose-600 dark:text-rose-400"
                                  : "text-slate-500"
                            }`}
                          >
                            {fmtSignedPct(b.return_pct)}
                          </td>
                          <td className="px-3 py-1.5 text-right font-mono text-slate-700 dark:text-slate-300">
                            {formatCompactUsd(b.dollar_volume)}
                          </td>
                          <td className="px-3 py-1.5 text-right font-mono text-slate-600 dark:text-slate-400">
                            {b.rel_vol_pct.toFixed(2)}%
                          </td>
                          <td
                            className={`px-3 py-1.5 text-right font-mono font-semibold ${
                              b.signed_flow_pct > 0
                                ? "text-emerald-600 dark:text-emerald-400"
                                : b.signed_flow_pct < 0
                                  ? "text-rose-600 dark:text-rose-400"
                                  : "text-slate-500"
                            }`}
                          >
                            {fmtSignedPct(b.signed_flow_pct)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
