import { useEffect, useMemo, useState, type ReactNode } from "react";
import {
  CandlestickChart,
  Layers,
  Loader2,
  Scale,
  Sliders,
  TrendingUp,
} from "lucide-react";
import { api, type HistoryQueryParams } from "../api/client";
import type {
  CandleBar,
  FlaggedUpBar,
  IndexHistoryResponse,
  IndexQuote,
  RatioQuote,
} from "../types";
import { formatPrice, getBarsPricePrecision } from "../utils/format";
import TradingChart from "./TradingChart";

type ChartSelection =
  | { kind: "index"; symbol: string }
  | { kind: "ratio"; id: string };

interface WatchlistBoxProps {
  icon: ReactNode;
  title: string;
  loading?: boolean;
  maxHeightClass: string;
  bodyClassName?: string;
  children: ReactNode;
}

function WatchlistBox({
  icon,
  title,
  loading = false,
  maxHeightClass,
  bodyClassName = "",
  children,
}: WatchlistBoxProps) {
  return (
    <aside
      className={`rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] flex flex-col overflow-hidden ${maxHeightClass}`}
    >
      <div className="shrink-0 flex items-center justify-between px-4 py-3 border-b border-slate-200 dark:border-slate-800/80">
        <div className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-slate-100">
          {icon}
          <span>{title}</span>
        </div>
        {loading && <Loader2 className="h-3.5 w-3.5 animate-spin text-slate-400 dark:text-slate-500" />}
      </div>
      <div className={`flex-1 min-h-0 overflow-y-auto p-3.5 ${bodyClassName}`}>
        {children}
      </div>
    </aside>
  );
}

interface WatchlistRowProps {
  name: string;
  subtitle: string;
  lastClose: number | null;
  changePct: number | null;
  active: boolean;
  onClick: () => void;
  formatClose?: (val: number) => string;
}

function WatchlistRow({
  name,
  subtitle,
  lastClose,
  changePct,
  active,
  onClick,
  formatClose = (val) => val.toLocaleString(),
}: WatchlistRowProps) {
  const pos = (changePct ?? 0) >= 0;
  return (
    <button
      onClick={onClick}
      className={`w-full rounded-lg border px-2.5 py-2 text-left transition ${
        active
          ? "border-sky-500/70 bg-sky-500/10"
          : "border-transparent hover:border-slate-200 dark:hover:border-slate-800 hover:bg-slate-50 dark:hover:bg-[#0b0f19]/60"
      }`}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-semibold text-slate-900 dark:text-slate-100 truncate">{name}</span>
        {lastClose !== null && (
          <span className="font-mono text-xs text-slate-800 dark:text-slate-200">{formatClose(lastClose)}</span>
        )}
      </div>
      <div className="flex items-center justify-between gap-2 text-[11px] mt-0.5">
        <span className="text-slate-500 truncate">{subtitle}</span>
        {changePct !== null && (
          <span
            className={`font-mono font-medium shrink-0 ${
              pos ? "text-emerald-600 dark:text-emerald-400" : "text-rose-600 dark:text-rose-400"
            }`}
          >
            {pos ? "+" : ""}
            {changePct.toFixed(2)}%
          </span>
        )}
      </div>
    </button>
  );
}

const PERIODS = [
  { label: "3M", value: "3mo" },
  { label: "6M", value: "6mo" },
  { label: "1Y", value: "1y" },
  { label: "2Y", value: "2y" },
  { label: "5Y", value: "5y" },
  { label: "MAX", value: "max" },
];

const REGIONS: Array<"Americas" | "Europe" | "Asia-Pacific"> = [
  "Americas",
  "Europe",
  "Asia-Pacific",
];

/** Exact linear-interpolation percentile matching numpy.percentile defaults. */
function computePercentile(sortedAsc: number[], p: number): number | null {
  if (sortedAsc.length === 0) return null;
  if (sortedAsc.length === 1) return sortedAsc[0];
  const clamped = Math.max(0, Math.min(100, p));
  const rank = (clamped / 100) * (sortedAsc.length - 1);
  const low = Math.floor(rank);
  const high = Math.ceil(rank);
  const weight = rank - low;
  return sortedAsc[low] * (1 - weight) + sortedAsc[high] * weight;
}

function computeUpBarClient(
  bars: CandleBar[],
  percentile: number,
  returnMode: "close_to_close" | "open_to_close"
): {
  thresholdPct: number | null;
  totalUpBars: number;
  flaggedBars: FlaggedUpBar[];
} {
  const candidates: Array<{ bar: CandleBar; ret: number }> = [];
  for (const b of bars) {
    const ret =
      returnMode === "close_to_close" ? b.close_to_close_pct : b.open_to_close_pct;
    if (ret !== null && ret > 0) {
      candidates.push({ bar: b, ret });
    }
  }
  if (candidates.length === 0) {
    return { thresholdPct: null, totalUpBars: 0, flaggedBars: [] };
  }
  const sortedVals = candidates.map((c) => c.ret).sort((a, b) => a - b);
  const threshold = computePercentile(sortedVals, percentile);
  if (threshold === null) {
    return { thresholdPct: null, totalUpBars: candidates.length, flaggedBars: [] };
  }
  const flagged: FlaggedUpBar[] = candidates
    .filter((c) => c.ret >= threshold - 1e-12)
    .map((c) => ({
      time: c.bar.time,
      return_pct: c.ret,
      open: c.bar.open,
      high: c.bar.high,
      low: c.bar.low,
      close: c.bar.close,
      volume: c.bar.volume,
    }))
    .sort((a, b) => b.return_pct - a.return_pct);

  return {
    thresholdPct: threshold,
    totalUpBars: candidates.length,
    flaggedBars: flagged,
  };
}

export default function IndicesTab() {
  const [quotes, setQuotes] = useState<IndexQuote[]>([]);
  const [ratios, setRatios] = useState<RatioQuote[]>([]);
  const [selection, setSelection] = useState<ChartSelection>({
    kind: "index",
    symbol: "^GSPC",
  });
  const [period, setPeriod] = useState<string>("1y");
  const [interval, setInterval] = useState<"1d" | "1wk">("1d");

  // Up-bar percentile controls
  const [percentile, setPercentile] = useState<number>(95);
  const [returnMode, setReturnMode] = useState<"close_to_close" | "open_to_close">(
    "close_to_close"
  );
  const [focusDate, setFocusDate] = useState<string | null>(null);

  // Ichimoku controls
  const [showIchimoku, setShowIchimoku] = useState<boolean>(true);
  const [showCloud, setShowCloud] = useState<boolean>(true);
  const [showTenkanKijun, setShowTenkanKijun] = useState<boolean>(true);
  const [showChikou, setShowChikou] = useState<boolean>(true);
  const [tenkan, setTenkan] = useState<number>(9);
  const [kijun, setKijun] = useState<number>(26);
  const [senkouB, setSenkouB] = useState<number>(52);
  const [displacement, setDisplacement] = useState<number>(26);

  const [history, setHistory] = useState<IndexHistoryResponse | null>(null);
  const [loadingQuotes, setLoadingQuotes] = useState<boolean>(true);
  const [loadingRatios, setLoadingRatios] = useState<boolean>(true);
  const [loadingChart, setLoadingChart] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoadingQuotes(true);
    setLoadingRatios(true);
    api
      .listIndices()
      .then((res) => {
        if (!cancelled) setQuotes(res);
      })
      .catch(() => {
        // Watchlist stays usable even if quote batch fails partially
      })
      .finally(() => {
        if (!cancelled) setLoadingQuotes(false);
      });

    api
      .listRatios()
      .then((res) => {
        if (!cancelled) setRatios(res);
      })
      .catch(() => {
        // Ratios box stays usable even if quote batch fails partially
      })
      .finally(() => {
        if (!cancelled) setLoadingRatios(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    setLoadingChart(true);
    setError(null);
    setFocusDate(null);

    const commonParams: HistoryQueryParams = {
      period,
      interval,
      percentile,
      return_mode: returnMode,
      tenkan,
      kijun,
      senkou_b: senkouB,
      displacement,
    };

    const request =
      selection.kind === "index"
        ? api.getIndexHistory({ ...commonParams, symbol: selection.symbol })
        : api.getRatioHistory({ ...commonParams, ratioId: selection.id });

    request
      .then((res) => {
        if (!cancelled) setHistory(res);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to load index history");
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingChart(false);
      });

    return () => {
      cancelled = true;
    };
  }, [selection, period, interval, tenkan, kijun, senkouB, displacement]);

  // Live instant percentile computation from cached bars
  const liveUpBars = useMemo(() => {
    if (!history) {
      return { thresholdPct: null, totalUpBars: 0, flaggedBars: [] as FlaggedUpBar[] };
    }
    return computeUpBarClient(history.bars, percentile, returnMode);
  }, [history, percentile, returnMode]);

  const tablePrecision = useMemo(
    () => (history ? getBarsPricePrecision(history.bars) : 2),
    [history]
  );

  return (
    <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
      {/* Left Sidebar: World Indices box + Ratios box */}
      <div className="xl:col-span-3 space-y-5">
        <WatchlistBox
          icon={<CandlestickChart className="h-4 w-4 text-sky-600 dark:text-sky-400" />}
          title="World Indices"
          loading={loadingQuotes}
          maxHeightClass="max-h-[560px]"
          bodyClassName="space-y-4"
        >
          {REGIONS.map((reg) => {
            const items = quotes.filter((q) => q.region === reg);
            if (items.length === 0) return null;
            return (
              <div key={reg} className="space-y-1.5">
                <div className="px-1 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                  {reg}
                </div>
                <div className="space-y-1">
                  {items.map((q) => (
                    <WatchlistRow
                      key={q.symbol}
                      name={q.name}
                      subtitle={`${q.symbol} · ${q.country}`}
                      lastClose={q.last_close}
                      changePct={q.change_pct}
                      active={selection.kind === "index" && selection.symbol === q.symbol}
                      onClick={() => setSelection({ kind: "index", symbol: q.symbol })}
                    />
                  ))}
                </div>
              </div>
            );
          })}
        </WatchlistBox>

        {/* Ratios Box */}
        <WatchlistBox
          icon={<Scale className="h-4 w-4 text-sky-600 dark:text-sky-400" />}
          title="Ratios"
          loading={loadingRatios}
          maxHeightClass="max-h-[360px]"
          bodyClassName="space-y-1"
        >
          {!loadingRatios && ratios.length === 0 ? (
            <div className="rounded-lg border border-dashed border-slate-300 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19]/60 px-3 py-3 text-xs text-slate-600 dark:text-slate-400">
              No ratios configured. Add entries under{" "}
              <span className="font-mono text-slate-800 dark:text-slate-300">ratios:</span> in{" "}
              <span className="font-mono text-slate-800 dark:text-slate-300">config/ratios.yaml</span>.
            </div>
          ) : (
            ratios.map((r) => (
              <WatchlistRow
                key={r.id}
                name={r.name}
                subtitle={r.description ? `${r.expression} · ${r.description}` : r.expression}
                lastClose={r.last_close}
                changePct={r.change_pct}
                active={selection.kind === "ratio" && selection.id === r.id}
                onClick={() => setSelection({ kind: "ratio", id: r.id })}
                formatClose={(val) => formatPrice(val)}
              />
            ))
          )}
        </WatchlistBox>
      </div>

      {/* Main Chart + Control Panes */}
      <div className="xl:col-span-9 space-y-5">
        {/* Chart Toolbar */}
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <div className="inline-flex rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-100 dark:bg-[#0b0f19] p-0.5">
              {PERIODS.map((p) => (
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

            <div className="inline-flex rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-100 dark:bg-[#0b0f19] p-0.5">
              {(["1d", "1wk"] as const).map((iv) => (
                <button
                  key={iv}
                  onClick={() => setInterval(iv)}
                  className={`px-2.5 py-1 text-xs font-medium rounded-md uppercase transition ${
                    interval === iv
                      ? "bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-white dark:shadow-none"
                      : "text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200"
                  }`}
                >
                  {iv}
                </button>
              ))}
            </div>
          </div>

          <div className="flex items-center gap-2 text-xs text-slate-600 dark:text-slate-400">
            {loadingChart && (
              <span className="inline-flex items-center gap-1.5 text-sky-600 dark:text-sky-400">
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                Updating chart...
              </span>
            )}
            {history && (
              <span>
                {history.bars.length} bars ·{" "}
                <span className="text-amber-600 dark:text-yellow-400 font-medium">
                  {liveUpBars.flaggedBars.length} top up-bars
                </span>
              </span>
            )}
          </div>
        </div>

        {error && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-700 dark:text-rose-200">
            {error}
          </div>
        )}

        {/* TradingView Candlestick + Ichimoku Chart */}
        {history && history.bars.length > 0 ? (
          <TradingChart
            symbol={history.symbol}
            name={history.name}
            currency={history.currency}
            bars={history.bars}
            ichimoku={history.ichimoku}
            flaggedBars={liveUpBars.flaggedBars}
            returnMode={returnMode}
            showIchimoku={showIchimoku}
            showCloud={showCloud}
            showTenkanKijun={showTenkanKijun}
            showChikou={showChikou}
            focusDate={focusDate}
          />
        ) : (
          <div className="h-[520px] rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1420] flex items-center justify-center text-sm text-slate-500">
            {loadingChart ? "Loading candlestick data..." : "No OHLCV data available."}
          </div>
        )}

        {/* Control Panes: Up-Bar Percentile + Ichimoku Settings */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          {/* Up-Bar Percentile Pane */}
          <div className="lg:col-span-7 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-slate-100">
                <TrendingUp className="h-4 w-4 text-amber-600 dark:text-yellow-400" />
                <span>Biggest Up-Bars Percentile Filter</span>
              </div>

              <div className="inline-flex rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-100 dark:bg-[#0b0f19] p-0.5 text-xs">
                <button
                  onClick={() => setReturnMode("close_to_close")}
                  className={`px-2.5 py-1 rounded-md transition ${
                    returnMode === "close_to_close"
                      ? "bg-sky-600 text-white"
                      : "text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200"
                  }`}
                >
                  Close-to-Close
                </button>
                <button
                  onClick={() => setReturnMode("open_to_close")}
                  className={`px-2.5 py-1 rounded-md transition ${
                    returnMode === "open_to_close"
                      ? "bg-sky-600 text-white"
                      : "text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200"
                  }`}
                >
                  Open-to-Close
                </button>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-4">
              <div className="flex-1 min-w-[200px] space-y-1">
                <div className="flex justify-between text-xs text-slate-600 dark:text-slate-400">
                  <span>Percentile Threshold</span>
                  <span className="font-mono font-semibold text-amber-600 dark:text-yellow-400">
                    {percentile.toFixed(1)}th
                  </span>
                </div>
                <input
                  type="range"
                  min={50}
                  max={99.5}
                  step={0.5}
                  value={percentile}
                  onChange={(e) => setPercentile(Number(e.target.value))}
                  className="w-full accent-amber-500 dark:accent-yellow-400 cursor-pointer"
                />
              </div>

              <input
                type="number"
                min={50}
                max={99.9}
                step={0.5}
                value={percentile}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  if (!Number.isNaN(v)) setPercentile(Math.max(0, Math.min(100, v)));
                }}
                className="w-20 rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-[#0b0f19] px-2.5 py-1.5 text-xs font-mono text-slate-900 dark:text-slate-100 focus:border-amber-500 dark:focus:border-yellow-400 focus:outline-none"
              />
            </div>

            <div className="grid grid-cols-3 gap-3 text-xs">
              <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19] p-2.5">
                <div className="text-slate-500">Cutoff Gain</div>
                <div className="font-mono text-sm font-semibold text-emerald-600 dark:text-emerald-400 mt-0.5">
                  {liveUpBars.thresholdPct !== null
                    ? `+${liveUpBars.thresholdPct.toFixed(2)}%`
                    : "—"}
                </div>
              </div>
              <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19] p-2.5">
                <div className="text-slate-500">Flagged Days</div>
                <div className="font-mono text-sm font-semibold text-amber-600 dark:text-yellow-400 mt-0.5">
                  {liveUpBars.flaggedBars.length}
                </div>
              </div>
              <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19] p-2.5">
                <div className="text-slate-500">Total Up Bars</div>
                <div className="font-mono text-sm font-semibold text-slate-800 dark:text-slate-200 mt-0.5">
                  {liveUpBars.totalUpBars}
                </div>
              </div>
            </div>

            {/* Clickable table of flagged biggest up-bars */}
            <div className="max-h-44 overflow-y-auto rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19]">
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 bg-slate-100 dark:bg-[#0f1420] text-slate-600 dark:text-slate-400 border-b border-slate-200 dark:border-slate-800">
                  <tr>
                    <th className="px-3 py-2">Date</th>
                    <th className="px-3 py-2 text-right">Return</th>
                    <th className="px-3 py-2 text-right">Open</th>
                    <th className="px-3 py-2 text-right">Close</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200/80 dark:divide-slate-800/60">
                  {liveUpBars.flaggedBars.map((b) => (
                    <tr
                      key={b.time}
                      onClick={() => setFocusDate(b.time)}
                      className={`cursor-pointer hover:bg-slate-200/50 dark:hover:bg-slate-800/50 transition ${
                        focusDate === b.time ? "bg-amber-500/15 dark:bg-yellow-500/10" : ""
                      }`}
                    >
                      <td className="px-3 py-1.5 font-mono text-slate-800 dark:text-slate-200">{b.time}</td>
                      <td className="px-3 py-1.5 text-right font-mono font-semibold text-emerald-600 dark:text-emerald-400">
                        +{b.return_pct.toFixed(2)}%
                      </td>
                      <td className="px-3 py-1.5 text-right font-mono text-slate-600 dark:text-slate-400">
                        {formatPrice(b.open, tablePrecision)}
                      </td>
                      <td className="px-3 py-1.5 text-right font-mono text-slate-800 dark:text-slate-200">
                        {formatPrice(b.close, tablePrecision)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Ichimoku Indicator Control Pane */}
          <div className="lg:col-span-5 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-4 space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-slate-100">
                <Layers className="h-4 w-4 text-sky-600 dark:text-sky-400" />
                <span>Ichimoku Cloud Indicator</span>
              </div>

              <label className="inline-flex items-center gap-2 text-xs text-slate-700 dark:text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showIchimoku}
                  onChange={(e) => setShowIchimoku(e.target.checked)}
                  className="accent-sky-600 dark:accent-sky-500 rounded"
                />
                <span>Enabled</span>
              </label>
            </div>

            <div className="flex flex-wrap gap-4 text-xs text-slate-700 dark:text-slate-300">
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showCloud}
                  disabled={!showIchimoku}
                  onChange={(e) => setShowCloud(e.target.checked)}
                  className="accent-emerald-600 dark:accent-emerald-500"
                />
                <span>Kumo Cloud</span>
              </label>
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showTenkanKijun}
                  disabled={!showIchimoku}
                  onChange={(e) => setShowTenkanKijun(e.target.checked)}
                  className="accent-sky-600 dark:accent-sky-500"
                />
                <span>Tenkan &amp; Kijun</span>
              </label>
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showChikou}
                  disabled={!showIchimoku}
                  onChange={(e) => setShowChikou(e.target.checked)}
                  className="accent-purple-600 dark:accent-purple-400"
                />
                <span>Chikou Span</span>
              </label>
            </div>

            <div className="grid grid-cols-2 gap-3 text-xs">
              <label className="space-y-1">
                <span className="text-slate-600 dark:text-slate-400">Tenkan-sen</span>
                <input
                  type="number"
                  min={2}
                  max={100}
                  value={tenkan}
                  onChange={(e) => setTenkan(Math.max(2, Number(e.target.value) || 9))}
                  className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-[#0b0f19] px-2.5 py-1.5 font-mono text-slate-900 dark:text-slate-100"
                />
              </label>
              <label className="space-y-1">
                <span className="text-slate-600 dark:text-slate-400">Kijun-sen</span>
                <input
                  type="number"
                  min={2}
                  max={200}
                  value={kijun}
                  onChange={(e) => setKijun(Math.max(2, Number(e.target.value) || 26))}
                  className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-[#0b0f19] px-2.5 py-1.5 font-mono text-slate-900 dark:text-slate-100"
                />
              </label>
              <label className="space-y-1">
                <span className="text-slate-600 dark:text-slate-400">Senkou Span B</span>
                <input
                  type="number"
                  min={2}
                  max={300}
                  value={senkouB}
                  onChange={(e) => setSenkouB(Math.max(2, Number(e.target.value) || 52))}
                  className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-[#0b0f19] px-2.5 py-1.5 font-mono text-slate-900 dark:text-slate-100"
                />
              </label>
              <label className="space-y-1">
                <span className="text-slate-600 dark:text-slate-400">Displacement</span>
                <input
                  type="number"
                  min={1}
                  max={120}
                  value={displacement}
                  onChange={(e) =>
                    setDisplacement(Math.max(1, Number(e.target.value) || 26))
                  }
                  className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-[#0b0f19] px-2.5 py-1.5 font-mono text-slate-900 dark:text-slate-100"
                />
              </label>
            </div>

            <button
              onClick={() => {
                setTenkan(9);
                setKijun(26);
                setSenkouB(52);
                setDisplacement(26);
              }}
              className="inline-flex items-center gap-1.5 text-xs text-slate-600 dark:text-slate-400 hover:text-sky-600 dark:hover:text-sky-400 transition"
            >
              <Sliders className="h-3.5 w-3.5" />
              Reset to standard (9, 26, 52, 26)
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
