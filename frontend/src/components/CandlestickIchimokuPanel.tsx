import { useEffect, useMemo, useState, type ReactNode } from "react";
import { Layers, Loader2, Sliders, TrendingUp } from "lucide-react";
import type { HistoryQueryParams } from "../api/client";
import type { CandleBar, FlaggedUpBar, IndexHistoryResponse } from "../types";
import { formatPrice, getBarsPricePrecision } from "../utils/format";
import { LoadingOverlay, LoadingSpinner } from "./LoadingState";
import PeRegimeBadge from "./PeRegimeBadge";
import SegmentedControl from "./SegmentedControl";
import TradingChart from "./TradingChart";

export type PeriodId = "1mo" | "3mo" | "6mo" | "1y" | "2y" | "3y" | "5y" | "max";

export interface PeriodOption {
  id: PeriodId;
  label: string;
}

export const DEFAULT_PERIODS: readonly PeriodOption[] = [
  { id: "3mo", label: "3M" },
  { id: "6mo", label: "6M" },
  { id: "1y", label: "1Y" },
  { id: "2y", label: "2Y" },
  { id: "5y", label: "5Y" },
  { id: "max", label: "MAX" },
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

interface CandlestickIchimokuPanelProps {
  selectionKey: string;
  fetchHistory: (params: HistoryQueryParams) => Promise<IndexHistoryResponse>;
  periods?: readonly PeriodOption[];
  defaultPeriod?: PeriodId;
  headerLeft?: ReactNode;
  headerRight?: ReactNode;
}

export default function CandlestickIchimokuPanel({
  selectionKey,
  fetchHistory,
  periods = DEFAULT_PERIODS,
  defaultPeriod = "1y",
  headerLeft,
  headerRight,
}: CandlestickIchimokuPanelProps) {
  const [period, setPeriod] = useState<PeriodId>(defaultPeriod);
  const [interval, setInterval] = useState<"1d" | "1wk">("1d");

  // Up-bar percentile controls
  const [percentile, setPercentile] = useState<number>(95);
  const [returnMode, setReturnMode] = useState<"close_to_close" | "open_to_close">(
    "open_to_close"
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

  // Kalman-Net projection cone controls
  const [showKalmanCone, setShowKalmanCone] = useState<boolean>(true);
  const [showKalmanLevel, setShowKalmanLevel] = useState<boolean>(false);

  const [history, setHistory] = useState<IndexHistoryResponse | null>(null);
  const [loadingChart, setLoadingChart] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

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

    fetchHistory(commonParams)
      .then((res) => {
        if (!cancelled) setHistory(res);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to load candlestick history");
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingChart(false);
      });

    return () => {
      cancelled = true;
    };
  }, [selectionKey, period, interval, tenkan, kijun, senkouB, displacement]);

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
    <div className="space-y-5">
      {(headerLeft || headerRight) && (
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          {headerLeft}
          {headerRight}
        </div>
      )}

      {/* Chart Toolbar */}
      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] px-3.5 sm:px-4 py-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2 max-w-full">
          <SegmentedControl
            value={period}
            onChange={setPeriod}
            options={periods}
          />

          <SegmentedControl
            value={interval}
            onChange={setInterval}
            variant="subtle"
            options={[
              { id: "1d", label: "1D" },
              { id: "1wk", label: "1WK" },
            ]}
          />

          <button
            type="button"
            onClick={() => setShowKalmanCone((v) => !v)}
            title="Toggle Kalman-Net ±1σ/±2σ volatility projection cone (pure-NumPy GRU, damped drift)"
            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition cursor-pointer ${
              showKalmanCone
                ? "border-sky-500/50 bg-sky-500/15 text-sky-700 dark:text-sky-300"
                : "border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-[#0b0f19] text-slate-600 dark:text-slate-400 hover:border-slate-300 dark:hover:border-slate-600"
            }`}
          >
            <span
              className={`h-2 w-2 rounded-full ${
                showKalmanCone ? "bg-sky-500 dark:bg-sky-400" : "bg-slate-400 dark:bg-slate-600"
              }`}
            />
            Kalman Cone
          </button>

          {history?.pe50 && (
            <PeRegimeBadge
              regime={history.pe50.pe50_regime}
              pe50Raw={history.pe50.pe50_raw}
              pe50Pct2y={history.pe50.pe50_pct_2y}
              pe50Multiplier={history.pe50.pe50_multiplier}
              asOfDate={history.pe50.as_of_date}
              lookbackBars={history.pe50.lookback_bars}
              showDetail
            />
          )}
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
        <LoadingOverlay
          loading={loadingChart}
          label="Updating candlestick chart..."
          className="rounded-xl"
        >
          <TradingChart
            symbol={history.symbol}
            name={history.name}
            currency={history.currency}
            bars={history.bars}
            ichimoku={history.ichimoku}
            kalmanCone={history.kalman_cone}
            flaggedBars={liveUpBars.flaggedBars}
            returnMode={returnMode}
            showIchimoku={showIchimoku}
            showCloud={showCloud}
            showTenkanKijun={showTenkanKijun}
            showChikou={showChikou}
            showKalmanCone={showKalmanCone}
            showKalmanLevel={showKalmanLevel}
            focusDate={focusDate}
          />
        </LoadingOverlay>
      ) : (
        <div className="h-[360px] sm:h-[460px] lg:h-[520px] rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1420] flex items-center justify-center text-sm text-slate-500">
          {loadingChart ? (
            <LoadingSpinner size="md" label="Loading candlestick data..." />
          ) : (
            "No OHLCV data available."
          )}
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

            <SegmentedControl
              value={returnMode}
              onChange={setReturnMode}
              options={[
                { id: "close_to_close", label: "Close-to-Close" },
                { id: "open_to_close", label: "Open-to-Close" },
              ]}
            />
          </div>

          <div className="flex flex-wrap items-center gap-4">
            <div className="flex-1 min-w-[180px] space-y-1">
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

          <div className={`grid grid-cols-3 gap-2.5 sm:gap-3 text-xs transition-opacity ${loadingChart ? "opacity-60" : ""}`}>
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
          <div className={`max-h-44 overflow-y-auto rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19] transition-opacity ${loadingChart ? "opacity-60" : ""}`}>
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
                    <td className="px-3 py-1.5 font-mono text-slate-800 dark:text-slate-200">
                      {b.time}
                    </td>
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
            type="button"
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

          {/* Kalman-Net Projection Cone Controls */}
          <div className="border-t border-slate-200 dark:border-slate-800 pt-3.5 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold text-slate-900 dark:text-slate-100">
                Kalman-Net Volatility Cone
              </span>
              <div className="flex items-center gap-3 text-xs text-slate-700 dark:text-slate-300">
                <label className="inline-flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={showKalmanCone}
                    onChange={(e) => setShowKalmanCone(e.target.checked)}
                    className="accent-sky-600 dark:accent-sky-400"
                  />
                  <span>Cone (±1σ/±2σ)</span>
                </label>
                <label className="inline-flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={showKalmanLevel}
                    onChange={(e) => setShowKalmanLevel(e.target.checked)}
                    className="accent-sky-600 dark:accent-sky-400"
                  />
                  <span>Filtered Level</span>
                </label>
              </div>
            </div>

            {history?.kalman_cone && (
              <div className="grid grid-cols-3 gap-2 text-[11px]">
                <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19] px-2 py-1.5">
                  <div className="text-slate-500">Pred {interval === "1wk" ? "21w" : "21d"} Vol</div>
                  <div className="font-mono font-semibold text-sky-700 dark:text-sky-300">
                    {history.kalman_cone.pred_vol_21bar_ann_pct !== null
                      ? `${history.kalman_cone.pred_vol_21bar_ann_pct.toFixed(1)}%`
                      : "—"}
                  </div>
                </div>
                <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19] px-2 py-1.5">
                  <div className="text-slate-500">Pred {interval === "1wk" ? "5w" : "5d"} Vol</div>
                  <div className="font-mono font-semibold text-slate-800 dark:text-slate-200">
                    {history.kalman_cone.pred_vol_5bar_ann_pct !== null
                      ? `${history.kalman_cone.pred_vol_5bar_ann_pct.toFixed(1)}%`
                      : "—"}
                  </div>
                </div>
                <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19] px-2 py-1.5">
                  <div className="text-slate-500">Turn-Pt Prob</div>
                  <div className="font-mono font-semibold text-slate-800 dark:text-slate-200">
                    {history.kalman_cone.turning_point_prob !== null
                      ? `${(history.kalman_cone.turning_point_prob * 100).toFixed(0)}%`
                      : "—"}
                  </div>
                </div>
              </div>
            )}

            <p className="text-[10.5px] leading-snug text-slate-500 dark:text-slate-400">
              Pure-NumPy GRU Kalman-Net · damped drift (φ=0.85) · statistical volatility envelope, not a directional price target.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
