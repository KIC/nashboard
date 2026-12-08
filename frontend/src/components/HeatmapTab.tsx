import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  Clock,
  ExternalLink,
  Flame,
  LayoutGrid,
  SlidersHorizontal,
  Table2,
  Waves,
  X,
} from "lucide-react";
import { api } from "../api/client";
import type {
  HeatmapCell,
  HeatmapConfigResponse,
  HeatmapHistoryResponse,
  HeatmapMatrixResponse,
} from "../types";
import {
  cellBackground,
  sentimentColor,
  STREAM_PALETTE_DARK,
  STREAM_PALETTE_LIGHT,
} from "../utils/sentiment";
import { usePrefersDark } from "../hooks/useTheme";
import ChartGuideCard from "./ChartGuideCard";
import { LoadingOverlay, LoadingSpinner } from "./LoadingState";
import NewsTreemap from "./NewsTreemap";
import SegmentedControl from "./SegmentedControl";
import TopicStreamgraph from "./TopicStreamgraph";

const TIMEFRAME_OPTIONS = [
  { label: "24h", days: 1 },
  { label: "3d", days: 3 },
  { label: "7d", days: 7 },
  { label: "14d", days: 14 },
  { label: "30d", days: 30 },
  { label: "All", days: 0 },
];

const STREAM_TIMEFRAME_OPTIONS = [
  { id: "7", label: "7D" },
  { id: "14", label: "14D" },
  { id: "30", label: "1M" },
  { id: "90", label: "3M" },
  { id: "180", label: "6M" },
  { id: "365", label: "1Y" },
  { id: "0", label: "ALL" },
] as const;

type HeatmapStreamTimeframe = (typeof STREAM_TIMEFRAME_OPTIONS)[number]["id"];

export default function HeatmapTab() {
  const isDark = usePrefersDark();
  const [heatmapConfig, setHeatmapConfig] = useState<HeatmapConfigResponse | null>(null);
  const [configLoading, setConfigLoading] = useState<boolean>(true);
  const [viewMode, setViewMode] = useState<"treemap" | "table">("treemap");
  const [treemapGroup, setTreemapGroup] = useState<"region" | "global">("region");
  const [timeframeDays, setTimeframeDays] = useState<number>(3);
  const [historyTimeframe, setHistoryTimeframe] = useState<HeatmapStreamTimeframe>("30");
  const [windowDays, setWindowDays] = useState<number>(3);
  const [debouncedWindowDays, setDebouncedWindowDays] = useState<number>(3);
  const [groupBy, setGroupBy] = useState<"region" | "outlet">("region");
  const [sortBy, setSortBy] = useState<"coverage" | "disagreement" | "sentiment">("coverage");
  const [minOutlets, setMinOutlets] = useState<number>(2);
  const [includeOther, setIncludeOther] = useState<boolean>(false);
  const [historyRegion, setHistoryRegion] = useState<string>("ALL");
  const [streamColorMode, setStreamColorMode] = useState<"sentiment" | "topic">("sentiment");
  const [historyMode, setHistoryMode] = useState<"topics" | "regions">("topics");
  const [selectedTopicSlugs, setSelectedTopicSlugs] = useState<string[]>([]);

  const [matrix, setMatrix] = useState<HeatmapMatrixResponse | null>(null);
  const [history, setHistory] = useState<HeatmapHistoryResponse | null>(null);
  const [activeCell, setActiveCell] = useState<HeatmapCell | null>(null);

  const [matrixLoading, setMatrixLoading] = useState<boolean>(true);
  const [historyLoading, setHistoryLoading] = useState<boolean>(true);
  const [matrixError, setMatrixError] = useState<string | null>(null);
  const [historyError, setHistoryError] = useState<string | null>(null);

  const effectiveGroupBy = viewMode === "treemap" ? "region" : groupBy;

  useEffect(() => {
    let cancelled = false;
    setConfigLoading(true);
    api
      .getHeatmapConfig()
      .then((res) => {
        if (!cancelled) setHeatmapConfig(res);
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
    let cancelled = false;
    setMatrixError(null);
    setMatrixLoading(true);
    api
      .getHeatmapMatrix({
        timeframe_days: timeframeDays,
        group_by: effectiveGroupBy,
        sort_by: sortBy,
        min_outlets: minOutlets,
        include_other: includeOther,
      })
      .then((mRes) => {
        if (!cancelled) setMatrix(mRes);
      })
      .catch((err) => {
        if (!cancelled) {
          setMatrixError(err instanceof Error ? err.message : "Failed to load heatmap matrix");
        }
      })
      .finally(() => {
        if (!cancelled) setMatrixLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [timeframeDays, effectiveGroupBy, sortBy, minOutlets, includeOther]);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      setDebouncedWindowDays(windowDays);
    }, 150);
    return () => window.clearTimeout(timer);
  }, [windowDays]);

  useEffect(() => {
    let cancelled = false;
    setHistoryError(null);
    setHistoryLoading(true);
    api
      .getHeatmapHistory({
        timeframe_days: Number(historyTimeframe),
        window_days: debouncedWindowDays,
        region: historyRegion,
        topics: selectedTopicSlugs.length > 0 ? selectedTopicSlugs : undefined,
        include_other: includeOther,
      })
      .then((hRes) => {
        if (!cancelled) setHistory(hRes);
      })
      .catch((err) => {
        if (!cancelled) {
          setHistoryError(err instanceof Error ? err.message : "Failed to load heatmap history");
        }
      })
      .finally(() => {
        if (!cancelled) setHistoryLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [historyTimeframe, debouncedWindowDays, historyRegion, selectedTopicSlugs, includeOther]);

  const toggleTopicFocus = (slug: string) => {
    const maxFocus = heatmapConfig?.history_max_topics ?? 8;
    setSelectedTopicSlugs((prev) => {
      if (prev.includes(slug)) return prev.filter((s) => s !== slug);
      const next = [...prev, slug];
      return maxFocus > 0 ? next.slice(0, maxFocus) : next;
    });
  };

  const activeSeriesList = useMemo(() => {
    if (!history) return [];
    return historyMode === "topics" ? history.topic_series : history.region_series;
  }, [history, historyMode]);

  const availableRegions = useMemo(() => {
    const ordered: string[] = [];
    const seen = new Set<string>();
    const add = (reg: string | undefined) => {
      if (reg && !seen.has(reg)) {
        seen.add(reg);
        ordered.push(reg);
      }
    };
    for (const r of heatmapConfig?.regions ?? []) add(r);
    if (effectiveGroupBy === "region") {
      for (const c of matrix?.columns ?? []) add(c.key);
    }
    for (const s of history?.region_series ?? []) add(s.key);
    return ordered;
  }, [heatmapConfig, matrix, history, effectiveGroupBy]);

  useEffect(() => {
    if (
      historyRegion !== "ALL" &&
      heatmapConfig &&
      availableRegions.length > 0 &&
      !availableRegions.includes(historyRegion)
    ) {
      setHistoryRegion("ALL");
    }
  }, [historyRegion, heatmapConfig, availableRegions]);

  return (
    <div className="space-y-6">
      {/* Top Controls */}
      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-4">
          {/* Timeframe parameter */}
          <div className="space-y-1 max-w-full">
            <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Timeframe
            </div>
            <div className="inline-flex max-w-full overflow-x-auto rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-100 dark:bg-[#0b0f19] p-0.5">
              {TIMEFRAME_OPTIONS.map((opt) => (
                <button
                  key={opt.label}
                  onClick={() => setTimeframeDays(opt.days)}
                  className={`shrink-0 whitespace-nowrap px-2 sm:px-2.5 py-1 text-xs font-medium rounded-md transition ${
                    timeframeDays === opt.days
                      ? "bg-sky-600 text-white"
                      : "text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          {/* View toggle: Treemap vs Matrix Table */}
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

          {/* Grouping / Columns & Sort */}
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
                  { id: "region", label: "By Region" },
                  { id: "global", label: "Global" },
                ]}
              />
            </div>
          ) : (
            <>
              <div className="space-y-1">
                <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  Columns
                </div>
                <div className="inline-flex rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-100 dark:bg-[#0b0f19] p-0.5">
                  {(["region", "outlet"] as const).map((g) => (
                    <button
                      key={g}
                      onClick={() => setGroupBy(g)}
                      className={`px-2.5 py-1 text-xs font-medium rounded-md capitalize transition ${
                        groupBy === g
                          ? "bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-white dark:shadow-none"
                          : "text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200"
                      }`}
                    >
                      {g}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-1">
                <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  Sort Topics
                </div>
                <select
                  value={sortBy}
                  onChange={(e) =>
                    setSortBy(e.target.value as "coverage" | "disagreement" | "sentiment")
                  }
                  className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19] px-2.5 py-1.5 text-xs text-slate-800 dark:text-slate-200 focus:border-sky-500 focus:outline-none"
                >
                  <option value="coverage">Most Covered</option>
                  <option value="disagreement">Highest Disagreement</option>
                  <option value="sentiment">Strongest Sentiment</option>
                </select>
              </div>
            </>
          )}
        </div>

        {/* Schedule & snapshot status (read-only) */}
        <div className="flex flex-wrap items-center gap-3">
          {matrix?.latest_snapshot && (
            <div className="text-right text-[11px] text-slate-600 dark:text-slate-400 hidden sm:block">
              <div>
                Last snapshot:{" "}
                <span className="text-slate-800 dark:text-slate-200">
                  {new Date(matrix.latest_snapshot.collected_at).toLocaleString()}
                </span>
              </div>
              <div>
                {matrix.latest_snapshot.outlet_count} outlets ·{" "}
                {matrix.latest_snapshot.headline_count} headlines
              </div>
            </div>
          )}

          {heatmapConfig ? (
            <div
              title="Configured in config/heatmap.yaml"
              className="inline-flex items-center gap-2 rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19] px-3 py-1.5 text-[11px] text-slate-600 dark:text-slate-400"
            >
              <Clock className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
              <span>
                Every {heatmapConfig.refresh_hours}h (ref{" "}
                {heatmapConfig.schedule_reference_time} {heatmapConfig.schedule_timezone})
              </span>
              <span className="text-slate-300 dark:text-slate-700">·</span>
              <code className="text-sky-700 dark:text-sky-300 font-mono">{heatmapConfig.model}</code>
            </div>
          ) : configLoading ? (
            <div className="inline-flex items-center rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19] px-3 py-1.5">
              <LoadingSpinner inline size="xs" label="Loading schedule..." />
            </div>
          ) : null}
        </div>
      </div>

      {matrixError && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-700 dark:text-rose-200">
          {matrixError}
        </div>
      )}

      {/* Sentiment Color & Size Legend */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-1 text-xs text-slate-600 dark:text-slate-400">
        <div className="flex flex-wrap items-center gap-4">
          {viewMode === "treemap" && (
            <span className="text-slate-700 dark:text-slate-300 font-medium">
              Tile size = # of media outlets covering the topic
            </span>
          )}
          <span className="flex items-center gap-2">
            <span
              className="inline-block h-3 w-24 rounded"
              style={{
                background:
                  "linear-gradient(90deg, rgba(220,38,38,0.92) 0%, rgba(51,65,85,0.88) 50%, rgba(22,163,74,0.92) 100%)",
              }}
            />
            <span>Red (Negative) → Neutral → Green (Positive)</span>
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block rounded bg-amber-500/20 border border-amber-500/50 dark:border-amber-400/50 px-1.5 py-0.5 text-[10px] font-semibold text-amber-700 dark:text-amber-300">
              Δ
            </span>
            <span>Gradient tile = outlet sentiment disagreement (click to inspect sources)</span>
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] px-2 py-1 text-xs">
            <span className="text-slate-600 dark:text-slate-400 font-medium">Min Outlets</span>
            <div className="inline-flex rounded-md border border-slate-200 dark:border-slate-800 bg-slate-100 dark:bg-[#0b0f19] p-0.5">
              {[1, 2, 3, 5].map((n) => (
                <button
                  key={n}
                  type="button"
                  onClick={() => setMinOutlets(n)}
                  className={`px-2 py-0.5 text-[11px] font-mono font-medium rounded transition ${
                    minOutlets === n
                      ? "bg-sky-600 text-white"
                      : "text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200"
                  }`}
                >
                  {n}
                </button>
              ))}
            </div>
            <input
              type="number"
              min={1}
              max={50}
              step={1}
              aria-label="Minimum outlets"
              value={minOutlets}
              onChange={(e) => {
                const parsed = Number.parseInt(e.target.value, 10);
                if (!Number.isNaN(parsed)) {
                  setMinOutlets(Math.max(1, Math.min(50, parsed)));
                }
              }}
              className="w-12 rounded border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-[#0b0f19] px-1.5 py-0.5 text-center font-mono text-[11px] text-slate-900 dark:text-slate-100 focus:border-sky-500 focus:outline-none"
            />
          </div>

          <label
            title="Include headlines that did not match any discovered story cluster"
            className="inline-flex items-center gap-1.5 text-xs text-slate-600 dark:text-slate-400 cursor-pointer select-none"
          >
            <input
              type="checkbox"
              checked={includeOther}
              onChange={(e) => setIncludeOther(e.target.checked)}
              className="accent-sky-600 dark:accent-sky-500 rounded"
            />
            <span>Show Unclassified</span>
          </label>

          {selectedTopicSlugs.length > 0 && (
            <button
              onClick={() => setSelectedTopicSlugs([])}
              className="text-sky-600 dark:text-sky-400 hover:underline"
            >
              Clear focused topics ({selectedTopicSlugs.length})
            </button>
          )}
        </div>
      </div>

      {/* Heatmap Matrix */}
      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] overflow-hidden">
        {matrixLoading && !matrix ? (
          <LoadingSpinner
            size="md"
            label="Loading world news heatmap..."
            className="min-h-[360px] p-12"
          />
        ) : (
          <LoadingOverlay
            loading={matrixLoading}
            label="Updating news heatmap..."
            align={viewMode === "table" ? "top" : "center"}
          >
            {!matrix || matrix.topics.length === 0 ? (
              <div className="p-12 text-center space-y-3">
                <Flame className="h-10 w-10 text-slate-400 dark:text-slate-600 mx-auto" />
                <h3 className="text-base font-semibold text-slate-800 dark:text-slate-200">
                  No Heatmap Data for This Timeframe
                </h3>
                <p className="text-sm text-slate-600 dark:text-slate-400 max-w-md mx-auto">
                  Snapshots are collected automatically every{" "}
                  {heatmapConfig?.refresh_hours ?? 6} hours across{" "}
                  {heatmapConfig?.regions?.length
                    ? heatmapConfig.regions.join(", ")
                    : "configured"}{" "}
                  outlets. Try expanding the timeframe or check back shortly.
                </p>
              </div>
            ) : viewMode === "treemap" ? (
              <NewsTreemap
                matrix={matrix}
                grouping={treemapGroup}
                focusedTopicSlugs={selectedTopicSlugs}
                onSelectCell={setActiveCell}
              />
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-100 dark:bg-[#0f1420] text-slate-700 dark:text-slate-300">
                      <th className="sticky left-0 z-10 bg-slate-100 dark:bg-[#0f1420] px-4 py-3 font-semibold min-w-[210px]">
                        Topic ({matrix.topics.length})
                      </th>
                      <th className="px-3 py-3 text-center font-semibold w-20">Mentions</th>
                      <th className="px-3 py-3 text-center font-semibold w-24">Avg / Δ</th>
                      {matrix.columns.map((col) => (
                        <th
                          key={col.key}
                          className="px-2.5 py-3 text-center font-semibold min-w-[125px]"
                        >
                          <div>{col.label}</div>
                          {groupBy === "outlet" && (
                            <div className="text-[10px] font-normal text-slate-500">
                              {col.region}
                            </div>
                          )}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200/80 dark:divide-slate-800/70">
                    {matrix.topics.map((topic) => {
                      const isFocused = selectedTopicSlugs.includes(topic.topic_slug);
                      return (
                        <tr
                          key={topic.topic_slug}
                          className={`hover:bg-slate-50 dark:hover:bg-slate-800/30 transition ${
                            isFocused ? "bg-sky-500/5" : ""
                          }`}
                        >
                          <td className="sticky left-0 z-10 bg-white dark:bg-[#131722] px-4 py-2.5 border-r border-slate-200/80 dark:border-slate-800/70">
                            <button
                              onClick={() => toggleTopicFocus(topic.topic_slug)}
                              title="Click to focus this topic in the historical chart below"
                              className="text-left group"
                            >
                              <div
                                className={`font-medium group-hover:text-sky-600 dark:group-hover:text-sky-300 transition ${
                                  isFocused
                                    ? "text-sky-600 dark:text-sky-400"
                                    : "text-slate-900 dark:text-slate-100"
                                }`}
                              >
                                {topic.topic_label}
                              </div>
                              <div className="text-[10px] text-slate-500">
                                {topic.topic_slug}
                              </div>
                            </button>
                          </td>
                          <td className="px-3 py-2.5 text-center text-slate-700 dark:text-slate-300 font-medium">
                            {topic.total_mentions}
                          </td>
                          <td className="px-3 py-2.5 text-center">
                            <div className="font-mono text-[11px] text-slate-800 dark:text-slate-200">
                              {topic.overall_sentiment >= 0 ? "+" : ""}
                              {topic.overall_sentiment.toFixed(2)}
                            </div>
                            <div className="text-[10px] text-slate-500">
                              Δ {topic.overall_spread.toFixed(2)}
                            </div>
                          </td>
                          {matrix.columns.map((col) => {
                            const cell = topic.cells[col.key];
                            if (!cell) {
                              return (
                                <td key={col.key} className="p-1.5 text-center">
                                  <div className="h-12 rounded-lg border border-slate-200/80 dark:border-slate-800/60 bg-slate-50 dark:bg-[#0b0f19]/40 flex items-center justify-center text-slate-400 dark:text-slate-700">
                                    —
                                  </div>
                                </td>
                              );
                            }
                            return (
                              <td key={col.key} className="p-1.5">
                                <button
                                  onClick={() => setActiveCell(cell)}
                                  style={{ background: cellBackground(cell) }}
                                  className="w-full h-12 rounded-lg border border-slate-900/10 dark:border-white/10 hover:border-slate-900/50 dark:hover:border-white/50 px-2 py-1 flex flex-col justify-between text-left transition shadow-sm"
                                >
                                  <div className="flex items-center justify-between w-full">
                                    <span className="font-mono font-semibold text-white drop-shadow-sm">
                                      {cell.mean_sentiment >= 0 ? "+" : ""}
                                      {cell.mean_sentiment.toFixed(2)}
                                    </span>
                                    {cell.has_disagreement && (
                                      <span
                                        title={`Outlets disagree: min ${cell.min_sentiment.toFixed(
                                          2
                                        )} to max ${cell.max_sentiment.toFixed(2)}`}
                                        className="rounded bg-black/45 px-1 py-0.5 text-[10px] font-bold text-amber-300"
                                      >
                                        Δ{cell.spread.toFixed(1)}
                                      </span>
                                    )}
                                  </div>
                                  <div className="flex items-center justify-between w-full text-[10px] text-white/85">
                                    <span>{cell.mention_count} art.</span>
                                    <span>{cell.outlet_count} src</span>
                                  </div>
                                </button>
                              </td>
                            );
                          })}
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

      {/* Historical Moving Average Streamgraph */}
      <section className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-3.5 sm:p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Waves className="h-4 w-4 text-sky-600 dark:text-sky-400" />
            <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Historic Evolution ({windowDays}-Day Moving Average)
            </h3>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            <SegmentedControl
              value={historyTimeframe}
              onChange={setHistoryTimeframe}
              options={STREAM_TIMEFRAME_OPTIONS}
            />

            <div
              title="Moving average window in days"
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
                { id: "topics", label: "By Topics" },
                { id: "regions", label: "By Regions" },
              ]}
            />

            <SegmentedControl
              value={streamColorMode}
              onChange={setStreamColorMode}
              variant="subtle"
              options={[
                { id: "sentiment", label: "Color: Sentiment" },
                { id: "topic", label: "Color: Topic" },
              ]}
            />

            <div className="flex items-center gap-1.5">
              <SlidersHorizontal className="h-3.5 w-3.5 text-slate-500 dark:text-slate-400" />
              <select
                value={historyRegion}
                onChange={(e) => setHistoryRegion(e.target.value)}
                className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19] px-2.5 py-1 text-xs text-slate-800 dark:text-slate-200 focus:border-sky-500 focus:outline-none"
              >
                <option value="ALL">All Regions</option>
                {availableRegions.map((reg) => (
                  <option key={reg} value={reg}>
                    {reg}
                  </option>
                ))}
              </select>
            </div>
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
            label="Loading historical evolution..."
            className="h-[340px]"
          />
        ) : (
          <LoadingOverlay
            loading={historyLoading}
            label="Updating evolution streamgraph..."
            className="rounded-xl"
          >
            <TopicStreamgraph
              days={history?.days ?? []}
              series={activeSeriesList}
              colorMode={streamColorMode}
              focusedKeys={historyMode === "topics" ? selectedTopicSlugs : []}
              onToggleKey={historyMode === "topics" ? toggleTopicFocus : undefined}
              palette={isDark ? STREAM_PALETTE_DARK : STREAM_PALETTE_LIGHT}
            />
          </LoadingOverlay>
        )}
      </section>

      <ChartGuideCard
        sections={[
          {
            title: "News Sentiment Heatmap & Table",
            body: (
              <>
                Clusters international RSS headlines into recurring stories and scores each outlet&apos;s framing from negative (red) through neutral (slate) to positive (green).{" "}
                <strong className="text-slate-800 dark:text-slate-200">Tile size</strong> = distinct media outlets covering the story;{" "}
                <strong className="text-slate-800 dark:text-slate-200">horizontal gradient (Δ)</strong> = disagreement where outlets diverge on tone. Click any tile to inspect source articles.
              </>
            ),
          },
          {
            title: "Historic Evolution Streamgraph",
            body: (
              <>
                Tracks how story coverage and tone evolve over the selected chart timeframe and moving-average window.{" "}
                <strong className="text-slate-800 dark:text-slate-200">Ribbon thickness</strong> = rolling MA daily headline volume;{" "}
                <strong className="text-slate-800 dark:text-slate-200">color</strong> = rolling MA sentiment (or topic identity). Click any ribbon or legend pill to focus specific stories.
              </>
            ),
          },
        ]}
      />

      {/* Cell Source & Disagreement Drawer */}
      {activeCell && (
        <div className="fixed inset-0 z-50 flex justify-end bg-slate-900/40 dark:bg-black/60 backdrop-blur-xs">
          <div className="w-full max-w-xl bg-white dark:bg-[#131722] border-l border-slate-200 dark:border-slate-800 h-full overflow-y-auto p-6 space-y-5 shadow-2xl">
            <div className="flex items-start justify-between gap-4 border-b border-slate-200 dark:border-slate-800 pb-4">
              <div>
                <div className="text-xs font-medium uppercase tracking-wider text-sky-600 dark:text-sky-400">
                  {activeCell.column_label}
                </div>
                <h3 className="text-lg font-bold text-slate-900 dark:text-slate-100 mt-0.5">
                  {activeCell.topic_label}
                </h3>
                <div className="flex flex-wrap items-center gap-3 mt-2 text-xs text-slate-600 dark:text-slate-400">
                  <span>
                    Mean:{" "}
                    <strong className="text-slate-900 dark:text-slate-100">
                      {activeCell.mean_sentiment >= 0 ? "+" : ""}
                      {activeCell.mean_sentiment.toFixed(2)}
                    </strong>
                  </span>
                  <span>
                    Range:{" "}
                    <strong className="text-slate-900 dark:text-slate-100">
                      {activeCell.min_sentiment.toFixed(2)} to{" "}
                      {activeCell.max_sentiment.toFixed(2)}
                    </strong>
                  </span>
                  <span>
                    Spread Δ:{" "}
                    <strong className="text-amber-600 dark:text-amber-300">
                      {activeCell.spread.toFixed(2)}
                    </strong>
                  </span>
                </div>
                <button
                  onClick={() => toggleTopicFocus(activeCell.topic_slug)}
                  className={`mt-2.5 inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-[11px] font-medium transition ${
                    selectedTopicSlugs.includes(activeCell.topic_slug)
                      ? "border-sky-500/60 bg-sky-500/15 text-sky-700 dark:text-sky-300"
                      : "border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-[#0b0f19] text-slate-700 dark:text-slate-300 hover:border-slate-400 dark:hover:border-slate-600"
                  }`}
                >
                  <Activity className="h-3 w-3" />
                  <span>
                    {selectedTopicSlugs.includes(activeCell.topic_slug)
                      ? "Focused in History Chart"
                      : "Focus Topic in History Chart"}
                  </span>
                </button>
              </div>
              <button
                onClick={() => setActiveCell(null)}
                className="rounded-lg border border-slate-300 dark:border-slate-700 p-1.5 text-slate-500 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="space-y-3">
              {activeCell.articles.map((art) => (
                <div
                  key={`${art.headline_id}-${art.outlet_id}`}
                  className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19] p-4 space-y-2"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2 text-xs">
                      <span className="font-semibold text-slate-900 dark:text-slate-100">
                        {art.outlet_name}
                      </span>
                      <span className="rounded bg-slate-200 dark:bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-600 dark:text-slate-400">
                        {art.region}
                      </span>
                      <span className="text-[11px] text-slate-500">
                        {art.published_day}
                      </span>
                    </div>

                    <span
                      style={{ backgroundColor: sentimentColor(art.sentiment, 0.9) }}
                      className="rounded-md px-2 py-0.5 font-mono text-xs font-semibold text-white"
                    >
                      {art.sentiment >= 0 ? "+" : ""}
                      {art.sentiment.toFixed(2)}
                    </span>
                  </div>

                  <a
                    href={art.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="group flex items-start justify-between gap-2 text-sm font-medium text-sky-700 dark:text-sky-300 hover:text-sky-800 dark:hover:text-sky-200"
                  >
                    <span>{art.title}</span>
                    <ExternalLink className="h-3.5 w-3.5 shrink-0 mt-1 text-slate-400 dark:text-slate-500 group-hover:text-sky-700 dark:group-hover:text-sky-300" />
                  </a>

                  {art.framing_note && (
                    <p className="text-xs text-slate-600 dark:text-slate-400 leading-relaxed">
                      {art.framing_note}
                    </p>
                  )}
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
