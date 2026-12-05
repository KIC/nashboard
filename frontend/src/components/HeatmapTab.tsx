import { useEffect, useMemo, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  Activity,
  ExternalLink,
  Flame,
  LayoutGrid,
  Loader2,
  RefreshCw,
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
import { cellBackground, sentimentColor } from "../utils/sentiment";
import NewsTreemap from "./NewsTreemap";
import TopicStreamgraph from "./TopicStreamgraph";

const TIMEFRAME_OPTIONS = [
  { label: "24h", days: 1 },
  { label: "3d", days: 3 },
  { label: "7d", days: 7 },
  { label: "14d", days: 14 },
  { label: "30d", days: 30 },
  { label: "All", days: 0 },
];

const LINE_COLORS = [
  "#38bdf8",
  "#34d399",
  "#f472b6",
  "#facc15",
  "#a78bfa",
  "#fb923c",
  "#2dd4bf",
  "#f87171",
];

interface HeatmapTabProps {
  openrouterConfigured: boolean;
}

export default function HeatmapTab({ openrouterConfigured }: HeatmapTabProps) {
  const [heatmapConfig, setHeatmapConfig] = useState<HeatmapConfigResponse | null>(null);
  const [viewMode, setViewMode] = useState<"treemap" | "table">("treemap");
  const [treemapGroup, setTreemapGroup] = useState<"region" | "global">("region");
  const [timeframeDays, setTimeframeDays] = useState<number>(7);
  const [windowDays, setWindowDays] = useState<number>(3);
  const [groupBy, setGroupBy] = useState<"region" | "outlet">("region");
  const [sortBy, setSortBy] = useState<"coverage" | "disagreement" | "sentiment">("coverage");
  const [minOutlets, setMinOutlets] = useState<1 | 2>(1);
  const [includeOther, setIncludeOther] = useState<boolean>(false);
  const [historyRegion, setHistoryRegion] = useState<string>("ALL");
  const [historyChartType, setHistoryChartType] = useState<"stream" | "line">("stream");
  const [streamColorMode, setStreamColorMode] = useState<"sentiment" | "topic">("sentiment");
  const [historyMode, setHistoryMode] = useState<"topics" | "regions">("topics");
  const [historyMetric, setHistoryMetric] = useState<"sentiment" | "volume" | "spread">(
    "sentiment"
  );
  const [selectedTopicSlugs, setSelectedTopicSlugs] = useState<string[]>([]);

  const [matrix, setMatrix] = useState<HeatmapMatrixResponse | null>(null);
  const [history, setHistory] = useState<HeatmapHistoryResponse | null>(null);
  const [activeCell, setActiveCell] = useState<HeatmapCell | null>(null);

  const [loading, setLoading] = useState<boolean>(true);
  const [collecting, setCollecting] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const effectiveGroupBy = viewMode === "treemap" ? "region" : groupBy;

  const loadData = async () => {
    setError(null);
    setLoading(true);
    try {
      const [mRes, hRes] = await Promise.all([
        api.getHeatmapMatrix({
          timeframe_days: timeframeDays,
          group_by: effectiveGroupBy,
          sort_by: sortBy,
          min_outlets: minOutlets,
          include_other: includeOther,
        }),
        api.getHeatmapHistory({
          timeframe_days: timeframeDays === 1 ? 7 : timeframeDays,
          window_days: windowDays,
          region: historyRegion,
          topics: selectedTopicSlugs.length > 0 ? selectedTopicSlugs : undefined,
          include_other: includeOther,
        }),
      ]);
      setMatrix(mRes);
      setHistory(hRes);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load heatmap data");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    api.getHeatmapConfig().then(setHeatmapConfig).catch(() => {});
  }, []);

  useEffect(() => {
    void loadData();
  }, [
    timeframeDays,
    windowDays,
    effectiveGroupBy,
    sortBy,
    minOutlets,
    includeOther,
    historyRegion,
    selectedTopicSlugs,
  ]);

  const handleCollect = async () => {
    setError(null);
    setCollecting(true);
    try {
      await api.collectHeatmap();
      await loadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Snapshot collection failed");
    } finally {
      setCollecting(false);
    }
  };

  const toggleTopicFocus = (slug: string) => {
    setSelectedTopicSlugs((prev) =>
      prev.includes(slug) ? prev.filter((s) => s !== slug) : [...prev, slug].slice(0, 6)
    );
  };

  const activeSeriesList = useMemo(() => {
    if (!history) return [];
    return historyMode === "topics" ? history.topic_series : history.region_series;
  }, [history, historyMode]);

  const chartData = useMemo(() => {
    if (!history || history.days.length === 0) return [];
    return history.days.map((day, idx) => {
      const row: Record<string, string | number | null> = { day };
      for (const s of activeSeriesList) {
        const pt = s.points[idx];
        if (!pt) continue;
        if (historyMetric === "sentiment") {
          row[s.key] = pt.ma_sentiment;
        } else if (historyMetric === "volume") {
          row[s.key] = pt.ma_volume;
        } else {
          row[s.key] = pt.ma_spread;
        }
      }
      return row;
    });
  }, [history, activeSeriesList, historyMetric]);

  return (
    <div className="space-y-6">
      {/* Top Controls */}
      <div className="rounded-xl border border-slate-800 bg-[#131722] p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-4">
          {/* Timeframe parameter */}
          <div className="space-y-1">
            <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
              Timeframe
            </div>
            <div className="inline-flex rounded-lg border border-slate-800 bg-[#0b0f19] p-0.5">
              {TIMEFRAME_OPTIONS.map((opt) => (
                <button
                  key={opt.label}
                  onClick={() => setTimeframeDays(opt.days)}
                  className={`px-2.5 py-1 text-xs font-medium rounded-md transition ${
                    timeframeDays === opt.days
                      ? "bg-sky-600 text-white"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          {/* Moving average window parameter */}
          <div className="space-y-1 min-w-[180px]">
            <div className="flex items-center justify-between text-[11px] font-medium uppercase tracking-wider text-slate-400">
              <span>Moving Avg Window</span>
              <span className="text-sky-400 font-semibold">{windowDays}d</span>
            </div>
            <input
              type="range"
              min={1}
              max={30}
              step={1}
              value={windowDays}
              onChange={(e) => setWindowDays(Number(e.target.value))}
              className="w-full accent-sky-500 cursor-pointer"
            />
          </div>

          {/* View toggle: Treemap vs Matrix Table */}
          <div className="space-y-1">
            <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
              View
            </div>
            <div className="inline-flex rounded-lg border border-slate-800 bg-[#0b0f19] p-0.5">
              <button
                onClick={() => setViewMode("treemap")}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium rounded-md transition ${
                  viewMode === "treemap"
                    ? "bg-sky-600 text-white"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <LayoutGrid className="h-3.5 w-3.5" />
                <span>Treemap</span>
              </button>
              <button
                onClick={() => setViewMode("table")}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium rounded-md transition ${
                  viewMode === "table"
                    ? "bg-sky-600 text-white"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <Table2 className="h-3.5 w-3.5" />
                <span>Table</span>
              </button>
            </div>
          </div>

          {/* Grouping / Columns & Sort */}
          {viewMode === "treemap" ? (
            <div className="space-y-1">
              <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
                Grouping
              </div>
              <div className="inline-flex rounded-lg border border-slate-800 bg-[#0b0f19] p-0.5">
                {(
                  [
                    { id: "region", label: "By Region" },
                    { id: "global", label: "Global" },
                  ] as const
                ).map((g) => (
                  <button
                    key={g.id}
                    onClick={() => setTreemapGroup(g.id)}
                    className={`px-2.5 py-1 text-xs font-medium rounded-md transition ${
                      treemapGroup === g.id
                        ? "bg-slate-700 text-white"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {g.label}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <>
              <div className="space-y-1">
                <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
                  Columns
                </div>
                <div className="inline-flex rounded-lg border border-slate-800 bg-[#0b0f19] p-0.5">
                  {(["region", "outlet"] as const).map((g) => (
                    <button
                      key={g}
                      onClick={() => setGroupBy(g)}
                      className={`px-2.5 py-1 text-xs font-medium rounded-md capitalize transition ${
                        groupBy === g
                          ? "bg-slate-700 text-white"
                          : "text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      {g}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-1">
                <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
                  Sort Topics
                </div>
                <select
                  value={sortBy}
                  onChange={(e) =>
                    setSortBy(e.target.value as "coverage" | "disagreement" | "sentiment")
                  }
                  className="rounded-lg border border-slate-800 bg-[#0b0f19] px-2.5 py-1.5 text-xs text-slate-200 focus:border-sky-500 focus:outline-none"
                >
                  <option value="coverage">Most Covered</option>
                  <option value="disagreement">Highest Disagreement</option>
                  <option value="sentiment">Strongest Sentiment</option>
                </select>
              </div>
            </>
          )}
        </div>

        {/* Collect button & status */}
        <div className="flex flex-wrap items-center gap-3">
          {matrix?.latest_snapshot && (
            <div className="text-right text-[11px] text-slate-400 hidden sm:block">
              <div>
                Last snapshot:{" "}
                <span className="text-slate-200">
                  {new Date(matrix.latest_snapshot.collected_at).toLocaleString()}
                </span>
              </div>
              <div>
                {matrix.latest_snapshot.outlet_count} outlets ·{" "}
                {matrix.latest_snapshot.headline_count} headlines
              </div>
            </div>
          )}

          {heatmapConfig && (
            <div
              title="Pinned in config/heatmap.json to keep longitudinal sentiment history consistent"
              className="rounded-lg border border-slate-800 bg-[#0b0f19] px-2.5 py-1.5 text-[11px] text-slate-400"
            >
              <span className="text-slate-500">Pinned model: </span>
              <code className="text-sky-300 font-mono">{heatmapConfig.model}</code>
            </div>
          )}

          <button
            onClick={handleCollect}
            disabled={collecting || !openrouterConfigured}
            className="inline-flex items-center gap-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 disabled:cursor-not-allowed px-3.5 py-2 text-xs font-semibold text-white transition"
          >
            {collecting ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <RefreshCw className="h-4 w-4" />
            )}
            <span>{collecting ? "Collecting & Scoring..." : "Collect Live Snapshot"}</span>
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      {/* Sentiment Color & Size Legend */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-1 text-xs text-slate-400">
        <div className="flex flex-wrap items-center gap-4">
          {viewMode === "treemap" && (
            <span className="text-slate-300 font-medium">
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
            <span className="inline-block rounded bg-amber-500/20 border border-amber-400/50 px-1.5 py-0.5 text-[10px] font-semibold text-amber-300">
              Δ
            </span>
            <span>Gradient tile = outlet sentiment disagreement (click to inspect sources)</span>
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <button
            onClick={() => setMinOutlets((v) => (v === 1 ? 2 : 1))}
            className={`rounded-lg border px-2.5 py-1 text-xs font-medium transition ${
              minOutlets === 2
                ? "border-sky-500/70 bg-sky-500/15 text-sky-300"
                : "border-slate-800 bg-[#131722] text-slate-400 hover:text-slate-200"
            }`}
          >
            2+ Outlets Only
          </button>

          <label className="inline-flex items-center gap-1.5 text-xs text-slate-400 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={includeOther}
              onChange={(e) => setIncludeOther(e.target.checked)}
              className="accent-sky-500 rounded"
            />
            <span>Show Other / One-Offs</span>
          </label>

          {selectedTopicSlugs.length > 0 && (
            <button
              onClick={() => setSelectedTopicSlugs([])}
              className="text-sky-400 hover:underline"
            >
              Clear focused topics ({selectedTopicSlugs.length})
            </button>
          )}
        </div>
      </div>

      {/* Heatmap Matrix */}
      <div className="rounded-xl border border-slate-800 bg-[#131722] overflow-hidden">
        {loading && !matrix ? (
          <div className="p-12 text-center text-sm text-slate-400">
            Loading world news heatmap...
          </div>
        ) : !matrix || matrix.topics.length === 0 ? (
          <div className="p-12 text-center space-y-3">
            <Flame className="h-10 w-10 text-slate-600 mx-auto" />
            <h3 className="text-base font-semibold text-slate-200">
              No Heatmap Data for This Timeframe
            </h3>
            <p className="text-sm text-slate-400 max-w-md mx-auto">
              Click <strong>Collect Live Snapshot</strong> to fetch front-page headlines
              across USA, Europe, Asia, and Rest of World outlets and score their
              topic sentiment & disagreement.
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
                <tr className="border-b border-slate-800 bg-[#0f1420] text-slate-300">
                  <th className="sticky left-0 z-10 bg-[#0f1420] px-4 py-3 font-semibold min-w-[210px]">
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
              <tbody className="divide-y divide-slate-800/70">
                {matrix.topics.map((topic) => {
                  const isFocused = selectedTopicSlugs.includes(topic.topic_slug);
                  return (
                    <tr
                      key={topic.topic_slug}
                      className={`hover:bg-slate-800/30 transition ${
                        isFocused ? "bg-sky-500/5" : ""
                      }`}
                    >
                      <td className="sticky left-0 z-10 bg-[#131722] px-4 py-2.5 border-r border-slate-800/70">
                        <button
                          onClick={() => toggleTopicFocus(topic.topic_slug)}
                          title="Click to focus this topic in the historical chart below"
                          className="text-left group"
                        >
                          <div
                            className={`font-medium group-hover:text-sky-300 transition ${
                              isFocused ? "text-sky-400" : "text-slate-100"
                            }`}
                          >
                            {topic.topic_label}
                          </div>
                          <div className="text-[10px] text-slate-500">
                            {topic.topic_slug}
                          </div>
                        </button>
                      </td>
                      <td className="px-3 py-2.5 text-center text-slate-300 font-medium">
                        {topic.total_mentions}
                      </td>
                      <td className="px-3 py-2.5 text-center">
                        <div className="font-mono text-[11px] text-slate-200">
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
                              <div className="h-12 rounded-lg border border-slate-800/60 bg-[#0b0f19]/40 flex items-center justify-center text-slate-700">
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
                              className="w-full h-12 rounded-lg border border-white/10 hover:border-white/50 px-2 py-1 flex flex-col justify-between text-left transition shadow-sm"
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
      </div>

      {/* Historical Moving Average Chart */}
      <section className="rounded-xl border border-slate-800 bg-[#131722] p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Activity className="h-4 w-4 text-sky-400" />
            <h3 className="text-sm font-semibold text-slate-100">
              Historic Evolution ({windowDays}-Day Moving Average)
            </h3>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            <div className="inline-flex rounded-lg border border-slate-800 bg-[#0b0f19] p-0.5">
              <button
                onClick={() => setHistoryChartType("stream")}
                className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-md transition ${
                  historyChartType === "stream"
                    ? "bg-sky-600 text-white"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <Waves className="h-3.5 w-3.5" />
                <span>Stream</span>
              </button>
              <button
                onClick={() => setHistoryChartType("line")}
                className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-md transition ${
                  historyChartType === "line"
                    ? "bg-sky-600 text-white"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <Activity className="h-3.5 w-3.5" />
                <span>Lines</span>
              </button>
            </div>

            <div className="inline-flex rounded-lg border border-slate-800 bg-[#0b0f19] p-0.5">
              {(["topics", "regions"] as const).map((m) => (
                <button
                  key={m}
                  onClick={() => setHistoryMode(m)}
                  className={`px-2.5 py-1 rounded-md capitalize transition ${
                    historyMode === m
                      ? "bg-slate-700 text-white"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  By {m}
                </button>
              ))}
            </div>

            {historyChartType === "stream" ? (
              <div className="inline-flex rounded-lg border border-slate-800 bg-[#0b0f19] p-0.5">
                {(
                  [
                    { id: "sentiment", label: "Color: Sentiment" },
                    { id: "topic", label: "Color: Topic" },
                  ] as const
                ).map((c) => (
                  <button
                    key={c.id}
                    onClick={() => setStreamColorMode(c.id)}
                    className={`px-2.5 py-1 rounded-md transition ${
                      streamColorMode === c.id
                        ? "bg-slate-700 text-white"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {c.label}
                  </button>
                ))}
              </div>
            ) : (
              <div className="inline-flex rounded-lg border border-slate-800 bg-[#0b0f19] p-0.5">
                {(
                  [
                    { id: "sentiment", label: "Sentiment" },
                    { id: "volume", label: "Volume" },
                    { id: "spread", label: "Disagreement" },
                  ] as const
                ).map((m) => (
                  <button
                    key={m.id}
                    onClick={() => setHistoryMetric(m.id)}
                    className={`px-2.5 py-1 rounded-md transition ${
                      historyMetric === m.id
                        ? "bg-slate-700 text-white"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
            )}

            <div className="flex items-center gap-1.5">
              <SlidersHorizontal className="h-3.5 w-3.5 text-slate-400" />
              <select
                value={historyRegion}
                onChange={(e) => setHistoryRegion(e.target.value)}
                className="rounded-lg border border-slate-800 bg-[#0b0f19] px-2.5 py-1 text-xs text-slate-200 focus:border-sky-500 focus:outline-none"
              >
                <option value="ALL">All Regions</option>
                <option value="USA">USA</option>
                <option value="Europe">Europe</option>
                <option value="Asia">Asia</option>
                <option value="Rest">Rest</option>
              </select>
            </div>
          </div>
        </div>

        {historyChartType === "stream" ? (
          <TopicStreamgraph
            days={history?.days ?? []}
            series={activeSeriesList}
            colorMode={streamColorMode}
            focusedKeys={historyMode === "topics" ? selectedTopicSlugs : []}
            onToggleKey={historyMode === "topics" ? toggleTopicFocus : undefined}
            palette={LINE_COLORS}
          />
        ) : chartData.length === 0 ? (
          <div className="h-64 flex items-center justify-center text-xs text-slate-500">
            Collect snapshots to view historical moving-average trends across days.
          </div>
        ) : (
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="day" stroke="#64748b" tick={{ fontSize: 11 }} />
                <YAxis
                  stroke="#64748b"
                  tick={{ fontSize: 11 }}
                  domain={historyMetric === "sentiment" ? [-1, 1] : ["auto", "auto"]}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0b0f19",
                    borderColor: "#334155",
                    borderRadius: "8px",
                    fontSize: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                {activeSeriesList.map((s, idx) => (
                  <Line
                    key={s.key}
                    type="monotone"
                    dataKey={s.key}
                    name={s.label}
                    stroke={LINE_COLORS[idx % LINE_COLORS.length]}
                    strokeWidth={2}
                    dot={{ r: 2 }}
                    connectNulls
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}
      </section>

      {/* Cell Source & Disagreement Drawer */}
      {activeCell && (
        <div className="fixed inset-0 z-50 flex justify-end bg-black/60 backdrop-blur-xs">
          <div className="w-full max-w-xl bg-[#131722] border-l border-slate-800 h-full overflow-y-auto p-6 space-y-5">
            <div className="flex items-start justify-between gap-4 border-b border-slate-800 pb-4">
              <div>
                <div className="text-xs font-medium uppercase tracking-wider text-sky-400">
                  {activeCell.column_label}
                </div>
                <h3 className="text-lg font-bold text-slate-100 mt-0.5">
                  {activeCell.topic_label}
                </h3>
                <div className="flex flex-wrap items-center gap-3 mt-2 text-xs text-slate-400">
                  <span>
                    Mean:{" "}
                    <strong className="text-slate-100">
                      {activeCell.mean_sentiment >= 0 ? "+" : ""}
                      {activeCell.mean_sentiment.toFixed(2)}
                    </strong>
                  </span>
                  <span>
                    Range:{" "}
                    <strong className="text-slate-100">
                      {activeCell.min_sentiment.toFixed(2)} to{" "}
                      {activeCell.max_sentiment.toFixed(2)}
                    </strong>
                  </span>
                  <span>
                    Spread Δ:{" "}
                    <strong className="text-amber-300">
                      {activeCell.spread.toFixed(2)}
                    </strong>
                  </span>
                </div>
                <button
                  onClick={() => toggleTopicFocus(activeCell.topic_slug)}
                  className={`mt-2.5 inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-[11px] font-medium transition ${
                    selectedTopicSlugs.includes(activeCell.topic_slug)
                      ? "border-sky-500/60 bg-sky-500/15 text-sky-300"
                      : "border-slate-700 bg-[#0b0f19] text-slate-300 hover:border-slate-600"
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
                className="rounded-lg border border-slate-700 p-1.5 text-slate-400 hover:text-white hover:bg-slate-800"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="space-y-3">
              {activeCell.articles.map((art) => (
                <div
                  key={`${art.headline_id}-${art.outlet_id}`}
                  className="rounded-xl border border-slate-800 bg-[#0b0f19] p-4 space-y-2"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2 text-xs">
                      <span className="font-semibold text-slate-100">
                        {art.outlet_name}
                      </span>
                      <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-400">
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
                    className="group flex items-start justify-between gap-2 text-sm font-medium text-sky-300 hover:text-sky-200"
                  >
                    <span>{art.title}</span>
                    <ExternalLink className="h-3.5 w-3.5 shrink-0 mt-1 text-slate-500 group-hover:text-sky-300" />
                  </a>

                  {art.framing_note && (
                    <p className="text-xs text-slate-400 leading-relaxed">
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
