import { useMemo } from "react";
import type { HistorySeries, HistorySeriesPoint } from "../types";
import { sentimentColor } from "../utils/sentiment";
import Streamgraph, { type StreamgraphSeries } from "./Streamgraph";

interface TopicStreamgraphProps {
  days: string[];
  series: HistorySeries[];
  colorMode: "sentiment" | "topic";
  focusedKeys: string[];
  onToggleKey?: (key: string) => void;
  palette: string[];
}

export default function TopicStreamgraph({
  days,
  series,
  colorMode,
  focusedKeys,
  onToggleKey,
  palette,
}: TopicStreamgraphProps) {
  const mappedSeries = useMemo<StreamgraphSeries<HistorySeriesPoint>[]>(
    () =>
      series.map((s) => ({
        key: s.key,
        label: s.label,
        points: s.points.map((pt) => ({
          day: pt.day,
          thickness: Math.max(0, pt.ma_volume ?? 0),
          colorScore: pt.ma_sentiment ?? 0,
          meta: pt,
        })),
      })),
    [series]
  );

  return (
    <Streamgraph
      days={days}
      series={mappedSeries}
      colorMode={colorMode === "sentiment" ? "signal" : "series"}
      focusedKeys={focusedKeys}
      onToggleKey={onToggleKey}
      palette={palette}
      emptyMessage="Collect snapshots to view historical moving-average trends across days."
      singleDayMessage="Single day so far — future scheduled snapshots will flow across days"
      tooltipHeaderRight="MA Vol · Sentiment"
      moreLabel="more topics"
      renderTooltipRow={({ label, seriesColor, point, colorMode: mode }) => {
        const sent = point.meta.ma_sentiment ?? 0;
        const vol = point.meta.ma_volume ?? 0;
        const spread = point.meta.ma_spread ?? 0;
        return (
          <>
            <span className="flex items-center gap-1.5 text-slate-800 dark:text-slate-200 truncate">
              <span
                className="inline-block h-2 w-2 rounded-full shrink-0"
                style={{
                  backgroundColor:
                    mode === "signal" ? sentimentColor(sent, 0.95) : seriesColor,
                }}
              />
              <span className="truncate">{label}</span>
            </span>
            <span className="flex items-center gap-1.5 font-mono text-[11px] shrink-0">
              <span className="text-slate-700 dark:text-slate-300">{vol.toFixed(1)}</span>
              <span
                style={{ backgroundColor: sentimentColor(sent, 0.9) }}
                className="rounded px-1 py-0.2 text-[10px] text-white"
              >
                {sent >= 0 ? "+" : ""}
                {sent.toFixed(2)}
              </span>
              <span className="text-[10px] text-amber-600 dark:text-amber-300">
                Δ{spread.toFixed(1)}
              </span>
            </span>
          </>
        );
      }}
      renderLegendMetric={(lastPt) => (
        <span className="font-mono text-[10px] text-slate-500 dark:text-slate-400">
          {(lastPt?.meta.ma_volume ?? 0).toFixed(1)}
        </span>
      )}
    />
  );
}
