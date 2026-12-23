import { useMemo } from "react";
import type { ConspiracyStreamPoint, ConspiracyStreamSeries } from "../types";
import { divergingColor } from "../utils/sentiment";
import Streamgraph, { type StreamgraphSeries } from "./Streamgraph";

interface ConspiracyStreamgraphProps {
  days: string[];
  series: ConspiracyStreamSeries[];
  colorMode: "theory" | "momentum";
  focusedKeys: string[];
  onToggleKey?: (key: string) => void;
  palette: string[];
  colorMap: Record<string, string>;
}

const VERDICT_LABEL: Record<string, string> = {
  strengthened: "Up",
  weakened: "Down",
  unchanged: "Flat",
  emerging: "New",
};

export default function ConspiracyStreamgraph({
  days,
  series,
  colorMode,
  focusedKeys,
  onToggleKey,
  palette,
  colorMap,
}: ConspiracyStreamgraphProps) {
  const mappedSeries = useMemo<StreamgraphSeries<ConspiracyStreamPoint>[]>(
    () =>
      series.map((s) => ({
        key: s.key,
        label: s.label,
        color: colorMap[s.key],
        points: s.points.map((pt) => ({
          day: pt.day,
          thickness: Math.max(0, pt.likelihood_pct),
          colorScore: Math.max(-1, Math.min(1, pt.delta_pct / 15)),
          meta: pt,
        })),
      })),
    [series, colorMap]
  );

  return (
    <Streamgraph
      days={days}
      series={mappedSeries}
      colorMode={colorMode === "momentum" ? "signal" : "series"}
      focusedKeys={focusedKeys}
      onToggleKey={onToggleKey}
      palette={palette}
      emptyMessage="No weekly macro-synthesis editions yet. The first scheduled run will chart competing theories here."
      singleDayMessage="Inaugural edition — future weekly cross-checks will flow across editions"
      tooltipHeaderRight="Likelihood · Weekly Δ"
      moreLabel="more theories"
      renderTooltipRow={({ label, seriesColor, point, colorMode: mode }) => {
        const pct = point.meta.likelihood_pct;
        const delta = point.meta.delta_pct;
        const verdict = point.meta.verdict;
        const badgeText =
          verdict === "emerging"
            ? "NEW"
            : `${delta > 0 ? "+" : ""}${delta.toFixed(1)}%`;
        const badgeScore =
          verdict === "emerging" ? 0.65 : Math.max(-1, Math.min(1, delta / 12));
        return (
          <>
            <span className="flex items-center gap-1.5 text-slate-800 dark:text-slate-200 truncate">
              <span
                className="inline-block h-2 w-2 rounded-full shrink-0"
                style={{
                  backgroundColor:
                    mode === "signal" ? divergingColor(badgeScore, 0.95) : seriesColor,
                }}
              />
              <span className="truncate">{label}</span>
            </span>
            <span className="flex items-center gap-1.5 font-mono text-[11px] shrink-0">
              <span className="text-slate-800 dark:text-slate-200 font-semibold">
                {pct.toFixed(1)}%
              </span>
              <span
                style={{ backgroundColor: divergingColor(badgeScore, 0.9) }}
                className="rounded px-1 py-0.2 text-[10px] text-white"
              >
                {badgeText}
              </span>
              <span className="hidden sm:inline text-[10px] text-slate-500 dark:text-slate-400">
                {VERDICT_LABEL[verdict] ?? ""}
              </span>
            </span>
          </>
        );
      }}
      renderLegendMetric={(lastPt) => (
        <span className="font-mono text-[10px] text-slate-500 dark:text-slate-400">
          {(lastPt?.meta.likelihood_pct ?? 0).toFixed(1)}%
        </span>
      )}
    />
  );
}
