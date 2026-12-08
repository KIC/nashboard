import { useMemo } from "react";
import type { HeatmapCell, HeatmapMatrixResponse } from "../types";
import { cellBackground, sentimentColor } from "../utils/sentiment";
import type { TreemapRect } from "../utils/treemap";
import SquarifiedTreemap, { type TreemapGroup } from "./SquarifiedTreemap";

export { squarify } from "../utils/treemap";

interface NewsTreemapProps {
  matrix: HeatmapMatrixResponse;
  grouping: "region" | "global";
  focusedTopicSlugs: string[];
  onSelectCell: (cell: HeatmapCell) => void;
}

export default function NewsTreemap({
  matrix,
  grouping,
  focusedTopicSlugs,
  onSelectCell,
}: NewsTreemapProps) {
  const groups = useMemo<TreemapGroup<HeatmapCell>[]>(() => {
    if (grouping !== "region") return [];

    const byRegion = new Map<string, HeatmapCell[]>();
    for (const col of matrix.columns) {
      byRegion.set(col.key, []);
    }

    for (const topic of matrix.topics) {
      for (const col of matrix.columns) {
        const cell = topic.cells[col.key];
        if (cell) {
          const list = byRegion.get(col.key) ?? [];
          list.push(cell);
          byRegion.set(col.key, list);
        }
      }
    }

    const result: TreemapGroup<HeatmapCell>[] = [];
    for (const [region, cells] of byRegion.entries()) {
      if (cells.length === 0) continue;
      const totalOutlets = cells.reduce((s, c) => s + c.outlet_count, 0);
      const totalMentions = cells.reduce((s, c) => s + c.mention_count, 0);
      result.push({
        key: region,
        label: region,
        value: totalOutlets + totalMentions * 0.05,
        items: cells.map((cell) => ({
          value: cell.outlet_count + cell.mention_count * 0.05,
          data: cell,
        })),
      });
    }
    return result;
  }, [matrix, grouping]);

  const flatItems = useMemo(() => {
    if (grouping !== "global") return [];
    return matrix.topics.map((topic) => {
      const cellList = Object.values(topic.cells);
      const allArticles = cellList.flatMap((c) => c.articles);
      const uniqueOutlets = new Set(allArticles.map((a) => a.outlet_id)).size;
      const sentiments = allArticles.map((a) => a.sentiment);
      const minS = sentiments.length > 0 ? Math.min(...sentiments) : topic.overall_sentiment;
      const maxS = sentiments.length > 0 ? Math.max(...sentiments) : topic.overall_sentiment;
      const spread = Number((maxS - minS).toFixed(3));
      const hasDisagreement =
        uniqueOutlets >= 2 && (spread >= 0.45 || topic.overall_std_dev >= 0.25);

      const cell: HeatmapCell = {
        topic_slug: topic.topic_slug,
        topic_label: topic.topic_label,
        column_key: "GLOBAL",
        column_label: "All Regions",
        mean_sentiment: topic.overall_sentiment,
        min_sentiment: Number(minS.toFixed(3)),
        max_sentiment: Number(maxS.toFixed(3)),
        spread,
        std_dev: topic.overall_std_dev,
        mention_count: topic.total_mentions,
        outlet_count: uniqueOutlets || cellList.reduce((s, c) => s + c.outlet_count, 0),
        has_disagreement: hasDisagreement,
        articles: allArticles,
      };
      return {
        value: cell.outlet_count + cell.mention_count * 0.05,
        data: cell,
      };
    });
  }, [matrix, grouping]);

  const groupTopicCounts = useMemo(
    () => new Map(groups.map((g) => [g.key, g.items.length])),
    [groups]
  );

  const renderTileContent = (rect: TreemapRect<HeatmapCell>) => {
    const { w, h, data: cell } = rect;
    const isLarge = w >= 125 && h >= 66;
    const isMedium = w >= 72 && h >= 40;
    const isTiny = w < 48 || h < 26;
    if (isTiny) return null;

    return (
      <div className="px-1.5 w-full flex flex-col items-center justify-center gap-0.5 leading-tight">
        <span
          className={`font-bold text-white drop-shadow-[0_1px_2px_rgba(0,0,0,0.85)] line-clamp-2 ${
            isLarge ? "text-xs sm:text-sm" : isMedium ? "text-[11px]" : "text-[10px] line-clamp-1"
          }`}
        >
          {cell.topic_label}
        </span>

        {isLarge && (
          <>
            <span className="font-mono text-xs font-semibold text-white/95 drop-shadow-[0_1px_2px_rgba(0,0,0,0.85)]">
              {cell.mean_sentiment >= 0 ? "+" : ""}
              {cell.mean_sentiment.toFixed(2)}
            </span>
            <div className="flex items-center gap-1 text-[10px] font-medium text-white/85 drop-shadow-[0_1px_2px_rgba(0,0,0,0.85)]">
              <span>
                {cell.outlet_count} {cell.outlet_count === 1 ? "outlet" : "outlets"}
              </span>
              {cell.has_disagreement && (
                <span className="rounded bg-black/45 px-1 py-0.2 text-[9px] font-bold text-amber-300">
                  Δ{cell.spread.toFixed(1)}
                </span>
              )}
            </div>
          </>
        )}

        {!isLarge && isMedium && (
          <span className="font-mono text-[10px] text-white/90 drop-shadow-[0_1px_2px_rgba(0,0,0,0.85)]">
            {cell.mean_sentiment >= 0 ? "+" : ""}
            {cell.mean_sentiment.toFixed(2)} · {cell.outlet_count} src
          </span>
        )}
      </div>
    );
  };

  const renderTooltip = (cell: HeatmapCell) => (
    <>
      <div className="flex items-start justify-between gap-2 border-b border-slate-200 dark:border-slate-800 pb-2">
        <div>
          <div className="text-[10px] font-semibold uppercase tracking-wider text-sky-600 dark:text-sky-400">
            {cell.column_label}
          </div>
          <div className="font-bold text-slate-900 dark:text-slate-100 text-sm leading-snug">
            {cell.topic_label}
          </div>
        </div>
        <span
          style={{ backgroundColor: sentimentColor(cell.mean_sentiment, 0.95) }}
          className="rounded px-1.5 py-0.5 font-mono font-bold text-white shrink-0"
        >
          {cell.mean_sentiment >= 0 ? "+" : ""}
          {cell.mean_sentiment.toFixed(2)}
        </span>
      </div>

      <div className="flex items-center justify-between text-[11px] text-slate-600 dark:text-slate-400">
        <span>
          <strong className="text-slate-900 dark:text-slate-200">{cell.outlet_count}</strong> outlets ·{" "}
          <strong className="text-slate-900 dark:text-slate-200">{cell.mention_count}</strong> articles
        </span>
        <span>
          Δ <strong className="text-amber-600 dark:text-amber-300">{cell.spread.toFixed(2)}</strong> (
          {cell.min_sentiment.toFixed(1)} to {cell.max_sentiment.toFixed(1)})
        </span>
      </div>

      <div className="space-y-1.5 pt-0.5">
        {cell.articles.slice(0, 3).map((art) => (
          <div
            key={`${art.headline_id}-${art.outlet_id}`}
            className="flex items-start justify-between gap-2 text-[11px]"
          >
            <span className="text-slate-700 dark:text-slate-300 line-clamp-1">
              <strong className="text-slate-900 dark:text-slate-100">{art.outlet_name}:</strong>{" "}
              {art.title}
            </span>
            <span
              style={{ backgroundColor: sentimentColor(art.sentiment, 0.9) }}
              className="rounded px-1 font-mono text-[10px] text-white shrink-0"
            >
              {art.sentiment >= 0 ? "+" : ""}
              {art.sentiment.toFixed(1)}
            </span>
          </div>
        ))}
        {cell.articles.length > 3 && (
          <div className="text-[10px] text-slate-500">
            +{cell.articles.length - 3} more — click tile to inspect all
          </div>
        )}
      </div>
    </>
  );

  return (
    <SquarifiedTreemap
      mode={grouping === "region" ? "grouped" : "flat"}
      groups={groups}
      flatItems={flatItems}
      height={560}
      heightClassName="h-[460px] sm:h-[560px]"
      minValue={0.5}
      tooltipWidth={310}
      tooltipHeight={210}
      getTileKey={(cell) => `${cell.topic_slug}-${cell.column_key}`}
      getTileBackground={cellBackground}
      isTileFocused={(cell) => focusedTopicSlugs.includes(cell.topic_slug)}
      onSelectTile={onSelectCell}
      renderTileContent={renderTileContent}
      renderTooltip={renderTooltip}
      renderGroupHeaderRight={(regionKey, width) =>
        width >= 140 ? (
          <span className="text-[10px] font-normal text-slate-500 dark:text-slate-400">
            {groupTopicCounts.get(regionKey) ?? 0} topics
          </span>
        ) : null
      }
    />
  );
}
