import { useEffect, useMemo, useRef, useState } from "react";
import type { HeatmapCell, HeatmapMatrixResponse } from "../types";
import { cellBackground, sentimentColor } from "../utils/sentiment";

interface TreemapInput<T> {
  value: number;
  data: T;
}

interface TreemapRect<T> {
  x: number;
  y: number;
  w: number;
  h: number;
  data: T;
}

interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

interface NormItem<T> {
  area: number;
  data: T;
}

function worstAspectRatio<T>(row: NormItem<T>[], shortSide: number): number {
  if (row.length === 0 || shortSide <= 0) return Infinity;
  let sum = 0;
  let minA = Infinity;
  let maxA = 0;
  for (const item of row) {
    sum += item.area;
    if (item.area < minA) minA = item.area;
    if (item.area > maxA) maxA = item.area;
  }
  const s2 = sum * sum;
  const w2 = shortSide * shortSide;
  return Math.max((w2 * maxA) / s2, s2 / (w2 * minA));
}

function layoutRow<T>(
  row: NormItem<T>[],
  box: Box,
  horizontal: boolean
): { rects: TreemapRect<T>[]; remaining: Box } {
  const sum = row.reduce((acc, item) => acc + item.area, 0);
  const rects: TreemapRect<T>[] = [];

  if (horizontal) {
    // Row spans the height on the left edge
    const rowWidth = box.h > 0 ? sum / box.h : 0;
    let curY = box.y;
    for (const item of row) {
      const itemHeight = rowWidth > 0 ? item.area / rowWidth : 0;
      rects.push({
        x: box.x,
        y: curY,
        w: rowWidth,
        h: itemHeight,
        data: item.data,
      });
      curY += itemHeight;
    }
    return {
      rects,
      remaining: {
        x: box.x + rowWidth,
        y: box.y,
        w: Math.max(0, box.w - rowWidth),
        h: box.h,
      },
    };
  }

  // Row spans the width along the top edge
  const rowHeight = box.w > 0 ? sum / box.w : 0;
  let curX = box.x;
  for (const item of row) {
    const itemWidth = rowHeight > 0 ? item.area / rowHeight : 0;
    rects.push({
      x: curX,
      y: box.y,
      w: itemWidth,
      h: rowHeight,
      data: item.data,
    });
    curX += itemWidth;
  }
  return {
    rects,
    remaining: {
      x: box.x,
      y: box.y + rowHeight,
      w: box.w,
      h: Math.max(0, box.h - rowHeight),
    },
  };
}

/** Standard Bruls-Huizing-van Wijk squarified treemap layout. */
export function squarify<T>(
  items: TreemapInput<T>[],
  bounds: Box
): TreemapRect<T>[] {
  if (items.length === 0 || bounds.w <= 0 || bounds.h <= 0) return [];

  const clamped = items
    .map((item) => ({ value: Math.max(0.5, item.value), data: item.data }))
    .sort((a, b) => b.value - a.value);

  const totalValue = clamped.reduce((acc, item) => acc + item.value, 0);
  if (totalValue <= 0) return [];

  const totalArea = bounds.w * bounds.h;
  const normalized: NormItem<T>[] = clamped.map((item) => ({
    area: (item.value / totalValue) * totalArea,
    data: item.data,
  }));

  const output: TreemapRect<T>[] = [];
  let box: Box = { ...bounds };
  let currentRow: NormItem<T>[] = [];

  for (const item of normalized) {
    const horizontal = box.w >= box.h;
    const shortSide = Math.min(box.w, box.h);

    if (currentRow.length === 0) {
      currentRow.push(item);
      continue;
    }

    const currentWorst = worstAspectRatio(currentRow, shortSide);
    const nextWorst = worstAspectRatio([...currentRow, item], shortSide);

    if (nextWorst <= currentWorst) {
      currentRow.push(item);
    } else {
      const { rects, remaining } = layoutRow(currentRow, box, horizontal);
      output.push(...rects);
      box = remaining;
      currentRow = [item];
    }
  }

  if (currentRow.length > 0) {
    const { rects } = layoutRow(currentRow, box, box.w >= box.h);
    output.push(...rects);
  }

  return output;
}

interface RegionBucket {
  region: string;
  cells: HeatmapCell[];
  totalOutlets: number;
  totalMentions: number;
}

interface NewsTreemapProps {
  matrix: HeatmapMatrixResponse;
  grouping: "region" | "global";
  focusedTopicSlugs: string[];
  onSelectCell: (cell: HeatmapCell) => void;
}

interface HoverState {
  cell: HeatmapCell;
  x: number;
  y: number;
}

export default function NewsTreemap({
  matrix,
  grouping,
  focusedTopicSlugs,
  onSelectCell,
}: NewsTreemapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [size, setSize] = useState<{ w: number; h: number }>({ w: 1100, h: 560 });
  const [hover, setHover] = useState<HoverState | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const update = () => {
      if (el.clientWidth > 0 && el.clientHeight > 0) {
        setSize({ w: el.clientWidth, h: el.clientHeight });
      }
    };
    update();

    const observer = new ResizeObserver(update);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const regionLayout = useMemo(() => {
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

    const buckets: RegionBucket[] = [];
    for (const [region, cells] of byRegion.entries()) {
      if (cells.length === 0) continue;
      const totalOutlets = cells.reduce((s, c) => s + c.outlet_count, 0);
      const totalMentions = cells.reduce((s, c) => s + c.mention_count, 0);
      buckets.push({ region, cells, totalOutlets, totalMentions });
    }

    const regionRects = squarify(
      buckets.map((b) => ({
        value: b.totalOutlets + b.totalMentions * 0.05,
        data: b,
      })),
      { x: 0, y: 0, w: size.w, h: size.h }
    );

    const HEADER_H = 24;
    return regionRects.map((regRect) => {
      const innerRects = squarify(
        regRect.data.cells.map((cell) => ({
          value: cell.outlet_count + cell.mention_count * 0.05,
          data: cell,
        })),
        {
          x: 1,
          y: HEADER_H,
          w: Math.max(0, regRect.w - 2),
          h: Math.max(0, regRect.h - HEADER_H - 1),
        }
      );
      return {
        regionRect: regRect,
        tiles: innerRects,
      };
    });
  }, [matrix, grouping, size]);

  const globalLayout = useMemo(() => {
    if (grouping !== "global") return [];

    const globalCells: HeatmapCell[] = matrix.topics.map((topic) => {
      const cellList = Object.values(topic.cells);
      const allArticles = cellList.flatMap((c) => c.articles);
      const uniqueOutlets = new Set(allArticles.map((a) => a.outlet_id)).size;
      const sentiments = allArticles.map((a) => a.sentiment);
      const minS = sentiments.length > 0 ? Math.min(...sentiments) : topic.overall_sentiment;
      const maxS = sentiments.length > 0 ? Math.max(...sentiments) : topic.overall_sentiment;
      const spread = Number((maxS - minS).toFixed(3));
      const hasDisagreement =
        uniqueOutlets >= 2 && (spread >= 0.45 || topic.overall_std_dev >= 0.25);

      return {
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
    });

    return squarify(
      globalCells.map((cell) => ({
        value: cell.outlet_count + cell.mention_count * 0.05,
        data: cell,
      })),
      { x: 0, y: 0, w: size.w, h: size.h }
    );
  }, [matrix, grouping, size]);

  const handleMouseMove = (
    e: React.MouseEvent<HTMLButtonElement>,
    cell: HeatmapCell
  ) => {
    const container = containerRef.current;
    if (!container) return;
    const rect = container.getBoundingClientRect();
    setHover({
      cell,
      x: e.clientX - rect.left,
      y: e.clientY - rect.top,
    });
  };

  const renderTile = (rect: TreemapRect<HeatmapCell>, keyPrefix: string) => {
    const { x, y, w, h, data: cell } = rect;
    if (w < 4 || h < 4) return null;

    const isFocused = focusedTopicSlugs.includes(cell.topic_slug);
    const isLarge = w >= 125 && h >= 66;
    const isMedium = w >= 72 && h >= 40;
    const isTiny = w < 48 || h < 26;

    return (
      <button
        key={`${keyPrefix}-${cell.topic_slug}-${cell.column_key}`}
        type="button"
        onClick={() => onSelectCell(cell)}
        onMouseEnter={(e) => handleMouseMove(e, cell)}
        onMouseMove={(e) => handleMouseMove(e, cell)}
        onMouseLeave={() => setHover(null)}
        style={{
          left: x,
          top: y,
          width: Math.max(0, w),
          height: Math.max(0, h),
          background: cellBackground(cell),
        }}
        className={`absolute overflow-hidden border border-white/90 dark:border-[#0b0f19] hover:z-20 hover:ring-2 hover:ring-slate-900/90 dark:hover:ring-white/90 transition-[box-shadow,filter] hover:brightness-110 flex flex-col items-center justify-center text-center select-none ${
          isFocused ? "z-10 ring-2 ring-sky-400" : ""
        }`}
      >
        {!isTiny && (
          <div className="px-1.5 w-full flex flex-col items-center justify-center gap-0.5 leading-tight">
            <span
              className={`font-bold text-white drop-shadow-[0_1px_2px_rgba(0,0,0,0.85)] line-clamp-2 ${
                isLarge
                  ? "text-xs sm:text-sm"
                  : isMedium
                  ? "text-[11px]"
                  : "text-[10px] line-clamp-1"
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
        )}
      </button>
    );
  };

  // Clamp tooltip inside container bounds
  const tooltipW = 310;
  const tooltipH = 210;
  const tooltipLeft = hover
    ? Math.min(Math.max(8, hover.x + 14), Math.max(8, size.w - tooltipW - 8))
    : 0;
  const tooltipTop = hover
    ? Math.min(Math.max(8, hover.y + 14), Math.max(8, size.h - tooltipH - 8))
    : 0;

  return (
    <div
      ref={containerRef}
      className="relative w-full h-[560px] bg-slate-200 dark:bg-[#0b0f19] select-none overflow-hidden"
    >
      {grouping === "region"
        ? regionLayout.map(({ regionRect, tiles }) => (
            <div
              key={regionRect.data.region}
              style={{
                left: regionRect.x,
                top: regionRect.y,
                width: Math.max(0, regionRect.w),
                height: Math.max(0, regionRect.h),
              }}
              className="absolute border border-slate-300 dark:border-slate-900 bg-slate-100 dark:bg-[#0f1420] overflow-hidden"
            >
              {/* Finviz-style Sector Header */}
              <div className="h-6 px-2 flex items-center justify-between bg-slate-100 dark:bg-[#111622] border-b border-slate-200 dark:border-slate-800/90 text-[11px] font-bold tracking-wider uppercase text-slate-800 dark:text-slate-200">
                <span className="truncate">{regionRect.data.region}</span>
                {regionRect.w >= 140 && (
                  <span className="text-[10px] font-normal text-slate-500 dark:text-slate-400">
                    {regionRect.data.cells.length} topics
                  </span>
                )}
              </div>

              {tiles.map((t) => renderTile(t, regionRect.data.region))}
            </div>
          ))
        : globalLayout.map((t) => renderTile(t, "global"))}

      {/* Floating Finviz Hover Card */}
      {hover && (
        <div
          style={{ left: tooltipLeft, top: tooltipTop, width: tooltipW }}
          className="pointer-events-none absolute z-30 rounded-lg border border-slate-200 dark:border-slate-700 bg-white/95 dark:bg-[#0b0f19]/95 p-3 shadow-xl dark:shadow-2xl backdrop-blur text-xs space-y-2"
        >
          <div className="flex items-start justify-between gap-2 border-b border-slate-200 dark:border-slate-800 pb-2">
            <div>
              <div className="text-[10px] font-semibold uppercase tracking-wider text-sky-600 dark:text-sky-400">
                {hover.cell.column_label}
              </div>
              <div className="font-bold text-slate-900 dark:text-slate-100 text-sm leading-snug">
                {hover.cell.topic_label}
              </div>
            </div>
            <span
              style={{ backgroundColor: sentimentColor(hover.cell.mean_sentiment, 0.95) }}
              className="rounded px-1.5 py-0.5 font-mono font-bold text-white shrink-0"
            >
              {hover.cell.mean_sentiment >= 0 ? "+" : ""}
              {hover.cell.mean_sentiment.toFixed(2)}
            </span>
          </div>

          <div className="flex items-center justify-between text-[11px] text-slate-600 dark:text-slate-400">
            <span>
              <strong className="text-slate-900 dark:text-slate-200">{hover.cell.outlet_count}</strong> outlets ·{" "}
              <strong className="text-slate-900 dark:text-slate-200">{hover.cell.mention_count}</strong> articles
            </span>
            <span>
              Δ <strong className="text-amber-600 dark:text-amber-300">{hover.cell.spread.toFixed(2)}</strong> (
              {hover.cell.min_sentiment.toFixed(1)} to {hover.cell.max_sentiment.toFixed(1)})
            </span>
          </div>

          <div className="space-y-1.5 pt-0.5">
            {hover.cell.articles.slice(0, 3).map((art) => (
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
            {hover.cell.articles.length > 3 && (
              <div className="text-[10px] text-slate-500">
                +{hover.cell.articles.length - 3} more — click tile to inspect all
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
