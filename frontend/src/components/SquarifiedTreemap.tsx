import { memo, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { squarify, type TreemapInput, type TreemapRect } from "../utils/treemap";

export interface TreemapGroup<T> {
  key: string;
  label: string;
  value: number;
  items: TreemapInput<T>[];
}

interface SquarifiedTreemapProps<T> {
  mode: "grouped" | "flat";
  groups?: TreemapGroup<T>[];
  flatItems?: TreemapInput<T>[];
  height?: number;
  heightClassName?: string;
  minValue?: number;
  tooltipWidth?: number;
  tooltipHeight?: number;
  getTileKey: (item: T) => string;
  getTileBackground: (item: T) => string;
  isTileFocused?: (item: T) => boolean;
  onSelectTile: (item: T) => void;
  renderTileContent: (rect: TreemapRect<T>) => ReactNode;
  renderTooltip: (item: T) => ReactNode;
  renderGroupHeaderRight?: (groupKey: string, width: number) => ReactNode;
  onSelectGroup?: (groupKey: string) => void;
}

interface HoverState<T> {
  item: T;
  x: number;
  y: number;
}

interface TreemapTilesProps<T> {
  mode: "grouped" | "flat";
  groupedLayout: Array<{ groupRect: TreemapRect<TreemapGroup<T>>; tiles: TreemapRect<T>[] }>;
  flatLayout: TreemapRect<T>[];
  getTileKey: (item: T) => string;
  getTileBackground: (item: T) => string;
  isTileFocused?: (item: T) => boolean;
  onSelectTile: (item: T) => void;
  onTileHover: (e: React.MouseEvent<HTMLButtonElement>, item: T) => void;
  onTileLeave: () => void;
  renderTileContent: (rect: TreemapRect<T>) => ReactNode;
  renderGroupHeaderRight?: (groupKey: string, width: number) => ReactNode;
  onSelectGroup?: (groupKey: string) => void;
}

function TreemapTilesInner<T>({
  mode,
  groupedLayout,
  flatLayout,
  getTileKey,
  getTileBackground,
  isTileFocused,
  onSelectTile,
  onTileHover,
  onTileLeave,
  renderTileContent,
  renderGroupHeaderRight,
  onSelectGroup,
}: TreemapTilesProps<T>) {
  const renderTile = (rect: TreemapRect<T>, keyPrefix: string) => {
    const { x, y, w, h, data: item } = rect;
    if (w < 4 || h < 4) return null;

    const focused = isTileFocused ? isTileFocused(item) : false;

    return (
      <button
        key={`${keyPrefix}-${getTileKey(item)}`}
        type="button"
        onClick={() => onSelectTile(item)}
        onMouseEnter={(e) => onTileHover(e, item)}
        onMouseMove={(e) => onTileHover(e, item)}
        onMouseLeave={onTileLeave}
        style={{
          left: x,
          top: y,
          width: Math.max(0, w),
          height: Math.max(0, h),
          background: getTileBackground(item),
        }}
        className={`absolute overflow-hidden border border-white/90 dark:border-[#0b0f19] hover:z-20 hover:ring-2 hover:ring-slate-900/90 dark:hover:ring-white/90 transition-[box-shadow,filter] hover:brightness-110 flex flex-col items-center justify-center text-center select-none ${
          focused ? "z-10 ring-2 ring-sky-400" : ""
        }`}
      >
        {renderTileContent(rect)}
      </button>
    );
  };

  if (mode === "grouped") {
    return (
      <>
        {groupedLayout.map(({ groupRect, tiles }) => (
          <div
            key={groupRect.data.key}
            style={{
              left: groupRect.x,
              top: groupRect.y,
              width: Math.max(0, groupRect.w),
              height: Math.max(0, groupRect.h),
            }}
            className="absolute border border-slate-300 dark:border-slate-900 bg-slate-100 dark:bg-[#0f1420] overflow-hidden"
          >
            {onSelectGroup ? (
              <button
                type="button"
                onClick={() => onSelectGroup(groupRect.data.key)}
                className="h-6 w-full px-2 flex items-center justify-between gap-2 bg-slate-100 dark:bg-[#111622] hover:bg-slate-200/80 dark:hover:bg-slate-800/80 border-b border-slate-200 dark:border-slate-800/90 text-[11px] font-bold tracking-wider uppercase text-slate-800 dark:text-slate-200 cursor-pointer transition text-left"
              >
                <span className="truncate">{groupRect.data.label}</span>
                {renderGroupHeaderRight?.(groupRect.data.key, groupRect.w)}
              </button>
            ) : (
              <div className="h-6 px-2 flex items-center justify-between gap-2 bg-slate-100 dark:bg-[#111622] border-b border-slate-200 dark:border-slate-800/90 text-[11px] font-bold tracking-wider uppercase text-slate-800 dark:text-slate-200">
                <span className="truncate">{groupRect.data.label}</span>
                {renderGroupHeaderRight?.(groupRect.data.key, groupRect.w)}
              </div>
            )}

            {tiles.map((t) => renderTile(t, groupRect.data.key))}
          </div>
        ))}
      </>
    );
  }

  return <>{flatLayout.map((t) => renderTile(t, "flat"))}</>;
}

const TreemapTiles = memo(TreemapTilesInner) as typeof TreemapTilesInner;

export default function SquarifiedTreemap<T>({
  mode,
  groups = [],
  flatItems = [],
  height = 560,
  heightClassName,
  minValue = 0.5,
  tooltipWidth = 310,
  tooltipHeight = 210,
  getTileKey,
  getTileBackground,
  isTileFocused,
  onSelectTile,
  renderTileContent,
  renderTooltip,
  renderGroupHeaderRight,
  onSelectGroup,
}: SquarifiedTreemapProps<T>) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const hoverRafRef = useRef<number | null>(null);
  const [size, setSize] = useState<{ w: number; h: number }>({ w: 1100, h: height });
  const [hover, setHover] = useState<HoverState<T> | null>(null);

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

  useEffect(() => {
    return () => {
      if (hoverRafRef.current !== null) {
        window.cancelAnimationFrame(hoverRafRef.current);
      }
    };
  }, []);

  const groupedLayout = useMemo(() => {
    if (mode !== "grouped") return [];

    const nonEmpty = groups.filter((g) => g.items.length > 0);
    const groupRects = squarify(
      nonEmpty.map((g) => ({ value: g.value, data: g })),
      { x: 0, y: 0, w: size.w, h: size.h },
      minValue
    );

    const HEADER_H = 24;
    return groupRects.map((groupRect) => {
      const tiles = squarify(
        groupRect.data.items,
        {
          x: 1,
          y: HEADER_H,
          w: Math.max(0, groupRect.w - 2),
          h: Math.max(0, groupRect.h - HEADER_H - 1),
        },
        minValue
      );
      return { groupRect, tiles };
    });
  }, [mode, groups, size, minValue]);

  const flatLayout = useMemo(() => {
    if (mode !== "flat") return [];
    return squarify(flatItems, { x: 0, y: 0, w: size.w, h: size.h }, minValue);
  }, [mode, flatItems, size, minValue]);

  const handleMouseMove = useCallback(
    (e: React.MouseEvent<HTMLButtonElement>, item: T) => {
      const container = containerRef.current;
      if (!container) return;
      const rect = container.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      if (hoverRafRef.current !== null) {
        window.cancelAnimationFrame(hoverRafRef.current);
      }
      hoverRafRef.current = window.requestAnimationFrame(() => {
        hoverRafRef.current = null;
        setHover({ item, x, y });
      });
    },
    []
  );

  const handleMouseLeave = useCallback(() => {
    if (hoverRafRef.current !== null) {
      window.cancelAnimationFrame(hoverRafRef.current);
      hoverRafRef.current = null;
    }
    setHover(null);
  }, []);

  const effTooltipW = Math.min(tooltipWidth, Math.max(220, size.w - 16));
  const tooltipLeft = hover
    ? Math.min(Math.max(8, hover.x + 14), Math.max(8, size.w - effTooltipW - 8))
    : 0;
  const tooltipTop = hover
    ? Math.min(Math.max(8, hover.y + 14), Math.max(8, size.h - tooltipHeight - 8))
    : 0;

  return (
    <div
      ref={containerRef}
      style={heightClassName ? undefined : { height }}
      className={`relative w-full bg-slate-200 dark:bg-[#0b0f19] select-none overflow-hidden ${heightClassName ?? ""}`}
    >
      <TreemapTiles
        mode={mode}
        groupedLayout={groupedLayout}
        flatLayout={flatLayout}
        getTileKey={getTileKey}
        getTileBackground={getTileBackground}
        isTileFocused={isTileFocused}
        onSelectTile={onSelectTile}
        onTileHover={handleMouseMove}
        onTileLeave={handleMouseLeave}
        renderTileContent={renderTileContent}
        renderGroupHeaderRight={renderGroupHeaderRight}
        onSelectGroup={onSelectGroup}
      />

      {hover && (
        <div
          style={{ left: tooltipLeft, top: tooltipTop, width: effTooltipW }}
          className="pointer-events-none absolute z-30 rounded-lg border border-slate-200 dark:border-slate-700 bg-white/95 dark:bg-[#0b0f19]/95 p-3 shadow-xl dark:shadow-2xl backdrop-blur text-xs space-y-2"
        >
          {renderTooltip(hover.item)}
        </div>
      )}
    </div>
  );
}
