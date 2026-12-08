import { useMemo } from "react";
import type { Sp500SectorSummary, Sp500StockMetric } from "../types";
import { formatCompactUsd, formatPrice } from "../utils/format";
import { divergingColor, returnToColorScore } from "../utils/sentiment";
import type { TreemapRect } from "../utils/treemap";
import SquarifiedTreemap, { type TreemapGroup } from "./SquarifiedTreemap";

interface Sp500TreemapProps {
  stocks: Sp500StockMetric[];
  sectors: Sp500SectorSummary[];
  grouping: "sector" | "global";
  colorSaturationPct: number;
  focusedSymbols: string[];
  onSelectStock: (stock: Sp500StockMetric) => void;
  onSelectSector?: (sector: string) => void;
}

function formatSignedPct(val: number, digits = 2): string {
  return `${val >= 0 ? "+" : ""}${val.toFixed(digits)}%`;
}

export default function Sp500Treemap({
  stocks,
  sectors,
  grouping,
  colorSaturationPct,
  focusedSymbols,
  onSelectStock,
  onSelectSector,
}: Sp500TreemapProps) {
  const sectorMap = useMemo(
    () => new Map(sectors.map((s) => [s.sector, s])),
    [sectors]
  );

  const groups = useMemo<TreemapGroup<Sp500StockMetric>[]>(() => {
    if (grouping !== "sector") return [];

    const bySector = new Map<string, Sp500StockMetric[]>();
    for (const stock of stocks) {
      const list = bySector.get(stock.sector) ?? [];
      list.push(stock);
      bySector.set(stock.sector, list);
    }

    const result: TreemapGroup<Sp500StockMetric>[] = [];
    for (const [sectorName, list] of bySector.entries()) {
      const totalAbs = list.reduce((sum, s) => sum + Math.max(1e-4, s.abs_flow_pct), 0);
      result.push({
        key: sectorName,
        label: sectorName,
        value: totalAbs,
        items: list.map((s) => ({
          value: Math.max(1e-4, s.abs_flow_pct),
          data: s,
        })),
      });
    }
    return result.sort((a, b) => b.value - a.value);
  }, [stocks, grouping]);

  const flatItems = useMemo(() => {
    if (grouping !== "global") return [];
    return stocks.map((s) => ({
      value: Math.max(1e-4, s.abs_flow_pct),
      data: s,
    }));
  }, [stocks, grouping]);

  const tileColor = (stock: Sp500StockMetric) => {
    const score = returnToColorScore(stock.period_return_pct, colorSaturationPct);
    return divergingColor(score, 0.92);
  };

  const renderTileContent = (rect: TreemapRect<Sp500StockMetric>) => {
    const { w, h, data: stock } = rect;
    const isLarge = w >= 94 && h >= 56;
    const isMedium = w >= 52 && h >= 32;
    const isSmall = w >= 26 && h >= 18;
    if (!isSmall) return null;

    return (
      <div className="px-1 w-full flex flex-col items-center justify-center gap-0.5 leading-tight">
        <div className="flex items-center justify-center gap-1 max-w-full">
          <span
            className={`font-bold text-white drop-shadow-[0_1px_2px_rgba(0,0,0,0.85)] truncate ${
              isLarge ? "text-xs sm:text-sm" : isMedium ? "text-[11px]" : "text-[9px]"
            }`}
          >
            {stock.display_symbol}
          </span>
          {isLarge && stock.has_divergence && (
            <span
              title="Net volume flow sign diverges from period price move"
              className="rounded bg-black/45 px-1 text-[9px] font-bold text-amber-300"
            >
              ⚡
            </span>
          )}
        </div>

        {isLarge && (
          <>
            <span className="font-mono text-[11px] font-semibold text-white/95 drop-shadow-[0_1px_2px_rgba(0,0,0,0.85)]">
              {formatSignedPct(stock.period_return_pct)}
            </span>
            <span className="font-mono text-[10px] text-white/85 drop-shadow-[0_1px_2px_rgba(0,0,0,0.85)]">
              Flow {formatSignedPct(stock.net_flow_pct)}
            </span>
          </>
        )}

        {!isLarge && isMedium && (
          <span className="font-mono text-[9.5px] text-white/90 drop-shadow-[0_1px_2px_rgba(0,0,0,0.85)]">
            {formatSignedPct(stock.period_return_pct, 1)}
          </span>
        )}
      </div>
    );
  };

  const renderTooltip = (stock: Sp500StockMetric) => {
    const score = returnToColorScore(stock.period_return_pct, colorSaturationPct);
    return (
      <>
        <div className="flex items-start justify-between gap-2 border-b border-slate-200 dark:border-slate-800 pb-2">
          <div className="min-w-0">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-sky-600 dark:text-sky-400 truncate">
              #{stock.rank} · {stock.sector}
            </div>
            <div className="font-bold text-slate-900 dark:text-slate-100 text-sm leading-snug truncate">
              {stock.display_symbol} — {stock.name}
            </div>
            {stock.sub_industry && (
              <div className="text-[10px] text-slate-500 truncate">{stock.sub_industry}</div>
            )}
          </div>
          <span
            style={{ backgroundColor: divergingColor(score, 0.95) }}
            className="rounded px-1.5 py-0.5 font-mono font-bold text-white shrink-0"
          >
            {formatSignedPct(stock.period_return_pct)}
          </span>
        </div>

        <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-[11px] text-slate-600 dark:text-slate-400">
          <div className="flex justify-between">
            <span>Net Flow %</span>
            <strong
              className={`font-mono ${
                stock.net_flow_pct >= 0
                  ? "text-emerald-600 dark:text-emerald-400"
                  : "text-rose-600 dark:text-rose-400"
              }`}
            >
              {formatSignedPct(stock.net_flow_pct)}
            </strong>
          </div>
          <div className="flex justify-between">
            <span>Gross Turn %</span>
            <strong className="font-mono text-slate-900 dark:text-slate-200">
              {stock.gross_turnover_pct.toFixed(2)}%
            </strong>
          </div>
          <div className="flex justify-between">
            <span>Net $ Flow</span>
            <strong className="font-mono text-slate-900 dark:text-slate-200">
              {formatCompactUsd(stock.net_dollar_volume, true)}
            </strong>
          </div>
          <div className="flex justify-between">
            <span>Mkt Cap</span>
            <strong className="font-mono text-slate-900 dark:text-slate-200">
              {formatCompactUsd(stock.market_cap)}
            </strong>
          </div>
          <div className="flex justify-between">
            <span>Last Close</span>
            <strong className="font-mono text-slate-900 dark:text-slate-200">
              ${formatPrice(stock.last_close)}
            </strong>
          </div>
          <div className="flex justify-between">
            <span>Up / Down</span>
            <strong className="font-mono text-slate-900 dark:text-slate-200">
              {stock.up_days}G / {stock.down_days}R
            </strong>
          </div>
        </div>

        {stock.has_divergence && (
          <div className="rounded bg-amber-500/15 border border-amber-500/30 px-2 py-1 text-[10px] text-amber-700 dark:text-amber-300">
            ⚡ Flow/price divergence: net volume flow opposes period return
          </div>
        )}
      </>
    );
  };

  return (
    <SquarifiedTreemap
      mode={grouping === "sector" ? "grouped" : "flat"}
      groups={groups}
      flatItems={flatItems}
      height={600}
      heightClassName="h-[480px] sm:h-[600px]"
      minValue={1e-4}
      tooltipWidth={330}
      tooltipHeight={225}
      getTileKey={(s) => s.symbol}
      getTileBackground={tileColor}
      isTileFocused={(s) => focusedSymbols.includes(s.symbol)}
      onSelectTile={onSelectStock}
      onSelectGroup={onSelectSector}
      renderTileContent={renderTileContent}
      renderTooltip={renderTooltip}
      renderGroupHeaderRight={(sectorKey, width) => {
        const info = sectorMap.get(sectorKey);
        if (!info || width < 105) return null;
        if (width < 175) {
          return info.etf_symbol ? (
            <span className="rounded bg-sky-500/10 px-1 py-0.2 font-mono text-[9.5px] font-semibold text-sky-700 dark:text-sky-300 shrink-0">
              {info.etf_symbol}
            </span>
          ) : null;
        }
        return (
          <span className="flex items-center gap-1.5 text-[10px] font-mono font-normal text-slate-500 dark:text-slate-400 shrink-0">
            {info.etf_symbol && (
              <span className="rounded bg-sky-500/10 px-1 py-0.2 text-[9.5px] font-semibold text-sky-700 dark:text-sky-300">
                {info.etf_symbol}
              </span>
            )}
            <span>
              {info.avg_return_pct >= 0 ? "+" : ""}
              {info.avg_return_pct.toFixed(1)}% · {info.stock_count}
            </span>
          </span>
        );
      }}
    />
  );
}
