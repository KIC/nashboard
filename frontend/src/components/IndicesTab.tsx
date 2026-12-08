import { useCallback, useEffect, useState, type ReactNode } from "react";
import { CandlestickChart, Loader2, Scale } from "lucide-react";
import { api, type HistoryQueryParams } from "../api/client";
import type { IndexQuote, RatioQuote } from "../types";
import { formatPrice } from "../utils/format";
import CandlestickIchimokuPanel from "./CandlestickIchimokuPanel";
import { LoadingSpinner } from "./LoadingState";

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
        {loading && (
          <Loader2 className="h-3.5 w-3.5 animate-spin text-slate-400 dark:text-slate-500" />
        )}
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
        <span className="text-xs font-semibold text-slate-900 dark:text-slate-100 truncate">
          {name}
        </span>
        {lastClose !== null && (
          <span className="font-mono text-xs text-slate-800 dark:text-slate-200">
            {formatClose(lastClose)}
          </span>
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

const REGIONS: Array<"Americas" | "Europe" | "Asia-Pacific"> = [
  "Americas",
  "Europe",
  "Asia-Pacific",
];

export default function IndicesTab() {
  const [quotes, setQuotes] = useState<IndexQuote[]>([]);
  const [ratios, setRatios] = useState<RatioQuote[]>([]);
  const [selection, setSelection] = useState<ChartSelection>({
    kind: "index",
    symbol: "^GSPC",
  });
  const [loadingQuotes, setLoadingQuotes] = useState<boolean>(true);
  const [loadingRatios, setLoadingRatios] = useState<boolean>(true);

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

  const selectionKey =
    selection.kind === "index" ? `index:${selection.symbol}` : `ratio:${selection.id}`;

  const fetchHistory = useCallback(
    (params: HistoryQueryParams) =>
      selection.kind === "index"
        ? api.getIndexHistory({ ...params, symbol: selection.symbol })
        : api.getRatioHistory({ ...params, ratioId: selection.id }),
    [selection]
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
          {loadingQuotes && quotes.length === 0 ? (
            <LoadingSpinner size="sm" label="Loading world indices..." className="py-10" />
          ) : (
            REGIONS.map((reg) => {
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
            })
          )}
        </WatchlistBox>

        {/* Ratios Box */}
        <WatchlistBox
          icon={<Scale className="h-4 w-4 text-sky-600 dark:text-sky-400" />}
          title="Ratios"
          loading={loadingRatios}
          maxHeightClass="max-h-[360px]"
          bodyClassName="space-y-1"
        >
          {loadingRatios && ratios.length === 0 ? (
            <LoadingSpinner size="sm" label="Loading ratios..." className="py-8" />
          ) : !loadingRatios && ratios.length === 0 ? (
            <div className="rounded-lg border border-dashed border-slate-300 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19]/60 px-3 py-3 text-xs text-slate-600 dark:text-slate-400">
              No ratios configured. Add entries under{" "}
              <span className="font-mono text-slate-800 dark:text-slate-300">ratios:</span> in{" "}
              <span className="font-mono text-slate-800 dark:text-slate-300">
                config/ratios.yaml
              </span>
              .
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
      <div className="xl:col-span-9">
        <CandlestickIchimokuPanel
          selectionKey={selectionKey}
          fetchHistory={fetchHistory}
        />
      </div>
    </div>
  );
}
