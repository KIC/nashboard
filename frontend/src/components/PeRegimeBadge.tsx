export type Pe50Regime = "ordered" | "neutral" | "random";

interface PeRegimeBadgeProps {
  regime: Pe50Regime;
  pe50Raw?: number;
  pe50Pct2y?: number;
  pe50Multiplier?: number;
  asOfDate?: string;
  lookbackBars?: number;
  /** When true, appends compact `PE_50` percentile readout and prefixes "PE_50". */
  showDetail?: boolean;
  /** When true, appends `· P<pct>` without the "PE_50" prefix (for tables with a PE_50 column). */
  showPct?: boolean;
}

export default function PeRegimeBadge({
  regime,
  pe50Raw,
  pe50Pct2y,
  pe50Multiplier,
  asOfDate,
  lookbackBars,
  showDetail = false,
  showPct = false,
}: PeRegimeBadgeProps) {
  const styles =
    regime === "ordered"
      ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
      : regime === "random"
        ? "border-rose-500/30 bg-rose-500/10 text-rose-700 dark:text-rose-300"
        : "border-slate-300 dark:border-slate-700 bg-slate-100 dark:bg-slate-800/70 text-slate-600 dark:text-slate-300";

  const baseLabel =
    regime === "ordered"
      ? "Ordered"
      : regime === "random"
        ? "Random"
        : "Neutral";

  const showPercentileInBrackets = (showDetail || showPct) && pe50Pct2y !== undefined;
  const label = showPercentileInBrackets
    ? `${baseLabel} (P${Math.round(pe50Pct2y)})`
    : regime === "ordered"
      ? "Ordered (Low PE)"
      : regime === "random"
        ? "Random (High PE)"
        : "Neutral";

  const tooltipParts: string[] = [
    "Model Portfolio Bandt-Pompe Permutation Entropy (m=3, win=50 daily closes)",
  ];
  if (pe50Raw !== undefined) tooltipParts.push(`PE_50: ${pe50Raw.toFixed(3)}`);
  if (pe50Pct2y !== undefined) tooltipParts.push(`2Y Pct: ${pe50Pct2y.toFixed(1)}%`);
  if (pe50Multiplier !== undefined) tooltipParts.push(`Mult: ${pe50Multiplier.toFixed(2)}×`);
  if (lookbackBars !== undefined) tooltipParts.push(`Rank window: ${lookbackBars}d`);
  if (asOfDate) tooltipParts.push(`As of ${asOfDate}`);

  return (
    <span
      title={tooltipParts.join(" · ")}
      className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium whitespace-nowrap ${styles}`}
    >
      {showDetail && <span className="opacity-75 font-mono">PE_50</span>}
      <span>{label}</span>
    </span>
  );
}
