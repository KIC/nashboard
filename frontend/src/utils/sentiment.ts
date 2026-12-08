import type { HeatmapCell } from "../types";

export const STREAM_PALETTE_DARK = [
  "#38bdf8",
  "#34d399",
  "#f472b6",
  "#facc15",
  "#a78bfa",
  "#fb923c",
  "#2dd4bf",
  "#f87171",
  "#818cf8",
  "#4ade80",
  "#fb7185",
  "#fde047",
  "#c084fc",
  "#fdba74",
  "#22d3ee",
  "#a3e635",
];

export const STREAM_PALETTE_LIGHT = [
  "#0284c7",
  "#059669",
  "#db2777",
  "#d97706",
  "#7c3aed",
  "#ea580c",
  "#0d9488",
  "#dc2626",
  "#4f46e5",
  "#16a34a",
  "#e11d48",
  "#ca8a04",
  "#9333ea",
  "#c2410c",
  "#0891b2",
  "#65a30d",
];

/** Smoothly interpolate a signed score in [-1, 1] from Red -> Neutral Slate -> Green. */
export function divergingColor(val: number, alpha = 0.9): string {
  const s = Math.max(-1, Math.min(1, val));
  if (s >= 0) {
    // Neutral (51, 65, 85) -> Finviz Emerald (22, 163, 74)
    const r = Math.round(51 + (22 - 51) * s);
    const g = Math.round(65 + (163 - 65) * s);
    const b = Math.round(85 + (74 - 85) * s);
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }
  // Neutral (51, 65, 85) -> Finviz Crimson (220, 38, 38)
  const t = -s;
  const r = Math.round(51 + (220 - 51) * t);
  const g = Math.round(65 + (38 - 65) * t);
  const b = Math.round(85 + (38 - 85) * t);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

export const sentimentColor = divergingColor;

/** Map a signed percentage price move onto [-1, 1] with a mild contrast curve for Finviz intensity. */
export function returnToColorScore(returnPct: number, saturationPct: number): number {
  const denom = Math.max(0.1, saturationPct);
  const raw = Math.max(-1, Math.min(1, returnPct / denom));
  if (raw === 0) return 0;
  return Math.sign(raw) * Math.pow(Math.abs(raw), 0.82);
}

export function cellBackground(cell: HeatmapCell): string {
  if (cell.has_disagreement) {
    return `linear-gradient(90deg, ${divergingColor(cell.min_sentiment, 0.94)} 0%, ${divergingColor(
      cell.mean_sentiment,
      0.88
    )} 50%, ${divergingColor(cell.max_sentiment, 0.94)} 100%)`;
  }
  return divergingColor(cell.mean_sentiment, 0.9);
}
