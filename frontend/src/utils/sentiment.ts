import type { HeatmapCell } from "../types";

/** Smoothly interpolate sentiment in [-1, 1] from Red -> Neutral Slate -> Green. */
export function sentimentColor(val: number, alpha = 0.9): string {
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

export function cellBackground(cell: HeatmapCell): string {
  if (cell.has_disagreement) {
    return `linear-gradient(90deg, ${sentimentColor(cell.min_sentiment, 0.94)} 0%, ${sentimentColor(
      cell.mean_sentiment,
      0.88
    )} 50%, ${sentimentColor(cell.max_sentiment, 0.94)} 100%)`;
  }
  return sentimentColor(cell.mean_sentiment, 0.9);
}
