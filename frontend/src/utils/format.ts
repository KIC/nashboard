/** Choose decimal precision appropriate for the magnitude of an index or ratio price. */
export function getPricePrecision(referencePrice: number | null | undefined): number {
  if (referencePrice === null || referencePrice === undefined || !Number.isFinite(referencePrice)) {
    return 2;
  }
  const abs = Math.abs(referencePrice);
  if (abs === 0) return 2;
  if (abs < 0.1) return 5;
  if (abs < 2) return 4;
  if (abs < 20) return 3;
  return 2;
}

/** Compute adaptive price precision from the median close of a bar series. */
export function getBarsPricePrecision(bars: Array<{ close: number }>): number {
  if (bars.length === 0) return 2;
  const sortedCloses = bars.map((b) => b.close).sort((a, b) => a - b);
  return getPricePrecision(sortedCloses[Math.floor(sortedCloses.length / 2)]);
}

/** Format a numeric price or ratio value with adaptive decimal precision. */
export function formatPrice(value: number, precision?: number): string {
  const p = precision ?? getPricePrecision(value);
  return value.toLocaleString(undefined, {
    minimumFractionDigits: p,
    maximumFractionDigits: p,
  });
}
