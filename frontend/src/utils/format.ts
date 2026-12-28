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

/** Format large USD dollar amounts compactly (e.g. $3.42T, -$185.2B, $412.5M). */
export function formatCompactUsd(value: number, signed = false): string {
  const abs = Math.abs(value);
  const sign = value < 0 ? "-" : signed && value > 0 ? "+" : "";
  if (abs >= 1e12) return `${sign}$${(abs / 1e12).toFixed(2)}T`;
  if (abs >= 1e9) return `${sign}$${(abs / 1e9).toFixed(2)}B`;
  if (abs >= 1e6) return `${sign}$${(abs / 1e6).toFixed(1)}M`;
  if (abs >= 1e3) return `${sign}$${(abs / 1e3).toFixed(0)}K`;
  return `${sign}$${abs.toFixed(0)}`;
}

/** Format a number with an explicit `+` prefix for non-negative values. */
export function formatSigned(value: number, digits = 2, suffix = ""): string {
  return `${value >= 0 ? "+" : ""}${value.toFixed(digits)}${suffix}`;
}

/** Format a percentage with an explicit `+` prefix for non-negative values. */
export function formatSignedPct(value: number, digits = 2): string {
  return formatSigned(value, digits, "%");
}
