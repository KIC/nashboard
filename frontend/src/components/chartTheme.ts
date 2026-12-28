import { ColorType, CrosshairMode, LineStyle } from "lightweight-charts";

export function getBaseChartThemeOptions(isDark: boolean, gridDarkOpacity = 0.7) {
  const borderColor = isDark ? "#1e293b" : "#e2e8f0";
  const gridColor = isDark
    ? `rgba(30, 41, 59, ${gridDarkOpacity})`
    : "rgba(226, 232, 240, 0.9)";
  const lineColor = isDark ? "rgba(148, 163, 184, 0.75)" : "rgba(100, 116, 139, 0.7)";
  const crosshairLine = {
    visible: true,
    color: lineColor,
    width: 1 as const,
    style: LineStyle.Dashed,
    labelVisible: true,
    labelBackgroundColor: "#0284c7",
  };
  return {
    layout: {
      background: { type: ColorType.Solid, color: isDark ? "#0f1420" : "#ffffff" },
      textColor: isDark ? "#94a3b8" : "#475569",
      fontFamily: "Inter, ui-sans-serif, system-ui, sans-serif",
    },
    grid: {
      vertLines: { color: gridColor },
      horzLines: { color: gridColor },
    },
    crosshair: {
      mode: CrosshairMode.Normal,
      vertLine: crosshairLine,
      horzLine: crosshairLine,
    },
    rightPriceScale: { borderColor },
    timeScale: { borderColor },
  };
}
