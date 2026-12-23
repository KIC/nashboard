import {
  customSeriesDefaultOptions,
  type CustomData,
  type CustomSeriesOptions,
  type CustomSeriesPricePlotValues,
  type CustomSeriesWhitespaceData,
  type ICustomSeriesPaneRenderer,
  type ICustomSeriesPaneView,
  type PaneRendererCustomData,
  type PriceToCoordinateConverter,
  type Time,
} from "lightweight-charts";

type CanvasRenderingTarget2D = Parameters<ICustomSeriesPaneRenderer["draw"]>[0];

export interface KalmanConeData extends CustomData<Time> {
  median: number;
  upper1s: number;
  lower1s: number;
  upper2s: number;
  lower2s: number;
}

export interface KalmanConeOptions extends CustomSeriesOptions {
  outerFillColor: string;
  innerFillColor: string;
  outerStrokeColor: string;
  innerStrokeColor: string;
}

class KalmanConeRenderer implements ICustomSeriesPaneRenderer {
  private _data: PaneRendererCustomData<Time, KalmanConeData> | null = null;
  private _options: KalmanConeOptions | null = null;

  update(
    data: PaneRendererCustomData<Time, KalmanConeData>,
    options: KalmanConeOptions
  ): void {
    this._data = data;
    this._options = options;
  }

  draw(target: CanvasRenderingTarget2D, priceConverter: PriceToCoordinateConverter): void {
    if (!this._data || !this._options || !this._data.visibleRange) return;
    const bars = this._data.bars;
    if (bars.length < 2) return;

    const from = Math.max(0, this._data.visibleRange.from - 1);
    const to = Math.min(bars.length - 1, this._data.visibleRange.to + 1);
    if (to <= from) return;

    const { outerFillColor, innerFillColor, outerStrokeColor, innerStrokeColor } = this._options;

    target.useBitmapCoordinateSpace((scope) => {
      const ctx = scope.context;
      const hRatio = scope.horizontalPixelRatio;
      const vRatio = scope.verticalPixelRatio;

      const pts: Array<{
        x: number;
        u2: number;
        l2: number;
        u1: number;
        l1: number;
      }> = [];

      for (let i = from; i <= to; i++) {
        const b = bars[i];
        const d = b.originalData;
        if (
          d.upper2s === undefined ||
          d.lower2s === undefined ||
          d.upper1s === undefined ||
          d.lower1s === undefined
        ) {
          continue;
        }
        const yu2 = priceConverter(d.upper2s);
        const yl2 = priceConverter(d.lower2s);
        const yu1 = priceConverter(d.upper1s);
        const yl1 = priceConverter(d.lower1s);
        if (yu2 === null || yl2 === null || yu1 === null || yl1 === null) continue;
        pts.push({
          x: b.x * hRatio,
          u2: yu2 * vRatio,
          l2: yl2 * vRatio,
          u1: yu1 * vRatio,
          l1: yl1 * vRatio,
        });
      }

      if (pts.length < 2) return;

      const fillBand = (
        getUpper: (p: (typeof pts)[number]) => number,
        getLower: (p: (typeof pts)[number]) => number,
        fill: string
      ) => {
        ctx.fillStyle = fill;
        ctx.beginPath();
        ctx.moveTo(pts[0].x, getUpper(pts[0]));
        for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, getUpper(pts[i]));
        for (let i = pts.length - 1; i >= 0; i--) ctx.lineTo(pts[i].x, getLower(pts[i]));
        ctx.closePath();
        ctx.fill();
      };

      const strokeEdge = (
        getter: (p: (typeof pts)[number]) => number,
        color: string,
        dash: number[]
      ) => {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = Math.max(1, hRatio);
        ctx.setLineDash(dash.map((v) => v * hRatio));
        ctx.beginPath();
        ctx.moveTo(pts[0].x, getter(pts[0]));
        for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, getter(pts[i]));
        ctx.stroke();
        ctx.restore();
      };

      fillBand((p) => p.u2, (p) => p.l2, outerFillColor);
      fillBand((p) => p.u1, (p) => p.l1, innerFillColor);

      strokeEdge((p) => p.u2, outerStrokeColor, [2, 3]);
      strokeEdge((p) => p.l2, outerStrokeColor, [2, 3]);
      strokeEdge((p) => p.u1, innerStrokeColor, []);
      strokeEdge((p) => p.l1, innerStrokeColor, []);
    });
  }
}

export class KalmanConeSeries
  implements ICustomSeriesPaneView<Time, KalmanConeData, KalmanConeOptions>
{
  private _renderer = new KalmanConeRenderer();

  priceValueBuilder(plotRow: KalmanConeData): CustomSeriesPricePlotValues {
    // Anchor autoscale to +/-1 sigma so candles stay readable on high-volatility stocks
    return [plotRow.lower1s, plotRow.upper1s, plotRow.median];
  }

  isWhitespace(
    data: KalmanConeData | CustomSeriesWhitespaceData<Time>
  ): data is CustomSeriesWhitespaceData<Time> {
    const candidate = data as Partial<KalmanConeData>;
    return candidate.upper1s === undefined || candidate.lower1s === undefined;
  }

  renderer(): ICustomSeriesPaneRenderer {
    return this._renderer;
  }

  update(
    data: PaneRendererCustomData<Time, KalmanConeData>,
    seriesOptions: KalmanConeOptions
  ): void {
    this._renderer.update(data, seriesOptions);
  }

  defaultOptions(): KalmanConeOptions {
    return {
      ...customSeriesDefaultOptions,
      outerFillColor: "rgba(56, 189, 248, 0.10)",
      innerFillColor: "rgba(56, 189, 248, 0.22)",
      outerStrokeColor: "rgba(56, 189, 248, 0.42)",
      innerStrokeColor: "rgba(56, 189, 248, 0.60)",
    };
  }
}
