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

export interface IchimokuCloudData extends CustomData<Time> {
  spanA: number;
  spanB: number;
}

export interface IchimokuCloudOptions extends CustomSeriesOptions {
  bullColor: string;
  bearColor: string;
}

class IchimokuCloudRenderer implements ICustomSeriesPaneRenderer {
  private _data: PaneRendererCustomData<Time, IchimokuCloudData> | null = null;
  private _options: IchimokuCloudOptions | null = null;

  update(
    data: PaneRendererCustomData<Time, IchimokuCloudData>,
    options: IchimokuCloudOptions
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
    const bullColor = this._options.bullColor;
    const bearColor = this._options.bearColor;

    target.useBitmapCoordinateSpace((scope) => {
      const ctx = scope.context;
      const hRatio = scope.horizontalPixelRatio;
      const vRatio = scope.verticalPixelRatio;

      for (let i = from; i < to; i++) {
        const cur = bars[i];
        const next = bars[i + 1];
        const d1 = cur.originalData;
        const d2 = next.originalData;
        if (
          d1.spanA === undefined ||
          d1.spanB === undefined ||
          d2.spanA === undefined ||
          d2.spanB === undefined
        ) {
          continue;
        }

        const x1 = cur.x * hRatio;
        const x2 = next.x * hRatio;
        const y1A = priceConverter(d1.spanA);
        const y1B = priceConverter(d1.spanB);
        const y2A = priceConverter(d2.spanA);
        const y2B = priceConverter(d2.spanB);
        if (y1A === null || y1B === null || y2A === null || y2B === null) {
          continue;
        }

        const py1A = y1A * vRatio;
        const py1B = y1B * vRatio;
        const py2A = y2A * vRatio;
        const py2B = y2B * vRatio;

        const diff1 = d1.spanA - d1.spanB;
        const diff2 = d2.spanA - d2.spanB;

        if ((diff1 >= 0 && diff2 >= 0) || (diff1 <= 0 && diff2 <= 0)) {
          ctx.fillStyle = diff1 + diff2 >= 0 ? bullColor : bearColor;
          ctx.beginPath();
          ctx.moveTo(x1, py1A);
          ctx.lineTo(x2, py2A);
          ctx.lineTo(x2, py2B);
          ctx.lineTo(x1, py1B);
          ctx.closePath();
          ctx.fill();
        } else {
          // Exact linear crossover split between Span A and Span B
          const t = Math.abs(diff1) / (Math.abs(diff1) + Math.abs(diff2));
          const xCross = x1 + (x2 - x1) * t;
          const yCross = py1A + (py2A - py1A) * t;

          ctx.fillStyle = diff1 >= 0 ? bullColor : bearColor;
          ctx.beginPath();
          ctx.moveTo(x1, py1A);
          ctx.lineTo(xCross, yCross);
          ctx.lineTo(x1, py1B);
          ctx.closePath();
          ctx.fill();

          ctx.fillStyle = diff2 >= 0 ? bullColor : bearColor;
          ctx.beginPath();
          ctx.moveTo(xCross, yCross);
          ctx.lineTo(x2, py2A);
          ctx.lineTo(x2, py2B);
          ctx.closePath();
          ctx.fill();
        }
      }
    });
  }
}

export class IchimokuCloudSeries
  implements ICustomSeriesPaneView<Time, IchimokuCloudData, IchimokuCloudOptions>
{
  private _renderer = new IchimokuCloudRenderer();

  priceValueBuilder(plotRow: IchimokuCloudData): CustomSeriesPricePlotValues {
    return [plotRow.spanA, plotRow.spanB, (plotRow.spanA + plotRow.spanB) / 2];
  }

  isWhitespace(
    data: IchimokuCloudData | CustomSeriesWhitespaceData<Time>
  ): data is CustomSeriesWhitespaceData<Time> {
    const candidate = data as Partial<IchimokuCloudData>;
    return candidate.spanA === undefined || candidate.spanB === undefined;
  }

  renderer(): ICustomSeriesPaneRenderer {
    return this._renderer;
  }

  update(
    data: PaneRendererCustomData<Time, IchimokuCloudData>,
    seriesOptions: IchimokuCloudOptions
  ): void {
    this._renderer.update(data, seriesOptions);
  }

  defaultOptions(): IchimokuCloudOptions {
    return {
      ...customSeriesDefaultOptions,
      bullColor: "rgba(38, 166, 154, 0.22)",
      bearColor: "rgba(239, 83, 80, 0.22)",
    };
  }
}
