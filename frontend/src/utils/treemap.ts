export interface TreemapInput<T> {
  value: number;
  data: T;
}

export interface TreemapRect<T> {
  x: number;
  y: number;
  w: number;
  h: number;
  data: T;
}

export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

interface NormItem<T> {
  area: number;
  data: T;
}

function worstAspectRatio<T>(row: NormItem<T>[], shortSide: number): number {
  if (row.length === 0 || shortSide <= 0) return Infinity;
  let sum = 0;
  let minA = Infinity;
  let maxA = 0;
  for (const item of row) {
    sum += item.area;
    if (item.area < minA) minA = item.area;
    if (item.area > maxA) maxA = item.area;
  }
  const s2 = sum * sum;
  const w2 = shortSide * shortSide;
  return Math.max((w2 * maxA) / s2, s2 / (w2 * minA));
}

function layoutRow<T>(
  row: NormItem<T>[],
  box: Box,
  horizontal: boolean
): { rects: TreemapRect<T>[]; remaining: Box } {
  const sum = row.reduce((acc, item) => acc + item.area, 0);
  const rects: TreemapRect<T>[] = [];

  if (horizontal) {
    // Row spans the height on the left edge
    const rowWidth = box.h > 0 ? sum / box.h : 0;
    let curY = box.y;
    for (const item of row) {
      const itemHeight = rowWidth > 0 ? item.area / rowWidth : 0;
      rects.push({
        x: box.x,
        y: curY,
        w: rowWidth,
        h: itemHeight,
        data: item.data,
      });
      curY += itemHeight;
    }
    return {
      rects,
      remaining: {
        x: box.x + rowWidth,
        y: box.y,
        w: Math.max(0, box.w - rowWidth),
        h: box.h,
      },
    };
  }

  // Row spans the width along the top edge
  const rowHeight = box.w > 0 ? sum / box.w : 0;
  let curX = box.x;
  for (const item of row) {
    const itemWidth = rowHeight > 0 ? item.area / rowHeight : 0;
    rects.push({
      x: curX,
      y: box.y,
      w: itemWidth,
      h: rowHeight,
      data: item.data,
    });
    curX += itemWidth;
  }
  return {
    rects,
    remaining: {
      x: box.x,
      y: box.y + rowHeight,
      w: box.w,
      h: Math.max(0, box.h - rowHeight),
    },
  };
}

/** Standard Bruls-Huizing-van Wijk squarified treemap layout. */
export function squarify<T>(
  items: TreemapInput<T>[],
  bounds: Box,
  minValue = 0.5
): TreemapRect<T>[] {
  if (items.length === 0 || bounds.w <= 0 || bounds.h <= 0) return [];

  const floor = Math.max(1e-9, minValue);
  const clamped = items
    .map((item) => ({ value: Math.max(floor, item.value), data: item.data }))
    .sort((a, b) => b.value - a.value);

  const totalValue = clamped.reduce((acc, item) => acc + item.value, 0);
  if (totalValue <= 0) return [];

  const totalArea = bounds.w * bounds.h;
  const normalized: NormItem<T>[] = clamped.map((item) => ({
    area: (item.value / totalValue) * totalArea,
    data: item.data,
  }));

  const output: TreemapRect<T>[] = [];
  let box: Box = { ...bounds };
  let currentRow: NormItem<T>[] = [];

  for (const item of normalized) {
    const horizontal = box.w >= box.h;
    const shortSide = Math.min(box.w, box.h);

    if (currentRow.length === 0) {
      currentRow.push(item);
      continue;
    }

    const currentWorst = worstAspectRatio(currentRow, shortSide);
    const nextWorst = worstAspectRatio([...currentRow, item], shortSide);

    if (nextWorst <= currentWorst) {
      currentRow.push(item);
    } else {
      const { rects, remaining } = layoutRow(currentRow, box, horizontal);
      output.push(...rects);
      box = remaining;
      currentRow = [item];
    }
  }

  if (currentRow.length > 0) {
    const { rects } = layoutRow(currentRow, box, box.w >= box.h);
    output.push(...rects);
  }

  return output;
}
