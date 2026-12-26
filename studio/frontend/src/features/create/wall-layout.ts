// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface WallRow {
  /** Index of the row's first tile, and one past its last. */
  from: number;
  to: number;
  top: number;
  height: number;
  widths: number[];
}

const MIN_RATIO = 0.5;
const MAX_RATIO = 2.6;

/** Rows of whole tiles that share a height and fill `width`. A short last row keeps the asked height. */
export function justifiedRows(
  ratios: readonly number[],
  width: number,
  rowHeight: number,
  gap: number,
): WallRow[] {
  const rows: WallRow[] = [];
  if (width <= 0) return rows;
  let from = 0;
  let sum = 0;
  let top = 0;
  const shape = (index: number) =>
    Math.min(MAX_RATIO, Math.max(MIN_RATIO, ratios[index] || 1));
  const push = (to: number, height: number) => {
    const widths = Array.from({ length: to - from }, (_, i) =>
      Math.min(width, shape(from + i) * height),
    );
    rows.push({ from, to, top, height, widths });
    top += height + gap;
    from = to;
    sum = 0;
  };
  for (let i = 0; i < ratios.length; i += 1) {
    sum += shape(i);
    const gaps = gap * (i - from);
    if (sum * rowHeight + gaps >= width) push(i + 1, (width - gaps) / sum);
  }
  if (from < ratios.length) push(ratios.length, rowHeight);
  return rows;
}

/** Rows for a set that never grows: broken where every one of them, the last too, comes nearest the asked height. */
export function balancedRows(
  ratios: readonly number[],
  width: number,
  rowHeight: number,
  gap: number,
): WallRow[] {
  if (width <= 0) return [];
  const heightOf = (from: number, to: number) =>
    (width - gap * (to - from - 1)) /
    ratios.slice(from, to).reduce((sum, ratio) => sum + ratio, 0);
  const best = [{ cost: 0, from: 0 }];
  for (let to = 1; to <= ratios.length; to += 1) {
    best[to] = { cost: Number.POSITIVE_INFINITY, from: 0 };
    for (let from = 0; from < to; from += 1) {
      const off = Math.log(heightOf(from, to) / rowHeight);
      const cost = best[from].cost + off * off;
      if (cost < best[to].cost) best[to] = { cost, from };
    }
  }
  const rows: WallRow[] = [];
  for (let to = ratios.length; to > 0; to = best[to].from) {
    const { from } = best[to];
    const height = heightOf(from, to);
    const widths = ratios.slice(from, to).map((ratio) => ratio * height);
    rows.unshift({ from, to, top: 0, height, widths });
  }
  let top = 0;
  for (const row of rows) {
    row.top = top;
    top += row.height + gap;
  }
  return rows;
}

/** Even cells, for tiles with no shape of their own. */
export function gridRows(
  count: number,
  width: number,
  cellWidth: number,
  height: number,
  gap: number,
): WallRow[] {
  if (width <= 0) return [];
  const columns = Math.max(1, Math.floor((width + gap) / (cellWidth + gap)));
  const cell = (width - gap * (columns - 1)) / columns;
  return Array.from({ length: Math.ceil(count / columns) }, (_, row) => {
    const from = row * columns;
    const to = Math.min(count, from + columns);
    return {
      from,
      to,
      top: row * (height + gap),
      height,
      widths: Array.from({ length: to - from }, () => cell),
    };
  });
}

/** The rows a viewport shows, with one screen of slack either side. */
export function visibleRows(
  rows: readonly WallRow[],
  scrollTop: number,
  viewport: number,
): readonly WallRow[] {
  const min = scrollTop - viewport;
  const max = scrollTop + viewport * 2;
  return rows.filter((row) => row.top + row.height >= min && row.top <= max);
}

/** Tiles grow with a very wide wall, slower than it does, so a big screen shows bigger pictures and more of them. */
export const wideScale = (width: number) =>
  Math.min(1.6, Math.max(1, Math.sqrt(width / 1400)));
