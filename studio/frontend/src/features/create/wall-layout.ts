// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface WallRow {
  from: number;
  to: number;
  top: number;
  height: number;
  widths: number[];
}

const MIN_RATIO = 0.5;
const MAX_RATIO = 2.6;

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

/** The tile in the next row that sits most nearly under (or over) this one. */
export function acrossRows(
  rows: readonly WallRow[],
  index: number,
  delta: 1 | -1,
): number | null {
  const at = rows.findIndex(({ from, to }) => index >= from && index < to);
  const next = rows[at + delta];
  if (at < 0 || !next) return null;
  const middle = ({ widths }: WallRow, tile: number) =>
    widths.slice(0, tile).reduce((sum, width) => sum + width, 0) +
    widths[tile] / 2;
  const from = middle(rows[at], index - rows[at].from);
  const off = next.widths.map((_, tile) => Math.abs(middle(next, tile) - from));
  return next.from + off.indexOf(Math.min(...off));
}

export function visibleRows(
  rows: readonly WallRow[],
  scrollTop: number,
  viewport: number,
): readonly WallRow[] {
  const min = scrollTop - viewport;
  const max = scrollTop + viewport * 2;
  return rows.filter((row) => row.top + row.height >= min && row.top <= max);
}

export const wideScale = (width: number) =>
  Math.min(1.6, Math.max(1, Math.sqrt(width / 1400)));
