// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { intoColumns, tileRatio } from "@/lib/masonry";

/** Where one tile sits on the wall. */
export interface WallSpot {
  left: number;
  top: number;
  width: number;
  height: number;
}

const DEFAULT_COLUMNS = 4;
const NARROW = 600;

/** Four across until the size is changed, and half of that on a phone. */
export function columnCount(
  size: number,
  usual: number,
  width: number,
): number {
  const count = (DEFAULT_COLUMNS * usual) / size;
  return Math.max(1, Math.round(width < NARROW ? count / 2 : count));
}

/** Equal columns, each tile in its own shape under the shortest one so far. */
export function columnSpots(
  ratios: readonly number[],
  width: number,
  count: number,
  gap: number,
): WallSpot[] {
  if (width <= 0) return [];
  const cell = (width - gap * (count - 1)) / count;
  const heights = ratios.map((ratio) => cell / tileRatio(ratio));
  return intoColumns(heights, count, gap).map(({ column, top }, index) => ({
    left: column * (cell + gap),
    top,
    width: cell,
    height: heights[index],
  }));
}

export function gridSpots(
  count: number,
  width: number,
  cellWidth: number,
  height: number,
  gap: number,
): WallSpot[] {
  if (width <= 0) return [];
  const columns = Math.max(1, Math.floor((width + gap) / (cellWidth + gap)));
  return columnSpots(Array(count).fill(1), width, columns, gap).map(
    (spot, index) => ({
      ...spot,
      top: Math.floor(index / columns) * (height + gap),
      height,
    }),
  );
}

export const wallHeight = (spots: readonly WallSpot[]) =>
  spots.reduce((end, { top, height }) => Math.max(end, top + height), 0);

/** The next tile up or down the column. */
export function spotInColumn(
  spots: readonly WallSpot[],
  index: number,
  delta: 1 | -1,
): number | null {
  const { left } = spots[index];
  for (let at = index + delta; spots[at]; at += delta)
    if (spots[at].left === left) return at;
  return null;
}

/** The tile most level with this one in the next column over. */
export function spotBeside(
  spots: readonly WallSpot[],
  index: number,
  delta: 1 | -1,
): number | null {
  const from = spots[index];
  let best: number | null = null;
  spots.forEach(({ left, top }, at) => {
    const across = (left - from.left) * delta;
    if (across <= 0 || across > from.width * 1.5) return;
    if (
      best === null ||
      Math.abs(top - from.top) < Math.abs(spots[best].top - from.top)
    )
      best = at;
  });
  return best;
}

export const nearView = (
  { top, height }: WallSpot,
  scrollTop: number,
  viewport: number,
) => top + height >= scrollTop - viewport && top <= scrollTop + viewport * 2;

/** The one tile Tab stops at: the last used while it is drawn, else the first in view. */
export function tabStop(
  spots: readonly WallSpot[],
  scrollTop: number,
  viewport: number,
  used: number,
): number {
  const drawn = (spot?: WallSpot) => !!spot && nearView(spot, scrollTop, viewport);
  if (drawn(spots[used])) return used;
  const first = spots.findIndex(({ top }) => top >= scrollTop);
  return first < 0 ? spots.findIndex(drawn) : first;
}

export const wideScale = (width: number) =>
  Math.min(1.6, Math.max(1, Math.sqrt(width / 1400)));
