// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { intoColumns, tileRatio } from "@/lib/masonry";

export interface WallSpot {
  left: number;
  top: number;
  width: number;
  height: number;
}

const DEFAULT_COLUMNS = 4;
const NARROW = 560;
const WIDE = 1700;

export function columnCount(
  size: number,
  usual: number,
  width: number,
): number {
  const count = (DEFAULT_COLUMNS * usual) / size;
  if (width < NARROW) return Math.max(1, Math.round(count / 2));
  return Math.max(1, Math.round(count * Math.max(1, width / WIDE)));
}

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

export const wallHeight = (spots: readonly WallSpot[]) =>
  spots.reduce((end, { top, height }) => Math.max(end, top + height), 0);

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
