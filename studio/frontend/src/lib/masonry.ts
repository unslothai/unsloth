// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const MIN_RATIO = 0.5;
const MAX_RATIO = 2.6;

/** Width over height, kept from the extremes that would fill a column or vanish in it. */
export const tileRatio = (ratio: number) =>
  Math.min(MAX_RATIO, Math.max(MIN_RATIO, ratio || 1));

/** Each tile goes under the shortest column so far, the leftmost of equals. */
export function intoColumns(
  heights: readonly number[],
  count: number,
  gap: number,
): { column: number; top: number }[] {
  const ends = Array<number>(count).fill(0);
  return heights.map((height) => {
    const shortest = Math.min(...ends);
    // A hair's difference would send the next tile out of order.
    const column = ends.findIndex((end) => end - shortest < 1);
    const top = ends[column];
    ends[column] = top + height + gap;
    return { column, top };
  });
}
