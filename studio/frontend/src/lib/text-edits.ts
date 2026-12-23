// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** `[start, end)` of the source became `length` characters. Ascending, never overlapping. */
export type TextEdit = readonly [start: number, end: number, length: number];

/** Where ascending `spans` of the rewritten text came from. A bound inside an edit takes all of it. */
export function spansBeforeEdits(
  spans: ReadonlyArray<readonly [number, number]>,
  edits: readonly TextEdit[],
): Array<[number, number]> {
  let next = 0;
  let shift = 0;
  const skipEditsBefore = (offset: number) => {
    while (next < edits.length) {
      const [start, end, length] = edits[next];
      if (start + shift + length > offset) break;
      shift += length - (end - start);
      next += 1;
    }
  };
  return spans.map(([from, to]) => {
    skipEditsBefore(from);
    const first = edits[next];
    const start =
      first && first[0] + shift <= from ? first[0] : from - shift;
    skipEditsBefore(to - 1);
    const last = edits[next];
    const end =
      last && last[0] + shift < to ? last[1] : to - shift;
    return [start, end];
  });
}
