// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const LOG_GROUP_SIZE = 100;

export interface LogGroup<T> {
  key: number;
  start: number;
  entries: T[];
}

/** Fixed absolute blocks: a trim touches only the first, an append only the last. */
export function groupLogLines<T>(
  lines: readonly T[],
  base: number,
  size: number = LOG_GROUP_SIZE,
): LogGroup<T>[] {
  const groups: LogGroup<T>[] = [];
  let i = 0;
  while (i < lines.length) {
    const start = base + i;
    const end = Math.min(lines.length, i + size - (start % size));
    groups.push({
      key: Math.floor(start / size),
      start,
      entries: lines.slice(i, end),
    });
    i = end;
  }
  return groups;
}

/** Number of the first line of a capped log: a line keeps its number when older ones are cut. */
export function createLogBase(): (lines: readonly string[]) => number {
  let seen: readonly string[] = [];
  let base = 0;
  return (lines) => {
    let cut = 0;
    while (
      cut < seen.length &&
      !(
        seen.length - cut <= lines.length &&
        lines[0] === seen[cut] &&
        seen.every((line, i) => i < cut || line === lines[i - cut])
      )
    ) {
      cut += 1;
    }
    base = cut < seen.length ? base + cut : 0;
    seen = lines;
    return base;
  };
}
