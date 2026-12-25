// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Lists are read again after every change, and new objects would redraw every card and row. */
export function keepUnchanged<T extends { id: string }>(next: T[], before: T[]): T[] {
  const known = new Map(before.map((entry) => [entry.id, entry]));
  const kept = next.map((entry) => {
    const was = known.get(entry.id);
    return was && JSON.stringify(was) === JSON.stringify(entry) ? was : entry;
  });
  return kept.length === before.length && kept.every((entry, index) => entry === before[index])
    ? before
    : kept;
}
