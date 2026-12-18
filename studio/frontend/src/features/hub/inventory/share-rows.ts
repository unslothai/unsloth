// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Whether two parsed JSON values are equal: the same keys and values, arrays in order. */
export function jsonEqual(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) {
    return true;
  }
  if (
    typeof a !== "object" ||
    typeof b !== "object" ||
    a === null ||
    b === null
  ) {
    return false;
  }
  if (Array.isArray(a) || Array.isArray(b)) {
    if (!(Array.isArray(a) && Array.isArray(b)) || a.length !== b.length) {
      return false;
    }
    for (let i = 0; i < a.length; i++) {
      if (!jsonEqual(a[i], b[i])) {
        return false;
      }
    }
    return true;
  }
  const ka = Object.keys(a);
  if (ka.length !== Object.keys(b).length) {
    return false;
  }
  for (const key of ka) {
    if (
      !(
        Object.hasOwn(b, key) &&
        jsonEqual(
          (a as Record<string, unknown>)[key],
          (b as Record<string, unknown>)[key],
        )
      )
    ) {
      return false;
    }
  }
  return true;
}

/**
 * `next`, reusing each row of `prev` it equals at the same index, and `prev` itself when no row
 * changed. A refresh that finds the inventory as it was then changes no reference that a memo,
 * an effect or a memoized row keys on, so nothing re-renders or re-reads for it.
 */
export function shareRows<Rows extends readonly unknown[]>(
  prev: Rows,
  next: Rows,
): Rows {
  let changed = prev.length !== next.length;
  const shared = next.map((row, i) => {
    if (i < prev.length && jsonEqual(prev[i], row)) {
      return prev[i];
    }
    changed = true;
    return row;
  });
  return changed ? (shared as unknown as Rows) : prev;
}
