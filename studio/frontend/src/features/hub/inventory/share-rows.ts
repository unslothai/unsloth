// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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

/** `next`, reusing each equal row of `prev` and `prev` itself when none changed, so an unchanged refresh re-renders nothing. */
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
