// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Hands back the last list while its items are the same ones: a chat is read again on every streamed token. */
export function stableList<T>(): (next: readonly T[]) => readonly T[] {
  let last: readonly T[] = [];
  return (next) => {
    if (
      next.length !== last.length ||
      next.some((item, index) => item !== last[index])
    )
      last = next;
    return last;
  };
}
