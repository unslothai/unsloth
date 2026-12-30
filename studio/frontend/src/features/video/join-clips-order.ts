// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const PREFIX = "video:";

/** The saved clips among the items, oldest first: the order in which a story is made. */
export const asClipIds = (items: readonly { id: string; createdAt: number }[]): string[] =>
  items
    .filter(({ id }) => id.startsWith(PREFIX))
    .sort((a, b) => a.createdAt - b.createdAt)
    .map(({ id }) => id.slice(PREFIX.length));

/** A null afterId means the front. */
export function movedAfter(ids: readonly string[], id: string, afterId: string | null): string[] {
  const rest = ids.filter((other) => other !== id);
  rest.splice(afterId === null ? 0 : rest.indexOf(afterId) + 1, 0, id);
  return rest;
}
