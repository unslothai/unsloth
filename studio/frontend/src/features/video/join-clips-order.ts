// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const PREFIX = "video:";

export const asClipIds = (items: readonly { id: string; createdAt: number }[]): string[] =>
  items
    .filter(({ id }) => id.startsWith(PREFIX))
    .sort((a, b) => a.createdAt - b.createdAt)
    .map(({ id }) => id.slice(PREFIX.length));

export function movedAfter(ids: readonly string[], id: string, afterId: string | null): string[] {
  const rest = ids.filter((other) => other !== id);
  rest.splice(afterId === null ? 0 : rest.indexOf(afterId) + 1, 0, id);
  return rest;
}

/** A joined clip keeps its title and size in the file. A clip that was made has steps too. */
export const isJoinedClip = (settings: { prompt?: string | null; steps?: number | null }): boolean =>
  settings.steps == null && /^Joined from \d+ clips$/.test(settings.prompt ?? "");
