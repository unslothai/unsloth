// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type RefusedOrigin = { origin: string; since: number; lastSeen: number };

export const FRESH_SECONDS = 15 * 60;

export function originToAnnounce(
  refused: RefusedOrigin[],
  announced: ReadonlyMap<string, number>,
  now: number,
): RefusedOrigin | null {
  return (
    refused.find(
      (item) =>
        now - item.lastSeen < FRESH_SECONDS &&
        announced.get(item.origin) !== item.since,
    ) ?? null
  );
}
