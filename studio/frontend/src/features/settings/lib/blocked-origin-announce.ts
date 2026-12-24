// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** `since` is when the server's current run of refusals for this origin began; it only moves after a pause. */
export type RefusedOrigin = { origin: string; since: number; lastSeen: number };

// An older refusal is not what the person just tried; it stays listed in Settings.
export const FRESH_SECONDS = 15 * 60;

/** The refused origin to prompt about now, or null. `announced` maps origin to the `since` already prompted. */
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
