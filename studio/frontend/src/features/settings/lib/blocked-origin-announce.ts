// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type RefusedOrigin = { origin: string; lastSeen: number };

// An older refusal is not what the person just tried; it stays listed in Settings.
export const FRESH_SECONDS = 15 * 60;
// A page that keeps retrying is one incident; only a pause this long makes its next refusal a new one.
export const INCIDENT_GAP_SECONDS = 5 * 60;

/** The refused origin to prompt about now, or null. `announced` maps origin to the newest sighting we have seen. */
export function originToAnnounce(
  refused: RefusedOrigin[],
  announced: ReadonlyMap<string, number>,
  now: number,
): RefusedOrigin | null {
  return (
    refused.find(
      (item) =>
        now - item.lastSeen < FRESH_SECONDS &&
        item.lastSeen -
          (announced.get(item.origin) ?? Number.NEGATIVE_INFINITY) >
          INCIDENT_GAP_SECONDS,
    ) ?? null
  );
}
