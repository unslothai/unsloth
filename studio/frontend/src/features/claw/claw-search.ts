// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const CLAW_TABS = ["chat", "jobs", "memory", "settings"] as const;
export type ClawTab = (typeof CLAW_TABS)[number];

/** /claw's search: a past conversation or a job run to show, and the open tab ("pane": Hub's
 * search already has a `tab`, and the router merges every route's search type). */
export type ClawSearch = { conversation?: string; pane?: ClawTab };

export function validateClawSearch(search: Record<string, unknown>): ClawSearch {
  const conversation =
    typeof search.conversation === "string" && search.conversation !== ""
      ? search.conversation
      : undefined;
  const pane = CLAW_TABS.includes(search.pane as ClawTab) ? (search.pane as ClawTab) : undefined;
  return {
    ...(conversation ? { conversation } : {}),
    ...(pane && pane !== "chat" ? { pane } : {}),
  };
}
