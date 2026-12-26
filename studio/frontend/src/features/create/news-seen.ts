// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { browserAccountKey } from "@/lib/account-transition";

export type NewsKind = "images" | "video" | "audio";

const KINDS: readonly NewsKind[] = ["images", "video", "audio"];
const SEEN_PREFIX = "unsloth_create_news_seen:";

export const newsOrder = (first: NewsKind): NewsKind[] => [
  first,
  ...KINDS.filter((kind) => kind !== first),
];

/** Without storage every card counts as seen, or it would open on every visit. */
export function readNewsSeen(): readonly NewsKind[] {
  try {
    const seen = localStorage.getItem(SEEN_PREFIX + browserAccountKey());
    return KINDS.filter((kind) => seen?.split(",").includes(kind));
  } catch {
    return KINDS;
  }
}

export function markNewsSeen(...kinds: NewsKind[]): void {
  try {
    localStorage.setItem(
      SEEN_PREFIX + browserAccountKey(),
      [...new Set([...readNewsSeen(), ...kinds])].join(),
    );
  } catch {
    // storage unavailable
  }
}

/** Someone new has no older pages to compare with. */
export const skipNews = () => markNewsSeen(...KINDS);
