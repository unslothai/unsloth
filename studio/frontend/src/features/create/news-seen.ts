// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { browserAccountKey } from "@/lib/account-transition";

export type NewsKind = "images" | "video" | "audio";

const KINDS: readonly NewsKind[] = ["images", "video", "audio"];
const SEEN_PREFIX = "unsloth_create_news_seen:";
/** Goes up with the cards, so who saw the last ones sees the new ones once. */
const EDITION = "@2";

export const newsOrder = (first: NewsKind): NewsKind[] => [
  first,
  ...KINDS.filter((kind) => kind !== first),
];

/** Without storage every card counts as seen, or it would open on every visit. */
export function readNewsSeen(): readonly NewsKind[] {
  try {
    const seen = localStorage.getItem(SEEN_PREFIX + browserAccountKey());
    return KINDS.filter((kind) => seen?.split(",").includes(kind + EDITION));
  } catch {
    return KINDS;
  }
}

export function markNewsSeen(...kinds: NewsKind[]): void {
  try {
    localStorage.setItem(
      SEEN_PREFIX + browserAccountKey(),
      [...new Set([...readNewsSeen(), ...kinds])]
        .map((kind) => kind + EDITION)
        .join(),
    );
  } catch {
    // storage unavailable
  }
}

export const skipNews = () => markNewsSeen(...KINDS);
