// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { isTauri } from "@/lib/api-base";
import { useBrowserPrefsStore } from "./prefs-store";

/** Packed host keys (utils/browser_blocklists.py), read by the page frame alone. */
type PackedList = { all: string; elsewhere: string; allowed: string };
type Blocklists = { version: string; ads?: PackedList; harmful?: PackedList };
type PageRules = { version: string; rules: unknown[] };

/** What a page's frame refuses. */
export type PageBlock = { lists: { ads?: PackedList; harmful?: PackedList }; rules: unknown[] };

let held: Blocklists | null = null;
let loading: Promise<void> | null = null;

function load(): Promise<void> {
  loading ??= authFetch("/api/browser/blocklists")
    .then(async (response) => {
      const lists = response.ok ? ((await response.json()) as Blocklists) : null;
      if (lists?.version) held = lists;
    })
    .catch(() => undefined)
    .finally(() => {
      loading = null;
    });
  return loading;
}

/** The desktop app's own views have the lists; a page shown in a web browser gets them from here. */
export function prepareBlocklists(): void {
  const { blockAds, blockHarmful } = useBrowserPrefsStore.getState();
  if (!isTauri && !held && (blockAds || blockHarmful)) void load();
}

export async function pageBlock(
  page: PageRules | null | undefined,
  { blockAds, blockHarmful }: { blockAds: boolean; blockHarmful: boolean },
): Promise<PageBlock | null> {
  if (!page) return null;
  if (held?.version !== page.version) await load();
  if (!held) return null;
  return { lists: { ads: blockAds ? held.ads : undefined, harmful: blockHarmful ? held.harmful : undefined }, rules: page.rules };
}
