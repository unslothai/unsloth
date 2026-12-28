// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { ACCOUNT_KEYED_PREFIXES } from "../src/lib/account-transition.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Seen = typeof import("../src/features/create/news-seen.ts");

test("what's new starts with the page's own card, once per account", () => {
  const stored = new Map<string, string>();
  let account = "ann";
  const before = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  const storage = {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => void stored.set(key, value),
  };
  Object.defineProperty(globalThis, "localStorage", { configurable: true, value: storage });
  try {
    const { newsOrder, markNewsSeen, readNewsSeen, skipNews } = loadWithStubs<Seen>(
      new URL("../src/features/create/news-seen.ts", import.meta.url),
      { react: { useSyncExternalStore: () => false }, "@/lib/account-transition": { browserAccountKey: () => account } },
    );
    assert.deepEqual(newsOrder("images"), ["images", "audio", "video"]);
    assert.deepEqual(newsOrder("video"), ["video", "images", "audio"]);
    markNewsSeen("audio");
    markNewsSeen("images");
    markNewsSeen("audio");
    assert.deepEqual(readNewsSeen(), ["images", "audio"]);
    account = "cleo";
    stored.set("unsloth_create_news_seen:cleo", "images,video,audio");
    assert.deepEqual(readNewsSeen(), [], "the cards before these do not count");
    account = "bob";
    assert.deepEqual(readNewsSeen(), []);
    for (const key of stored.keys())
      assert.ok(ACCOUNT_KEYED_PREFIXES.some((prefix) => key.startsWith(prefix)), key);
    skipNews();
    assert.deepEqual(readNewsSeen(), ["images", "audio", "video"]);
    storage.getItem = () => {
      throw new Error("blocked");
    };
    assert.deepEqual(readNewsSeen(), ["images", "audio", "video"]);
  } finally {
    if (before) Object.defineProperty(globalThis, "localStorage", before);
    else Reflect.deleteProperty(globalThis, "localStorage");
  }
});
