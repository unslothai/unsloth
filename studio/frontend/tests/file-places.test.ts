// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

const saved = new Map<string, string>();
(globalThis as { localStorage?: unknown }).localStorage = {
  getItem: (key: string) => saved.get(key) ?? null,
  setItem: (key: string, value: string) => void saved.set(key, value),
};
register("./helpers/browser-store-resolver.mjs", import.meta.url);
const { filePlace, keepFilePlace } = await import("../src/features/browser/file-places.ts");
const { longAttachmentTokens, noteAttachmentLength } = await import("../src/features/chat/attachment-length.ts");

test("the newest places are kept, naming no file and storing nothing of a temporary chat", () => {
  keepFilePlace("temporary", { share: 0.4 }, false);
  assert.deepEqual(filePlace("temporary"), { share: 0.4 });
  assert.equal(saved.size, 0);
  for (let share = 0; share < 250; share++) keepFilePlace(`secret ${share}`, { share }, true);
  assert.deepEqual(filePlace("secret 249"), { share: 249 });
  assert.equal(filePlace("secret 0"), undefined);
  assert.doesNotMatch([...saved.values()].join(), /secret/);
});

test("a file is called long past what the model reads, or past a size that is long for any", () => {
  const file = new File(["x"], "a.txt");
  assert.equal(longAttachmentTokens(file, 8192), null);
  for (const [chars, limit, tokens] of [[40_000, 8192, 10_000], [40_000, null, null], [800_000, null, 200_000]] as const) {
    noteAttachmentLength(file, "x".repeat(chars));
    assert.equal(longAttachmentTokens(file, limit), tokens);
  }
});
