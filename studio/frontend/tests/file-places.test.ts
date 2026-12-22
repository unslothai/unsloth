// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

const saved = new Map<string, string>();
(globalThis as { localStorage?: unknown }).localStorage = {
  getItem: (key: string) => saved.get(key) ?? null,
  setItem: (key: string, value: string) => void saved.set(key, value),
  removeItem: (key: string) => void saved.delete(key),
};
register("./helpers/browser-store-resolver.mjs", import.meta.url);
const { filePlace, keepFilePlace } = await import("../src/features/browser/file-places.ts");
const { longAttachmentTokens, noteAttachmentLength } = await import("../src/features/chat/attachment-length.ts");

test("a file opens where it was left, and the saved list names no file", () => {
  keepFilePlace("project:p/secret-plan.pdf", { list: { index: 8, into: 0.5 } }, true);
  assert.deepEqual(filePlace("project:p/secret-plan.pdf"), { list: { index: 8, into: 0.5 } });
  assert.doesNotMatch([...saved.values()].join(), /secret/);
  assert.equal(filePlace("project:p/other.pdf"), undefined);
});

test("a temporary chat's file leaves nothing behind", () => {
  const before = [...saved.values()].join();
  keepFilePlace("temporary", { share: 0.4 }, false);
  assert.deepEqual(filePlace("temporary"), { share: 0.4 });
  assert.equal([...saved.values()].join(), before);
});

test("only the newest places are kept", () => {
  for (let at = 0; at < 250; at++) keepFilePlace(`file ${at}`, { share: at }, true);
  assert.equal(filePlace("file 0"), undefined);
  assert.deepEqual(filePlace("file 249"), { share: 249 });
});

test("a file is called long past what the model reads, or past a size that is long for any", () => {
  const file = new File(["x"], "a.txt");
  assert.equal(longAttachmentTokens(file, 8192), null);
  noteAttachmentLength(file, "x".repeat(40_000));
  assert.equal(longAttachmentTokens(file, 8192), 10_000);
  assert.equal(longAttachmentTokens(file, null), null);
  noteAttachmentLength(file, "x".repeat(800_000));
  assert.equal(longAttachmentTokens(file, null), 200_000);
  assert.equal(longAttachmentTokens(file, 1_000_000), 200_000);
});
