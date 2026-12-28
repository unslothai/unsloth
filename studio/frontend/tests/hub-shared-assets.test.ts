// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import {
  nestSharedAssets,
  splitPinnedWithSharedAssets,
  withListedUserNames,
} from "../src/features/hub/catalog/shared-assets.ts";
import type { InventoryItem } from "../src/features/hub/catalog/inventory-sort.ts";

const GGUF = "unsloth/Qwen-Image-2.1-Turbo-GGUF";

function cached(repoId: string, extra: Record<string, unknown> = {}): InventoryItem {
  return { variant: "cached", row: { kind: "cache", id: repoId, repoId, ...extra } } as unknown as InventoryItem;
}

function ids(items: { row: { repoId: string | null }; nestedUnder?: string }[]) {
  return items.map((i) => `${i.nestedUnder ? "  " : ""}${i.row.repoId}`);
}

test("shared-assets rows sit right under the model that uses them", () => {
  const items = [
    cached("unsloth/Qwen-Image-2.1-Turbo-FP8", { companionPrefetch: true, sharedBy: [GGUF] }),
    cached("unsloth/Qwen3-VL-8B-Instruct-GGUF"),
    cached("unsloth/Qwen-Image-2.1-FP8", { companionPrefetch: true, sharedBy: [GGUF] }),
    cached(GGUF),
    cached("unsloth/gemma-3-270m-it-GGUF"),
  ];
  assert.deepEqual(ids(nestSharedAssets(items)), [
    "unsloth/Qwen3-VL-8B-Instruct-GGUF",
    GGUF,
    "  unsloth/Qwen-Image-2.1-Turbo-FP8",
    "  unsloth/Qwen-Image-2.1-FP8",
    "unsloth/gemma-3-270m-it-GGUF",
  ]);
});

test("a shared-assets row whose model is not listed keeps its place", () => {
  const items = [
    cached("unsloth/Qwen-Image-2.1-Turbo-FP8", { companionPrefetch: true, sharedBy: [GGUF] }),
    cached("unsloth/gemma-3-270m-it-GGUF"),
  ];
  assert.deepEqual(nestSharedAssets(items), items);
});

test("only shared-assets rows nest, never a real model", () => {
  const items = [cached("a/model", { sharedBy: [GGUF] }), cached(GGUF)];
  assert.deepEqual(ids(nestSharedAssets(items)), ["a/model", GGUF]);
});

test("a shared-assets row follows its pinned model into the pinned list", () => {
  const items = [
    cached(GGUF),
    cached("unsloth/gemma-3-270m-it-GGUF"),
    cached("unsloth/Qwen-Image-2.1-Turbo-FP8", { companionPrefetch: true, sharedBy: [GGUF] }),
  ];
  const { pinned, unpinned } = splitPinnedWithSharedAssets(items, 1);
  assert.deepEqual(ids(pinned), [GGUF, "  unsloth/Qwen-Image-2.1-Turbo-FP8"]);
  assert.deepEqual(ids(unpinned), ["unsloth/gemma-3-270m-it-GGUF"]);
});

test("a base stored in its mirror's folder is matched by the name its row shows", () => {
  const mirror = "unsloth/Qwen-Image-2.1-Turbo-FP8";
  const base = "Qwen/Qwen-Image-2.1-Turbo";
  for (const sep of ["/", "\\"]) {
    const cachePath = ["hub", "models--unsloth--Qwen-Image-2.1-Turbo-FP8"].join(sep);
    const items = withListedUserNames([
      cached(base, { cachePath }),
      cached("unsloth/gemma-3-270m-it-GGUF"),
      cached("unsloth/Qwen-Image-2.1-FP8", { companionPrefetch: true, sharedBy: [mirror] }),
    ]);
    assert.deepEqual(items[2].row.sharedBy, [base]);
    const { pinned } = splitPinnedWithSharedAssets(items, 1);
    assert.deepEqual(ids(pinned), [base, "  unsloth/Qwen-Image-2.1-FP8"]);
  }
});

test("a nested row records the model it sits under, for a label naming only the others", () => {
  const other = "unsloth/Qwen-Image-2.1-Lightning-GGUF";
  const items = nestSharedAssets([
    cached(GGUF),
    cached("unsloth/Qwen-Image-2.1-FP8", { companionPrefetch: true, sharedBy: [GGUF, other] }),
    cached(other),
  ]);
  assert.deepEqual(ids(items), [GGUF, "  unsloth/Qwen-Image-2.1-FP8", other]);
  assert.equal((items[1] as { nestedUnder?: string }).nestedUnder, GGUF);
});
