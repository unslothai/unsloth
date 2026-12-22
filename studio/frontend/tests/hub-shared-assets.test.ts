// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import {
  nestSharedAssets,
  planDeleteWithUsers,
  sharedAssetsLabel,
  splitPinnedWithSharedAssets,
} from "../src/features/hub/catalog/shared-assets.ts";
import type { InventoryItem } from "../src/features/hub/catalog/inventory-sort.ts";

const GGUF = "unsloth/Qwen-Image-2.1-Turbo-GGUF";

function cached(repoId: string, extra: Record<string, unknown> = {}): InventoryItem {
  return { variant: "cached", row: { kind: "cache", id: repoId, repoId, ...extra } } as unknown as InventoryItem;
}

function ids(items: { row: { repoId: string | null }; nested?: boolean }[]) {
  return items.map((i) => `${i.nested ? "  " : ""}${i.row.repoId}`);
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

test("the subtitle names the models by repo name", () => {
  assert.equal(sharedAssetsLabel([GGUF]), "Shared assets · used by Qwen-Image-2.1-Turbo-GGUF");
  assert.equal(sharedAssetsLabel(["a/x", "b/y"]), "Shared assets · used by x and y");
  assert.equal(sharedAssetsLabel(["a/x", "b/y", "c/z"]), "Shared assets · used by x, y and 1 more");
});

function impact(repo_id: string, extra: Record<string, unknown> = {}) {
  return {
    repo_id,
    reclaimed_bytes: 0,
    retained_companions: [],
    freeable_companions: [],
    blocked_by: [],
    ...extra,
  } as unknown as Parameters<typeof planDeleteWithUsers>[0];
}

test("the combined delete frees the model, the selected assets and what only it used", () => {
  const selected = impact("u/Turbo-FP8", { reclaimed_bytes: 18, blocked_by: [GGUF] });
  const gguf = impact(GGUF, {
    reclaimed_bytes: 4,
    freeable_companions: [
      { repo_id: "u/Turbo-FP8", size_bytes: 18, needed_by: [] },
      { repo_id: "u/FP8", size_bytes: 1, needed_by: [] },
    ],
  });
  assert.deepEqual(planDeleteWithUsers(selected, [gguf]), { bytes: 23, extra: ["u/FP8"] });
});

test("an asset two of the deleted models share is cleaned up too", () => {
  const selected = impact("u/base", { reclaimed_bytes: 10, blocked_by: ["a/one", "a/two"] });
  const shared = { repo_id: "u/vae", size_bytes: 2 };
  const one = impact("a/one", { reclaimed_bytes: 3, retained_companions: [{ ...shared, needed_by: ["a/two"] }] });
  const two = impact("a/two", { reclaimed_bytes: 5, retained_companions: [{ ...shared, needed_by: ["a/one"] }] });
  assert.deepEqual(planDeleteWithUsers(selected, [one, two]), { bytes: 20, extra: ["u/vae"] });
});

test("an asset some other installed model still needs is left alone", () => {
  const selected = impact("u/base", { blocked_by: ["a/one"] });
  const one = impact("a/one", {
    retained_companions: [{ repo_id: "u/vae", size_bytes: 2, needed_by: ["b/keeps-it"] }],
  });
  assert.deepEqual(planDeleteWithUsers(selected, [one]).extra, []);
});

test("an orphaned asset cached in two folders is left for Free up space", () => {
  const selected = impact("u/base", { blocked_by: ["a/one"] });
  const one = impact("a/one", {
    freeable_companions: [{ repo_id: "u/vae", size_bytes: 4, needed_by: [] }],
    multi_copy_companions: ["u/vae"],
  });
  assert.deepEqual(planDeleteWithUsers(selected, [one]), { bytes: 0, extra: [] });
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
