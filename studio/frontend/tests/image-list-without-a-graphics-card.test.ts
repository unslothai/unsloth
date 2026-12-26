// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { imageModelChoices } from "../src/features/chat/create-image-mode.ts";
import {
  IMAGE_CATALOG,
  VIDEO_CATALOG,
  catalogToModelOptions,
  classifyMediaGgufFit,
  ggufFirst,
  groupForRepoId,
  isSmallSharedGpu,
  pinnedGroupsFor,
} from "../src/features/model-picker/components/model-selector/model-catalog.ts";
import type { HostClass } from "../src/features/model-picker/components/model-selector/host-artifact-policy.ts";
import { orderRecommendedRows } from "../src/features/model-picker/components/model-selector/recommended-fit.ts";

const CPU_FIRST = [
  "unsloth/FLUX.2-klein-4B-GGUF",
  "unsloth/Z-Image-Turbo-GGUF",
  "unsloth/Qwen-Image-2.1-Turbo-GGUF",
  "unsloth/flux-3-image-klein-GGUF",
];
const OTHER_HOSTS: HostClass[] = ["unknown", "gguf-only", "accelerated", "dense-quant"];

function listedFor(host: HostClass, smallSharedGpu = false): string[] {
  const options = catalogToModelOptions(IMAGE_CATALOG, host).map((o) => ({ id: o.id, isGguf: /-gguf$/i.test(o.id) }));
  const seeds = smallSharedGpu ? ggufFirst(options, (r) => r.isGguf) : options;
  const pinned = pinnedGroupsFor(IMAGE_CATALOG, host, smallSharedGpu);
  return orderRecommendedRows({
    seeds,
    // MiniMax-H3-Image trends first on the Hub, as it does today.
    results: [...seeds].filter((r) => r.isGguf).sort((a, b) => Number(/h3/i.test(b.id)) - Number(/h3/i.test(a.id))),
    keep: () => true,
    deviceFiltered: false,
    fits: () => true,
    familyOf: (id) => groupForRepoId(id, IMAGE_CATALOG)?.canonicalId.toLowerCase(),
    pinnedFamilies: pinned.map((g) => g.canonicalId.toLowerCase()),
    pinnedTogether: pinned.filter((g) => g.pinRowsTogether).map((g) => g.canonicalId.toLowerCase()),
  }).map((r) => r.id);
}

test("without a graphics card the image list starts with the models that finish soonest", () => {
  assert.deepEqual(listedFor("cpu-only").slice(0, CPU_FIRST.length), CPU_FIRST);
  const offerable = new Set(catalogToModelOptions(IMAGE_CATALOG, "cpu-only").map((o) => o.id));
  const chat = imageModelChoices(IMAGE_CATALOG, offerable, () => null, "cpu-only").map((c) => c.repoId);
  assert.deepEqual(chat.slice(0, CPU_FIRST.length), CPU_FIRST);
  assert.ok(chat.includes("unsloth/MiniMax-H3-Image-GGUF"));
  assert.equal(new Set(chat).size, chat.length);
});

test("a PC whose GPU shares 16 GB of RAM starts with the same models", () => {
  const gpu = (loadDeviceMemoryGb: number, loadDeviceSharesHostMemory = true) => ({
    loadDeviceMemoryGb,
    loadDeviceSharesHostMemory,
  });
  // Linux and Windows name 7.6 and 6.1 GB there; 32 GB PCs 15.6 and 12.2.
  assert.deepEqual([7.6, 6.1, 15.6, 12.2, 0].map((gb) => isSmallSharedGpu(gpu(gb))), [true, true, false, false, false]);
  assert.equal(isSmallSharedGpu(gpu(8, false)), false);
  assert.deepEqual(listedFor("accelerated", true).slice(0, CPU_FIRST.length), CPU_FIRST);
  const offerable = new Set(catalogToModelOptions(IMAGE_CATALOG, "accelerated").map((o) => o.id));
  const chat = imageModelChoices(IMAGE_CATALOG, offerable, () => null, "accelerated", true).map((c) => c.repoId);
  assert.deepEqual(chat.filter((id) => /gguf/i.test(id)).slice(0, CPU_FIRST.length), CPU_FIRST);
  assert.equal(chat[0], CPU_FIRST[0]);
});

test("every other PC keeps the pinned order, and Video keeps it everywhere", () => {
  const pinned = IMAGE_CATALOG.filter((g) => g.pinToTop);
  for (const host of OTHER_HOSTS) assert.deepEqual(pinnedGroupsFor(IMAGE_CATALOG, host), pinned, host);
  assert.deepEqual(pinnedGroupsFor(VIDEO_CATALOG, "cpu-only"), VIDEO_CATALOG.filter((g) => g.pinToTop));
  assert.equal(listedFor("gguf-only")[0], "unsloth/MiniMax-H3-Image-GGUF");
});

test("both image lists take their order from pinnedGroupsFor", () => {
  const src = (path: string) => readFileSync(new URL(`../src/features/${path}`, import.meta.url), "utf8");
  assert.match(src("model-picker/components/model-selector/pickers.tsx"), /pinnedGroupsFor\(catalog, hostClass, smallSharedGpu\)/);
  assert.match(src("chat/create-image-model-picker.tsx"), /host,\s*smallSharedGpu,\s*\),\s*\];/);
});

test("the server's size limit marks the files that do not load there, and clears the ones that do", () => {
  const gib = 1024 ** 3;
  // A 16 GB Windows PC: 6.1 GB for the GPU, FLUX.2 klein 4B up to 3.7 GB.
  assert.equal(classifyMediaGgufFit(4.0 * gib, 6.1, 0), "fits");
  assert.equal(classifyMediaGgufFit(4.0 * gib, 6.1, 0, 3.7), "oom");
  assert.equal(classifyMediaGgufFit(2.4 * gib, 6.1, 0, 3.7), "fits");
  assert.equal(classifyMediaGgufFit(2.4 * gib, 6.1, 0, 0), "oom");
});
