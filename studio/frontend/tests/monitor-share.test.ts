// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  displayedInferenceCards,
  memorySegments,
  unslothPoolGb,
  memoryShare,
  modelBreakdown,
  modelShares,
  poolSplit,
} from "../src/components/monitor-share.ts";
import { describeInferenceStatus } from "../src/features/loaded-models/loaded-models-sources.ts";
import { readSrc } from "./helpers/kit.ts";

test("Unsloth's share is split out of used memory and never exceeds it", () => {
  assert.deepEqual(memoryShare(20, 32, 6), { unsloth: 6, other: 14, free: 12 });
  // RSS can overshoot the host's used figure (shared pages): clamp, never a negative "other".
  assert.deepEqual(memoryShare(4, 32, 6), { unsloth: 4, other: 0, free: 28 });
  assert.equal(memoryShare(20, 0, 6), null);
  assert.equal(memoryShare(20, 32, null), null);
});

test("models without a size are left out, largest first, labels preferred", () => {
  const shares = modelShares([
    { id: "a", name: "unsloth/small", residentMib: 512 },
    { id: "b", name: "none" },
    { id: "c", name: "repo/big", label: "Big", residentMib: 4096 },
  ]);
  assert.deepEqual(shares, [
    { id: "c", name: "Big", gb: 4 },
    { id: "a", name: "small", gb: 0.5 },
  ]);
});

test("the app row is what is left of Unsloth's share once the models in that pool are taken out", () => {
  const models = [{ id: "m", name: "m", gb: 4 }];
  assert.deepEqual(modelBreakdown(6, models, true), { models, app: 2 });
  // Discrete GPU: the models are in VRAM, so they do not come out of RAM.
  assert.deepEqual(modelBreakdown(6, models, false), { models, app: 6 });
  // RSS below the models (Metal buffers on Apple): no app row rather than "0.00 GiB".
  assert.deepEqual(modelBreakdown(3, models, true), { models, app: null });
  assert.deepEqual(modelBreakdown(null, models, true), { models, app: null });
});

test("both toggles are off by default and only poll loaded models when one is on", () => {
  const store = readSrc("features/settings/stores/monitor-overlay-store.ts");
  assert.match(store, /showUnslothShare: false/);
  assert.match(store, /showModelBreakdown: false/);
  assert.match(
    readSrc("features/settings/tabs/resources-tab.tsx"),
    /useLoadedModels\(\s*wantsModelRows,\s*wantsModelRows,?\s*\)/,
  );
  assert.match(
    readSrc("features/settings/tabs/resources-tab.tsx"),
    /const wantsModelRows = wantsModels \|\| npuActive\(npuStatus\);/,
  );
  // Floating monitor: mounted only while a toggle is on, and lazy (a static import breaks the startup chunking).
  const monitor = readSrc("components/floating-monitor.tsx");
  assert.match(monitor, /lazy\(\(\) => import\("\.\/monitor-loaded-models"\)\)/);
  // Not while suppressed beside Run settings: nothing shows it.
  assert.match(
    monitor,
    /\{\(wantsModels \|\| npuActive\(npuStatus\)\) && !suppressed && \(\s*<Suspense/,
  );
});

test("Unsloth's share never reads below the models it holds in that pool", () => {
  assert.equal(unslothPoolGb(2.26, 2.57, true), 2.57);
  assert.equal(unslothPoolGb(4, 2.57, true), 4);
  // Discrete GPU: the models are in VRAM, RAM is the process tree alone.
  assert.equal(unslothPoolGb(2.26, 2.57, false), 2.26);
  assert.equal(unslothPoolGb(null, 2.57, true), null);
});

test("the model split replaces Unsloth's segment in the same bar, other apps and free unchanged", () => {
  const share = { unsloth: 6, other: 14, free: 12 };
  assert.deepEqual(
    memorySegments(share, null).map((segment) => [segment.kind, segment.gb]),
    [["unsloth", 6], ["other", 14], ["free", 12]],
  );
  const models = [{ id: "m", name: "Qwen", gb: 4 }];
  assert.deepEqual(
    memorySegments(share, modelBreakdown(6, models, true)).map((segment) => [segment.kind, segment.gb]),
    [["model", 4], ["app", 2], ["other", 14], ["free", 12]],
  );
  // No model loaded: still one "Unsloth" segment, not a lone "Unsloth Studio app".
  assert.deepEqual(
    memorySegments(share, modelBreakdown(6, [], true)).map((segment) => segment.kind),
    ["unsloth", "other", "free"],
  );
});

test("no separate By model list: the split lives in the memory legend", () => {
  for (const file of ["components/floating-monitor.tsx", "features/settings/tabs/resources-tab.tsx"]) {
    assert.doesNotMatch(readSrc(file), /ModelBreakdownList|liveMonitor\.byModel/);
  }
});

test("on VRAM the rest is unattributed: Unsloth's KV cache and training land there, not in other apps", () => {
  const share = { unsloth: 6.46, other: 10.8, free: 46.5 };
  assert.deepEqual(
    memorySegments(share, null, false).map((segment) => segment.kind),
    ["unsloth", "unattributed", "free"],
  );
  assert.match(readSrc("components/monitor-share.ts"), /memorySegments\(vramShare, showBreakdown \? \{ models: vramModels, app: null \} : null, false\)/);
});

test("the VRAM split counts only models known to sit on the reported GPUs", () => {
  // CPU (RSS), Vulkan or a separate inference GPU: not this pool's bytes, and the RAM bar already counts host memory.
  const entries = [
    { id: "gpu", name: "a/On-GPU", residentMib: 4096, residentOnGpu: true },
    { id: "other", name: "a/Elsewhere", residentMib: 3072 },
  ];
  assert.deepEqual(modelShares(entries, true).map((model) => model.id), ["gpu"]);
  assert.deepEqual(modelShares(entries).map((model) => model.id), ["gpu", "other"]);
  for (const file of ["components/floating-monitor.tsx", "features/settings/tabs/resources-tab.tsx"]) {
    const src = readSrc(file);
    assert.match(src, /displayedInferenceCards\(\s*systemInfo\.gpu,\s*separateInferenceGpu,?\s*\)/);
  }
  // "No model loaded" only when nothing is loaded, not when a model sits outside this pool.
  assert.match(readSrc("components/monitor-share.ts"), /noModels: showBreakdown && input\.entries\.length === 0/);
});

test("a model size ahead of the memory sample is scaled into the measured share", () => {
  // Just after a 20 GiB load, the pool still reads 5 GiB used.
  const share = memoryShare(5, 32, 20)!;
  const segments = memorySegments(share, modelBreakdown(null, [{ id: "m", name: "Big", gb: 20 }], true));
  const used = segments.filter((segment) => segment.kind !== "free").reduce((sum, s) => sum + s.gb, 0);
  assert.ok(Math.abs(used - 5) < 1e-9);
  assert.ok(Math.abs(segments.reduce((sum, s) => sum + s.gb, 0) - 32) < 1e-9);
  // In step, nothing is rescaled.
  const steady = memorySegments(memoryShare(20, 32, 12)!, modelBreakdown(12, [{ id: "m", name: "A", gb: 8 }], true));
  assert.deepEqual(steady.map((segment) => [segment.kind, segment.gb]), [["model", 8], ["app", 4], ["other", 8], ["free", 12]]);
});

test("llama.cpp on a separate, other-vendor inference GPU is not billed to the displayed cards", () => {
  const entries = [
    { id: "gguf", name: "a/Chat-GGUF", source: "chat", residentMib: 4096, residentOnGpu: true },
    { id: "img", name: "a/Image", source: "image", residentMib: 2048, residentOnGpu: true },
  ];
  // An unmarked separate inventory (cross-vendor, or an older backend): its cards are elsewhere.
  const otherVendor = displayedInferenceCards({ backend: "rocm" }, { backend: "cuda", devices: [{ index: 0 }] });
  assert.deepEqual(modelShares(entries, true, otherVendor).map((model) => model.id), ["img"]);
  assert.deepEqual(modelShares(entries, true, null).map((model) => model.id), ["gguf", "img"]);
  // The RAM split is untouched.
  assert.deepEqual(modelShares(entries, false, otherVendor).map((model) => model.id), ["gguf", "img"]);
  // And the VRAM bar still splits: the model is known not to be on the displayed cards.
  const split = poolSplit({
    entries, showShare: true, showBreakdown: false, modelsInVram: true, inferenceCards: otherVendor,
    processGb: 4, ramUsedGb: 10, ramTotalGb: 32, vramUsedGb: 3, vramTotalGb: 24,
  });
  assert.deepEqual(split.vram?.map((segment) => [segment.kind, segment.gb]), [["unsloth", 2], ["unattributed", 1], ["free", 21]]);
});

test("a combined inference inventory that includes the displayed backend is not elsewhere", () => {
  // get_mixed_vulkan_inference_gpu_info: llama.cpp built with CUDA and Vulkan reports the CUDA cards too.
  const gpu = (backend: string | null | undefined) => ({ backend, devices: [] });
  const none = { displayed: new Set(), elsewhere: new Set(), unplaced: new Set(), enumerated: false };
  assert.equal(displayedInferenceCards(gpu("cuda"), gpu("cuda+vulkan")), null);
  assert.deepEqual(displayedInferenceCards(gpu("cuda"), gpu("vulkan")), none);
  assert.deepEqual(displayedInferenceCards(gpu("cuda"), gpu("rocm")), none);
  assert.equal(displayedInferenceCards(gpu("cuda"), gpu(null)), null);
  assert.equal(displayedInferenceCards(gpu(undefined), gpu("vulkan")), null);
  assert.equal(displayedInferenceCards(null, null), null);
});

test("a Vulkan model is billed to the displayed cards its buffers sit on, and only those", () => {
  // Reported on Windows: ROCm torch and a Vulkan llama.cpp on one RX 7900 XTX read "Unsloth 0.00 GiB".
  const rocm = { backend: "rocm", devices: [{ index: 0 }] };
  const vulkan = {
    backend: "vulkan",
    // The backend matched ordinal 0 to the displayed card; 1 is the iGPU; 2 could not be told.
    devices: [
      { index: 0, is_displayed_gpu: true },
      { index: 1, is_displayed_gpu: false },
      { index: 2, is_displayed_gpu: null },
    ],
  };
  const cards = displayedInferenceCards(rocm, vulkan);
  assert.deepEqual(cards, { displayed: new Set([0]), elsewhere: new Set([1]), unplaced: new Set([2]), enumerated: true });
  const split = (sizes: Record<string, number> | undefined, vramUsedGb: number, residentMib?: number) =>
    poolSplit({
      entries: [{
        id: "chat:gguf", name: "a/Chat-GGUF", source: "chat",
        residentMib: residentMib ?? Object.values(sizes ?? {}).reduce((a, b) => a + b, 0),
        ...(sizes ? { residentOnGpu: true, residentVulkanMib: sizes } : {}),
      }],
      showShare: true, showBreakdown: false, modelsInVram: true, inferenceCards: cards,
      processGb: 17.3, ramUsedGb: 30.5, ramTotalGb: 31.1, vramUsedGb, vramTotalGb: 24,
    }).vram?.map((segment) => [segment.kind, Number(segment.gb.toFixed(2))]) ?? null;
  // On the displayed card: counted instead of reading as 0 GiB.
  assert.deepEqual(split({ "0": 22 * 1024 }, 22.4), [["unsloth", 22], ["unattributed", 0.4], ["free", 1.6]]);
  // Pinned to a card known not to be displayed (an AMD card beside a CUDA-displayed NVIDIA one): nothing.
  assert.deepEqual(split({ "1": 8 * 1024 }, 3), [["unsloth", 0], ["unattributed", 3], ["free", 21]]);
  // On a card the backend could not place, alone or beside a displayed one: the bar is left unsplit.
  assert.equal(split({ "2": 8 * 1024 }, 9), null);
  assert.equal(split({ "0": 6 * 1024, "2": 2 * 1024 }, 9), null);
  // On an ordinal the inventory does not list: unsplit too.
  assert.equal(split({ "5": 8 * 1024 }, 9), null);
  // A displayed card, but a size from RSS (no per-card buffers): unsplit, not 0 GiB.
  assert.equal(split(undefined, 9, 2441), null);
});

test("two identical cards, one displayed: an unplaceable model leaves the bar unsplit", () => {
  // The backend marks both same-named Vulkan cards null when torch shows only one.
  const cards = displayedInferenceCards(
    { backend: "cuda", devices: [{ index: 0 }] },
    { backend: "vulkan", devices: [{ index: 0, is_displayed_gpu: null }, { index: 1, is_displayed_gpu: null }] },
  );
  const split = poolSplit({
    entries: [{
      id: "chat:gguf", name: "a/Chat-GGUF", source: "chat", residentMib: 8192,
      residentOnGpu: true, residentVulkanMib: { "1": 8192 },
    }],
    showShare: true, showBreakdown: true, modelsInVram: true, inferenceCards: cards,
    processGb: 4, ramUsedGb: 10, ramTotalGb: 32, vramUsedGb: 9, vramTotalGb: 24,
  });
  assert.equal(split.vram, null);
  // The RAM bar is unaffected.
  assert.ok(split.ram);
});

test("a Vulkan inventory that listed nothing is no evidence about the displayed cards", () => {
  // The inference probe failed: llama.cpp's cards are unknown, and status fell back to RSS.
  const cards = displayedInferenceCards(
    { backend: "cuda", devices: [{ index: 0 }] },
    { backend: "vulkan", available: false, devices: [] },
  );
  assert.equal(cards?.enumerated, false);
  const entries = [
    { id: "chat:gguf", name: "a/Chat-GGUF", source: "chat", residentMib: 2441 },
    // Even with per-card sizes, nothing says which card ordinal 0 is.
    { id: "chat:sized", name: "a/Sized-GGUF", source: "chat", residentMib: 1832, residentOnGpu: true, residentVulkanMib: { "0": 1832 } },
  ];
  for (const entry of entries) {
    const split = poolSplit({
      entries: [entry], showShare: true, showBreakdown: false, modelsInVram: true, inferenceCards: cards,
      processGb: 4, ramUsedGb: 10, ramTotalGb: 32, vramUsedGb: 3, vramTotalGb: 24,
    });
    assert.equal(split.vram, null, entry.id);
  }
});

test("buffers on a card of unread memory type make the Vulkan sizes partial", () => {
  const cards = displayedInferenceCards(
    { backend: "cuda", devices: [{ index: 0 }] },
    { backend: "vulkan", devices: [{ index: 0, is_displayed_gpu: false }, { index: 1, is_displayed_gpu: true }] },
  );
  const split = (residentVulkanUntyped: number[]) =>
    poolSplit({
      entries: [{
        id: "chat:gguf", name: "a/Chat-GGUF", source: "chat", residentMib: 1024, residentOnGpu: true,
        residentVulkanMib: { "0": 1024 }, residentVulkanUntyped,
      }],
      showShare: true, showBreakdown: false, modelsInVram: true, inferenceCards: cards,
      processGb: 4, ramUsedGb: 10, ramTotalGb: 32, vramUsedGb: 9, vramTotalGb: 24,
    }).vram?.map((segment) => [segment.kind, segment.gb]) ?? null;
  // 1 GiB sized on an undisplayed card, 8 GiB of unknown type on the displayed one: unsplit, not 0.
  assert.equal(split([1]), null);
  // Untyped buffers on a card known to be elsewhere leave the displayed measurement complete.
  assert.deepEqual(split([0]), [["unsloth", 0], ["unattributed", 9], ["free", 15]]);
});

test("a model known to be in RAM adds no VRAM and does not hide the VRAM split", () => {
  const cards = displayedInferenceCards(
    { backend: "cuda", devices: [{ index: 0 }] },
    { backend: "vulkan", devices: [{ index: 0, is_displayed_gpu: true }] },
  );
  const split = poolSplit({
    entries: [
      // An NPU chat model, reported in RAM.
      { id: "npu", name: "a/Npu-Chat", source: "chat", residentMib: 3072, residentOnGpu: false },
      { id: "img", name: "a/Image", source: "image", residentMib: 4096, residentOnGpu: true },
    ],
    showShare: true, showBreakdown: true, modelsInVram: true, inferenceCards: cards,
    processGb: 6, ramUsedGb: 10, ramTotalGb: 32, vramUsedGb: 5, vramTotalGb: 24,
  });
  assert.deepEqual(split.vram?.map((segment) => [segment.kind, segment.gb]), [["model", 4], ["unattributed", 1], ["free", 19]]);
});

test("CPU is a core row, so Detailed view offers no CPU load option that would do nothing", async () => {
  const { MONITOR_DETAIL_METRICS, selectedDetailMetrics } = await import("../src/components/monitor-details.ts");
  assert.ok(!(MONITOR_DETAIL_METRICS as readonly string[]).includes("cpuLoad"));
  // A stored selection from before still resolves to the GPU metrics it named.
  assert.deepEqual([...selectedDetailMetrics(["cpuLoad", "gpuLoad"])], ["gpuLoad"]);
  assert.match(readSrc("components/floating-monitor.tsx"), /testId="floating-monitor-cpu"/);
});

test("an inflated image estimate shrinks before a measured chat model does", () => {
  // Colab L4: image status says 13.26 GiB, chat buffers 4.35 GiB, the card has 14.04 GiB of Unsloth's in use.
  const models = modelShares(
    [
      { id: "img", name: "sdxl-turbo", source: "image", residentMib: 13579, residentOnGpu: true },
      { id: "chat", name: "Qwen3-8B", source: "chat", residentMib: 4455, residentOnGpu: true },
    ],
    true,
  );
  const segments = memorySegments(memoryShare(14.04, 22.5, 14.04)!, modelBreakdown(null, models, false), false);
  const gb = Object.fromEntries(segments.map((segment) => [segment.id, segment.gb]));
  assert.ok(Math.abs(gb["model:chat"] - 4455 / 1024) < 1e-9);
  assert.ok(Math.abs(gb["model:img"] - (14.04 - 4455 / 1024)) < 1e-9);
  // Measured rows alone over the share are still scaled to fit.
  const over = memorySegments(memoryShare(2, 8, 2)!, modelBreakdown(null, [{ ...models[1], gb: 4 }], false), false);
  assert.ok(Math.abs(over[0].gb - 2) < 1e-9);
});

test("kept chat models are sized by routing on their checkpoint, not a public name they may share", () => {
  assert.match(
    readSrc("features/loaded-models/loaded-models-api.ts"),
    /readInferenceStatus\(signal, entry\.servingCheckpoint\)/,
  );
});

test("one split serves the floating monitor and Settings, models in the pool that holds them", () => {
  const entries = [{ id: "a", name: "org/A-GGUF", source: "chat", residentMib: 4096, residentOnGpu: true }];
  const base = {
    entries, showShare: true, showBreakdown: true, inferenceCards: null,
    processGb: 6, ramUsedGb: 20, ramTotalGb: 32, vramUsedGb: 10, vramTotalGb: 24,
  };
  const off = poolSplit({ ...base, showShare: false, showBreakdown: false, modelsInVram: true });
  assert.deepEqual(off, { ram: null, vram: null, noModels: false });
  const discrete = poolSplit({ ...base, modelsInVram: true });
  assert.deepEqual(discrete.ram?.map((s) => s.kind), ["unsloth", "other", "free"]);
  assert.deepEqual(discrete.vram?.map((s) => [s.kind, s.gb]), [["model", 4], ["unattributed", 6], ["free", 14]]);
  const unified = poolSplit({ ...base, modelsInVram: false });
  assert.equal(unified.vram, null);
  assert.deepEqual(unified.ram?.map((s) => [s.kind, s.gb]), [["model", 4], ["app", 2], ["other", 14], ["free", 12]]);
  assert.equal(poolSplit({ ...base, entries: [], modelsInVram: false }).noModels, true);
  for (const file of ["components/floating-monitor.tsx", "features/settings/tabs/resources-tab.tsx"]) {
    assert.match(readSrc(file), /poolSplit\(\{/, file);
  }
});

test("an unsized loaded model leaves the VRAM bar unsplit rather than claiming Unsloth holds 0 GiB", () => {
  const split = poolSplit({
    entries: [{ id: "hf", name: "unsloth/Qwen3-0.6B", source: "chat" }],
    showShare: true, showBreakdown: false, modelsInVram: true, inferenceCards: null,
    processGb: 3, ramUsedGb: 20, ramTotalGb: 32, vramUsedGb: 10, vramTotalGb: 24,
  });
  assert.equal(split.vram, null);
  assert.notEqual(split.ram, null);
});

test("a model whose pool is unknown (Vulkan) leaves the VRAM bar unsplit; a proven CPU one does not", () => {
  const base = {
    showShare: true, showBreakdown: false, modelsInVram: true, inferenceCards: null,
    processGb: 3, ramUsedGb: 20, ramTotalGb: 32, vramUsedGb: 10, vramTotalGb: 24,
  };
  const vulkan = [{ id: "v", name: "org/V-GGUF", source: "chat", residentMib: 3072 }];
  assert.equal(poolSplit({ ...base, entries: vulkan }).vram, null);
  const cpu = [{ ...vulkan[0], residentOnGpu: false }];
  assert.notEqual(poolSplit({ ...base, entries: cpu }).vram, null);
});

test("on a GPU host a proven CPU model is broken down in RAM, a GPU one in VRAM", () => {
  const split = poolSplit({
    entries: [
      { id: "g", name: "org/G-GGUF", source: "chat", residentMib: 4096, residentOnGpu: true },
      { id: "c", name: "org/C", source: "image", residentMib: 2048, residentOnGpu: false },
    ],
    showShare: false, showBreakdown: true, modelsInVram: true, inferenceCards: null,
    processGb: 6, ramUsedGb: 20, ramTotalGb: 32, vramUsedGb: 10, vramTotalGb: 24,
  });
  assert.deepEqual(split.ram?.map((s) => [s.kind, s.name ?? null, s.gb]), [
    ["model", "C", 2], ["app", null, 4], ["other", null, 14], ["free", null, 12],
  ]);
  assert.deepEqual(split.vram?.map((s) => [s.kind, s.gb]), [["model", 4], ["unattributed", 6], ["free", 14]]);
});

test("a resident NPU model is named on the RAM bar, where its weights live", () => {
  const npuStatus = (sized: boolean) =>
    describeInferenceStatus({
      active_model: "qwen3.5-9b-FLM",
      model_identifier: "lemonade:qwen3.5-9b-FLM",
      is_npu: true,
      is_vision: false,
      loading: [],
      loaded: ["lemonade:qwen3.5-9b-FLM"],
      ...(sized ? { resident_mib: 6144, resident_on_gpu: false } : {}),
    } as Parameters<typeof describeInferenceStatus>[0]);
  const base = {
    showShare: true, showBreakdown: true, inferenceCards: null,
    processGb: 8, ramUsedGb: 20, ramTotalGb: 31.8, vramUsedGb: 2, vramTotalGb: 32,
  };
  // An unsized NPU row (what /status sent before) names nothing, and blanks a discrete VRAM bar.
  const unsized = poolSplit({ ...base, entries: npuStatus(false), modelsInVram: true });
  assert.equal(unsized.ram?.some((s) => s.kind === "model"), false);
  assert.equal(unsized.vram, null);
  for (const modelsInVram of [false, true]) {
    const split = poolSplit({ ...base, entries: npuStatus(true), modelsInVram });
    assert.deepEqual(
      split.ram?.map((s) => [s.kind, s.name ?? null, s.gb]),
      [["model", "qwen3.5-9b-FLM", 6], ["app", null, 2], ["other", null, 12], ["free", null, 31.8 - 20]],
    );
    assert.equal(split.vram?.some((s) => s.kind === "model") ?? false, false);
  }
});
