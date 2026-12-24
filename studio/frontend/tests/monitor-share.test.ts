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
  // Unless the backend measured Unsloth's own VRAM per process (covered by the poolSplit tests below).
  assert.match(readSrc("components/monitor-share.ts"), /memorySegments\(vramShare, vramBreakdown, measuredGb !== null, vramAppOnly\)/);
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
    assert.match(src, /displayedInferenceCards\(\s*systemInfo\.gpu,\s*systemInfo\.inference_gpu,?\s*\)/);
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

const chat = (sizes?: Record<string, number>, residentMib?: number) => ({
  id: "chat:gguf", name: "a/Chat-GGUF", source: "chat",
  residentMib: residentMib ?? Object.values(sizes ?? {}).reduce((a, b) => a + b, 0),
  ...(sizes ? { residentVulkanMib: sizes } : {}),
});
const vramSplit = (entries: Parameters<typeof poolSplit>[0]["entries"], cards: ReturnType<typeof displayedInferenceCards>, vramUsedGb: number) =>
  poolSplit({
    entries, showShare: true, showBreakdown: false, modelsInVram: true, inferenceCards: cards,
    processGb: 4, ramUsedGb: 10, ramTotalGb: 32, vramUsedGb, vramTotalGb: 24,
  }).vram?.map((segment) => [segment.kind, Number(segment.gb.toFixed(2))]) ?? null;
const torch = (backend: string, available = true) => ({ backend, available });
const placed = (...marks: (boolean | null | undefined)[]) =>
  displayedInferenceCards(torch("rocm"), {
    backend: "vulkan",
    devices: marks.map((is_displayed_gpu, index) => ({ index, is_displayed_gpu })),
  });

test("only a Vulkan inventory is placed per card; others keep the backend rule", () => {
  assert.deepEqual(placed(true, false, null, undefined), {
    displayed: new Set([0]), elsewhere: new Set([1]), otherBackend: false,
  });
  // An unmarked Vulkan inventory (unreadable, or an older backend) leaves models to residentOnGpu.
  assert.equal(displayedInferenceCards(torch("rocm"), { backend: "vulkan", devices: [{ index: 0 }] }), null);
  // llama.cpp on torch's own backend, or a combined build that includes it: residentOnGpu.
  assert.equal(displayedInferenceCards(torch("cuda"), { backend: "cuda" }), null);
  assert.equal(displayedInferenceCards(torch("cuda"), { backend: "cuda+vulkan" }), null);
  // Another backend, combined builds included (CUDA0 and Vulkan0 share ordinal 0): another card.
  const elsewhere = { displayed: new Set(), elsewhere: new Set(), otherBackend: true };
  assert.deepEqual(displayedInferenceCards(torch("rocm"), { backend: "cuda" }), elsewhere);
  assert.deepEqual(displayedInferenceCards(torch("rocm"), { backend: "cuda+vulkan" }), elsewhere);
  // No torch GPU: the bar shows llama.cpp's cards themselves.
  assert.equal(displayedInferenceCards(torch("cpu", false), { backend: "cuda" }), null);
  assert.equal(displayedInferenceCards(null, null), null);
});

test("a Vulkan model is billed to the displayed card its buffers sit on", () => {
  // Reported on Windows: ROCm torch and a Vulkan llama.cpp on one RX 7900 XTX read "Unsloth 0.00 GiB".
  assert.deepEqual(vramSplit([chat({ "0": 22 * 1024 })], placed(true), 22.4), [
    ["unsloth", 22], ["unattributed", 0.4], ["free", 1.6],
  ]);
});

test("cards proven elsewhere add nothing, and the split still draws", () => {
  // Pinned to a card that is not displayed (an AMD card beside CUDA-displayed NVIDIA ones).
  assert.deepEqual(vramSplit([chat({ "1": 8 * 1024 })], placed(true, false), 3), [["unsloth", 0], ["unattributed", 3], ["free", 21]]);
  // The cross-vendor inventory: NVIDIA cards beside ROCm torch, sizes from CUDA buffers.
  const otherVendor = displayedInferenceCards(torch("rocm"), { backend: "cuda", devices: [{ index: 0 }] });
  const entries = [
    { id: "gguf", name: "a/Chat-GGUF", source: "chat", residentMib: 4096, residentOnGpu: true },
    { id: "img", name: "a/Image", source: "image", residentMib: 2048, residentOnGpu: true },
  ];
  assert.deepEqual(modelShares(entries, true, otherVendor).map((model) => model.id), ["img"]);
  assert.deepEqual(modelShares(entries, true, null).map((model) => model.id), ["gguf", "img"]);
  assert.deepEqual(modelShares(entries, false, otherVendor).map((model) => model.id), ["gguf", "img"]);
  assert.deepEqual(vramSplit(entries, otherVendor, 3), [["unsloth", 2], ["unattributed", 1], ["free", 21]]);
});

test("an unproven placement leaves the VRAM bar unsplit instead of reading 0 GiB", () => {
  const cards = placed(true, null);
  // Sizes on a card the backend could not prove either way, or that the inventory does not list.
  assert.equal(vramSplit([chat({ "1": 8 * 1024 })], cards, 9), null);
  assert.equal(vramSplit([chat({ "0": 6 * 1024, "5": 2 * 1024 })], cards, 9), null);
  // No per-card sizes (a size from RSS).
  assert.equal(vramSplit([chat(undefined, 2441)], cards, 9), null);
  // Every listed card proven elsewhere says nothing about an unlisted one holding the buffers.
  assert.equal(vramSplit([chat({ "1": 8 * 1024 })], placed(false), 9), null);
  // An inventory the probe could not read proves nothing.
  const unread = displayedInferenceCards(torch("rocm"), {
    backend: "vulkan", available: false, devices: [{ index: 0, is_displayed_gpu: true }],
  });
  assert.equal(vramSplit([chat({ "0": 1832 })], unread, 9), null);
});

test("a model known to be in RAM adds no VRAM and does not hide the VRAM split", () => {
  const split = poolSplit({
    entries: [
      { id: "npu", name: "a/Npu-Chat", source: "chat", residentMib: 3072, residentOnGpu: false },
      { id: "img", name: "a/Image", source: "image", residentMib: 4096, residentOnGpu: true },
    ],
    showShare: true, showBreakdown: true, modelsInVram: true, inferenceCards: placed(true),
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

test("a measured per-process figure is the VRAM Unsloth slice, with the models broken out of it", () => {
  // The 3x RTX 3060 report: ~21 GiB was Unsloth's, but only the 7.5 GiB GGUF row had a size.
  const entries = [
    { id: "g", name: "org/G-GGUF", source: "chat", residentMib: 7.5 * 1024, residentOnGpu: true },
    { id: "hf", name: "unsloth/Qwen3-0.6B", source: "chat" },
  ];
  const base = {
    entries, showShare: true, showBreakdown: true, modelsInVram: true, inferenceCards: null,
    processGb: 3, ramUsedGb: 20, ramTotalGb: 32, vramUsedGb: 22, vramTotalGb: 36,
  };
  // Without it, the unsized row still hides the split (today's behaviour).
  assert.equal(poolSplit(base).vram, null);
  assert.equal(poolSplit({ ...base, vramUnslothGb: null }).vram, null);
  const detailed = poolSplit({ ...base, vramUnslothGb: 21, vramDetail: true });
  assert.deepEqual(detailed.vram?.map((s) => [s.kind, s.name ?? null, s.gb]), [
    ["model", "G-GGUF", 7.5], ["app", null, 13.5], ["other", null, 1], ["free", null, 14],
  ]);
  // Simple (the default): one Unsloth slice, whatever the model breakdown toggle says.
  for (const showBreakdown of [true, false]) {
    assert.deepEqual(
      poolSplit({ ...base, showBreakdown, vramUnslothGb: 21 }).vram?.map((s) => [s.kind, s.gb]),
      [["unsloth", 21], ["other", 1], ["free", 14]],
    );
  }
  // Detail alone still needs the share or breakdown toggle to draw anything.
  assert.equal(
    poolSplit({ ...base, showShare: false, showBreakdown: false, vramUnslothGb: 21, vramDetail: true }).vram,
    null,
  );
});

test("training with no loaded model counts as Unsloth once VRAM is measured per process", () => {
  const base = {
    entries: [], showShare: true, showBreakdown: true, modelsInVram: true, inferenceCards: null,
    processGb: 3, ramUsedGb: 20, ramTotalGb: 32, vramUsedGb: 10, vramTotalGb: 24,
  };
  assert.deepEqual(
    poolSplit(base).vram?.map((s) => [s.kind, s.gb]),
    [["unsloth", 0], ["unattributed", 10], ["free", 14]],
  );
  assert.deepEqual(
    poolSplit({ ...base, vramUnslothGb: 9 }).vram?.map((s) => [s.kind, s.gb]),
    [["unsloth", 9], ["other", 1], ["free", 14]],
  );
  assert.deepEqual(
    poolSplit({ ...base, vramUnslothGb: 9, vramDetail: true }).vram?.map((s) => [s.kind, s.gb]),
    [["app", 9], ["other", 1], ["free", 14]],
  );
});

test("sized models stay the floor when the per-process figure misses them (Vulkan llama-server)", () => {
  const split = poolSplit({
    entries: [{ id: "g", name: "org/G-GGUF", source: "chat", residentMib: 6 * 1024, residentOnGpu: true }],
    showShare: true, showBreakdown: true, modelsInVram: true, inferenceCards: null,
    processGb: 3, ramUsedGb: 20, ramTotalGb: 32, vramUsedGb: 10, vramTotalGb: 24, vramUnslothGb: 1,
    vramDetail: true,
  });
  assert.deepEqual(split.vram?.map((s) => [s.kind, s.gb]), [["model", 6], ["other", 4], ["free", 14]]);
});

test("a measured figure does not turn a Vulkan model with unproven cards into other apps", () => {
  const split = (sizes: Record<string, number>, vramUnslothGb: number) =>
    poolSplit({
      entries: [chat(sizes)], showShare: true, showBreakdown: false, modelsInVram: true,
      inferenceCards: placed(true, null), processGb: 3, ramUsedGb: 20, ramTotalGb: 32,
      vramUsedGb: 10, vramTotalGb: 24, vramUnslothGb,
    }).vram;
  assert.equal(split({ "1": 6 * 1024 }, 1), null);
  assert.deepEqual(split({ "0": 6 * 1024 }, 1)?.map((s) => [s.kind, s.gb]), [["unsloth", 6], ["other", 4], ["free", 14]]);
});

test("both monitors pass the per-process VRAM figure to poolSplit", () => {
  for (const file of ["components/floating-monitor.tsx", "features/settings/tabs/resources-tab.tsx"]) {
    assert.match(readSrc(file), /vramUnslothGb: vram\.unslothGb,\s*vramDetail: showVramDetail/, file);
  }
  assert.match(readSrc("features/settings/tabs/resources-tab.tsx"), /checked=\{showVramDetail\}/);
});
