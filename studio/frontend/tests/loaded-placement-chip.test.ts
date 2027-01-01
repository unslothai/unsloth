// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The composer chip that keeps the loaded GGUF's placement on screen after the load toast is gone (#24609).

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import type * as GpuHooks from "../src/hooks/use-gpu-info.ts";
import { normalizeDenseQuantSchemes } from "../src/lib/dense-quant-schemes.ts";
import { normalizeReportedOffloadFitTiers } from "../src/lib/offload-fit-tiers.ts";
import { jsxRuntime, open, react, zustandCreate } from "./helpers/component-view.ts";
import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();
register("./thread-sampling-resolver.mjs", import.meta.url);
const {
  describePlacement,
  loadedPlacementFrom,
  offloadCountsFrom,
  offloadWarning: offloadWarningOf,
  placementChip,
  placementForSelection,
  placementPool,
  placementResident,
  samePlacement,
  selectionRecovering,
} = await import(
  "../src/features/chat/lib/partial-offload.ts"
);
const { en } = await import("../src/i18n/locales/en.ts");

function translator(catalog: object) {
  const read = (tree: object, key: string) =>
    key.split(".").reduce<unknown>((node, part) => (node as Record<string, unknown> | undefined)?.[part], tree);
  return (key: string, values: Record<string, unknown> = {}): string => {
    const message = (read(catalog, key) ?? read(en, key)) as string;
    return message.replace(/\{([^}]+)\}/g, (_match, name: string) => String(values[name] ?? ""));
  };
}
const t = translator(en);

test("an mmap load names its mapped weights apart from the resident ones", () => {
  // The issue's log: "offloaded 42/42 layers" reads as a full offload while 20 GiB is CPU_Mapped.
  const placement = loadedPlacementFrom({
    is_gguf: true,
    offloaded_layers: 42,
    offload_total_layers: 42,
    gpu_weights_mib: 3075.3,
    host_weights_mib: 20752.4,
    host_mapped_weights_mib: 20752.4,
  });
  assert.ok(placement);
  assert.equal(placement.hostMappedMib, 20752.4);
  const chip = placementChip(placement, t);
  assert.deepEqual(chip, {
    label: "42/42",
    tone: "neutral",
    layers: "All 42 layers on the GPU",
    memory: "3.0 GiB in VRAM · 20 GiB memory-mapped from disk",
    summary: "All 42 layers on the GPU · 3.0 GiB in VRAM · 20 GiB memory-mapped from disk",
  });
  // Resident buffers beside a mapping keep their own figure.
  assert.equal(
    describePlacement({ ...placement, hostWeightsMib: 7500, hostMappedMib: 1500 }, t).memory,
    "3.0 GiB in VRAM · 5.9 GiB in RAM · 1.5 GiB memory-mapped from disk",
  );
  // An older backend sends no mapped figure: everything on the host reads as RAM, as before.
  const older = loadedPlacementFrom({ is_gguf: true, offloaded_layers: 42, offload_total_layers: 42, gpu_weights_mib: 3075.3, host_weights_mib: 20752.4 });
  assert.ok(older);
  assert.equal(describePlacement(older, t).memory, "3.0 GiB in VRAM · 20 GiB in RAM");
  // One memory pool stays one figure: on Apple Silicon a mapping is the normal way weights are held.
  assert.equal(describePlacement(placement, t, "unified").memory, "23 GiB in unified memory");
});

test("a lookup table inside the mapping is counted once, as on disk", () => {
  const placement = loadedPlacementFrom({
    is_gguf: true, offloaded_layers: 41, offload_total_layers: 41,
    gpu_weights_mib: 14500, host_weights_mib: 207671.9, host_mapped_weights_mib: 207671.9, disk_table_mib: 105471,
  });
  assert.ok(placement);
  assert.equal(
    describePlacement(placement, t).memory,
    "14 GiB in VRAM · 100 GiB memory-mapped from disk · 103 GiB on disk (lookup table)",
  );
  // The table is the whole mapping: the rest of the host side is resident.
  assert.equal(
    describePlacement({ ...placement, hostWeightsMib: 111471, hostMappedMib: 105471 }, t).memory,
    "14 GiB in VRAM · 5.9 GiB in RAM · 103 GiB on disk (lookup table)",
  );
});

test("the chip warns when layers run on the CPU that nobody asked to put there", () => {
  const split = loadedPlacementFrom({ is_gguf: true, offloaded_layers: 20, offload_total_layers: 31, gpu_weights_mib: 12288, host_weights_mib: 5120, gpu_memory_mode: "auto" });
  assert.ok(split);
  const chip = placementChip(split, t);
  assert.equal(chip?.label, "20/31");
  assert.equal(chip?.tone, "warn");
  assert.equal(chip?.summary, "20 of 31 layers on the GPU, 11 on the CPU · 12 GiB in VRAM · 5.0 GiB in RAM");

  // A Manual split is the user's choice, as the load toast treats it.
  const manual = loadedPlacementFrom({ is_gguf: true, offloaded_layers: 20, offload_total_layers: 31, gpu_weights_mib: 12288, host_weights_mib: 5120, gpu_memory_mode: "manual", gpu_layers: 20 });
  assert.ok(manual);
  assert.equal(placementChip(manual, t)?.tone, "neutral");
  // So is -ngl in the extra arguments.
  const overridden = loadedPlacementFrom({ is_gguf: true, offloaded_layers: 20, offload_total_layers: 31, gpu_weights_mib: 12288, host_weights_mib: 5120, offload_overridden: true });
  assert.ok(overridden);
  assert.equal(placementChip(overridden, t)?.tone, "neutral");
  // Manual + Auto layers is llama.cpp's own fit, so a shortfall there still warns.
  const manualAuto = loadedPlacementFrom({ is_gguf: true, offloaded_layers: 20, offload_total_layers: 31, gpu_weights_mib: 12288, host_weights_mib: 5120, gpu_memory_mode: "manual", gpu_layers: -1 });
  assert.ok(manualAuto);
  assert.equal(placementChip(manualAuto, t)?.tone, "warn");
});

test("a GPU backend that failed to start warns even under a Manual split or -ngl, as the toast does", () => {
  const offloadWarning = (r: Record<string, unknown>) => offloadWarningOf(offloadCountsFrom(r));
  // CUDA build, no usable device: llama.cpp still logs "offloaded 29/29 layers", with only host buffers.
  const logsAll = { is_gguf: true, offloaded_layers: 29, offload_total_layers: 29, gpu_weights_mib: 0, host_weights_mib: 499.8, gpu_backend_unavailable: true };
  // Or it logs 0 layers outright (review: a Manual pin or -ngl override must not read as the user's CPU choice).
  const logsNone = { ...logsAll, offloaded_layers: 0 };
  for (const failure of [logsAll, logsNone]) {
    for (const pin of [
      { gpu_memory_mode: "manual", gpu_layers: 29 },
      { offload_overridden: true },
      { gpu_memory_mode: "auto" },
    ]) {
      const response = { ...failure, ...pin };
      const placement = loadedPlacementFrom(response);
      assert.ok(placement);
      const chip = placementChip(placement, t);
      assert.equal(chip?.label, "0/29");
      assert.equal(chip?.tone, "warn", JSON.stringify(response));
      // The chip and the load toast agree.
      assert.ok(offloadWarning(response));
    }
  }
  // Manual 0 layers is a CPU run the user asked for, backend or not.
  for (const backendDown of [false, true]) {
    const cpu = { is_gguf: true, offloaded_layers: 0, offload_total_layers: 29, gpu_weights_mib: 0, host_weights_mib: 499.8, gpu_memory_mode: "manual", gpu_layers: 0, gpu_backend_unavailable: backendDown };
    const placement = loadedPlacementFrom(cpu);
    assert.ok(placement);
    assert.equal(placementChip(placement, t)?.tone, "neutral");
    assert.equal(offloadWarning(cpu), null);
  }
});

test("a CPU fallback warns like its toast", () => {
  const fallback = { is_gguf: true, offloaded_layers: 0, offload_total_layers: 29, gpu_weights_mib: 0, host_weights_mib: 499.8, gpu_memory_mode: "manual", gpu_layers: 29, cpu_fallback_reason: "vulkan_startup_crash" };
  const placement = loadedPlacementFrom(fallback);
  assert.ok(placement);
  assert.equal(placementChip(placement, t)?.tone, "warn");
  assert.ok(offloadWarningOf(offloadCountsFrom(fallback)));
});

test("experts kept in RAM by --fit are how a large MoE fits, not a warning", () => {
  const spill = loadedPlacementFrom({ is_gguf: true, offloaded_layers: 31, offload_total_layers: 31, overflow_layers: 8, gpu_weights_mib: 20709.15, host_weights_mib: 5639.4 });
  assert.ok(spill);
  const chip = placementChip(spill, t);
  assert.equal(chip?.label, "31/31");
  assert.equal(chip?.tone, "neutral");
  assert.equal(chip?.layers, "All 31 layers on the GPU, expert weights of 8 layers in RAM");
});

test("no layer count leaves the chip with an icon and the weight figures", () => {
  const buffersOnly = loadedPlacementFrom({ is_gguf: true, gpu_weights_mib: 4096, host_weights_mib: 512 });
  assert.ok(buffersOnly);
  const chip = placementChip(buffersOnly, t);
  assert.equal(chip?.label, null);
  assert.equal(chip?.tone, "neutral");
  assert.equal(chip?.summary, "4.0 GiB in VRAM · 0.5 GiB in RAM");
});

test("the chip sits beside the composer's model picker and hides for API models, loads and GPU-less hosts", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(thread, /<LoadedPlacementChip \/>\s*<ComposerModelPicker side=\{menuSide\} \/>/);
  const chip = readSrc("features/chat/components/loaded-placement-chip.tsx");
  assert.match(chip, /!isExternalModelId\(checkpoint\)/);
  assert.match(chip, /placementResident\(loadedModels, checkpoint, variant\)/);
  assert.match(chip, /gpu\.available \|\| appleSilicon/);
  assert.match(chip, /copyToClipboardFrom/);
});

test("a placement refresh follows the selected slot, never the primary fallback", () => {
  const model = "unsloth/Qwen3-GGUF";
  const status = {
    active_model: model, model_identifier: model, gguf_variant: "Q4_K_M",
    is_gguf: true, offloaded_layers: 14, offload_total_layers: 29,
    gpu_weights_mib: 210, host_weights_mib: 145, host_mapped_weights_mib: 145,
  };
  const read = (update: Partial<typeof status> | { active_model: null }) =>
    placementForSelection({ ...status, ...update }, model, "Q4_K_M");
  assert.equal(read({ active_model: null }), null);
  assert.equal(read({ model_identifier: "other/model" }), null);
  assert.equal(read({ gguf_variant: "Q8_0" }), null);
  assert.equal(read({ is_gguf: false }), null);
  assert.equal(read({ model_identifier: model + ":Q4_K_M" })?.hostMappedMib, 145);
  assert.equal(read({ offloaded_layers: 9 })?.offloaded, 9);
});

test("the chip shows only while the selected model is still loaded", () => {
  const path = "/models/unsloth/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_K_M.gguf";
  assert.equal(placementResident([{ id: path, quant: null, checkpoint: path }], path, null), true);
  // Idle unload empties the loaded list but keeps the pick and the placement snapshot.
  assert.equal(placementResident([], path, null), false);
  // Another resident (Keep multiple models loaded) does not vouch for the selected one.
  assert.equal(placementResident([{ id: "unsloth/gemma-3-270m-it-GGUF", quant: "Q8_0" }], path, null), false);
  // A hub pick served as its quant-qualified copy still counts.
  assert.equal(
    placementResident(
      [{ id: "unsloth/Qwen3-0.6B-GGUF:Q4_K_M", quant: "Q4_K_M", checkpoint: "unsloth/Qwen3-0.6B-GGUF:Q4_K_M" }],
      "unsloth/Qwen3-0.6B-GGUF",
      "Q4_K_M",
    ),
    true,
  );
  assert.equal(placementResident([{ id: path }], "", null), false);
});

const device = (index: number, extra: Record<string, unknown> = {}) => ({
  index,
  indexKind: "physical" as const,
  name: `GPU ${index}`,
  memoryTotalGb: 24,
  memoryFreeGb: 20,
  sharedMemory: false,
  pinnable: true,
  diffusionPinnable: true,
  ...extra,
});

test("one memory figure only when every GPU holding the model shares host memory", () => {
  const apu = device(0, { unifiedMemory: true, memoryTotalGb: 4 });
  const discrete = device(1);
  const pool = (devices: ReturnType<typeof device>[], ids: number[] | null) =>
    placementPool({ appleSilicon: false, devices, loadedGpuIds: ids, loadedGpuIndexKind: ids ? "physical" : null });
  // A ROCm APU beside a discrete card: a load pinned to the card keeps VRAM and RAM apart.
  assert.equal(pool([apu, discrete], [1]), null);
  // Unpinned on that host, the model may span both: still apart.
  assert.equal(pool([apu, discrete], null), null);
  // Pinned to the APU, or an APU-only host: one pool.
  assert.equal(pool([apu, discrete], [0]), "shared");
  assert.equal(pool([apu], null), "shared");
  assert.equal(pool([device(0, { sharedMemory: true })], null), "shared");
  // A pinned id this device list lacks, or no list yet: unknown, so the figures stay apart.
  assert.equal(pool([apu], [3]), null);
  assert.equal(pool([], null), null);
  // Apple Silicon is one pool whatever the list says.
  assert.equal(placementPool({ appleSilicon: true, devices: [], loadedGpuIds: null, loadedGpuIndexKind: null }), "unified");
  // The pool reaches the readout: 12 GiB on the card and 5 GiB on the host stay two figures.
  const split = { offloaded: 20, total: 31, overflowLayers: null, gpuWeightsMib: 12288, hostWeightsMib: 5120, expertCacheMib: null };
  assert.equal(describePlacement(split, t, pool([apu, discrete], [1])).memory, "12 GiB in VRAM · 5.0 GiB in RAM");
  assert.equal(describePlacement(split, t, pool([apu], null)).memory, "17 GiB in shared memory");
});

test("a reload onto another GPU with the same figures refreshes the pool", () => {
  const model = "unsloth/Qwen3-GGUF";
  const read = (gpu_ids: number[] | null, requested_gpu_ids = gpu_ids) => {
    const status = {
      active_model: model, is_gguf: true, offloaded_layers: 20, offload_total_layers: 31,
      gpu_weights_mib: 13312, host_weights_mib: 4096, gpu_ids, requested_gpu_ids,
    };
    return placementForSelection(status, model, null);
  };
  const memory = (placement: ReturnType<typeof read>) => {
    assert.ok(placement);
    const devices = [device(0, { unifiedMemory: true, memoryTotalGb: 4 }), device(1)];
    const pool = placementPool({ appleSilicon: false, devices, loadedGpuIds: placement.gpuIds ?? null, loadedGpuIndexKind: "physical" });
    return describePlacement(placement, t, pool).memory;
  };
  // An unchanged read must not replace the snapshot; another card must, even with equal weights.
  assert.equal(samePlacement(read([0]), read([0])), true);
  assert.equal(samePlacement(read([0]), read([1])), false);
  assert.equal(samePlacement(read([0]), read(null)), false);
  assert.equal(memory(read([0])), "17 GiB in shared memory");
  assert.equal(memory(read([1])), "13 GiB in VRAM · 4.0 GiB in RAM");
  // --fit narrowed a [0, 1] pin to the APU: the idle card must not split the figure.
  assert.equal(memory(read([0], [0, 1])), "17 GiB in shared memory");
});

test("only the selected model's own reload keeps the placement on an empty slot", () => {
  const model = "unsloth/Qwen3-GGUF";
  const recovering = (loading: string[], active_model: string | null = null) =>
    selectionRecovering({ active_model, loading }, model, "Q4_K_M");
  assert.equal(recovering([model]), true);
  assert.equal(recovering([`${model}:Q4_K_M`]), true);
  assert.equal(selectionRecovering({ active_model: null, loading: [model] }, `${model}:Q4_K_M`, "Q4_K_M"), true);
  // Someone else's load freed these weights: so did another quant of the same repo.
  assert.equal(recovering(["unsloth/gemma-3-270m-it-GGUF"]), false);
  assert.equal(recovering([`${model}:Q8_0`]), false);
  assert.equal(recovering([]), false);
  assert.equal(recovering([model], "other/model"), false);
});

const gpuHooks = loadWithStubs<typeof GpuHooks>(
  new URL("../src/hooks/use-gpu-info.ts", import.meta.url),
  {
    react: { useState: (initial: unknown) => [initial, () => {}], useEffect: () => {}, useMemo: (read: () => unknown) => read() },
    "./use-system": { getCachedSystemInfo: () => null },
    "@/lib/dense-quant-schemes": { normalizeDenseQuantSchemes },
    "@/lib/media-offers": { mediaAnswerOfPc: (_raw: unknown, slowRows: unknown) => ({ offers: null, slowRows }), normalizeMediaOffers: () => null },
    "@/lib/offload-fit-tiers": { normalizeReportedOffloadFitTiers },
  },
  { relativePassthrough: true },
);

test("the pool is judged on llama.cpp's devices, not torch's, on a cross-vendor host", () => {
  // ROCm torch sees only the APU; CUDA llama.cpp runs on the NVIDIA card (main.py's cross-vendor inference_gpu).
  const system = {
    gpu: { available: true, backend: "rocm", devices: [{ index: 0, index_kind: "physical", name: "Radeon 890M", memory_total_gb: 4, unified_memory: true }] },
    inference_gpu: {
      available: true,
      backend: "cuda",
      gguf_gpu_ids_supported: false,
      devices: [{ index: 0, name: "NVIDIA GeForce RTX 3090", memory_total_gb: 24 }],
    },
  };
  const inference = gpuHooks.toInferenceGpuDevices(system as never);
  assert.deepEqual(inference.map((d) => [d.name, d.unifiedMemory, d.pinnable]), [["NVIDIA GeForce RTX 3090", false, false]]);
  const pool = (devices: ReturnType<typeof gpuHooks.toInferenceGpuDevices>) =>
    placementPool({ appleSilicon: false, devices, loadedGpuIds: null, loadedGpuIndexKind: null });
  assert.equal(pool(inference), null);
  // The torch inventory (the APU alone) would have called the card's load one shared pool.
  assert.equal(pool([{ ...inference[0], name: "Radeon 890M", unifiedMemory: true }]), "shared");
  // A backend that sends no inference_gpu: the torch inventory is llama.cpp's too.
  const single = gpuHooks.toInferenceGpuDevices({ gpu: system.gpu } as never);
  assert.deepEqual(single.map((d) => [d.name, d.unifiedMemory]), [["Radeon 890M", true]]);
  assert.equal(pool(single), "shared");
});

test("the chip reads llama.cpp's device inventory", () => {
  const chip = readSrc("features/chat/components/loaded-placement-chip.tsx");
  assert.match(chip, /const devices = useInferenceGpuDevices\(\);/);
  assert.doesNotMatch(chip, /useGpuDevices\(/);
});

test("another quant of the model loaded later does not take the chip's status read", async (ctx) => {
  const model = "unsloth/Qwen3-GGUF";
  const status = (quant: string, layers: number) => ({
    active_model: model, model_identifier: `${model}:${quant}`, gguf_variant: quant,
    is_gguf: true, offloaded_layers: layers, offload_total_layers: 29, gpu_weights_mib: 210, host_weights_mib: 145,
  });
  const store = zustandCreate(() => ({
    params: { checkpoint: model }, activeGgufVariant: "Q4_K_M", modelLoading: false, loadedIsDiffusion: false,
    // Read before the other quant loaded, so it still holds the bare id.
    loadedModels: [{ id: model, quant: "Q4_K_M", checkpoint: model }],
    loadedPlacement: loadedPlacementFrom(status("Q4_K_M", 14)),
  }));
  const copied: string[] = [];
  const el = (name: string) => ({ [name]: name });
  const { LoadedPlacementChip } = loadWithStubs<{ LoadedPlacementChip: () => unknown }>(
    new URL("../src/features/chat/components/loaded-placement-chip.tsx", import.meta.url),
    {
      react, "react/jsx-runtime": jsxRuntime,
      "@/lib/model-lifecycle-events": { subscribeInferenceStatus: () => () => {} },
      "@/components/ui/popover": { ...el("Popover"), ...el("PopoverContent"), ...el("PopoverTrigger") },
      "@/components/ui/tooltip": { ...el("Tooltip"), ...el("TooltipContent"), ...el("TooltipTrigger") },
      "@/components/ui/touch-click": { isTouchClick: () => false },
      "@hugeicons/core-free-icons": {}, "@hugeicons/react": el("HugeiconsIcon"),
      "@/config/env": { usePlatformStore: () => false },
      "@/hooks/use-gpu-info": { cachedPinnableGpuIndexKind: () => null, useInferenceGpuDevices: () => [], useInferenceGpuInfo: () => ({ available: true }) },
      "@/i18n": { useT: () => t }, "@/lib/utils": { cn: () => "" }, "@/lib/toast": { toast: { success: () => {} } },
      "@/lib/copy-to-clipboard": { copyToClipboardFrom: async (read: () => Promise<string>) => copied.push(await read()) },
      "../../hub/lib/model-identity": await import("../src/features/hub/lib/model-identity.ts"),
      "../hooks/use-chat-model-runtime": { syncInferenceStatusToStore: () => {} },
      "../external-providers": { isExternalModelId: () => false },
      "../lib/partial-offload": await import("../src/features/chat/lib/partial-offload.ts"),
      "../stores/chat-runtime-store": { useChatRuntimeStore: store },
      // As model_slots.serving_slot: the bare id is the quant used last.
      "../api/chat-api": { getInferenceStatus: async (_signal: unknown, id: string) => (id === `${model}:Q4_K_M` ? status("Q4_K_M", 14) : status("Q8_0", 9)) },
    },
  );
  Object.assign(globalThis, { window: globalThis });
  const view = open(LoadedPlacementChip);
  ctx.after(() => {
    view.close();
    Reflect.deleteProperty(globalThis, "window");
  });
  await view.settle();
  const chip = () => view.find("button", { "data-slot": "loaded-placement-chip" })[0];
  chip().props.onClick({ detail: 1, preventDefault: () => {} });
  await view.settle();
  assert.match(copied[0], /^14 of 29 layers/);
  assert.equal(store.getState().loadedPlacement?.offloaded, 14);
  assert.ok(chip());
});
