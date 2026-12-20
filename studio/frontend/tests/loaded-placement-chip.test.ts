// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The composer chip that keeps the loaded GGUF's placement on screen after the load toast is gone (#24609).

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
register("./thread-sampling-resolver.mjs", import.meta.url);
const { describePlacement, loadedPlacementFrom, placementChip } = await import(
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

test("a GPU backend that failed to start reads 0 on the GPU and warns even under a Manual split", () => {
  // CUDA build, no usable device: llama.cpp still logs "offloaded 29/29 layers", with only host buffers.
  const failed = loadedPlacementFrom({ is_gguf: true, offloaded_layers: 29, offload_total_layers: 29, gpu_weights_mib: 0, host_weights_mib: 499.8, gpu_memory_mode: "manual", gpu_layers: 29 });
  assert.ok(failed);
  const chip = placementChip(failed, t);
  assert.equal(chip?.label, "0/29");
  assert.equal(chip?.tone, "warn");
  // Manual 0 layers is a CPU run the user asked for.
  const cpu = loadedPlacementFrom({ is_gguf: true, offloaded_layers: 0, offload_total_layers: 29, gpu_weights_mib: 0, host_weights_mib: 499.8, gpu_memory_mode: "manual", gpu_layers: 0 });
  assert.ok(cpu);
  assert.equal(placementChip(cpu, t)?.tone, "neutral");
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
  assert.match(chip, /if \(placement === null \|\| external \|\| loading\) return null;/);
  assert.match(chip, /if \(!gpu\.available && !appleSilicon\) return null;/);
  assert.match(chip, /copyToClipboard\(chip\.summary\)/);
});
