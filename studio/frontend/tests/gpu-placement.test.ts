// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  GPU_LAYERS_AUTO,
  noteGpuCards,
  plannedGpuMemoryMode,
  resolveComparePlacement,
  recoverDroppedDiffusionSplit,
  resolveStagedDiffusionClassification,
  shouldHydrateGpuPlacementControls,
  shouldPinDiffusionPlacement,
} from "../src/features/chat/lib/gpu-placement.ts";

import { readSrc } from "./helpers/kit.ts";

const shared = { gpuMemoryMode: "manual" as const, gpuLayers: 12 };

test("a Vulkan CPU fallback does not replace the standing GPU intent", () => {
  assert.equal(
    shouldHydrateGpuPlacementControls("vulkan_startup_crash"),
    false,
  );
  for (const reason of ["vulkan_no_device", "vulkan_startup_stall"] as const) {
    assert.equal(shouldHydrateGpuPlacementControls(reason), false);
  }
  assert.equal(shouldHydrateGpuPlacementControls(null), true);
});

test("Manual is planned as Default until it has a layer count", () => {
  assert.equal(plannedGpuMemoryMode("manual", GPU_LAYERS_AUTO), "auto");
  assert.equal(plannedGpuMemoryMode("manual", 0), "manual");
  assert.equal(plannedGpuMemoryMode("manual", 20), "manual");
  assert.equal(plannedGpuMemoryMode("auto", 20), "auto");
});

test("on several GPUs Manual with Auto layers stays Manual, which uses all of them", (t) => {
  const card = { shared_memory: false };
  t.after(() => noteGpuCards([card]));
  const planned = (ids?: number[] | null) => plannedGpuMemoryMode("manual", GPU_LAYERS_AUTO, ids);
  assert.equal(planned([0, 1]), "manual");
  noteGpuCards([card, card, card]);
  assert.equal(planned(), "manual");
  assert.equal(planned(null), "manual");
  assert.equal(planned([0, 2]), "manual");
  assert.equal(planned([2]), "auto");
  assert.equal(plannedGpuMemoryMode("auto", GPU_LAYERS_AUTO), "auto");
  // An answer without GPUs is a failed probe, not one card.
  noteGpuCards([]);
  assert.equal(planned(), "manual");
  // llama.cpp leaves an integrated GPU out beside a discrete one.
  noteGpuCards([card, { shared_memory: true }]);
  assert.equal(planned(), "auto");
  assert.match(
    readSrc("hooks/use-system.ts"),
    /noteGpuCards\(cachedSystem\.inference_gpu\?\.devices, cachedSystem\.plans_manual_auto_layers\);/,
  );
});

test("with the server's planning switched off, Manual stays Manual on one GPU too", (t) => {
  const card = { shared_memory: false };
  t.after(() => noteGpuCards([card]));
  noteGpuCards([card], false);
  assert.equal(plannedGpuMemoryMode("manual", GPU_LAYERS_AUTO), "manual");
  // An older server does not send the field.
  noteGpuCards([card], undefined);
  assert.equal(plannedGpuMemoryMode("manual", GPU_LAYERS_AUTO), "auto");
});

test("a diffusion pane never inherits another model's layer split", () => {
  assert.deepEqual(resolveComparePlacement({}, shared, true), {
    gpuMemoryMode: "auto",
    gpuLayers: GPU_LAYERS_AUTO,
  });
});

test("a leaked zero cannot mask a diffusion pane's devices", () => {
  assert.deepEqual(
    resolveComparePlacement(
      {},
      { gpuMemoryMode: "manual", gpuLayers: 0 },
      true,
    ),
    { gpuMemoryMode: "auto", gpuLayers: GPU_LAYERS_AUTO },
  );
});

test("a diffusion pane's OWN split is honoured (#7574)", () => {
  assert.deepEqual(
    resolveComparePlacement(
      { gpuMemoryMode: "manual", gpuLayers: 0 },
      shared,
      true,
    ),
    { gpuMemoryMode: "manual", gpuLayers: 0 },
  );
});

test("a chat GGUF pane still inherits the Send-time snapshot", () => {
  assert.deepEqual(resolveComparePlacement({}, shared, false), {
    gpuMemoryMode: "manual",
    gpuLayers: 12,
  });
});

test("an own value wins over the snapshot for a chat GGUF too", () => {
  assert.deepEqual(
    resolveComparePlacement(
      { gpuMemoryMode: "auto", gpuLayers: 3 },
      shared,
      false,
    ),
    { gpuMemoryMode: "auto", gpuLayers: 3 },
  );
});

test("an unclassified GGUF pane gets the diffusion-safe placement", () => {
  assert.equal(shouldPinDiffusionPlacement(true, false, true), true);
  assert.deepEqual(
    resolveComparePlacement(
      {},
      shared,
      shouldPinDiffusionPlacement(true, false, true),
    ),
    { gpuMemoryMode: "auto", gpuLayers: GPU_LAYERS_AUTO },
  );
});

test("an unclassified GGUF pane cannot inherit a CPU-masking zero", () => {
  assert.deepEqual(
    resolveComparePlacement(
      {},
      { gpuMemoryMode: "manual", gpuLayers: 0 },
      shouldPinDiffusionPlacement(true, false, true),
    ),
    { gpuMemoryMode: "auto", gpuLayers: GPU_LAYERS_AUTO },
  );
});

test("a CLASSIFIED ordinary GGUF still inherits the snapshot", () => {
  assert.equal(shouldPinDiffusionPlacement(true, false, false), false);
  assert.deepEqual(
    resolveComparePlacement(
      {},
      shared,
      shouldPinDiffusionPlacement(true, false, false),
    ),
    { gpuMemoryMode: "manual", gpuLayers: 12 },
  );
});

test("a confirmed diffusion GGUF is pinned however it was classified", () => {
  assert.equal(shouldPinDiffusionPlacement(true, true, false), true);
  assert.equal(shouldPinDiffusionPlacement(true, true, true), true);
});

test("a non-GGUF pane keeps inheriting the snapshot", () => {
  assert.equal(shouldPinDiffusionPlacement(false, undefined, false), false);
  assert.equal(shouldPinDiffusionPlacement(false, undefined, true), false);
});

test("an own split still wins for an unclassified GGUF", () => {
  assert.deepEqual(
    resolveComparePlacement(
      { gpuMemoryMode: "manual", gpuLayers: 6 },
      shared,
      shouldPinDiffusionPlacement(true, false, true),
    ),
    { gpuMemoryMode: "manual", gpuLayers: 6 },
  );
});

test("an inconclusive staged probe stays unknown", () => {
  assert.equal(
    resolveStagedDiffusionClassification(undefined, {
      isDiffusion: false,
      diffusionUnknown: true,
    }),
    undefined,
  );
});

test("a confirmed ordinary GGUF stays a definite false", () => {
  assert.equal(
    resolveStagedDiffusionClassification(undefined, {
      isDiffusion: false,
      diffusionUnknown: false,
    }),
    false,
  );
});

test("a confirmed diffusion GGUF stays a definite true", () => {
  assert.equal(
    resolveStagedDiffusionClassification(undefined, {
      isDiffusion: true,
      diffusionUnknown: false,
    }),
    true,
  );
});

test("an already-known diffusion target short-circuits the probe", () => {
  assert.equal(resolveStagedDiffusionClassification(true, null), true);
});

test("a pending probe is unknown, not ordinary", () => {
  assert.equal(resolveStagedDiffusionClassification(undefined, null), undefined);
  assert.equal(
    resolveStagedDiffusionClassification(undefined, undefined),
    undefined,
  );
});

test("the unknown verdict re-probes and reaches diffusion-safe placement", () => {
  const handedOn = resolveStagedDiffusionClassification(undefined, {
    isDiffusion: false,
    diffusionUnknown: true,
  });
  assert.equal(handedOn, undefined);
  assert.deepEqual(
    resolveComparePlacement({}, shared, shouldPinDiffusionPlacement(true, handedOn, true)),
    { gpuMemoryMode: "auto", gpuLayers: GPU_LAYERS_AUTO },
  );
});

test("an auto diffusion response recovers the standing ask", () => {
  assert.equal(recoverDroppedDiffusionSplit(true, "auto", 20), 20);
});

test("a zero-layer ask is recovered, not treated as absent", () => {
  assert.equal(recoverDroppedDiffusionSplit(true, "auto", 0), 0);
});

test("an applied manual split is authoritative, so nothing is recovered", () => {
  assert.equal(recoverDroppedDiffusionSplit(true, "manual", 20), null);
});

test("no standing ask means nothing to recover", () => {
  assert.equal(recoverDroppedDiffusionSplit(true, "auto", null), null);
  assert.equal(recoverDroppedDiffusionSplit(true, "auto", undefined), null);
});

test("a non-diffusion response never recovers a split", () => {
  assert.equal(recoverDroppedDiffusionSplit(false, "auto", 20), null);
  assert.equal(recoverDroppedDiffusionSplit(undefined, "auto", 20), null);
});

test("an older backend without the field leaves the response unchanged", () => {
  assert.equal(recoverDroppedDiffusionSplit(true, "auto", undefined), null);
});
