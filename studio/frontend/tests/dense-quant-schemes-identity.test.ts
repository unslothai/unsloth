// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import type * as GpuHooks from "../src/hooks/use-gpu-info.ts";
import { normalizeDenseQuantSchemes } from "../src/lib/dense-quant-schemes.ts";
import { normalizeReportedOffloadFitTiers } from "../src/lib/offload-fit-tiers.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const hooks = loadWithStubs<typeof GpuHooks>(
  new URL("../src/hooks/use-gpu-info.ts", import.meta.url),
  {
    react: {
      useState: (initial: unknown) => [
        typeof initial === "function" ? initial() : initial,
        () => {},
      ],
      useEffect: () => {},
      useMemo: (read: () => unknown) => read(),
    },
    "./use-system": { getCachedSystemInfo: () => null },
    "@/lib/media-offers": { mediaAnswerOfPc: (_raw: unknown, slowRows: unknown) => ({ offers: null, slowRows }), normalizeMediaOffers: () => null },
    "@/lib/dense-quant-schemes": { normalizeDenseQuantSchemes },
    "@/lib/offload-fit-tiers": { normalizeReportedOffloadFitTiers },
  },
  { relativePassthrough: true },
);

function snapshot(
  schemes: readonly string[],
  systemRamAvailableGb: number,
): GpuHooks.GpuInfo {
  return {
    available: true,
    budgetKnown: true,
    sharedMemory: false,
    unifiedMemory: false,
    backend: "cuda",
    denseQuantSupported: schemes.length > 0,
    denseQuantSchemes: schemes,
    nvfp4Diffusion: false,
    checkpointQuantFormats: ["fp8"],
    name: "NVIDIA GeForce RTX 4090",
    memoryTotalGb: 24,
    memorySharedGb: 0,
    dedicatedMemoryTotalGb: 24,
    maxDeviceMemoryGb: 24,
    loadDeviceMemoryGb: 24,
    loadDeviceSharedMemory: false,
    loadDeviceSharesHostMemory: false,
    deviceCount: 1,
    cpuCore: 8,
    cpuThread: 16,
    systemRamAvailableGb,
    systemRamAvailableHostGb: systemRamAvailableGb,
    systemRamAvailableKnown: true,
    systemRamTotalGb: 64,
  };
}

test("the premise: each probe normalises a fresh schemes array", () => {
  const reported = ["fp8", "int8"];
  const first = normalizeDenseQuantSchemes(reported);
  const second = normalizeDenseQuantSchemes(reported);
  assert.deepEqual(first, second);
  assert.notEqual(
    first,
    second,
    "a fresh array per probe is what defeats the memo",
  );
});

test("a probe that only moved free RAM keeps the schemes array identity", () => {
  const current = snapshot(normalizeDenseQuantSchemes(["fp8", "int8"]), 31.2);
  const next = snapshot(normalizeDenseQuantSchemes(["fp8", "int8"]), 28.7);
  assert.notEqual(
    current.denseQuantSchemes,
    next.denseQuantSchemes,
    "the probe really did build a new array",
  );

  const held = hooks.withStableSchemes(current, next);

  assert.equal(
    held.denseQuantSchemes,
    current.denseQuantSchemes,
    "the option list memo must not be invalidated by a RAM-only probe",
  );
});

test("the RAM reading the probe refreshed is still published", () => {
  const current = snapshot(normalizeDenseQuantSchemes(["fp8"]), 31.2);
  const next = snapshot(normalizeDenseQuantSchemes(["fp8"]), 28.7);

  const held = hooks.withStableSchemes(current, next);

  assert.equal(held.systemRamAvailableGb, 28.7);
  assert.equal(held.systemRamAvailableHostGb, 28.7);
});

test("a host that really changed its schemes gets the new array", () => {
  const current = snapshot(normalizeDenseQuantSchemes(["fp8", "int8"]), 31.2);
  const next = snapshot(normalizeDenseQuantSchemes(["int8"]), 31.2);

  const held = hooks.withStableSchemes(current, next);

  assert.equal(held.denseQuantSchemes, next.denseQuantSchemes);
  assert.deepEqual(held.denseQuantSchemes, ["int8"]);
});

test("order is part of the identity: schemes are ranked best first", () => {
  const current = snapshot(normalizeDenseQuantSchemes(["fp8", "int8"]), 31.2);
  const next = snapshot(normalizeDenseQuantSchemes(["int8", "fp8"]), 31.2);

  const held = hooks.withStableSchemes(current, next);

  assert.equal(
    held.denseQuantSchemes,
    next.denseQuantSchemes,
    "a reordered ladder names a different best scheme, so it is a real change",
  );
});

test("the first snapshot to arrive is published as-is", () => {
  const cold = snapshot([], 0);
  const warm = snapshot(normalizeDenseQuantSchemes(["fp8"]), 31.2);

  const held = hooks.withStableSchemes(cold, warm);

  assert.equal(held.denseQuantSchemes, warm.denseQuantSchemes);
  assert.deepEqual(held.denseQuantSchemes, ["fp8"]);
});

test("free RAM drifting under 0.25 GiB keeps the published snapshot, so pages do not re-render", () => {
  const current = snapshot(normalizeDenseQuantSchemes(["fp8"]), 31.2);
  const drift = snapshot(normalizeDenseQuantSchemes(["fp8"]), 31.05);
  assert.equal(hooks.nextGpuInfo(current, drift), current);

  const moved = snapshot(normalizeDenseQuantSchemes(["fp8"]), 30.9);
  const published = hooks.nextGpuInfo(current, moved);
  assert.equal(
    published.systemRamAvailableGb,
    30.9,
    "a real move is published",
  );
  assert.equal(published.denseQuantSchemes, current.denseQuantSchemes);

  const otherChange = { ...drift, name: "NVIDIA RTX 6000" };
  assert.equal(hooks.nextGpuInfo(current, otherChange).name, "NVIDIA RTX 6000");
  const knownFlip = { ...drift, systemRamAvailableKnown: false };
  assert.equal(
    hooks.nextGpuInfo(current, knownFlip).systemRamAvailableKnown,
    false,
  );
});

test("a probe that only moved free RAM keeps the checkpoint formats array identity", () => {
  const formats = (reported: readonly string[]) =>
    normalizeDenseQuantSchemes(reported);
  for (const reported of [["fp8"], ["fp8", "nvfp4"], []]) {
    const current = {
      ...snapshot(normalizeDenseQuantSchemes(["fp8"]), 31.2),
      checkpointQuantFormats: formats(reported),
    };
    const next = {
      ...snapshot(normalizeDenseQuantSchemes(["fp8"]), 28.7),
      checkpointQuantFormats: formats(reported),
    };
    assert.notEqual(
      current.checkpointQuantFormats,
      next.checkpointQuantFormats,
    );

    const published = hooks.nextGpuInfo(current, next);

    assert.equal(
      published.systemRamAvailableGb,
      28.7,
      "the RAM move is published",
    );
    assert.equal(
      published.checkpointQuantFormats,
      current.checkpointQuantFormats,
      "Translate's offered models and disk probes must not re-run on a RAM-only probe",
    );
    assert.equal(published.denseQuantSchemes, current.denseQuantSchemes);
  }
});

test("changed checkpoint formats are published, and each list is held on its own", () => {
  const current = {
    ...snapshot(normalizeDenseQuantSchemes(["fp8", "int8"]), 31.2),
    checkpointQuantFormats: normalizeDenseQuantSchemes(["fp8"]),
  };
  const lost = {
    ...snapshot(normalizeDenseQuantSchemes(["fp8", "int8"]), 31.2),
    checkpointQuantFormats: normalizeDenseQuantSchemes([]),
  };
  const held = hooks.withStableSchemes(current, lost);
  assert.equal(held.checkpointQuantFormats, lost.checkpointQuantFormats);
  assert.deepEqual(held.checkpointQuantFormats, []);
  assert.equal(held.denseQuantSchemes, current.denseQuantSchemes);

  const reordered = {
    ...snapshot(normalizeDenseQuantSchemes(["int8"]), 31.2),
    checkpointQuantFormats: normalizeDenseQuantSchemes(["fp8"]),
  };
  const kept = hooks.withStableSchemes(current, reordered);
  assert.equal(kept.denseQuantSchemes, reordered.denseQuantSchemes);
  assert.equal(kept.checkpointQuantFormats, current.checkpointQuantFormats);

  const same = { ...current, systemRamAvailableGb: 20 };
  assert.equal(
    hooks.withStableSchemes(current, same),
    same,
    "nothing to hold: next as-is",
  );
});
