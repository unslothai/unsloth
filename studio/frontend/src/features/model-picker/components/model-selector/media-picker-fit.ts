// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { GgufFitClass } from "../../../../lib/gguf-fit.ts";
import type { VramFitStatus } from "../../../../lib/vram.ts";
import {
  artifactForRepoId,
  curatedArtifactFit,
  metOffloadTierRamGb,
  metSharedMemoryTier,
  type CatalogGroup,
  type DeviceBudget,
} from "./model-catalog.ts";

export type PickerFitStatus = GgufFitClass | VramFitStatus | "offload";

/** No verdict while the one it would get depends on what the backend has not answered yet. */
export function curatedPickerFit(
  repoId: string,
  catalog: CatalogGroup[],
  budget: DeviceBudget,
) {
  const fit = settledPickerFit(repoId, catalog, budget);
  if (!fit || budget.mediaCapabilitiesPending !== true) return fit;
  const capable = settledPickerFit(repoId, catalog, {
    ...budget,
    denseQuantSchemes: ["int8", "fp8"],
    quantisedStreaming: true,
  });
  return capable && capable.status !== fit.status
    ? { ...capable, status: null, ramGb: undefined }
    : fit;
}

/** Listing offloadable media keeps Auto's pick; a host pool is never a second allowance. */
function settledPickerFit(
  repoId: string,
  catalog: CatalogGroup[],
  budget: DeviceBudget,
) {
  const fit = curatedArtifactFit(repoId, catalog, budget);
  if (!fit) return undefined;
  const hit = artifactForRepoId(repoId, catalog);
  const group = hit?.group;
  const media = group?.scope === "image" || group?.scope === "video";
  // Measured tiers carry a minimum resident GPU footprint that host RAM cannot replace.
  const tiered = Boolean(hit?.artifact.offloadFitTiers?.length);
  // No GPU: the load runs from RAM, there is nothing to offload from.
  if (!media || fit.sizeGb == null || budget.gpuGb <= 0) {
    return { ...fit, status: fit.fits ? null : ("exceeds" as const) };
  }
  const ramGb = budget.hostPooledMemory ? 0 : Math.max(0, budget.systemRamGb);
  const deviceGb = Math.max(0, budget.gpuGb) + ramGb;
  // Reserve working memory using the catalog's existing 70% allowance.
  const allowanceGb = deviceGb * 0.7;
  const withinPool = fit.sizeGb <= allowanceGb;
  const measuredRamGb = hit ? metOffloadTierRamGb(hit.artifact, budget) : undefined;
  const fits = tiered
    ? fit.fits &&
      (!budget.hostPooledMemory || withinPool || (hit != null && metSharedMemoryTier(hit.artifact, budget)))
    : (!budget.hostPooledMemory && (fit.fits || measuredRamGb != null)) || withinPool;
  const offloads = fits && ramGb > 0 && fit.sizeGb > budget.gpuGb * 0.7;
  const status = !fits ? ("exceeds" as const) : offloads ? ("offload" as const) : null;
  // A tiered row's size is its bf16 download; what an offloaded load asks of this PC is the tier's free RAM.
  if (tiered) return { ...fit, fits, status, ramGb: status === "offload" ? measuredRamGb : undefined };
  return {
    ...fit,
    fits,
    allowanceGb,
    deviceGb,
    device: ramGb > 0 ? ("GPU + RAM" as const) : ("GPU" as const),
    status,
  };
}

export function mediaGgufPickerStatus(fit: GgufFitClass): PickerFitStatus {
  return fit === "partial" ? "offload" : fit === "oom" ? "exceeds" : fit;
}
