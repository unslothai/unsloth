// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { GgufFitClass, GgufVariantSizes } from "../../../../lib/gguf-fit.ts";
import { classifyMediaGgufFit } from "./model-catalog.ts";
import { pickerOrderedGgufVariants } from "./variant-order.ts";

/** Zero on a host pool, where offload frees nothing. */
export function mediaRamBudgetGb(systemRamGb: number, hostPooled: boolean): number {
  return hostPooled ? 0 : systemRamGb;
}

export function mediaGgufFit(
  sizeBytes: number,
  {
    gpuGb = 0,
    systemRamGb = 0,
    hostPooledMemory,
    budgetKnown,
    largestMediaGb,
  }: {
    gpuGb?: number;
    systemRamGb?: number;
    hostPooledMemory: boolean;
    budgetKnown: boolean;
    largestMediaGb?: number;
  },
): GgufFitClass {
  // A known zero budget (e.g. Vulkan) means OOM, distinct from not probed yet.
  if (!(gpuGb > 0 || systemRamGb > 0)) return budgetKnown ? "oom" : "fits";
  return classifyMediaGgufFit(sizeBytes, gpuGb, mediaRamBudgetGb(systemRamGb, hostPooledMemory), largestMediaGb);
}

export function usesHostQuantLadder(imageLoad: boolean, hostIsMac: boolean, gpuGb?: number): boolean {
  return imageLoad && (hostIsMac || !((gpuGb ?? 0) > 0));
}

export interface MediaGgufHost {
  gpuGb: number;
  systemRamGb: number;
  hostPooledMemory: boolean;
  budgetKnown: boolean;
  largestMediaGb?: number;
  isMac: boolean;
}

/** The file an image or video GGUF repository is offered with on this PC: the first one of its list. */
export function leadingMediaGguf<
  T extends GgufVariantSizes & { filename: string; quant: string; downloaded?: boolean },
>(
  repoId: string,
  variants: readonly T[],
  defaultVariant: string | null,
  image: boolean,
  host: MediaGgufHost,
): T | null {
  const anyBudget = host.gpuGb > 0 || host.systemRamGb > 0;
  const { ordered } = pickerOrderedGgufVariants(variants, defaultVariant, {
    fitOf: (bytes) => mediaGgufFit(bytes, host),
    anyBudget,
    budgetKnown: host.budgetKnown,
    cardGb: 0,
    hostQuantLadder: usesHostQuantLadder(image, host.isMac, host.gpuGb),
    repoId,
  });
  return ordered[0] ?? null;
}
