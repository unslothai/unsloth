// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type GgufFitClass, type GgufVariantSizes, classifyVariantFitOnCard } from "../../../../lib/gguf-fit.ts";
import { classifyMediaGgufFit } from "./model-catalog.ts";
import { pickerOrderedGgufVariants } from "./variant-order.ts";
import { isUnusableH3Quant } from "./variant-presentation.ts";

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
  /** Set where only Vulkan reaches the card; 0 when its size is unread. */
  vulkanCardGb?: number;
}

/** The card of a PC whose pictures are drawn through Vulkan alone; undefined anywhere else. */
export function vulkanMediaCardGb(
  gpu: { imageGgufVulkan?: boolean },
  vulkanGpu: { largestCardMemoryGb?: number },
  isMac: boolean,
): number | undefined {
  return gpu.imageGgufVulkan === true && !isMac ? (vulkanGpu.largestCardMemoryGb ?? 0) : undefined;
}

/** The file an image or video GGUF repository is offered with on this PC: the first one of its list, marked Recommended there. */
export function leadingMediaGguf<
  T extends GgufVariantSizes & { filename: string; quant: string; downloaded?: boolean },
>(
  repoId: string,
  variants: readonly T[],
  defaultVariant: string | null,
  image: boolean,
  host: MediaGgufHost,
  /** MiniMax-H3: a file on the disk for the other task goes before a download. */
  anyTask = false,
): T | null {
  const anyBudget = host.gpuGb > 0 || host.systemRamGb > 0;
  const fitOf = (bytes: number) => mediaGgufFit(bytes, host);
  const { ordered } = pickerOrderedGgufVariants(variants, defaultVariant, {
    fitOf,
    anyBudget,
    budgetKnown: host.budgetKnown,
    cardGb: 0,
    hostQuantLadder: usesHostQuantLadder(image, host.isMac, host.gpuGb),
    ladderFitOf: (bytes) =>
      classifyMediaGgufFit(bytes, host.gpuGb, mediaRamBudgetGb(host.systemRamGb, host.hostPooledMemory)),
    largestGb: host.largestMediaGb,
    vulkanCardGb: host.vulkanCardGb,
    repoId,
    recommendedLeads: true,
  });
  const onDisk = anyTask
    ? ordered.find(
        (file) =>
          file.downloaded && !isUnusableH3Quant(file.filename) && classifyVariantFitOnCard(fitOf, file, 0) !== "oom",
      )
    : undefined;
  return onDisk ?? ordered[0] ?? null;
}
