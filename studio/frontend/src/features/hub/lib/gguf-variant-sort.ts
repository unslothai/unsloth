// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { GgufVariantDetail } from "@/features/hub/inventory";
import { formatBytes } from "@/features/hub/lib/format";
import { ggufVariantsMatch } from "@/features/hub/lib/model-identity";
import {
  type GgufFitInput,
  classifyGgufFit,
  classifyGgufVariantFit,
  ggufVariantFitSizeBytes,
  ggufVariantLookupTableBytes,
} from "@/lib/gguf-fit";

export function ggufVariantDisplayLabel(
  variant: Pick<GgufVariantDetail, "display_label" | "quant">,
): string {
  return variant.display_label?.trim() || variant.quant;
}

export function ggufVariantDownloadSizeBytes(
  variant: Pick<GgufVariantDetail, "download_size_bytes" | "size_bytes">,
): number {
  return variant.download_size_bytes ?? variant.size_bytes;
}

type GgufVariantTransfer = Pick<
  GgufVariantDetail,
  "download_size_bytes" | "size_bytes" | "download_remaining_bytes" | "partial" | "downloaded"
>;

export function ggufVariantTransferBytes(variant: GgufVariantTransfer): number {
  const total = ggufVariantDownloadSizeBytes(variant);
  if (variant.downloaded && !variant.partial) return total;
  const remaining = variant.download_remaining_bytes;
  return typeof remaining === "number" && remaining >= 0 ? remaining : total;
}

export function ggufVariantTransferLabel(variant: GgufVariantTransfer): string {
  const label = formatBytes(ggufVariantTransferBytes(variant));
  return variant.partial ? `${label} left` : label;
}

export function ggufVariantFitRank(
  variant: GgufVariantDetail,
  resources: GgufFitInput,
): number {
  let fit = classifyGgufVariantFit(variant, resources);
  if (fit === "streamed" && resources.unifiedLoadBudgetGb != null) {
    // Shared memory keeps each quant's large table on disk, so rank by the rest.
    fit = classifyGgufFit(
      ggufVariantFitSizeBytes(variant) - ggufVariantLookupTableBytes(variant),
      resources,
    );
  }
  switch (fit) {
    case "fits":
      return 0;
    case "marginal":
      return 1;
    case "partial":
    case "ram":
    case "streamed":
      return 2;
    default:
      return 3;
  }
}

export function compareGgufVariantFitAndSize(
  a: GgufVariantDetail,
  b: GgufVariantDetail,
  resources: GgufFitInput,
): number {
  const aFit = ggufVariantFitRank(a, resources);
  const bFit = ggufVariantFitRank(b, resources);
  if (aFit !== bFit) return aFit - bFit;
  return aFit === 3 ? a.size_bytes - b.size_bytes : b.size_bytes - a.size_bytes;
}

export function ggufVariantDownloadStatusRank(
  variant: GgufVariantDetail,
): number {
  if (variant.downloaded) return 0;
  if (variant.partial) return 1;
  return 2;
}

export function sortDownloadableGgufVariants(
  variants: readonly GgufVariantDetail[],
  resources: GgufFitInput & { defaultVariant?: string | null },
): GgufVariantDetail[] {
  // Until /api/system has answered, every quant looks too large and the smallest would lead.
  const memoryKnown = [resources.gpuGb, resources.systemRamGb, resources.audioCppCardGb].some(
    (gb) => (gb ?? 0) > 0,
  );
  const isDefault = (variant: GgufVariantDetail) =>
    Boolean(resources.defaultVariant) &&
    ggufVariantsMatch(variant.quant, resources.defaultVariant);
  return [...variants].sort((a, b) => {
    const statusDelta =
      ggufVariantDownloadStatusRank(a) - ggufVariantDownloadStatusRank(b);
    if (statusDelta !== 0) return statusDelta;
    if (!memoryKnown) {
      const defaultDelta = Number(isDefault(b)) - Number(isDefault(a));
      return defaultDelta || b.size_bytes - a.size_bytes;
    }
    return compareGgufVariantFitAndSize(a, b, resources);
  });
}

export function sortLocalGgufVariants(
  variants: readonly GgufVariantDetail[],
  options: GgufFitInput & {
    defaultVariant?: string | null;
  },
): GgufVariantDetail[] {
  const defaultVariant = options.defaultVariant?.trim();
  return [...variants].sort((a, b) => {
    if (defaultVariant) {
      const aDefault = ggufVariantsMatch(a.quant, defaultVariant);
      const bDefault = ggufVariantsMatch(b.quant, defaultVariant);
      if (aDefault !== bDefault) return aDefault ? -1 : 1;
    }
    return compareGgufVariantFitAndSize(a, b, options);
  });
}

export function resolveLocalGgufVariant<T extends { quant: string }>(
  variants: readonly T[] | null | undefined,
  options: {
    selectedVariant?: string | null;
    activeVariant?: string | null;
    defaultVariant?: string | null;
  },
): T | null {
  if (!variants || variants.length === 0) {
    return null;
  }
  for (const candidate of [
    options.selectedVariant,
    options.activeVariant,
    options.defaultVariant,
  ]) {
    if (!candidate?.trim()) {
      continue;
    }
    const match = variants.find((variant) =>
      ggufVariantsMatch(variant.quant, candidate),
    );
    if (match) {
      return match;
    }
  }
  return variants[0] ?? null;
}

// An update's merged row mixes two revisions; the memory bar needs the cached row.
export function localGgufMemoryBarVariant<T extends { quant: string }>(
  selected: (T & { update_available?: boolean }) | null,
  localVariants: readonly T[] | null | undefined,
): T | null {
  if (!selected?.update_available) {
    return selected;
  }
  return (
    localVariants?.find((variant) =>
      ggufVariantsMatch(variant.quant, selected.quant),
    ) ?? selected
  );
}
