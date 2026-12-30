// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type GgufFitClass,
  type GgufVariantSizes,
  classifyVariantFitOnCard,
} from "../../../../lib/gguf-fit.ts";
import {
  hostImageQuantPick,
  recommendedQuantForDevice,
} from "./model-catalog.ts";
import {
  type GgufVariantPresentationGroup,
  groupGgufVariantsForPicker,
  isUnusableH3Quant,
  preferredGgufVariantByGroup,
} from "./variant-presentation.ts";

type OrderableVariant = GgufVariantSizes & {
  filename: string;
  quant: string;
  display_label?: string | null;
  downloaded?: boolean;
};

export function recommendedQuantByGroup<T extends OrderableVariant>(
  groups: readonly GgufVariantPresentationGroup<T>[],
  defaultVariant: string | null,
  {
    fitOf,
    anyBudget,
    budgetKnown,
    cardGb,
    hostQuantLadder = false,
    vulkanCardGb,
    largestGb,
    ladderFitOf = fitOf,
    repoId = null,
    tablesStream = false,
  }: {
    fitOf: (sizeBytes: number) => GgufFitClass;
    anyBudget: boolean;
    budgetKnown: boolean;
    cardGb: number;
    /** CPU-only or Mac image GGUFs start from the accuracy-first ladder. */
    hostQuantLadder?: boolean;
    vulkanCardGb?: number;
    largestGb?: number;
    ladderFitOf?: (sizeBytes: number) => GgufFitClass;
    repoId?: string | null;
    tablesStream?: boolean;
  },
): Map<string, string> {
  const preferredByGroup = preferredGgufVariantByGroup(groups, defaultVariant);
  const recommended = new Map<string, string>();
  for (const group of groups) {
    const usable = group.variants.filter((variant) => !isUnusableH3Quant(variant.filename));
    if (largestGb !== undefined && usable.every((v) => classifyVariantFitOnCard(fitOf, v, cardGb) === "oom")) continue;
    const ladderPick =
      hostQuantLadder && anyBudget ? hostImageQuantPick(usable, ladderFitOf, repoId, vulkanCardGb, largestGb) : null;
    const preferred = ladderPick ?? usable.find((variant) => variant === preferredByGroup.get(group.key)) ?? null;
    const pick =
      !anyBudget && !budgetKnown
        ? preferred
        : (recommendedQuantForDevice(
            usable,
            fitOf,
            preferred,
            cardGb,
            tablesStream,
          ) ?? preferred);
    if (pick) {
      recommended.set(group.key, pick.quant);
    }
  }
  return recommended;
}

/**
 * Downloaded first, then by fit; recommended leads its tier; fits largest first, else smallest.
 * `recommendedLeads`: a picture or video model streams what the card cannot hold, so its recommended file leads whenever it runs.
 */
export function orderGgufVariantsForPicker<T extends OrderableVariant>(
  groups: readonly GgufVariantPresentationGroup<T>[],
  fitOfVariant: (variant: T) => GgufFitClass,
  recommendedByGroup: ReadonlyMap<string, string>,
  recommendedLeads = false,
): T[] {
  const tierOf = (variant: T, recommended?: string) => {
    const fit = fitOfVariant(variant);
    if (fit === "oom" || (recommendedLeads && isUnusableH3Quant(variant.filename))) {
      return 4;
    }
    const leads = recommendedLeads && variant.quant === recommended;
    const base = fit === "fits" || leads ? 0 : 1;
    return variant.downloaded ? base : base + 2;
  };
  return groups.flatMap((group) => {
    const recommended = recommendedByGroup.get(group.key);
    return [...group.variants].sort((a, b) => {
      const aTier = tierOf(a, recommended);
      const bTier = tierOf(b, recommended);
      if (aTier !== bTier) {
        return aTier - bTier;
      }
      const aIsRec = a.quant === recommended;
      const bIsRec = b.quant === recommended;
      if (aIsRec !== bIsRec) {
        return aIsRec ? -1 : 1;
      }
      const fitsInGpu = aTier === 0 || aTier === 2;
      return fitsInGpu
        ? b.size_bytes - a.size_bytes
        : a.size_bytes - b.size_bytes;
    });
  });
}

export function pickerOrderedGgufVariants<T extends OrderableVariant>(
  variants: readonly T[],
  defaultVariant: string | null,
  budget: {
    fitOf: (sizeBytes: number) => GgufFitClass;
    anyBudget: boolean;
    budgetKnown: boolean;
    cardGb: number;
    hostQuantLadder?: boolean;
    vulkanCardGb?: number;
    largestGb?: number;
    ladderFitOf?: (sizeBytes: number) => GgufFitClass;
    repoId?: string | null;
    tablesStream?: boolean;
    recommendedLeads?: boolean;
  },
): { ordered: T[]; recommended: ReadonlySet<string> } {
  const groups = groupGgufVariantsForPicker(variants);
  const recommendedByGroup = recommendedQuantByGroup(
    groups,
    defaultVariant,
    budget,
  );
  const ordered = orderGgufVariantsForPicker(
    groups,
    (variant) => classifyVariantFitOnCard(budget.fitOf, variant, budget.cardGb),
    recommendedByGroup,
    budget.recommendedLeads,
  );
  return { ordered, recommended: new Set(recommendedByGroup.values()) };
}
