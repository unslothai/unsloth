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

/** The folder in a file's key: `distilled/` and the dev files beside it are two models. A folder per quant is not in the key. */
const modelFolder = ({ quant }: OrderableVariant) => quant.slice(0, quant.lastIndexOf("/") + 1);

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
    const bestOf = (files: readonly T[]) => recommendedQuantForDevice(files, fitOf, preferred, cardGb, tablesStream);
    let pick = preferred;
    if (anyBudget || budgetKnown) {
      // A default that is too large steps down to a smaller file of the same model, to another model only when none runs.
      const sameModel = preferred ? usable.filter((v) => modelFolder(v) === modelFolder(preferred)) : usable;
      pick = bestOf(sameModel) ?? preferred;
      if (sameModel.length < usable.length && (!pick || classifyVariantFitOnCard(fitOf, pick, cardGb) === "oom")) {
        pick = bestOf(usable) ?? pick;
      }
    }
    if (pick) {
      recommended.set(group.key, pick.quant);
    }
  }
  return recommended;
}

/**
 * Downloaded first, then by fit; recommended leads its tier; fits largest first, else smallest.
 * `recommendedLeads`: picture and video models stream what the card cannot hold, so theirs leads whenever it runs,
 * and of the files on the disk those of the same model go first.
 */
export function orderGgufVariantsForPicker<T extends OrderableVariant>(
  groups: readonly GgufVariantPresentationGroup<T>[],
  fitOfVariant: (variant: T) => GgufFitClass,
  recommendedByGroup: ReadonlyMap<string, string>,
  recommendedLeads = false,
): T[] {
  const tierOf = (variant: T, recommended?: T) => {
    const fit = fitOfVariant(variant);
    if (fit === "oom" || (recommendedLeads && isUnusableH3Quant(variant.filename))) {
      return 6;
    }
    const leads = recommendedLeads && variant.quant === recommended?.quant;
    const base = fit === "fits" || leads ? 0 : 1;
    if (!variant.downloaded) return base + 4;
    const otherModel = recommendedLeads && recommended && modelFolder(variant) !== modelFolder(recommended);
    return otherModel ? base + 2 : base;
  };
  return groups.flatMap((group) => {
    const recommendedQuant = recommendedByGroup.get(group.key);
    const recommended = group.variants.find((variant) => variant.quant === recommendedQuant);
    return [...group.variants].sort((a, b) => {
      const aTier = tierOf(a, recommended);
      const bTier = tierOf(b, recommended);
      if (aTier !== bTier) {
        return aTier - bTier;
      }
      const aIsRec = a.quant === recommendedQuant;
      const bIsRec = b.quant === recommendedQuant;
      if (aIsRec !== bIsRec) {
        return aIsRec ? -1 : 1;
      }
      const fitsInGpu = aTier < 6 && aTier % 2 === 0;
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
