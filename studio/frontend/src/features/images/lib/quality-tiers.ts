// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { MAX_DIM, matchSourceSize, type SizeLimits } from "../image-size.ts";

export interface QualityTier {
  id: "draft" | "recommended" | "detailed";
  label: string;
  steps: number;
  guidance: number;
  area: number;
}

export interface TierSettings {
  width: number;
  height: number;
  steps: number;
  guidance: number;
}

const FEWEST_HALVED_STEPS = 12;
const DRAFT_AREA = 0.5625;

export function qualityTiers(recommended: TierSettings, maxSteps: number): QualityTier[] {
  const { steps, guidance } = recommended;
  const area = recommended.width * recommended.height;
  const detailed = Math.min(maxSteps, Math.round(steps * 1.5));
  return [
    {
      id: "draft",
      label: "Draft",
      steps: steps <= FEWEST_HALVED_STEPS ? steps : Math.round(steps / 2),
      guidance,
      area: area * DRAFT_AREA,
    },
    { id: "recommended", label: "Recommended", steps, guidance, area },
    ...(guidance <= 1 || steps <= FEWEST_HALVED_STEPS || detailed <= steps ? [] : [{ id: "detailed" as const, label: "Detailed", steps: detailed, guidance, area }]),
  ];
}

export const sameArea = (a: number, b: number) => Math.abs(a / b - 1) < 0.06;

type Size = Pick<TierSettings, "width" | "height">;

export function draftEnhancement(draft: Size, full: Size, limits: SizeLimits): { factor: number; resize?: Size } {
  // Balance opposite rounding errors. Only refit the source if one scale can't hit both grid cells.
  const cap = Math.min(MAX_DIM, limits.maxSide) / Math.max(draft.width, draft.height);
  const factor = Math.max(1, Math.min(4, cap, (full.width + full.height) / (draft.width + draft.height)));
  const fits = (side: number, target: number) =>
    Math.abs(Math.round(side * factor) - target) < Math.min(16, limits.multiple) / 2;
  if (fits(draft.width, full.width) && fits(draft.height, full.height)) return { factor };
  const scale = Math.sqrt(DRAFT_AREA);
  return {
    factor: 1 / scale,
    resize: { width: Math.round(full.width * scale), height: Math.round(full.height * scale) },
  };
}

export const sizeChanged = (now: Size, start: Size, saved: boolean) =>
  saved
    ? now.width !== start.width || now.height !== start.height
    : !sameArea(now.width * now.height, start.width * start.height);

export function tierSettings(tier: QualityTier, current: TierSettings, limits: SizeLimits): TierSettings {
  const { steps, guidance } = tier;
  if (sameArea(current.width * current.height, tier.area)) return { ...current, steps, guidance };
  return { ...matchSourceSize(current.width, current.height, Math.sqrt(tier.area), limits), steps, guidance };
}

export function activeTier(tiers: readonly QualityTier[], current: TierSettings): QualityTier["id"] | null {
  return (
    tiers.find(
      (t) =>
        t.steps === current.steps &&
        t.guidance === current.guidance &&
        sameArea(current.width * current.height, t.area),
    )?.id ?? null
  );
}

export function draftSettings(full: TierSettings, limits: SizeLimits): TierSettings {
  const area = full.width * full.height * DRAFT_AREA;
  return {
    ...matchSourceSize(full.width, full.height, Math.sqrt(area), limits),
    steps: full.steps <= FEWEST_HALVED_STEPS ? full.steps : Math.round(full.steps / 2),
    guidance: full.guidance,
  };
}
