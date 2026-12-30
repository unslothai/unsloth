// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { modelPathIdentity } from "../../lib/model-path-identity.ts";
import {
  IMAGE_DEFAULT_GEN,
  defaultSizeFor,
  imageDefaultsFor,
  imageDefaultsKeyFor,
  isGuessedImageRecipe,
} from "../media-catalog/recipes.ts";

export {
  defaultSizeFor,
  IMAGE_DEFAULT_GEN as DEFAULT_GEN,
  imageDefaultsFor as defaultsFor,
  imageDefaultsKeyFor as defaultsKeyFor,
};

const MAX_STEPS: Readonly<Record<string, number>> = { "minimax-h3-image": 6 };

export function maxStepsFor(family: string | null | undefined): number | null {
  return MAX_STEPS[(family ?? "").trim().toLowerCase()] ?? null;
}

export const STEPS_SLIDER_MAX = 50;
export const STEPS_REQUEST_MAX = 100;

export function stepsSliderMax(modelDefault: number, current: number): number {
  const wanted = Math.max(STEPS_SLIDER_MAX, modelDefault * 2, current);
  return Math.min(
    STEPS_REQUEST_MAX,
    Number.isFinite(wanted) ? Math.ceil(wanted) : STEPS_SLIDER_MAX,
  );
}

export function loadedRecipeFor(
  pickDefaults: { steps: number; guidance: number } | null | undefined,
  residentKey: string,
  reported?: { steps?: number; guidance?: number } | null,
  fromHeader = false,
): { steps: number; guidance: number } | null {
  if (!pickDefaults) return null;
  const resident = residentRecipeFor(residentKey, reported);
  if (!isGuessedImageRecipe(pickDefaults)) {
    return fromHeader &&
      (resident.steps !== pickDefaults.steps || resident.guidance !== pickDefaults.guidance)
      ? resident
      : null;
  }
  return resident.steps === IMAGE_DEFAULT_GEN.steps &&
    resident.guidance === IMAGE_DEFAULT_GEN.guidance
    ? null
    : resident;
}

export function residentRecipeFor(
  residentKey: string,
  reported?: { steps?: number; guidance?: number } | null,
): { steps: number; guidance: number } {
  if (
    reported &&
    typeof reported.steps === "number" &&
    typeof reported.guidance === "number"
  ) {
    return { steps: reported.steps, guidance: reported.guidance };
  }
  return imageDefaultsFor(residentKey);
}

export function storedRecipeIsChosen(stored: { steps: number; guidance: number }): boolean {
  return stored.steps !== IMAGE_DEFAULT_GEN.steps || stored.guidance !== IMAGE_DEFAULT_GEN.guidance;
}

export function residentDefaultsKey(
  repoId: string,
  baseRepo: string | null | undefined,
  resolvedFamily:
    | { value?: unknown; source?: "auto" | "explicit" }
    | null
    | undefined,
  ggufFilename?: string | null,
): string {
  return imageDefaultsKeyFor(
    baseRepo ?? repoId,
    resolvedFamily?.source === "explicit" ? resolvedFamily.value : null,
    ggufFilename,
  );
}

export const DEFAULT_RESOLUTION = { width: 1024, height: 1024 } as const;

const QUANTISED_CANVAS: Array<{
  match: string;
  schemes: readonly string[];
  width: number;
  height: number;
}> = [
  {
    match: "qwen-image-2.1",
    schemes: ["fp8", "fp8_dynamic", "int8", "nvfp4"],
    width: 512,
    height: 512,
  },
];

export function resolutionFor(
  repoId: string,
  build: {
    modelKind?: string | null;
    transformerQuant?: string | null;
    transformerQuantSource?: string | null;
    defaultSize?: { width: number; height: number } | null;
  },
): { width: number; height: number } {
  if (build.defaultSize) {
    return { width: build.defaultSize.width, height: build.defaultSize.height };
  }
  const familySize = defaultSizeFor(repoId);
  if (familySize) {
    return familySize;
  }
  if ((build.modelKind ?? "").toLowerCase() === "gguf") {
    return DEFAULT_RESOLUTION;
  }
  const scheme = (build.transformerQuant ?? "")
    .toLowerCase()
    .replace(/-/g, "_");
  if (!scheme) {
    return DEFAULT_RESOLUTION;
  }
  if ((build.transformerQuantSource ?? "").toLowerCase() === "auto") {
    return DEFAULT_RESOLUTION;
  }
  const id = modelPathIdentity(repoId).toLowerCase();
  const matched = QUANTISED_CANVAS.find(
    (entry) => id.includes(entry.match) && entry.schemes.includes(scheme),
  );
  return matched
    ? { width: matched.width, height: matched.height }
    : DEFAULT_RESOLUTION;
}

interface PictureSize {
  width: number;
  height: number;
}

/** fromLoad: the loaded model named this size. */
export interface PageSize extends PictureSize {
  fromLoad: boolean;
}

export function sameSize(a: PictureSize | null | undefined, b: PictureSize | null | undefined): boolean {
  return a != null && b != null && a.width === b.width && a.height === b.height;
}

/** Only a page-set size moves: to the load's named size, or back to usual after a CPU load lowered it. */
export function startSizeAfterPick(
  current: PictureSize,
  page: PageSize | null,
  named: PictureSize | null | undefined,
  usual: PictureSize,
): PageSize | null {
  if (page === null || !sameSize(page, current)) return null;
  const next = named ?? (page.fromLoad ? usual : null);
  if (next === null || sameSize(next, current)) return null;
  return { width: next.width, height: next.height, fromLoad: named != null };
}
