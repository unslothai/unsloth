// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { modelPathIdentity } from "../../lib/model-path-identity.ts";
import { explicitFamily } from "../model-picker/components/model-selector/family-override.ts";

export const DEFAULT_GEN = { steps: 9, guidance: 0 };

// Mirrors backend _GENERATION_DEFAULTS order; first match wins.
const MODEL_DEFAULTS: Array<{
  match: string;
  steps: number;
  guidance: number;
}> = [
  { match: "z-image-turbo", steps: 8, guidance: 0 },
  // Keep before "krea": FLUX.1 Krea is not Krea 2.
  { match: "flux.1-krea", steps: 20, guidance: 3.5 },
  { match: "krea-2-raw", steps: 52, guidance: 3.5 },
  { match: "krea-2-base", steps: 52, guidance: 3.5 },
  { match: "krea2-raw", steps: 52, guidance: 3.5 },
  { match: "krea2-base", steps: 52, guidance: 3.5 },
  { match: "flux1-krea", steps: 20, guidance: 3.5 },
  { match: "krea", steps: 8, guidance: 0 },
  { match: "flux.1-schnell", steps: 4, guidance: 0 },
  { match: "flux1-schnell", steps: 4, guidance: 0 },
  { match: "kontext", steps: 20, guidance: 2.5 },
  { match: "flux.1", steps: 20, guidance: 3.5 },
  { match: "flux1", steps: 20, guidance: 3.5 },
  { match: "flux.3-klein-base", steps: 50, guidance: 4 },
  { match: "flux-3-image-klein-base", steps: 50, guidance: 4 },
  { match: "flux3-image-klein-base", steps: 50, guidance: 4 },
  { match: "flux3-klein-base", steps: 50, guidance: 4 },
  { match: "flux.3-klein", steps: 16, guidance: 1 },
  { match: "flux-3-image-klein", steps: 16, guidance: 1 },
  { match: "flux3-image-klein", steps: 16, guidance: 1 },
  { match: "flux3-klein", steps: 16, guidance: 1 },
  { match: "flux.2-klein-base", steps: 20, guidance: 5 },
  { match: "flux.2-klein", steps: 4, guidance: 1 },
  { match: "flux.2-dev", steps: 20, guidance: 4 },
  { match: "qwen-image-2.1-turbo", steps: 8, guidance: 1 },
  { match: "qwen-image-21-turbo", steps: 8, guidance: 1 },
  { match: "qwenimage21-turbo", steps: 8, guidance: 1 },
  { match: "qwenimage21turbo", steps: 8, guidance: 1 },
  { match: "qwen-image-2.1", steps: 25, guidance: 1 },
  { match: "qwen-image-21", steps: 25, guidance: 1 },
  { match: "qwen_image_21", steps: 25, guidance: 1 },
  { match: "qwenimage21", steps: 25, guidance: 1 },
  { match: "qwen-image-layered", steps: 20, guidance: 2.5 },
  { match: "qwen_image_layered", steps: 20, guidance: 2.5 },
  { match: "qwenimagelayered", steps: 20, guidance: 2.5 },
  { match: "qwen-image-edit-2509", steps: 20, guidance: 4 },
  { match: "qwen-image-edit", steps: 40, guidance: 4 },
  { match: "qwen-image-2512", steps: 50, guidance: 4 },
  { match: "qwen-image-flash", steps: 4, guidance: 1 },
  { match: "qwen-image", steps: 20, guidance: 4 },
  { match: "z-image", steps: 25, guidance: 3 },
  { match: "lumina", steps: 50, guidance: 4 },
  // Distilled keys must precede their family's key.
  { match: "hunyuanimage-2.1-distilled", steps: 8, guidance: 3.25 },
  { match: "hunyuanimage2.1-distilled", steps: 8, guidance: 3.25 },
  { match: "hunyuanimage", steps: 50, guidance: 3.25 },
  { match: "anima-turbo", steps: 10, guidance: 1 },
  { match: "chroma1-hd-flash", steps: 16, guidance: 1 },
  { match: "chroma1-flash", steps: 16, guidance: 1 },
  { match: "chroma-flash", steps: 16, guidance: 1 },
  { match: "hidream-i1-dev", steps: 28, guidance: 0 },
  { match: "hidream-i1-fast", steps: 16, guidance: 0 },
  { match: "hidream", steps: 50, guidance: 5 },
  { match: "ideogram-4.6", steps: 12, guidance: 1 },
  { match: "ideogram4.6", steps: 12, guidance: 1 },
  { match: "ideogram", steps: 20, guidance: 7 },
  { match: "minimax-h3-image", steps: 6, guidance: 1 },
  { match: "minimax_h3_image", steps: 6, guidance: 1 },
  { match: "minimaxh3image", steps: 6, guidance: 1 },
  { match: "h3-image", steps: 6, guidance: 1 },
  { match: "moss-image", steps: 25, guidance: 2.5 },
  { match: "moss_image", steps: 25, guidance: 2.5 },
  { match: "mossimage", steps: 25, guidance: 2.5 },
  { match: "kromoss", steps: 25, guidance: 2.5 },
  { match: "sdxl-turbo", steps: 1, guidance: 0 },
  { match: "stable-diffusion-xl", steps: 25, guidance: 7 },
  { match: "sdxl", steps: 25, guidance: 7 },
  // Bare "anima" would match Animagine XL (SDXL).
  { match: "circlestone-labs/anima", steps: 30, guidance: 4 },
  { match: "chroma", steps: 26, guidance: 3.5 },
];

const MAX_STEPS: Readonly<Record<string, number>> = { "minimax-h3-image": 6 };

export function maxStepsFor(family: string | null | undefined): number | null {
  return MAX_STEPS[(family ?? "").trim().toLowerCase()] ?? null;
}

export const STEPS_SLIDER_MAX = 50;
export const STEPS_REQUEST_MAX = 100;

export function stepsSliderMax(modelDefault: number, current: number): number {
  const wanted = Math.max(STEPS_SLIDER_MAX, modelDefault * 2, current);
  return Math.min(STEPS_REQUEST_MAX, Number.isFinite(wanted) ? Math.ceil(wanted) : STEPS_SLIDER_MAX);
}

// Mirrors backend _named_steps: Qwen-Image files with a speed LoRA inside name their steps and run without guidance.
const FEW_STEP_ROWS = new Set(["qwen-image", "qwen-image-edit", "qwen-image-edit-2509", "qwen-image-2512"]);
const NAMED_STEPS = /(?:^|[^0-9.])([1-9]|1[0-6])[-_ ]?step(?:s(?![a-z0-9])|(?![a-z0-9]|[-_ ]?[0-9]))/;

function namedSteps(match: string, id: string): number | null {
  const named = FEW_STEP_ROWS.has(match) ? NAMED_STEPS.exec(id) : null;
  return named ? Number(named[1]) : null;
}

export function defaultsFor(repoId: string): {
  steps: number;
  guidance: number;
} {
  // Mirrors backend name_key_in.
  const fold = (text: string) => text.replace(/[-_.\s]+/g, "-");
  const id = modelPathIdentity(repoId).toLowerCase();
  const folded = fold(id);
  const matched = MODEL_DEFAULTS.find(
    (entry) => id.includes(entry.match) || folded.includes(fold(entry.match)),
  );
  if (!matched) return DEFAULT_GEN;
  const steps = namedSteps(matched.match, id);
  return steps ? { steps, guidance: 1 } : { steps: matched.steps, guidance: matched.guidance };
}

const DEFAULT_SIZES: ReadonlyArray<{ match: string; width: number; height: number }> = [
  { match: "minimax-h3-image", width: 2048, height: 2048 },
];

export function defaultSizeFor(repoId: string): { width: number; height: number } | null {
  const fold = (text: string) => text.replace(/[-_.\s]+/g, "-");
  const id = modelPathIdentity(repoId).toLowerCase();
  const hit = DEFAULT_SIZES.find((entry) => id.includes(entry.match) || fold(id).includes(fold(entry.match)));
  return hit ? { width: hit.width, height: hit.height } : null;
}

// An explicit FLUX.3 pick wins: base and distilled share names.
const FAMILY_NAMES_THE_VARIANT = new Set(["flux.3-klein", "flux.3-klein-base"]);

const DISTILLED_CHECKPOINT_FAMILY: Readonly<Record<string, string>> = {
  "hunyuanimage-2.1-distilled": "hunyuanimage",
  "hunyuanimage2.1-distilled": "hunyuanimage",
  "anima-turbo": "anima",
  "chroma1-hd-flash": "chroma",
  "chroma1-flash": "chroma",
  "chroma-flash": "chroma",
};

function fileNamesOtherCheckpoint(repoId: string, ggufFilename: string): boolean {
  const fold = (text: string) => text.replace(/[-_.\s]+/g, "-");
  const id = modelPathIdentity(repoId).toLowerCase();
  const hit = MODEL_DEFAULTS.find((entry) => id.includes(entry.match) || fold(id).includes(fold(entry.match)));
  const family = hit ? DISTILLED_CHECKPOINT_FAMILY[hit.match] : undefined;
  const file = ggufFilename.split(/[\\/]/).pop()?.toLowerCase() ?? "";
  return family !== undefined && file.includes(family);
}

export function defaultsKeyFor(repoId: string, familyOverride: unknown, ggufFilename?: string | null): string {
  const family = explicitFamily(familyOverride);
  if (family && FAMILY_NAMES_THE_VARIANT.has(family)) return family;
  if (ggufFilename && defaultsFor(ggufFilename) !== DEFAULT_GEN) return ggufFilename;
  if (ggufFilename && fileNamesOtherCheckpoint(repoId, ggufFilename)) return family ?? ggufFilename;
  return defaultsFor(repoId) !== DEFAULT_GEN ? repoId : (family ?? repoId);
}

export function loadedRecipeFor(
  pickDefaults: { steps: number; guidance: number } | null | undefined,
  residentKey: string,
  reported?: { steps?: number; guidance?: number } | null,
): { steps: number; guidance: number } | null {
  if (pickDefaults !== DEFAULT_GEN) return null;
  const resident = residentRecipeFor(residentKey, reported);
  return resident.steps === DEFAULT_GEN.steps && resident.guidance === DEFAULT_GEN.guidance ? null : resident;
}

export function residentRecipeFor(
  residentKey: string,
  reported?: { steps?: number; guidance?: number } | null,
): { steps: number; guidance: number } {
  if (reported && typeof reported.steps === "number" && typeof reported.guidance === "number") {
    return { steps: reported.steps, guidance: reported.guidance };
  }
  return defaultsFor(residentKey);
}

export function residentDefaultsKey(
  repoId: string,
  baseRepo: string | null | undefined,
  resolvedFamily: { value?: unknown; source?: "auto" | "explicit" } | null | undefined,
  ggufFilename?: string | null,
): string {
  return defaultsKeyFor(
    baseRepo ?? repoId,
    resolvedFamily?.source === "explicit" ? resolvedFamily.value : null,
    ggufFilename,
  );
}

export const DEFAULT_RESOLUTION = { width: 1024, height: 1024 } as const;

const NATIVE_CANVAS: Array<{ match: string; width: number; height: number }> = [
  { match: "sdxl-turbo", width: 512, height: 512 },
];

// Smaller canvas so quantised activation-heavy families fit 24 GB; GGUF keeps 1024.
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
  const fold = (text: string) => text.toLowerCase().replace(/[-_.\s]+/g, "-");
  const native = NATIVE_CANVAS.find((entry) =>
    fold(modelPathIdentity(repoId)).includes(fold(entry.match)),
  );
  if (native) {
    return { width: native.width, height: native.height };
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
