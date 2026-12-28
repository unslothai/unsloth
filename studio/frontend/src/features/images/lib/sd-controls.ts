// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


export interface SdControlsCapability {
  prompt_weighting?: boolean;
  clip_skip?: {
    min: number;
    max: number;
    default: number;
    same_as_default_through?: number;
  } | null;
  cfg_rescale?: {
    min: number;
    max: number;
    default: number;
    recommended?: number | null;
  } | null;
  variation_seed?: boolean;
  vary_strength?: number;
  prediction_type?: string | null;
}

export interface SdControlsChoice {
  promptWeighting: boolean;
  clipSkip: number;
  cfgRescale: number;
  // Empty = a random variation seed per Generate.
  variationSeed: string;
  variationStrength: number;
}

export const DEFAULT_SD_CONTROLS: SdControlsChoice = {
  promptWeighting: true,
  clipSkip: 1,
  cfgRescale: 0,
  variationSeed: "",
  variationStrength: 0,
};

export const FALLBACK_VARY_STRENGTH = 0.15;

export interface SdControlsRequest {
  prompt_weighting?: boolean;
  clip_skip?: number;
  cfg_rescale?: number;
  variation_seed?: number;
  variation_strength?: number;
}

export function randomVariationSeed(): number {
  return Math.floor(Math.random() * 2 ** 32);
}

export function parseVariationSeed(text: string): number | null {
  const trimmed = text.trim();
  if (!trimmed) return null;
  const n = Number(trimmed);
  return Number.isInteger(n) && n >= 0 && n < 2 ** 32 ? n : null;
}

/** variation / rescale: pass false on image-conditioned / ControlNet runs, or the backend 400s. */
export function sdControlsRequestFields(
  capability: SdControlsCapability | null | undefined,
  choice: SdControlsChoice,
  variationSeed?: number | null,
  variation = true,
  rescale = true,
): SdControlsRequest {
  if (!capability) return {};
  const out: SdControlsRequest = {};
  if (capability.prompt_weighting && !choice.promptWeighting)
    out.prompt_weighting = false;
  const clip = capability.clip_skip;
  if (clip && choice.clipSkip > 1)
    out.clip_skip = Math.min(Math.round(choice.clipSkip), clip.max);
  const rescaleCap = capability.cfg_rescale;
  if (rescale && rescaleCap && choice.cfgRescale > 0) {
    out.cfg_rescale = Math.min(choice.cfgRescale, rescaleCap.max);
  }
  if (variation && capability.variation_seed && choice.variationStrength > 0) {
    out.variation_strength = Math.min(choice.variationStrength, 1);
    const seed = variationSeed ?? parseVariationSeed(choice.variationSeed);
    if (seed !== null && seed !== undefined) out.variation_seed = seed;
  }
  return out;
}

export function varyChoice(
  capability: SdControlsCapability | null | undefined,
  choice: SdControlsChoice,
  variationSeed: number = randomVariationSeed(),
): SdControlsChoice {
  return {
    ...choice,
    variationSeed: String(variationSeed),
    variationStrength: capability?.vary_strength ?? FALLBACK_VARY_STRENGTH,
  };
}

export function canVaryImage(
  image: { model?: string | null; workflow?: string | null },
  loadedModel: string | null,
): boolean {
  const workflow = image.workflow ?? "txt2img";
  if (workflow !== "txt2img" && workflow !== "create") return false;
  return !image.model || image.model === loadedModel;
}

type VaryBuild = {
  engine?: string | null;
  model_kind?: string | null;
  gguf_filename?: string | null;
  transformer_quant?: string | null;
  text_encoder_quant?: string | null;
  attention_backend?: string | null;
  transformer_cache?: string | null;
  baked_loras?: string[] | null;
  lora_slots?: number | null;
};
const VARY_BUILD_KEYS = [
  "engine",
  "model_kind",
  "gguf_filename",
  "transformer_quant",
  "text_encoder_quant",
  "attention_backend",
  "transformer_cache",
] as const;
// Baked adapters compare as a set; absent reads as none.
const bakedKey = (b: VaryBuild) => [...new Set(b.baked_loras ?? [])].sort().join("\n");

/** Unverifiable records (no engine or schema_version) are blocked, not guessed. */
export function varyBuildMismatch(image: VaryBuild & { schema_version?: number | null }, loaded: VaryBuild): string | null {
  if (!image.schema_version || !image.engine)
    return "This image does not record which engine and build made it, so Vary cannot check it matches the current load.";
  const differs: string[] = VARY_BUILD_KEYS.filter((k) => (image[k] ?? null) !== (loaded[k] ?? null));
  // A load with LoRA slots puts the image's LoRAs back in place of the ones another request left there.
  const baked = image.baked_loras?.length ?? 0;
  const returns = baked > 0 && baked <= (loaded.lora_slots ?? 0);
  if (!returns && bakedKey(image) !== bakedKey(loaded)) differs.push("baked_loras");
  return differs.length
    ? `This image came from a different build (${differs.map((k) => k.replace(/_/g, " ")).join(", ")}) than the current load, so the same seed would not give a nearby image. Load that build to vary it.`
    : null;
}

export function varyBlockedReason(
  image: VaryBuild & {
    schema_version?: number | null;
    loras?: string[] | null;
    prompt_weighting?: boolean | null;
    clip_skip?: number | null;
    cfg_rescale?: number | null;
    variation_strength?: number | null;
  },
  loraCapable: boolean,
  capability: SdControlsCapability | null | undefined,
  loaded: VaryBuild,
): string | null {
  const build = varyBuildMismatch(image, loaded);
  if (build) return build;
  // A seed blended with a variation seed cannot be reproduced by one seed.
  if (image.variation_strength)
    return "This image already used a variation seed, so Vary cannot start from its noise. Restore it and change the variation seed instead.";
  const missing: string[] = [];
  if (image.loras?.length && !loraCapable) missing.push("its LoRAs");
  if (image.prompt_weighting === false && !capability?.prompt_weighting) missing.push("prompt weighting off");
  if ((image.clip_skip ?? 1) > (capability?.clip_skip?.max ?? 1)) missing.push(`CLIP skip ${image.clip_skip}`);
  if (image.cfg_rescale && !capability?.cfg_rescale) missing.push(`CFG rescale ${image.cfg_rescale}`);
  return missing.length
    ? `The current load cannot apply ${missing.join(", ")} from this image's recipe, so Vary would not match it.`
    : null;
}

export function sdControlsNotRestored(
  image: {
    clip_skip?: number | null;
    cfg_rescale?: number | null;
    variation_seed?: number | null;
    variation_strength?: number | null;
  },
  capability: SdControlsCapability | null | undefined,
): string[] {
  const out: string[] = [];
  const clipSkip = image.clip_skip ?? 1;
  const clipMax = capability?.clip_skip?.max;
  if (clipSkip > 1) {
    if (clipMax === undefined) out.push(`CLIP skip ${clipSkip}`);
    else if (clipSkip > clipMax) out.push(`CLIP skip ${clipSkip} (clamped to ${clipMax})`);
  }
  const rescale = image.cfg_rescale ?? 0;
  if (rescale) {
    const hi = capability?.cfg_rescale ? Math.min(1, capability.cfg_rescale.max) : undefined;
    if (hi === undefined) out.push(`CFG rescale ${rescale}`);
    else if (rescale > hi) out.push(`CFG rescale ${rescale} (clamped to ${hi})`);
  }
  if (image.variation_strength && !capability?.variation_seed) {
    out.push(
      image.variation_seed != null
        ? `variation seed ${image.variation_seed} (strength ${image.variation_strength})`
        : `variation strength ${image.variation_strength}`,
    );
  }
  return out;
}

export function sdControlsFromRecipe(image: {
  prompt_weighting?: boolean | null;
  clip_skip?: number | null;
  cfg_rescale?: number | null;
  variation_seed?: number | null;
  variation_strength?: number | null;
  batch_index?: number | null;
  batch_size?: number | null;
}): SdControlsChoice {
  // A batch's image i used the first variation seed + i.
  const offset = (image.batch_size ?? 1) > 1 ? (image.batch_index ?? 0) : 0;
  return {
    promptWeighting: image.prompt_weighting !== false,
    clipSkip: image.clip_skip ?? 1,
    cfgRescale: image.cfg_rescale ?? 0,
    variationSeed:
      image.variation_seed != null && image.variation_strength
        ? String(Math.max(0, image.variation_seed - offset))
        : "",
    variationStrength: image.variation_strength ?? 0,
  };
}

export function sdControlsRecipeRows(image: {
  clip_skip?: number | null;
  cfg_rescale?: number | null;
  variation_seed?: number | null;
  variation_strength?: number | null;
}): [string, string][] {
  const rows: [string, string][] = [];
  if (image.clip_skip) rows.push(["CLIP skip", String(image.clip_skip)]);
  if (image.cfg_rescale) rows.push(["CFG rescale", String(image.cfg_rescale)]);
  if (image.variation_strength && image.variation_seed != null) {
    rows.push([
      "Variation",
      `${image.variation_seed} @ ${image.variation_strength}`,
    ]);
  }
  return rows;
}
