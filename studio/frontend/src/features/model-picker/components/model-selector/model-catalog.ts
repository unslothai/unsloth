// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// One canonical name per diffusion model, its artifacts, and a device-aware router. See model-catalog.check.ts.

import { normalizeDenseQuantSchemes } from "../../../../lib/dense-quant-schemes.ts";
import {
  AUDIO_CPP_MODELS,
  type AudioCppModel,
  type AudioCppTask,
  SEPARATION_GOAL_LABELS,
  audioCppDisplayName,
  isAudioCppFolderId,
} from "../../../audio/audio-cpp-catalog.ts";
import {
  type GgufFitClass,
  type GgufVariantSizes,
  classifyGgufFit as classifyGgufFitForDevice,
  classifyVariantFitOnCard,
  ggufVariantFitSizeBytes,
} from "../../../../lib/gguf-fit.ts";
import {
  type HostClass,
  curatedArtifactIsOfferable,
  densePerfSuffix,
  h3PerfSuffix,
  hostIsAccelerated,
  hostRunsDenseQuant,
  videoDensePerfSuffix,
  slowRowSuffix,
} from "./host-artifact-policy.ts";
import type { SlowMediaRows } from "../../../../lib/slow-media-rows.ts";
import type { ModelCapabilities } from "./model-capabilities";
import type { ModelOption } from "./types";

export type ArtifactFormat = "gguf" | "fp8" | "bnb-4bit" | "bf16";
/** The dense torchao schemes a host reports in `/api/system.dense_quant_schemes`. */
export type DenseQuantScheme = "fp8" | "int8";
export type LoadKind = "gguf" | "single_file" | "pipeline";

export interface ModelArtifact {
  repoId: string;
  /** Vendor repo this unsloth mirror copies byte for byte; its id resolves here too. */
  upstreamRepoId?: string;
  /** The unsloth repo the backend downloads this vendor id's files from (diffusion_families mirror pairs), so a
   *  gate on repoId never reaches the user and download labels name the repo actually fetched. The network check
   *  judges this repo instead, so a row still marked `gated` keeps it unset. */
  fetchedFrom?: string;
  format: ArtifactFormat;
  loadKind: LoadKind;
  filename?: string;
  /** Second-level row label ("GGUF", "FP8", "BF16", "BF16 - 720p"). */
  label: string;
  denseQuantable?: boolean;
  /** Hosted pre-quantised checkpoint an auto load fetches instead of the dense bf16 shards. */
  prequantRepo?: string;
  /** Size (GB) per scheme, transformer only; int8 stores scales fp8 does not. */
  prequantSizeGb?: Readonly<Partial<Record<DenseQuantScheme, number>>>;
  /** The quantised text-encoder companion an AUTO load takes in place of the bf16 encoder: the family's
   *  `te_quant_auto` resolved by `diffusion_te_prequant.te_prequant_sources` to a hosted file. `denseGb` is the bf16
   *  encoder `approxSizeGb` counts, `quantisedGb` the hosted file the backend loads instead (GiB, Hub file sizes).
   *  Absent = an auto load keeps the bf16 encoder (no `te_quant_auto`, ComfyUI's bf16 choice, or no hosted file). */
  autoQuantTextEncoderGb?: Readonly<{ denseGb: number; quantisedGb: number }>;
  /** Curated resident-size estimate for routing. Omitted = unknown: never auto-picked unless
   *  downloaded. GGUF omits it too, since its quant ladder self-fits via pickDefaultQuant. */
  approxSizeGb?: number;
  /** Measured CPU-offload fit tiers; a met tier bypasses the resident 70% rule. */
  offloadFitTiers?: readonly OffloadFitTier[];
  keywords?: readonly string[];
  /** Parameter count for the size chip; a fallback when the Hub listing reports none. */
  totalParams?: number;
  /** Gated on the Hub: a bare group click skips it unless already downloaded. */
  gated?: boolean;
  /** Fixed quant when a specialized runtime pins one exact GGUF file. */
  deviceQuant?: string;
}

export interface CatalogGroup {
  /** Canonical display id, owner spelled once ("unsloth/Qwen-Image-2512"). */
  canonicalId: string;
  displayName: string;
  description: string;
  scope: "image" | "video" | "audio";
  /** Audio-only task tag driving the Audio page's Speak/Transcribe mode interlock. */
  task?: "tts" | "stt" | "vad";
  /** Descending quality order: bf16, fp8, bnb-4bit, gguf. The router walks it. */
  artifacts: ModelArtifact[];
  /** sd.cpp route but no curated GGUF row: hidden on CPU-only. Must match ``family_sd_cpp_supported`` (tested). */
  nativeGgufRoute?: boolean;
  /** Cross-owner ids for this group; suffix stripping never merges owners. */
  aliases?: readonly string[];
  /** Capability glyph fallback; the Hub listing's tags win. */
  capabilities?: Partial<ModelCapabilities>;
  /** A package the load needs that the app does not install, shown as a chip on the row. */
  requires?: string;
  /** Leads the Recommended list whatever the dropdown sort, in catalog order among pinned groups. */
  pinToTop?: boolean;
  /** With `pinToTop`: every row of this group (its GGUF too) leads before the next pinned group's
   *  rows, instead of interleaving lead rows first. */
  pinRowsTogether?: boolean;
}


const gguf = (repoId: string, extra?: Partial<ModelArtifact>): ModelArtifact => ({
  repoId,
  format: "gguf",
  loadKind: "gguf",
  label: "GGUF",
  keywords: ["gguf", "quantized"],
  ...extra,
});

const bnb4bit = (
  repoId: string,
  approxSizeGb: number,
  extra?: Partial<ModelArtifact>,
): ModelArtifact => ({
  repoId,
  format: "bnb-4bit",
  loadKind: "pipeline",
  label: "bnb-4bit",
  approxSizeGb,
  keywords: ["4bit", "bnb", "nf4", "bitsandbytes"],
  ...extra,
});

const fp8Pipeline = (
  repoId: string,
  approxSizeGb: number,
  extra: Partial<ModelArtifact> = {},
): ModelArtifact => ({
  repoId,
  format: "fp8",
  loadKind: "pipeline",
  label: "FP8",
  approxSizeGb,
  keywords: ["fp8", "float8"],
  ...extra,
});

const bf16Pipeline = (
  repoId: string,
  approxSizeGb?: number,
  extra?: Partial<ModelArtifact>,
): ModelArtifact => ({
  repoId,
  format: "bf16",
  loadKind: "pipeline",
  label: "BF16",
  approxSizeGb,
  keywords: ["bf16", "safetensors", "full precision"],
  denseQuantable: true,
  ...extra,
});

const bf16Mirror = (
  upstreamRepoId: string,
  approxSizeGb?: number,
  extra?: Partial<ModelArtifact>,
): ModelArtifact =>
  bf16Pipeline(`unsloth/${upstreamRepoId.split("/")[1]}`, approxSizeGb, {
    upstreamRepoId,
    ...extra,
  });

// from_single_file against the family base repo for the VAE / text encoder.
const bf16Single = (
  repoId: string,
  filename: string,
  approxSizeGb: number,
  extra?: Partial<ModelArtifact>,
): ModelArtifact => ({
  repoId,
  format: "bf16",
  loadKind: "single_file",
  filename,
  label: "BF16",
  approxSizeGb,
  keywords: ["bf16", "safetensors", "full precision"],
  denseQuantable: true,
  ...extra,
});

const AUDIO_GGUF_DESCRIPTIONS: Record<AudioCppTask, string> = {
  tts: "Text-to-speech",
  music: "Text-to-music",
  asr: "Speech-to-text",
  sep: "Source separation",
  vad: "Voice activity detection",
};

function audioGgufDescription(model: AudioCppModel): string {
  if (model.task === "sep") return SEPARATION_GOAL_LABELS[model.goal ?? "stems"];
  const workflows = model.workflows;
  if (!workflows || workflows.includes("speak")) {
    return AUDIO_GGUF_DESCRIPTIONS[model.task];
  }
  const clones = workflows.includes("clone");
  const converts = workflows.includes("convert");
  if (clones && converts) return "Voice cloning and conversion";
  if (converts) return "Voice conversion";
  if (clones) return "Voice cloning";
  return AUDIO_GGUF_DESCRIPTIONS[model.task];
}

// Audio GGUFs are plain GGUF rows; the backend routes them by GGUF header.
const audioGgufGroups = (tasks: readonly AudioCppTask[]): CatalogGroup[] =>
  AUDIO_CPP_MODELS.filter((model) => tasks.includes(model.task)).map((model) => ({
    canonicalId: model.id,
    displayName: audioCppDisplayName(model.id),
    description: audioGgufDescription(model),
    scope: "audio",
    task: model.task === "asr" ? "stt" : model.task === "vad" ? "vad" : "tts",
    artifacts: [
      gguf(
        model.id,
        model.keywords && { keywords: ["gguf", "quantized", ...model.keywords] },
      ),
    ],
  }));

// Sizes are resident GB used only for routing; GGUF entries have none (pickDefaultQuant sizes them).

// The text encoders an auto load quantises (diffusion_families `te_quant_auto` with a hosted file the backend
// confirms), in GiB from the Hub file sizes. FLUX.3 Klein and its base share one Qwen3-VL-4B: 8,875,719,344 bytes
// bf16 against the 5,247,076,320-byte int8 ConvRot file. Qwen-Image 2.1 and its Turbo share one Qwen3-VL-8B:
// 17,534,340,584 bf16 against 9,349,769,248 int8 ConvRot. FLUX.1 Kontext's auto pick is fp8 on T5-XXL only
// (CLIP-L stays bf16): 9,524,648,584 against 6,163,991,880. Families whose auto int8 file is not hosted
// (Qwen-Image, Qwen-Image-Edit, HunyuanImage 2.1, Krea 2) load the dense encoder, so they carry none.
const FLUX3_KLEIN_AUTO_TE = { denseGb: 8.27, quantisedGb: 4.89 } as const;
const QWEN_IMAGE_21_AUTO_TE = { denseGb: 16.33, quantisedGb: 8.71 } as const;
const FLUX1_KONTEXT_AUTO_TE = { denseGb: 8.87, quantisedGb: 5.74 } as const;
// No te_quant_auto: the loader itself takes the hosted int8 Qwen3-VL-32B (unsloth/MiniMax-H3-FP8) when no encoder is set.
const MINIMAX_H3_IMAGE_AUTO_TE = { denseGb: 62.14, quantisedGb: 25.28 } as const;

export const IMAGE_CATALOG: CatalogGroup[] = [
  {
    canonicalId: "unsloth/Z-Image-Turbo",
    displayName: "Z-Image-Turbo",
    description: "Text-to-image",
    scope: "image",
    artifacts: [
      // Resident bf16 GiB, not the Hub's fp32 DiT: 11.5 DiT + 7.5 Qwen3-4B + 0.2 VAE.
      bf16Mirror("Tongyi-MAI/Z-Image-Turbo", 19.1, {
        totalParams: 6154908736,
        prequantRepo: "unsloth/Z-Image-Turbo-FP8",
        prequantSizeGb: { fp8: 5.86, int8: 5.86 },
      }),
      bnb4bit("unsloth/Z-Image-Turbo-unsloth-bnb-4bit", 8, { totalParams: 3210823936 }),
      gguf("unsloth/Z-Image-Turbo-GGUF"),
    ],
  },
  {
    canonicalId: "unsloth/Z-Image",
    displayName: "Z-Image",
    description: "Text-to-image",
    scope: "image",
    artifacts: [gguf("unsloth/Z-Image-GGUF")],
  },
  {
    // CUDA / ROCm only; keeps the official id (the loader reads VAE, tokenizer, config from it).
    // Size is the bf16 total; the fit rule reads the measured offload tiers instead.
    canonicalId: "MiniMaxAI/MiniMax-H3-Image",
    displayName: "MiniMax-H3-Image",
    description: "Text-to-image and image editing with up to 16 pictures",
    scope: "image",
    // Same reason as Qwen-Image 2.1's alias: the int8 half of the prequant repo has no artifact row.
    aliases: ["unsloth/MiniMax-H3-Image-FP8"],
    pinToTop: true,
    pinRowsTogether: true,
    artifacts: [
      bf16Pipeline("MiniMaxAI/MiniMax-H3-Image", 126, {
        totalParams: 33122643440,
        prequantRepo: "unsloth/MiniMax-H3-Image-FP8",
            prequantSizeGb: { fp8: 18.88, int8: 18.88 },
        autoQuantTextEncoderGb: MINIMAX_H3_IMAGE_AUTO_TE,
        offloadFitTiers: [
          { gpuGb: 22, systemRamGb: 48, requiresDenseQuant: true },
          { gpuGb: 39, systemRamGb: 64, requiresDenseQuant: true },
        ],
      }),
      gguf("unsloth/MiniMax-H3-Image-GGUF"),
    ],
  },
  {
    // FLUX.3 Image Klein (distilled): text to image and up to 10 reference images. Pinned right under
    // MiniMax-H3-Image. The bf16 row keeps the gated BFL id; the backend
    // fetches it from unsloth/flux-3-image-klein-FP8, which carries the official diffusers folders
    // byte-identical beside the FP8 / INT8 checkpoints. The GGUFs pair with the same repo for the Qwen3-VL
    // text encoder and the FLUX.2 VAE.
    canonicalId: "black-forest-labs/flux-3-image-klein",
    displayName: "FLUX.3 Image Klein",
    description: "Text-to-image and image editing",
    scope: "image",
    // Same reason as Qwen-Image 2.1's alias: the int8 half of the prequant repo has no artifact row.
    aliases: ["unsloth/flux-3-image-klein-FP8"],
    pinToTop: true,
    // Its GGUF row sits right under the Fast FP8 one, above Qwen-Image 2.1's rows.
    pinRowsTogether: true,
    artifacts: [
      // Resident bf16 GiB, as the fit rule reads it: 10.34 DiT + 8.27 Qwen3-VL-4B + 0.31 VAE.
      bf16Pipeline("black-forest-labs/flux-3-image-klein", 18.92, {
        totalParams: 5548681984,
        prequantRepo: "unsloth/flux-3-image-klein-FP8",
        fetchedFrom: "unsloth/flux-3-image-klein-FP8",
        prequantSizeGb: { fp8: 6.0, int8: 6.0 },
        autoQuantTextEncoderGb: FLUX3_KLEIN_AUTO_TE,
      }),
      gguf("unsloth/flux-3-image-klein-GGUF"),
    ],
  },
  {
    // The undistilled checkpoint (CFG, more steps), laid out the same way from its own FP8 repo. Not pinned:
    // it sorts with the other models.
    canonicalId: "black-forest-labs/flux-3-image-klein-base",
    displayName: "FLUX.3 Image Klein Base",
    description: "Text-to-image and image editing",
    scope: "image",
    aliases: ["unsloth/flux-3-image-klein-base-FP8"],
    artifacts: [
      bf16Pipeline("black-forest-labs/flux-3-image-klein-base", 18.9, {
        totalParams: 5538458368,
        prequantRepo: "unsloth/flux-3-image-klein-base-FP8",
        fetchedFrom: "unsloth/flux-3-image-klein-base-FP8",
        // The INT8 file is BFL's own int8_convrot denoiser, smaller than the FP8.
        prequantSizeGb: { fp8: 5.98, int8: 5.41 },
        autoQuantTextEncoderGb: FLUX3_KLEIN_AUTO_TE,
      }),
      gguf("unsloth/flux-3-image-klein-base-GGUF"),
    ],
  },
  {
    // MOSS-Image SFT: the bf16 row keeps the OpenMOSS id but fetches from unsloth/MOSS-Image-SFT-FP8 (upstream
    // folders mirrored byte-identical). GGUFs are sd.cpp only, VAE and tokenizer from the same repo.
    canonicalId: "OpenMOSS-Team/MOSS-Image-SFT",
    displayName: "MOSS-Image",
    description: "Text-to-image",
    scope: "image",
    aliases: ["unsloth/MOSS-Image-SFT-FP8"],
    artifacts: [
      // Resident bf16 GiB, as the fit rule reads it: 9.47 DiT + 15.63 Qwen3.5-9B + 0.23 VAE.
      bf16Pipeline("OpenMOSS-Team/MOSS-Image-SFT", 25.33, {
        totalParams: 5082308624,
        prequantRepo: "unsloth/MOSS-Image-SFT-FP8",
        fetchedFrom: "unsloth/MOSS-Image-SFT-FP8",
        prequantSizeGb: { fp8: 5.04, int8: 5.04 },
      }),
      gguf("unsloth/MOSS-Image-SFT-GGUF"),
    ],
  },
  {
    // The pre-SFT checkpoint, laid out the same way from its own FP8 repo.
    canonicalId: "OpenMOSS-Team/MOSS-Image-Base",
    displayName: "MOSS-Image Base",
    description: "Text-to-image",
    scope: "image",
    aliases: ["unsloth/MOSS-Image-Base-FP8"],
    artifacts: [
      bf16Pipeline("OpenMOSS-Team/MOSS-Image-Base", 25.33, {
        totalParams: 5082308624,
        prequantRepo: "unsloth/MOSS-Image-Base-FP8",
        fetchedFrom: "unsloth/MOSS-Image-Base-FP8",
        prequantSizeGb: { fp8: 5.04, int8: 5.04 },
      }),
      gguf("unsloth/MOSS-Image-Base-GGUF"),
    ],
  },
  {
    canonicalId: "unsloth/Qwen-Image-2.1",
    displayName: "Qwen-Image 2.1",
    description: "Text-to-image and image editing",
    scope: "image",
    // The int8 half has no artifact row, so alias it for pasted ids.
    aliases: ["unsloth/Qwen-Image-2.1-FP8"],
    pinToTop: true,
    artifacts: [
      bf16Mirror("Qwen/Qwen-Image-2.1", 33, {
        totalParams: 7115124736,
        prequantRepo: "unsloth/Qwen-Image-2.1-FP8",
        prequantSizeGb: { fp8: 7.12, int8: 7.26 },
        autoQuantTextEncoderGb: QWEN_IMAGE_21_AUTO_TE,
      }),
      gguf("unsloth/Qwen-Image-2.1-GGUF"),
    ],
  },
  {
    // A different denoiser with its own FP8/INT8 checkpoints. The bf16 row keeps the vendor id; the backend fetches
    // it from unsloth/Qwen-Image-2.1-Turbo-FP8, which carries the official diffusers folders byte-identical.
    canonicalId: "Qwen/Qwen-Image-2.1-Turbo",
    displayName: "Qwen-Image 2.1 Turbo",
    description: "Text-to-image and image editing in 8 steps",
    scope: "image",
    // Same reason as 2.1's alias: the int8 half of the prequant repo has no artifact row.
    aliases: ["unsloth/Qwen-Image-2.1-Turbo-FP8"],
    // Right after 2.1's group, so its "Fast FP8" row sits directly under 2.1's at the top.
    pinToTop: true,
    artifacts: [
      bf16Pipeline("Qwen/Qwen-Image-2.1-Turbo", 33, {
        totalParams: 7115124736,
        prequantRepo: "unsloth/Qwen-Image-2.1-Turbo-FP8",
        fetchedFrom: "unsloth/Qwen-Image-2.1-Turbo-FP8",
        prequantSizeGb: { fp8: 7.12, int8: 7.26 },
        autoQuantTextEncoderGb: QWEN_IMAGE_21_AUTO_TE,
      }),
      gguf("unsloth/Qwen-Image-2.1-Turbo-GGUF"),
    ],
  },
  {
    canonicalId: "unsloth/Qwen-Image-2512",
    displayName: "Qwen-Image 2512",
    description: "Text-to-image",
    scope: "image",
    // The int8 half is reached via prequant_variant_repos; alias it so a pasted id still resolves.
    aliases: ["unsloth/Qwen-Image-2512-FP8"],
    artifacts: [
      bf16Mirror("Qwen/Qwen-Image-2512", 54, {
        totalParams: 20430401088,
        prequantRepo: "unsloth/Qwen-Image-2512-FP8",
        prequantSizeGb: { fp8: 19.06, int8: 25.4 },
      }),
      // No FP8 row: that repo holds torch .pt checkpoints, not single-file safetensors.
      bnb4bit("unsloth/Qwen-Image-2512-unsloth-bnb-4bit", 14, { totalParams: 10850871408 }),
      gguf("unsloth/Qwen-Image-2512-GGUF"),
    ],
  },
  {
    canonicalId: "unsloth/Qwen-Image",
    displayName: "Qwen-Image",
    description: "Text-to-image",
    scope: "image",
    artifacts: [
      bf16Mirror("Qwen/Qwen-Image", 54, {
        totalParams: 20430401088,
        prequantRepo: "unsloth/Qwen-Image-FP8",
        prequantSizeGb: { fp8: 19.06, int8: 31.73 },
      }),
      gguf("unsloth/Qwen-Image-GGUF"),
    ],
  },
  {
    canonicalId: "unsloth/FLUX.1-schnell",
    displayName: "FLUX.1 schnell",
    description: "Text-to-image",
    scope: "image",
    artifacts: [
      bf16Mirror("black-forest-labs/FLUX.1-schnell", 32, {
        totalParams: 11891178560,
        prequantRepo: "unsloth/FLUX.1-schnell-FP8",
        prequantSizeGb: { fp8: 11.09, int8: 14.13 },
      }),
      gguf("unsloth/FLUX.1-schnell-GGUF"),
    ],
  },
  {
    canonicalId: "unsloth/FLUX.1-dev",
    displayName: "FLUX.1 dev",
    description: "Text-to-image",
    scope: "image",
    artifacts: [
      bf16Mirror("black-forest-labs/FLUX.1-dev", 32, { totalParams: 11901408320 }),
      gguf("unsloth/FLUX.1-dev-GGUF"),
    ],
  },
  {
    // Krea finetune of FLUX.1-dev, same layout, so it runs under the flux.1 family.
    canonicalId: "black-forest-labs/FLUX.1-Krea-dev",
    displayName: "FLUX.1 Krea dev",
    description: "Text-to-image",
    scope: "image",
    artifacts: [
      bf16Mirror("black-forest-labs/FLUX.1-Krea-dev", 32, { totalParams: 11901408320 }),
      gguf("QuantStack/FLUX.1-Krea-dev-GGUF"),
    ],
  },
  {
    canonicalId: "unsloth/FLUX.2-klein-4B",
    displayName: "FLUX.2 klein 4B",
    description: "Text-to-image",
    scope: "image",
    artifacts: [gguf("unsloth/FLUX.2-klein-4B-GGUF")],
  },
  {
    canonicalId: "unsloth/FLUX.2-klein-9B",
    displayName: "FLUX.2 klein 9B",
    description: "Text-to-image",
    scope: "image",
    artifacts: [gguf("unsloth/FLUX.2-klein-9B-GGUF")],
  },
  {
    canonicalId: "unsloth/Qwen-Image-Edit-2511",
    displayName: "Qwen-Image-Edit 2511",
    description: "Image editing",
    scope: "image",
    artifacts: [
      bf16Mirror("Qwen/Qwen-Image-Edit-2511", 54, { totalParams: 20430401088 }),
      gguf("unsloth/Qwen-Image-Edit-2511-GGUF"),
    ],
  },
  {
    canonicalId: "unsloth/FLUX.1-Kontext-dev",
    displayName: "FLUX.1 Kontext dev",
    description: "Image editing",
    scope: "image",
    artifacts: [
      bf16Mirror("black-forest-labs/FLUX.1-Kontext-dev", 32, {
        totalParams: 11901408320,
        autoQuantTextEncoderGb: FLUX1_KONTEXT_AUTO_TE,
      }),
      gguf("unsloth/FLUX.1-Kontext-dev-GGUF"),
    ],
  },
  {
    canonicalId: "krea/Krea-2-Turbo",
    displayName: "Krea 2 Turbo",
    description: "Text-to-image",
    scope: "image",
    nativeGgufRoute: true,
    artifacts: [
      bf16Mirror("krea/Krea-2-Turbo", 18, {
        totalParams: 12820073036,
        prequantRepo: "unsloth/Krea-2-Turbo-FP8",
        prequantSizeGb: { fp8: 11.95, int8: 12.19 },
      }),
    ],
  },
  {
    // Ships fp32, cast on load; no upstream GGUF, so the pipeline is the only artifact.
    canonicalId: "Alpha-VLLM/Lumina-Image-2.0",
    displayName: "Lumina Image 2.0",
    description: "Text-to-image",
    scope: "image",
    artifacts: [bf16Mirror("Alpha-VLLM/Lumina-Image-2.0", 11, { totalParams: 2609769152 })],
  },
  {
    // bf16 only: the QuantStack GGUF was unpublished and has no vetted replacement.
    canonicalId: "hunyuanvideo-community/HunyuanImage-2.1-Diffusers",
    displayName: "HunyuanImage 2.1",
    description: "Text-to-image",
    scope: "image",
    artifacts: [
      bf16Pipeline("hunyuanvideo-community/HunyuanImage-2.1-Diffusers", 50, { totalParams: 17425795520 }),
    ],
  },
  {
    // The MIT repos lack text_encoder_4; the backend assembles it from the unsloth mirror (+16 GB).
    canonicalId: "HiDream-ai/HiDream-I1-Full",
    displayName: "HiDream I1",
    description: "Text-to-image",
    scope: "image",
    artifacts: [
      bf16Mirror("HiDream-ai/HiDream-I1-Full", 63, { totalParams: 17105733184 }),
      bf16Mirror("HiDream-ai/HiDream-I1-Dev", 63, {
        label: "BF16 - Dev (distilled)",
        keywords: ["bf16", "dev", "distilled"],
        totalParams: 17105733184,
      }),
      bf16Mirror("HiDream-ai/HiDream-I1-Fast", 63, {
        label: "BF16 - Fast (distilled)",
        keywords: ["bf16", "fast", "distilled"],
        totalParams: 17105733184,
      }),
    ],
  },
  {
    // No bf16 repo exists: -fp8 is raw float8 (~46 GB cast), -nf4-diffusers is bnb-4bit.
    canonicalId: "ideogram-ai/ideogram-4",
    displayName: "Ideogram 4",
    description: "Text-to-image",
    scope: "image",
    artifacts: [
      // Both Ideogram repos are gated, so neither can auto-route anonymously.
      fp8Pipeline("ideogram-ai/ideogram-4-fp8", 46, { gated: true, totalParams: 9281557760 }),
      bnb4bit("ideogram-ai/ideogram-4-nf4-diffusers", 11, { gated: true, totalParams: 4785317809 }),
    ],
  },
  {
    // No unsloth mirror yet. -fp8 widens to bf16 at load (or keeps fp8 codes on a small host); -nf4 is bitsandbytes 4-bit.
    canonicalId: "ideogram-ai/Ideogram-4.6-dev",
    displayName: "Ideogram 4.6",
    description: "Text-to-image and image editing",
    scope: "image",
    artifacts: [
      bf16Pipeline("ideogram-ai/Ideogram-4.6-dev", 35, {
        gated: true,
        totalParams: 9281661568,
        denseQuantable: false,
      }),
      fp8Pipeline("ideogram-ai/Ideogram-4.6-dev-fp8", 35, { gated: true, totalParams: 9281661568 }),
      bnb4bit("ideogram-ai/Ideogram-4.6-dev-nf4", 12, { gated: true, totalParams: 9281661568 }),
    ],
  },
  {
    canonicalId: "stabilityai/sdxl-turbo",
    displayName: "SDXL Turbo",
    description: "Text-to-image",
    scope: "image",
    artifacts: [
      bf16Mirror("stabilityai/sdxl-turbo", 8, {
        label: "Safetensors",
        totalParams: 2567463684,
        denseQuantable: false,
      }),
    ],
  },
  {
    canonicalId: "stabilityai/stable-diffusion-xl-base-1.0",
    displayName: "SDXL Base 1.0",
    description: "Text-to-image",
    scope: "image",
    artifacts: [
      bf16Mirror("stabilityai/stable-diffusion-xl-base-1.0", 8, {
        label: "Safetensors",
        totalParams: 2567463684,
        denseQuantable: false,
      }),
    ],
  },
];

// LTX-2.5 measured on a B200 capped to the tier's GiB, default 1280x704, 121 frames. Host RAM is the server's peak
// RSS plus the Gemma 4 encoder worker's.
// Diffusers pack: the plan quantises the DiT to int8, so both tiers need a host that runs a dense quant. Encoder on
// the CPU in both. 24 GiB: DiT streamed by group offload, 21.0 GB card peak, 47.7 + 25.3 GiB host. 48 GiB: DiT
// resident, 43.8 GB card peak, 20.1 + 25.9 GiB host.
const LTX25_OFFLOAD_TIERS: readonly OffloadFitTier[] = [
  { gpuGb: 24, systemRamGb: 80, requiresQuantisedStreaming: true, requiresDenseQuant: true },
  { gpuGb: 48, systemRamGb: 48, requiresDenseQuant: true },
];

// Single file keeps its bf16 DiT (no runtime quant), streamed by group offload; both tiers need
// about 97 GiB RAM, so one 24 GB tier covers them.
const LTX25_SINGLE_FILE_OFFLOAD_TIERS: readonly OffloadFitTier[] = [{ gpuGb: 24, systemRamGb: 100 }];

export const VIDEO_CATALOG: CatalogGroup[] = [
  {
    canonicalId: "MiniMaxAI/MiniMax-H3",
    displayName: "MiniMax H3",
    description: "Text, image and reference to video with synchronized audio",
    scope: "video",
    aliases: ["Comfy-Org/MiniMax-H3"],
    capabilities: { audio: true },
    artifacts: [
      bf16Pipeline("MiniMaxAI/MiniMax-H3", 145, {
        fetchedFrom: "unsloth/MiniMax-H3",
        // Measured tiers in GiB (nvidia.py / main.py), while video.py estimators use decimal GB: never
        // copy figures across or the conversion applies twice and sends capable hosts to GGUF.
        offloadFitTiers: [
          { gpuGb: 30, systemRamGb: 80, requiresQuantisedStreaming: true },
          { gpuGb: 74, systemRamGb: 140 },
          { gpuGb: 123, systemRamGb: 80 },
        ],
      }),
      gguf("unsloth/MiniMax-H3-GGUF", {
        label: "GGUF",
        keywords: [
          "gguf",
          "quantized",
          "fl2va",
          "ref2va",
          "keyframes",
          "references",
        ],
        totalParams: 20_111_438_744,
      }),
    ],
  },
  {
    // Keyed on an existing artifact: unsloth/LTX-2.3 was never published and would bypass owner guards.
    canonicalId: "Lightricks/LTX-2.3",
    displayName: "LTX 2.3 distilled",
    description: "Text-to-video with audio",
    scope: "video",
    capabilities: { audio: true },
    artifacts: [
      bf16Single(
        "Lightricks/LTX-2.3",
        "ltx-2.3-22b-distilled.safetensors",
        90,
        { fetchedFrom: "unsloth/LTX-2.3-FP8" },
      ),
      // No FP8 artifact: the LTX-2.3 loader refuses the official scaled-FP8 single file.
      gguf("unsloth/LTX-2.3-GGUF", { totalParams: 21_005_004_544 }),
    ],
  },
  {
    // LTX-2.5 distilled: the Diffusers pack (its Gemma 4 encoder runs in Studio's transformers 5.10 sidecar) plus
    // the official split single-file DiT, which loads against the companion files beside it in the same repo. The
    // pack's fp8 / int8 loads seed the hosted unsloth/LTX-2.5-FP8 DiT (backend prequant_variant_repos); the alias
    // keeps a pasted prequant repo id finding this group. Video rows carry no prequantRepo (image-only field).
    canonicalId: "Lightricks/LTX-2.5-Diffusers",
    displayName: "LTX 2.5 distilled",
    description: "Text- and image-to-video with audio",
    scope: "video",
    aliases: ["unsloth/LTX-2.5-FP8"],
    capabilities: { audio: true },
    artifacts: [
      // Both repos are gated on the Hub (license + token).
      bf16Pipeline("Lightricks/LTX-2.5-Diffusers", 75, {
        label: "BF16 - Diffusers",
        gated: true,
        offloadFitTiers: LTX25_OFFLOAD_TIERS,
        // The DiT's 37,975,718,400 bf16 bytes (transformer/ shard index).
        totalParams: 18_987_859_200,
      }),
      bf16Single(
        "Lightricks/LTX-2.5",
        "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
        75,
        { label: "BF16 - Single file", gated: true, offloadFitTiers: LTX25_SINGLE_FILE_OFFLOAD_TIERS },
      ),
      // 21.0B is every tensor of the single-file DiT the quants are cut from.
      gguf("unsloth/LTX-2.5-GGUF", { totalParams: 21_004_025_600 }),
    ],
  },
  {
    canonicalId: "Lightricks/LTX-2",
    displayName: "LTX 2 (base)",
    description: "Text-to-video with audio",
    scope: "video",
    capabilities: { audio: true },
    artifacts: [
      bf16Pipeline("Lightricks/LTX-2", 90, {
        totalParams: 18876174592,
        fetchedFrom: "unsloth/LTX-2-FP8",
      }),
    ],
  },
  {
    canonicalId: "Wan-AI/Wan2.2-TI2V-5B",
    displayName: "Wan 2.2 TI2V 5B",
    description: "Text-to-video 720p",
    scope: "video",
    artifacts: [
      bf16Pipeline("Wan-AI/Wan2.2-TI2V-5B-Diffusers", 30, {
        totalParams: 4999787712,
        fetchedFrom: "unsloth/Wan2.2-TI2V-5B-FP8",
      }),
    ],
  },
  {
    canonicalId: "Wan-AI/Wan2.2-T2V-A14B",
    displayName: "Wan 2.2 T2V A14B (MoE)",
    description: "Text-to-video, dual-expert",
    scope: "video",
    artifacts: [
      bf16Pipeline("Wan-AI/Wan2.2-T2V-A14B-Diffusers", 114, {
        totalParams: 14288491584,
        fetchedFrom: "unsloth/Wan2.2-T2V-A14B-FP8",
      }),
    ],
  },
  {
    canonicalId: "Wan-AI/Wan2.1-T2V-1.3B",
    displayName: "Wan 2.1 T2V 1.3B",
    description: "Text-to-video 480p, small",
    scope: "video",
    artifacts: [bf16Pipeline("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", 15, { totalParams: 1418996800 })],
  },
  {
    canonicalId: "Wan-AI/Wan2.1-T2V-14B",
    displayName: "Wan 2.1 T2V 14B",
    description: "Text-to-video 480p / 720p",
    scope: "video",
    artifacts: [bf16Pipeline("Wan-AI/Wan2.1-T2V-14B-Diffusers", 41, { totalParams: 14288491584 })],
  },
  {
    canonicalId: "hunyuanvideo-community/HunyuanVideo-1.5",
    displayName: "HunyuanVideo 1.5",
    description: "Text-to-video",
    scope: "video",
    artifacts: [
      // pickDefaultArtifact sorts only by format, so catalog order picks the first fitting resolution.
      bf16Pipeline("hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_t2v", 52, {
        label: "BF16 - 720p",
        keywords: ["bf16", "720p"],
        totalParams: 8326608160,
      }),
      bf16Pipeline("hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v", 40, {
        label: "BF16 - 480p",
        keywords: ["bf16", "480p"],
        totalParams: 8326608160,
      }),
    ],
  },
  {
    canonicalId: "nvidia/Cosmos3-Nano",
    displayName: "Cosmos3 Nano",
    description: "Text and image to video up to 720p",
    scope: "video",
    artifacts: [
      bf16Pipeline("nvidia/Cosmos3-Nano", 32, { totalParams: 15750057456 }),
      // NVIDIA's ModelOpt FP8 build: W8A8 fp8 GEMMs on RTX 40 / Hopper / Blackwell, weight-only elsewhere.
      fp8Pipeline("nvidia/Cosmos3-Nano-FP8", 20, { totalParams: 15750057456 }),
    ],
  },
  {
    canonicalId: "nvidia/Cosmos3-Edge",
    displayName: "Cosmos3 Edge",
    description: "Text and image to video up to 480p, small",
    scope: "video",
    artifacts: [
      bf16Pipeline("nvidia/Cosmos3-Edge", 9, { totalParams: 3858999728 }),
      fp8Pipeline("nvidia/Cosmos3-Edge-FP8", 6, { totalParams: 3858999728 }),
    ],
  },
];

// stt groups map to the sidecar models in stt-model-catalog.ts; their sizes are informational.
export const AUDIO_CATALOG: CatalogGroup[] = [
  {
    canonicalId: "unsloth/orpheus-3b-0.1-ft",
    displayName: "Orpheus TTS 3B",
    description: "Text-to-speech",
    scope: "audio",
    task: "tts",
    artifacts: [
      bf16Pipeline("unsloth/orpheus-3b-0.1-ft", 7, { label: "Safetensors" }),
      gguf("unsloth/orpheus-3b-0.1-ft-GGUF"),
    ],
  },
  {
    canonicalId: "unsloth/csm-1b",
    displayName: "Sesame CSM 1B",
    description: "Text-to-speech",
    scope: "audio",
    task: "tts",
    // No GGUF: the llama.cpp TTS path has no CSM decoder.
    artifacts: [bf16Pipeline("unsloth/csm-1b", 6, { label: "Safetensors" })],
  },
  {
    canonicalId: "unsloth/Spark-TTS-0.5B",
    displayName: "Spark TTS 0.5B",
    description: "Text-to-speech",
    scope: "audio",
    task: "tts",
    artifacts: [bf16Pipeline("unsloth/Spark-TTS-0.5B", 3, { label: "Safetensors" })],
  },
  {
    canonicalId: "unsloth/Llama-OuteTTS-1.0-1B",
    displayName: "Oute TTS 1B",
    description: "Text-to-speech",
    scope: "audio",
    task: "tts",
    artifacts: [
      bf16Pipeline("unsloth/Llama-OuteTTS-1.0-1B", 4, { label: "Safetensors" }),
    ],
  },
  {
    canonicalId: "bosonai/higgs-tts-2-3b-base",
    displayName: "Higgs TTS 2 3B",
    description: "Text-to-speech",
    scope: "audio",
    task: "tts",
    artifacts: [
      bf16Pipeline("bosonai/higgs-tts-2-3b-base", 12, {
        label: "Safetensors",
      }),
    ],
  },
  {
    canonicalId: "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5",
    displayName: "MOSS TTS Local v1.5",
    description: "48 kHz stereo text-to-speech",
    scope: "audio",
    task: "tts",
    artifacts: [
      bf16Pipeline("OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5", 10, {
        label: "Safetensors",
      }),
    ],
  },
  {
    canonicalId: "OpenMOSS-Team/MOSS-TTS-Nano-100M",
    displayName: "MOSS TTS Nano 100M",
    description: "CPU-friendly text-to-speech",
    scope: "audio",
    task: "tts",
    artifacts: [
      bf16Pipeline("OpenMOSS-Team/MOSS-TTS-Nano-100M", 1, {
        label: "Safetensors",
      }),
    ],
  },
  {
    canonicalId: "multimodalart/higgs-audio-v3-tts-4b-transformers",
    displayName: "Higgs Audio v3 TTS 4B",
    description: "Text-to-speech",
    scope: "audio",
    task: "tts",
    artifacts: [
      bf16Pipeline("multimodalart/higgs-audio-v3-tts-4b-transformers", 10, {
        label: "Safetensors",
      }),
    ],
  },
  {
    canonicalId: "MiniMaxAI/MiniMax-Music3",
    displayName: "MiniMax Music 3",
    description: "Lyrics-to-music · NVIDIA CUDA",
    scope: "audio",
    task: "tts",
    artifacts: [
      bf16Pipeline("MiniMaxAI/MiniMax-Music3", 67, {
        label: "Diffusers",
        // 67 GB is the download footprint; the BF16 ModularPipeline fits a 24 GB GPU.
        offloadFitTiers: [{ gpuGb: 24, systemRamGb: 0 }],
      }),
    ],
  },
  ...audioGgufGroups(["tts", "music", "sep"]),
  // Llasa is deliberately absent: XCodec2 is not decodable here. Re-add with an xcodec2 decoder.
  {
    canonicalId: "unslothai/Qwen3-ASR-0.6B-GGUF",
    displayName: "Qwen3-ASR 0.6B",
    description: "Speech-to-text",
    scope: "audio",
    task: "stt",
    artifacts: [
      gguf("unslothai/Qwen3-ASR-0.6B-GGUF", { deviceQuant: "Q8_0" }),
    ],
  },
  {
    canonicalId: "unslothai/Qwen3-ASR-1.7B-GGUF",
    displayName: "Qwen3-ASR 1.7B",
    description: "Speech-to-text",
    scope: "audio",
    task: "stt",
    artifacts: [
      gguf("unslothai/Qwen3-ASR-1.7B-GGUF", { deviceQuant: "Q8_0" }),
    ],
  },
  {
    canonicalId: "unsloth/whisper-large-v3-turbo",
    displayName: "Whisper Large v3 Turbo",
    description: "Speech-to-text",
    scope: "audio",
    task: "stt",
    artifacts: [
      bf16Pipeline("unsloth/whisper-large-v3-turbo", 2, { label: "Safetensors" }),
    ],
  },
  {
    canonicalId: "unsloth/whisper-large-v3",
    displayName: "Whisper Large v3",
    description: "Speech-to-text",
    scope: "audio",
    task: "stt",
    artifacts: [
      bf16Pipeline("unsloth/whisper-large-v3", 4, { label: "Safetensors" }),
    ],
  },
  {
    canonicalId: "unsloth/whisper-small",
    displayName: "Whisper Small",
    description: "Speech-to-text",
    scope: "audio",
    task: "stt",
    artifacts: [bf16Pipeline("unsloth/whisper-small", 1, { label: "Safetensors" })],
  },
  {
    canonicalId: "unsloth/whisper-base",
    displayName: "Whisper Base",
    description: "Speech-to-text",
    scope: "audio",
    task: "stt",
    artifacts: [bf16Pipeline("unsloth/whisper-base", 1, { label: "Safetensors" })],
  },
  {
    canonicalId: "unsloth/whisper-tiny",
    displayName: "Whisper Tiny",
    description: "Speech-to-text",
    scope: "audio",
    task: "stt",
    artifacts: [bf16Pipeline("unsloth/whisper-tiny", 1, { label: "Safetensors" })],
  },
  ...audioGgufGroups(["asr"]),
  ...audioGgufGroups(["vad"]),
];


// Stripped repeatedly, longest-first, off the name part; owner is preserved.
const ARTIFACT_SUFFIXES = [
  "-unsloth-bnb-4bit",
  "-nf4-diffusers",
  "-bnb-4bit",
  "-bnb4bit",
  "-fp8-dynamic",
  "-safetensors",
  "-diffusers",
  "-nvfp4",
  "-gguf",
  "-int8",
  "-4bit",
  "-nf4",
  "-fp8",
  "-bf16",
] as const;

/** Owner-preserving generic key: lowercase, artifact suffixes stripped off the name.
 *  "unsloth/Qwen-Image-2512-GGUF" to "unsloth/qwen-image-2512". */
export function canonicalKeyFor(repoId: string): string {
  const lowered = repoId.trim().toLowerCase();
  const slash = lowered.indexOf("/");
  const owner = slash >= 0 ? lowered.slice(0, slash + 1) : "";
  let name = slash >= 0 ? lowered.slice(slash + 1) : lowered;
  let stripped = true;
  while (stripped) {
    stripped = false;
    for (const suffix of ARTIFACT_SUFFIXES) {
      if (name.endsWith(suffix) && name.length > suffix.length) {
        name = name.slice(0, -suffix.length);
        stripped = true;
      }
    }
  }
  return owner + name;
}

/** Case-preserving display name with artifact suffixes stripped; the load id is untouched. */
export function stripArtifactSuffixesForDisplay(repoId: string): string {
  const trimmed = repoId.trim();
  const slash = trimmed.indexOf("/");
  const owner = slash >= 0 ? trimmed.slice(0, slash + 1) : "";
  let name = slash >= 0 ? trimmed.slice(slash + 1) : trimmed;
  let stripped = true;
  while (stripped) {
    stripped = false;
    const lowered = name.toLowerCase();
    for (const suffix of ARTIFACT_SUFFIXES) {
      if (lowered.endsWith(suffix) && name.length > suffix.length) {
        name = name.slice(0, -suffix.length);
        stripped = true;
        break;
      }
    }
  }
  return owner + name;
}

interface CatalogIndex {
  /** exact lowercased artifact/alias/canonical id -> group */
  byId: Map<string, CatalogGroup>;
  /** canonical suffix-stripped key -> group */
  byKey: Map<string, CatalogGroup>;
  /** exact lowercased artifact id -> artifact */
  artifactById: Map<string, ModelArtifact>;
}

const indexCache = new WeakMap<CatalogGroup[], CatalogIndex>();

function indexFor(catalog: CatalogGroup[]): CatalogIndex {
  const cached = indexCache.get(catalog);
  if (cached) return cached;
  const byId = new Map<string, CatalogGroup>();
  const byKey = new Map<string, CatalogGroup>();
  const artifactById = new Map<string, ModelArtifact>();
  for (const group of catalog) {
    byId.set(group.canonicalId.toLowerCase(), group);
    byKey.set(canonicalKeyFor(group.canonicalId), group);
    for (const alias of group.aliases ?? []) {
      byId.set(alias.toLowerCase(), group);
      // An alias also claims its stripped key so sibling artifacts of the aliased owner group correctly.
      byKey.set(canonicalKeyFor(alias), group);
    }
    for (const artifact of group.artifacts) {
      for (const id of [artifact.repoId, artifact.upstreamRepoId]) {
        if (!id) continue;
        byId.set(id.toLowerCase(), group);
        byKey.set(canonicalKeyFor(id), group);
        artifactById.set(id.toLowerCase(), artifact);
      }
    }
  }
  const built = { byId, byKey, artifactById };
  indexCache.set(catalog, built);
  return built;
}

/** The group a repo id belongs to, or null for unknown repos (callers render those ungrouped). */
export function groupForRepoId(
  repoId: string,
  catalog: CatalogGroup[],
): CatalogGroup | null {
  const index = indexFor(catalog);
  const lowered = repoId.trim().toLowerCase();
  return index.byId.get(lowered) ?? index.byKey.get(canonicalKeyFor(lowered)) ?? null;
}

/** The exact curated artifact for a repo id (null when the repo only matches a group by key/alias). */
export function artifactForRepoId(
  repoId: string,
  catalog: CatalogGroup[],
): { group: CatalogGroup; artifact: ModelArtifact } | null {
  const index = indexFor(catalog);
  const artifact = index.artifactById.get(repoId.trim().toLowerCase());
  if (!artifact) return null;
  const group = index.byId.get(repoId.trim().toLowerCase());
  return group ? { group, artifact } : null;
}

/** The repo a pick of this id downloads from, for download labels: a vendor id's unsloth mirror, an unsloth
 *  copy's own id for its upstream, else the id itself. Planning and loading keep the picked id. */
export function downloadRepoIdFor(repoId: string, catalog: CatalogGroup[]): string {
  const hit = artifactForRepoId(repoId, catalog);
  if (!hit) return repoId;
  if (hit.artifact.fetchedFrom) return hit.artifact.fetchedFrom;
  const upstream = hit.artifact.upstreamRepoId?.toLowerCase();
  return upstream && upstream === repoId.trim().toLowerCase() ? hit.artifact.repoId : repoId;
}

export function isMediaCatalogRepo(repoId: string): boolean {
  return [IMAGE_CATALOG, VIDEO_CATALOG, AUDIO_CATALOG].some(
    (catalog) => artifactForRepoId(repoId, catalog) !== null,
  );
}

const BYTES_PER_GB = 1024 ** 3;

/** Curated size (bytes) of an exact artifact id; undefined for GGUF. */
export function curatedSizeBytesFor(
  repoId: string,
  catalog: CatalogGroup[],
): number | undefined {
  const gb = artifactForRepoId(repoId, catalog)?.artifact.approxSizeGb;
  return gb && gb > 0 ? gb * BYTES_PER_GB : undefined;
}

/** Curated parameter count; a fallback, callers must prefer the listing's total. */
export function curatedTotalParamsFor(
  repoId: string,
  catalog: CatalogGroup[],
): number | undefined {
  const params = artifactForRepoId(repoId, catalog)?.artifact.totalParams;
  return params && params > 0 ? params : undefined;
}

/** Group-level curated capabilities; the listing's tags win. */
export function curatedCapabilitiesFor(
  repoId: string,
  catalog: CatalogGroup[],
): ModelCapabilities | undefined {
  const group = groupForRepoId(repoId, catalog);
  if (!group) return undefined;
  const declared = group.capabilities;
  return {
    vision: declared?.vision ?? false,
    reasoning: declared?.reasoning ?? false,
    audio: declared?.audio ?? false,
    // From the group's scope, which beats the name heuristic.
    imageGen: declared?.imageGen ?? group.scope === "image",
    videoGen: declared?.videoGen ?? group.scope === "video",
  };
}

export function curatedDisplayNameFor(
  repoId: string,
  catalog: CatalogGroup[],
  host: HostClass = "unknown",
  denseQuantSchemes: readonly string[] = [],
  slowRows?: SlowMediaRows,
): string | null {
  const hit = artifactForRepoId(repoId, catalog);
  if (!hit) return null;
  // Trigger and row must read the same, or the model renames itself as the popover opens.
  if (
    curatedPerfSuffix(hit, host, denseQuantSchemes, slowRows) ||
    (hit.artifact.format === "gguf" && hit.group.scope !== "audio" && hostIsAccelerated(host))
  ) {
    return (
      curatedRowLabelFor(repoId, catalog, host, denseQuantSchemes, slowRows)?.name ??
      hit.group.displayName
    );
  }
  return hit.group.artifacts.length > 1
    ? `${hit.group.displayName} (${hit.artifact.label})`
    : hit.group.displayName;
}

// Labels are "FORMAT" or "FORMAT - QUALIFIER"; format and resolution become chips.
const LABEL_PART_SEPARATOR = " - ";
const GGUF_SUFFIX_RE = /-gguf$/i;
const RESOLUTION_RE = /^\d{3,4}p$/i;

/** Whether a known artifact can accept transformer quantisation. Unknown ids defer to the backend. */
export function curatedArtifactTakesDenseQuant(
  repoId: string,
  catalog: CatalogGroup[],
): boolean | undefined {
  const hit = artifactForRepoId(repoId, catalog);
  if (!hit) return undefined;
  // GGUF reaches quantisation through dense base-weight substitution.
  if (hit.artifact.format === "gguf") return true;
  return (
    hit.artifact.format === "bf16" &&
    hit.artifact.loadKind === "pipeline" &&
    hit.artifact.denseQuantable === true
  );
}

/** Whether this row runs the dense quant path on this host. Artifact and host only: the actual
 *  precision depends on request inputs and is reported by `resolved`. */
function artifactUsesDenseQuant(
  group: CatalogGroup,
  artifact: ModelArtifact,
  host: HostClass,
): boolean {
  return hostRunsDenseQuant(host) && artifactTakesDenseQuant(group, artifact);
}

function artifactTakesDenseQuant(
  group: CatalogGroup,
  artifact: ModelArtifact,
): boolean {
  return (
    group.scope === "image" &&
    artifact.format === "bf16" &&
    artifact.loadKind === "pipeline" &&
    artifact.denseQuantable === true
  );
}

function curatedPerfSuffix(
  hit: { group: CatalogGroup; artifact: ModelArtifact },
  host: HostClass,
  denseQuantSchemes: readonly string[],
  slowRows?: SlowMediaRows,
): string | null {
  // Audio GGUFs run the whisper.cpp sidecar, which has no dense sibling to be slow against.
  if (
    (hit.artifact.format === "gguf" || hit.artifact.format === "bnb-4bit") &&
    (hit.group.scope === "image" || hit.group.scope === "video")
  ) {
    return slowRowSuffix(hit.artifact, host, hit.group.artifacts.length > 1, slowRows);
  }
  if (artifactUsesDenseQuant(hit.group, hit.artifact, host)) {
    return densePerfSuffix(denseQuantSchemes);
  }
  return (
    h3PerfSuffix(hit.artifact.repoId, host, denseQuantSchemes) ??
    videoDensePerfSuffix(hit.artifact.repoId, host, denseQuantSchemes)
  );
}

/** Lead the image list on a cpu-only host, by measured seconds per picture, quickest first. */
const CPU_PINNED_IMAGE_GROUPS: readonly string[] = [
  "unsloth/FLUX.2-klein-4B",
  "unsloth/Z-Image-Turbo",
  "Qwen/Qwen-Image-2.1-Turbo",
  "black-forest-labs/flux-3-image-klein",
];

/** The groups that lead the model list on this host, in order. */
export function pinnedGroupsFor(catalog: readonly CatalogGroup[], host: HostClass): CatalogGroup[] {
  if (host === "cpu-only") {
    const lead = CPU_PINNED_IMAGE_GROUPS.flatMap((id) => catalog.filter((g) => g.canonicalId === id));
    if (lead.length) return lead;
  }
  return catalog.filter((g) => g.pinToTop);
}

/** Video Recommended tiers on an accelerated host: the "Fast" rows lead, every GGUF trails, "Slow" or not.
 *  Video only, since its dense rows keep vendor ids and would otherwise sort under the unsloth/* GGUFs; undefined
 *  for Images, Audio and hosts without the Fast / Slow split, whose orders stay as they are. */
export function videoRecommendedTierFor(
  catalog: CatalogGroup[] | undefined,
  host: HostClass,
  denseQuantSchemes: readonly string[] = [],
): ((row: { id: string; isGguf?: boolean }) => "lead" | "trail" | undefined) | undefined {
  if (!catalog?.length || !catalog.every((g) => g.scope === "video")) return undefined;
  if (!hostIsAccelerated(host)) return undefined;
  return (row) => {
    const hit = artifactForRepoId(row.id, catalog);
    if (row.isGguf || hit?.artifact.format === "gguf") return "trail";
    return hit && curatedPerfSuffix(hit, host, denseQuantSchemes)?.startsWith("Fast")
      ? "lead"
      : undefined;
  };
}

/** A curated row as name plus chips. Null for unknown ids. */
export function curatedRowLabelFor(
  repoId: string,
  catalog: CatalogGroup[],
  host: HostClass = "unknown",
  denseQuantSchemes: readonly string[] = [],
  slowRows?: SlowMediaRows,
): { name: string; tags: string[] } | null {
  const hit = artifactForRepoId(repoId, catalog);
  if (!hit) return null;
  // Only where the host can run both rows.
  const perf = curatedPerfSuffix(hit, host, denseQuantSchemes, slowRows);
  // Match the first word so an existing "Fast" in the name is not duplicated.
  const perfWord = perf?.split(" ")[0];
  const qualify = (name: string) =>
    perf && perfWord && !new RegExp(`\\b${perfWord}\\b`, "i").test(name)
      ? `${name} (${perf})`
      : name;
  // The repo name already ends in -GGUF, so no chip.
  if (hit.artifact.format === "gguf") {
    const leaf = hit.artifact.repoId.split("/").pop() ?? hit.artifact.repoId;
    // A hub repo named like a bundled folder ("Qwen3-ASR-0.6B-GGUF") would read as its twin.
    const twin =
      !isAudioCppFolderId(hit.artifact.repoId) &&
      catalog.some((group) =>
        group.artifacts.some(
          (artifact) =>
            artifact.format === "gguf" &&
            artifact.repoId.toLowerCase() !== hit.artifact.repoId.toLowerCase() &&
            artifact.repoId.split("/").pop()?.toLowerCase() === leaf.toLowerCase(),
        ),
      );
    return {
      name: qualify(GGUF_SUFFIX_RE.test(leaf) ? leaf : `${leaf}-GGUF`),
      tags: twin ? ["llama.cpp"] : [],
    };
  }
  const needs = hit.group.requires ? [`needs ${hit.group.requires}`] : [];
  if (hit.group.artifacts.length <= 1) return { name: qualify(hit.group.displayName), tags: needs };
  const [format, ...rest] = hit.artifact.label.split(LABEL_PART_SEPARATOR);
  // The chip is the stored precision; "Safetensors" is left off (the format dot says it).
  const tags = [format.trim()].filter((tag) => tag && tag.toLowerCase() !== "safetensors");
  const kept: string[] = [];
  for (const part of rest) {
    if (RESOLUTION_RE.test(part.trim())) tags.push(part.trim());
    else kept.push(part);
  }
  const name =
    kept.length > 0
      ? `${hit.group.displayName} (${kept.join(LABEL_PART_SEPARATOR)})`
      : hit.group.displayName;
  return { name: qualify(name), tags: [...tags, ...needs] };
}

/** Back-compat: the flat ModelOption list the ModelSelector `models` prop expects, one option per ARTIFACT. */
export function catalogToModelOptions(
  catalog: CatalogGroup[],
  host: HostClass = "unknown",
  denseQuantSchemes: readonly string[] = [],
  slowRows?: SlowMediaRows,
): ModelOption[] {
  const options: ModelOption[] = [];
  for (const group of catalog) {
    for (const artifact of group.artifacts) {
      // The `models` prop is built only here, so this covers trigger name and seed ids.
      if (!curatedArtifactIsOfferable(artifact.repoId, host, group)) continue;
      const name =
        curatedDisplayNameFor(artifact.repoId, catalog, host, denseQuantSchemes, slowRows) ??
        group.displayName;
      options.push({
        id: artifact.repoId,
        name,
        description: group.description,
        // "Kokoro-82M-GGUF - GGUF" would only repeat the name.
        descriptionSuffix:
          artifact.format === "gguf" && GGUF_SUFFIX_RE.test(name) ? undefined : artifact.label,
        isGguf: artifact.format === "gguf",
        deviceQuant: artifact.deviceQuant,
      });
    }
  }
  return options;
}

/** How to load a curated artifact. Null for unknown ids (GGUF picks carry their own variant
 *  metadata; local paths and hub GGUFs resolve elsewhere). */
export function loadSpecFor(
  repoId: string,
  catalog: CatalogGroup[],
): { kind: LoadKind; filename?: string } | null {
  const hit = artifactForRepoId(repoId, catalog);
  if (!hit) return null;
  return { kind: hit.artifact.loadKind, filename: hit.artifact.filename };
}

const GGUF_QUANT_TOKENS = [
  "q2",
  "q3",
  "q4",
  "q5",
  "q6",
  "q8",
  "q4_k_m",
  "q5_k_m",
  "q6_k",
  "q8_0",
  "bf16",
  "f16",
] as const;

export function groupMatchesQuery(group: CatalogGroup, query: string): boolean {
  const q = query.trim().toLowerCase();
  if (!q) return true;
  if (group.canonicalId.toLowerCase().includes(q)) return true;
  if (group.displayName.toLowerCase().includes(q)) return true;
  if (group.description.toLowerCase().includes(q)) return true;
  for (const alias of group.aliases ?? []) {
    if (alias.toLowerCase().includes(q)) return true;
  }
  for (const artifact of group.artifacts) {
    if (artifact.repoId.toLowerCase().includes(q)) return true;
    if (artifact.label.toLowerCase().includes(q)) return true;
    for (const keyword of artifact.keywords ?? []) {
      if (keyword.includes(q) || q.includes(keyword)) return true;
    }
    if (artifact.format === "gguf" && GGUF_QUANT_TOKENS.some((t) => q === t)) {
      return true;
    }
  }
  return false;
}


export interface OffloadFitTier {
  gpuGb: number;
  systemRamGb: number;
  /** Only offered where `/api/system.quantised_streaming` says group offload streams torchao weights. */
  requiresQuantisedStreaming?: boolean;
  /** Measured with a runtime dense quant (int8 / fp8) DiT: only offered where the host runs one. */
  requiresDenseQuant?: boolean;
  /** Measured on a GPU that uses the PC's memory: ``gpuGb`` is what the driver gives it. Only offered there. */
  sharedMemory?: boolean;
}

// Cards report slightly under their nominal size: 23.99 GiB on an RTX 4090, 47.99 on an RTX 6000 Ada.
const CARD_SIZE_SLACK_GB = 0.1;

function offloadTierMet(tier: OffloadFitTier, budget: DeviceBudget): boolean {
  if (tier.requiresQuantisedStreaming && budget.quantisedStreaming !== true) return false;
  if (tier.requiresDenseQuant && !budget.denseQuantSchemes?.length) return false;
  if (tier.sharedMemory && !budget.hostPooledMemory) return false;
  return budget.gpuGb + CARD_SIZE_SLACK_GB >= tier.gpuGb && budget.systemRamGb >= tier.systemRamGb;
}

export interface DeviceBudget {
  /** Total GPU memory in GB (0/undefined = unknown or none). */
  gpuGb: number;
  systemRamGb: number;
  /** The GPU's memory is a window into the PC's. */
  hostPooledMemory?: boolean;
  /** The user's saved VRAM Budget. Absent falls back to the loader's default. */
  budgetFraction?: number;
  /** GPUs gpuGb sums, for the loader's per-card VRAM reserve. Absent means one. */
  gpuCount?: number;
  unifiedLoadBudgetGb?: number | null;
  /** Dense quant schemes this host runs, best first; empty keeps the bf16 sizing rule. */
  denseQuantSchemes?: readonly string[];
  /** Group offload can stream torchao weights; absent = unknown, so streamed tiers are not offered. */
  quantisedStreaming?: boolean;
  mediaCapabilitiesPending?: boolean;
  /** Backend extra tiers by lower-cased repo id; they only widen a row's own rule. */
  extraOffloadFitTiers?: Readonly<Record<string, readonly OffloadFitTier[]>>;
}

function artifactOffloadTiers(
  artifact: ModelArtifact,
  budget: DeviceBudget,
): readonly OffloadFitTier[] {
  const own = artifact.offloadFitTiers ?? [];
  if (!own.length) return own;
  const extra = budget.extraOffloadFitTiers?.[artifact.repoId.trim().toLowerCase()];
  return extra?.length ? [...own, ...extra] : own;
}

/** Whether the artifact was measured on a shared-memory GPU like this one. */
export function metSharedMemoryTier(artifact: ModelArtifact, budget: DeviceBudget): boolean {
  return artifactOffloadTiers(artifact, budget).some(
    (tier) => tier.sharedMemory === true && offloadTierMet(tier, budget),
  );
}

/** Least free RAM among the measured tiers this device meets; undefined when it meets none. */
export function metOffloadTierRamGb(
  artifact: ModelArtifact,
  budget: DeviceBudget,
): number | undefined {
  const extra = budget.extraOffloadFitTiers?.[artifact.repoId.trim().toLowerCase()] ?? [];
  const met = [...(artifact.offloadFitTiers ?? []), ...extra].filter((tier) => offloadTierMet(tier, budget));
  return met.length ? Math.min(...met.map((tier) => tier.systemRamGb)) : undefined;
}

/** GGUF fit, delegated to the formula the Hub badge uses. */
export function classifyGgufFit(
  sizeBytes: number,
  budget: DeviceBudget,
): GgufFitClass {
  // Nothing measured, so do not invent a verdict.
  if ((budget.gpuGb || 0) <= 0 && (budget.systemRamGb || 0) <= 0) return "fits";
  if (sizeBytes <= 0) return "fits";
  return classifyGgufFitForDevice(sizeBytes, budget);
}

/** Fit rule for a GGUF the IMAGES / VIDEO / AUDIO pickers offer, the one case the shared llama.cpp
 *  formula must not judge: those loads go through the diffusion backend, which cannot offload and
 *  budgets free memory minus a reserve at a 0.85 margin (`diffusion_memory.py`). On a 64 GiB Mac
 *  that planner allows ~43.5 GiB and this rule 44.8: not the planner, just closer. The llama.cpp
 *  rule's 62.1 is total RAM; its loader caps at `min(working set, free) * 0.85`, ~44 at best. */
export function classifyMediaGgufFit(
  sizeBytes: number,
  gpuGb: number,
  systemRamGb: number,
): GgufFitClass {
  const gpuBudgetGb = gpuGb * 0.7;
  const totalBudgetGb = gpuBudgetGb + systemRamGb * 0.7;
  const gb = sizeBytes / 1024 ** 3;
  if (gb <= 0 || gb <= gpuBudgetGb) return "fits";
  if (gpuBudgetGb <= 0) return gb <= totalBudgetGb ? "fits" : "oom";
  // "partial" describes a spill out of the card.
  return gb <= totalBudgetGb ? "partial" : "oom";
}

/** Only `oom` fails to load; `partial` runs by offloading to CPU. */
export function ggufFitRuns(fit: GgufFitClass): boolean {
  return fit !== "oom";
}

/** `fits` and `ram` keep a reserve; `marginal` and `partial` run at the edge. */
export function ggufFitIsComfortable(fit: GgufFitClass): boolean {
  return fit === "fits" || fit === "ram";
}

/** Image GGUFs on a CPU-only host or a Mac, best first: the fastest quant within ~0.05 LPIPS of the BF16 render on
 *  x86 CPU (512 px, Studio's sd.cpp flags). Z-Image-Turbo Q6_K 0.022 at 41.3 s/step vs Q8_0 0.038 at 49.2; Qwen-Image-2.1
 *  Q6_K 0.047 at 89.7 vs Q8_0 0.022 at 96.2; Q4_K_M (the repo default) 0.10-0.14. ARM64 runs Q6_K and Q8_0 at the
 *  same speed. Below the ladder the repo default stays. */
export const HOST_IMAGE_QUANT_LADDER: readonly string[] = ["Q6_K"];
/** Repos where Q6_K misses that bar, so only Q8_0 keeps accuracy: FLUX.2 klein 4B Q6_K 0.082, Q8_0 0.015 at the same
 *  x86 speed (32.4 vs 39.4 s/step for Q6_K). Keys are lowercase repo ids. */
export const HOST_IMAGE_QUANT_LADDER_BY_REPO: Readonly<Record<string, readonly string[]>> = {
  "unsloth/flux.2-klein-4b-gguf": ["Q8_0"],
};
/** The picker's quant listing carries the checkpoint size only (the encoder and VAE footprint resolves later), so a rung
 *  without a listed footprint needs this many copies of its weights: klein Q8_0 is 4.0 GiB of weights and a 12.7 GB plan. */
export const HOST_IMAGE_QUANT_HEADROOM = 3;

/** Memory a ladder rung must fit comfortably: its download footprint when the listing includes the text encoder and VAE
 *  (klein Q8_0: 12.7 GB vs 10.1 GiB peak RSS), else its weights x HOST_IMAGE_QUANT_HEADROOM. */
export function hostImageQuantNeedBytes(variant: GgufVariantSizes): number {
  const footprint = variant.download_size_bytes ?? 0;
  return footprint > variant.size_bytes ? footprint : variant.size_bytes * HOST_IMAGE_QUANT_HEADROOM;
}

/** The first ladder rung (per repo, else the shared ladder) that fits with headroom (`hostImageQuantNeedBytes`), else
 *  null (the caller keeps the repo default). */
export function hostImageQuantPick<T extends GgufVariantSizes & { quant: string }>(
  variants: readonly T[],
  fitOf: (sizeBytes: number) => GgufFitClass,
  repoId?: string | null,
): T | null {
  const ladder =
    (repoId ? HOST_IMAGE_QUANT_LADDER_BY_REPO[repoId.toLowerCase()] : undefined) ??
    HOST_IMAGE_QUANT_LADDER;
  for (const rung of ladder) {
    const variant = variants.find(
      (candidate) => candidate.quant.toUpperCase() === rung,
    );
    if (variant && variant.size_bytes > 0 && ggufFitIsComfortable(fitOf(hostImageQuantNeedBytes(variant)))) {
      return variant;
    }
  }
  return null;
}

/** With a repo default, keep it wherever it loads, else the largest smaller quant that runs.
 *  Without one, the largest comfortable quant, else the largest that runs, else the smallest.
 *  Null when nothing is sized. ``tablesStream``: on shared memory, lookup tables stay on disk, so `streamed` quants rank like the rest. */
export function recommendedQuantForDevice<T extends GgufVariantSizes>(
  variants: readonly T[],
  fitOf: (sizeBytes: number) => GgufFitClass,
  preferred: T | null = null,
  gpuGb = 0,
  tablesStream = false,
): T | null {
  // Judged on the download footprint, which includes companion GGUFs (mmproj, drafter).
  // A `streamed` quant (tables left on disk) runs but never outranks one that fits fully resident.
  const fitOfVariant = (variant: T) =>
    classifyVariantFitOnCard(fitOf, variant, gpuGb);
  // Zero size means unknown (old backend or stat error) and must not compete as comfortable.
  const sized = variants.filter((variant) => ggufVariantFitSizeBytes(variant) > 0);
  if (sized.length === 0) return null;
  const bySizeDesc = [...sized].sort(
    (left, right) => right.size_bytes - left.size_bytes,
  );
  // Nothing runs: pick the smallest footprint, since companions vary per checkpoint.
  const smallestFootprint = bySizeDesc.reduce((best, variant) =>
    ggufVariantFitSizeBytes(variant) < ggufVariantFitSizeBytes(best)
      ? variant
      : best,
  );
  const hasDefault = preferred !== null && variants.includes(preferred);
  // Step down from the default when it cannot load, never up past it.
  const candidates =
    hasDefault
      ? ggufVariantFitSizeBytes(preferred) <= 0 ||
        fitOfVariant(preferred) !== "oom"
        ? [preferred]
        : bySizeDesc.filter(
            (variant) => variant.size_bytes < preferred.size_bytes,
          )
      : bySizeDesc;
  return (
    candidates.find((variant) => {
      const fit = fitOfVariant(variant);
      return hasDefault
        ? fit !== "oom" && (tablesStream || fit !== "streamed")
        : ggufFitIsComfortable(fit);
    }) ??
    candidates.find((variant) => fitOfVariant(variant) !== "oom") ??
    smallestFootprint
  );
}

export interface QuantVariant {
  quant: string;
  filename: string;
  size_bytes: number;
  downloaded?: boolean;
  lookup_table_bytes?: number;
  estimated_resident_gb?: number | null;
}

/** The quant a bare group/repo click loads: largest downloaded non-OOM quant, else the repo default
 *  when non-OOM, else the largest fitting, else the smallest overall. */
export function pickDefaultQuant(
  variants: QuantVariant[],
  defaultVariant: string | null,
  budget: DeviceBudget,
): QuantVariant | null {
  if (!variants || variants.length === 0) return null;
  const anyBudget = (budget.gpuGb || 0) > 0 || (budget.systemRamGb || 0) > 0;
  const runs = (v: QuantVariant) =>
    ggufFitRuns(
      classifyVariantFitOnCard(
        (bytes) => classifyGgufFit(bytes, budget),
        {
          size_bytes: v.size_bytes,
          lookup_table_bytes: v.lookup_table_bytes,
          estimated_resident_gb: v.estimated_resident_gb,
        },
        budget.gpuGb || 0,
      ),
    );
  const downloadedFitting = variants
    .filter((v) => v.downloaded && runs(v))
    .sort((a, b) => b.size_bytes - a.size_bytes);
  if (downloadedFitting.length > 0) return downloadedFitting[0];
  const byQuant = (quant: string | null) =>
    quant ? (variants.find((v) => v.quant === quant) ?? null) : null;
  if (!anyBudget) return byQuant(defaultVariant) ?? variants[0];
  const defaultV = byQuant(defaultVariant);
  if (defaultV && runs(defaultV)) {
    return defaultV;
  }
  const fitting = variants
    .filter(runs)
    .sort((a, b) => b.size_bytes - a.size_bytes);
  if (fitting.length > 0) return fitting[0];
  const smallest = [...variants].sort((a, b) => a.size_bytes - b.size_bytes);
  return smallest[0] ?? null;
}

export interface RoutingInput extends DeviceBudget {
  isDownloaded: (repoId: string) => boolean;
}

const FORMAT_QUALITY: Record<ArtifactFormat, number> = {
  bf16: 0,
  fp8: 1,
  "bnb-4bit": 2,
  gguf: 3,
};

const BF16_BYTES_PER_PARAM = 2;

/** GiB an auto load saves by taking the hosted quantised text encoder instead of the bf16 one. */
function autoQuantTextEncoderSavingGb(artifact: ModelArtifact): number {
  const te = artifact.autoQuantTextEncoderGb;
  return te ? Math.max(0, te.denseGb - te.quantisedGb) : 0;
}

/** What a row is sized by here: the pre-quantised transformer plus the companions, which are
 *  `approxSizeGb` minus the bf16 transformer, with the text encoder at the quantised size an auto load really
 *  takes (`autoQuantTextEncoderGb`). Clamped to the dense figure.
 *
 *  The reported schemes are a LADDER: `_pipeline_planned_denoiser_scheme` walks every rung below
 *  its winner and seeds the first whose hosted artifact stays resident, so the first rung fitting
 *  `allowanceGb` is what the load uses. Sizing by `schemes[0]` alone would refuse rows the backend
 *  would run (Qwen-Image hosts int8 at 25.4 GB against fp8's 19.06). With no allowance, or when no
 *  rung fits, the first hosted rung. */
function residentSizeGb(
  group: CatalogGroup,
  artifact: ModelArtifact,
  budget: DeviceBudget,
  allowanceGb?: number,
): number | undefined {
  const dense = artifact.approxSizeGb;
  const schemes = normalizeDenseQuantSchemes(budget.denseQuantSchemes);
  if (schemes.length === 0 || dense === undefined) return dense;
  if (!artifactTakesDenseQuant(group, artifact)) return dense;
  const denseTransformerGb = artifact.totalParams
    ? (artifact.totalParams * BF16_BYTES_PER_PARAM) / BYTES_PER_GB
    : 0;
  // The host runs a dense scheme, so it is a CUDA bf16 card, which is also where the backend's auto text-encoder
  // pick loads its hosted file (te_prequant_sources needs fp8 to run). Anywhere else the encoder stays bf16.
  const teSavingGb = autoQuantTextEncoderSavingGb(artifact);
  const denseResidentGb = Math.max(0, dense - teSavingGb);
  const companionsGb = Math.max(
    0,
    Math.max(0, dense - denseTransformerGb) - teSavingGb,
  );
  let firstHosted: number | undefined;
  for (const scheme of schemes) {
    const quantised = artifact.prequantSizeGb?.[scheme as DenseQuantScheme];
    if (quantised === undefined) continue;
    const sizeGb = Math.min(denseResidentGb, quantised + companionsGb);
    if (firstHosted === undefined) firstHosted = sizeGb;
    if (allowanceGb === undefined || sizeGb <= allowanceGb) return sizeGb;
  }
  return firstHosted ?? denseResidentGb;
}

function fitsArtifactBudget(
  group: CatalogGroup,
  artifact: ModelArtifact,
  budget: DeviceBudget,
): boolean {
  if (artifact.offloadFitTiers?.length) {
    return artifactOffloadTiers(artifact, budget).some(
      (tier) => offloadTierMet(tier, budget),
    );
  }
  const allowanceGb = budget.gpuGb * 0.7;
  const sizeGb = residentSizeGb(group, artifact, budget, allowanceGb);
  if (sizeGb === undefined) return false;
  return sizeGb <= allowanceGb;
}

/** Artifact for bare group click: sized ones fit 0.7 * GPU budget; offload tiers can override. */
export function pickDefaultArtifact(
  group: CatalogGroup,
  input: RoutingInput,
): ModelArtifact {
  const artifacts = [...group.artifacts].sort(
    (a, b) => FORMAT_QUALITY[a.format] - FORMAT_QUALITY[b.format],
  );
  const ggufArtifact = artifacts.find((a) => a.format === "gguf") ?? null;
  const downloaded = artifacts.filter((a) => input.isDownloaded(a.repoId));
  if (downloaded.length > 0) {
    const fitting = downloaded.find(
      (a) => a.format !== "gguf" && fitsArtifactBudget(group, a, input),
    );
    if (fitting) return fitting;
    const downloadedGguf = downloaded.find((a) => a.format === "gguf");
    if (downloadedGguf) return downloadedGguf;
    return downloaded.sort(
      (a, b) => (a.approxSizeGb ?? Infinity) - (b.approxSizeGb ?? Infinity),
    )[0];
  }
  if (!input.gpuGb || input.gpuGb <= 0) {
    return ggufArtifact ?? artifacts[0];
  }
  for (const artifact of artifacts) {
    // Skip a gated, not-downloaded artifact: auto-routing there fails without a token.
    if (
      artifact.format !== "gguf" &&
      !artifact.gated &&
      fitsArtifactBudget(group, artifact, input)
    ) {
      return artifact;
    }
  }
  if (ggufArtifact) return ggufArtifact;
  return artifacts.sort(
    (a, b) => (a.approxSizeGb ?? Infinity) - (b.approxSizeGb ?? Infinity),
  )[0];
}

/** Fit verdict and badge estimate for one curated artifact; undefined if unknown.
 *  Uses GPU memory, or RAM for unified-memory hosts and transcription fallback.
 *  Measured offload tiers return the catalog size without an allowance. */
export function curatedArtifactFit(
  repoId: string,
  catalog: CatalogGroup[],
  budget: DeviceBudget,
): {
  fits: boolean;
  sizeGb?: number;
  allowanceGb?: number;
  deviceGb?: number;
  device?: "GPU" | "RAM";
} | undefined {
  const hit = artifactForRepoId(repoId, catalog);
  if (!hit || hit.artifact.format === "gguf") return undefined;
  const { group, artifact } = hit;
  if (budget.gpuGb <= 0 && budget.systemRamGb <= 0) return undefined;
  if (artifact.offloadFitTiers?.length) {
    return {
      fits: fitsArtifactBudget(group, artifact, budget),
      sizeGb: artifact.approxSizeGb,
    };
  }
  // STT retries on CPU so RAM counts, but the model lands on one device: the larger, not the sum.
  const onRam =
    group.task === "stt" ? budget.systemRamGb > budget.gpuGb : budget.gpuGb <= 0;
  const deviceGb = onRam ? budget.systemRamGb : budget.gpuGb;
  const allowanceGb = deviceGb * 0.7;
  const sizeGb = residentSizeGb(group, artifact, budget, allowanceGb);
  if (sizeGb === undefined) return undefined;
  return {
    fits: sizeGb <= allowanceGb,
    sizeGb,
    allowanceGb,
    deviceGb,
    device: onRam ? "RAM" : "GPU",
  };
}

export function curatedArtifactFitsDevice(
  repoId: string,
  catalog: CatalogGroup[],
  budget: DeviceBudget,
): boolean | undefined {
  return curatedArtifactFit(repoId, catalog, budget)?.fits;
}

export function catalogGroupFitsDevice(
  group: CatalogGroup,
  budget: DeviceBudget,
  isDownloaded: (repoId: string) => boolean,
): boolean {
  const budgetGb =
    Math.max(0, budget.gpuGb || 0) * 0.7 +
    Math.max(0, budget.systemRamGb || 0) * 0.7;
  if (budgetGb <= 0) return true;
  return group.artifacts.some((a) => {
    if (isDownloaded(a.repoId)) return true;
    // A GGUF ladder self-fits (llama-server offloads), matching pickDefaultArtifact.
    if (a.format === "gguf") return true;
    if (a.offloadFitTiers?.length) {
      return artifactOffloadTiers(a, budget).some(
        (tier) => offloadTierMet(tier, budget),
      );
    }
    // Same quantised sizing as the row badge and pickDefaultArtifact.
    const sizeGb = residentSizeGb(group, a, budget, budgetGb);
    return sizeGb !== undefined && sizeGb <= budgetGb;
  });
}
