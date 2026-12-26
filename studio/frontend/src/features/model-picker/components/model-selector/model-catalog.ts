// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
export type DenseQuantScheme = "fp8" | "int8";
export type LoadKind = "gguf" | "single_file" | "pipeline";

export interface ModelArtifact {
  repoId: string;
  /** Vendor repo this unsloth mirror copies byte for byte; its id resolves here too. */
  upstreamRepoId?: string;
  /** The backend downloads this vendor id's files from here; leave unset on rows still marked gated. */
  fetchedFrom?: string;
  format: ArtifactFormat;
  loadKind: LoadKind;
  filename?: string;
  label: string;
  denseQuantable?: boolean;
  prequantRepo?: string;
  /** Size (GB) per scheme, transformer only. */
  prequantSizeGb?: Readonly<Partial<Record<DenseQuantScheme, number>>>;
  /** GiB; absent means an auto load keeps the bf16 encoder. */
  autoQuantTextEncoderGb?: Readonly<{ denseGb: number; quantisedGb: number }>;
  /** Omitted size means never auto-picked unless downloaded; GGUF omits it. */
  approxSizeGb?: number;
  /** A met tier bypasses the resident 70% rule. */
  offloadFitTiers?: readonly OffloadFitTier[];
  keywords?: readonly string[];
  totalParams?: number;
  /** A bare group click skips a gated repo unless downloaded. */
  gated?: boolean;
  deviceQuant?: string;
}

export interface CatalogGroup {
  canonicalId: string;
  displayName: string;
  description: string;
  scope: "image" | "video" | "audio";
  task?: "tts" | "stt";
  /** Descending quality order; the router walks it. */
  artifacts: ModelArtifact[];
  /** Must match family_sd_cpp_supported (tested). */
  nativeGgufRoute?: boolean;
  aliases?: readonly string[];
  capabilities?: Partial<ModelCapabilities>;
  requires?: string;
  pinToTop?: boolean;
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

const audioGgufGroups = (tasks: readonly AudioCppTask[]): CatalogGroup[] =>
  AUDIO_CPP_MODELS.filter((model) => tasks.includes(model.task)).map((model) => ({
    canonicalId: model.id,
    displayName: audioCppDisplayName(model.id),
    description: audioGgufDescription(model),
    scope: "audio",
    task: model.task === "asr" ? "stt" : "tts",
    artifacts: [
      gguf(
        model.id,
        model.keywords && { keywords: ["gguf", "quantized", ...model.keywords] },
      ),
    ],
  }));

// GiB of each text encoder an auto load quantises, from Hub file sizes.
const FLUX3_KLEIN_AUTO_TE = { denseGb: 8.27, quantisedGb: 4.89 } as const;
const QWEN_IMAGE_21_AUTO_TE = { denseGb: 16.33, quantisedGb: 8.71 } as const;
const FLUX1_KONTEXT_AUTO_TE = { denseGb: 8.87, quantisedGb: 5.74 } as const;
// No te_quant_auto: the loader itself takes the hosted int8 encoder when none is set.
const MINIMAX_H3_IMAGE_AUTO_TE = { denseGb: 62.14, quantisedGb: 25.28 } as const;

export const IMAGE_CATALOG: CatalogGroup[] = [
  {
    canonicalId: "unsloth/Z-Image-Turbo",
    displayName: "Z-Image-Turbo",
    description: "Text-to-image",
    scope: "image",
    artifacts: [
      // Resident bf16 GiB, not the Hub's fp32 DiT.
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
    // CUDA / ROCm only. Keeps the official id: the loader reads VAE, tokenizer and config from it.
    canonicalId: "MiniMaxAI/MiniMax-H3-Image",
    displayName: "MiniMax-H3-Image",
    description: "Text-to-image and image editing with up to 16 pictures",
    scope: "image",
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
    // The GGUFs take the Qwen3-VL text encoder and FLUX.2 VAE from the FP8 repo.
    canonicalId: "black-forest-labs/flux-3-image-klein",
    displayName: "FLUX.3 Image Klein",
    description: "Text-to-image and image editing",
    scope: "image",
    aliases: ["unsloth/flux-3-image-klein-FP8"],
    pinToTop: true,
    // Its GGUF row sits right under the Fast FP8 one, above Qwen-Image 2.1's rows.
    pinRowsTogether: true,
    artifacts: [
      // Resident bf16 GiB, as the fit rule reads it.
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
        prequantSizeGb: { fp8: 5.98, int8: 5.41 },
        autoQuantTextEncoderGb: FLUX3_KLEIN_AUTO_TE,
      }),
      gguf("unsloth/flux-3-image-klein-base-GGUF"),
    ],
  },
  {
    canonicalId: "OpenMOSS-Team/MOSS-Image-SFT",
    displayName: "MOSS-Image",
    description: "Text-to-image",
    scope: "image",
    aliases: ["unsloth/MOSS-Image-SFT-FP8"],
    artifacts: [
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
    canonicalId: "Qwen/Qwen-Image-2.1-Turbo",
    displayName: "Qwen-Image 2.1 Turbo",
    description: "Text-to-image and image editing in 8 steps",
    scope: "image",
    aliases: ["unsloth/Qwen-Image-2.1-Turbo-FP8"],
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
    // The MIT repos lack text_encoder_4; the backend assembles it from the unsloth mirror.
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
    canonicalId: "ideogram-ai/ideogram-4",
    displayName: "Ideogram 4",
    description: "Text-to-image",
    scope: "image",
    artifacts: [
      fp8Pipeline("ideogram-ai/ideogram-4-fp8", 46, { gated: true, totalParams: 9281557760 }),
      bnb4bit("ideogram-ai/ideogram-4-nf4-diffusers", 11, { gated: true, totalParams: 4785317809 }),
    ],
  },
  {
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

const LTX25_OFFLOAD_TIERS: readonly OffloadFitTier[] = [
  { gpuGb: 24, systemRamGb: 80, requiresQuantisedStreaming: true, requiresDenseQuant: true },
  { gpuGb: 48, systemRamGb: 48, requiresDenseQuant: true },
];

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
        // Tiers are GiB, video.py estimators decimal GB: never copy figures across.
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
    // Keyed on an existing repo: unsloth/LTX-2.3 was never published and would bypass owner guards.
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
    canonicalId: "Lightricks/LTX-2.5-Diffusers",
    displayName: "LTX 2.5 distilled",
    description: "Text- and image-to-video with audio",
    scope: "video",
    aliases: ["unsloth/LTX-2.5-FP8"],
    capabilities: { audio: true },
    artifacts: [
      bf16Pipeline("Lightricks/LTX-2.5-Diffusers", 75, {
        label: "BF16 - Diffusers",
        gated: true,
        offloadFitTiers: LTX25_OFFLOAD_TIERS,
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
      // pickDefaultArtifact sorts only by format, so catalog order decides the resolution.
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
        // 67 GB is the download size; the BF16 ModularPipeline fits a 24 GB GPU.
        offloadFitTiers: [{ gpuGb: 24, systemRamGb: 0 }],
      }),
    ],
  },
  ...audioGgufGroups(["tts", "music", "sep"]),
  // Llasa is deliberately absent: XCodec2 is not decodable here.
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
];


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
  byId: Map<string, CatalogGroup>;
  byKey: Map<string, CatalogGroup>;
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
      // Aliases claim their stripped key too, so the aliased owner's sibling artifacts group.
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

export function groupForRepoId(
  repoId: string,
  catalog: CatalogGroup[],
): CatalogGroup | null {
  const index = indexFor(catalog);
  const lowered = repoId.trim().toLowerCase();
  return index.byId.get(lowered) ?? index.byKey.get(canonicalKeyFor(lowered)) ?? null;
}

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

/** For download labels only; planning and loading keep the picked id. */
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

export function curatedSizeBytesFor(
  repoId: string,
  catalog: CatalogGroup[],
): number | undefined {
  const gb = artifactForRepoId(repoId, catalog)?.artifact.approxSizeGb;
  return gb && gb > 0 ? gb * BYTES_PER_GB : undefined;
}

export function curatedTotalParamsFor(
  repoId: string,
  catalog: CatalogGroup[],
): number | undefined {
  const params = artifactForRepoId(repoId, catalog)?.artifact.totalParams;
  return params && params > 0 ? params : undefined;
}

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

const LABEL_PART_SEPARATOR = " - ";
const GGUF_SUFFIX_RE = /-gguf$/i;
const RESOLUTION_RE = /^\d{3,4}p$/i;

export function curatedArtifactTakesDenseQuant(
  repoId: string,
  catalog: CatalogGroup[],
): boolean | undefined {
  const hit = artifactForRepoId(repoId, catalog);
  if (!hit) return undefined;
  if (hit.artifact.format === "gguf") return true;
  return (
    hit.artifact.format === "bf16" &&
    hit.artifact.loadKind === "pipeline" &&
    hit.artifact.denseQuantable === true
  );
}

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

const SMALL_PC_PINNED_IMAGE_GROUPS: readonly string[] = [
  "unsloth/FLUX.2-klein-4B",
  "unsloth/Z-Image-Turbo",
  "Qwen/Qwen-Image-2.1-Turbo",
  "black-forest-labs/flux-3-image-klein",
];

/** A 16 GB PC's shared GPU reports at most 8 GB; 16 GB Macs and 32 GB PCs report more. */
const SMALL_SHARED_GPU_GB = 9;

export function isSmallSharedGpu(gpu: {
  loadDeviceSharesHostMemory?: boolean;
  loadDeviceMemoryGb: number;
}): boolean {
  return (
    gpu.loadDeviceSharesHostMemory === true &&
    gpu.loadDeviceMemoryGb > 0 &&
    gpu.loadDeviceMemoryGb <= SMALL_SHARED_GPU_GB
  );
}

export function ggufFirst<T>(rows: readonly T[], isGguf: (row: T) => boolean): T[] {
  return [...rows.filter(isGguf), ...rows.filter((row) => !isGguf(row))];
}

export function pinnedGroupsFor(
  catalog: readonly CatalogGroup[],
  host: HostClass,
  smallSharedGpu = false,
): CatalogGroup[] {
  if (host === "cpu-only" || smallSharedGpu) {
    const lead = SMALL_PC_PINNED_IMAGE_GROUPS.flatMap((id) => catalog.filter((g) => g.canonicalId === id));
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

export function curatedRowLabelFor(
  repoId: string,
  catalog: CatalogGroup[],
  host: HostClass = "unknown",
  denseQuantSchemes: readonly string[] = [],
  slowRows?: SlowMediaRows,
): { name: string; tags: string[] } | null {
  const hit = artifactForRepoId(repoId, catalog);
  if (!hit) return null;
  const perf = curatedPerfSuffix(hit, host, denseQuantSchemes, slowRows);
  const perfWord = perf?.split(" ")[0];
  const qualify = (name: string) =>
    perf && perfWord && !new RegExp(`\\b${perfWord}\\b`, "i").test(name)
      ? `${name} (${perf})`
      : name;
  if (hit.artifact.format === "gguf") {
    const leaf = hit.artifact.repoId.split("/").pop() ?? hit.artifact.repoId;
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

export function catalogToModelOptions(
  catalog: CatalogGroup[],
  host: HostClass = "unknown",
  denseQuantSchemes: readonly string[] = [],
  slowRows?: SlowMediaRows,
): ModelOption[] {
  const options: ModelOption[] = [];
  for (const group of catalog) {
    for (const artifact of group.artifacts) {
      if (!curatedArtifactIsOfferable(artifact.repoId, host, group)) continue;
      const name =
        curatedDisplayNameFor(artifact.repoId, catalog, host, denseQuantSchemes, slowRows) ??
        group.displayName;
      options.push({
        id: artifact.repoId,
        name,
        description: group.description,
        descriptionSuffix:
          artifact.format === "gguf" && GGUF_SUFFIX_RE.test(name) ? undefined : artifact.label,
        isGguf: artifact.format === "gguf",
        deviceQuant: artifact.deviceQuant,
      });
    }
  }
  return options;
}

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
  requiresQuantisedStreaming?: boolean;
  requiresDenseQuant?: boolean;
  /** On shared-memory GPUs gpuGb is what the driver gives; the tier is only offered there. */
  sharedMemory?: boolean;
}

// Cards report slightly under their nominal size.
const CARD_SIZE_SLACK_GB = 0.1;

function offloadTierMet(tier: OffloadFitTier, budget: DeviceBudget): boolean {
  if (tier.requiresQuantisedStreaming && budget.quantisedStreaming !== true) return false;
  if (tier.requiresDenseQuant && !budget.denseQuantSchemes?.length) return false;
  if (tier.sharedMemory && !budget.hostPooledMemory) return false;
  return budget.gpuGb + CARD_SIZE_SLACK_GB >= tier.gpuGb && budget.systemRamGb >= tier.systemRamGb;
}

export interface DeviceBudget {
  gpuGb: number;
  systemRamGb: number;
  hostPooledMemory?: boolean;
  budgetFraction?: number;
  gpuCount?: number;
  unifiedLoadBudgetGb?: number | null;
  /** Best first; empty keeps the bf16 sizing rule. */
  denseQuantSchemes?: readonly string[];
  /** Absent means unknown, so streamed tiers are not offered. */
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

export function metSharedMemoryTier(artifact: ModelArtifact, budget: DeviceBudget): boolean {
  return artifactOffloadTiers(artifact, budget).some(
    (tier) => tier.sharedMemory === true && offloadTierMet(tier, budget),
  );
}

export function metOffloadTierRamGb(
  artifact: ModelArtifact,
  budget: DeviceBudget,
): number | undefined {
  const extra = budget.extraOffloadFitTiers?.[artifact.repoId.trim().toLowerCase()] ?? [];
  const met = [...(artifact.offloadFitTiers ?? []), ...extra].filter((tier) => offloadTierMet(tier, budget));
  return met.length ? Math.min(...met.map((tier) => tier.systemRamGb)) : undefined;
}

export function classifyGgufFit(
  sizeBytes: number,
  budget: DeviceBudget,
): GgufFitClass {
  if ((budget.gpuGb || 0) <= 0 && (budget.systemRamGb || 0) <= 0) return "fits";
  if (sizeBytes <= 0) return "fits";
  return classifyGgufFitForDevice(sizeBytes, budget);
}

/** Media GGUFs load through the diffusion backend (diffusion_memory.py), not llama.cpp. */
export function classifyMediaGgufFit(
  sizeBytes: number,
  gpuGb: number,
  systemRamGb: number,
  largestGb?: number,
): GgufFitClass {
  if (largestGb !== undefined && sizeBytes > 0) {
    return sizeBytes / 1024 ** 3 <= largestGb ? "fits" : "oom";
  }
  const gpuBudgetGb = gpuGb * 0.7;
  const totalBudgetGb = gpuBudgetGb + systemRamGb * 0.7;
  const gb = sizeBytes / 1024 ** 3;
  if (gb <= 0 || gb <= gpuBudgetGb) return "fits";
  if (gpuBudgetGb <= 0) return gb <= totalBudgetGb ? "fits" : "oom";
  return gb <= totalBudgetGb ? "partial" : "oom";
}

export function ggufFitRuns(fit: GgufFitClass): boolean {
  return fit !== "oom";
}

export function ggufFitIsComfortable(fit: GgufFitClass): boolean {
  return fit === "fits" || fit === "ram";
}

/** Image GGUF quants for CPU-only hosts and Macs, chosen for speed within ~0.05 LPIPS of BF16. */
export const HOST_IMAGE_QUANT_LADDER: readonly string[] = ["Q6_K"];
/** On these repos Q6_K loses too much accuracy; keys are lowercase repo ids. */
export const HOST_IMAGE_QUANT_LADDER_BY_REPO: Readonly<Record<string, readonly string[]>> = {
  "unsloth/flux.2-klein-4b-gguf": ["Q8_0"],
};
/** A rung with no listed footprint needs this many copies of its weights, for encoder and VAE. */
export const HOST_IMAGE_QUANT_HEADROOM = 3;

/** The download footprint if it includes the text encoder and VAE, else weights times headroom. */
export function hostImageQuantNeedBytes(variant: GgufVariantSizes): number {
  const footprint = variant.download_size_bytes ?? 0;
  return footprint > variant.size_bytes ? footprint : variant.size_bytes * HOST_IMAGE_QUANT_HEADROOM;
}

export function hostImageQuantPick<T extends GgufVariantSizes & { quant: string }>(
  variants: readonly T[],
  fitOf: (sizeBytes: number) => GgufFitClass,
  repoId?: string | null,
  /** Memory of the card that draws through Vulkan, 0 when unread; undefined when the processor draws. */
  vulkanCardGb?: number,
): T | null {
  const ladder =
    (repoId ? HOST_IMAGE_QUANT_LADDER_BY_REPO[repoId.toLowerCase()] : undefined) ??
    HOST_IMAGE_QUANT_LADDER;
  for (const rung of ladder) {
    const variant = variants.find(
      (candidate) => candidate.quant.toUpperCase() === rung,
    );
    if (
      variant &&
      variant.size_bytes > 0 &&
      ggufFitIsComfortable(fitOf(hostImageQuantNeedBytes(variant))) &&
      (vulkanCardGb === undefined || classifyMediaGgufFit(variant.size_bytes, vulkanCardGb, 0) === "fits")
    ) {
      return variant;
    }
  }
  return null;
}

export function recommendedQuantForDevice<T extends GgufVariantSizes>(
  variants: readonly T[],
  fitOf: (sizeBytes: number) => GgufFitClass,
  preferred: T | null = null,
  gpuGb = 0,
  tablesStream = false,
): T | null {
  const fitOfVariant = (variant: T) =>
    classifyVariantFitOnCard(fitOf, variant, gpuGb);
  // Zero size means unknown and must not compete as comfortable.
  const sized = variants.filter((variant) => ggufVariantFitSizeBytes(variant) > 0);
  if (sized.length === 0) return null;
  const bySizeDesc = [...sized].sort(
    (left, right) => right.size_bytes - left.size_bytes,
  );
  const smallestFootprint = bySizeDesc.reduce((best, variant) =>
    ggufVariantFitSizeBytes(variant) < ggufVariantFitSizeBytes(best)
      ? variant
      : best,
  );
  const hasDefault = preferred !== null && variants.includes(preferred);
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

/** GiB saved by the quantised text encoder. */
function autoQuantTextEncoderSavingGb(artifact: ModelArtifact): number {
  const te = artifact.autoQuantTextEncoderGb;
  return te ? Math.max(0, te.denseGb - te.quantisedGb) : 0;
}

/** Pre-quantised transformer plus companions, with the text encoder at the size an auto load takes. */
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
  // A dense scheme implies a CUDA bf16 card, where auto loads the quantised encoder.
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
    // Auto-routing to a gated repo fails without a token.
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
  // STT retries on CPU so RAM counts, but use the larger device, not the sum.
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
    if (a.format === "gguf") return true;
    if (a.offloadFitTiers?.length) {
      return artifactOffloadTiers(a, budget).some(
        (tier) => offloadTierMet(tier, budget),
      );
    }
    const sizeGb = residentSizeGb(group, a, budget, budgetGb);
    return sizeGb !== undefined && sizeGb <= budgetGb;
  });
}
