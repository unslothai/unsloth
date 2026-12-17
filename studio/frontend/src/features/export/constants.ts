// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { TrainingMethod } from "@/types/training";
import { formatBytes } from "../hub/lib/format.ts";

export type ExportMethod = "merged" | "lora" | "gguf";

export const EXPORT_METHODS: {
  value: ExportMethod;
  title: string;
  description: string;
  tooltip: string;
  badge?: string;
}[] = [
  {
    value: "merged",
    title: "Merged Model",
    description: "Full 16-bit model ready for inference.",
    tooltip:
      "Merges adapter weights into the base model. Best for direct deployment with vLLM or TGI.",
  },
  {
    value: "lora",
    title: "LoRA Only",
    description: "Lightweight adapter files. Needs base model.",
    tooltip:
      "Exports only the trained adapter. Pair with the base model at inference time to save storage.",
  },
  {
    value: "gguf",
    title: "GGUF / Llama.cpp",
    description: "Quantized formats for local AI runners.",
    tooltip:
      "Converts to GGUF for llama.cpp, Ollama, and other local runners. Pick a quantization level below.",
  },
];

export const QUANT_OPTIONS: {
  value: string;
  label: string;
  recommended?: boolean;
  imatrix?: boolean; // IQ quants require an importance matrix
}[] = [
  { value: "iq2_xxs", label: "IQ2_XXS", imatrix: true },
  { value: "iq2_m", label: "IQ2_M", imatrix: true },
  { value: "iq3_xxs", label: "IQ3_XXS", imatrix: true },
  { value: "iq4_xs", label: "IQ4_XS", imatrix: true },
  { value: "q2_k_l", label: "Q2_K_L" },
  { value: "q3_k_m", label: "Q3_K_M" },
  { value: "q4_0", label: "Q4_0" },
  { value: "q4_1", label: "Q4_1" },
  { value: "q4_k_m", label: "Q4_K_M", recommended: true },
  { value: "q5_k_m", label: "Q5_K_M" },
  { value: "q6_k", label: "Q6_K" },
  { value: "q8_0", label: "Q8_0" },
  { value: "bf16", label: "BF16" },
  { value: "f16", label: "F16" },
];

/**
 * Merged-export backends: "plain" (16-bit), "compressed" (compressed-tensors, NVIDIA only),
 * "torchao" (portable FP8/INT8), "qat" (torchao in a QAT run's trained scheme, shown only for
 * such runs). `needsNvidia` entries are hidden elsewhere.
 */
export type MergedBackend = "plain" | "compressed" | "torchao" | "qat";

export type MergedFormatOption = {
  value: string;
  label: string;
  bits: number;
  backend: MergedBackend;
  group: string;
  common: boolean;
  needsNvidia: boolean;
  needsCalibration?: boolean;
  hint: string;
  formatType?: string;
};

/** Kept as a string alias for back-compat with callers that typed the old union. */
export type MergedFormat = string;

export const MERGED_FORMATS: MergedFormatOption[] = [
  {
    value: "16-bit",
    label: "16-bit",
    bits: 16,
    backend: "plain",
    group: "16-bit",
    common: true,
    needsNvidia: false,
    hint: "Full precision, runs anywhere.",
    formatType: "16-bit (FP16)",
  },
  {
    value: "fp8",
    label: "FP8",
    bits: 8,
    backend: "compressed",
    group: "FP8",
    common: true,
    needsNvidia: true,
    hint: "Dynamic per-token FP8 (W8A8) for vLLM. Data-free.",
  },
  {
    value: "torchao_fp8",
    label: "FP8 (portable)",
    bits: 8,
    backend: "torchao",
    group: "Portable",
    common: true,
    needsNvidia: false,
    hint: "Device-agnostic FP8 (torchao). Produces on any hardware; loads in vLLM.",
  },
  {
    value: "w8a8",
    label: "INT8 (W8A8)",
    bits: 8,
    backend: "compressed",
    group: "INT",
    common: true,
    needsNvidia: true,
    hint: "8-bit weights and 8-bit activations for vLLM. Data-free.",
  },
  {
    value: "torchao_int8",
    label: "INT8 (portable)",
    bits: 8,
    backend: "torchao",
    group: "Portable",
    common: true,
    needsNvidia: false,
    hint: "Device-agnostic INT8 (torchao). Produces on any hardware; loads in vLLM.",
  },
  {
    value: "fp8_static",
    label: "FP8 Static",
    bits: 8,
    backend: "compressed",
    group: "FP8",
    common: false,
    needsNvidia: true,
    needsCalibration: true,
    hint: "Static per-tensor FP8. Calibrates on data.",
  },
  {
    value: "w8a16",
    label: "INT8 (W8A16)",
    bits: 8,
    backend: "compressed",
    group: "INT",
    common: false,
    needsNvidia: true,
    hint: "8-bit weight-only. Data-free.",
  },
  {
    value: "mxfp8",
    label: "MXFP8",
    bits: 8,
    backend: "compressed",
    group: "MXFP",
    common: false,
    needsNvidia: true,
    hint: "Microscaling FP8. Needs a newer compressed-tensors stack.",
  },
  {
    value: "w4a16",
    label: "INT4 (W4A16)",
    bits: 4,
    backend: "compressed",
    group: "INT",
    common: true,
    needsNvidia: true,
    hint: "4-bit weight-only (GPTQ-style) for vLLM. Data-free.",
  },
  {
    value: "mxfp4",
    label: "MXFP4",
    bits: 4,
    backend: "compressed",
    group: "MXFP",
    common: true,
    needsNvidia: true,
    hint: "Microscaling FP4 (W4A4) for vLLM. Data-free.",
  },
  {
    value: "nvfp4",
    label: "NVFP4",
    bits: 4,
    backend: "compressed",
    group: "FP4",
    common: true,
    needsNvidia: true,
    needsCalibration: true,
    hint: "NVIDIA FP4 (W4A4) for vLLM. Calibrates on data.",
  },
  {
    value: "qat",
    label: "Trained QAT scheme",
    bits: 4,
    backend: "qat",
    group: "QAT",
    common: true,
    needsNvidia: false,
    hint: "Quantized with torchao in the scheme this run trained with (QAT), so it keeps the accuracy QAT trained for. Saved to a folder ending in -torchao.",
  },
];

export function findMergedFormat(value: string): MergedFormatOption | undefined {
  return MERGED_FORMATS.find((f) => f.value === value);
}

export function mergedFormatPayload(value: string): {
  formatType: string;
  compressedMethod: string | null;
} {
  const opt = findMergedFormat(value);
  if (!opt || opt.backend === "plain") {
    return {
      formatType: opt?.formatType ?? "16-bit (FP16)",
      compressedMethod: null,
    };
  }
  return { formatType: "16-bit (FP16)", compressedMethod: opt.value };
}

export const Q4NX_SOURCE_QUANTS = ["q4_0", "q4_1", "q4_k_m"];

/** Approximate llama.cpp bits per weight; GGUF size ~= fp16_bytes * bpw / 16. */
export const GGUF_BPW: Record<string, number> = {
  iq2_xxs: 2.06,
  iq2_m: 2.7,
  iq3_xxs: 3.06,
  iq4_xs: 4.25,
  q2_k_l: 3.35,
  q3_k_m: 3.91,
  q4_0: 4.5,
  q4_1: 5.0,
  q4_k_m: 4.83,
  q5_k_m: 5.67,
  q6_k: 6.56,
  q8_0: 8.5,
  bf16: 16,
  f16: 16,
};

const FP16_BPW = 16;

export function estimateQuantBytes(
  fp16Bytes: number | null | undefined,
  quant: string,
): number | null {
  if (!fp16Bytes || fp16Bytes <= 0) {
    return null;
  }
  const bpw = GGUF_BPW[quant];
  if (bpw == null) {
    return null;
  }
  return fp16Bytes * (bpw / FP16_BPW);
}

export function formatQuantSize(
  fp16Bytes: number | null | undefined,
  quant: string,
): string {
  const bytes = estimateQuantBytes(fp16Bytes, quant);
  return bytes == null ? "" : `~${formatBytes(bytes)}`;
}

export function buildQuantSizeLabels(
  fp16Bytes: number | null | undefined,
): Record<string, string> {
  const out: Record<string, string> = {};
  for (const q of QUANT_OPTIONS) {
    out[q.value] = formatQuantSize(fp16Bytes, q.value);
  }
  return out;
}

export const MOE_GGUF_ADAPTER_HINT =
  "This adapter trains MoE expert weights. If your llama.cpp cannot convert those yet, the export stops and says so; the full-model GGUF export works either way.";

export interface AdapterSizeInfo {
  params?: number | null;
  bytes?: number | null;
  rank?: number | null;
  ggufOuttype?: string | null;
}

// lora_A always quantizes to Q8_0; lora_B (rank-long rows) only when rank is a multiple of 32.
function loraGgufBytesPerParam(outtype: string, rank: number | null | undefined): number | null {
  switch (outtype.toLowerCase()) {
    case "q8_0":
      return rank != null && rank % 32 === 0 ? 34 / 32 : (34 / 32 + 2) / 2;
    case "f16":
    case "bf16":
      return 2;
    case "f32":
      return 4;
    default:
      return null;
  }
}

export function estimateAdapterBytes(adapter: AdapterSizeInfo | null | undefined): number | null {
  if (!adapter) {
    return null;
  }
  if (adapter.ggufOuttype) {
    const perParam = loraGgufBytesPerParam(adapter.ggufOuttype, adapter.rank);
    return perParam != null && adapter.params && adapter.params > 0
      ? Math.round(adapter.params * perParam)
      : null;
  }
  return adapter.bytes && adapter.bytes > 0 ? adapter.bytes : null;
}

export function getEstimatedSize(
  method: ExportMethod | null,
  quantLevels: string[],
  fp16Bytes: number | null | undefined,
  adapter?: AdapterSizeInfo | null,
): string {
  if (method === "gguf" && quantLevels.length > 0) {
    const perQuant = quantLevels.map((q) => estimateQuantBytes(fp16Bytes, q));
    if (perQuant.some((b) => b == null)) {
      return "";
    }
    let total = 0;
    for (const b of perQuant) {
      total += b ?? 0;
    }
    const label = `~${formatBytes(total)}`;
    return quantLevels.length === 1
      ? label
      : `${label} (${quantLevels.length} files)`;
  }
  if (method === "merged") {
    return fp16Bytes && fp16Bytes > 0 ? `~${formatBytes(fp16Bytes)}` : "";
  }
  if (method === "lora") {
    const adapterBytes = estimateAdapterBytes(adapter);
    if (adapterBytes != null) {
      return `~${formatBytes(adapterBytes)}`;
    }
    return "~100 MB";
  }
  return "";
}

export const METHOD_LABELS: Record<TrainingMethod, string> = {
  qlora: "QLoRA",
  lora: "LoRA",
  full: "Full Fine-tune",
  cpt: "Continued Pretraining",
  grpo: "GRPO",
  preference: "Preference (DPO / ORPO / KTO)",
};

export const GUIDE_STEPS = [
  "Select a training checkpoint to export from",
  "Choose an export method based on your use case",
  "Pick quantization levels if using GGUF",
  "Click Export and choose your destination",
  "Test your model and compare outputs in Chat",
];


/** A null value means unverified (e.g. full_state without a weight probe). */
export interface AdapterFeatures {
  dora?: boolean | null;
  full_state?: boolean | null;
  moe_target_parameters?: boolean | null;
  non_uniform?: boolean | null;
}

export type AdapterFormat = "mlx" | "peft";

/** vLLM rejects DoRA / modules_to_save and ignores per-module rank, so require verified LoRA. */
export function adapterCompatibilityTip(
  format: AdapterFormat,
  features: AdapterFeatures | null | undefined,
): string {
  if (format === "mlx") {
    const base =
      "MLX (default): the native format for mlx-lm and Apple-silicon " +
      "workflows — the format training checkpoints are saved in.";
    return features?.non_uniform
      ? base +
          " Adapters with per-module ranks/alphas exported as MLX require " +
          "Unsloth to load them; stock mlx-lm supports uniform adapters " +
          "only — choose PEFT for maximum compatibility."
      : base;
  }
  const base = "PEFT: the standard Hugging Face adapter format — ";
  if (features == null) {
    return base + "loads in transformers and PEFT.";
  }
  if (features.dora || features.full_state) {
    return base + "loads in transformers/PEFT; not supported by vLLM.";
  }
  if (features.moe_target_parameters) {
    return base + "vLLM support varies and is not guaranteed.";
  }
  if (features.non_uniform) {
    return (
      base +
      "loads in transformers and PEFT. vLLM applies a single global " +
      "rank/alpha — per-module patterned adapters are not supported by vLLM."
    );
  }
  const verifiedPlain =
    features.dora === false &&
    features.full_state === false &&
    features.moe_target_parameters === false &&
    features.non_uniform === false;
  if (!verifiedPlain) {
    return base + "loads in transformers and PEFT.";
  }
  return (
    base +
    "loads in transformers, vLLM, and Unsloth on GPU machines, and " +
    "is required for GGUF adapter export."
  );
}

// The image LoRA route reports a path relative to the exports folder unless the user typed an absolute one.
export function savedLabel(path: string): string {
  return /^([a-zA-Z]:[\\/]|[\\/])/.test(path) ? path : `exports/${path}`;
}

export type ExportTab = "llm" | "diffusion-lora" | "q4nx";

export function resolveExportTab(tab: ExportTab, hasNpu: boolean): ExportTab {
  return tab === "q4nx" && !hasNpu ? "llm" : tab;
}
