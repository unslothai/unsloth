// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface ResolvedControl {
  value: string | boolean | null;
  requested?: string | boolean | null;
  source: "auto" | "explicit";
  // "applied" | "fell_back" | "unsupported"; absent on older backends.
  status?: string;
  reason: string;
  engaged?: boolean | string;
  impl?: string | null;
  modules?: number | null;
  routed?: Record<string, number>;
}

export type ResolvedBadgeTone = "auto" | "warn";

export interface ResolvedBadgeInfo {
  label: string;
  tone: ResolvedBadgeTone;
  tooltip: string;
}

export const PRECISION_REFUSAL_TITLE = "Requested precision is not available";

/** Mirrors the backend constant. */
export const DENSE_QUANT_KINDS = ["gguf", "pipeline"] as const;

export function isDenseQuantKind(kind: string | null | undefined): boolean {
  return (DENSE_QUANT_KINDS as readonly string[]).includes(
    (kind ?? "").trim().toLowerCase(),
  );
}

export function isPrecisionRefusal(message: string): boolean {
  return /_quant='[^']*' could not be used/.test(message);
}

function isOff(value: string | boolean | null | undefined): boolean {
  if (value === null || value === undefined || value === false) return true;
  if (value === true) return false;
  const text = String(value).trim().toLowerCase().replace(/-/g, "_");
  return text === "" || text === "none" || text === "off" || text === "0";
}

const ENGINE_LABELS: Record<string, string> = { sd_cpp: "Native", diffusers: "Diffusers", mlx: "MLX" };

export function formatResolvedValue(key: string, value: string | boolean | null | undefined): string {
  if (key === "cpu_offload") return value ? "On" : "Off";
  if (key === "engine" && typeof value === "string") {
    return ENGINE_LABELS[value] ?? value.toUpperCase();
  }
  if (value === null || value === undefined || value === "") return "Off";
  if (typeof value === "boolean") return value ? "On" : "Off";
  if (value === "_native_cudnn" || value.toLowerCase() === "cudnn") return "cuDNN";
  if (value === "sage_hub") return "SAGE";
  if (value === "unsloth_int8") return "INT8";
  if (value === "deferred") return "On from 3rd image";
  if (key === "transformer_quant" && value.toLowerCase() === "int8") return INT8_OPTION;
  return value.toUpperCase();
}

/** INT8 and FP8 are two settings, but one build of a model: the one Studio lists as Fast FP8. */
export const INT8_OPTION = "Fast FP8 (INT8)";

const EIGHT_BIT = new Set(["int8", "fp8", "mxfp8"]);

function fastFp8Or(value: string | boolean | null | undefined, label: string): string {
  return EIGHT_BIT.has(String(value ?? "").toLowerCase()) ? "Fast FP8" : label;
}

/** Unknown newer statuses are not shown as failures. */
export function isResolvedHonored(resolved: ResolvedControl | undefined | null): boolean {
  if (!resolved) return true;
  if (resolved.source === "auto") return true;
  if (resolved.status) return resolved.status !== "fell_back" && resolved.status !== "unsupported";
  const requested = resolved.requested;
  if (requested === undefined || requested === null) return true;
  if (isOff(requested) && isOff(resolved.value)) return true;
  return (
    String(requested).trim().toLowerCase().replace(/-/g, "_") ===
    String(resolved.value ?? "").trim().toLowerCase().replace(/-/g, "_")
  );
}

export function resolvedBadge(
  key: string,
  resolved: ResolvedControl | undefined | null,
): ResolvedBadgeInfo | null {
  if (!resolved) return null;
  const engaged = formatResolvedValue(key, resolved.value);
  if (!isResolvedHonored(resolved)) {
    const asked = formatResolvedValue(key, resolved.requested ?? null);
    const verb = resolved.status === "unsupported" ? "not supported" : "not applied";
    return {
      label: `${asked} → ${engaged}`,
      tone: "warn",
      tooltip: resolved.reason
        ? `You requested ${asked}; ${engaged} was used because ${resolved.reason}.`
        : `You requested ${asked}, but it was ${verb} here; ${engaged} was used instead.`,
    };
  }
  if (resolved.source !== "auto") return null;
  const took = key === "transformer_quant" ? fastFp8Or(resolved.value, engaged) : engaged;
  return { label: `Auto: ${took}`, tone: "auto", tooltip: resolved.reason };
}

export function resolvedSelectValue<T extends string>(
  resolved: ResolvedControl | undefined | null,
  toOption: (value: string) => T | null,
): T | null {
  if (!resolved) return null;
  if (resolved.source === "auto") return toOption("auto");
  const source = isResolvedHonored(resolved) ? resolved.requested : resolved.value;
  if (source === undefined) return null;
  if (source === null) return toOption("none");
  if (typeof source === "boolean") return toOption(source ? "on" : "none");
  return toOption(String(source));
}

export function engagedAttentionBackend(status: {
  attention_backend?: string | null;
  resolved?: Record<string, ResolvedControl> | null;
}): string | null {
  const live = status.resolved?.attention_backend?.value;
  const value = typeof live === "string" && live ? live : status.attention_backend;
  return value && value !== "native" ? value : null;
}

/** Keeps the user's pick on fallback, so the next load retries it. */
export function resolvedRequestSelectValue<T extends string>(
  resolved: ResolvedControl | undefined | null,
  toOption: (value: string) => T | null,
): T | null {
  if (!resolved || resolved.source === "auto" || isResolvedHonored(resolved)) {
    return resolvedSelectValue(resolved, toOption);
  }
  const requested = resolved.requested;
  if (requested === undefined || requested === null || typeof requested === "boolean") return null;
  return toOption(String(requested));
}

/** Omits values the backend rewrites at generation, to keep unloaded picks. */
export function resolvedSeedKey(
  resolved: Record<string, ResolvedControl> | null | undefined,
): string | null {
  if (!resolved) return null;
  const part = (control: ResolvedControl | undefined, withValue: boolean): string => {
    if (!control) return "";
    const engaged = withValue ? String(control.value ?? "") : "";
    return `${control.source}:${String(control.requested ?? "")}:${engaged}`;
  };
  return [
    part(resolved.transformer_quant, true),
    part(resolved.text_encoder_quant, true),
    part(resolved.memory_mode, true),
    part(resolved.attention_backend, false),
    part(resolved.int8_attention, true),
    part(resolved.family_override, true),
    part(resolved.lora_fuse, false),
  ].join("|");
}

/** sd.cpp reports `dtype: "gguf"` with no `engine`/`model_kind`. */
export function isNativeEngineStatus(status: {
  engine?: string | null;
  dtype?: string | null;
}): boolean {
  const engine = String(status.engine ?? "").trim().toLowerCase();
  if (engine) return engine.includes("sd_cpp") || engine.includes("sd.cpp") || engine === "native";
  return status.dtype === "gguf";
}

export function engineWeightsPrompt(
  status:
    | { loaded?: boolean; engine?: string | null; dtype?: string | null; parses_prompt_attention?: boolean | null }
    | null
    | undefined,
): boolean {
  return Boolean(status?.loaded && isNativeEngineStatus(status) && status.parses_prompt_attention !== false);
}

/** A bitsandbytes name keeps the spelling the model list uses. */
export function storedPrecisionLabel(value: string | null | undefined): string | null {
  if (!value) return null;
  return value.startsWith("bnb-") ? value : value.toUpperCase();
}

export function denseTransformerBuildLabel(status: {
  model_kind?: string | null;
  dtype?: string | null;
  transformer_stored_precision?: string | null;
}): string {
  if (status.model_kind === "gguf" || status.dtype === "gguf") return "GGUF (as-is)";
  return storedPrecisionLabel(status.transformer_stored_precision) ?? denseDtypeLabel(status.dtype);
}

/** The name of the precision that runs: INT8 and FP8 are the build Studio lists as Fast FP8. */
export function engagedQuantLabel(status: {
  transformer_quant?: string | null;
  resolved?: Record<string, ResolvedControl> | null;
}): string | null {
  if (isOff(status.transformer_quant)) return null;
  const label = String(status.transformer_quant).toUpperCase();
  // FP8 that was set by hand keeps its name: the menu lists it beside Fast FP8.
  return label === "FP8" && status.resolved?.transformer_quant?.source === "explicit"
    ? label
    : fastFp8Or(status.transformer_quant, label);
}

export function loadedTransformerPrecisionLabel(status: {
  loaded?: boolean;
  transformer_quant?: string | null;
  model_kind?: string | null;
  dtype?: string | null;
  gguf_variant?: string | null;
  resolved?: Record<string, ResolvedControl> | null;
  transformer_stored_precision?: string | null;
} | null | undefined): string | null {
  if (!status?.loaded) return null;
  const engaged = engagedQuantLabel(status);
  if (engaged) return engaged;
  if (status.model_kind === "gguf" || status.dtype === "gguf") {
    return status.gguf_variant ? `GGUF · ${status.gguf_variant}` : "GGUF";
  }
  return storedPrecisionLabel(status.transformer_stored_precision) ?? denseDtypeLabel(status.dtype);
}

function denseDtypeLabel(dtype: string | null | undefined): string {
  const text = String(dtype ?? "").trim().toLowerCase();
  if (text.includes("bfloat16") || text === "bf16") return "BF16";
  if (text.includes("float16") || text === "fp16") return "FP16";
  if (text.includes("float32") || text === "fp32") return "FP32";
  if (text.includes("float64")) return "FP64";
  return "BF16";
}

/** "gguf" means as stored, not BF16: sd.cpp has no runtime TE quant. */
export function denseTextEncoderBuildLabel(status: {
  dtype?: string | null;
  text_encoder_stored_precision?: string | null;
}): string {
  if (status.dtype === "gguf") return "As in checkpoint";
  return storedPrecisionLabel(status.text_encoder_stored_precision) ?? denseDtypeLabel(status.dtype);
}

const DENOISER_PLACEMENTS: Record<string, { label: string; detail: string }> = {
  resident: {
    label: "Transformer on GPU",
    detail:
      "The transformer stays on the GPU, so every denoise step runs at resident speed. Only components used once per prompt, such as the text encoders, stream from CPU.",
  },
  partial: {
    label: "Transformer partly streamed",
    detail:
      "Part of the transformer stays on the GPU and the rest streams from CPU on every denoise step (slower than resident).",
  },
  streamed: {
    label: "Transformer streamed",
    detail:
      "Every transformer block streams from CPU on every denoise step (slower than resident).",
  },
};

export function denoiserPlacement(
  denoiserOffload: string | null | undefined,
): { label: string; detail: string } | null {
  return (denoiserOffload && DENOISER_PLACEMENTS[denoiserOffload]) || null;
}

export function memoryRecipeValue(
  memoryMode: string | null | undefined,
  offloadPolicy: string | null | undefined,
): string {
  const offloading = offloadPolicy != null && offloadPolicy !== "" && offloadPolicy !== "none";
  if (!offloading) return memoryMode ?? "";
  if (!memoryMode) return `${offloadPolicy} offload`;
  return `${memoryMode} (${offloadPolicy} offload)`;
}
