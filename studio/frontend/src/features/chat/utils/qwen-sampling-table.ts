// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { parseExternalModelId } from "../external-providers";
import type { PersistedInferenceParams } from "../types/runtime";

export type QwenThinkingParams = {
  temperature: number;
  topP: number;
  topK: number;
  minP: number;
  presencePenalty?: number;
};

const QWEN_CARD = /(?:^|[^a-z0-9])(qwen3\.[568])(?:[-_:\\/](\d+b))?(?![a-z0-9])/g;
const QWEN_CARD_THINKING: Record<string, readonly [number, number]> = {
  "qwen3.5": [1.0, 1.5],
  "qwen3.5-397b": [0.6, 0.0],
  "qwen3.6": [1.0, 1.5],
  "qwen3.6-27b": [1.0, 0.0],
  "qwen3.8": [1.0, 0.0],
};

const OLLAMA_MANIFEST_REF_PREFIX = "ollama-manifest:";

/** Compare exactly: two manifests differing only by case are two files. */
export function isOllamaManifestRef(modelId: string): boolean {
  return modelId.startsWith(OLLAMA_MANIFEST_REF_PREFIX);
}

/** Wrappers percent-encode, so decode before the boundary match. */
function bareModelId(checkpoint: string): string {
  const external = parseExternalModelId(checkpoint)?.modelId;
  if (external !== undefined) {
    return external;
  }
  if (checkpoint.startsWith(OLLAMA_MANIFEST_REF_PREFIX)) {
    const ref = checkpoint.slice(OLLAMA_MANIFEST_REF_PREFIX.length);
    try {
      return decodeURIComponent(ref);
    } catch {
      return ref;
    }
  }
  return checkpoint;
}

/** Mirrors "patterns" in studio/backend/assets/configs/inference_defaults.json. */
export const MODEL_FAMILIES = [
  "moss-tts-local-transformer-v1.5", "moss-tts-nano", "qwen4", "qwen3.8", "qwen3.6", "qwen3.5",
  "qwen3-coder", "qwen3-next", "qwen3-vl", "qwen3", "qwen2.5-coder", "qwen2.5-vl",
  "qwen2.5-omni", "qwen2.5-math", "qwen2.5", "qwen2-vl", "qwen2", "qwq", "gemma-4", "gemma-3n",
  "gemma-3", "medgemma", "gemma-2", "inkling-2", "muse-spark", "muse-glimmer", "llama-4",
  "llama-3.3", "llama-3.2", "llama-3.1", "llama-3", "phi-4", "phi-3", "mistral-nemo",
  "mistral-small", "mistral-large", "magistral", "ministral", "devstral", "pixtral",
  "deepseek-v4", "deepseek-r1", "deepseek-v3", "deepseek-ocr", "glm-5", "glm-4", "nemotron-3.5",
  "nemotron", "minimax-m2.7", "minimax-m2.5", "minimax", "gpt-oss", "granite-4", "kimi-k3",
  "kimi-k2", "kimi", "lfm2", "smollm", "olmo", "falcon", "ernie", "seed", "grok", "mimo",
];

function familyName(checkpoint: string): string {
  const id = bareModelId(checkpoint).toLowerCase();
  const parts = id.split(/[\\/]/);
  const named = parts.map((part) => MODEL_FAMILIES.some((family) => part.includes(family)));
  return parts.slice(Math.max(named.lastIndexOf(true), 0)).join("/");
}

function qwenCardThinking(name: string): readonly [number, number] | null {
  const family = MODEL_FAMILIES.find((pattern) => name.includes(pattern));
  const card = [...name.matchAll(QWEN_CARD)].filter((match) => match[1] === family).at(-1);
  if (!card) return null;
  return QWEN_CARD_THINKING[`${card[1]}-${card[2]}`] ?? QWEN_CARD_THINKING[card[1]];
}

export function isPresenceBumpQwen(modelId: string): boolean {
  return qwenCardThinking(familyName(modelId)) !== null;
}

// Mirrors _QUANT_LABEL_RE and _LOW_BIT_QUANT_RE in the backend's inference_config.py.
const QUANT_LABEL = /(?:^|[-_./\\:\s])((?:i?q\d|b?f16|f32)[a-z0-9_]*)/g;
const LOW_BIT_QUANT = /^(?:iq1_|iq2_xxs(?:_|$))/;
const LOW_BIT_SAMPLING = { minP: 0.01, presencePenalty: 1.5 };

/** The first name with a quant label decides, and in a path its last label: a file outranks its folders. */
function isLowBitQuant(...names: (string | null | undefined)[]): boolean {
  for (const name of names) {
    const label = [...(name ?? "").toLowerCase().matchAll(QUANT_LABEL)].at(-1);
    if (label) return LOW_BIT_QUANT.test(label[1]);
  }
  return false;
}

function thinkingParams(
  name: string,
  thinkingOn: boolean,
  lowBit: boolean,
): QwenThinkingParams | null {
  const isQwen4 = /(?:^|[^a-z0-9])qwen4(?:$|[^a-z0-9])/.test(name);
  if (!isQwen4 && !name.includes("qwen3")) {
    return null;
  }
  const card = isQwen4 ? ([1, 0] as const) : qwenCardThinking(name);
  const base = thinkingOn
    ? { temperature: card?.[0] ?? 0.6, topP: 0.95, topK: 20, minP: 0 }
    : { temperature: 0.7, topP: 0.8, topK: 20, minP: 0 };
  if (!card) return base;
  const params = { ...base, presencePenalty: thinkingOn ? card[1] : 1.5 };
  return lowBit ? { ...params, ...LOW_BIT_SAMPLING } : params;
}

export function resolveQwenThinkingParams(
  checkpoint: string,
  thinkingOn: boolean,
  variant?: string | null,
): QwenThinkingParams | null {
  const lowBit = isLowBitQuant(variant, bareModelId(checkpoint));
  return thinkingParams(familyName(checkpoint), thinkingOn, lowBit);
}

/** Saved values are kept per model, not per quant: a row that holds the other quant size's defaults gets this one's. */
export function otherQuantDefaults(
  row: PersistedInferenceParams,
  checkpoint: string,
  variant?: string | null,
): Pick<QwenThinkingParams, "minP" | "presencePenalty"> | null {
  if ((row.repetitionPenalty ?? 1) !== 1) return null;
  const name = familyName(checkpoint);
  const lowBit = isLowBitQuant(variant, bareModelId(checkpoint));
  for (const thinkingOn of [true, false]) {
    const other = thinkingParams(name, thinkingOn, !lowBit);
    const own = thinkingParams(name, thinkingOn, lowBit);
    if (!other || !own || own.minP === other.minP) return null;
    if (Object.entries(other).every(([key, value]) => row[key as keyof QwenThinkingParams] === value)) {
      return { minP: own.minP, presencePenalty: own.presencePenalty };
    }
  }
  return null;
}
