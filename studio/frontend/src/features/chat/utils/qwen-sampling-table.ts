// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Kept free of store imports to avoid a cycle with qwen-params.ts. */

import { parseExternalModelId } from "../external-providers";

export type QwenThinkingParams = {
  temperature: number;
  topP: number;
  topK: number;
  minP: number;
  presencePenalty?: number;
};

// Boundary-anchored so "Qwen3.80" or "Qwen3.8B" do not match.
const QWEN_CARD = /(?:^|[^a-z0-9])(qwen3\.[568])(?:[-_:\\/](\d+b))?(?![a-z0-9])/g;
/** [temperature, presence penalty] with Thinking on, as each model card gives them; _QWEN_CARD_THINKING mirrors it. */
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

/** The file name, else its nearest folder, that names a family, with what follows it (an Ollama tag); mirrors get_inference_family. */
function familyName(checkpoint: string): string {
  const id = bareModelId(checkpoint).toLowerCase();
  const parts = id.split(/[\\/]/);
  const named = parts.map((part) => MODEL_FAMILIES.some((family) => part.includes(family)));
  return parts.slice(Math.max(named.lastIndexOf(true), 0)).join("/");
}

/** The card's Thinking values for a name from familyName; null for any other family. */
function qwenCardThinking(name: string): readonly [number, number] | null {
  const family = MODEL_FAMILIES.find((pattern) => name.includes(pattern));
  const card = [...name.matchAll(QWEN_CARD)].filter((match) => match[1] === family).at(-1);
  if (!card) return null;
  return QWEN_CARD_THINKING[`${card[1]}-${card[2]}`] ?? QWEN_CARD_THINKING[card[1]];
}

export function isPresenceBumpQwen(modelId: string): boolean {
  return qwenCardThinking(familyName(modelId)) !== null;
}

export function resolveQwenThinkingParams(
  checkpoint: string,
  thinkingOn: boolean,
  variant?: string | null,
): QwenThinkingParams | null {
  const normalized = familyName(checkpoint);
  if (/(?:^|[^a-z0-9])qwen4(?:$|[^a-z0-9])/.test(normalized)) {
    const lowBit = /(?:^|[-_./\\:\s])(?:ud-)?(?:iq1_s|iq1_m|iq2_xxs)(?:$|[-_.\s])/i;
    const smallQuant = lowBit.test(variant ?? "") || lowBit.test(bareModelId(checkpoint));
    return {
      temperature: thinkingOn ? 1 : 0.7,
      topP: thinkingOn ? 0.95 : 0.8,
      topK: 20,
      minP: smallQuant ? 0.01 : 0,
      presencePenalty: thinkingOn && !smallQuant ? 0 : 1.5,
    };
  }
  if (!normalized.includes("qwen3")) {
    return null;
  }

  const card = qwenCardThinking(normalized);
  if (!thinkingOn) {
    const base = { temperature: 0.7, topP: 0.8, topK: 20, minP: 0.0 };
    return card ? { ...base, presencePenalty: 1.5 } : base;
  }
  const base = { temperature: 0.6, topP: 0.95, topK: 20, minP: 0.0 };
  return card ? { ...base, temperature: card[0], presencePenalty: card[1] } : base;
}
