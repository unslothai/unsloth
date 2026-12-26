// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { parseExternalModelId } from "../external-providers";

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
  "qwen3-coder-next", "qwen3-coder", "qwen3-next-80b-a3b-thinking", "qwen3-next",
  "qwen3-vl-2b-thinking", "qwen3-vl-4b-thinking", "qwen3-vl-8b-thinking",
  "qwen3-vl-30b-a3b-thinking", "qwen3-vl-32b-thinking", "qwen3-vl-235b-a22b-thinking", "qwen3-vl",
  "qwen3-4b-instruct-2507", "qwen3-30b-a3b-instruct-2507", "qwen3-235b-a22b-instruct-2507", "qwen3",
  "qwen2.5-coder", "qwen2.5-vl", "qwen2.5-omni", "qwen2.5-math", "qwen2.5", "qwen2-vl", "qwen2",
  "qwq", "gemma-4", "gemma-3n", "gemma-3", "medgemma", "gemma-2", "inkling-2", "muse-spark",
  "muse-glimmer", "llama-4", "llama-3.3", "llama-3.2", "llama-3.1", "llama-3", "phi-4-reasoning",
  "phi-4", "phi-3", "nemochonk", "mistral-nemo", "mistral-small-4", "mistral-small",
  "mistral-large-4", "mistral-large-3", "mistral-large", "magistral", "ministral-3-3b-reasoning",
  "ministral-3-8b-reasoning", "ministral-3-14b-reasoning", "ministral", "devstral", "pixtral",
  "deepseek-v4", "deepseek-r1", "deepseek-v3.2-exp", "deepseek-v3.2", "deepseek-v3-0324",
  "deepseek-v3", "deepseek-ocr", "glm-5", "glm-4.6v", "glm-4.1v", "glm-4", "nemotron-3.5",
  "nemotron-3-super", "nemotron-3-ultra", "nemotron-3-nano-4b", "nemotron-nano-9b-v2",
  "nemotron-nano-12b-v2", "nemotron", "minimax-m2.7", "minimax-m2.5", "minimax-m3", "minimax",
  "gpt-oss", "granite-4", "kimi-k3", "kimi-k2.7", "kimi-k2.6", "kimi-k2.5", "kimi-k2-thinking",
  "kimi-k2", "kimi", "lfm2.5-1.2b-thinking", "lfm2.5-8b-a1b", "lfm2.5-vl-3b", "lfm2.5-vl", "lfm2.5",
  "lfm2-vl", "lfm2-24b-a2b", "lfm2", "smollm3", "smollm", "olmo-3", "olmo", "falcon-h1r", "falcon",
  "ernie-4.5-21b-a3b-thinking", "ernie-4.5-vl-28b-a3b-thinking", "ernie-4.5-vl", "ernie-4.5",
  "ernie", "seed-oss", "seed", "grok", "mimo-v2.5", "mimo-v2-flash", "mimo", "laguna-s-2.1",
  "laguna-xs-2.1", "north-mini-code", "ornith-1.5", "ornith-1.0",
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
  const family = MODEL_FAMILIES.find((pattern) => normalized.includes(pattern)) ?? "";
  // Kimi K2.5 and K2.6 think unless told not to; instant mode has its own temperature.
  if (family === "kimi-k2.5" || family === "kimi-k2.6") {
    return { temperature: thinkingOn ? 1 : 0.6, topP: 0.95, topK: -1, minP: 0.01 };
  }
  if (!normalized.includes("qwen3")) {
    return null;
  }

  const card = qwenCardThinking(normalized);
  if (!thinkingOn) {
    const base = { temperature: 0.7, topP: 0.8, topK: 20, minP: 0.0 };
    return card ? { ...base, presencePenalty: 1.5 } : base;
  }
  const vlThinking = /^qwen3-vl-(\d+)b.*-thinking$/.exec(family);
  const temperature = vlThinking ? (Number(vlThinking[1]) < 10 ? 1 : 0.8) : 0.6;
  const base = { temperature, topP: 0.95, topK: 20, minP: 0.0 };
  return card ? { ...base, temperature: card[0], presencePenalty: card[1] } : base;
}
