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
const PRESENCE_BUMP_QWEN = /(?:^|[^a-z0-9])qwen3\.(?:5|6|8)(?:$|[^a-z0-9])/;
const QWEN_NO_THINKING_PRESENCE = /(?:^|[^a-z0-9])qwen3\.(?:8|6[-_:\/]27b|5[-_:\/]397b(?:[-_]a17b)?)(?:$|[^a-z0-9])/;
const QWEN35_397B = /(?:^|[^a-z0-9])qwen3\.5[-_:\/]397b(?:[-_]a17b)?(?:$|[^a-z0-9])/;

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

export function isPresenceBumpQwen(modelId: string): boolean {
  return PRESENCE_BUMP_QWEN.test(bareModelId(modelId).toLowerCase());
}

export function resolveQwenThinkingParams(
  checkpoint: string,
  thinkingOn: boolean,
  variant?: string | null,
): QwenThinkingParams | null {
  const normalized = bareModelId(checkpoint).toLowerCase().replace(/\\/g, "/");
  if (/(?:^|[^a-z0-9])qwen4(?:$|[^a-z0-9])/.test(normalized)) {
    const lowBit = /(?:^|[-_./\\:\s])(?:ud-)?(?:iq1_s|iq1_m|iq2_xxs)(?:$|[-_.\s])/i;
    const smallQuant = lowBit.test(variant ?? "") || lowBit.test(normalized);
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

  const needsPresencePenalty = PRESENCE_BUMP_QWEN.test(normalized);
  if (needsPresencePenalty && thinkingOn) {
    return {
      temperature: QWEN35_397B.test(normalized) ? 0.6 : 1.0,
      topP: 0.95,
      topK: 20,
      minP: 0.0,
      presencePenalty: QWEN_NO_THINKING_PRESENCE.test(normalized) ? 0.0 : 1.5,
    };
  }
  const base = thinkingOn
    ? { temperature: 0.6, topP: 0.95, topK: 20, minP: 0.0 }
    : { temperature: 0.7, topP: 0.8, topK: 20, minP: 0.0 };
  return needsPresencePenalty ? { ...base, presencePenalty: 1.5 } : base;
}
