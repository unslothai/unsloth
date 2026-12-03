// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { PROVIDER_LOGOS } from "../hub/lib/provider-logos";

const HUB_PROVIDER_IDS = new Map([
  ["openai", "openai"],
  ["openai_codex", "openai"],
  ["mistral", "mistralai"],
  ["deepseek", "deepseek-ai"],
  ["huggingface", "huggingface"],
  ["qwen", "qwen"],
  ["qwencloud", "qwen"],
  ["minimax", "minimax"],
  ["xai", "xai-org"],
  ["nvidia", "nvidia"],
  ["cohere", "cohere"],
  ["azure", "microsoft"],
]);

const HUB_LOGO_PATHS = new Map(
  PROVIDER_LOGOS.map(({ id, logoPath }) => [id, logoPath]),
);

const CONNECTION_LOGO_PATHS = new Map([
  ["gemini", "/provider-logos/gemini.svg"],
  ["anthropic", "/provider-logos/claude.svg"],
  ["openrouter", "/provider-logos/openrouter-mark.svg"],
  ["vllm", "/provider-logos/vllm.svg"],
  ["sglang", "/provider-logos/sglang.png"],
  ["ollama", "/provider-logos/ollama.svg"],
  ["llama_cpp", "/provider-logos/llama_cpp.svg"],
  // Spelled out, not the shared constant: this map is built at module scope, and the chat
  // barrel-cycle guard forbids reading an imported value while modules are still loading.
  ["unsloth_studio", "/unsloth-gem.png"],
  ["liquid", "/provider-logos/liquid.svg"],
  ["typesafe", "/provider-logos/typesafe.svg"],
  ["opencode", "/provider-logos/opencode.svg"],
  ["opencode_go", "/provider-logos/opencode.svg"],
  ["zai", "/provider-logos/zai.svg"],
  ["kimi", "/provider-logos/moonshot.svg"],
  ["vertex", "/provider-logos/vertex.svg"],
  ["bedrock", "/provider-logos/bedrock.svg"],
  ["perplexity", "/provider-logos/perplexity.svg"],
  ["vercel", "/provider-logos/vercel.svg"],
]);

export function providerLogoPath(
  providerType: string | undefined | null,
): string | undefined {
  if (!providerType) return undefined;
  const hubId = HUB_PROVIDER_IDS.get(providerType);
  return hubId
    ? HUB_LOGO_PATHS.get(hubId)
    : CONNECTION_LOGO_PATHS.get(providerType);
}
