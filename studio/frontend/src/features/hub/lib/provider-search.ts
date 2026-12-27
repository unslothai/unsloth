// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { PROVIDER_LOGOS, type ProviderLogo } from "./provider-logos.ts";

const QUERY_ALIASES: Readonly<Record<string, readonly string[]>> = {
  "meta-llama": ["meta", "facebook"],
  qwen: ["alibaba", "alibaba cloud", "qwen"],
  "zai-org": ["zai", "z.ai", "zhipu", "zhipu ai", "thudm"],
  google: ["google", "deepmind", "google deepmind"],
  "deepseek-ai": ["deepseek"],
  moonshotai: ["moonshot"],
  mistralai: ["mistral"],
  "xai-org": ["xai"],
  minimax: ["minimax"],
  huggingface: ["hf"],
  cohere: ["cohere", "coherelabs"],
};

export function providerHubOrgs(provider: ProviderLogo): readonly string[] {
  return provider.owners ?? [];
}

const normalize = (value: string) => value.toLowerCase().replace(/[\s._-]+/g, "");

export function matchProviderByQuery(query: string): ProviderLogo | null {
  const needle = normalize(query);
  if (!needle) {
    return null;
  }
  for (const provider of PROVIDER_LOGOS) {
    const names = [
      provider.id,
      provider.name,
      ...(provider.owners ?? []),
      ...(QUERY_ALIASES[provider.id] ?? []),
    ];
    if (names.some((name) => normalize(name) === needle)) {
      return provider;
    }
  }
  return null;
}

/** Drops terms containing a shorter one, since Hub matches substrings. */
export function providerSearchTerms(provider: ProviderLogo): string[] {
  const terms = [...provider.prefixes, ...(provider.stems ?? [])]
    .map((term) => term.replace(/-+$/, "").toLowerCase())
    .filter(Boolean);
  const unique = [...new Set(terms)].sort((a, b) => a.length - b.length);
  return unique.filter(
    (term, i) => !unique.slice(0, i).some((shorter) => term.includes(shorter)),
  );
}
