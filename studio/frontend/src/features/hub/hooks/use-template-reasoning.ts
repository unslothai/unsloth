// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";
import { fetchTemplateReasoningSupport } from "@/features/model-picker";
import { useHfTokenStore } from "../stores/hf-token-store";

const CACHE_MAX_ENTRIES = 100;
const cache = new Map<string, boolean | null>();

function remember(key: string, value: boolean | null): void {
  cache.delete(key);
  cache.set(key, value);
  while (cache.size > CACHE_MAX_ENTRIES) {
    const oldest = cache.keys().next().value;
    if (oldest === undefined) break;
    cache.delete(oldest);
  }
}

/** Reasoning support read from the chat template; undefined while unknown or unreadable. A quant
 *  repo often ships its template only inside the weights, so the base model's is the fallback. */
export function useTemplateReasoning(
  modelName: string | null,
  baseModelName?: string | null,
): boolean | undefined {
  const token = useHfTokenStore((s) => s.token);
  const names = [modelName, baseModelName].filter(
    (name, index, all): name is string =>
      Boolean(name) && all.indexOf(name) === index,
  );
  const key = names.length > 0 ? `${names.join("\n")}\n${token}` : null;
  const [fetched, setFetched] = useState<{
    key: string;
    value: boolean | null;
  } | null>(null);

  // biome-ignore lint/correctness/useExhaustiveDependencies: key summarizes names and token
  useEffect(() => {
    if (!key || cache.has(key)) return;
    const controller = new AbortController();
    void (async () => {
      let value: boolean | null = null;
      for (const name of names) {
        value = await fetchTemplateReasoningSupport(
          name,
          token || null,
          controller.signal,
        );
        if (value !== null) break;
      }
      if (controller.signal.aborted) return;
      remember(key, value);
      setFetched({ key, value });
      // A failure is not cached, so a transient one does not pin the heuristic.
    })().catch(() => undefined);
    return () => controller.abort();
  }, [key]);

  if (!key) return undefined;
  const value = cache.has(key)
    ? cache.get(key)
    : fetched?.key === key
      ? fetched.value
      : null;
  return value ?? undefined;
}
