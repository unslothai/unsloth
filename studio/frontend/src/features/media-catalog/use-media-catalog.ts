// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import type { CatalogGroup } from "@/features/model-picker/components/model-selector/model-catalog";
import { useEffect, useMemo, useSyncExternalStore } from "react";
import {
  EMPTY_MEDIA_CATALOG,
  type MediaScope,
  type MergedMediaCatalog,
  type RecommendedSettings,
  type StarterEntry,
  lookupRecommendedSettings,
  mergeMediaCatalog,
  parseMediaCatalog,
} from "./media-catalog";

let merged: MergedMediaCatalog = mergeMediaCatalog(EMPTY_MEDIA_CATALOG);
let request: Promise<void> | null = null;
// The server answers with the list it has while it downloads a newer one.
const REFETCH_MS = 5_000;
const MAX_REFETCHES = 6;
let refetches = 0;
const listeners = new Set<() => void>();

const subscribe = (listener: () => void) => {
  listeners.add(listener);
  return () => void listeners.delete(listener);
};

export function currentMediaCatalog(): MergedMediaCatalog {
  return merged;
}

/** Once per session. A failure keeps the bundled lists and says nothing; the next mount asks again. */
export function loadMediaCatalog(): Promise<void> {
  request ??= (async () => {
    try {
      const response = await authFetch("/api/inference/media-catalog");
      const body: unknown = response.ok ? await response.json() : null;
      const remote = parseMediaCatalog(body);
      if (!remote) throw new Error("No model updates");
      merged = mergeMediaCatalog(remote);
      for (const listener of listeners) listener();
      if ((body as { refreshing?: boolean }).refreshing && refetches < MAX_REFETCHES) {
        refetches += 1;
        setTimeout(() => {
          request = null;
          void loadMediaCatalog();
        }, REFETCH_MS);
      }
    } catch {
      request = null;
    }
  })();
  return request;
}

export function useMediaCatalog(): MergedMediaCatalog {
  useEffect(() => void loadMediaCatalog(), []);
  return useSyncExternalStore(subscribe, currentMediaCatalog, currentMediaCatalog);
}

export function useImageCatalog(): CatalogGroup[] {
  return useMediaCatalog().image;
}

export function useVideoCatalog(): CatalogGroup[] {
  return useMediaCatalog().video;
}

export function useStarters(scope: MediaScope): readonly StarterEntry[] {
  const { starters } = useMediaCatalog();
  return useMemo(() => starters.filter((entry) => entry.scope === scope), [starters, scope]);
}

export function recommendedSettingsFor(
  modelId: string,
  scope: MediaScope,
  filename?: string | null,
): RecommendedSettings | null {
  return lookupRecommendedSettings(modelId, scope, merged, filename);
}
