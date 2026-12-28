// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import {
  bumpInventoryVersion,
  invalidateGgufVariantsCache,
} from "@/features/hub";
import { readFastApiError } from "@/lib/format-fastapi-error";

export type HuggingFaceCacheSettings = {
  cacheHome: string;
  hubCache: string;
  xetCache: string;
  source: "default" | "studio" | "environment";
  editable: boolean;
  isCustom: boolean;
  available: boolean;
  writable: boolean;
  freeBytes: number | null;
  environmentVariable: string | null;
};

type ApiHuggingFaceCacheSettings = {
  cache_home: string;
  hub_cache: string;
  xet_cache: string;
  source: HuggingFaceCacheSettings["source"];
  editable: boolean;
  is_custom: boolean;
  available: boolean;
  writable: boolean;
  free_bytes: number | null;
  environment_variable: string | null;
};

function fromApi(value: ApiHuggingFaceCacheSettings): HuggingFaceCacheSettings {
  return {
    cacheHome: value.cache_home,
    hubCache: value.hub_cache,
    xetCache: value.xet_cache,
    source: value.source,
    editable: value.editable,
    isCustom: value.is_custom,
    available: value.available,
    writable: value.writable,
    freeBytes: value.free_bytes,
    environmentVariable: value.environment_variable,
  };
}

export async function loadHuggingFaceCacheSettings() {
  const response = await authFetch("/api/settings/hugging-face-cache");
  if (!response.ok) {
    throw new Error(
      await readFastApiError(
        response,
        "Failed to load the model cache location",
      ),
    );
  }
  return fromApi(await response.json());
}

export async function updateHuggingFaceCacheSettings(cacheHome: string | null) {
  const response = await authFetch("/api/settings/hugging-face-cache", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ cache_home: cacheHome }),
  });
  if (!response.ok) {
    throw new Error(
      await readFastApiError(
        response,
        "Failed to update the model cache location",
      ),
    );
  }
  const settings = fromApi(await response.json());
  bumpInventoryVersion();
  invalidateGgufVariantsCache();
  return settings;
}
