// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** `server` is null when the server has no calls to list and unload its models. */
export interface ServerModels {
  server: "llama_swap" | "llama_server" | "ollama" | "lm_studio" | null;
  can_load: boolean;
  models: {
    id: string;
    state: "loaded" | "loading" | "unloading" | "unloaded" | "failed";
  }[];
}

// The backend asks no other provider type.
const SERVER_MODEL_PROVIDERS = new Set(["ollama", "llama_cpp", "custom"]);

export function mayManageServerModels(
  provider: {
    providerType: string;
    backendProviderType?: string;
    sharedByOwner?: boolean;
  },
  { enabled, isOwner }: { enabled: boolean; isOwner: boolean },
): boolean {
  return (
    enabled &&
    isOwner &&
    provider.sharedByOwner !== true &&
    SERVER_MODEL_PROVIDERS.has(
      provider.backendProviderType ?? provider.providerType,
    )
  );
}

/** What the row shows: models in memory or on their way, and the ones a Load menu can offer. */
export function serverModelGroups(data: ServerModels | null) {
  const models = data?.server ? data.models : [];
  const idle = (state: string) => state === "unloaded" || state === "failed";
  return {
    resident: models.filter(({ state }) => !idle(state)),
    loadable: data?.can_load ? models.filter(({ state }) => idle(state)) : [],
    moving: models.some(
      ({ state }) => state === "loading" || state === "unloading",
    ),
  };
}
