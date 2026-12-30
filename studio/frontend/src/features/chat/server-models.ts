// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface ServerModels {
  server: "llama_swap" | "llama_server" | "ollama" | "lm_studio" | null;
  can_load: boolean;
  models: {
    id: string;
    state: "loaded" | "loading" | "unloading" | "unloaded" | "failed";
  }[];
}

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

/** Ollama finishes a running reply before it lets a model go, and lists it as loaded until then. */
export function withLeaving(
  data: ServerModels | null,
  leaving: string | null,
): ServerModels | null {
  if (!data || leaving === null) return data;
  return {
    ...data,
    models: data.models.map((model) =>
      model.id === leaving && model.state === "loaded"
        ? { ...model, state: "unloading" }
        : model,
    ),
  };
}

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
