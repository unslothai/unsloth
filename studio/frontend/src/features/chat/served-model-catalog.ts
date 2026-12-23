// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { listProviderModelCapabilities } from "./api/providers-api";
import { parseExternalModelId, type ExternalProviderConfig } from "./external-providers";
import {
  providerLiveCatalogKey,
  resolveModelCatalogEntry,
  setProviderModelCatalog,
} from "./model-catalog";
import { useExternalProvidersStore } from "./stores/external-providers-store";

const RETRY_MS = 5_000;
const askedAt = new Map<string, number>();

export async function refreshServedModelCatalog(
  provider: ExternalProviderConfig,
  isCurrent?: () => boolean,
): Promise<void> {
  try {
    const models = await listProviderModelCapabilities({
      providerType: provider.providerType,
      providerId: provider.id,
      apiKey: "",
    });
    if (models.length === 0 || (isCurrent && !isCurrent())) return;
    const catalogKey = providerLiveCatalogKey(provider.providerType, provider);
    setProviderModelCatalog(catalogKey, models, Date.now(), true);
  } catch {
    // Offline: the controls last reported stay.
  }
}

/** Asks again for a model with no answer yet: its server may still have been loading it. */
export function ensureServedModelControls(
  checkpoint: string | null | undefined,
  now: number = Date.now(),
): void {
  const selection = parseExternalModelId(checkpoint);
  if (!selection) return;
  const { providers, connectionsEnabled } = useExternalProvidersStore.getState();
  const provider = connectionsEnabled && providers.find((p) => p.id === selection.providerId);
  if (!provider || provider.providerType !== "llama_cpp") return;
  if (resolveModelCatalogEntry("llama_cpp", selection.modelId, provider)) return;
  if (now - (askedAt.get(provider.id) ?? Number.NEGATIVE_INFINITY) < RETRY_MS) return;
  askedAt.set(provider.id, now);
  void refreshServedModelCatalog(provider);
}
