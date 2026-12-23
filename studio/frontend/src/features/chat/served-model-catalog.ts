// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { listProviderModelCapabilities } from "./api/providers-api";
import { customSendsEffort } from "./custom-reasoning";
import { parseExternalModelId, type ExternalProviderConfig } from "./external-providers";
import {
  providerLiveCatalogKey,
  providerModelCatalogFetchedAt,
  resolveModelCatalogEntry,
  setProviderModelCatalog,
} from "./model-catalog";
import { useExternalProvidersStore } from "./stores/external-providers-store";

const RETRY_MS = 5_000;
/** A restarted server can list other levels. */
const CUSTOM_LISTING_MS = 60_000;
const askedAt = new Map<string, number>();

export function reportsServedControls(provider: ExternalProviderConfig): boolean {
  return (
    provider.providerType === "llama_cpp" ||
    (provider.providerType === "custom" &&
      provider.apiType !== "responses" &&
      customSendsEffort(provider.reasoningConfig))
  );
}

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
    // llama.cpp reports only its loaded models; a Custom listing is the whole answer, even when empty.
    const partial = provider.providerType === "llama_cpp";
    if ((partial && models.length === 0) || (isCurrent && !isCurrent())) return;
    const catalogKey = providerLiveCatalogKey(provider.providerType, provider);
    setProviderModelCatalog(catalogKey, models, Date.now(), partial);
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
  if (!provider || !reportsServedControls(provider)) return;
  const answered =
    provider.providerType === "custom"
      ? now - (providerModelCatalogFetchedAt(providerLiveCatalogKey("custom", provider)) ?? 0) <
        CUSTOM_LISTING_MS
      : resolveModelCatalogEntry("llama_cpp", selection.modelId, provider) != null;
  if (answered) return;
  if (now - (askedAt.get(provider.id) ?? Number.NEGATIVE_INFINITY) < RETRY_MS) return;
  askedAt.set(provider.id, now);
  void refreshServedModelCatalog(provider);
}
