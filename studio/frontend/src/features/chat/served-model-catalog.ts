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
const CUSTOM_LISTING_MS = 60_000;
const askedAt = new Map<string, number>();

/** They report only what is loaded there. */
const PARTIAL = new Set(["llama_cpp", "vllm", "unsloth_studio"]);

export function reportsServedControls(provider: ExternalProviderConfig): boolean {
  return (
    PARTIAL.has(provider.providerType) ||
    (provider.providerType === "custom" &&
      provider.apiType !== "responses" &&
      customSendsEffort(provider.reasoningConfig))
  );
}

const openQuestions = new Map<string, ReturnType<typeof listProviderModelCapabilities>>();

/** A vLLM or remote Unsloth can take two minutes, and each open request holds one of the browser's few
 * connections to Studio, so callers share one per saved state of the connection. */
function askServer(provider: ExternalProviderConfig) {
  const ask = () =>
    listProviderModelCapabilities({
      providerType: provider.providerType,
      providerId: provider.id,
      apiKey: "",
    });
  if (provider.providerType !== "vllm" && provider.providerType !== "unsloth_studio") return ask();
  const key = JSON.stringify([provider.id, provider.baseUrl, provider.updatedAt]);
  const open = openQuestions.get(key) ?? ask().finally(() => openQuestions.delete(key));
  openQuestions.set(key, open);
  return open;
}

export async function refreshServedModelCatalog(
  provider: ExternalProviderConfig,
  isCurrent?: () => boolean,
): Promise<void> {
  try {
    const models = await askServer(provider);
    const partial = PARTIAL.has(provider.providerType);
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
      : resolveModelCatalogEntry(provider.providerType, selection.modelId, provider) != null;
  if (answered) return;
  if (now - (askedAt.get(provider.id) ?? Number.NEGATIVE_INFINITY) < RETRY_MS) return;
  askedAt.set(provider.id, now);
  void refreshServedModelCatalog(provider);
}
