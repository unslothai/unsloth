// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { listProviderModelCapabilities } from "./api/providers-api";
import type { ExternalProviderConfig } from "./external-providers";
import { providerLiveCatalogKey, setProviderModelCatalog } from "./model-catalog";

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
