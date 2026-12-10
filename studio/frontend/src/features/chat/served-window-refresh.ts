// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { listProviderModels } from "./api/providers-api";
import {
  type ExternalProviderConfig,
  getExternalProviderApiKey,
  toExternalBackendProviderType,
} from "./external-providers";
import { listingReportsServedWindow } from "./provider-capabilities";
import { learnServedWindows, servedWindowBaseUrl } from "./served-windows";

// A server restarted with another -c / --max-model-len is read again after this.
const SERVED_WINDOW_FRESH_MS = 5 * 60 * 1000;
const readAt = new Map<string, number>();

export function ensureServedWindow(
  provider: ExternalProviderConfig | null | undefined,
  now: number = Date.now(),
): void {
  if (!provider?.id || !listingReportsServedWindow(provider.providerType)) return;
  const key = JSON.stringify([provider.id, servedWindowBaseUrl(provider.baseUrl)]);
  const last = readAt.get(key);
  if (last !== undefined && now - last < SERVED_WINDOW_FRESH_MS) return;
  // Also set on failure: an offline server is not asked on every render.
  readAt.set(key, now);
  listProviderModels({
    providerType: toExternalBackendProviderType(provider.providerType),
    providerId: provider.id,
    apiKey: provider.hasApiKey ? "" : getExternalProviderApiKey(provider.id),
    baseUrl: provider.baseUrl || null,
    extraHeaders: provider.extraHeaders,
  })
    .then((listed) => learnServedWindows(provider, listed))
    .catch(() => {});
}
