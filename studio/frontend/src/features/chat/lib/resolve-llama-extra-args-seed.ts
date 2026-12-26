// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export function resolveLlamaExtraArgsSeed({
  incoming,
  isGguf,
  hydratingExistingModel,
  seedLoadParams,
}: {
  incoming: string[] | null | undefined;
  isGguf: boolean;
  hydratingExistingModel: boolean;
  seedLoadParams: boolean;
}): { loadedLlamaExtraArgs?: string[] | null } {
  if (!seedLoadParams) {
    return {};
  }
  if (incoming !== undefined) {
    return isGguf ? { loadedLlamaExtraArgs: incoming ?? null } : {};
  }
  // Don't carry args across models
  return hydratingExistingModel ? { loadedLlamaExtraArgs: null } : {};
}
