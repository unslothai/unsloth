// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect } from "react";
import { loadHubSettings } from "@/features/settings/api/hub-settings";
import { setHubPageBase, useHubWebUrl, useMissingHubPageBase } from "@/lib/hf-endpoint";

const pending = new Set<string>();

async function loadSavedPageBase(endpoint: string): Promise<void> {
  if (pending.has(endpoint)) return;
  pending.add(endpoint);
  try {
    const { pageBase, pageBaseRelay } = await loadHubSettings();
    // The route reads current settings, so it may answer for a newer relay than this `endpoint`.
    if (pageBase && pageBaseRelay && endpoint.endsWith(pageBaseRelay)) {
      setHubPageBase(endpoint, pageBase);
    }
  } catch {
    // Not the owner, or offline: the relay URL stays until links next mount.
  } finally {
    pending.delete(endpoint);
  }
}

export function useHubPageUrl(url: string): string {
  const missing = useMissingHubPageBase();
  useEffect(() => {
    if (missing) void loadSavedPageBase(missing);
  }, [missing]);
  return useHubWebUrl(url);
}
