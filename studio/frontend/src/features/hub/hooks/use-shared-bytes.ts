// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";
import { fetchSharedBytes, type SharedBytes } from "../inventory";
import { useInventoryVersion } from "../stores/inventory-events";

/** Null until known, and when no other model on this PC has any of the files. */
export function useSharedBytes(repoId: string | null, hfToken?: string | null): SharedBytes | null {
  const inventoryVersion = useInventoryVersion();
  const [found, setFound] = useState<{ repoId: string; shared: SharedBytes | null }>();
  useEffect(() => {
    if (!repoId) return;
    const controller = new AbortController();
    fetchSharedBytes(repoId, hfToken, controller.signal)
      .then((shared) => {
        if (!controller.signal.aborted) setFound({ repoId, shared });
      })
      .catch(() => {});
    return () => controller.abort();
  }, [repoId, hfToken, inventoryVersion]);
  return found?.repoId === repoId ? found.shared : null;
}
