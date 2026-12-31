// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";
import { fetchSharedBytes } from "../inventory";
import { useInventoryVersion } from "../stores/inventory-events";

/** How much of a whole-model download another model on this PC has; 0 until known. */
export function useSharedBytes(repoId: string | null, hfToken?: string | null): number {
  const inventoryVersion = useInventoryVersion();
  const [found, setFound] = useState<{ repoId: string; bytes: number }>();
  useEffect(() => {
    if (!repoId) return;
    const controller = new AbortController();
    fetchSharedBytes(repoId, hfToken, controller.signal)
      .then((bytes) => {
        if (!controller.signal.aborted) setFound({ repoId, bytes });
      })
      .catch(() => {});
    return () => controller.abort();
  }, [repoId, hfToken, inventoryVersion]);
  return found?.repoId === repoId ? found.bytes : 0;
}
