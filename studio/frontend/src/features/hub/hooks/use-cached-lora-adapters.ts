// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";
import {
  type CachedLoraAdapter,
  listCachedLoraAdapters,
} from "../inventory/api";
import { useInventoryVersion } from "../stores/inventory-events";

/** Adapter GGUFs downloaded from the Hub; empty until the scan answers, or if it fails. */
export function useCachedLoraAdapters(): readonly CachedLoraAdapter[] {
  const inventoryVersion = useInventoryVersion();
  const [adapters, setAdapters] = useState<readonly CachedLoraAdapter[]>([]);

  // biome-ignore lint/correctness/useExhaustiveDependencies: a changed inventory must be read again
  useEffect(() => {
    let cancelled = false;
    listCachedLoraAdapters()
      .then((found) => {
        if (!cancelled) {
          setAdapters(found);
        }
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [inventoryVersion]);

  return adapters;
}
