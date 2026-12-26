// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { listLocalModels } from "@/features/hub/inventory/api";
import { useInventoryVersion } from "@/features/hub/stores/inventory-events";
import { useEffect, useState } from "react";
import { hasImageModel } from "./starter-choice";

/** Null until the on-device list answers; a list that fails counts as none. */
export function useImageModelOnDevice(enabled: boolean): boolean | null {
  const inventory = useInventoryVersion();
  const [found, setFound] = useState<boolean | null>(null);
  // biome-ignore lint/correctness/useExhaustiveDependencies: a download or a delete asks again
  useEffect(() => {
    if (!enabled) return;
    let live = true;
    listLocalModels()
      .then(({ models }) => hasImageModel(models))
      .catch(() => false)
      .then((has) => live && setFound(has));
    return () => {
      live = false;
    };
  }, [enabled, inventory]);
  return found;
}
