// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useSyncExternalStore } from "react";

// True once the signed-in account's saved appearance has been read back from the server.
// Code that changes the palette on its own waits for this, so the server copy cannot overwrite it.
let hydrated = false;
const listeners = new Set<() => void>();

export function markPersonalizationHydrated(next: boolean): void {
  if (hydrated === next) return;
  hydrated = next;
  for (const cb of listeners) cb();
}

function subscribe(cb: () => void): () => void {
  listeners.add(cb);
  return () => listeners.delete(cb);
}

export function usePersonalizationHydrated(): boolean {
  return useSyncExternalStore(
    subscribe,
    () => hydrated,
    () => false,
  );
}
