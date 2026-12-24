// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isTauri } from "@/lib/api-base";
import { useSyncExternalStore } from "react";

// Read by the root, which sits above the wrapper that knows.
function createFlag(value: boolean) {
  const listeners = new Set<() => void>();
  return {
    get: () => value,
    set: (next: boolean) => {
      if (value === next) return;
      value = next;
      listeners.forEach((listener) => listener());
    },
    subscribe: (listener: () => void) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
}

// Always true on the web.
const shellReady = createFlag(!isTauri);
const updatePopupOpen = createFlag(false);

export const setDesktopShellReady = shellReady.set;
export const setUpdatePopupOpen = updatePopupOpen.set;

export function useDesktopShellReady(): boolean {
  return useSyncExternalStore(shellReady.subscribe, shellReady.get);
}

export function useUpdatePopupOpen(): boolean {
  return useSyncExternalStore(updatePopupOpen.subscribe, updatePopupOpen.get);
}
