// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";

const safeStorage = {
  getItem: (name: string): string | null => {
    try {
      return window.localStorage.getItem(name);
    } catch {
      return null;
    }
  },
  setItem: (name: string, value: string): void => {
    try {
      window.localStorage.setItem(name, value);
    } catch {
      // Quota exceeded or denied; the preference stays session-only.
    }
  },
  removeItem: (name: string): void => {
    try {
      window.localStorage.removeItem(name);
    } catch {
      // Same.
    }
  },
};

interface ApiMonitorOverlayState {
  isOpen: boolean;
  suppressed: boolean;
  autoOpen: boolean;
  focusRequestId: string | null;
  open: () => void;
  close: () => void;
  setAutoOpen: (autoOpen: boolean) => void;
  focusRequest: (id: string | null) => void;
}

export const useApiMonitorOverlayStore = create<ApiMonitorOverlayState>()(
  persist(
    (set) => ({
      isOpen: false,
      suppressed: false,
      autoOpen: true,
      focusRequestId: null,
      open: () => set({ isOpen: true, suppressed: false }),
      close: () => set({ isOpen: false, suppressed: true }),
      setAutoOpen: (autoOpen) => set({ autoOpen }),
      focusRequest: (focusRequestId) => set({ focusRequestId }),
    }),
    {
      name: "unsloth_api_monitor_overlay",
      version: 1,
      storage: createJSONStorage(() => safeStorage),
      partialize: (state) => ({ autoOpen: state.autoOpen }),
      // Without this a version bump revives a disabled popup.
      migrate: (persisted) => persisted,
      // Old payloads must not set `isOpen`.
      merge: (persisted, current) => ({
        ...current,
        autoOpen:
          typeof (persisted as { autoOpen?: unknown } | null)?.autoOpen ===
          "boolean"
            ? (persisted as { autoOpen: boolean }).autoOpen
            : current.autoOpen,
      }),
    },
  ),
);
