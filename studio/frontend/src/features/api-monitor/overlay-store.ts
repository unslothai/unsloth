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
      // Over quota or denied.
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
  openForTraffic: () => void;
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
      openForTraffic: () =>
        set((state) =>
          state.autoOpen && !state.suppressed && !state.isOpen
            ? { isOpen: true }
            : state,
        ),
      // Holds until it is opened by hand; a timed re-arm popped it up again mid-batch.
      close: () => set({ isOpen: false, suppressed: true }),
      setAutoOpen: (autoOpen) =>
        set(autoOpen ? { autoOpen, suppressed: false } : { autoOpen }),
      focusRequest: (focusRequestId) => set({ focusRequestId }),
    }),
    {
      name: "unsloth_api_monitor_overlay",
      version: 1,
      storage: createJSONStorage(() => safeStorage),
      partialize: (state) => ({ autoOpen: state.autoOpen }),
      // Else bumps revive disabled popups.
      migrate: (persisted) => persisted,
      // Drop old `isOpen`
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
