// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";

interface SidebarCollapseState {
  collapsedKeys: string[];
  setOpen: (key: string, open: boolean) => void;
}

// This is local UI state. The unsloth prefix lets the existing browser
// account transition clear it when switching to another account.
export const useSidebarCollapseStore = create<SidebarCollapseState>()(
  persist(
    (set, get) => ({
      collapsedKeys: [],
      setOpen: (key, open) => {
        const { collapsedKeys } = get();
        if (collapsedKeys.includes(key) !== open) return;
        set({
          collapsedKeys: open
            ? collapsedKeys.filter((existing) => existing !== key)
            : [...collapsedKeys, key],
        });
      },
    }),
    {
      name: "unsloth_sidebar_collapse",
      partialize: ({ collapsedKeys }) => ({ collapsedKeys }),
      merge: (persisted, current) => {
        const saved = (persisted as Partial<SidebarCollapseState> | undefined)?.collapsedKeys;
        return {
          ...current,
          collapsedKeys: Array.isArray(saved)
            ? [...new Set(saved.filter((key) => typeof key === "string"))]
            : [],
        };
      },
    },
  ),
);
