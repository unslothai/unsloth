// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";

type PanelPrefs = {
  openResearchOnStart: boolean;
  setOpenResearchOnStart: (on: boolean) => void;
};

export const usePanelPrefs = create<PanelPrefs>()(
  persist(
    (set) => ({
      openResearchOnStart: true,
      setOpenResearchOnStart: (openResearchOnStart) => set({ openResearchOnStart }),
    }),
    { name: "unsloth_panel_prefs", partialize: ({ openResearchOnStart }) => ({ openResearchOnStart }) },
  ),
);
