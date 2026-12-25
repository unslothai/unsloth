// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";

import { NO_SELECTION, type StripSelection } from "@/lib/strip-selection";

import type { WallOrigin } from "./wall-items";

export const CREATE_VIEW_STORAGE_KEY = "unsloth_create_view";
export const TILE_HEIGHT = { min: 140, max: 380, initial: 236 } as const;

export type SettingsLevel = "basic" | "advanced" | "all";

interface CreateView {
  tileHeight: number;
  setTileHeight: (tileHeight: number) => void;
  panelOpen: boolean;
  setPanelOpen: (panelOpen: boolean) => void;
  level: SettingsLevel;
  setLevel: (level: SettingsLevel) => void;
  /** Show every kind of media, not just the page's own. */
  everything: boolean;
  setEverything: (everything: boolean) => void;
  starred: boolean;
  setStarred: (starred: boolean) => void;
  query: string;
  setQuery: (query: string) => void;
  origin: WallOrigin;
  setOrigin: (origin: WallOrigin) => void;
  stacked: boolean;
  setStacked: (stacked: boolean) => void;
  /** Drops whatever could hide a new result. */
  showNew: () => void;
  picked: StripSelection;
  setPicked: (picked: StripSelection) => void;
  /** Library id of the result open in the viewer. */
  viewing: string | null;
  setViewing: (viewing: string | null) => void;
}

export const useCreateView = create<CreateView>()(
  persist(
    (set) => ({
      tileHeight: TILE_HEIGHT.initial,
      setTileHeight: (tileHeight) => set({ tileHeight }),
      panelOpen: false,
      setPanelOpen: (panelOpen) => set({ panelOpen }),
      level: "basic",
      setLevel: (level) => set({ level }),
      everything: false,
      setEverything: (everything) => set({ everything }),
      starred: false,
      setStarred: (starred) => set({ starred }),
      query: "",
      setQuery: (query) => set({ query }),
      origin: "all",
      setOrigin: (origin) => set({ origin }),
      stacked: true,
      setStacked: (stacked) => set({ stacked }),
      showNew: () => set({ starred: false, origin: "all", query: "" }),
      picked: NO_SELECTION,
      setPicked: (picked) => set({ picked }),
      viewing: null,
      setViewing: (viewing) => set({ viewing }),
    }),
    {
      name: CREATE_VIEW_STORAGE_KEY,
      partialize: ({ tileHeight, panelOpen, level, stacked, everything }) => ({
        tileHeight,
        panelOpen,
        level,
        stacked,
        everything,
      }),
    },
  ),
);
