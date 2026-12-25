// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";

import { NO_SELECTION, type StripSelection } from "@/lib/strip-selection";

import type { WallFilter, WallOrigin } from "./wall-items";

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
  filter: WallFilter;
  setFilter: (filter: WallFilter) => void;
  query: string;
  setQuery: (query: string) => void;
  origin: WallOrigin;
  setOrigin: (origin: WallOrigin) => void;
  stacked: boolean;
  setStacked: (stacked: boolean) => void;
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
      filter: "all",
      setFilter: (filter) => set({ filter }),
      query: "",
      setQuery: (query) => set({ query }),
      origin: "all",
      setOrigin: (origin) => set({ origin }),
      stacked: true,
      setStacked: (stacked) => set({ stacked }),
      picked: NO_SELECTION,
      setPicked: (picked) => set({ picked }),
      viewing: null,
      setViewing: (viewing) => set({ viewing }),
    }),
    {
      name: CREATE_VIEW_STORAGE_KEY,
      partialize: ({ tileHeight, panelOpen, level, stacked }) => ({
        tileHeight,
        panelOpen,
        level,
        stacked,
      }),
    },
  ),
);

/** Every page keeps its own wall mounted; they share one scroll position so switching media does not jump. */
export const wallScroll = { top: 0 };
