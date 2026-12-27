// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";

import { NO_SELECTION, type StripSelection } from "@/lib/strip-selection";

import type { WallOrigin } from "./wall-items";

export const CREATE_VIEW_STORAGE_KEY = "unsloth_create_view";
export const TILE_HEIGHT = { min: 140, max: 440, initial: 260 } as const;

interface CreateView {
  tileHeight: number;
  setTileHeight: (tileHeight: number) => void;
  panelOpen: boolean;
  setPanelOpen: (panelOpen: boolean) => void;
  advancedOpen: boolean;
  setAdvancedOpen: (advancedOpen: boolean) => void;
  everything: boolean;
  setEverything: (everything: boolean) => void;
  starred: boolean;
  setStarred: (starred: boolean) => void;
  origin: WallOrigin;
  setOrigin: (origin: WallOrigin) => void;
  query: string;
  setQuery: (query: string) => void;
  favorites: boolean;
  setFavorites: (favorites: boolean) => void;
  stacked: boolean;
  setStacked: (stacked: boolean) => void;
  fullWidth: boolean;
  setFullWidth: (fullWidth: boolean) => void;
  showNew: () => void;
  picked: StripSelection;
  setPicked: (picked: StripSelection) => void;
  /** The wall shows examples, which can be selected like anything else on it. */
  examplesShown: boolean;
  viewing: string | null;
  setViewing: (viewing: string | null) => void;
  dictating: boolean;
  setDictating: (dictating: boolean) => void;
}

export const useCreateView = create<CreateView>()(
  persist(
    (set) => ({
      tileHeight: TILE_HEIGHT.initial,
      setTileHeight: (tileHeight) => set({ tileHeight }),
      panelOpen: false,
      setPanelOpen: (panelOpen) => set({ panelOpen }),
      advancedOpen: false,
      setAdvancedOpen: (advancedOpen) => set({ advancedOpen }),
      everything: false,
      setEverything: (everything) => set({ everything }),
      starred: false,
      setStarred: (starred) => set({ starred }),
      origin: "all",
      setOrigin: (origin) => set({ origin }),
      query: "",
      setQuery: (query) => set({ query }),
      favorites: false,
      setFavorites: (favorites) =>
        set({ favorites, starred: false, origin: "all" }),
      stacked: true,
      setStacked: (stacked) => set({ stacked }),
      fullWidth: false,
      setFullWidth: (fullWidth) => set({ fullWidth }),
      showNew: () =>
        set({ starred: false, origin: "all", favorites: false, query: "" }),
      picked: NO_SELECTION,
      setPicked: (picked) => set({ picked }),
      examplesShown: false,
      viewing: null,
      setViewing: (viewing) => set({ viewing }),
      dictating: false,
      setDictating: (dictating) => set({ dictating }),
    }),
    {
      name: CREATE_VIEW_STORAGE_KEY,
      version: 3,
      // Every visit stored the size, so an old one was not chosen.
      migrate: (stored) => ({
        ...(stored as CreateView),
        tileHeight: TILE_HEIGHT.initial,
      }),
      partialize: ({
        tileHeight,
        panelOpen,
        advancedOpen,
        stacked,
        everything,
        fullWidth,
      }) => ({
        tileHeight,
        panelOpen,
        advancedOpen,
        stacked,
        everything,
        fullWidth,
      }),
    },
  ),
);
