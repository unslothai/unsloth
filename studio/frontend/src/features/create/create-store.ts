// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";

import { NO_SELECTION, type StripSelection } from "@/lib/strip-selection";

import type { WallOrigin } from "./wall-items";

export const CREATE_VIEW_STORAGE_KEY = "unsloth_create_view";
export const TILE_HEIGHT = { min: 140, max: 440, initial: 300 } as const;
const FIRST_TILE_HEIGHT = 236;

interface CreateView {
  tileHeight: number;
  setTileHeight: (tileHeight: number) => void;
  panelOpen: boolean;
  setPanelOpen: (panelOpen: boolean) => void;
  /** The settings list's last section. Closed each time the list opens. */
  advancedOpen: boolean;
  setAdvancedOpen: (advancedOpen: boolean) => void;
  /** Show every kind of media, not just the page's own. */
  everything: boolean;
  setEverything: (everything: boolean) => void;
  starred: boolean;
  setStarred: (starred: boolean) => void;
  origin: WallOrigin;
  setOrigin: (origin: WallOrigin) => void;
  query: string;
  setQuery: (query: string) => void;
  /** The Favorites tab: the Images page showing its starred pictures. */
  favorites: boolean;
  setFavorites: (favorites: boolean) => void;
  stacked: boolean;
  setStacked: (stacked: boolean) => void;
  /** Drops whatever could hide a new result. */
  showNew: () => void;
  picked: StripSelection;
  setPicked: (picked: StripSelection) => void;
  /** Library id of the result open in the viewer. */
  viewing: string | null;
  setViewing: (viewing: string | null) => void;
  /** Library id of the result whose name is being changed. */
  renaming: string | null;
  setRenaming: (renaming: string | null) => void;
  /** Speech is on its way into the prompt, so nothing runs yet. */
  dictating: boolean;
  setDictating: (dictating: boolean) => void;
}

export const useCreateView = create<CreateView>()(
  persist(
    (set) => ({
      tileHeight: TILE_HEIGHT.initial,
      setTileHeight: (tileHeight) => set({ tileHeight }),
      panelOpen: false,
      setPanelOpen: (panelOpen) => set({ panelOpen, advancedOpen: false }),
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
      showNew: () =>
        set({ starred: false, origin: "all", favorites: false, query: "" }),
      picked: NO_SELECTION,
      setPicked: (picked) => set({ picked }),
      viewing: null,
      setViewing: (viewing) => set({ viewing }),
      renaming: null,
      setRenaming: (renaming) => set({ renaming }),
      dictating: false,
      setDictating: (dictating) => set({ dictating }),
    }),
    {
      name: CREATE_VIEW_STORAGE_KEY,
      version: 1,
      // Every visit stored the size, so the old one was hardly ever a choice.
      migrate: (stored) => {
        const view = stored as CreateView;
        return view.tileHeight === FIRST_TILE_HEIGHT
          ? { ...view, tileHeight: TILE_HEIGHT.initial }
          : view;
      },
      partialize: ({ tileHeight, panelOpen, stacked, everything }) => ({
        tileHeight,
        panelOpen,
        stacked,
        everything,
      }),
    },
  ),
);
