// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect } from "react";
import { create } from "zustand";
import { persist } from "zustand/middleware";

import { NO_SELECTION, type StripSelection } from "@/lib/strip-selection";

import type { WallMedia, WallOrigin } from "./wall-items";
import { type MediaSort, NEWEST_FIRST } from "./wall-sort";

export const CREATE_VIEW_STORAGE_KEY = "unsloth_create_view";
export const TILE_HEIGHT = { min: 140, max: 440, initial: 260 } as const;

export type ToolMenu = "hover" | "open" | "closed" | "hidden";

/** Where the settings go: over a narrow page, beside it, or beside one wide enough to show them unasked. */
export type PanelRoom = "over" | "beside" | "wide";

export type SingleKind = Exclude<WallMedia, "audio">;

interface CreateView {
  tileHeight: number;
  setTileHeight: (tileHeight: number) => void;
  /** What was chosen where the panel sits beside the page; null until it was. */
  panelOpen: boolean | null;
  /** Over a narrow page the panel starts shut on each visit, and says nothing about a wide one. */
  panelOver: boolean;
  setPanelOpen: (open: boolean) => void;
  panelRoom: PanelRoom;
  setPanelRoom: (room: PanelRoom) => void;
  advancedOpen: boolean;
  setAdvancedOpen: (advancedOpen: boolean) => void;
  starred: boolean;
  setStarred: (starred: boolean) => void;
  origin: WallOrigin;
  setOrigin: (origin: WallOrigin) => void;
  query: string;
  setQuery: (query: string) => void;
  favorites: boolean;
  setFavorites: (favorites: boolean) => void;
  favoriteKind: WallMedia | null;
  setFavoriteKind: (kind: WallMedia | null) => void;
  stacked: boolean;
  setStacked: (stacked: boolean) => void;
  fullWidth: boolean;
  setFullWidth: (fullWidth: boolean) => void;
  toolMenu: ToolMenu;
  audioToolMenu: ToolMenu;
  sorts: Record<WallMedia, MediaSort>;
  setSort: (kind: WallMedia, sort: MediaSort) => void;
  single: Record<SingleKind, boolean>;
  setSingle: (kind: SingleKind, on: boolean) => void;
  stripHidden: boolean;
  setStripHidden: (stripHidden: boolean) => void;
  subject: Record<SingleKind, string | null>;
  setSubject: (kind: SingleKind, id: string | null) => void;
  showNew: () => void;
  runs: Record<SingleKind, number>;
  startRun: (kind: SingleKind) => void;
  picked: StripSelection;
  setPicked: (picked: StripSelection) => void;
  viewing: string | null;
  setViewing: (viewing: string | null) => void;
  recipeOpen: boolean;
  viewRecipe: (viewing: string) => void;
  dictating: boolean;
  setDictating: (dictating: boolean) => void;
}

export const panelShown = ({
  panelRoom,
  panelOver,
  panelOpen,
}: Pick<CreateView, "panelRoom" | "panelOver" | "panelOpen">): boolean =>
  panelRoom === "over" ? panelOver : (panelOpen ?? panelRoom === "wide");

/** What an older version stored without being asked is dropped, so today's defaults apply. */
export function migrateCreateView(stored: unknown, version: number) {
  const { single, panelOpen, tileHeight, ...kept } = (stored ?? {}) as Partial<CreateView>;
  return {
    ...kept,
    // Every visit stored the size, so an old one was not chosen.
    ...(version >= 3 && tileHeight !== undefined && { tileHeight }),
    // Only "open" and "one picture" were choices; "shut" and "the wall" were how the page came.
    ...(panelOpen && { panelOpen }),
  } as CreateView;
}

export const useCreateView = create<CreateView>()(
  persist(
    (set) => ({
      tileHeight: TILE_HEIGHT.initial,
      setTileHeight: (tileHeight) => set({ tileHeight }),
      panelOpen: null,
      panelOver: false,
      setPanelOpen: (open) =>
        set(({ panelRoom }) =>
          panelRoom === "over" ? { panelOver: open } : { panelOpen: open },
        ),
      panelRoom: "beside",
      setPanelRoom: (panelRoom) =>
        set((now) =>
          now.panelRoom === panelRoom ? now : { panelRoom, panelOver: false },
        ),
      advancedOpen: false,
      setAdvancedOpen: (advancedOpen) => set({ advancedOpen }),
      starred: false,
      setStarred: (starred) => set({ starred }),
      origin: "all",
      setOrigin: (origin) => set({ origin }),
      query: "",
      setQuery: (query) => set({ query }),
      favorites: false,
      setFavorites: (favorites) =>
        set({
          favorites,
          favoriteKind: null,
          starred: false,
          origin: "all",
          picked: NO_SELECTION,
        }),
      favoriteKind: null,
      setFavoriteKind: (favoriteKind) => set({ favoriteKind }),
      stacked: true,
      setStacked: (stacked) => set({ stacked }),
      fullWidth: false,
      setFullWidth: (fullWidth) => set({ fullWidth }),
      toolMenu: "hover",
      audioToolMenu: "open",
      sorts: { image: NEWEST_FIRST, video: NEWEST_FIRST, audio: NEWEST_FIRST },
      setSort: (kind, sort) =>
        set(({ sorts }) => ({ sorts: { ...sorts, [kind]: sort } })),
      single: { image: true, video: true },
      setSingle: (kind, on) =>
        set(({ single }) => ({
          single: { ...single, [kind]: on },
          picked: NO_SELECTION,
        })),
      stripHidden: false,
      setStripHidden: (stripHidden) => set({ stripHidden }),
      subject: { image: null, video: null },
      setSubject: (kind, id) =>
        set(({ subject }) =>
          subject[kind] === id ? {} : { subject: { ...subject, [kind]: id } },
        ),
      showNew: () =>
        set({
          starred: false,
          origin: "all",
          favorites: false,
          favoriteKind: null,
          query: "",
        }),
      runs: { image: 0, video: 0 },
      startRun: (kind) =>
        set(({ runs }) => ({ runs: { ...runs, [kind]: runs[kind] + 1 } })),
      picked: NO_SELECTION,
      setPicked: (picked) => set({ picked }),
      viewing: null,
      setViewing: (viewing) => set({ viewing, recipeOpen: false }),
      recipeOpen: false,
      viewRecipe: (viewing) => set({ viewing, recipeOpen: true }),
      dictating: false,
      setDictating: (dictating) => set({ dictating }),
    }),
    {
      name: CREATE_VIEW_STORAGE_KEY,
      version: 4,
      migrate: migrateCreateView,
      partialize: ({
        tileHeight,
        panelOpen,
        advancedOpen,
        stacked,
        fullWidth,
        toolMenu,
        audioToolMenu,
        sorts,
        single,
        stripHidden,
      }) => ({
        tileHeight,
        panelOpen,
        advancedOpen,
        stacked,
        fullWidth,
        toolMenu,
        audioToolMenu,
        sorts,
        single,
        stripHidden,
      }),
    },
  ),
);

export const useOnlyFavorites = () =>
  useCreateView((s) => s.favorites && s.favoriteKind === null);

export const showComposer = () => {
  const { favorites, favoriteKind, setFavorites } = useCreateView.getState();
  if (favorites && favoriteKind === null) setFavorites(false);
};

let carried = false;
export const carryFavorites = () => {
  carried = true;
};

export function useLeaveFavorites(active: boolean) {
  useEffect(
    () =>
      active
        ? () => {
            if (!carried) useCreateView.getState().setFavorites(false);
            carried = false;
          }
        : undefined,
    [active],
  );
}
