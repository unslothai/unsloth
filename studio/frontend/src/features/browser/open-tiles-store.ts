// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";
import { SURFACE_ORDER, type SurfaceId } from "./surfaces";

export type OpenTileId = "runSettings" | SurfaceId | "editorPreview";

export const DEFAULT_TILE_ORDER: readonly OpenTileId[] = [
  "runSettings",
  ...SURFACE_ORDER,
  "editorPreview",
];

type OpenTilesState = {
  /** null until the reader reorders; then their order, new tiles appended in default order. */
  order: OpenTileId[] | null;
  hidden: OpenTileId[];
  setShown: (id: OpenTileId, shown: boolean) => void;
  move: (id: OpenTileId, before: OpenTileId | null) => void;
  reset: () => void;
};

export const useOpenTilesStore = create<OpenTilesState>()(
  persist(
    (set) => ({
      order: null,
      hidden: [],
      setShown: (id, shown) =>
        set((state) => ({
          hidden: shown
            ? state.hidden.filter((other) => other !== id)
            : [...new Set([...state.hidden, id])],
        })),
      move: (id, before) =>
        set((state) => {
          const order = arrangeTiles(DEFAULT_TILE_ORDER, state.order).filter(
            (other) => other !== id,
          );
          const at = before === null ? -1 : order.indexOf(before);
          order.splice(at < 0 ? order.length : at, 0, id);
          return { order };
        }),
      reset: () => set({ order: null, hidden: [] }),
    }),
    { name: "unsloth_panel_open_tiles", version: 1 },
  ),
);

export function arrangeTiles(
  available: readonly OpenTileId[],
  order: readonly OpenTileId[] | null,
): OpenTileId[] {
  if (!order) return [...available];
  const known = new Set(available);
  const placed = order.filter((id) => known.has(id));
  const rest = available.filter((id) => !placed.includes(id));
  return [...placed, ...rest];
}
