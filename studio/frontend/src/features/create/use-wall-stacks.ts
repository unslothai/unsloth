// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useMemo } from "react";

import { useLibraryFavoritesStore } from "@/features/library/favorites-store";
import { useLibraryStore } from "@/features/library/store";

import { useCreateView } from "./create-store";
import { type WallStack, wallItems, wallStacks } from "./wall-items";

const NONE: WallStack[] = [];

/** The wall's tiles in order. Only a whole wall groups edits: a filtered one lists every match. */
export function useWallStacks(active: boolean): WallStack[] {
  const items = useLibraryStore((s) => s.items);
  const favorites = useLibraryFavoritesStore((s) => s.ids);
  const filter = useCreateView((s) => s.filter);
  const origin = useCreateView((s) => s.origin);
  const query = useCreateView((s) => s.query);
  const stacked = useCreateView((s) => s.stacked);
  return useMemo(
    () =>
      active
        ? wallStacks(
            wallItems(items, filter, query, favorites, origin),
            stacked &&
              filter !== "favorites" &&
              origin === "all" &&
              query.trim() === "",
          )
        : NONE,
    [active, items, favorites, filter, origin, query, stacked],
  );
}
