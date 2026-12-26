// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useMemo } from "react";

import { useLibraryFavoritesStore } from "@/features/library/favorites-store";
import { useLibraryStore } from "@/features/library/store";

import { useCreateView } from "./create-store";
import {
  type WallMedia,
  type WallStack,
  wallItems,
  wallStacks,
} from "./wall-items";

const NONE: WallStack[] = [];

/** The wall's tiles in order. Only a whole wall groups edits: a filtered one lists every match. */
export function useWallStacks(active: boolean, page: WallMedia): WallStack[] {
  const items = useLibraryStore((s) => s.items);
  const favorites = useLibraryFavoritesStore((s) => s.ids);
  const tab = useCreateView((s) => s.favorites) && page === "image";
  const kind = useCreateView((s) => (s.everything && !tab ? null : page));
  const starred = useCreateView((s) => s.starred) || tab;
  const asked = useCreateView((s) => s.origin);
  const query = useCreateView((s) => s.query);
  const stacked = useCreateView((s) => s.stacked);
  const origin = kind === null || kind === "image" ? asked : "all";
  return useMemo(
    () =>
      active
        ? wallStacks(
            wallItems(items, {
              kind,
              starred: starred ? favorites : null,
              origin,
              query,
            }),
            stacked && !starred && origin === "all" && query.trim() === "",
          )
        : NONE,
    [active, items, favorites, kind, starred, origin, query, stacked],
  );
}

/** Every picture (or clip), edits grouped with their original, whatever the wall is narrowed to. */
export function usePictures(
  active: boolean,
  kind: WallMedia = "image",
): WallStack[] {
  const items = useLibraryStore((s) => s.items);
  return useMemo(
    () => (active ? wallStacks(wallItems(items, { kind }), true) : NONE),
    [active, items, kind],
  );
}
