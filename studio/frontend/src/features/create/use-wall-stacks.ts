// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useMemo, useState } from "react";

import { useLibraryFavoritesStore } from "@/features/library/favorites-store";
import { useLibraryStore } from "@/features/library/store";

import { useCreateView } from "./create-store";
import {
  type WallMedia,
  type WallStack,
  originOn,
  tileMembers,
  wallItems,
  wallName,
  wallStacks,
} from "./wall-items";
import { inOrder, sizeOf } from "./wall-sort";

const NONE: WallStack[] = [];

/** True while a page that has its own files is out of sight. Its list is empty then, but not for want of files: no examples. */
export function useRests(active: boolean, hasOwn: boolean): boolean {
  const [had, setHad] = useState(false);
  if (active && had !== hasOwn) setHad(hasOwn);
  return !active && had;
}

export function useWallStacks(active: boolean, page: WallMedia): WallStack[] {
  const items = useLibraryStore((s) => s.items);
  const favorites = useLibraryFavoritesStore((s) => s.ids);
  const tab = useCreateView((s) => s.favorites);
  const kind = useCreateView((s) => (tab ? s.favoriteKind : page));
  const starred = useCreateView((s) => s.starred) || tab;
  const asked = useCreateView((s) => s.origin);
  const query = useCreateView((s) => s.query);
  const stacked = useCreateView((s) => s.stacked);
  const sort = useCreateView((s) => s.sorts[page]);
  const origin = originOn(kind, asked);
  return useMemo(
    () =>
      active
        ?
          inOrder(
            wallStacks(
              wallItems(items, {
                kind,
                starred: starred ? favorites : null,
                origin,
                query,
              }),
              stacked && !starred && origin === "all" && query.trim() === "",
            ),
            sort,
            ({ item }) => wallName(item),
            ({ item }) => sizeOf(tileMembers(item, items)),
          )
        : NONE,
    [active, items, favorites, kind, starred, origin, query, stacked, sort],
  );
}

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
