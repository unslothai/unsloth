// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useState } from "react";

import { GalleryItemMenu } from "@/components/gallery-item-menu";
import type { LibraryItem } from "@/features/library/api";
import {
  setFavorites,
  useLibraryFavoritesStore,
} from "@/features/library/favorites-store";
import { useLibraryStore } from "@/features/library/store";
import { StarPointedIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";

import { removeExample } from "./example-marks";
import {
  ExampleEntries,
  type ExampleUse,
  type WallExample,
  downloadExample,
  useExampleStar,
} from "./example-viewer";
import { tileMembers } from "./wall-items";
import { WallTileMenu } from "./wall-tile-menu";

const BUTTON =
  "grid size-[calc(22px*var(--ui-space-scale,1))] cursor-pointer place-items-center rounded-full border-0 bg-transparent p-0 text-white shadow-none outline-none drop-shadow-[0_1px_2px_rgb(0_0_0/0.7)] backdrop-blur-none transition-transform hover:scale-115 hover:bg-transparent hover:text-white focus-visible:bg-transparent focus-visible:ring-2 focus-visible:ring-white aria-expanded:bg-transparent aria-expanded:text-white motion-reduce:transition-none motion-reduce:hover:scale-100 dark:hover:bg-transparent dark:focus-visible:bg-transparent";
const ON_HOVER =
  "opacity-0 transition-opacity group-hover/thumb:opacity-100 focus-visible:opacity-100 has-[:focus-visible]:opacity-100 has-[[data-state=open]]:opacity-100 pointer-coarse:hidden";

function StripTile({
  favorite,
  onFavorite,
  menu,
  children,
}: {
  favorite: boolean;
  onFavorite: () => void;
  menu: (open: boolean, onOpenChange: (open: boolean) => void) => ReactNode;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(false);
  const label = favorite ? "Remove from favorites" : "Add to favorites";
  return (
    <div
      // Out of the flow, or a large picture would stretch its tile.
      className="group group/thumb relative aspect-square shrink-0 [&>button:first-child]:absolute [&>button:first-child]:inset-0"
      onContextMenu={(event) => {
        event.preventDefault();
        setOpen(true);
      }}
    >
      {children}
      <span
        aria-hidden={true}
        className={cn(
          "pointer-events-none absolute inset-0 rounded-md bg-linear-to-b from-black/45 to-60% to-transparent",
          open ? "opacity-100" : ON_HOVER,
        )}
      />
      <button
        type="button"
        tabIndex={-1}
        aria-label={label}
        aria-pressed={favorite}
        title={label}
        onClick={onFavorite}
        className={cn(BUTTON, "absolute left-0.5 top-0.5", !favorite && ON_HOVER)}
      >
        <HugeiconsIcon
          icon={StarPointedIcon}
          strokeWidth={1.75}
          className={cn("size-2.75", favorite && "[&_path]:fill-current")}
        />
      </button>
      <span className={cn("absolute right-0.5 top-0.5", ON_HOVER)}>
        {menu(open, setOpen)}
      </span>
    </div>
  );
}

export function ItemStripTile({
  item,
  active = true,
  children,
}: { item: LibraryItem; active?: boolean; children: ReactNode }) {
  const favorite = useLibraryFavoritesStore((s) => s.ids.has(item.id));
  return (
    <StripTile
      favorite={favorite}
      onFavorite={() =>
        void setFavorites(
          tileMembers(item, useLibraryStore.getState().items).map(({ id }) => id),
          !favorite,
        )
      }
      menu={(open, onOpenChange) => (
        <WallTileMenu
          item={item}
          favorite={favorite}
          active={active}
          open={open}
          onOpenChange={onOpenChange}
          tabIndex={-1}
          className={BUTTON}
        />
      )}
    >
      {children}
    </StripTile>
  );
}

export function ExampleStripTile({
  example,
  active = true,
  onUse,
  children,
}: {
  example: WallExample;
  active?: boolean;
  onUse?: (example: WallExample, use: ExampleUse) => void;
  children: ReactNode;
}) {
  const star = useExampleStar(example.id);
  return (
    <StripTile
      favorite={star.favorite}
      onFavorite={star.toggle}
      menu={(open, onOpenChange) => (
        <GalleryItemMenu
          variant="overlay"
          tabIndex={-1}
          className={BUTTON}
          noun="image"
          active={active}
          open={open}
          onOpenChange={onOpenChange}
          favorite={star.favorite}
          onToggleFavorite={star.toggle}
          onDownload={() => downloadExample(example)}
          onDelete={() => void removeExample(example.id)}
          deleteLabel="Delete image"
          leadingItems={
            onUse && <ExampleEntries example={example} onUse={onUse} />
          }
        />
      )}
    >
      {children}
    </StripTile>
  );
}
