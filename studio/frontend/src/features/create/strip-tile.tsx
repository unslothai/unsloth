// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type HTMLAttributes, type ReactNode, useState } from "react";

import { GalleryItemMenu } from "@/components/gallery-item-menu";
import type { LibraryItem } from "@/features/library/api";
import { useLibraryFavoritesStore } from "@/features/library/favorites-store";
import { cn } from "@/lib/utils";

import { removeExample } from "./example-marks";
import {
  ExampleEntries,
  type ExampleUse,
  type WallExample,
  downloadExample,
  useExampleStar,
} from "./example-viewer";
import { WallTileMenu } from "./wall-tile-menu";

const BUTTON =
  "grid size-[calc(22px*var(--ui-space-scale,1))] cursor-pointer place-items-center rounded-full border-0 bg-transparent p-0 text-white shadow-none outline-none drop-shadow-[0_1px_2px_rgb(0_0_0/0.7)] backdrop-blur-none transition-transform hover:scale-115 hover:bg-transparent hover:text-white focus-visible:bg-transparent focus-visible:ring-2 focus-visible:ring-white aria-expanded:bg-transparent aria-expanded:text-white motion-reduce:transition-none motion-reduce:hover:scale-100 dark:hover:bg-transparent dark:focus-visible:bg-transparent";
const ON_HOVER =
  "opacity-0 transition-opacity group-hover/thumb:opacity-100 focus-visible:opacity-100 has-[:focus-visible]:opacity-100 has-[[data-state=open]]:opacity-100 pointer-coarse:hidden";

/** Extra props for a tile's outer element, such as its reorder handlers. */
export type StripTileProps = HTMLAttributes<HTMLDivElement> & {
  "data-reorder-id"?: string;
  "data-drag-id"?: string;
};

function StripTile({
  menu,
  tile,
  className,
  children,
}: {
  menu: (open: boolean, onOpenChange: (open: boolean) => void) => ReactNode;
  tile?: StripTileProps;
  className?: string;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(false);
  return (
    <div
      {...tile}
      className={cn(
        "group group/thumb relative aspect-square shrink-0 [&>button:first-child]:absolute [&>button:first-child]:inset-0",
        className,
      )}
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
      <span className={cn("absolute right-0.5 -top-0.5", ON_HOVER)}>
        {menu(open, setOpen)}
      </span>
    </div>
  );
}

export function ItemStripTile({
  item,
  active = true,
  tile,
  className,
  children,
}: {
  item: LibraryItem;
  active?: boolean;
  tile?: StripTileProps;
  className?: string;
  children: ReactNode;
}) {
  const favorite = useLibraryFavoritesStore((s) => s.ids.has(item.id));
  return (
    <StripTile
      tile={tile}
      className={className}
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
