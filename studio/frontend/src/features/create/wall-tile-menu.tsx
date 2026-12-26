// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Edit03Icon, FlimSlateIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import type { ReactNode } from "react";

import { GalleryItemMenu } from "@/components/gallery-item-menu";
import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import {
  downloadLibraryItems,
  editLibraryImage,
  makeVideoFromLibraryImage,
} from "@/features/library/actions";
import type { LibraryItem } from "@/features/library/api";
import { useLibraryFavoritesStore } from "@/features/library/favorites-store";
import { useLibraryStore } from "@/features/library/store";
import { useSettingsDialogStore } from "@/features/settings";

import { useCreateView } from "./create-store";
import { SavePromptMenuItem } from "./save-prompt";
import {
  addWallItemToProject,
  archiveFromWall,
  deleteFromWall,
  pinOnWall,
} from "./wall-actions";
import { tileMembers, wallMedia } from "./wall-items";

export function WallTileMenu({
  item,
  favorite,
  active,
  open,
  onOpenChange,
  leadingItems,
  className,
}: {
  item: LibraryItem;
  favorite: boolean;
  active: boolean;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  leadingItems?: ReactNode;
  className?: string;
}) {
  const navigate = useNavigate();
  const media = wallMedia(item.id);
  const members = () => tileMembers(item, useLibraryStore.getState().items);
  const pinned = Boolean(item.media?.pinnedAt);
  return (
    <GalleryItemMenu
      variant="overlay"
      className={className}
      noun={media === "audio" ? "clip" : (media ?? "file")}
      active={active}
      open={open}
      onOpenChange={onOpenChange}
      pinned={pinned}
      archived={false}
      favorite={favorite}
      onToggleFavorite={() =>
        void useLibraryFavoritesStore.getState().setFavorite(item.id, !favorite)
      }
      onRename={() => useCreateView.getState().setRenaming(item.id)}
      onTogglePin={() => void pinOnWall(members(), !pinned)}
      onToggleArchive={() =>
        void archiveFromWall(
          members(),
          useSettingsDialogStore.getState().openArchivedMedia,
        )
      }
      onDelete={() => void deleteFromWall(members())}
      onDownload={() => void downloadLibraryItems(members())}
      onAddToProject={(projectId) => addWallItemToProject(item.id, projectId)}
      leadingItems={
        media === "image" ? (
          <>
            <DropdownMenuItem
              onClick={() => void editLibraryImage(navigate, item)}
            >
              <HugeiconsIcon
                icon={Edit03Icon}
                strokeWidth={1.75}
                className="size-icon"
              />
              Edit image
            </DropdownMenuItem>
            <DropdownMenuItem
              onClick={() => void makeVideoFromLibraryImage(navigate, item)}
            >
              <HugeiconsIcon
                icon={FlimSlateIcon}
                strokeWidth={1.75}
                className="size-icon"
              />
              Make a video
            </DropdownMenuItem>
            {leadingItems}
            <SavePromptMenuItem item={item} />
          </>
        ) : (
          <>
            {leadingItems}
            <SavePromptMenuItem item={item} />
          </>
        )
      }
    />
  );
}
