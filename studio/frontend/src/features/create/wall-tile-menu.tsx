// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Edit03Icon,
  FlimSlateIcon,
  InformationCircleIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import { type ReactNode, useContext } from "react";

import { GalleryItemMenu } from "@/components/gallery-item-menu";
import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import { madeByHand } from "@/features/images/workflows";
import {
  downloadLibraryItems,
  editLibraryImage,
  makeVideoFromLibraryImage,
} from "@/features/library/actions";
import type { LibraryItem } from "@/features/library/api";
import { setFavorites } from "@/features/library/favorites-store";
import { useLibraryStore } from "@/features/library/store";
import { useSettingsDialogStore } from "@/features/settings";

import { useCreateView } from "./create-store";
import { SavePromptMenuItem } from "./save-prompt";
import {
  addWallItemsToProject,
  archiveFromWall,
  deleteFromWall,
} from "./wall-actions";
import { WallDownload } from "./wall-download";
import { tileMembers, wallMedia } from "./wall-items";

export function WallTileMenu({
  item,
  favorite,
  active,
  open,
  onOpenChange,
  leadingItems,
  tabIndex,
  className,
  alone = false,
  onGone,
}: {
  item: LibraryItem;
  favorite: boolean;
  active: boolean;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  leadingItems?: ReactNode;
  tabIndex?: number;
  className?: string;
  alone?: boolean;
  onGone?: () => void;
}) {
  const navigate = useNavigate();
  const download = useContext(WallDownload);
  const media = wallMedia(item.id);
  const members = () =>
    alone ? [item] : tileMembers(item, useLibraryStore.getState().items);
  const leaving = () => {
    const gone = members();
    onGone?.();
    return gone;
  };
  const recipe = (media === "video" ||
    (media === "image" && !madeByHand(item.media ?? {}))) && (
    <DropdownMenuItem
      onClick={() =>
        void navigate({ to: media === "video" ? "/video" : "/images" }).then(
          () => useCreateView.getState().viewRecipe(item.id),
        )
      }
    >
      <HugeiconsIcon
        icon={InformationCircleIcon}
        strokeWidth={1.75}
        className="size-icon"
      />
      Recipe
    </DropdownMenuItem>
  );
  return (
    <GalleryItemMenu
      variant="overlay"
      tabIndex={tabIndex}
      className={className}
      noun={media === "audio" ? "clip" : (media ?? "file")}
      active={active}
      open={open}
      onOpenChange={onOpenChange}
      archived={false}
      favorite={favorite}
      onToggleFavorite={() =>
        void setFavorites(
          members().map(({ id }) => id),
          !favorite,
        )
      }
      onToggleArchive={() =>
        void archiveFromWall(
          leaving(),
          useSettingsDialogStore.getState().openArchivedMedia,
        )
      }
      onDelete={() => void deleteFromWall(leaving())}
      onDownload={() => void (download ?? downloadLibraryItems)(members())}
      onAddToProject={(projectId) => addWallItemsToProject(members(), projectId)}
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
            {recipe}
            {leadingItems}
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
            <SavePromptMenuItem item={item} />
          </>
        ) : (
          <>
            {leadingItems}
            {recipe}
            {media !== "audio" && <SavePromptMenuItem item={item} />}
          </>
        )
      }
    />
  );
}
