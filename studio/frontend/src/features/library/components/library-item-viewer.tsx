// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useNavigate } from "@tanstack/react-router";
import { type ReactNode, useMemo } from "react";

import type { ViewerEditor } from "@/components/media-viewer";
import { useClip } from "@/features/audio/components/with-clip";
import type { RecordPage } from "@/features/audio/records/record-page";
import { ClipDialog } from "@/features/audio/simple/clip-dialog";
import { AiSpeechIcon, MessageCircleIcon } from "@/lib/hugeicons-derived";
import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import { originalOf } from "@/features/images/edit-bar/edit-job";
import { translate } from "@/i18n";
import { toast } from "@/lib/toast";

import {
  MAX_EDIT_SOURCE_BYTES,
  chatAboutItems,
  chatWithModel,
  downloadLibraryItem,
  editLibraryImage,
  galleryIdOf,
} from "../actions";
import { type LibraryItem, addLibraryItemToProject, errorMessage, libraryItemFile } from "../api";
import { isDeletable } from "../file-kind";
import { hasOwnFile } from "../file-name";
import { useLibraryFavoritesStore } from "../favorites-store";
import { fileKind } from "../file-kind";
import { useLibraryOrigin } from "../origin";
import { canReveal, revealInFolder, useRevealLabel } from "../reveal";
import { useLibraryStore } from "../store";
import { LibraryPreview } from "./library-preview";

const isSound = (item: LibraryItem) => !item.textOnly && fileKind(item) === "audio";

export function LibraryItemViewer({
  item: listed,
  pictures,
  onClose,
  onOpenItem,
  onDelete,
  onArchive,
  onDownload = (shown) => void downloadLibraryItem(shown),
  ...slots
}: {
  item: LibraryItem | null;
  pictures: readonly LibraryItem[];
  onClose: () => void;
  onOpenItem: (id: string) => void;
  onDelete: (item: LibraryItem) => void;
  tools?: ReactNode;
  extra?: ReactNode;
  moreItems?: ReactNode;
  atHome?: boolean;
  onDownload?: (item: LibraryItem) => void;
  onArchive?: (item: LibraryItem) => void;
}) {
  const navigate = useNavigate();
  const refresh = useLibraryStore((s) => s.refresh);
  const patchItem = useLibraryStore((s) => s.patchItem);
  const favorite = useLibraryFavoritesStore((s) => listed !== null && s.ids.has(listed.id));
  const item = useMemo(
    () => (listed && listed.favorite !== favorite ? { ...listed, favorite } : listed),
    [listed, favorite],
  );
  const editor = (shown: LibraryItem): ViewerEditor => {
    const galleryId = galleryIdOf(shown);
    return {
      read: () => libraryItemFile(shown, MAX_EDIT_SOURCE_BYTES),
      galleryId,
      before:
        galleryId && shown.media?.hasOriginal
          ? originalOf({ id: galleryId, sources: { init: {} } })
          : undefined,
      onEdited: (image, show, from) => {
        const id = `image:${image.id}`;
        void refresh().then(() => {
          useLibraryStore.getState().keepBeside(id, from);
          if (
            show &&
            useLibraryStore.getState().items.some((other) => other.id === id)
          )
            onOpenItem(id);
        });
      },
    };
  };
  const sound = item !== null && isSound(item);
  const clip = useClip(sound ? item.id : null);
  const originOf = useLibraryOrigin();
  const revealLabel = useRevealLabel();
  const elsewhere: RecordPage = {
    menu: (shown) => {
      const origin = shown.audio ? null : originOf(shown);
      return (
        <>
          {origin && (
            <DropdownMenuItem onSelect={origin.open}>
              {translate(origin.label)}
            </DropdownMenuItem>
          )}
          {revealLabel && canReveal(shown) && (
            <DropdownMenuItem onSelect={() => revealInFolder(shown.id)}>
              {revealLabel}
            </DropdownMenuItem>
          )}
        </>
      );
    },
    steps: (shown) => [
      {
        id: "chat",
        label: "Chat about this",
        icon: MessageCircleIcon,
        run: () => void chatAboutItems(navigate, [shown]),
      },
      ...(shown.audio && !shown.archived
        ? [
            {
              id: "audio",
              label: "Open in Audio",
              icon: AiSpeechIcon,
              run: () =>
                void navigate({ to: "/audio", search: { item: shown.id.slice("audio:".length) } }),
            },
          ]
        : []),
    ],
  };
  const toggleFavorite = (shown: LibraryItem) =>
    void patchItem(shown.id, { favorite: !shown.favorite }).catch((error) =>
      toast.error(translate("library.toast.favoritesFailed"), {
        description: errorMessage(error),
      }),
    );
  const rename = (shown: LibraryItem, name: string) =>
    void patchItem(shown.id, { name }).catch((error) =>
      toast.error(translate("library.toast.renameFailed"), {
        description: errorMessage(error),
      }),
    );
  if (sound)
    return (
      <ClipDialog
        item={item}
        clip={clip}
        page={elsewhere}
        actions={{
          onToggleFavorite: () => toggleFavorite(item),
          onArchive: onArchive && (() => onArchive(item)),
          onDelete: isDeletable(item) ? () => onDelete(item) : undefined,
          onAddToProject: hasOwnFile(item.id)
            ? (projectId) => addLibraryItemToProject(item.id, projectId)
            : undefined,
        }}
        onClose={onClose}
        onOpenItem={onOpenItem}
      />
    );
  return (
    <LibraryPreview
      item={item}
      onOpenChange={(open) => !open && onClose()}
      onChat={(shown) =>
        void (shown.model
          ? chatWithModel(navigate, shown)
          : chatAboutItems(navigate, [shown]))
      }
      onDownload={onDownload}
      onToggleFavorite={toggleFavorite}
      onEdit={(shown, prompt, references) => void editLibraryImage(navigate, shown, undefined, prompt, references)}
      editor={editor}
      onDelete={onDelete}
      onSaved={() => void refresh()}
      pictures={pictures}
      onOpenItem={onOpenItem}
      onRename={rename}
      {...slots}
    />
  );
}
