// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useNavigate } from "@tanstack/react-router";
import { type ReactNode, useMemo } from "react";

import type { ViewerEditor } from "@/components/media-viewer";
import { originalOf } from "@/features/images/edit-bar/edit-job";
import { translate } from "@/i18n";
import { toast } from "@/lib/toast";

import {
  MAX_EDIT_SOURCE_BYTES,
  chatAboutItems,
  chatWithModel,
  downloadLibraryItem,
  downloadLibraryItems,
  editLibraryImage,
  galleryIdOf,
} from "../actions";
import { type LibraryItem, errorMessage, libraryItemFile } from "../api";
import { runSiblings } from "../audio-items";
import { useLibraryFavoritesStore } from "../favorites-store";
import { useLibraryStore } from "../store";
import { LibraryPreview } from "./library-preview";

export function LibraryItemViewer({
  item: listed,
  pictures,
  onClose,
  onOpenItem,
  onDelete,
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
}) {
  const navigate = useNavigate();
  const items = useLibraryStore((s) => s.items);
  const refresh = useLibraryStore((s) => s.refresh);
  const patchItem = useLibraryStore((s) => s.patchItem);
  // A star set on a tile reaches the list only with its next refresh.
  const favorite = useLibraryFavoritesStore((s) => listed !== null && s.ids.has(listed.id));
  const item = useMemo(
    () => (listed && listed.favorite !== favorite ? { ...listed, favorite } : listed),
    [listed, favorite],
  );
  const run = useMemo(
    () => (item ? runSiblings(items, item) : []),
    [items, item],
  );
  const editor = (shown: LibraryItem): ViewerEditor => {
    const galleryId = galleryIdOf(shown);
    return {
      read: () => libraryItemFile(shown, MAX_EDIT_SOURCE_BYTES),
      galleryId,
      before:
        galleryId && shown.media?.edited
          ? originalOf({ id: galleryId, sources: { init: {} } })
          : undefined,
      onEdited: (image, show) => {
        const id = `image:${image.id}`;
        void refresh().then(() => {
          if (
            show &&
            useLibraryStore.getState().items.some((other) => other.id === id)
          )
            onOpenItem(id);
        });
      },
    };
  };
  return (
    <LibraryPreview
      item={item}
      onOpenChange={(open) => !open && onClose()}
      onChat={(shown) =>
        void (shown.model
          ? chatWithModel(navigate, shown)
          : chatAboutItems(navigate, [shown]))
      }
      onDownload={(shown) => void downloadLibraryItem(shown)}
      onToggleFavorite={(shown) =>
        void patchItem(shown.id, { favorite: !shown.favorite }).catch((error) =>
          toast.error(translate("library.toast.favoritesFailed"), {
            description: errorMessage(error),
          }),
        )
      }
      onEdit={(shown) => void editLibraryImage(navigate, shown)}
      editor={editor}
      onDelete={onDelete}
      onSaved={() => void refresh()}
      run={run}
      pictures={pictures}
      onOpenItem={onOpenItem}
      onRename={(shown, name) =>
        void patchItem(shown.id, { name }).catch((error) =>
          toast.error(translate("library.toast.renameFailed"), {
            description: errorMessage(error),
          }),
        )
      }
      onDownloadRun={(clips) => void downloadLibraryItems(clips)}
      {...slots}
    />
  );
}
