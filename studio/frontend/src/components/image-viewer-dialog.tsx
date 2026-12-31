// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ConfirmDestructiveDialog } from "@/components/confirm-destructive-dialog";
import { type ViewerImage, useImageViewerStore } from "@/components/image-viewer";
import { FLOATING, MediaViewer, type MediaViewerActions, type ViewerEditor } from "@/components/media-viewer";
import { Spinner } from "@/components/ui/spinner";
import {
  addLibraryItemToProject,
  startLibraryChat,
  useLibraryFavorite,
  useLibraryFavoritesStore,
} from "@/features/library";
import { useLibraryStore } from "@/features/library/store";
import { useT } from "@/i18n";
import { asPng } from "@/lib/copy-to-clipboard";
import { MessageCircleIcon } from "@/lib/hugeicons-derived";
import { downloadFile, isDownloadCancelled } from "@/lib/native-files";
import { openLink } from "@/lib/open-link";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { LinkSquare02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate, useRouterState } from "@tanstack/react-router";
import { useEffect, useMemo, useState } from "react";

type Loaded =
  | { key: string; url: string; blob: Blob | null }
  | { key: string; failed: true };

function useImageBlob(image: ViewerImage | undefined): Loaded | null {
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  useEffect(() => {
    if (!image) return;
    let live = true;
    let url: string | null = null;
    image
      .load()
      .then(async (blob) => {
        if (!live) return;
        // A data: URL, so an opened SVG can't run as a page on Studio's origin.
        if (/^image\/svg\+xml\b/i.test(blob.type)) {
          const dataUrl = await new Promise<string>((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => resolve(String(reader.result));
            reader.onerror = () => reject(reader.error);
            reader.readAsDataURL(blob);
          });
          if (live) setLoaded({ key: image.key, url: dataUrl, blob });
          return;
        }
        url = URL.createObjectURL(blob);
        setLoaded({ key: image.key, url, blob });
      })
      .catch(
        () =>
          live &&
          setLoaded(
            image.fallbackUrl
              ? { key: image.key, url: image.fallbackUrl, blob: null }
              : { key: image.key, failed: true },
          ),
      );
    return () => {
      live = false;
      if (url) URL.revokeObjectURL(url);
    };
  }, [image]);
  return loaded && image && loaded.key === image.key ? loaded : null;
}

const describe = (error: unknown) => ({ description: error instanceof Error ? error.message : undefined });

export default function ImageViewerDialog({ images, index, open }: { images: ViewerImage[]; index: number; open: boolean }) {
  const t = useT();
  const navigate = useNavigate();
  const { close, step, pick, add, drop } = useImageViewerStore.getState();
  const image = images[index];
  const fetched = useImageBlob(open ? image : undefined);
  const [brokenUrl, setBrokenUrl] = useState<string | null>(null);
  const loaded: Loaded | null =
    fetched && "url" in fetched && fetched.url === brokenUrl
      ? { key: fetched.key, failed: true }
      : fetched;
  const blob = loaded && "blob" in loaded ? loaded.blob : null;
  const failed = loaded !== null && "failed" in loaded;

  const [saved, setSaved] = useState<ReadonlyMap<string, string>>(new Map());
  const libraryId = image?.libraryId;
  const itemId = typeof libraryId === "string" ? libraryId : ((image && saved.get(image.key)) ?? null);
  const { favorite } = useLibraryFavorite(itemId, open);
  const listed = useLibraryStore((state) => (itemId ? state.items.find(({ id }) => id === itemId) : undefined));
  const known = listed !== undefined;
  useEffect(() => {
    if (open && itemId && !known) void useLibraryStore.getState().refresh();
  }, [open, itemId, known]);
  const givenName = listed && listed.name !== (listed.fileName ?? listed.name) ? listed.name : null;
  const keep = async (): Promise<string> => {
    if (typeof libraryId === "string") return libraryId;
    if (!libraryId) throw new Error("This image has no file to save.");
    const id = await libraryId();
    setSaved((current) => new Map(current).set(image.key, id));
    return id;
  };
  const [removing, setRemoving] = useState<ViewerImage | null>(null);
  const remove = async (gone: ViewerImage) => {
    try {
      await drop(gone.key);
      await gone.remove?.run();
    } catch (error) {
      toast.error(t("library.toast.deleteFailed", { name: gone.title }), describe(error));
    }
  };

  const pathname = useRouterState({ select: (state) => state.location.pathname });
  const [openedOn, setOpenedOn] = useState(pathname);
  if (!open && openedOn !== pathname) setOpenedOn(pathname);
  useEffect(() => {
    if (open && pathname !== openedOn) close();
  }, [open, pathname, openedOn, close]);
  useEffect(() => {
    if (!open) return;
    const onClick = (event: MouseEvent) =>
      (event.target as Element | null)?.closest?.("[data-sonner-toast] [data-action]") && close();
    document.addEventListener("click", onClick);
    return () => document.removeEventListener("click", onClick);
  }, [open, close]);

  const items = useMemo(
    () =>
      images.map(({ key, title, load, fallbackUrl }) => ({ id: key, label: title, load, fallbackUrl })),
    [images],
  );

  const actions: MediaViewerActions = {};
  if (image && blob) {
    const name = typeof image.fileName === "string" ? image.fileName : image.fileName(blob.type);
    if (!image.unsent && !image.closeOnClick) {
      actions.primary = {
        label: t("library.menu.chatAboutThis"),
        icon: MessageCircleIcon,
        onClick: () => {
          close();
          startLibraryChat(navigate, { files: [new File([blob], name, { type: blob.type })] });
        },
      };
    }
    actions.onEdit = (prompt, references) => {
      close();
      void import("@/features/library/actions").then(({ editImage }) => editImage(navigate, () => Promise.resolve(blob), prompt, references));
    };
    actions.onDownload = () =>
      void downloadFile(blob, name, blob.type).catch((error) => {
        if (!isDownloadCancelled(error)) toast.error(t("imageViewer.downloadFailed"));
      });
    actions.copy = {
      label: t("imageViewer.copy"),
      onClick: () => {
        if (typeof ClipboardItem === "undefined" || !navigator.clipboard?.write) {
          toast.error(t("imageViewer.copyFailed"));
          return;
        }
        // Made inside the click: Safari refuses a write made after it.
        navigator.clipboard.write([new ClipboardItem({ "image/png": asPng(blob) })]).then(
          () => toast.success(t("imageViewer.copied")),
          () => toast.error(t("imageViewer.copyFailed")),
        );
      },
    };
  }
  if (image && libraryId) {
    actions.favorite = favorite;
    actions.onToggleFavorite = () =>
      void keep()
        .then((id) => {
          const { ids, setFavorite } = useLibraryFavoritesStore.getState();
          return setFavorite(id, !ids.has(id));
        })
        .catch((error: unknown) => toast.error(t("library.toast.favoritesFailed"), describe(error)));
    actions.onAddToProject = (projectId) => keep().then((id) => addLibraryItemToProject(id, projectId));
  }
  if (image?.remove) {
    actions.deleteLabel = image.remove.label;
    actions.onDelete = () => (image.remove?.confirm ? setRemoving(image) : remove(image));
  }

  const editor: ViewerEditor | undefined =
    image && blob
      ? {
          read: () => Promise.resolve(blob),
          galleryId: image.galleryId,
          unsent: image.unsent,
          temporaryChat: image.temporaryChat,
          before: image.before,
          onEdited: (edited, _show, from) =>
            void import("@/features/images/edit-bar/edit-job").then(({ galleryViewerImage }) =>
              add(from, galleryViewerImage(edited)),
            ),
        }
      : undefined;

  return (
    <>
      <MediaViewer
        open={open}
        onOpenChange={(next) => !next && close()}
        title={givenName ?? (image?.title || t("imageViewer.title"))}
        onRename={
          listed
            ? (name) =>
                void useLibraryStore
                  .getState()
                  .patchItem(listed.id, { name })
                  .catch((error: unknown) => toast.error(t("library.toast.renameFailed"), describe(error)))
            : undefined
        }
        media={!failed}
        noun="image"
        variant="lightbox"
        itemKey={image?.key}
        redactFromReload={images.some((item) => item.unsent)}
        closeOnPictureClick={image?.closeOnClick}
        gallery={
          images.length > 1
            ? {
                onPrevious: index > 0 ? () => step(-1) : undefined,
                onNext: index < images.length - 1 ? () => step(1) : undefined,
                items,
                onPick: pick,
              }
            : undefined
        }
        extra={
          image?.source ? (
            <button
              type="button"
              aria-label={t("imageViewer.openSource")}
              title={t("imageViewer.openSource")}
              onClick={() => {
                const { source } = image;
                close();
                if (source) openLink(source);
              }}
              className={cn(
                "flex size-10 shrink-0 cursor-pointer items-center justify-center rounded-full outline-none transition-colors focus-visible:ring-2 focus-visible:ring-ring",
                FLOATING,
              )}
            >
              <HugeiconsIcon icon={LinkSquare02Icon} strokeWidth={1.75} className="size-5" />
            </button>
          ) : undefined
        }
        actions={actions}
        editor={editor}
      >
        {failed ? (
          <p className="m-auto text-sm text-muted-foreground">{t("imageViewer.failed")}</p>
        ) : loaded && "url" in loaded ? (
          <img
            key={loaded.key}
            src={loaded.url}
            alt={image?.title ?? ""}
            onError={() => setBrokenUrl(loaded.url)}
            className={cn(
              "size-full object-contain shadow-[0_1px_10px_rgba(0,0,0,0.08)] dark:shadow-[0_1px_10px_rgba(0,0,0,0.3)]",
              image?.closeOnClick && "cursor-zoom-out",
            )}
          />
        ) : (
          <Spinner className="m-auto size-6" />
        )}
      </MediaViewer>
      <ConfirmDestructiveDialog
        open={removing !== null}
        title={removing?.remove?.confirm?.title ?? ""}
        description={removing?.remove?.confirm?.description ?? ""}
        confirmLabel={t("common.delete")}
        onOpenChange={(next) => !next && setRemoving(null)}
        onConfirm={() => {
          if (removing) remove(removing);
          setRemoving(null);
        }}
      />
    </>
  );
}
