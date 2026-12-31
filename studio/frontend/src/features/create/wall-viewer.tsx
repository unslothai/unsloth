// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { FlimSlateIcon, MagicWand01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import { type ReactNode, useContext, useEffect, useMemo, useRef } from "react";

import { ViewerPill } from "@/components/media-viewer";
import { ViewerDraft } from "@/components/media-viewer-place";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { WORKFLOW_TABS } from "@/features/images/workflows";
import {
  editLibraryImage,
  makeVideoFromLibraryImage,
} from "@/features/library/actions";
import type { LibraryItem } from "@/features/library/api";
import { LibraryItemViewer } from "@/features/library/components/library-item-viewer";
import { useLibraryStore } from "@/features/library/store";
import { useSettingsDialogStore } from "@/features/settings";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";

import { useCreateView } from "./create-store";
import { isExampleKey } from "./example-viewer";
import { SavePromptMenuItem } from "./save-prompt";
import { useWallStacks } from "./use-wall-stacks";
import { ViewerPlace } from "./viewer-place";
import { archiveFromWall, deleteFromWall } from "./wall-actions";
import { WallDownload } from "./wall-download";
import { type WallMedia, beside, leaving, wallMedia } from "./wall-items";

function ToolsMenu({
  item,
  children,
}: { item: LibraryItem; children?: ReactNode }) {
  const navigate = useNavigate();
  const editDraft = useContext(ViewerDraft);
  const picture = wallMedia(item.id) === "image";
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild={true}>
        <ViewerPill
          icon={MagicWand01Icon}
          label="Tools"
          menu={true}
          floating={true}
          extra={true}
        />
      </DropdownMenuTrigger>
      <DropdownMenuContent
        align="end"
        className="unsloth-plus-menu sidebar-row-menu create-menu create-pill-menu w-56"
      >
        {picture &&
          WORKFLOW_TABS.map(
            ({ id, label, hint, icon }) =>
              id !== "create" && (
                <DropdownMenuItem
                  key={id}
                  title={hint}
                  onClick={() => {
                    const draft = editDraft?.current;
                    void editLibraryImage(
                      navigate,
                      item,
                      id === "edit" ? undefined : id,
                      id === "edit" || id === "reference"
                        ? draft ?? undefined
                        : id === "transform" && draft ? { prompt: draft.prompt, current: draft.current } : undefined,
                    );
                  }}
                >
                  <HugeiconsIcon
                    icon={icon}
                    strokeWidth={1.75}
                    className="size-icon"
                  />
                  {label}
                </DropdownMenuItem>
              ),
          )}
        {picture && (
          <>
            <DropdownMenuSeparator />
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
          </>
        )}
        {children}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

export function WallViewer({
  active,
  kind,
  extra,
  tools,
  more,
}: {
  active: boolean;
  kind: WallMedia;
  extra?: (item: LibraryItem) => ReactNode;
  tools?: (item: LibraryItem) => ReactNode;
  more?: (item: LibraryItem) => ReactNode;
}) {
  const t = useT();
  const download = useContext(WallDownload);
  const viewing = useCreateView((s) =>
    active && !isExampleKey(s.viewing) ? s.viewing : null,
  );
  const setViewing = useCreateView((s) => s.setViewing);
  const items = useLibraryStore((s) => s.items);
  const refresh = useLibraryStore((s) => s.refresh);
  const stacks = useWallStacks(viewing !== null, kind);
  const item = useMemo(
    () => items.find(({ id }) => id === viewing) ?? null,
    [items, viewing],
  );
  const listed = useMemo(
    () =>
      stacks
        .flatMap((stack) =>
          stack.versions.some(({ id }) => id === viewing)
            ? stack.versions
            : [stack.item],
        )
        .filter(({ id }) => wallMedia(id) !== "audio"),
    [stacks, viewing],
  );
  const around = useRef<readonly LibraryItem[]>([]);
  const pictures = useMemo(
    () => beside(item, listed, around.current, items),
    [item, listed, items],
  );
  useEffect(() => {
    around.current = viewing ? pictures : [];
  }, [viewing, pictures]);
  useEffect(
    () => (active ? () => setViewing(null) : undefined),
    [active, setViewing],
  );
  const leave = (shown: LibraryItem) => {
    const { gone, next } = leaving(shown, items);
    setViewing(next);
    return gone;
  };
  const missing = viewing !== null && item === null ? viewing : null;
  useEffect(() => {
    if (!missing) return;
    let live = true;
    void refresh().then(() => {
      const { items: now, status } = useLibraryStore.getState();
      if (!live || now.some(({ id }) => id === missing)) return;
      setViewing(null);
      if (status === "ready") toast(t("library.toast.missingItem"));
    });
    return () => {
      live = false;
    };
  }, [missing, refresh, setViewing, t]);

  const media = item && wallMedia(item.id);
  const own = media === kind;
  return (
    <ViewerPlace>
      <LibraryItemViewer
        onDownload={download && ((shown) => download([shown]))}
        onArchive={(shown) =>
          void archiveFromWall(
            leave(shown),
            useSettingsDialogStore.getState().openArchivedMedia,
          )
        }
        item={item}
        pictures={pictures}
        onClose={() => setViewing(null)}
        onOpenItem={setViewing}
        onDelete={(shown) => void deleteFromWall(leave(shown))}
        tools={
          item &&
          (media === "image" || (own && tools)) && (
            <ToolsMenu item={item}>{own && tools?.(item)}</ToolsMenu>
          )
        }
        moreItems={
          item && (
            <>
              {own && more?.(item)}
              <SavePromptMenuItem item={item} />
            </>
          )
        }
        atHome={own}
        extra={item && own && extra?.(item)}
      />
    </ViewerPlace>
  );
}
