// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ArrowUpRight01Icon,
  FlimSlateIcon,
  MagicWand01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import { type ReactNode, useEffect, useMemo } from "react";

import { ViewerPill } from "@/components/media-viewer";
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
import { audioWorkflow } from "@/features/library/audio-items";
import { LibraryItemViewer } from "@/features/library/components/library-item-viewer";
import { useLibraryStore } from "@/features/library/store";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";

import { useCreateView } from "./create-store";
import { isExampleKey } from "./example-viewer";
import { SavePromptMenuItem } from "./save-prompt";
import { useWallStacks } from "./use-wall-stacks";
import { deleteFromWall, fileIdOf } from "./wall-actions";
import { type WallMedia, tileMembers, wallMedia } from "./wall-items";

function ToolsMenu({
  item,
  children,
}: { item: LibraryItem; children?: ReactNode }) {
  const navigate = useNavigate();
  const picture = wallMedia(item.id) === "image";
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild={true}>
        <ViewerPill
          icon={MagicWand01Icon}
          label="Tools"
          menu={true}
          floating={wallMedia(item.id) !== "audio"}
          extra={true}
        />
      </DropdownMenuTrigger>
      <DropdownMenuContent
        align="end"
        className="unsloth-plus-menu sidebar-row-menu create-menu w-56"
      >
        {picture &&
          WORKFLOW_TABS.map(
            ({ id, label, hint, icon }) =>
              id !== "create" && (
                <DropdownMenuItem
                  key={id}
                  title={hint}
                  // Without a tool named, an edit goes to whichever one the loaded model has.
                  onClick={() =>
                    void editLibraryImage(
                      navigate,
                      item,
                      id === "edit" ? undefined : id,
                    )
                  }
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

/** The Library's viewer over whatever a Create page shows, walking the wall in its own order. */
export function WallViewer({
  active,
  kind,
  extra,
  tools,
  more,
}: {
  active: boolean;
  kind: WallMedia;
  /** What only the owning page can do, for its own kind: buttons, then entries for the Tools and "…" menus. */
  extra?: (item: LibraryItem) => ReactNode;
  tools?: (item: LibraryItem) => ReactNode;
  more?: (item: LibraryItem) => ReactNode;
}) {
  const t = useT();
  const navigate = useNavigate();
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
  const pictures = useMemo(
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
  useEffect(
    () => (active ? () => setViewing(null) : undefined),
    [active, setViewing],
  );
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
  // Speech and songs open here; the other audio tools have a view of their own, with the source beside the result.
  const audioTool =
    own && item && media === "audio" ? audioWorkflow(item) : null;
  const toolView =
    audioTool && audioTool.id !== "speak" && audioTool.id !== "music"
      ? audioTool.label
      : null;
  return (
    <LibraryItemViewer
      item={item}
      pictures={pictures}
      onClose={() => setViewing(null)}
      onOpenItem={setViewing}
      onDelete={(shown) => {
        setViewing(null);
        void deleteFromWall(tileMembers(shown, items));
      }}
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
      extra={
        item &&
        own && (
          <>
            {extra?.(item)}
            {toolView && (
              <ViewerPill
                icon={ArrowUpRight01Icon}
                label={`Open in ${toolView}`}
                floating={false}
                extra={true}
                onClick={() => {
                  setViewing(null);
                  void navigate({
                    to: "/audio",
                    search: { item: fileIdOf(item.id) },
                  });
                }}
              />
            )}
          </>
        )
      }
    />
  );
}
