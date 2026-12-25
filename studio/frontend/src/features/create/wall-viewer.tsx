// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ArrowUpRight01Icon,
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
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { WORKFLOW_TABS } from "@/features/images/workflows";
import { editLibraryImage } from "@/features/library/actions";
import type { LibraryItem } from "@/features/library/api";
import { LibraryItemViewer } from "@/features/library/components/library-item-viewer";
import { useLibraryStore } from "@/features/library/store";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import type { ImageEditTool } from "@/stores/image-edit-handoff";

import { useCreateView } from "./create-store";
import { useWallStacks } from "./use-wall-stacks";
import { deleteFromWall, fileIdOf } from "./wall-actions";
import { type WallMedia, tileMembers, wallMedia } from "./wall-items";

/** What the viewer's own edit bar cannot do. */
const TOOLS: ImageEditTool[] = ["transform", "inpaint", "upscale", "reference"];
const PAGE = {
  image: ["/images", "Images"],
  video: ["/video", "Video"],
  audio: ["/audio", "Audio"],
} as const;

function ToolsMenu({
  item,
  children,
}: { item: LibraryItem; children?: ReactNode }) {
  const navigate = useNavigate();
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild={true}>
        <ViewerPill icon={MagicWand01Icon} label="Tools" extra={true} />
      </DropdownMenuTrigger>
      <DropdownMenuContent
        align="end"
        className="unsloth-plus-menu sidebar-row-menu w-52"
      >
        {(wallMedia(item.id) === "image" ? TOOLS : []).map((tool) => {
          const tab = WORKFLOW_TABS.find(({ id }) => id === tool);
          return (
            tab && (
              <DropdownMenuItem
                key={tool}
                title={tab.hint}
                onClick={() => void editLibraryImage(navigate, item, tool)}
              >
                <HugeiconsIcon
                  icon={tab.icon}
                  strokeWidth={1.75}
                  className="size-icon"
                />
                {tab.label}
              </DropdownMenuItem>
            )
          );
        })}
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
}: {
  active: boolean;
  kind: WallMedia;
  /** What only the owning page can do, for its own kind: buttons, then entries for the Tools menu. */
  extra?: (item: LibraryItem) => ReactNode;
  tools?: (item: LibraryItem) => ReactNode;
}) {
  const t = useT();
  const navigate = useNavigate();
  const viewing = useCreateView((s) => (active ? s.viewing : null));
  const setViewing = useCreateView((s) => s.setViewing);
  const items = useLibraryStore((s) => s.items);
  const refresh = useLibraryStore((s) => s.refresh);
  const stacks = useWallStacks(viewing !== null);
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
      extra={
        item &&
        media && (
          <>
            {media === kind && extra?.(item)}
            {(media === "image" || (media === kind && tools)) && (
              <ToolsMenu item={item}>
                {media === kind && tools?.(item)}
              </ToolsMenu>
            )}
            {(media !== kind || media === "audio") && (
              <ViewerPill
                icon={ArrowUpRight01Icon}
                label={`Open in ${PAGE[media][1]}`}
                floating={media !== "audio"}
                extra={true}
                onClick={() => {
                  setViewing(null);
                  void navigate({
                    to: PAGE[media][0],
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
