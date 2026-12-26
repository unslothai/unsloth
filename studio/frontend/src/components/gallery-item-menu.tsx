// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ArchiveIcon,
  ArchiveRestoreIcon,
  CursorTextIcon,
  Download01Icon,
  MoreHorizontalIcon,
  PinIcon,
  PinOffIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useEffect, useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { useT } from "@/i18n";
import { PinSolidIcon, StarPointedIcon, TrashIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";
import { type MediaNoun, useProjectSubmenu } from "./project-submenu";

/** A tile is itself a <button>, so the menu must be its SIBLING, never a child. */
export type GalleryItemMenuVariant = "toolbar" | "overlay" | "row";

export function GalleryItemMenu({
  pinned,
  archived,
  favorite,
  onToggleFavorite,
  onRename,
  onTogglePin,
  onToggleArchive,
  onDelete,
  onDownload,
  onAddToProject,
  leadingItems,
  variant = "toolbar",
  noun,
  active = true,
  open: openProp,
  onOpenChange,
  className,
}: {
  pinned: boolean;
  archived: boolean;
  favorite?: boolean;
  onToggleFavorite?: () => void;
  onRename?: () => void;
  onTogglePin: () => void;
  onToggleArchive: () => void;
  onDelete: () => void;
  onDownload?: () => void;
  onAddToProject?: (projectId: string) => Promise<{ already: boolean }>;
  leadingItems?: ReactNode;
  variant?: GalleryItemMenuVariant;
  noun: MediaNoun;
  /** False while the page is off-tab; forces the menu shut so a portalled popup cannot outlive it. */
  active?: boolean;
  /** Opens the menu from outside, e.g. a right-click on the tile it sits on. Uncontrolled when omitted. */
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
  className?: string;
}) {
  // Controlled: the menu portals to body, so the inert page wrapper cannot contain it.
  const t = useT();
  const [ownOpen, setOwnOpen] = useState(false);
  const open = openProp ?? ownOpen;
  const setOpen = (next: boolean) => {
    setOwnOpen(next);
    onOpenChange?.(next);
  };
  const project = useProjectSubmenu({ noun, onAddToProject });
  const closeProject = project.close;
  useEffect(() => {
    if (!active) {
      setOwnOpen(false);
      closeProject();
    }
  }, [active, closeProject]);

  const overlay = variant === "overlay";
  const byKeyboard = useRef(false);
  const row = variant === "row";
  const menu = (
    <DropdownMenu open={active && open} onOpenChange={(o) => setOpen(active && o)}>
      <DropdownMenuTrigger asChild={true}>
        <Button
          size={overlay || row ? "icon-xs" : "icon-sm"}
          variant="ghost"
          title="More"
          aria-label={`More actions for this ${noun}`}
          onKeyDown={() => {
            byKeyboard.current = true;
          }}
          onPointerDown={() => {
            byKeyboard.current = false;
          }}
          className={cn(
            // Circular hover, no border: focus returning on close would draw one. Keyboard focus tints instead.
            "rounded-full border-0 focus-visible:bg-muted dark:focus-visible:bg-muted/50",
            overlay &&
              "bg-background/80 text-foreground shadow-sm backdrop-blur pointer-coarse:size-8 hover:bg-background focus-visible:bg-background aria-expanded:bg-background dark:focus-visible:bg-background",
            row && "text-muted-foreground hover:text-foreground",
            className,
          )}
        >
          <HugeiconsIcon
            icon={MoreHorizontalIcon}
            className={overlay || row ? "size-3.5" : "size-4"}
          />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent
        align="end"
        // Focus back on a tile would ring its button and hold its icons in view after the pointer has left.
        onCloseAutoFocus={(event) => {
          if (overlay && !byKeyboard.current) event.preventDefault();
          byKeyboard.current = false;
        }}
        className="unsloth-plus-menu sidebar-row-menu menu-flat-destructive w-52"
      >
        {leadingItems ? (
          <>
            {leadingItems}
            <DropdownMenuSeparator />
          </>
        ) : null}
        {onRename && (
          <DropdownMenuItem onClick={onRename}>
            <HugeiconsIcon icon={CursorTextIcon} strokeWidth={1.75} className="size-icon" />
            {t("common.rename")}
          </DropdownMenuItem>
        )}
        <DropdownMenuItem onClick={onTogglePin}>
          <HugeiconsIcon icon={pinned ? PinOffIcon : PinIcon} strokeWidth={1.75} className="size-icon" />
          {pinned ? "Unpin" : "Pin"}
        </DropdownMenuItem>
        {onToggleFavorite && (
          <DropdownMenuItem onClick={onToggleFavorite}>
            <HugeiconsIcon
              icon={StarPointedIcon}
              strokeWidth={1.75}
              className={cn("size-icon", favorite && "[&_path]:fill-current")}
            />
            {t(favorite ? "library.menu.removeFromFavorites" : "library.menu.addToFavorites")}
          </DropdownMenuItem>
        )}
        {onDownload ? (
          <DropdownMenuItem onClick={onDownload}>
            <HugeiconsIcon icon={Download01Icon} strokeWidth={1.75} className="size-icon" />
            Download
          </DropdownMenuItem>
        ) : null}
        {project.submenu}
        <DropdownMenuItem onClick={onToggleArchive}>
          <HugeiconsIcon icon={archived ? ArchiveRestoreIcon : ArchiveIcon} strokeWidth={1.75} className="size-icon" />
          {archived ? "Restore from archive" : "Archive"}
        </DropdownMenuItem>
        <DropdownMenuSeparator />
        <DropdownMenuItem variant="destructive" onClick={onDelete}>
          <HugeiconsIcon icon={TrashIcon} strokeWidth={1.75} className="size-icon" />
          Delete
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );

  const newProjectDialog = project.dialog;

  if (!overlay && !row) {
    return (
      <>
        {menu}
        {newProjectDialog}
      </>
    );
  }
  return (
    <span
      className={cn(
        "inline-flex",
        active && open
          ? "opacity-100"
          : "opacity-0 group-hover:opacity-100 has-[button:focus-visible]:opacity-100 pointer-coarse:opacity-100",
      )}
    >
      {menu}
      {newProjectDialog}
    </span>
  );
}

export function GalleryPinBadge({
  noun,
  onUnpin,
  className,
}: {
  noun: string;
  onUnpin: () => void;
  className?: string;
}) {
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        <button
          type="button"
          title="Unpin"
          aria-label={`Unpin this ${noun}`}
          onClick={onUnpin}
          className={cn(
            "group/pin absolute flex items-center justify-center rounded-full bg-background/80 p-0.5 text-foreground shadow-sm backdrop-blur outline-none transition-colors hover:bg-background focus-visible:ring-2 focus-visible:ring-ring",
            className,
          )}
        >
          <HugeiconsIcon
            icon={PinSolidIcon}
            className="size-3 group-hover/pin:hidden group-focus-visible/pin:hidden"
          />
          <HugeiconsIcon
            icon={PinOffIcon}
            className="hidden size-3 group-hover/pin:block group-focus-visible/pin:block"
          />
        </button>
      </TooltipTrigger>
      <TooltipContent>Unpin</TooltipContent>
    </Tooltip>
  );
}
