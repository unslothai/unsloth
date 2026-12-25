// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ArchiveIcon,
  Cancel01Icon,
  CheckListIcon,
  Download01Icon,
  FilterHorizontalIcon,
  Tick02Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { type ReactNode, useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { HEADER_ICON_BUTTON } from "@/components/media-page-link";
import { ToolbarTip } from "@/features/library";
import { StarPointedIcon, TrashIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";

const MARK =
  "pointer-events-none absolute flex items-center justify-center rounded-full bg-background/80 text-foreground shadow-sm backdrop-blur";

export function TileTick({ ticked }: { ticked: boolean }) {
  return (
    <span
      aria-hidden="true"
      className={cn(MARK, "left-1 top-1 z-30 size-4.5 ring-1 ring-wash-30", ticked && "bg-foreground text-background ring-foreground")}
    >
      {ticked && <HugeiconsIcon icon={Tick02Icon} strokeWidth={2.5} className="size-3" />}
    </span>
  );
}

export function TileVersions({ count }: { count: number }) {
  return (
    <span className={cn(MARK, "left-1 top-1 h-4 min-w-4 px-1 text-ui-10 font-medium tabular-nums")}>
      <span aria-hidden="true">{count}</span>
      <span className="sr-only">{count} versions</span>
    </span>
  );
}

export interface StripFilter<T extends string> {
  value: T;
  label: string;
}

export function StripMenu<T extends string>({
  active,
  noun,
  shelf,
  filter,
  filters,
  onFilter,
  stacked,
  onStacked,
  toggles,
  onSelect,
  onOpenArchive,
  children,
}: {
  active: boolean;
  noun: string;
  /** What the archive shortcut opens. */
  shelf: string;
  filter: T;
  filters: readonly StripFilter<T>[];
  onFilter: (filter: T) => void;
  stacked?: boolean;
  onStacked?: (on: boolean) => void;
  toggles: readonly { label: string; checked: boolean; onChange: (on: boolean) => void }[];
  onSelect: () => void;
  onOpenArchive: () => void;
  children?: ReactNode;
}) {
  const [open, setOpen] = useState(false);
  const byKeyboard = useRef(false);
  const shown = filter === filters[0]?.value ? null : filters.find((item) => item.value === filter)?.label;
  const label = shown ? `Options for ${noun}, showing ${shown.toLowerCase()}` : `Options for ${noun}`;
  return (
    <DropdownMenu open={active && open} onOpenChange={setOpen}>
      <ToolbarTip label={shown ?? "View and select"}>
        <DropdownMenuTrigger asChild={true}>
          <button
            type="button"
            aria-label={label}
            onPointerDown={() => {
              byKeyboard.current = false;
            }}
            onKeyDown={() => {
              byKeyboard.current = true;
            }}
            className={cn(HEADER_ICON_BUTTON, shown && "bg-nav-surface-hover")}
          >
            <HugeiconsIcon icon={FilterHorizontalIcon} strokeWidth={1.75} className="size-icon" />
          </button>
        </DropdownMenuTrigger>
      </ToolbarTip>
      <DropdownMenuContent
        align="end"
        // Focus returned after a mouse click would draw the keyboard ring.
        onCloseAutoFocus={(event) => !byKeyboard.current && event.preventDefault()}
        className="unsloth-plus-menu sidebar-row-menu w-60"
      >
        {children && (
          <>
            {children}
            <DropdownMenuSeparator />
          </>
        )}
        <DropdownMenuItem onClick={onSelect}>
          <HugeiconsIcon icon={CheckListIcon} strokeWidth={1.75} className="size-icon" />
          Select {noun}
        </DropdownMenuItem>
        <DropdownMenuSeparator />
        {toggles.map(({ label: name, checked, onChange }) => (
          <DropdownMenuCheckboxItem key={name} checked={checked} onCheckedChange={(on) => onChange(on === true)}>
            {name}
          </DropdownMenuCheckboxItem>
        ))}
        {filters.length > 0 && (
          <>
            <DropdownMenuSeparator />
            <DropdownMenuRadioGroup value={filter} onValueChange={(value) => onFilter(value as T)}>
              {filters.map((item) => (
                <DropdownMenuRadioItem key={item.value} value={item.value}>
                  {item.label}
                </DropdownMenuRadioItem>
              ))}
            </DropdownMenuRadioGroup>
            <DropdownMenuSeparator />
            <DropdownMenuCheckboxItem
              checked={stacked}
              disabled={shown !== null}
              onCheckedChange={(on) => onStacked?.(on === true)}
            >
              Group edits
            </DropdownMenuCheckboxItem>
          </>
        )}
        <DropdownMenuSeparator />
        <DropdownMenuItem onClick={onOpenArchive}>
          <HugeiconsIcon icon={ArchiveIcon} strokeWidth={1.75} className="size-icon" />
          Archived {shelf}
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

function BarButton({
  icon,
  label,
  onClick,
  disabled,
  destructive,
}: {
  icon: IconSvgElement;
  label: string;
  onClick: () => void;
  disabled: boolean;
  destructive?: boolean;
}) {
  return (
    <Button
      size="sm"
      variant="ghost"
      title={label}
      aria-label={label}
      disabled={disabled}
      onClick={onClick}
      className={cn("gap-1.5 border-0", destructive && "text-destructive hover:text-destructive")}
    >
      <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-4" />
      <span className="hidden @[40rem]:inline">{label}</span>
    </Button>
  );
}

export function StripSelectionBar({
  count,
  allSelected,
  allFavorite,
  busy,
  selecting,
  onSelectAll,
  onSelectNone,
  onFavorite,
  onDownload,
  onArchive,
  onDelete,
  onClose,
}: {
  count: number;
  allSelected: boolean;
  allFavorite: boolean;
  busy: boolean;
  selecting: boolean;
  onSelectAll: () => void;
  onSelectNone: () => void;
  onFavorite: () => void;
  onDownload: () => void;
  onArchive: () => void;
  onDelete: () => void;
  onClose: () => void;
}) {
  const off = busy || selecting || count === 0;
  return (
    <div className="pointer-events-none absolute inset-x-2 bottom-24 z-30 flex justify-center @container">
    <div
      role="toolbar"
      aria-label="Selected items"
      className="pointer-events-auto flex items-center gap-0.5 rounded-full bg-background p-1 pl-4 shadow-lg ring-1 ring-border"
    >
      <span aria-live="polite" className="mr-2 whitespace-nowrap text-sm font-medium tabular-nums">
        {count}
        <span className="sr-only @[28rem]:not-sr-only"> selected</span>
      </span>
      <Button size="sm" variant="ghost" disabled={busy || selecting} onClick={allSelected ? onSelectNone : onSelectAll} className="border-0">
        {selecting ? "Selecting…" : allSelected ? "Select none" : "Select all"}
      </Button>
      <span aria-hidden="true" className="mx-1 h-5 w-px bg-border" />
      <BarButton
        icon={StarPointedIcon}
        label={allFavorite && count > 0 ? "Unfavorite" : "Favorite"}
        disabled={off}
        onClick={onFavorite}
      />
      <BarButton icon={Download01Icon} label="Download" disabled={off} onClick={onDownload} />
      <BarButton icon={ArchiveIcon} label="Archive" disabled={off} onClick={onArchive} />
      <BarButton icon={TrashIcon} label="Delete" disabled={off} onClick={onDelete} destructive={true} />
      <Button
        size="icon-sm"
        variant="ghost"
        title="Stop selecting"
        aria-label="Stop selecting"
        onClick={onClose}
        className="rounded-full border-0"
      >
        <HugeiconsIcon icon={Cancel01Icon} strokeWidth={1.75} className="size-4" />
      </Button>
    </div>
    </div>
  );
}
