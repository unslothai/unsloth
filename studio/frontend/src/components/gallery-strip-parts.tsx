// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ArchiveIcon,
  Cancel01Icon,
  CheckListIcon,
  Download01Icon,
  FilmRoll01Icon,
  FilterMailIcon,
  Tick02Icon,
  ViewIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { type MouseEvent, type ReactNode, useRef, useState } from "react";

import { ClearCornerCards } from "@/components/clear-corner-cards";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { ToolbarTip } from "@/features/library";
import { StarPointedIcon, TrashIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";

const MARK =
  "pointer-events-none absolute flex items-center justify-center rounded-full bg-background/80 text-foreground shadow-sm backdrop-blur";

export function TileTick({
  ticked,
  className = "right-4 bottom-4",
}: { ticked: boolean; className?: string }) {
  return (
    <span
      aria-hidden="true"
      className={cn(
        MARK,
        "z-30 size-4 ring-[1.5px] ring-white/85 bg-black/35 dark:bg-black/35",
        ticked && "bg-foreground text-background ring-background dark:bg-foreground",
        className,
      )}
    >
      {ticked && <HugeiconsIcon icon={Tick02Icon} strokeWidth={2.75} className="size-2.5" />}
    </span>
  );
}

export function TileDot({
  label,
  tabIndex,
  onPick,
  className,
}: {
  label: string;
  tabIndex?: number;
  onPick: (event: MouseEvent<HTMLElement>) => void;
  className?: string;
}) {
  return (
    <button
      type="button"
      tabIndex={tabIndex}
      aria-label={label}
      onClick={(event) => {
        onPick(event);
        // The dot gives way to a tick, so the tile takes the focus.
        event.currentTarget.parentElement?.querySelector<HTMLElement>("[data-open]")?.focus();
      }}
      className={cn(
        "absolute right-2 bottom-2 z-10 grid size-8 cursor-pointer place-items-center rounded-full text-white outline-none focus-visible:ring-2 focus-visible:ring-white",
        className,
      )}
    >
      <span className="size-4 rounded-full bg-black/35 ring-[1.5px] ring-white/85" />
    </button>
  );
}

export interface StripFilter<T extends string> {
  value: T;
  label: string;
  icon: IconSvgElement;
}

export function MenuIcon({ icon }: { icon: IconSvgElement }) {
  return <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-icon" />;
}

export function StripMenu<T extends string>({
  active,
  noun,
  narrowed,
  shelf,
  filter,
  filters,
  onFilter,
  toggles,
  onSelect,
  onOpenArchive,
  buttonClassName,
  sort,
  flat = false,
  children,
}: {
  active: boolean;
  flat?: boolean;
  noun: string;
  narrowed: boolean;
  shelf: string;
  filter: T;
  filters: readonly StripFilter<T>[];
  onFilter: (filter: T) => void;
  toggles: readonly { label: string; icon: IconSvgElement; checked: boolean; onChange: (on: boolean) => void }[];
  onSelect?: () => void;
  onOpenArchive?: () => void;
  buttonClassName: string;
  sort?: ReactNode;
  children?: ReactNode;
}) {
  const [open, setOpen] = useState(false);
  const byKeyboard = useRef(false);
  const shown = filter === filters[0]?.value ? null : filters.find((item) => item.value === filter)?.label;
  const choices = (
    <DropdownMenuRadioGroup value={filter} onValueChange={(value) => onFilter(value as T)}>
      {filters.map((item) => (
        <DropdownMenuRadioItem key={item.value} value={item.value}>
          <MenuIcon icon={item.icon} />
          {item.label}
        </DropdownMenuRadioItem>
      ))}
    </DropdownMenuRadioGroup>
  );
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
            className={cn(buttonClassName, narrowed && "bg-[color-mix(in_oklab,var(--foreground)_10%,var(--background))] text-foreground")}
          >
            <HugeiconsIcon icon={FilterMailIcon} strokeWidth={1.75} className="size-icon" />
          </button>
        </DropdownMenuTrigger>
      </ToolbarTip>
      <DropdownMenuContent
        align="end"
        sideOffset={8}
        onCloseAutoFocus={(event) => !byKeyboard.current && event.preventDefault()}
        className="unsloth-plus-menu sidebar-row-menu create-menu create-pill-menu w-64"
      >
        {children}
        {children && <DropdownMenuSeparator />}
        {sort}
        {flat && (
          <>
            <DropdownMenuSeparator />
            {choices}
          </>
        )}
        {!flat && filters.length > 0 && (
          <DropdownMenuSub>
            <DropdownMenuSubTrigger>
              <MenuIcon icon={ViewIcon} />
              Show
              <span className="min-w-0 flex-1 truncate text-right text-muted-foreground">
                {(filters.find((item) => item.value === filter) ?? filters[0]).label}
              </span>
            </DropdownMenuSubTrigger>
            <DropdownMenuSubContent className="unsloth-plus-menu sidebar-row-menu create-menu create-pill-menu w-52">
              {choices}
            </DropdownMenuSubContent>
          </DropdownMenuSub>
        )}
        {onSelect && (
          <DropdownMenuItem onClick={onSelect}>
            <MenuIcon icon={CheckListIcon} />
            Select {noun}
          </DropdownMenuItem>
        )}
        {toggles.map(({ label: name, icon, checked, onChange }) => (
          <DropdownMenuCheckboxItem key={name} checked={checked} onCheckedChange={(on) => onChange(on === true)}>
            <MenuIcon icon={icon} />
            {name}
          </DropdownMenuCheckboxItem>
        ))}
        {onOpenArchive && (
          <>
            <DropdownMenuSeparator />
            <DropdownMenuItem onClick={onOpenArchive}>
              <MenuIcon icon={ArchiveIcon} />
              Archived {shelf}
            </DropdownMenuItem>
          </>
        )}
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
  onJoin,
  onArchive,
  onDelete,
  onClose,
  place = "absolute inset-x-2 bottom-24 z-30",
}: {
  count: number;
  allSelected: boolean;
  allFavorite: boolean;
  busy: boolean;
  selecting: boolean;
  onSelectAll: () => void;
  onSelectNone: () => void;
  onFavorite: (() => void) | null;
  onDownload: () => void;
  onJoin?: () => void;
  onArchive: (() => void) | null;
  onDelete: () => void;
  onClose: () => void;
  place?: string;
}) {
  const off = busy || selecting || count === 0;
  return (
    <div className={cn("pointer-events-none flex justify-center @container", place)}>
    <div
      data-bottom-bar=""
      role="toolbar"
      aria-label="Selected items"
      className="create-select-bar pointer-events-auto flex items-center gap-0.5 rounded-full bg-card p-1 pl-4 shadow-[var(--composer-shadow)]"
    >
      <ClearCornerCards of="[role=toolbar]" />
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
        disabled={off || !onFavorite}
        onClick={() => onFavorite?.()}
      />
      <BarButton icon={Download01Icon} label="Download" disabled={off} onClick={onDownload} />
      {onJoin && <BarButton icon={FilmRoll01Icon} label="Join clips" disabled={off} onClick={onJoin} />}
      <BarButton icon={ArchiveIcon} label="Archive" disabled={off || !onArchive} onClick={() => onArchive?.()} />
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
