// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ArchiveIcon,
  Cancel01Icon,
  CheckListIcon,
  Download01Icon,
  FilterHorizontalIcon,
  LibrariesIcon,
  Tick02Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import {
  type ComponentProps,
  type ReactNode,
  type RefObject,
  useEffect,
  useRef,
  useState,
} from "react";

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
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { ROUND_BUTTON, ToolbarTip } from "@/features/library";
import { useT } from "@/i18n";
import { useEdgeFades } from "@/hooks/use-edge-fades";
import { StarPointedIcon, TrashIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";

const MARK =
  "pointer-events-none absolute flex items-center justify-center rounded-full bg-background/80 text-foreground shadow-sm backdrop-blur";

export function TileShown({ className }: { className?: string }) {
  return (
    <span
      className={cn(
        "pointer-events-none absolute inset-0 rounded-md border-2 border-foreground shadow-[inset_0_0_0_1px_var(--background)]",
        className,
      )}
    />
  );
}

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

const STAR = "size-3 [&_path]:fill-current";

export function TileFavorite({ className, onRemove }: { className?: string; onRemove?: () => void }) {
  const t = useT();
  if (!onRemove) {
    return (
      <span className={cn(MARK, "size-4 text-amber-500", className)}>
        <HugeiconsIcon icon={StarPointedIcon} strokeWidth={1.75} className={STAR} />
        <span className="sr-only">Favorite</span>
      </span>
    );
  }
  const label = t("library.menu.removeFromFavorites");
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        <button
          type="button"
          aria-label={label}
          onClick={onRemove}
          className={cn(
            MARK,
            "group/star pointer-events-auto size-4 cursor-pointer text-amber-500 outline-none transition-colors before:absolute before:-inset-0.5 hover:bg-background focus-visible:ring-2 focus-visible:ring-ring",
            className,
          )}
        >
          <HugeiconsIcon
            icon={StarPointedIcon}
            strokeWidth={1.75}
            className={cn(STAR, "group-hover/star:[&_path]:fill-none group-focus-visible/star:[&_path]:fill-none")}
          />
        </button>
      </TooltipTrigger>
      <TooltipContent>{label}</TooltipContent>
    </Tooltip>
  );
}

/** A picture whose page was closed before the last step of its edit. */
export function TileUnfinished({ className }: { className?: string }) {
  const t = useT();
  return (
    <span className={cn(MARK, "max-w-[calc(100%-0.25rem)] px-0.5 py-0.5 text-ui-10 font-medium", className)}>
      <span className="truncate">{t("imageEdit.unfinished")}</span>
      <span className="sr-only">{t("imageEdit.unfinishedHint")}</span>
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

export function StripFrame({
  menu,
  stripRef,
  tiles,
  onNearEnd,
  children,
  ...drag
}: {
  menu: ReactNode;
  stripRef: RefObject<HTMLDivElement | null>;
  tiles: number;
  onNearEnd: () => void;
  children: ReactNode;
} & Pick<ComponentProps<"div">, "onDragOver" | "onDragLeave" | "onDrop">) {
  const measure = useEdgeFades(stripRef, tiles);
  useEffect(() => {
    const el = stripRef.current;
    if (!el) return;
    // React's own wheel listener is passive and cannot stop the page scrolling.
    const onWheel = (event: WheelEvent) => {
      if (event.ctrlKey || event.shiftKey || Math.abs(event.deltaX) >= Math.abs(event.deltaY)) return;
      const from = el.scrollLeft;
      el.scrollLeft += event.deltaY * (event.deltaMode === WheelEvent.DOM_DELTA_LINE ? 24 : 1);
      if (el.scrollLeft !== from) event.preventDefault();
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [stripRef]);
  return (
    <div className="flex shrink-0 items-center border-t border-[color-mix(in_oklab,var(--foreground)_calc(10%*var(--contrast-edge-gain,1)),transparent)] pl-3">
      {menu}
      <div
        ref={stripRef}
        {...drag}
        onScroll={(event) => {
          measure();
          const el = event.currentTarget;
          if (el.scrollWidth - el.scrollLeft - el.clientWidth < 400) onNearEnd();
        }}
        className="edge-fade-scroll flex min-w-0 flex-1 scroll-px-24 items-stretch gap-2 overflow-x-auto py-3 pr-3 pl-2"
      >
        {children}
      </div>
    </div>
  );
}

export interface StripFilter<T extends string> {
  value: T;
  label: string;
}

export function StripMenu<T extends string>({
  active,
  noun,
  filter,
  filters,
  onFilter,
  stacked,
  onStacked,
  onSelect,
  onOpenLibrary,
  onOpenArchive,
}: {
  active: boolean;
  noun: "images" | "videos";
  filter: T;
  filters: readonly StripFilter<T>[];
  onFilter: (filter: T) => void;
  stacked?: boolean;
  onStacked?: (on: boolean) => void;
  onSelect: () => void;
  onOpenLibrary: () => void;
  onOpenArchive: () => void;
}) {
  const [open, setOpen] = useState(false);
  const byKeyboard = useRef(false);
  const shown = filter === filters[0].value ? null : filters.find((item) => item.value === filter)?.label;
  const label = shown ? `Options for ${noun}, showing ${shown.toLowerCase()}` : `Options for ${noun}`;
  return (
    <DropdownMenu open={active && open} onOpenChange={setOpen}>
      <ToolbarTip label={shown ?? "Filter and select"}>
        <DropdownMenuTrigger asChild={true}>
          <button
            type="button"
            aria-label={label}
            data-active={shown !== null}
            onPointerDown={() => {
              byKeyboard.current = false;
            }}
            onKeyDown={() => {
              byKeyboard.current = true;
            }}
            className={ROUND_BUTTON}
          >
            <HugeiconsIcon icon={FilterHorizontalIcon} strokeWidth={1.75} className="size-4.5" />
          </button>
        </DropdownMenuTrigger>
      </ToolbarTip>
      <DropdownMenuContent
        align="start"
        side="top"
        onCloseAutoFocus={(event) => !byKeyboard.current && event.preventDefault()}
        className="unsloth-plus-menu sidebar-row-menu w-52"
      >
        <DropdownMenuItem onClick={onSelect}>
          <HugeiconsIcon icon={CheckListIcon} strokeWidth={1.75} className="size-icon" />
          Select {noun}
        </DropdownMenuItem>
        <DropdownMenuSeparator />
        <DropdownMenuRadioGroup value={filter} onValueChange={(value) => onFilter(value as T)}>
          {filters.map((item) => (
            <DropdownMenuRadioItem key={item.value} value={item.value}>
              {item.label}
            </DropdownMenuRadioItem>
          ))}
        </DropdownMenuRadioGroup>
        {onStacked && (
          <>
            <DropdownMenuSeparator />
            <DropdownMenuCheckboxItem
              checked={stacked}
              disabled={shown !== null}
              onCheckedChange={(on) => onStacked(on === true)}
            >
              Group edits
            </DropdownMenuCheckboxItem>
          </>
        )}
        <DropdownMenuSeparator />
        <DropdownMenuItem onClick={onOpenLibrary}>
          <HugeiconsIcon icon={LibrariesIcon} strokeWidth={1.75} className="size-icon" />
          Open in Library
        </DropdownMenuItem>
        <DropdownMenuItem onClick={onOpenArchive}>
          <HugeiconsIcon icon={ArchiveIcon} strokeWidth={1.75} className="size-icon" />
          Archived {noun}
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
