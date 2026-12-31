// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { itemTitle } from "@/features/audio/records/use-record";
import { ItemWave } from "@/features/audio/simple/item-wave";
import { useTimeFormat } from "@/lib/time-format";
import { Checkbox } from "@/components/ui/checkbox";
import { type TranslationKey, useLocale, useT } from "@/i18n";
import { useBuilt } from "@/lib/build-later";
import { cn } from "@/lib/utils";
import { FolderClosedIcon } from "@/lib/folder-icons";
import { StarPointedIcon } from "@/lib/hugeicons-derived";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, memo, useCallback, useLayoutEffect, useMemo, useRef } from "react";
import type { LibraryFolder, LibraryItem } from "../api";
import { audioSummary } from "../audio-items";
import { fileKind, modelLabelKey } from "../file-kind";
import { streamsPreview } from "../file-name";
import { currentDay, formatActivityTime, formatCardTime, formatItemCount, formatSize } from "../format";
import type { LibrarySortKey, LibrarySortState } from "../settings-store";
import { ArrowDownIcon, ArrowUpIcon } from "lucide-react";
import { type LibraryTarget, useLibraryActions } from "../actions-context";
import { LibraryActionsMenu } from "./library-actions";
import { ItemTile } from "./library-cards";

function targetKey(target: LibraryTarget): string {
  return target.kind === "item" ? `item:${target.item.id}` : `folder:${target.folder.id}`;
}

const ROW_INSET = "pl-4 pr-6";
export const LIST_ROW_GAP = "gap-1";

const CELL = "hidden text-ui-13 text-muted-foreground sm:block";
const ACTIVITY_COLUMN = "w-48 shrink-0";
const MODIFIED_COLUMN = "w-40 shrink-0";
const SIZE_COLUMN = "w-28 shrink-0";
const ACTIVITY_COLUMNS: [LibrarySortKey, TranslationKey, string][] = [
  ["modified", "library.list.lastActivity", ACTIVITY_COLUMN],
];
export const FILE_LIST_COLUMNS = { cell: CELL, modified: MODIFIED_COLUMN, size: SIZE_COLUMN };
const COLUMNS: [LibrarySortKey, TranslationKey, string][] = [
  ["modified", "library.list.modifiedColumn", MODIFIED_COLUMN],
  ["size", "library.preview.size", SIZE_COLUMN],
];

function SortHeader({
  column,
  label,
  sort,
  onSortChange,
  className,
}: {
  column: LibrarySortKey;
  label: string;
  sort: LibrarySortState;
  onSortChange: (key: LibrarySortKey) => void;
  className?: string;
}) {
  const active = sort.key === column;
  const Arrow = sort.desc ? ArrowDownIcon : ArrowUpIcon;
  return (
    <button
      type="button"
      onClick={() => onSortChange(column)}
      aria-sort={active ? (sort.desc ? "descending" : "ascending") : undefined}
      className={cn(
        "flex items-center gap-1 text-left transition-colors hover:text-foreground",
        active && "text-foreground",
        className,
      )}
    >
      {label}
      {active && <Arrow className="size-3.5" strokeWidth={2} />}
    </button>
  );
}

function GutterCheckbox({
  checked,
  visible,
  group,
  onToggle,
  label,
}: {
  checked: boolean;
  visible: boolean;
  group: "row" | "head";
  /** `range` is a shift click. */
  onToggle: (range: boolean) => void;
  label: string;
}) {
  return (
    <div className="absolute right-full top-1/2 mr-3 flex -translate-y-1/2">
      <Checkbox
        checked={checked}
        // onClick to read shift.
        onClick={(event) => {
          event.preventDefault();
          onToggle(event.shiftKey);
        }}
        aria-label={label}
        className={cn(
          "rounded-full border-neutral-300 opacity-0 transition-opacity focus-visible:opacity-100 dark:border-input",
          group === "row"
            ? "group-hover/library-row:opacity-100"
            : "group-hover/library-head:opacity-100",
          visible && "opacity-100",
        )}
      />
    </div>
  );
}

function Row({
  target,
  selected,
  selecting,
  onToggle,
  onOpen,
  tile,
  name,
  modified,
  size,
  activity,
}: {
  target: LibraryTarget;
  selected: boolean;
  selecting: boolean;
  onToggle: (range: boolean) => void;
  onOpen: () => void;
  tile: ReactNode;
  name: ReactNode;
  modified: number;
  size?: number | null;
  activity: string | null;
}) {
  const t = useT();
  const locale = useLocale();
  useTimeFormat();
  return (
    <div
      className={cn(
        "group/library-row relative flex items-center gap-4 rounded-md transition-colors hover:bg-muted dark:hover:bg-muted/60",
        ROW_INSET,
        selected && "bg-muted dark:bg-muted/60",
      )}
    >
      <GutterCheckbox
        checked={selected}
        visible={selecting}
        group="row"
        onToggle={onToggle}
        label={t("library.selectItem", {
          name: target.kind === "item" ? target.item.name : target.folder.name,
        })}
      />
      {/* While selecting, a click selects, as a card's does. */}
      <button
        type="button"
        aria-pressed={selecting ? selected : undefined}
        onClick={(event) => (selecting ? onToggle(event.shiftKey) : onOpen())}
        className="flex min-w-0 flex-1 items-center gap-4 rounded-md py-2 text-left outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        {tile}
        <span className="flex min-w-0 flex-1 items-center gap-2 text-ui-14 text-foreground">{name}</span>
        {activity !== null ? (
          <span className={cn(ACTIVITY_COLUMN, CELL, "ml-auto")}>{activity}</span>
        ) : (
          <>
            <span className={cn(MODIFIED_COLUMN, CELL, "ml-auto")}>{formatCardTime(modified, locale)}</span>
            <span className={cn(SIZE_COLUMN, CELL)}>{formatSize(size ?? null, locale, t)}</span>
          </>
        )}
      </button>
      <LibraryActionsMenu target={target} variant="row" />
    </div>
  );
}

interface ItemRowProps {
  item: LibraryItem;
  selected: boolean;
  selecting: boolean;
  onToggle: (key: string, range: boolean) => void;
  activity: string | null;
  favoriteMarks: boolean;
}

const ItemRow = memo(function ItemRow({
  order,
  ...row
}: ItemRowProps & { order: number; /** A row drawn yesterday is dated again. */ day: string }) {
  const placeholder = useRef<HTMLDivElement>(null);
  if (useBuilt(placeholder, order) === "built") return <BuiltItemRow {...row} />;
  return (
    <div ref={placeholder} className="py-2">
      <div className="size-9" />
    </div>
  );
});

const BuiltItemRow = memo(function BuiltItemRow({
  item,
  selected,
  selecting,
  onToggle,
  activity,
  favoriteMarks,
}: ItemRowProps & { day: string }) {
  const t = useT();
  const actions = useLibraryActions();
  const target = useMemo<LibraryTarget>(() => ({ kind: "item", item }), [item]);
  const summary = audioSummary(item);
  const onPhone = item.audio?.workflow === "separate" ? summary.length - 1 : 0;
  return (
    <Row
      target={target}
      selected={selected}
      selecting={selecting}
      onToggle={(range) => onToggle(`item:${item.id}`, range)}
      onOpen={() => actions.openItem(item)}
      tile={<ItemTile item={item} />}
      name={
        <>
          <span className="truncate">{itemTitle(item)}</span>
          {item.unfinished && (
            <span className="shrink-0 text-muted-foreground text-sm" title={t("imageEdit.unfinishedHint")}>
              {t("imageEdit.unfinished")}
            </span>
          )}
          {item.model && (
            <span className="shrink-0 text-muted-foreground text-sm">
              {t(modelLabelKey(item)!)}
            </span>
          )}
          {item.audio && (
            <span className="shrink-0 text-muted-foreground text-sm tabular-nums">
              {summary.map((part, i) => (
                <span key={part} className={cn(i !== onPhone && "max-sm:hidden")}>
                  {i > 0 && <span className="max-sm:hidden"> · </span>}
                  {part}
                </span>
              ))}
            </span>
          )}
          {favoriteMarks && item.favorite && (
            <HugeiconsIcon
              icon={StarPointedIcon}
              aria-label={t("library.list.favorite")}
              strokeWidth={1.75}
              className="size-3.5 shrink-0 text-muted-foreground [&_path]:fill-current"
            />
          )}
          {fileKind(item) === "audio" && streamsPreview(item.id, "audio") && (
            <ItemWave item={item} height={22} className="ml-auto w-44 shrink-0 pl-4 max-lg:w-32 max-sm:w-20 max-sm:pl-1" />
          )}
        </>
      }
      modified={item.updatedAt}
      size={item.sizeBytes}
      activity={activity}
    />
  );
});

export function LibraryList({
  folders,
  items,
  counts,
  selection,
  onSelectionChange,
  onToggle,
  sort,
  onSortChange,
  activity,
  leading,
  favoriteMarks = true,
}: {
  folders: LibraryFolder[];
  items: LibraryItem[];
  counts: Map<string, number>;
  selection: Set<string>;
  onSelectionChange: (next: Set<string>) => void;
  /** Select or deselect one row; `range` (a shift click) takes every row since the last click. */
  onToggle: (key: string, range: boolean) => void;
  sort: LibrarySortState;
  onSortChange: (key: LibrarySortKey) => void;
  activity: boolean;
  leading?: ReactNode;
  favoriteMarks?: boolean;
}) {
  const t = useT();
  const locale = useLocale();
  useTimeFormat();
  const actions = useLibraryActions();
  const latestToggle = useRef(onToggle);
  useLayoutEffect(() => {
    latestToggle.current = onToggle;
  }, [onToggle]);
  const toggleRow = useCallback((key: string, range: boolean) => latestToggle.current(key, range), []);
  const lastUsed = (modified: number, opened?: number | null) =>
    !activity
      ? null
      : (opened ?? 0) > modified
        ? t("library.list.opened", { time: formatActivityTime(opened!, locale, t) })
        : t("library.list.modified", { time: formatActivityTime(modified, locale, t) });
  const targets: LibraryTarget[] = [
    ...folders.map((folder) => ({ kind: "folder" as const, folder })),
    ...items.map((item) => ({ kind: "item" as const, item })),
  ];
  const allSelected = targets.length > 0 && targets.every((t) => selection.has(targetKey(t)));
  const selecting = selection.size > 0;
  const day = currentDay();

  return (
    <div>
      <div className="pb-2">
        <div
          className={cn(
            "group/library-head relative flex items-center gap-4 text-ui-13 text-muted-foreground",
            ROW_INSET,
          )}
        >
          <GutterCheckbox
            checked={allSelected}
            visible={selecting}
            group="head"
            onToggle={() =>
              onSelectionChange(allSelected ? new Set() : new Set(targets.map(targetKey)))
            }
            label={t("library.list.selectAll")}
          />
          <span className="flex-1">
            <SortHeader column="name" label={t("library.list.name")} sort={sort} onSortChange={onSortChange} />
          </span>
          {(activity ? ACTIVITY_COLUMNS : COLUMNS).map(([column, label, width]) => (
            <SortHeader
              key={column}
              column={column}
              label={t(label)}
              sort={sort}
              onSortChange={onSortChange}
              className={cn(width, "hidden sm:flex")}
            />
          ))}
          <span className="w-8 shrink-0" />
        </div>
      </div>
      <div className={cn("mt-1 flex flex-col", LIST_ROW_GAP)}>
        {leading}
        {folders.map((folder) => (
          <Row
            key={folder.id}
            target={{ kind: "folder", folder }}
            selected={selection.has(`folder:${folder.id}`)}
            selecting={selecting}
            onToggle={(range) => onToggle(`folder:${folder.id}`, range)}
            onOpen={() => actions.openFolder(folder.id)}
            tile={
              <div className="flex size-9 shrink-0 items-center justify-center rounded-md border border-border/60">
                <HugeiconsIcon icon={FolderClosedIcon} strokeWidth={1.5} className="size-5" />
              </div>
            }
            name={
              <>
                <span className="truncate">{folder.name}</span>
                <span className="shrink-0 text-muted-foreground text-sm">
                  {formatItemCount(counts.get(folder.id) ?? 0, t)}
                </span>
              </>
            }
            modified={folder.updatedAt}
            activity={lastUsed(folder.updatedAt)}
          />
        ))}
        {items.map((item, index) => (
          <ItemRow
            key={item.id}
            item={item}
            selected={selection.has(`item:${item.id}`)}
            selecting={selecting}
            onToggle={toggleRow}
            activity={lastUsed(item.updatedAt, item.openedAt)}
            favoriteMarks={favoriteMarks}
            order={index}
            day={day}
          />
        ))}
      </div>
    </div>
  );
}
