// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import {
  AiEditingIcon,
  FileEmpty02Icon,
  FilterMailIcon,
  FlimSlateIcon,
  GridViewIcon,
  ImageIcon,
  LeftToRightListBulletIcon,
  Note01Icon,
  Pdf01Icon,
  Presentation01Icon,
  Search01Icon,
  Upload01Icon,
  MusicNoteSquare02Icon,
} from "@hugeicons/core-free-icons";
import { FolderClosedIcon } from "@/lib/folder-icons";
import { type TranslationKey, useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { AiSpeechIcon, Settings01Icon, SheetIcon, TestTubeOutlineIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { SortIcon } from "@/lib/sort-icon";
import type { ReactNode } from "react";
import type { LibrarySource } from "../api";
import type { LibraryAudioWorkflow } from "../audio-items";
import type { LibraryTypeFilter } from "../file-kind";
import { EMPTY_FILTERS, type LibraryFilters, filtersActive } from "../filters";
import { type LibrarySortKey, type LibraryView, useLibrarySettingsStore } from "../settings-store";
import { Tick02Icon } from "@/lib/tick-icon";

const ICON = "size-icon";
export const ROUND_BUTTON =
  "flex size-9 shrink-0 items-center justify-center rounded-full text-foreground outline-none transition-colors hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring data-[active=true]:bg-white data-[active=true]:shadow-[0_2px_8px_-2px_rgba(0,0,0,0.16)] dark:data-[active=true]:bg-card dark:data-[active=true]:shadow-none data-open:bg-muted";

export const TITLE_ROW_ACTIONS =
  "flex shrink-0 items-center gap-2 max-md:absolute max-md:right-0 max-md:-top-12 max-md:flex-row-reverse max-md:gap-1";

export function ToolbarTip({ label, children }: { label: string; children: ReactNode }) {
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>{children}</TooltipTrigger>
      <TooltipContent>{label}</TooltipContent>
    </Tooltip>
  );
}

interface MenuOption<T extends string> {
  value: T;
  label: TranslationKey;
  icon: IconSvgElement;
}

const SOURCE_OPTIONS: MenuOption<LibrarySource>[] = [
  { value: "uploaded", label: "library.toolbar.uploaded", icon: Upload01Icon },
  { value: "generated", label: "library.toolbar.generated", icon: AiEditingIcon },
];

const TYPE_OPTIONS: MenuOption<LibraryTypeFilter>[] = [
  { value: "images", label: "library.tabs.images", icon: ImageIcon },
  { value: "videos", label: "library.tabs.videos", icon: FlimSlateIcon },
  { value: "audio", label: "library.tabs.audio", icon: AiSpeechIcon },
  { value: "documents", label: "library.toolbar.documents", icon: FileEmpty02Icon },
  { value: "spreadsheets", label: "library.toolbar.spreadsheets", icon: SheetIcon },
  { value: "presentations", label: "library.toolbar.presentations", icon: Presentation01Icon },
  { value: "pdfs", label: "library.toolbar.pdfs", icon: Pdf01Icon },
];

export const VIEW_OPTIONS = [
  { value: "grid", label: "library.toolbar.gridView", tip: "library.toolbar.grid", icon: GridViewIcon },
  { value: "list", label: "library.toolbar.listView", tip: "library.toolbar.list", icon: LeftToRightListBulletIcon },
] satisfies (MenuOption<LibraryView> & { tip: TranslationKey })[];

export type LibrarySortChoice = "default" | LibrarySortKey;

export interface LibrarySortMenuProps {
  value: LibrarySortChoice;
  onChange: (next: LibrarySortChoice) => void;
  activity?: boolean;
  showSize?: boolean;
  desc?: boolean;
  onDirectionChange?: (desc: boolean) => void;
}

const SORT_OPTIONS: { value: LibrarySortChoice; label: TranslationKey }[] = [
  { value: "default", label: "library.toolbar.sortDefault" },
  { value: "name", label: "library.toolbar.sortName" },
  { value: "modified", label: "library.toolbar.sortModified" },
  { value: "size", label: "library.toolbar.sortSize" },
];

function toggled<T>(set: Set<T>, value: T): Set<T> {
  const next = new Set(set);
  if (next.has(value)) next.delete(value);
  else next.add(value);
  return next;
}

function FilterMenu({
  filters,
  onChange,
  showTypes,
  workflows,
}: {
  filters: LibraryFilters;
  onChange: (next: LibraryFilters) => void;
  showTypes: boolean;
  workflows: readonly LibraryAudioWorkflow[];
}) {
  const t = useT();
  const plainArt = useLibrarySettingsStore((state) => state.plainAudioArt);
  const option = (
    { value, icon }: { value: string; icon: IconSvgElement },
    label: string,
    checked: boolean,
    toggle: () => void,
  ) => (
    <DropdownMenuItem
      key={value}
      onSelect={(event) => {
        event.preventDefault();
        toggle();
      }}
    >
      <HugeiconsIcon icon={icon} strokeWidth={1.75} className={ICON} />
      <span className="flex-1">{label}</span>
      {/* Always rendered so the menu width does not change when ticked. */}
      <HugeiconsIcon
        icon={Tick02Icon}
        strokeWidth={2}
        className={cn("ml-2 size-4", !checked && "invisible")}
      />
    </DropdownMenuItem>
  );

  return (
    <DropdownMenu>
      <ToolbarTip label={t("library.toolbar.filter")}>
        <DropdownMenuTrigger asChild>
          <button
            type="button"
            aria-label={t("library.toolbar.filter")}
            data-active={filtersActive(filters)}
            className={ROUND_BUTTON}
          >
            <HugeiconsIcon icon={FilterMailIcon} strokeWidth={1.75} className="size-5 -translate-y-[0.5px]" />
          </button>
        </DropdownMenuTrigger>
      </ToolbarTip>
      <DropdownMenuContent align="end" sideOffset={4} className="library-menu w-max min-w-36">
        <DropdownMenuCheckboxItem
          checked={filters.unfiledOnly}
          onCheckedChange={(checked) => onChange({ ...filters, unfiledOnly: checked === true })}
          onSelect={(event) => event.preventDefault()}
        >
          <HugeiconsIcon icon={FolderClosedIcon} strokeWidth={1.75} className={ICON} />
          {t("library.toolbar.unfiledOnly")}
        </DropdownMenuCheckboxItem>
        <DropdownMenuCheckboxItem
          checked={plainArt}
          onCheckedChange={(checked) => useLibrarySettingsStore.getState().set({ plainAudioArt: checked === true })}
          onSelect={(event) => event.preventDefault()}
        >
          <HugeiconsIcon icon={MusicNoteSquare02Icon} strokeWidth={1.75} className={ICON} />
          {t("library.toolbar.simpleAudioIcons")}
        </DropdownMenuCheckboxItem>
        <DropdownMenuSeparator className="mx-3" />
        {showTypes && (
          <>
            <DropdownMenuLabel className="px-3 pb-1 pt-2 text-muted-foreground font-normal">
              {t("library.toolbar.fileType")}
            </DropdownMenuLabel>
            {TYPE_OPTIONS.map((entry) =>
              option(entry, t(entry.label), filters.types.has(entry.value), () =>
                onChange({ ...filters, types: toggled(filters.types, entry.value) }),
              ),
            )}
            <DropdownMenuSeparator className="mx-3" />
          </>
        )}
        {workflows.length > 0 && (
          <>
            <DropdownMenuLabel className="px-3 pb-1 pt-2 text-muted-foreground font-normal">
              {t("library.toolbar.workflow")}
            </DropdownMenuLabel>
            {workflows.map((workflow) =>
              option(
                { value: workflow.id, icon: workflow.icon },
                workflow.label,
                filters.workflows.has(workflow.id),
                () => onChange({ ...filters, workflows: toggled(filters.workflows, workflow.id) }),
              ),
            )}
            <DropdownMenuSeparator className="mx-3" />
          </>
        )}
        <DropdownMenuLabel className="px-3 pb-1 pt-2 text-muted-foreground font-normal">
          {t("library.toolbar.source")}
        </DropdownMenuLabel>
        {SOURCE_OPTIONS.map((entry) =>
          option(entry, t(entry.label), filters.sources.has(entry.value), () =>
            onChange({ ...filters, sources: toggled(filters.sources, entry.value) }),
          ),
        )}
        {filtersActive(filters) && (
          <>
            <DropdownMenuSeparator className="mx-3" />
            <DropdownMenuItem onSelect={() => onChange(EMPTY_FILTERS)}>
              <span className="pl-[calc(26px*var(--ui-space-scale,1))] text-muted-foreground">
                {t("library.toolbar.clearFilters")}
              </span>
            </DropdownMenuItem>
          </>
        )}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

export function SortRadio({
  label,
  checked,
  onSelect,
}: {
  label: string;
  checked: boolean;
  onSelect: () => void;
}) {
  return (
    <DropdownMenuItem role="menuitemradio" aria-checked={checked} onSelect={onSelect}>
      <span className="flex-1">{label}</span>
      <span
        aria-hidden="true"
        className={cn(
          "ml-2 flex size-3.5 shrink-0 items-center justify-center rounded-full border-[1.5px]",
          checked ? "border-foreground bg-foreground" : "border-muted-foreground/60",
        )}
      >
        {checked && <span className="size-1.25 rounded-full bg-background" />}
      </span>
    </DropdownMenuItem>
  );
}

function SortMenu({
  value,
  onChange,
  activity = false,
  showSize = true,
  desc = true,
  onDirectionChange,
}: LibrarySortMenuProps) {
  const t = useT();
  const options = SORT_OPTIONS.filter((option) => showSize || option.value !== "size").map(
    (option) =>
      activity && option.value === "modified"
        ? { ...option, label: "library.list.lastActivity" as TranslationKey }
        : option,
  );
  const current = options.find((option) => option.value === value);
  return (
    <DropdownMenu>
      <ToolbarTip label={t("library.toolbar.sort")}>
        <DropdownMenuTrigger asChild>
          <button
            type="button"
            className="flex h-9 shrink-0 items-center gap-1.5 rounded-full px-3 max-md:w-9 max-md:justify-center max-md:px-0 text-ui-14 text-muted-foreground outline-none transition-colors hover:bg-muted hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring data-open:bg-muted data-open:text-foreground dark:text-foreground/70"
          >
            <HugeiconsIcon icon={SortIcon} strokeWidth={1.75} className="size-[calc(16px*var(--ui-space-scale,1))]" />
            <span className="max-md:sr-only">
              {value === "default" || !current ? t("library.toolbar.sort") : t(current.label)}
            </span>
          </button>
        </DropdownMenuTrigger>
      </ToolbarTip>
      <DropdownMenuContent align="start" sideOffset={4} className="library-menu w-max min-w-36">
        {options.map(({ value: option, label }) => (
          <SortRadio
            key={option}
            label={t(label)}
            checked={option === value}
            onSelect={() => onChange(option)}
          />
        ))}
        {value === "modified" && onDirectionChange && (
          <>
            <DropdownMenuSeparator className="mx-3" />
            <SortRadio
              label={t("library.toolbar.sortAscending")}
              checked={!desc}
              onSelect={() => onDirectionChange(false)}
            />
            <SortRadio
              label={t("library.toolbar.sortDescending")}
              checked={desc}
              onSelect={() => onDirectionChange(true)}
            />
          </>
        )}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

export type NewAction =
  | "note"
  | "image"
  | "video"
  | "audio"
  | "model"
  | "folder"
  | "upload";

const NEW_OPTIONS: MenuOption<NewAction>[] = [
  { value: "note", label: "library.create.note", icon: Note01Icon },
  { value: "image", label: "library.create.image", icon: ImageIcon },
  { value: "video", label: "library.create.video", icon: FlimSlateIcon },
  { value: "audio", label: "library.create.audio", icon: AiSpeechIcon },
  { value: "model", label: "library.create.model", icon: TestTubeOutlineIcon },
  { value: "folder", label: "library.create.folder", icon: FolderClosedIcon },
];

function NewMenu({ onSelect }: { onSelect: (action: NewAction) => void }) {
  const t = useT();
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <button
          type="button"
          className="flex shrink-0 items-center gap-1.5 rounded-full bg-action pl-[calc(15px*var(--ui-space-scale,1))] pr-[calc(14px*var(--ui-space-scale,1))] py-2 font-medium text-ui-14 text-background [&_svg]:-my-2 outline-none transition-opacity hover:opacity-90 focus-visible:ring-2 focus-visible:ring-ring"
        >
          {t("common.new")}
          <HugeiconsIcon icon={ChevronDownStandardIcon} strokeWidth={2} className="size-4" />
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="library-menu w-44">
        {NEW_OPTIONS.map(({ value, label, icon }) => (
          <DropdownMenuItem key={value} onSelect={() => onSelect(value)}>
            <HugeiconsIcon icon={icon} strokeWidth={1.75} className={ICON} />
            {t(label)}
          </DropdownMenuItem>
        ))}
        <DropdownMenuSeparator className="mx-3" />
        <DropdownMenuItem onSelect={() => onSelect("upload")}>
          <HugeiconsIcon icon={Upload01Icon} strokeWidth={1.75} className={ICON} />
          {t("library.empty.uploadFiles")}
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

export function LibraryToolbar({
  filters,
  onFiltersChange,
  filterMode,
  workflows = [],
  view,
  onViewChange,
  sort,
  search,
  onSearchChange,
  searchPlaceholder,
  onNew,
  onSettings,
}: {
  filters: LibraryFilters;
  onFiltersChange: (next: LibraryFilters) => void;
  filterMode: "none" | "source" | "all";
  workflows?: readonly LibraryAudioWorkflow[];
  view: LibraryView;
  onViewChange: (view: LibraryView) => void;
  sort?: LibrarySortMenuProps;
  search: string;
  onSearchChange: (value: string) => void;
  searchPlaceholder: string;
  onNew: (action: NewAction) => void;
  onSettings: () => void;
}) {
  const t = useT();
  return (
      <div className="flex min-w-0 items-center gap-2 max-md:w-full max-md:gap-1">
        {filterMode !== "none" && (
          <FilterMenu
            filters={filters}
            onChange={onFiltersChange}
            showTypes={filterMode === "all"}
            workflows={workflows}
          />
        )}
        {sort && <SortMenu {...sort} />}
        {VIEW_OPTIONS.map(({ value, label, tip, icon }) => (
          <ToolbarTip key={value} label={t(tip)}>
            <button
              type="button"
              aria-label={t(label)}
              data-active={view === value}
              aria-pressed={view === value}
              onClick={() => onViewChange(value)}
              className={ROUND_BUTTON}
            >
              <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-5" />
            </button>
          </ToolbarTip>
        ))}
        <label className="relative ml-2 flex h-9 w-[clamp(10rem,calc(100cqw-30rem),min(15rem,24vw))] min-w-40 max-md:order-first max-md:mr-1 max-md:ml-0 max-md:w-0 max-md:min-w-0 max-md:flex-1 items-center rounded-full border border-border px-4 max-md:px-3 focus-within:border-ring dark:border-transparent dark:bg-card dark:focus-within:border-ring">
          <HugeiconsIcon
            icon={Search01Icon}
            strokeWidth={1.75}
            className="size-[calc(18px*var(--ui-space-scale,1))] shrink-0 text-muted-foreground dark:text-foreground/70"
          />
          <input
            type="search"
            value={search}
            onChange={(event) => onSearchChange(event.target.value)}
            placeholder={searchPlaceholder}
            className="ml-2.5 min-w-0 flex-1 bg-transparent text-ui-14 outline-none placeholder:text-muted-foreground dark:placeholder:text-foreground/55 [&::-webkit-search-cancel-button]:hidden"
          />
        </label>
        <div className={TITLE_ROW_ACTIONS}>
        <NewMenu onSelect={onNew} />
        <ToolbarTip label={t("library.toolbar.settings")}>
          <button
            type="button"
            aria-label={t("library.toolbar.settings")}
            onClick={onSettings}
            className={cn(ROUND_BUTTON, "text-muted-foreground hover:text-foreground dark:text-foreground")}
          >
            <HugeiconsIcon icon={Settings01Icon} strokeWidth={1.75} className="size-5" />
          </button>
        </ToolbarTip>
        </div>
      </div>
  );
}
