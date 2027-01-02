// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ArrowExpand01Icon,
  AiMagicIcon,
  Cancel01Icon,
  CenterFocusIcon,
  Edit03Icon,
  FlimSlateIcon,
  GridViewIcon,
  ImageIcon,
  Layers01Icon,
  Search01Icon,
  SquareRoundCornerIcon,
  PanelLeftIcon,
  ApiIcon,
  Tag01Icon,
  ZapIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { ChevronLeftStandardIcon } from "@/lib/chevron-icons";
import { useNavigate } from "@tanstack/react-router";
import {
  type ReactNode,
  useEffect,
  useEffectEvent,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import { MenuIcon, StripMenu } from "@/components/gallery-strip-parts";
import { HEADER_ICON_BUTTON } from "@/components/media-page-link";
import { ASPECT_RATIOS } from "@/components/media-size-controls";
import { shouldUseNativeMacWindowTitlebar } from "@/components/tauri/window-titlebar";
import {
  DropdownMenuCheckboxItem,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
} from "@/components/ui/dropdown-menu";
import { Slider } from "@/components/ui/slider";
import { PanelResizeHandle } from "@/components/ui/panel-resize-handle";
import { useSidebar } from "@/components/ui/sidebar";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { usePlatformStore } from "@/config/env";
import { useLibraryFavoritesStore } from "@/features/library/favorites-store";
import { useLibraryStore } from "@/features/library/store";
import { useSettingsDialogStore } from "@/features/settings";
import {
  MEDIA_RAIL_ROOT_ATTR,
  MEDIA_RAIL_WIDTH_MIN,
  type MediaRailKind,
  useMediaRailWidth,
} from "@/hooks/use-media-rail-width";
import { useFullInstallBringsVideo, usePyTorchCanBeAdded } from "@/hooks/use-full-install-upgrade";
import { useScrollFades } from "@/hooks/use-scroll-fades";
import { useUiSpaceScale } from "@/hooks/use-ui-space-scale";
import { useT } from "@/i18n";
import { openFullInstall } from "@/lib/full-install-prompt";
import { isTauri } from "@/lib/api-base";
import type { GalleryKind } from "@/lib/gallery-flags";
import {
  AiSpeechIcon,
  FilterHorizontalCircleIcon,
  StarPointedIcon,
} from "@/lib/hugeicons-derived";
import { toast } from "@/lib/toast";
import { watchComposerClearance } from "@/lib/toast-offset";
import { cn } from "@/lib/utils";

import { EVEN_LABELS } from "./composer";
import { carryFavorites,
  type SingleKind,
  TILE_HEIGHT,
  type ToolMenu,
  panelShown,
  useCreateView, useOnlyFavorites } from "./create-store";
import { type ToolList, useHardwareCheck } from "./create-tools";
import { useLoadedExampleMarks } from "./example-marks";
import { SortByMenu } from "./sort-by";
import { useWallStacks } from "./use-wall-stacks";
import {
  type WallMedia,
  type WallOrigin,
  hasFavorites,
  originOn,
} from "./wall-items";
import { isNewestFirst } from "./wall-sort";

const ORIGINS = [
  { value: "all", label: "All images", icon: ImageIcon },
  { value: "created", label: "Original images", icon: AiMagicIcon },
  { value: "edits", label: "Edited images", icon: Edit03Icon },
] as const;
const originName = (origin: WallOrigin) =>
  ORIGINS.find(({ value }) => value === origin)?.label;
const FAVORITES = [
  { value: "all", label: "All favorites", icon: StarPointedIcon },
  { value: "image", label: "Images", icon: ImageIcon },
  { value: "video", label: "Videos", icon: FlimSlateIcon },
  { value: "audio", label: "Audio", icon: AiSpeechIcon },
] as const;

export const COMPOSER_MODEL =
  "!h-9 min-w-0 max-w-80 shrink rounded-full !pl-3 !pr-2 @max-[30rem]/composer:!pl-2 @max-[30rem]/composer:!pr-1 text-foreground/85 hover:bg-wash-8 hover:text-foreground aria-expanded:bg-wash-8 @max-[36rem]/composer:[&_[data-eject-hit]]:!hidden [&_.text-ui-16]:!text-ui-13 [&_.text-xs]:!hidden @max-[30rem]/composer:[&_[data-quant]]:hidden [&>span:last-child:not([data-empty])]:hidden";
export const COMPOSER_MODEL_CHOOSE =
  "!h-9 max-w-56 shrink-0 rounded-full !bg-foreground !pl-3.5 !pr-3 transition-opacity hover:opacity-90 [&_.text-ui-16]:!text-ui-13 [&_.text-ui-16]:!text-background [&_svg]:!text-background";

const MEDIA: {
  value: MediaRailKind;
  label: string;
  all: string;
  to: "/images" | "/video" | "/audio";
}[] = [
  {
    value: "images",
    label: "Images",
    all: "images",
    to: "/images",
  },
  {
    value: "video",
    label: "Video",
    all: "videos",
    to: "/video",
  },
  {
    value: "audio",
    label: "Audio",
    all: "audio",
    to: "/audio",
  },
];
const SHELF: Record<MediaRailKind, GalleryKind> = {
  images: "images",
  video: "videos",
  audio: "audio",
};

const WALL: Record<MediaRailKind, WallMedia> = {
  images: "image",
  video: "video",
  audio: "audio",
};

const SWITCH_TAB =
  "flex h-[calc(36px*var(--ui-space-scale,1))] shrink-0 cursor-pointer items-center rounded-full px-4 text-ui-14 font-medium text-muted-foreground outline-none transition-colors hover:text-foreground focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring aria-[current=page]:bg-[color-mix(in_oklab,var(--foreground)_10%,var(--background))] aria-[current=page]:text-foreground @max-[44rem]/header:px-2.5 @max-[26rem]/header:px-1.5";

function MediaSwitch({
  kind,
  onAgain,
}: { kind: MediaRailKind; onAgain: () => void }) {
  const navigate = useNavigate();
  const items = useLibraryStore((s) => s.items);
  const starred = useLibraryFavoritesStore((s) => s.ids);
  const { marks } = useLoadedExampleMarks(true);
  const any = useMemo(
    () =>
      Object.values(marks).includes("starred") || hasFavorites(items, starred),
    [marks, items, starred],
  );
  const favorites = useCreateView((s) => s.favorites);
  const setFavorites = useCreateView((s) => s.setFavorites);
  useEffect(() => {
    if (favorites && !any) setFavorites(false);
  }, [favorites, any, setFavorites]);
  const current = favorites ? "favorites" : kind;
  const nav = useRef<HTMLElement>(null);
  useEffect(() => {
    const row = nav.current;
    if (!row) return;
    const show = () => {
      const tab = row.querySelector<HTMLElement>("[aria-current=page]");
      if (tab && row.scrollWidth > row.clientWidth)
        row.scrollLeft =
          tab.offsetLeft - row.offsetLeft + tab.offsetWidth - row.clientWidth;
    };
    show();
    const observer = new ResizeObserver(show);
    observer.observe(row);
    return () => observer.disconnect();
  }, [current, any]);
  const open = (value: MediaRailKind | "favorites") => {
    setFavorites(value === "favorites");
    const page = MEDIA.find((entry) => entry.value === value);
    if (!page || page.value === kind) onAgain();
    else void navigate({ to: page.to });
  };
  return (
    <nav
      ref={nav}
      aria-label="What to make"
      className="pointer-events-auto flex min-w-0 items-center gap-1.5 overflow-x-auto @max-[44rem]/header:gap-0 [scrollbar-width:none]!"
    >
      {any && (
        <>
          <button
            type="button"
            aria-label="Favorites"
            title="Favorites"
            aria-current={current === "favorites" ? "page" : undefined}
            onClick={() => open("favorites")}
            className={cn(
              SWITCH_TAB,
              "create-pop w-[calc(36px*var(--ui-space-scale,1))] justify-center !px-0",
            )}
          >
            <HugeiconsIcon
              icon={StarPointedIcon}
              strokeWidth={1.75}
              className={cn(
                "size-icon",
                current === "favorites" && "[&_path]:fill-current",
              )}
            />
          </button>
          <span
            aria-hidden={true}
            className="ml-1 h-4.5 w-px shrink-0 bg-border @max-[44rem]/header:mr-1 @max-[44rem]/header:ml-0 @max-[26rem]/header:mr-0"
          />
        </>
      )}
      {MEDIA.map(({ value, label }) => (
        <button
          key={value}
          type="button"
          aria-current={value === current ? "page" : undefined}
          onClick={() => open(value)}
          className={SWITCH_TAB}
        >
          {label}
        </button>
      ))}
    </nav>
  );
}

function TileSize() {
  const tileHeight = useCreateView((s) => s.tileHeight);
  const setTileHeight = useCreateView((s) => s.setTileHeight);
  return (
    <div
      onKeyDown={(event) =>
        event.key.startsWith("Arrow") && event.stopPropagation()
      }
      className="flex h-9 items-center gap-2.5 px-3.5 text-ui-13"
    >
      <HugeiconsIcon
        icon={GridViewIcon}
        strokeWidth={1.75}
        className="size-icon shrink-0"
      />
      Size
      <Slider
        aria-label="Picture size"
        min={TILE_HEIGHT.min}
        max={TILE_HEIGHT.max}
        value={[tileHeight]}
        onValueChange={([next]) => setTileHeight(next)}
        className="ml-1 min-w-0 flex-1 [--slider-thumb-size:calc(13px*var(--ui-space-scale,1))]"
      />
    </div>
  );
}

function WallFilter({ kind }: { kind: MediaRailKind }) {
  const starred = useCreateView((s) => s.starred);
  const origin = useCreateView((s) => originOn(WALL[kind], s.origin));
  const showNew = useCreateView((s) => s.showNew);
  const shown = [
    starred && "Favorites",
    origin !== "all" && originName(origin),
  ].filter(Boolean);
  if (shown.length === 0) return null;
  return (
    <button
      type="button"
      title="Show all results"
      onClick={showNew}
      className="create-pop flex h-[calc(34px*var(--ui-space-scale,1))] shrink-0 @max-[56rem]/header:hidden items-center gap-1.5 rounded-full bg-[color-mix(in_oklab,var(--foreground)_10%,var(--background))] pl-3.5 pr-3 text-ui-13 font-medium text-foreground outline-none transition-colors hover:bg-[color-mix(in_oklab,var(--foreground)_16%,var(--background))] focus-visible:ring-2 focus-visible:ring-ring"
    >
      {shown.join(", ")}
      <HugeiconsIcon
        icon={Cancel01Icon}
        strokeWidth={2}
        className="size-3 text-muted-foreground"
      />
    </button>
  );
}

const HEADER_CIRCLE =
  "grid size-[calc(34px*var(--ui-space-scale,1))] shrink-0 cursor-pointer place-items-center rounded-full text-muted-foreground outline-none transition-colors hover:bg-[color-mix(in_oklab,var(--foreground)_10%,var(--background))] hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring aria-expanded:bg-[color-mix(in_oklab,var(--foreground)_10%,var(--background))] aria-expanded:text-foreground data-on:text-foreground";

const ONE: Record<SingleKind, string> = {
  image: "Focus on one image",
  video: "Focus on one video",
};

const TOOL_MENU_SHOWN = "not (pointer: coarse), (max-height: 30rem)";

const TOOL_MENUS: { value: ToolMenu; label: string }[] = [
  { value: "hover", label: "Expand on hover" },
  { value: "open", label: "Always expanded" },
  { value: "closed", label: "Always collapsed" },
];

export function ToolMenuChoice({
  menuKey = "toolMenu",
}: { menuKey?: "toolMenu" | "audioToolMenu" }) {
  const { isMobile } = useSidebar();
  const toolMenu = useCreateView((s) => s[menuKey]);
  if (isMobile || !matchMedia(TOOL_MENU_SHOWN).matches) return null;
  return (
    <DropdownMenuSub>
      <DropdownMenuSubTrigger>
        <MenuIcon icon={PanelLeftIcon} />
        Side menu
      </DropdownMenuSubTrigger>
      <DropdownMenuSubContent className="unsloth-plus-menu sidebar-row-menu create-menu create-pill-menu w-52">
        <DropdownMenuRadioGroup
          value={toolMenu}
          onValueChange={(value) =>
            useCreateView.setState({ [menuKey]: value as ToolMenu })
          }
        >
          {TOOL_MENUS.map(({ value, label }) => (
            <DropdownMenuRadioItem key={value} value={value}>
              {label}
            </DropdownMenuRadioItem>
          ))}
        </DropdownMenuRadioGroup>
      </DropdownMenuSubContent>
    </DropdownMenuSub>
  );
}

function WallMenu({ kind }: { kind: MediaRailKind }) {
  const {
    origin: asked,
    setOrigin,
    stacked,
    setStacked,
    showMetadata,
    setShowMetadata,
    fullWidth,
    setFullWidth,
    rounded,
    setRounded,
    favorites: tab,
    favoriteKind,
    setFavorites,
    setFavoriteKind,
    sorts,
    single,
    setSingle,
    singleShown,
  } = useCreateView();
  const { isMobile } = useSidebar();
  const navigate = useNavigate();
  const mixed = useOnlyFavorites();
  const showFavorites = (value: WallMedia | "all") => {
    if (value === "all") return setFavorites(true);
    const to = MEDIA.find((entry) => WALL[entry.value] === value);
    if (!to || to.value === kind) return setFavoriteKind(value);
    carryFavorites();
    void navigate({ to: to.to }).then(() => setFavoriteKind(value));
  };
  const origin = originOn(WALL[kind], asked);
  const shelf = SHELF[kind];
  const page = MEDIA.find(({ value }) => value === kind);
  const wall = WALL[kind];
  const one = !mixed && wall !== "audio" && singleShown[wall];
  const kinds = tab
    ? {
        noun: "favorites",
        filter: favoriteKind ?? "all",
        filters: FAVORITES,
        onFilter: showFavorites,
      }
    : {
        noun: page?.all ?? "media",
        filter: origin,
        filters: kind === "images" ? ORIGINS : [],
        onFilter: setOrigin,
      };
  return (
    <StripMenu<string>
      active={true}
      narrowed={
        kinds.filter !== "all" || !isNewestFirst(sorts[WALL[kind]])
      }
      sort={<SortByMenu kind={WALL[kind]} />}
      shelf={shelf}
      noun={kinds.noun}
      filter={kinds.filter}
      filters={kinds.filters}
      flat={tab}
      onFilter={kinds.onFilter as (value: string) => void}
      toggles={[
        ...(!tab && kind === "images"
          ? [
              {
                label: "Group edits",
                icon: Layers01Icon,
                checked: stacked,
                onChange: setStacked,
              },
            ]
          : []),
        {
          label: "Show metadata",
          icon: Tag01Icon,
          checked: showMetadata,
          onChange: setShowMetadata,
        },
      ]}
      onOpenArchive={
        tab
          ? undefined
          : () => useSettingsDialogStore.getState().openArchivedMedia(shelf)
      }
      buttonClassName={HEADER_CIRCLE}
    >
      {!one && (mixed || wall !== "audio") && <TileSize />}
      {!mixed && wall !== "audio" && (
        <DropdownMenuCheckboxItem
          checked={single[wall]}
          onCheckedChange={(on) => setSingle(wall, on === true)}
        >
          <MenuIcon icon={CenterFocusIcon} />
          {ONE[wall]}
        </DropdownMenuCheckboxItem>
      )}
      {!(one || mixed) && kind !== "audio" && !isMobile && matchMedia(TOOL_MENU_SHOWN).matches && (
        <DropdownMenuCheckboxItem
          checked={fullWidth}
          onCheckedChange={(on) => setFullWidth(on === true)}
        >
          <MenuIcon icon={ArrowExpand01Icon} />
          Full width
        </DropdownMenuCheckboxItem>
      )}
      {!one && wall === "image" && (
        <DropdownMenuCheckboxItem
          checked={rounded}
          onCheckedChange={(on) => setRounded(on === true)}
        >
          <MenuIcon icon={SquareRoundCornerIcon} />
          Rounded corners
        </DropdownMenuCheckboxItem>
      )}
      {!mixed && <ToolMenuChoice />}
    </StripMenu>
  );
}

function SettingsButton() {
  const open = useCreateView(panelShown);
  const setOpen = useCreateView((s) => s.setPanelOpen);
  const label = open ? "Hide settings" : "Show settings";
  return (
    <Tooltip key={label}>
      <TooltipTrigger asChild={true}>
        <button
          type="button"
          aria-label={label}
          data-on={open || undefined}
          data-settings-button=""
          onClick={() => setOpen(!open)}
          className={HEADER_CIRCLE}
        >
          <HugeiconsIcon
            icon={FilterHorizontalCircleIcon}
            strokeWidth={1.75}
            className="size-icon"
          />
        </button>
      </TooltipTrigger>
      <TooltipContent side="bottom" sideOffset={6} className="tooltip-compact">
        {label}
      </TooltipContent>
    </Tooltip>
  );
}

const NO_BUTTON = (
  <span
    aria-hidden={true}
    className="size-[calc(34px*var(--ui-space-scale,1))] shrink-0 @max-[44rem]/header:hidden"
  />
);

export function WallControls({
  kind,
  wall = true,
  settings = true,
  menu,
}: {
  kind: MediaRailKind;
  wall?: boolean;
  settings?: boolean;
  menu?: (className: string) => ReactNode;
}) {
  const open = useCreateView(panelShown);
  const mixed = useOnlyFavorites();
  return (
    <>
      {wall && !menu && <WallFilter kind={kind} />}
      {menu ? menu(HEADER_CIRCLE) : wall ? <WallMenu kind={kind} /> : NO_BUTTON}
      {mixed ? null : settings ? !open && <SettingsButton /> : NO_BUTTON}
    </>
  );
}

const HEADER_RIGHT =
  "max(4px, var(--create-edge) - 10px * var(--ui-space-scale, 1)) + var(--studio-chat-header-right-inset,var(--studio-window-control-inset,0px))";

const SEARCHES: Record<MediaRailKind, string> = {
  images: "Search images",
  video: "Search videos",
  audio: "Search audio",
};

function WallSearch({
  kind,
  name,
  onUse,
}: { kind: MediaRailKind; name?: string; onUse?: () => void }) {
  const { isMobile } = useSidebar();
  const query = useCreateView((s) => s.query);
  const setQuery = useCreateView((s) => s.setQuery);
  const favorites = useCreateView((s) => s.favorites);
  const [open, setOpen] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const label = favorites ? "Search favorites" : (name ?? SEARCHES[kind]);
  const leave = () => {
    setQuery("");
    setOpen(false);
  };
  return (
    <>
      <button
        type="button"
        aria-label={label}
        onClick={() => {
          setOpen(true);
          requestAnimationFrame(() => input.current?.focus());
        }}
        className={cn(
          HEADER_CIRCLE,
          "@min-[44rem]/header:hidden",
          query && "text-control-accent",
        )}
      >
        <HugeiconsIcon
          icon={Search01Icon}
          strokeWidth={1.75}
          className="size-icon"
        />
      </button>
      <label
        className={cn(
          isMobile
            ? "left-12"
            : "left-(--create-edge) in-data-window-buttons:left-(--studio-collapsed-chat-controls-inset)",
          "flex h-[calc(32px*var(--ui-space-scale,1))] cursor-text items-center gap-2 rounded-full border border-border pr-1 pl-3.5 text-ui-13 transition-colors focus-within:border-ring @min-[44rem]/header:ml-8 @max-[52rem]/header:ml-4 @max-[44rem]/header:ml-0! @min-[44rem]/header:w-84 @min-[44rem]/header:shrink-[9999] @min-[44rem]/header:overflow-hidden @min-[44rem]/header:translate-y-[calc(2px*var(--ui-space-scale,1))]",
          open
            ? "@max-[44rem]/header:absolute @max-[44rem]/header:right-(--create-edge) @max-[44rem]/header:z-10 @max-[44rem]/header:bg-background"
            : "@max-[44rem]/header:hidden",
          // Short of room it folds to its icon; in use it takes the room back from the tabs.
          query
            ? "@min-[44rem]/header:min-w-24"
            : "@min-[44rem]/header:min-w-10.5 @min-[44rem]/header:focus-within:min-w-24",
        )}
      >
        <HugeiconsIcon
          icon={Search01Icon}
          strokeWidth={1.75}
          className="size-3.5 shrink-0 text-muted-foreground"
        />
        <input
          ref={input}
          type="search"
          aria-label={label}
          placeholder={label}
          value={query}
          onChange={(event) => {
            if (query === "" && event.target.value !== "") onUse?.();
            setQuery(event.target.value);
          }}
          onKeyDown={(event) => event.key === "Escape" && leave()}
          onBlur={() => query.trim() === "" && setOpen(false)}
          className="min-w-0 flex-1 text-ellipsis bg-transparent outline-none placeholder:text-muted-foreground [&::-webkit-search-cancel-button]:hidden"
        />
        <button
          type="button"
          aria-label="Clear search"
          onClick={leave}
          className={cn(
            "grid size-7 shrink-0 cursor-pointer place-items-center rounded-full text-muted-foreground outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring",
            query === "" && !open && "invisible",
          )}
        >
          <HugeiconsIcon icon={Cancel01Icon} className="size-3.5" />
        </button>
      </label>
    </>
  );
}

export function CreateHeader({
  kind,
  tools,
  subject,
  onHome,
  back = false,
  search = true,
  searchName,
  children,
}: {
  kind: MediaRailKind;
  tools: Pick<ToolList, "tools" | "value" | "apart" | "workflow" | "making">;
  subject?: ReactNode;
  onHome?: () => void;
  back?: boolean;
  search?: boolean;
  searchName?: string;
  children?: ReactNode;
}) {
  const { isMobile, pinned } = useSidebar();
  const favorites = useCreateView((s) => s.favorites);
  const title =
    (favorites
      ? "Favorites"
      : tools.tools.find((tool) => tool.id === tools.value)?.label) ??
    (tools.value === tools.apart?.id ? tools.apart?.label : undefined) ??
    "Create";
  return (
    <div
      data-create-header={
        isMobile || (!pinned && isTauri) ? "shared" : ""
      }
      data-window-buttons={
        (!isMobile && !pinned && shouldUseNativeMacWindowTitlebar()) || undefined
      }
      className="pointer-events-none relative z-40 h-(--create-top) shrink-0 @container/header @min-[56rem]/page:mr-[min(var(--media-rail-width,336px),var(--create-panel-cap,0px))]"
    >
      <div
        style={{
          paddingTop: "var(--create-pad)",
          paddingRight: `calc(${HEADER_RIGHT})`,
        }}
        className={cn(
          "flex items-start gap-3 @max-[44rem]/header:gap-1.5",
          isMobile
            ? "pl-12"
            : !pinned && isTauri
              ? "pl-[var(--studio-collapsed-chat-controls-inset,0.75rem)]"
              : "pl-(--create-edge)",
        )}
      >
        <div className="flex h-[calc(34px*var(--ui-space-scale,1))] min-w-0 items-center [&>*]:pointer-events-auto">
          <div className="mr-1 flex shrink-0 items-center text-ui-25 @min-[38rem]/header:min-w-[7em] @max-[38rem]/header:mr-0">
            {back && onHome && (
              <span className="-ml-3.5 mr-1.5 flex">
                <HeaderButton
                  label={`Back to all ${MEDIA.find(({ value }) => value === kind)?.all}`}
                  icon={ChevronLeftStandardIcon}
                  onClick={onHome}
                />
              </span>
            )}
            <h1 className="whitespace-nowrap pr-4 font-heading font-medium leading-none tracking-tight @max-[38rem]/header:hidden">
              {title}
            </h1>
          </div>
          <div
            className={cn("flex min-w-0", back && "@max-[44rem]/header:hidden")}
          >
            <MediaSwitch kind={kind} onAgain={() => onHome?.()} />
          </div>
          {!back && search && <WallSearch kind={kind} name={searchName} onUse={onHome} />}
        </div>
        <div className="flex h-[calc(34px*var(--ui-space-scale,1))] min-w-0 shrink-0 grow items-center justify-end gap-2 @max-[44rem]/header:gap-1 [&>*]:pointer-events-auto">
          <FastGenerationButton kind={kind} workflow={tools.workflow ?? tools.value ?? ""} making={tools.making} />
          {subject}
          {children}
        </div>
      </div>
    </div>
  );
}

/** Only on an install without PyTorch that can add it; a click asks before anything is installed. */
function FastGenerationButton({ kind, workflow, making }: { kind: MediaRailKind; workflow: string; making?: boolean }) {
  const t = useT();
  const measured = useFullInstallBringsVideo() !== null;
  const canBeAdded = usePyTorchCanBeAdded();
  // Before the hardware check only the server's word counts, or an install with PyTorch would show it for a moment.
  const light = usePlatformStore((s) => s.lightInstall === true);
  const unchecked = usePlatformStore((s) => s.capabilitiesUnknown());
  const { checking, pending, startCheck, endCheck } = useHardwareCheck(`/${kind}`, workflow, making);
  const ask = () => openFullInstall(`/${kind}`, undefined, false);
  const checked = checking !== null && !unchecked;
  const finishCheck = useEffectEvent(() => {
    if (!pending.current) return;
    endCheck();
    const { chatOnlyHint } = usePlatformStore.getState();
    if (chatOnlyHint && !measured) toast.info(chatOnlyHint, { id: "create-tool" });
    else ask();
  });
  useEffect(() => {
    if (checked) finishCheck();
  }, [checked]);
  if (!measured && !(light && canBeAdded)) return null;
  const label = t("settings.general.fullInstall.enableFast");
  return (
    <button
      type="button"
      title={label}
      data-fast-generation=""
      onClick={() => (unchecked ? startCheck("fast") : ask())}
      className="flex h-full shrink-0 cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-full bg-primary/10 px-3 text-ui-13 font-medium text-primary outline-none transition-colors hover:bg-primary/15 focus-visible:ring-2 focus-visible:ring-ring @max-[52rem]/header:px-2"
    >
      <HugeiconsIcon icon={ZapIcon} strokeWidth={1.75} className="size-icon shrink-0" />
      <span className="@max-[52rem]/header:sr-only">{label}</span>
      {checking !== null && (
        <span className="size-1.5 animate-pulse rounded-full bg-primary">
          <span className="sr-only">, working</span>
        </span>
      )}
    </button>
  );
}

function HeaderButton({
  label,
  icon,
  onClick,
  className = HEADER_ICON_BUTTON,
}: {
  label: string;
  icon: IconSvgElement;
  onClick: () => void;
  className?: string;
}) {
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        <button
          type="button"
          aria-label={label}
          onClick={onClick}
          className={className}
        >
          <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-icon" />
        </button>
      </TooltipTrigger>
      <TooltipContent side="bottom" sideOffset={6} className="tooltip-compact">
        {label}
      </TooltipContent>
    </Tooltip>
  );
}

export function CreateDock({
  children,
  className,
}: { children: ReactNode; className?: string }) {
  const ref = useRef<HTMLDivElement>(null);
  const none = useOnlyFavorites();
  const covered = useCreateView(
    (s) => s.viewing !== null && !s.viewing.startsWith("audio:"),
  );
  const uiSpaceScale = useUiSpaceScale();
  useLayoutEffect(() => {
    const dock = ref.current;
    const stage = dock?.parentElement;
    if (!dock || !stage) return;
    const paint = () => {
      const box = dock.querySelector<HTMLElement>("[data-prompt-size] textarea");
      const grown = box
        ? box.offsetHeight - Number.parseFloat(getComputedStyle(box).minHeight)
        : 0;
      const height = dock.offsetHeight;
      const meets =
        (stage.clientWidth - dock.offsetWidth) / 2 < STRIP_ROOM * uiSpaceScale;
      // Written last: a read after a write lays the whole page out again.
      stage.style.setProperty(
        "--create-dock-height",
        `${height - Math.max(0, grown || 0)}px`,
      );
      stage.style.setProperty("--create-dock-top", `${height}px`);
      stage.style.setProperty(
        "--create-strip-bottom",
        meets ? `${height + 8}px` : "0px",
      );
    };
    paint();
    const observer = new ResizeObserver(paint);
    observer.observe(dock, { box: "border-box" });
    observer.observe(stage);
    return () => observer.disconnect();
  }, [uiSpaceScale]);
  useEffect(
    () =>
      ref.current
        ? watchComposerClearance(ref.current, uiSpaceScale)
        : undefined,
    [uiSpaceScale],
  );
  return (
    <>
      <div
        ref={ref}
        className={cn(
          "create-dock pointer-events-none absolute bottom-0 z-20 flex flex-col items-center gap-2.5 pb-5 transition-[opacity,visibility] duration-150 max-sm:pb-2 motion-reduce:transition-none [&>*]:pointer-events-auto",
          covered && "invisible opacity-0",
          className,
          none && "hidden",
        )}
      >
        {children}
      </div>
    </>
  );
}

export function RatioGlyph({
  ratio,
  className,
}: { ratio: number; className?: string }) {
  const wide = ratio >= 1;
  return (
    <span
      aria-hidden="true"
      className={cn("grid size-4 shrink-0 place-items-center", className)}
    >
      <span
        className="rounded-[3px] border-[1.5px] border-current"
        style={{
          width: wide ? "100%" : `${Math.max(34, ratio * 100)}%`,
          height: wide ? `${Math.max(34, 100 / ratio)}%` : "100%",
        }}
      />
    </span>
  );
}

const TILE_RATIOS: { key: string; portrait: boolean; ratio: number }[] = [
  ...Object.entries(ASPECT_RATIOS).map(([key, [a, b]]) => ({
    key,
    portrait: false,
    ratio: a / b,
  })),
  ...["4:3", "3:2", "16:9"].map((key) => {
    const [a, b] = ASPECT_RATIOS[key];
    return { key, portrait: true, ratio: b / a };
  }),
].sort((a, b) => a.ratio - b.ratio);

export function RatioTiles({
  value,
  portrait,
  onPick,
}: {
  value: string;
  portrait: boolean;
  onPick: (key: string, portrait: boolean) => void;
}) {
  return (
    <fieldset aria-label="Shape" className="grid min-w-0 grid-cols-4 gap-1">
      {TILE_RATIOS.map((tile) => {
        const label = tile.portrait
          ? tile.key.split(":").reverse().join(":")
          : tile.key;
        const on =
          value === tile.key &&
          (tile.key === "1:1" || portrait === tile.portrait);
        return (
          <button
            key={label}
            type="button"
            aria-pressed={on}
            onClick={() => onPick(tile.key, tile.portrait)}
            className={cn(
              "grid justify-items-center gap-1.5 rounded-md pb-2 pt-2.5 text-ui-12 font-medium outline-none transition-colors focus-visible:ring-2 focus-visible:ring-ring",
              on
                ? "bg-accent text-foreground"
                : "text-muted-foreground hover:bg-muted hover:text-foreground",
            )}
          >
            <RatioGlyph ratio={tile.ratio} className="size-6" />
            {label}
          </button>
        );
      })}
    </fieldset>
  );
}

export const TOOL_STRIP =
  "beside:[--tool-strip:max(calc(80px*var(--ui-space-scale,1)+var(--rail-names,0px)),calc(50%-55rem*var(--ui-space-scale,1)))]";
export const TOOL_STRIP_PANE =
  `[--dock-rail:0px] ${TOOL_STRIP}`;

export const CREATE_PANEL_BODY = `${EVEN_LABELS} min-w-0 overflow-x-hidden pl-(--create-panel-pad) pr-[calc(var(--create-panel-pad)-var(--classic-scrollbar-width,0px))] -mt-px pb-6`;

const MAIN_MIN = 440;
const OVER_REM = 56;
const WIDE_REM = 120;
const STRIP_ROOM = 100;

export function CreatePanel({
  kind,
  title,
  onApi,
  children,
  tour,
  empty = false,
}: {
  kind: MediaRailKind;
  title: string;
  onApi?: () => void;
  children: ReactNode;
  tour?: string;
  empty?: boolean;
}) {
  const t = useT();
  const mixed = useOnlyFavorites();
  const open = useCreateView(panelShown) && !(empty || mixed);
  const setOpen = useCreateView((s) => s.setPanelOpen);
  const setRoom = useCreateView((s) => s.setPanelRoom);
  const rail = useMediaRailWidth(kind);
  const ref = useRef<HTMLElement>(null);
  const [cap, setCap] = useState(rail.max);
  const over = useCreateView((s) => s.panelRoom === "over");
  useLayoutEffect(() => {
    const row = ref.current?.parentElement;
    if (!row) return;
    const update = () => {
      if (row.clientWidth === 0) return;
      setCap(
        Math.max(MEDIA_RAIL_WIDTH_MIN, row.clientWidth / rail.scale - MAIN_MIN),
      );
      const rem = Number.parseFloat(
        getComputedStyle(document.documentElement).fontSize,
      );
      const wide = kind !== "audio" && row.clientWidth >= WIDE_REM * rem;
      setRoom(row.clientWidth < OVER_REM * rem ? "over" : wide ? "wide" : "beside");
    };
    update();
    const observer = new ResizeObserver(update);
    observer.observe(row);
    return () => observer.disconnect();
  }, [rail.scale, kind, setRoom]);
  const max = Math.min(rail.max, cap);
  const width = Math.min(rail.width, max);
  useLayoutEffect(() => {
    const page = ref.current?.closest<HTMLElement>(`[${MEDIA_RAIL_ROOT_ATTR}]`);
    if (!page || !open) return;
    page.style.setProperty("--create-panel-cap", `${max * rail.scale}px`);
    return () => void page.style.removeProperty("--create-panel-cap");
  }, [open, max, rail.scale]);
  const covering = open && over;
  useEffect(() => {
    const panel = ref.current;
    if (!panel || !covering) return;
    const from = document.activeElement;
    const page = panel.closest(`[${MEDIA_RAIL_ROOT_ATTR}]`);
    const behind = [
      ...(page?.querySelectorAll("[data-create-header]") ?? []),
      ...(panel.parentElement?.children ?? []),
    ].filter((element) => element !== panel && !element.matches("[data-scrim]"));
    for (const element of behind) element.setAttribute("inert", "");
    panel.focus();
    return () => {
      for (const element of behind) element.removeAttribute("inert");
      const now = document.activeElement;
      if (now !== document.body && !panel.contains(now)) return;
      const back =
        from instanceof HTMLElement && from.isConnected && from !== document.body
          ? from
          : page?.querySelector<HTMLElement>("[data-settings-button]");
      back?.focus();
    };
  }, [covering]);
  const fades = useScrollFades();
  return (
    <>
      {open && (
        <button
          type="button"
          tabIndex={-1}
          data-scrim=""
          aria-label="Close settings"
          onClick={() => setOpen(false)}
          className="absolute inset-x-0 -top-(--create-top) bottom-0 z-[44] hidden cursor-default bg-black/40 @max-[56rem]:block"
        />
      )}
      <aside
        ref={ref}
        aria-label={title}
        tabIndex={covering ? -1 : undefined}
        onKeyDown={(event) => {
          if (event.key !== "Escape" || event.defaultPrevented || !covering)
            return;
          if (!event.currentTarget.contains(event.target as Node)) return;
          event.preventDefault();
          setOpen(false);
        }}
        data-tour={tour}
        data-testid="create-panel"
        hidden={!open}
        style={{
          maxWidth: `${max * rail.scale}px`,
          marginTop: "calc(-1*var(--create-top))",
        }}
        className={cn(
          // Below the titlebar line (z-45).
          "run-settings-neutral hint-on-hover relative z-[44] outline-none w-[var(--media-rail-width,336px)] shrink-0 border-l border-panel-edge bg-panel-surface font-heading text-panel-surface-fg",
          "@max-[56rem]:absolute @max-[56rem]:inset-y-0 @max-[56rem]:right-0 @max-[56rem]:shadow-2xl",
          "@max-[44rem]:w-[min(calc(24rem*var(--ui-space-scale,1)),90%)] @max-[44rem]:!max-w-none",
          open ? "flex flex-col" : "hidden",
        )}
      >
        <PanelResizeHandle
          edge="left"
          open={true}
          width={width}
          stored={rail.stored}
          min={Math.min(MEDIA_RAIL_WIDTH_MIN, max)}
          max={max}
          scale={rail.scale}
          clamp={(px) => Math.min(rail.clamp(px), max)}
          setWidth={(px) => rail.setWidth(Math.min(px, max))}
          resetWidth={rail.resetWidth}
          onToggle={() => {}}
          target={() =>
            ref.current?.closest<HTMLElement>(`[${MEDIA_RAIL_ROOT_ATTR}]`) ??
            null
          }
          cssVar="--media-rail-width"
          measure={() => width}
          label="Resize settings panel"
          toggleLabel="Resize settings panel"
          hideTooltip={true}
          dataSlot="media-rail-resize-handle"
          className="@max-[56rem]:hidden"
        />
        <div
          style={{
            paddingTop: "var(--create-pad)",
            paddingRight: `calc(${HEADER_RIGHT})`,
          }}
          className="flex h-(--create-top) shrink-0 items-start gap-2 pl-(--create-panel-pad)"
        >
          <h2 className="flex h-[calc(34px*var(--ui-space-scale,1))] min-w-0 flex-1 items-center text-ui-16 font-semibold text-nav-fg dark:tracking-[0.015em]">
            <span className="truncate">{title}</span>
          </h2>
          {onApi && (
            <HeaderButton
              label={t("settings.apiKeys.audioApi.useViaApi")}
              icon={ApiIcon}
              onClick={onApi}
              className={HEADER_CIRCLE}
            />
          )}
          <SettingsButton />
        </div>
        <div
          ref={fades.attach}
          onScroll={fades.onScroll}
          className={cn(
            "run-settings-scroll panel-scroll-fade min-h-0 flex-1 overflow-y-auto",
            fades.className,
          )}
        >
          {children}
        </div>
      </aside>
    </>
  );
}
