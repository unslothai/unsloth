// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Album02Icon,
  AiMagicIcon,
  Cancel01Icon,
  Edit03Icon,
  GridViewIcon,
  ImageIcon,
  Layers01Icon,
  Search01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import {
  ChevronDownStandardIcon,
  ChevronLeftStandardIcon,
} from "@/lib/chevron-icons";
import { useNavigate } from "@tanstack/react-router";
import {
  type ReactNode,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import { StripMenu } from "@/components/gallery-strip-parts";
import { HEADER_ICON_BUTTON } from "@/components/media-page-link";
import { ASPECT_RATIOS } from "@/components/media-size-controls";
import { Button } from "@/components/ui/button";
import { Slider } from "@/components/ui/slider";
import { PanelResizeHandle } from "@/components/ui/panel-resize-handle";
import { useSidebar } from "@/components/ui/sidebar";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { useLibraryFavoritesStore } from "@/features/library/favorites-store";
import { useLibraryStore } from "@/features/library/store";
import { useSettingsDialogStore } from "@/features/settings";
import {
  MEDIA_RAIL_ROOT_ATTR,
  MEDIA_RAIL_WIDTH_MIN,
  type MediaRailKind,
  useMediaRailWidth,
} from "@/hooks/use-media-rail-width";
import { useScrollFades } from "@/hooks/use-scroll-fades";
import { useUiSpaceScale } from "@/hooks/use-ui-space-scale";
import { isTauri } from "@/lib/api-base";
import type { GalleryKind } from "@/lib/gallery-flags";
import {
  FilterHorizontalCircleIcon,
  StarPointedIcon,
} from "@/lib/hugeicons-derived";
import { NO_SELECTION } from "@/lib/strip-selection";
import { watchComposerClearance } from "@/lib/toast-offset";
import { cn } from "@/lib/utils";

import { EVEN_LABELS } from "./composer";
import { TILE_HEIGHT, useCreateView } from "./create-store";
import type { ToolList } from "./create-tools";
import { hasFavoriteImages } from "./wall-items";

const ORIGINS = [
  { value: "all", label: "Created and edited", icon: ImageIcon },
  { value: "created", label: "Created from a prompt", icon: AiMagicIcon },
  { value: "edits", label: "Edits", icon: Edit03Icon },
] as const;

/** The model picker in the prompt bar: just its name beside the arrow, or in the arrow's place while there is none to run. */
export const COMPOSER_MODEL =
  "!h-9 min-w-0 max-w-56 shrink rounded-full !px-3 text-foreground/85 hover:bg-wash-8 hover:text-foreground aria-expanded:bg-wash-8 @max-[44rem]/composer:max-w-36 @max-[30rem]/composer:max-w-28 [&_.text-ui-16]:!text-ui-13 [&_.text-xs]:!hidden [&>span:last-child]:hidden";
export const COMPOSER_MODEL_CHOOSE =
  "!h-9 max-w-56 shrink-0 rounded-full !bg-foreground !pl-3.5 !pr-3 transition-opacity hover:opacity-90 [&_.text-ui-16]:!text-ui-13 [&_.text-ui-16]:!text-background [&_svg]:!text-background";

const MEDIA: {
  value: MediaRailKind;
  label: string;
  all: string;
  /** What the wall's "show everything" adds to this page. */
  others: string;
  to: "/images" | "/video" | "/audio";
}[] = [
  {
    value: "images",
    label: "Images",
    all: "images",
    others: "videos and audio",
    to: "/images",
  },
  {
    value: "video",
    label: "Video",
    all: "videos",
    others: "images and audio",
    to: "/video",
  },
  {
    value: "audio",
    label: "Audio",
    all: "audio",
    others: "images and videos",
    to: "/audio",
  },
];
const SHELF: Record<MediaRailKind, GalleryKind> = {
  images: "images",
  video: "videos",
  audio: "audio",
};

const SWITCH_TAB =
  "flex h-[calc(36px*var(--ui-space-scale,1))] shrink-0 cursor-pointer items-center rounded-full px-5 text-ui-14 font-medium text-muted-foreground outline-none transition-colors hover:text-foreground focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring aria-[current=page]:bg-[color-mix(in_oklab,var(--foreground)_10%,var(--background))] aria-[current=page]:text-foreground @max-[52rem]/header:px-4 @max-[44rem]/header:px-2.5";

/** What to make. Each kind keeps its own page, prompt and settings; the open one leads back to its first tool. */
function MediaSwitch({
  kind,
  onAgain,
}: { kind: MediaRailKind; onAgain: () => void }) {
  const navigate = useNavigate();
  const items = useLibraryStore((s) => s.items);
  const starred = useLibraryFavoritesStore((s) => s.ids);
  const examples = useCreateView((s) => s.starredExamples.length > 0);
  const any = useMemo(
    () => examples || hasFavoriteImages(items, starred),
    [examples, items, starred],
  );
  const favorites = useCreateView((s) => s.favorites);
  const setFavorites = useCreateView((s) => s.setFavorites);
  useEffect(() => {
    if (favorites && !any) setFavorites(false);
  }, [favorites, any, setFavorites]);
  const current = kind === "images" && favorites ? "favorites" : kind;
  const open = (value: MediaRailKind | "favorites") => {
    setFavorites(value === "favorites");
    const page = MEDIA.find((entry) => entry.value === value) ?? MEDIA[0];
    if (page.value === kind) onAgain();
    else void navigate({ to: page.to });
  };
  return (
    <nav
      aria-label="What to make"
      className="pointer-events-auto flex min-w-0 items-center gap-2 overflow-x-auto @max-[44rem]/header:gap-0 [scrollbar-width:none]!"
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
            className="ml-1 h-4.5 w-px shrink-0 bg-border @max-[44rem]/header:mr-1 @max-[44rem]/header:ml-0"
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
      // The menu would take the arrows for its own entries.
      onKeyDown={(event) =>
        event.key.startsWith("Arrow") && event.stopPropagation()
      }
      className="flex h-9 items-center gap-2.5 px-2.5 text-ui-13"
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
        className="ml-1 min-w-0 flex-1"
      />
    </div>
  );
}

function WallFilter() {
  const starred = useCreateView((s) => s.starred);
  const origin = useCreateView((s) => s.origin);
  const showNew = useCreateView((s) => s.showNew);
  const shown = [
    starred && "Favorites",
    origin === "created" && "From a prompt",
    origin === "edits" && "Edits",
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
  "grid size-[calc(34px*var(--ui-space-scale,1))] shrink-0 cursor-pointer place-items-center rounded-full text-muted-foreground outline-none transition-colors hover:bg-[color-mix(in_oklab,var(--foreground)_10%,var(--background))] hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring aria-expanded:bg-[color-mix(in_oklab,var(--foreground)_10%,var(--background))] aria-expanded:text-foreground aria-pressed:text-foreground";

function WallMenu({ kind }: { kind: MediaRailKind }) {
  const {
    origin,
    setOrigin,
    stacked,
    setStacked,
    starred,
    setStarred,
    everything,
    setEverything,
    setPicked,
    favorites,
  } = useCreateView();
  const tab = favorites && kind === "images";
  const shelf = SHELF[kind];
  const page = MEDIA.find(({ value }) => value === kind);
  return (
    <StripMenu
      active={true}
      noun={everything && !tab ? "media" : (page?.all ?? "media")}
      narrowed={starred || origin !== "all"}
      shelf={shelf}
      filter={origin}
      filters={kind === "images" || everything ? ORIGINS : []}
      onFilter={setOrigin}
      toggles={[
        // On Images the Favorites tab does this, unless other media is mixed in.
        ...(kind !== "images" || (everything && !tab)
          ? [
              {
                label: "Favorites only",
                icon: StarPointedIcon,
                checked: starred,
                onChange: setStarred,
              },
            ]
          : []),
        ...(!tab && (kind === "images" || everything)
          ? [
              {
                label: "Group edits",
                icon: Layers01Icon,
                checked: stacked,
                onChange: setStacked,
              },
            ]
          : []),
        ...(tab
          ? []
          : [
              {
                label: `Include ${page?.others}`,
                icon: Album02Icon,
                checked: everything,
                onChange: setEverything,
              },
            ]),
      ]}
      onSelect={() => setPicked({ ...NO_SELECTION, on: true })}
      onOpenArchive={() =>
        useSettingsDialogStore.getState().openArchivedMedia(shelf)
      }
      buttonClassName={HEADER_CIRCLE}
    >
      <TileSize />
    </StripMenu>
  );
}

function SettingsButton() {
  const open = useCreateView((s) => s.panelOpen);
  const setOpen = useCreateView((s) => s.setPanelOpen);
  const label = open ? "Hide settings" : "Show settings";
  return (
    // Keyed, so the tooltip of the button just clicked does not carry over.
    <Tooltip key={label}>
      <TooltipTrigger asChild={true}>
        <button
          type="button"
          aria-label={label}
          aria-pressed={open}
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

/** Holds the place of a button a tool does not have, so the search keeps its width. */
const NO_BUTTON = (
  <span
    aria-hidden={true}
    className="size-[calc(34px*var(--ui-space-scale,1))] shrink-0 @max-[44rem]/header:hidden"
  />
);

/** At the end of the top bar: what the results show, then the settings. */
export function WallControls({
  kind,
  wall = true,
  settings = true,
}: {
  kind: MediaRailKind;
  /** Off while a tool covers the results. */
  wall?: boolean;
  settings?: boolean;
}) {
  const open = useCreateView((s) => s.panelOpen);
  return (
    <>
      {wall && <WallFilter />}
      {wall ? <WallMenu kind={kind} /> : NO_BUTTON}
      {settings ? !open && <SettingsButton /> : NO_BUTTON}
    </>
  );
}

const HEADER_RIGHT =
  "var(--create-edge) + var(--studio-chat-header-right-inset,var(--studio-window-control-inset,0px))";

const SEARCHES: Record<MediaRailKind, string> = {
  images: "Search images",
  video: "Search videos",
  audio: "Search audio",
};

/** Narrows the results as you type. A narrow bar shows a button for it, which opens over the bar. */
function WallSearch({
  kind,
  onUse,
}: { kind: MediaRailKind; onUse?: () => void }) {
  const { isMobile } = useSidebar();
  const query = useCreateView((s) => s.query);
  const setQuery = useCreateView((s) => s.setQuery);
  const favorites = useCreateView((s) => s.favorites) && kind === "images";
  const [open, setOpen] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const label = favorites ? "Search favorites" : SEARCHES[kind];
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
          // The sidebar's own button keeps its corner on a phone.
          isMobile ? "left-12" : "left-(--create-edge)",
          "flex h-[calc(36px*var(--ui-space-scale,1))] cursor-text items-center gap-2.5 rounded-full border border-border pr-1 pl-3.5 text-ui-13 transition-colors focus-within:border-ring @min-[44rem]/header:ml-8 @max-[52rem]/header:ml-4 @min-[44rem]/header:min-w-32 @min-[44rem]/header:w-84",
          open
            ? "@max-[44rem]/header:absolute @max-[44rem]/header:right-(--create-edge) @max-[44rem]/header:z-10 @max-[44rem]/header:bg-background"
            : "@max-[44rem]/header:hidden",
        )}
      >
        <HugeiconsIcon
          icon={Search01Icon}
          strokeWidth={1.75}
          className="size-4 shrink-0 text-muted-foreground"
        />
        <input
          ref={input}
          type="search"
          aria-label={label}
          placeholder={label}
          value={query}
          onChange={(event) => {
            setQuery(event.target.value);
            // The results are what it searches, so they come back into view.
            onUse?.();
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

/** The tool in use, what to make, then the page's own controls. `onHome` is set while something else covers the results. */
export function CreateHeader({
  kind,
  tools,
  subject,
  onHome,
  back = false,
  children,
}: {
  kind: MediaRailKind;
  tools: Pick<ToolList, "tools" | "value" | "apart" | "onPick">;
  /** What a page of its own works with, such as the model being trained. */
  subject?: ReactNode;
  onHome?: () => void;
  back?: boolean;
  children?: ReactNode;
}) {
  const { isMobile, pinned } = useSidebar();
  const title =
    tools.tools.find((tool) => tool.id === tools.value)?.label ??
    (tools.value === tools.apart?.id ? tools.apart?.label : undefined) ??
    "Create";
  return (
    <div
      data-create-header={
        isMobile || (!pinned && isTauri) ? "shared" : undefined
      }
      className="pointer-events-none relative z-40 h-(--create-top) shrink-0 @container/header @min-[56rem]/page:mr-[min(var(--media-rail-width,376px),var(--create-panel-cap,0px))]"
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
          {/* Wide enough for the longest name (Transcribe), so changing tools moves nothing beside it. */}
          <div className="mr-1 flex shrink-0 items-center text-ui-25 @min-[38rem]/header:w-[4.7em] @max-[38rem]/header:mr-0">
            {back && onHome && (
              <span className="-ml-2 flex">
                <HeaderButton
                  label={`Back to all ${MEDIA.find(({ value }) => value === kind)?.all}`}
                  icon={ChevronLeftStandardIcon}
                  onClick={onHome}
                />
              </span>
            )}
            <h1 className="whitespace-nowrap font-heading font-medium leading-none tracking-tight @max-[38rem]/header:hidden">
              {title}
            </h1>
          </div>
          <div
            className={cn(
              "flex min-w-0 @min-[44rem]/header:shrink-0",
              back && "@max-[44rem]/header:hidden",
            )}
          >
            <MediaSwitch
              kind={kind}
              onAgain={() => {
                if (back) onHome?.();
                tools.onPick(tools.tools[0].id);
              }}
            />
          </div>
          {!back && <WallSearch kind={kind} onUse={onHome} />}
        </div>
        <div className="ml-auto flex h-[calc(34px*var(--ui-space-scale,1))] min-w-0 shrink-0 items-center gap-2 @max-[44rem]/header:gap-1 [&>*]:pointer-events-auto">
          {subject}
          {children}
        </div>
      </div>
    </div>
  );
}

function HeaderButton({
  label,
  icon,
  onClick,
}: {
  label: string;
  icon: IconSvgElement;
  onClick: () => void;
}) {
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        <button
          type="button"
          aria-label={label}
          onClick={onClick}
          className={HEADER_ICON_BUTTON}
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

/** The prompt bar's place, floating over the wall. Paints its height so what scrolls under it can clear it. */
export function CreateDock({
  children,
  className,
}: { children: ReactNode; className?: string }) {
  const ref = useRef<HTMLDivElement>(null);
  // An open picture or video brings its own prompt bar, and two at once are confusing. A clip has none.
  const covered = useCreateView(
    (s) => s.viewing !== null && !s.viewing.startsWith("audio:"),
  );
  useLayoutEffect(() => {
    const dock = ref.current;
    const stage = dock?.parentElement;
    if (!dock || !stage) return;
    const paint = () =>
      stage.style.setProperty("--create-dock-height", `${dock.offsetHeight}px`);
    paint();
    const observer = new ResizeObserver(paint);
    observer.observe(dock);
    return () => observer.disconnect();
  }, []);
  const uiSpaceScale = useUiSpaceScale();
  useEffect(
    () =>
      ref.current
        ? watchComposerClearance(ref.current, uiSpaceScale, true)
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

/** The common shapes, drawn. */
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

/** Goes on the pane that holds a PictureStrip: the room it takes on the right. */
export const TOOL_STRIP_PANE =
  "@[44rem]:[--tool-strip:calc(80px*var(--ui-space-scale,1))]";

/** What the panel's sections sit in. The first one's line is out of sight above: it needs none, whichever comes first. */
export const CREATE_PANEL_BODY = `${EVEN_LABELS} min-w-0 overflow-x-hidden pl-(--create-panel-pad) pr-[calc(var(--create-panel-pad)-var(--classic-scrollbar-width,0px))] -mt-px pb-6`;

const MAIN_MIN = 440;

/** Every setting, beside the wall. Stays mounted while closed so half-typed fields survive. */
export function CreatePanel({
  kind,
  title,
  children,
  tour,
  empty = false,
}: {
  kind: MediaRailKind;
  title: string;
  children: ReactNode;
  tour?: string;
  /** The page has no settings right now. */
  empty?: boolean;
}) {
  const open = useCreateView((s) => s.panelOpen) && !empty;
  const setOpen = useCreateView((s) => s.setPanelOpen);
  const rail = useMediaRailWidth(kind);
  const ref = useRef<HTMLElement>(null);
  const [cap, setCap] = useState(rail.max);
  useLayoutEffect(() => {
    const row = ref.current?.parentElement;
    if (!row) return;
    const update = () =>
      setCap(
        Math.max(MEDIA_RAIL_WIDTH_MIN, row.clientWidth / rail.scale - MAIN_MIN),
      );
    update();
    const observer = new ResizeObserver(update);
    observer.observe(row);
    return () => observer.disconnect();
  }, [rail.scale]);
  const max = Math.min(rail.max, cap);
  const width = Math.min(rail.width, max);
  // The top bar ends where the panel begins.
  useLayoutEffect(() => {
    const page = ref.current?.closest<HTMLElement>(`[${MEDIA_RAIL_ROOT_ATTR}]`);
    if (!page || !open) return;
    page.style.setProperty("--create-panel-cap", `${max * rail.scale}px`);
    return () => void page.style.removeProperty("--create-panel-cap");
  }, [open, max, rail.scale]);
  const fades = useScrollFades();
  return (
    <>
      {open && (
        <button
          type="button"
          tabIndex={-1}
          aria-label="Close settings"
          onClick={() => setOpen(false)}
          className="absolute inset-0 z-50 hidden cursor-default bg-black/40 @max-[56rem]:block"
        />
      )}
      {/* Chat's run settings: flat, full height, a hairline from the page. */}
      <aside
        ref={ref}
        aria-label={title}
        data-tour={tour}
        data-testid="create-panel"
        hidden={!open}
        style={{
          maxWidth: `${max * rail.scale}px`,
          marginTop: "calc(-1*var(--create-top))",
        }}
        className={cn(
          "run-settings-neutral hint-on-hover relative z-50 w-[var(--media-rail-width,376px)] shrink-0 border-l border-panel-edge bg-panel-surface font-heading text-panel-surface-fg",
          // Over the results where it cannot sit beside them.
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
          {/* Where the bar's own was, so the same spot opens and closes. */}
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
