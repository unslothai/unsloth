// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Album02Icon,
  AiMagicIcon,
  Cancel01Icon,
  Edit03Icon,
  FlimSlateIcon,
  GridViewIcon,
  ImageIcon,
  Layers01Icon,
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
import { SegmentedPill } from "@/components/segmented-control";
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
  AiSpeechIcon,
  FilterHorizontalCircleIcon,
  StarPointedIcon,
  TestTubeOutlineIcon,
} from "@/lib/hugeicons-derived";
import { NO_SELECTION } from "@/lib/strip-selection";
import { toast } from "@/lib/toast";
import { watchComposerClearance } from "@/lib/toast-offset";
import { cn } from "@/lib/utils";

import { EVEN_LABELS } from "./composer";
import { TILE_HEIGHT, useCreateView } from "./create-store";
import { hasFavoriteImages } from "./wall-items";

const ORIGINS = [
  { value: "all", label: "Created and edited", icon: ImageIcon },
  { value: "created", label: "Created from a prompt", icon: AiMagicIcon },
  { value: "edits", label: "Edits", icon: Edit03Icon },
] as const;

/** The model picker's place at the top left; a phone keeps it in the prompt bar. */
export const HEADER_MODEL =
  "min-w-24 max-w-80 shrink overflow-hidden rounded-full !pl-3 !pr-2 !h-[calc(34px*var(--ui-space-scale,1))] bg-card/95 shadow-sm ring-1 ring-border/70 hover:bg-accent [&_.text-ui-16]:!text-ui-13 [&_.text-xs]:!hidden";
export const COMPOSER_MODEL =
  "min-w-40 max-w-56 shrink overflow-hidden rounded-full !pl-3 !pr-2 !h-[calc(34px*var(--ui-space-scale,1))] hover:bg-accent [&_.text-ui-16]:!text-ui-13 [&_.text-xs]:!hidden";

const MEDIA: {
  value: MediaRailKind;
  label: string;
  all: string;
  /** What the wall's "show everything" adds to this page. */
  others: string;
  icon: IconSvgElement;
  to: "/images" | "/video" | "/audio";
}[] = [
  {
    value: "images",
    label: "Images",
    all: "images",
    others: "videos and audio",
    icon: ImageIcon,
    to: "/images",
  },
  {
    value: "video",
    label: "Video",
    all: "videos",
    others: "images and audio",
    icon: FlimSlateIcon,
    to: "/video",
  },
  {
    value: "audio",
    label: "Audio",
    all: "audio",
    others: "images and videos",
    icon: AiSpeechIcon,
    to: "/audio",
  },
];
const FAVORITES = {
  value: "favorites",
  label: "Favorites",
  icon: StarPointedIcon,
} as const;
const SHELF: Record<MediaRailKind, GalleryKind> = {
  images: "images",
  video: "videos",
  audio: "audio",
};

/** What to make. Each kind keeps its own page, prompt and settings; the open one leads back to its results. */
function MediaSwitch({
  kind,
  onHome,
}: { kind: MediaRailKind; onHome?: () => void }) {
  const navigate = useNavigate();
  const items = useLibraryStore((s) => s.items);
  const starred = useLibraryFavoritesStore((s) => s.ids);
  const any = useMemo(
    () => hasFavoriteImages(items, starred),
    [items, starred],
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
    if (page.value === kind) onHome?.();
    else void navigate({ to: page.to });
  };
  return (
    <nav
      aria-label="What to make"
      className="hub-tab-toggle [html:not([data-glass])_&]:bg-[color-mix(in_oklab,var(--foreground)_6%,var(--background))]! pointer-events-auto relative isolate flex h-[calc(34px*var(--ui-space-scale,1))] min-w-0 items-stretch rounded-full"
    >
      {[...(any ? [FAVORITES] : []), ...MEDIA].map(({ value, label, icon }) => {
        const on = value === current;
        return (
          <button
            key={value}
            type="button"
            aria-label={label}
            aria-current={on ? "page" : undefined}
            onClick={() => open(value)}
            className={cn(
              "relative flex shrink-0 items-center gap-1.5 rounded-full px-4 text-ui-13 font-medium outline-none transition-colors focus-visible:ring-2 focus-visible:ring-ring @max-[52rem]/header:px-3 @max-[23rem]/header:px-2",
              on
                ? "text-foreground"
                : "text-muted-foreground hover:text-foreground",
            )}
          >
            {on && <SegmentedPill group="create-media" />}
            <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-4" />
            <span
              className={
                on ? "@max-[34rem]/header:hidden" : "@max-[52rem]/header:hidden"
              }
            >
              {label}
            </span>
          </button>
        );
      })}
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
      className="create-pop flex h-[calc(34px*var(--ui-space-scale,1))] shrink-0 @max-[40rem]/header:hidden items-center gap-1.5 rounded-full bg-control-accent/15 pl-3.5 pr-3 text-ui-13 font-medium text-foreground outline-none hover:bg-control-accent/25 focus-visible:ring-2 focus-visible:ring-ring"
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
  "grid size-[calc(34px*var(--ui-space-scale,1))] shrink-0 cursor-pointer place-items-center rounded-full border border-border bg-background text-muted-foreground outline-none transition-colors hover:bg-nav-surface-hover hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring aria-expanded:bg-nav-surface-hover aria-expanded:text-foreground aria-pressed:bg-nav-surface-hover aria-pressed:text-foreground dark:border-transparent dark:bg-[color-mix(in_oklab,var(--foreground)_6%,var(--background))]";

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

export interface TrainLink {
  onOpen: () => void;
  /** Why it cannot run now; the button stays, greyed, and says so. */
  blocked?: string;
}

/** A page of its own rather than something to do with the result in hand, so it is not among the tools. */
function TrainButton({ onOpen, blocked }: TrainLink) {
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        <button
          type="button"
          aria-label="Train"
          aria-disabled={blocked ? true : undefined}
          data-tour="create-train"
          onClick={() =>
            blocked ? toast.info(blocked, { id: "create-train" }) : onOpen()
          }
          className={cn(
            HEADER_CIRCLE,
            "flex w-auto items-center gap-1.5 px-3 text-ui-13 font-medium @max-[52rem]/header:grid @max-[52rem]/header:w-[calc(34px*var(--ui-space-scale,1))] @max-[52rem]/header:px-0",
            blocked && "opacity-50",
          )}
        >
          <HugeiconsIcon
            icon={TestTubeOutlineIcon}
            strokeWidth={1.75}
            className="size-icon"
          />
          <span className="@max-[52rem]/header:hidden">Train</span>
        </button>
      </TooltipTrigger>
      <TooltipContent side="bottom" sideOffset={6} className="tooltip-compact">
        {blocked ?? "Train a model on your own files"}
      </TooltipContent>
    </Tooltip>
  );
}

/** At the end of the top bar: training, what the results show, then the settings, which take their button with them when open. */
export function WallControls({
  kind,
  wall = true,
  settings = true,
  train,
}: {
  kind: MediaRailKind;
  /** Off while a tool covers the results. */
  wall?: boolean;
  settings?: boolean;
  train?: TrainLink;
}) {
  const open = useCreateView((s) => s.panelOpen);
  return (
    <>
      {wall && <WallFilter />}
      {train && <TrainButton {...train} />}
      {wall && <WallMenu kind={kind} />}
      {settings && !open && <SettingsButton />}
    </>
  );
}

// Shared with the panel's title row, so its button lands on the bar's.
const HEADER_TOP = "var(--studio-chat-header-padding-top,11px)";
const HEADER_HEIGHT = "var(--studio-chat-header-height,48px)";
const HEADER_RIGHT =
  "var(--create-edge) + var(--studio-chat-header-right-inset,var(--studio-window-control-inset,0px))";

/** The model, what to make, then the page's own controls. `onHome` is set while something else covers the results. */
export function CreateHeader({
  kind,
  model,
  onHome,
  back = false,
  children,
}: {
  kind: MediaRailKind;
  model?: ReactNode;
  onHome?: () => void;
  back?: boolean;
  children?: ReactNode;
}) {
  const { isMobile, pinned } = useSidebar();
  const backButton = back && onHome && (
    <HeaderButton
      label={`Back to all ${MEDIA.find(({ value }) => value === kind)?.all}`}
      icon={ChevronLeftStandardIcon}
      onClick={onHome}
    />
  );
  return (
    <div
      style={{ height: HEADER_HEIGHT }}
      className="pointer-events-none relative z-40 shrink-0 @container/header @min-[56rem]/page:mr-[min(var(--media-rail-width,376px),var(--create-panel-cap,0px))]"
    >
      <div
        style={{
          paddingTop: HEADER_TOP,
          paddingRight: `calc(${HEADER_RIGHT})`,
        }}
        className={cn(
          "grid grid-cols-[minmax(0,1fr)_auto_minmax(max-content,1fr)] items-start gap-3 @max-[44rem]:gap-1.5",
          isMobile
            ? "grid-cols-[auto_minmax(max-content,1fr)] pl-12"
            : !pinned && isTauri
              ? "pl-[var(--studio-collapsed-chat-controls-inset,0.75rem)]"
              : "pl-4",
        )}
      >
        {!isMobile && (
          <div className="pointer-events-auto flex h-[calc(34px*var(--ui-space-scale,1))] min-w-0 max-w-full items-center gap-1.5 justify-self-start">
            {backButton}
            {model}
          </div>
        )}
        <div className="pointer-events-auto flex min-w-0 items-center gap-1">
          {isMobile && backButton}
          <MediaSwitch kind={kind} onHome={onHome} />
        </div>
        <div className="pointer-events-auto flex h-[calc(34px*var(--ui-space-scale,1))] shrink-0 items-center gap-2 justify-self-end">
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
        aria-hidden="true"
        className="pointer-events-none absolute inset-x-0 bottom-0 z-10 h-[calc(var(--create-dock-height,180px)*0.8)] bg-gradient-to-t from-background from-20% to-transparent"
      />
      <div
        ref={ref}
        className={cn(
          "pointer-events-none absolute bottom-0 left-[calc(var(--tool-rail,0px)+var(--create-edge))] right-[calc(var(--tool-strip,0px)+var(--create-edge))] z-20 mx-auto flex max-w-[calc(820px*var(--ui-space-scale,1))] flex-col items-center gap-2.5 pb-5 max-sm:pb-2 [&>*]:pointer-events-auto",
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
              "grid justify-items-center gap-1.5 rounded-lg pb-2 pt-2.5 text-ui-12 font-medium outline-none transition-colors focus-visible:ring-2 focus-visible:ring-ring",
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

/** What the panel's sections sit in. The first needs no line over it. */
export const CREATE_PANEL_BODY = `${EVEN_LABELS} min-w-0 overflow-x-hidden pl-[calc(18px*var(--ui-space-scale,1))] pr-[calc(max(var(--create-edge),18px)-var(--classic-scrollbar-width,0px))] pb-6 [&>:first-child]:border-t-0`;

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
          marginTop: `calc(-1*${HEADER_HEIGHT})`,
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
            height: HEADER_HEIGHT,
            paddingTop: HEADER_TOP,
            paddingRight: `calc(${HEADER_RIGHT})`,
          }}
          className="flex shrink-0 items-start gap-2 pl-[calc(18px*var(--ui-space-scale,1))]"
        >
          <h2 className="flex h-[calc(34px*var(--ui-space-scale,1))] min-w-0 flex-1 items-center text-ui-16 font-semibold text-nav-fg dark:tracking-[0.015em]">
            <span className="truncate">{title}</span>
          </h2>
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
