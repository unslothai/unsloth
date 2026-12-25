// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Cancel01Icon,
  FlimSlateIcon,
  ImageIcon,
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
  useId,
  useLayoutEffect,
  useRef,
  useState,
} from "react";

import { StripMenu } from "@/components/gallery-strip-parts";
import { HEADER_ICON_BUTTON } from "@/components/media-page-link";
import { ASPECT_RATIOS } from "@/components/media-size-controls";
import { SegmentedPill } from "@/components/segmented-control";
import { Button } from "@/components/ui/button";
import { PanelResizeHandle } from "@/components/ui/panel-resize-handle";
import { useSidebar } from "@/components/ui/sidebar";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { useSettingsDialogStore } from "@/features/settings";
import {
  MEDIA_RAIL_ROOT_ATTR,
  MEDIA_RAIL_WIDTH_MIN,
  type MediaRailKind,
  useMediaRailWidth,
} from "@/hooks/use-media-rail-width";
import { useUiSpaceScale } from "@/hooks/use-ui-space-scale";
import { isTauri } from "@/lib/api-base";
import type { GalleryKind } from "@/lib/gallery-flags";
import {
  AiSpeechIcon,
  FilterHorizontalCircleIcon,
  TestTubeOutlineIcon,
} from "@/lib/hugeicons-derived";
import { NO_SELECTION } from "@/lib/strip-selection";
import { watchComposerClearance } from "@/lib/toast-offset";
import { cn } from "@/lib/utils";

import { EVEN_LABELS } from "./composer";
import { TILE_HEIGHT, useCreateView } from "./create-store";

const ORIGINS = [
  { value: "all", label: "Created and edited" },
  { value: "created", label: "Created from a prompt" },
  { value: "edits", label: "Edits" },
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
  return (
    <nav
      aria-label="What to make"
      className="hub-tab-toggle pointer-events-auto relative isolate flex h-[calc(34px*var(--ui-space-scale,1))] min-w-0 items-stretch rounded-full"
    >
      {MEDIA.map(({ value, label, icon, to }) => {
        const on = value === kind;
        return (
          <button
            key={value}
            type="button"
            aria-label={label}
            aria-current={on ? "page" : undefined}
            onClick={() => (on ? onHome?.() : void navigate({ to }))}
            className={cn(
              "relative flex shrink-0 items-center gap-1.5 rounded-full px-4 text-ui-13 font-medium outline-none transition-colors focus-visible:ring-2 focus-visible:ring-ring @max-[52rem]:px-3",
              on
                ? "text-foreground"
                : "text-muted-foreground hover:text-foreground",
            )}
          >
            {on && <SegmentedPill group="create-media" />}
            <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-4" />
            <span
              className={on ? "@max-[30rem]:hidden" : "@max-[52rem]:hidden"}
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
    <label className="flex items-center gap-3 px-3 py-2 text-ui-13">
      Size
      <input
        type="range"
        aria-label="Tile size"
        min={TILE_HEIGHT.min}
        max={TILE_HEIGHT.max}
        value={tileHeight}
        onChange={(event) => setTileHeight(Number(event.target.value))}
        // The menu would take the arrows for its own entries.
        onKeyDown={(event) =>
          event.key.startsWith("Arrow") && event.stopPropagation()
        }
        className="h-1 min-w-0 flex-1 cursor-pointer accent-foreground"
      />
    </label>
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
      className="create-pop flex h-[calc(38px*var(--ui-space-scale,1))] shrink-0 items-center gap-1.5 rounded-full bg-control-accent/15 pl-3.5 pr-3 text-ui-13 font-medium text-foreground outline-none hover:bg-control-accent/25 focus-visible:ring-2 focus-visible:ring-ring"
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

function WallSearch() {
  const query = useCreateView((s) => s.query);
  const setQuery = useCreateView((s) => s.setQuery);
  return (
    <label
      className={cn(
        BAR_SURFACE,
        "mr-auto flex min-w-0 max-w-[calc(1040px*var(--ui-space-scale,1))] flex-1 items-center gap-2.5 pl-4 pr-1.5 text-ui-14 focus-within:border-ring dark:focus-within:border-ring",
      )}
    >
      <HugeiconsIcon
        icon={Search01Icon}
        strokeWidth={1.75}
        className="size-4 shrink-0 text-muted-foreground"
      />
      <input
        type="search"
        aria-label="Search results"
        placeholder="Search"
        value={query}
        onChange={(event) => setQuery(event.target.value)}
        onKeyDown={(event) => event.key === "Escape" && setQuery("")}
        className="min-w-0 flex-1 bg-transparent outline-none placeholder:text-muted-foreground [&::-webkit-search-cancel-button]:hidden"
      />
      <button
        type="button"
        aria-label="Clear search"
        onClick={() => setQuery("")}
        className={cn(
          "flex size-6 shrink-0 items-center justify-center rounded-full text-muted-foreground outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring",
          query === "" && "invisible",
        )}
      >
        <HugeiconsIcon icon={Cancel01Icon} className="size-3.5" />
      </button>
    </label>
  );
}

const BAR_SURFACE =
  "h-[calc(38px*var(--ui-space-scale,1))] rounded-full border border-border dark:border-transparent dark:bg-wash-5";
const BAR_BUTTON =
  "grid h-full w-[calc(38px*var(--ui-space-scale,1))] cursor-pointer place-items-center rounded-full text-foreground/85 outline-none transition-colors hover:bg-wash-10 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring aria-expanded:bg-wash-10";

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
  } = useCreateView();
  const shelf = SHELF[kind];
  const page = MEDIA.find(({ value }) => value === kind);
  return (
    <StripMenu
      active={true}
      noun={everything ? "media" : (page?.all ?? "media")}
      shelf={shelf}
      filter={origin}
      filters={kind === "images" || everything ? ORIGINS : []}
      onFilter={setOrigin}
      stacked={stacked}
      onStacked={setStacked}
      toggles={[
        {
          label: "Favorites only",
          checked: starred,
          onChange: setStarred,
        },
        {
          label: `Show ${page?.others} too`,
          checked: everything,
          onChange: setEverything,
        },
      ]}
      onSelect={() => setPicked({ ...NO_SELECTION, on: true })}
      onOpenArchive={() =>
        useSettingsDialogStore.getState().openArchivedMedia(shelf)
      }
      buttonClassName={BAR_BUTTON}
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
    <Tooltip>
      <TooltipTrigger asChild={true}>
        <button
          type="button"
          aria-label={label}
          aria-pressed={open}
          onClick={() => setOpen(!open)}
          className={cn(
            BAR_BUTTON,
            open &&
              "bg-foreground text-background hover:bg-foreground hover:text-background hover:opacity-90",
          )}
        >
          <HugeiconsIcon
            icon={FilterHorizontalCircleIcon}
            strokeWidth={1.75}
            className="size-5"
          />
        </button>
      </TooltipTrigger>
      <TooltipContent side="bottom" sideOffset={6} className="tooltip-compact">
        {label}
      </TooltipContent>
    </Tooltip>
  );
}

/** Over the results: search, what they show, then the panel that opens at their side. */
export function WallBar({
  kind,
  wall = true,
  className,
}: {
  kind: MediaRailKind;
  /** Off while a tool covers the results: only the settings stay. */
  wall?: boolean;
  className?: string;
}) {
  return (
    <div
      className={cn(
        "relative z-30 flex shrink-0 items-center justify-end gap-2 pl-[calc(var(--tool-rail,0px)+1.5rem)] pr-6 pb-2 pt-1.5 max-sm:px-3",
        className,
      )}
    >
      {wall && (
        <>
          <WallSearch />
          <WallFilter />
        </>
      )}
      <div className={cn(BAR_SURFACE, "flex shrink-0 items-stretch")}>
        {wall && <WallMenu kind={kind} />}
        <SettingsButton />
      </div>
    </div>
  );
}

/** The model, what to make, then training. `onHome` is set while something else covers the results. */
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
  return (
    <div
      className={cn(
        "pointer-events-none relative z-40 grid h-[var(--studio-chat-header-height,48px)] shrink-0 grid-cols-[minmax(0,1fr)_auto_minmax(max-content,1fr)] items-start gap-3 pt-[var(--studio-chat-header-padding-top,11px)] @max-[44rem]:gap-1.5",
        "pr-[calc(var(--thread-scrollbar-gutter,10px)+0.5rem*var(--ui-space-scale,1)+var(--studio-chat-header-right-inset,var(--studio-window-control-inset,0px)))]",
        isMobile
          ? "grid-cols-[auto_minmax(max-content,1fr)] pl-12"
          : !pinned && isTauri
            ? "pl-[var(--studio-collapsed-chat-controls-inset,0.75rem)]"
            : "pl-4",
      )}
    >
      {!isMobile && (
        <div className="pointer-events-auto flex h-[calc(34px*var(--ui-space-scale,1))] min-w-0 items-center gap-1.5 justify-self-start">
          {back && onHome && (
            <HeaderButton
              label={`Back to all ${MEDIA.find(({ value }) => value === kind)?.all}`}
              icon={ChevronLeftStandardIcon}
              onClick={onHome}
            />
          )}
          {model}
        </div>
      )}
      <MediaSwitch kind={kind} onHome={onHome} />
      <div className="pointer-events-auto flex h-[calc(34px*var(--ui-space-scale,1))] shrink-0 items-center gap-1 justify-self-end">
        {children}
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

const HEADER_PILL =
  "ml-1 flex h-[calc(34px*var(--ui-space-scale,1))] shrink-0 cursor-pointer items-center gap-1.5 rounded-full px-3.5 text-ui-13 font-medium outline-none transition-colors focus-visible:ring-2 focus-visible:ring-ring @max-[56rem]:px-2.5";

export function TrainButton({
  label = "Train",
  title,
  onClick,
  pressed,
}: {
  label?: string;
  title: string;
  onClick: () => void;
  pressed?: boolean;
}) {
  return (
    <button
      type="button"
      title={title}
      aria-label={title}
      aria-pressed={pressed}
      onClick={onClick}
      className={cn(
        HEADER_PILL,
        pressed
          ? "bg-foreground text-background"
          : "bg-control-accent/15 text-foreground ring-1 ring-inset ring-control-accent/35 hover:bg-control-accent/25",
      )}
    >
      <HugeiconsIcon
        icon={TestTubeOutlineIcon}
        strokeWidth={1.75}
        className={cn("size-4", !pressed && "text-control-accent")}
      />
      <span className="@max-[56rem]:hidden">{label}</span>
    </button>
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
          "pointer-events-none absolute bottom-0 left-[calc(var(--tool-rail,0px)+1.5rem)] right-[calc(var(--tool-strip,0px)+1.5rem)] z-20 mx-auto flex max-w-[calc(820px*var(--ui-space-scale,1))] flex-col items-center gap-2.5 pb-5 max-sm:inset-x-2 max-sm:pb-2 [&>*]:pointer-events-auto",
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

/** The settings few people change, at the end of the list. Closed until asked for. */
export function AdvancedSettings({
  about,
  changed = false,
  children,
}: {
  /** What is inside, since the word alone says nothing. */
  about: string;
  /** Something in here is off its default, which a closed section would hide. */
  changed?: boolean;
  children: ReactNode;
}) {
  const open = useCreateView((s) => s.advancedOpen);
  const setOpen = useCreateView((s) => s.setAdvancedOpen);
  const id = useId();
  return (
    <section className="grid min-w-0 grid-cols-1 gap-5">
      <button
        type="button"
        aria-expanded={open}
        aria-controls={id}
        onClick={({ currentTarget }) => {
          setOpen(!open);
          // It opens below the fold.
          if (!open)
            requestAnimationFrame(() =>
              currentTarget.scrollIntoView({ block: "start" }),
            );
        }}
        className="flex scroll-mt-4 items-center gap-3 rounded-[20px] bg-wash-5 px-3.5 py-3 text-left outline-none transition-colors hover:bg-wash-8 focus-visible:ring-2 focus-visible:ring-ring"
      >
        <span className="grid min-w-0 flex-1 gap-0.5">
          <span className="text-ui-13 font-medium">Advanced</span>
          <span className="truncate text-ui-12 text-muted-foreground">
            {about}
          </span>
        </span>
        {changed && !open && (
          <span className="rounded-full bg-control-accent/15 px-2 py-0.5 text-ui-11">
            Changed
          </span>
        )}
        <HugeiconsIcon
          icon={ChevronDownStandardIcon}
          strokeWidth={1.75}
          className={cn(
            "size-4 shrink-0 text-muted-foreground transition-transform motion-reduce:transition-none",
            open && "rotate-180",
          )}
        />
      </button>
      <div id={id} className="grid grid-cols-1 gap-5 empty:hidden">
        {open && children}
      </div>
    </section>
  );
}

/** The settings below the panel's title. A classic scrollbar comes out of the padding, not the content. */
export const CREATE_PANEL_BODY = `${EVEN_LABELS} hover-scrollbar flex min-h-0 flex-1 flex-col gap-5 overflow-x-hidden overflow-y-auto pt-4 [mask-image:linear-gradient(to_bottom,transparent,#000_1.25rem)] [&>*]:min-w-0 px-3 pb-6 [scrollbar-gutter:stable] @[56rem]:pr-[calc(var(--spacing)*3-var(--classic-scrollbar-width,0px))]`;

const MAIN_MIN = 440;

/** Every setting, beside the wall. Stays mounted while closed so half-typed fields survive. */
export function CreatePanel({
  kind,
  title,
  action,
  children,
  tour,
  empty = false,
}: {
  kind: MediaRailKind;
  title: string;
  action?: ReactNode;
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
  return (
    <>
      {open && (
        <button
          type="button"
          tabIndex={-1}
          aria-label="Close settings"
          onClick={() => setOpen(false)}
          className="absolute inset-0 z-30 hidden cursor-default bg-background/60 @max-[56rem]:block @max-[44rem]:hidden"
        />
      )}
      <aside
        ref={ref}
        aria-label={title}
        data-tour={tour}
        data-testid="create-panel"
        hidden={!open}
        style={{ maxWidth: `${max * rail.scale}px` }}
        className={cn(
          "relative w-[var(--media-rail-width,376px)] shrink-0 pb-4 pr-4 pt-1.5",
          // Over the results where it cannot sit beside them, and all there is on a phone.
          "@max-[56rem]:absolute @max-[56rem]:inset-y-0 @max-[56rem]:right-0 @max-[56rem]:z-30",
          "@max-[44rem]:inset-0 @max-[44rem]:w-full @max-[44rem]:!max-w-none @max-[44rem]:bg-background @max-[44rem]:p-0",
          open ? "flex items-start" : "hidden",
        )}
      >
        <div className="relative flex max-h-full min-w-0 flex-1 @max-[44rem]:h-full">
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
            className="inset-y-7 @max-[56rem]:hidden after:inset-y-auto after:left-1.5 after:top-1/2 after:h-9 after:w-1 after:-translate-y-1/2 after:rounded-full after:opacity-0 after:transition-opacity hover:after:bg-muted-foreground/50 hover:after:opacity-100 focus-visible:after:opacity-100 data-dragging:after:bg-muted-foreground data-dragging:after:opacity-100"
          />
          <div className="create-rise flex max-h-full min-w-0 flex-1 flex-col overflow-hidden rounded-[28px] bg-card/50 ring-1 ring-inset ring-border/60 @max-[56rem]:bg-card @max-[56rem]:shadow-2xl @max-[44rem]:h-full @max-[44rem]:rounded-none @max-[44rem]:bg-transparent @max-[44rem]:shadow-none @max-[44rem]:ring-0">
            <div className="flex shrink-0 items-center gap-2 px-6 pt-4 pb-1">
              <h2 className="min-w-0 flex-1 truncate font-heading text-lg font-medium">
                {title}
              </h2>
              {action}
              <Button
                type="button"
                variant="ghost"
                size="icon-sm"
                aria-label="Close settings"
                onClick={() => setOpen(false)}
                className="-mr-2 shrink-0 rounded-full text-muted-foreground hover:text-foreground"
              >
                <HugeiconsIcon
                  icon={Cancel01Icon}
                  strokeWidth={1.75}
                  className="size-icon"
                />
              </Button>
            </div>
            {children}
          </div>
        </div>
      </aside>
    </>
  );
}
