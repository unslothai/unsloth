// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Cancel01Icon,
  FlimSlateIcon,
  ImageIcon,
  Search01Icon,
  SlidersHorizontalIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import {
  type ReactNode,
  createContext,
  useContext,
  useLayoutEffect,
  useRef,
  useState,
} from "react";

import { StripMenu } from "@/components/gallery-strip-parts";
import { HEADER_ICON_BUTTON } from "@/components/media-page-link";
import { ASPECT_RATIOS } from "@/components/media-size-controls";
import { Button } from "@/components/ui/button";
import { InfoHint } from "@/components/ui/info-hint";
import { PanelResizeHandle } from "@/components/ui/panel-resize-handle";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { useSidebar } from "@/components/ui/sidebar";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { PillTabs } from "@/features/model-picker/components/model-selector/pill-tabs";
import {
  MEDIA_RAIL_ROOT_ATTR,
  MEDIA_RAIL_WIDTH_MIN,
  type MediaRailKind,
  useMediaRailWidth,
} from "@/hooks/use-media-rail-width";
import { useSettingsDialogStore } from "@/features/settings";
import { isTauri } from "@/lib/api-base";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import type { GalleryKind } from "@/lib/gallery-flags";
import { AiSpeechIcon, StarPointedIcon } from "@/lib/hugeicons-derived";
import { NO_SELECTION } from "@/lib/strip-selection";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";

import { type SettingsLevel, TILE_HEIGHT, useCreateView } from "./create-store";

const ORIGINS = [
  { value: "all", label: "Created and edited" },
  { value: "created", label: "Created from a prompt" },
  { value: "edits", label: "Edits" },
] as const;

/** The panels' fields come from several features; here every label reads like the sliders'. */
const EVEN_LABELS =
  "[&_.text-xs.font-medium.text-muted-foreground]:text-ui-13 [&_.text-xs.font-medium.text-muted-foreground]:text-nav-fg";

/** The model picker's place at the top left; a phone keeps it in the prompt bar. */
export const HEADER_MODEL =
  "min-w-24 max-w-80 shrink overflow-hidden rounded-full !pl-3 !pr-2 !h-[calc(34px*var(--ui-space-scale,1))] bg-card/95 shadow-sm ring-1 ring-border/70 hover:bg-accent [&_.text-ui-16]:!text-ui-13 [&_.text-xs]:!hidden";
export const COMPOSER_MODEL =
  "min-w-24 max-w-56 shrink overflow-hidden rounded-full !pl-3 !pr-2 !h-[calc(34px*var(--ui-space-scale,1))] hover:bg-accent [&_.text-ui-16]:!text-ui-13 [&_.text-xs]:!hidden";

const MEDIA: {
  value: MediaRailKind;
  label: string;
  /** What the wall's "show everything" adds to this page. */
  others: string;
  icon: IconSvgElement;
  to: "/images" | "/video" | "/audio";
}[] = [
  {
    value: "images",
    label: "Images",
    others: "videos and audio",
    icon: ImageIcon,
    to: "/images",
  },
  {
    value: "video",
    label: "Video",
    others: "images and audio",
    icon: FlimSlateIcon,
    to: "/video",
  },
  {
    value: "audio",
    label: "Audio",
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
      className="pointer-events-auto flex min-w-0 items-center gap-0.5"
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
              "flex h-[calc(34px*var(--ui-space-scale,1))] shrink-0 items-center gap-1.5 rounded-full px-3 font-heading text-ui-14 font-medium outline-none transition-colors focus-visible:ring-2 focus-visible:ring-ring",
              on
                ? "bg-muted text-foreground"
                : "text-muted-foreground hover:text-foreground",
            )}
          >
            <HugeiconsIcon
              icon={icon}
              strokeWidth={1.75}
              className="size-icon"
            />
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

/** The model, what to make, then what the wall shows. `onHome` is set while a tool covers the wall. */
export function CreateHeader({
  kind,
  model,
  onHome,
  children,
}: {
  kind: MediaRailKind;
  model?: ReactNode;
  onHome?: () => void;
  children?: ReactNode;
}) {
  const { isMobile, pinned } = useSidebar();
  const {
    query,
    setQuery,
    tileHeight,
    setTileHeight,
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
  const [asking, setAsking] = useState(false);
  const searching = asking || query !== "";
  const endSearch = () => {
    setQuery("");
    setAsking(false);
  };
  const shelf = SHELF[kind];
  return (
    <div
      className={cn(
        "pointer-events-none relative z-40 flex h-[var(--studio-chat-header-height,48px)] shrink-0 items-start gap-2 pt-[var(--studio-chat-header-padding-top,11px)]",
        "pr-[calc(var(--thread-scrollbar-gutter,10px)+0.5rem*var(--ui-space-scale,1)+var(--studio-chat-header-right-inset,var(--studio-window-control-inset,0px)))]",
        isMobile
          ? "pl-12"
          : !pinned && isTauri
            ? "pl-[var(--studio-collapsed-chat-controls-inset,0.75rem)]"
            : "pl-4",
      )}
    >
      {!isMobile && model && (
        <div className="pointer-events-auto flex min-w-0 items-center gap-1.5">
          {model}
        </div>
      )}
      <MediaSwitch kind={kind} onHome={onHome} />
      <div className="pointer-events-auto ml-auto flex h-[calc(34px*var(--ui-space-scale,1))] shrink-0 items-center gap-1">
        {!onHome && (
          <>
            {searching ? (
              <span className="flex h-full items-center gap-1.5 rounded-full bg-muted pl-3 pr-1 text-ui-13">
                <HugeiconsIcon
                  icon={Search01Icon}
                  className="size-3.5 text-muted-foreground"
                />
                <input
                  // biome-ignore lint/a11y/noAutofocus: opened by the search button
                  autoFocus={asking}
                  aria-label="Search results"
                  placeholder="Search"
                  value={query}
                  onChange={(event) => {
                    setAsking(true);
                    setQuery(event.target.value);
                  }}
                  onKeyDown={(event) => event.key === "Escape" && endSearch()}
                  className="w-36 bg-transparent outline-none placeholder:text-muted-foreground @max-[40rem]:w-24"
                />
                <button
                  type="button"
                  aria-label="Close search"
                  onClick={endSearch}
                  className="flex size-6 items-center justify-center rounded-full text-muted-foreground hover:text-foreground"
                >
                  <HugeiconsIcon icon={Cancel01Icon} className="size-3.5" />
                </button>
              </span>
            ) : (
              <HeaderButton
                label="Search"
                icon={Search01Icon}
                onClick={() => setAsking(true)}
              />
            )}
            <span className="flex @max-[30rem]:hidden">
              <HeaderButton
                label={starred ? "Show all results" : "Show favorites only"}
                icon={StarPointedIcon}
                pressed={starred}
                onClick={() => setStarred(!starred)}
              />
            </span>
            <StripMenu
              active={true}
              noun="results"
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
                  label: `Show ${MEDIA.find(({ value }) => value === kind)?.others} too`,
                  checked: everything,
                  onChange: setEverything,
                },
              ]}
              onSelect={() => setPicked({ ...NO_SELECTION, on: true })}
              onOpenArchive={() =>
                useSettingsDialogStore.getState().openArchivedMedia(shelf)
              }
            />
            <input
              type="range"
              aria-label="Tile size"
              title="Tile size"
              min={TILE_HEIGHT.min}
              max={TILE_HEIGHT.max}
              value={tileHeight}
              onChange={(event) => setTileHeight(Number(event.target.value))}
              className="mx-2 h-1 w-20 cursor-pointer accent-foreground @max-[60rem]:hidden"
            />
          </>
        )}
        {children}
      </div>
    </div>
  );
}

export function HeaderButton({
  label,
  icon,
  onClick,
  pressed,
}: {
  label: string;
  icon: IconSvgElement;
  onClick: () => void;
  pressed?: boolean;
}) {
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        <button
          type="button"
          aria-label={label}
          aria-pressed={pressed}
          onClick={onClick}
          className={cn(HEADER_ICON_BUTTON, pressed && "bg-nav-surface-hover")}
        >
          <HugeiconsIcon
            icon={icon}
            strokeWidth={1.75}
            className={cn("size-icon", pressed && "[&_path]:fill-current")}
          />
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
  return (
    <>
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-x-0 bottom-0 z-10 h-[calc(var(--create-dock-height,180px)*0.8)] bg-gradient-to-t from-background to-transparent"
      />
      <div
        ref={ref}
        className={cn(
          "pointer-events-none absolute bottom-0 left-[calc(var(--tool-rail,0px)+1.5rem)] right-[calc(var(--tool-strip,0px)+1.5rem)] z-20 mx-auto flex max-w-[calc(880px*var(--ui-space-scale,1))] flex-col items-center gap-2.5 pb-5 max-sm:inset-x-2 max-sm:pb-2 [&>*]:pointer-events-auto",
          className,
        )}
      >
        {children}
      </div>
    </>
  );
}

export const COMPOSER_CARD =
  "@container/composer w-full rounded-[28px] bg-card/95 p-3 shadow-[0_12px_40px_rgb(0_0_0/0.18)] ring-1 ring-border/70 backdrop-blur-xl dark:shadow-[0_12px_40px_rgb(0_0_0/0.5)]";
export const COMPOSER_INPUT =
  "block max-h-48 min-h-7 w-full resize-none overflow-y-auto border-0 bg-transparent px-2.5 py-1 text-ui-15 leading-snug shadow-none outline-none focus-visible:border-0 focus-visible:ring-0 field-sizing-content focus:!bg-transparent dark:bg-transparent dark:focus:!bg-transparent";
// On a phone the chips take a line of their own above the buttons.
export const COMPOSER_ROW =
  "mt-2 flex items-center gap-1 @max-[34rem]/composer:flex-wrap @max-[34rem]/composer:justify-end";
export const COMPOSER_CHIPS =
  "flex min-w-0 flex-1 items-center gap-0.5 overflow-x-auto [scrollbar-width:none] @max-[34rem]/composer:order-first @max-[34rem]/composer:basis-full";
export const COMPOSER_ESTIMATE =
  "shrink-0 whitespace-nowrap px-1.5 text-ui-12 tabular-nums text-muted-foreground @max-[40rem]/composer:hidden";
export const COMPOSER_CHIP =
  "h-[calc(34px*var(--ui-space-scale,1))] shrink-0 gap-1.5 rounded-full px-3 text-ui-13 font-medium text-foreground hover:bg-accent aria-expanded:bg-accent dark:hover:bg-accent";

/** The prompt, with an example to start from while it is empty and the loaded model's writing tip at its end. */
export function ComposerPrompt({
  hint,
  onExample,
  children,
}: { hint?: string; onExample?: () => void; children: ReactNode }) {
  return (
    <div className="flex items-start gap-1">
      {children}
      {onExample && (
        <button
          type="button"
          onClick={onExample}
          className="h-7 shrink-0 rounded-full px-2.5 text-ui-12 font-medium text-muted-foreground outline-none transition-colors hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
        >
          Use an example
        </button>
      )}
      {hint && (
        <span className="grid h-7 w-8 shrink-0 place-items-center">
          <InfoHint>{hint}</InfoHint>
        </span>
      )}
    </div>
  );
}

/** Why Generate is off when the page has no model. */
export function ComposerModelNote({
  children,
  onChoose,
}: { children: ReactNode; onChoose: () => void }) {
  return (
    <p className="w-full px-2.5 text-right text-ui-12 text-muted-foreground">
      {children}{" "}
      <button
        type="button"
        onClick={onChoose}
        className="ml-1 rounded underline underline-offset-2 outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
      >
        Choose a model
      </button>
    </p>
  );
}

/** A prompt bar control that opens its settings above it. */
export function ComposerChip({
  icon,
  label,
  children,
  popover,
  open,
  onOpenChange,
  className,
}: {
  icon: ReactNode;
  /** Names the control; the chip itself shows only its value. */
  label: string;
  children: ReactNode;
  popover: ReactNode;
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
  className?: string;
}) {
  return (
    <Popover open={open} onOpenChange={onOpenChange}>
      <PopoverTrigger asChild={true}>
        <Button
          type="button"
          variant="ghost"
          aria-label={label}
          title={label}
          className={COMPOSER_CHIP}
        >
          {icon}
          <span className="tabular-nums">{children}</span>
          <HugeiconsIcon
            icon={ChevronDownStandardIcon}
            className="size-3.5 text-muted-foreground"
          />
        </Button>
      </PopoverTrigger>
      <PopoverContent
        side="top"
        align="start"
        sideOffset={10}
        // Focusing the first field would open its hint.
        onOpenAutoFocus={(event) => {
          event.preventDefault();
          (event.currentTarget as HTMLElement | null)?.focus();
        }}
        className={cn(
          "flex w-80 flex-col gap-4 rounded-3xl p-4",
          EVEN_LABELS,
          className,
        )}
      >
        {children !== null && popover}
      </PopoverContent>
    </Popover>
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
              "grid justify-items-center gap-1.5 rounded-xl pb-1.5 pt-2.5 text-ui-12 font-medium outline-none transition-colors focus-visible:ring-2 focus-visible:ring-ring",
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

export interface CreateTool {
  id: string;
  label: string;
  icon: IconSvgElement;
  /** Why it cannot run now; the button stays visible, greyed, and says so. */
  blocked?: string;
}

interface ToolList {
  tools: readonly CreateTool[];
  value: string | null;
  onPick: (id: string) => void;
  fix?: { label: string; onClick: () => void };
  label: string;
  dataTour?: string;
}

function ToolButtons({
  tools,
  value,
  onPick,
  fix,
  className,
}: Omit<ToolList, "label" | "dataTour"> & { className: string }) {
  return tools.map((tool) => (
    <button
      key={tool.id}
      type="button"
      aria-pressed={value === tool.id}
      aria-disabled={tool.blocked ? true : undefined}
      title={tool.blocked}
      onClick={() =>
        tool.blocked
          ? toast.info(tool.blocked, { id: "create-tool", action: fix })
          : onPick(tool.id)
      }
      className={cn(
        "flex shrink-0 items-center font-medium outline-none transition-colors focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring",
        value === tool.id
          ? "bg-accent text-foreground"
          : "text-muted-foreground hover:text-foreground",
        tool.blocked && "opacity-45 hover:text-muted-foreground",
        className,
      )}
    >
      <HugeiconsIcon
        icon={tool.icon}
        strokeWidth={1.75}
        className="size-4.5 shrink-0"
      />
      {tool.label}
    </button>
  ));
}

const FLOATING_TOOLS =
  "bg-card/95 shadow-lg ring-1 ring-border/70 backdrop-blur-xl [scrollbar-width:none]";

/** Goes on the pane that holds a ToolRail: the room its wall or picture leaves beside it. */
export const TOOL_RAIL_PANE =
  "@[44rem]:[--tool-rail:calc(88px*var(--ui-space-scale,1))]";

/** Goes on the same pane while a PictureStrip stands on its right. */
export const TOOL_STRIP_PANE =
  "@[44rem]:[--tool-strip:calc(80px*var(--ui-space-scale,1))]";

/** What the page can do, down its left side. A pane too narrow for it shows a ToolBar instead. */
export function ToolRail({ label, dataTour, ...list }: ToolList) {
  return (
    <div className="pointer-events-none absolute inset-y-0 left-4 z-20 hidden items-center py-2 @[44rem]:flex">
      <div
        role="toolbar"
        aria-orientation="vertical"
        aria-label={label}
        data-tour={dataTour}
        className={cn(
          "pointer-events-auto flex max-h-full w-[calc(76px*var(--ui-space-scale,1))] flex-col gap-0.5 overflow-y-auto rounded-3xl p-1.5",
          FLOATING_TOOLS,
        )}
      >
        <ToolButtons
          {...list}
          className="w-full flex-col gap-1 rounded-2xl px-0.5 py-2 text-ui-11 leading-none"
        />
      </div>
    </div>
  );
}

export function ToolBar({ label, dataTour, ...list }: ToolList) {
  return (
    <div
      role="toolbar"
      aria-label={label}
      data-tour={dataTour}
      className={cn(
        "flex max-w-full items-center gap-0.5 overflow-x-auto rounded-full p-1 @[44rem]:hidden",
        FLOATING_TOOLS,
      )}
    >
      <ToolButtons
        {...list}
        className="h-[calc(34px*var(--ui-space-scale,1))] gap-1.5 rounded-full px-3 text-ui-13"
      />
    </div>
  );
}

const LEVELS: { value: SettingsLevel; label: string }[] = [
  { value: "basic", label: "Basic" },
  { value: "advanced", label: "Advanced" },
  { value: "all", label: "All" },
];
const LevelContext = createContext<SettingsLevel>("all");

/** Settings from this level up. `inUse` keeps a changed one in sight on a lower level. */
export function AtLevel({
  level,
  inUse = false,
  children,
}: {
  level: Exclude<SettingsLevel, "basic">;
  inUse?: boolean;
  children: ReactNode;
}) {
  const current = useContext(LevelContext);
  const rank = (value: SettingsLevel) =>
    LEVELS.findIndex((entry) => entry.value === value);
  return inUse || rank(current) >= rank(level) ? children : null;
}

export function SettingsToggle() {
  const open = useCreateView((s) => s.panelOpen);
  const setOpen = useCreateView((s) => s.setPanelOpen);
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        <Button
          type="button"
          variant="ghost"
          size="icon-sm"
          aria-label={open ? "Hide settings" : "All settings"}
          aria-pressed={open}
          onClick={() => setOpen(!open)}
          className="shrink-0 rounded-full text-muted-foreground hover:bg-accent hover:text-foreground aria-pressed:bg-accent aria-pressed:text-foreground"
        >
          <HugeiconsIcon
            icon={SlidersHorizontalIcon}
            strokeWidth={1.75}
            className="size-icon"
          />
        </Button>
      </TooltipTrigger>
      <TooltipContent>{open ? "Hide settings" : "All settings"}</TooltipContent>
    </Tooltip>
  );
}

/** The settings below the panel's title. A classic scrollbar comes out of the padding, not the content. */
export const CREATE_PANEL_BODY = `${EVEN_LABELS} hover-scrollbar flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto px-6 pb-8 [scrollbar-gutter:stable] max-sm:px-4 @[56rem]:pr-[calc(var(--spacing)*6-var(--classic-scrollbar-width,0px))]`;

const MAIN_MIN = 440;

/** Every setting, beside the wall. Stays mounted while closed so half-typed fields survive. */
export function CreatePanel({
  kind,
  title,
  action,
  children,
  tour,
  levels = true,
}: {
  kind: MediaRailKind;
  title: string;
  action?: ReactNode;
  children: ReactNode;
  tour?: string;
  /** Off for a page whose settings are few enough to show at once. */
  levels?: boolean;
}) {
  const open = useCreateView((s) => s.panelOpen);
  const setOpen = useCreateView((s) => s.setPanelOpen);
  const level = useCreateView((s) => s.level);
  const setLevel = useCreateView((s) => s.setLevel);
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
    <aside
      ref={ref}
      aria-label={title}
      data-tour={tour}
      data-testid="create-panel"
      hidden={!open}
      style={{ maxWidth: `${max * rail.scale}px` }}
      className={cn(
        "relative w-[var(--media-rail-width,408px)] shrink-0 flex-col border-l border-border/60 bg-background @max-[56rem]:absolute @max-[56rem]:inset-0 @max-[56rem]:z-30 @max-[56rem]:w-full @max-[56rem]:!max-w-none @max-[56rem]:border-l-0",
        open ? "flex" : "hidden",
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
          ref.current?.closest<HTMLElement>(`[${MEDIA_RAIL_ROOT_ATTR}]`) ?? null
        }
        cssVar="--media-rail-width"
        measure={() => width}
        label="Resize settings panel"
        toggleLabel="Resize settings panel"
        hideTooltip={true}
        dataSlot="media-rail-resize-handle"
        className="@max-[56rem]:hidden"
      />
      <div className="flex shrink-0 items-center gap-2 px-6 pt-1 pb-3 max-sm:px-4">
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
      {levels && (
        <div className="px-6 pb-4 max-sm:px-4">
          <PillTabs
            compact={true}
            ariaLabel="How many settings to show"
            className="w-full"
            value={level}
            onValueChange={(next) => setLevel(next as SettingsLevel)}
            tabs={LEVELS}
          />
        </div>
      )}
      <LevelContext.Provider value={level}>{children}</LevelContext.Provider>
    </aside>
  );
}
