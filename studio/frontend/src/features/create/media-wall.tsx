// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Edit03Icon,
  FlimSlateIcon,
  ImageIcon,
  PauseIcon,
  PlayIcon,
  SparklesIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import {
  type CSSProperties,
  type DragEvent,
  type MouseEvent,
  type ReactNode,
  memo,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import { GalleryItemMenu } from "@/components/gallery-item-menu";
import {
  StripSelectionBar,
  TileDot,
  TileTick,
} from "@/components/gallery-strip-parts";
import { Button } from "@/components/ui/button";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import {
  downloadLibraryItems,
  editLibraryImage,
} from "@/features/library/actions";
import {
  type LibraryItem,
  fetchLibraryStreamUrl,
} from "@/features/library/api";
import {
  stopLibraryAudio,
  toggleLibraryAudio,
  useLibraryAudioPlaying,
} from "@/features/library/audio-playback";
import {
  setFavorites,
  useLibraryFavoritesStore,
} from "@/features/library/favorites-store";
import {
  useLibraryAudioPeaks,
  useLibraryThumbnail,
} from "@/features/library/hooks";
import { useLibraryStore } from "@/features/library/store";
import { useSettingsDialogStore } from "@/features/settings";
import { useT } from "@/i18n";
import { useGalleryKeys } from "@/hooks/use-gallery-keys";
import { GALLERY_ITEM_DRAG_TYPE } from "@/hooks/use-strip-reorder";
import { type GalleryKind, subscribeGalleryChanged } from "@/lib/gallery-flags";
import {
  NO_SELECTION,
  extended,
  kept,
  neighbour,
  toggled,
} from "@/lib/strip-selection";
import { StarPointedIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";

import { TILE_HEIGHT, useCreateView } from "./create-store";
import {
  ExampleEntries,
  type ExampleUse,
  ExampleViewer,
  type WallExample,
  downloadExample,
  exampleKey,
  exampleOf,
  useExampleStar,
} from "./example-viewer";
import {
  markExamples,
  removeExample,
  removeExamples,
  useLoadedExampleMarks,
} from "./example-marks";
import { useWallStacks } from "./use-wall-stacks";
import {
  archiveFromWall,
  deleteFromWall,
  fileIdOf,
  finishDeletes,
  moveOnWall,
} from "./wall-actions";
import {
  type WallMedia,
  clockText,
  finishedItem,
  making,
  originOn,
  ready,
  starredGroups,
  tileMembers,
  tileMoves,
  wallMedia,
  wallName,
  wallRatio,
} from "./wall-items";
import { RunViewer, previewBlur } from "./run-viewer";
import {
  columnCount,
  columnSpots,
  gridSpots,
  nearView,
  spotBeside,
  spotInColumn,
  tabStop,
  wallHeight,
  wideScale,
} from "./wall-layout";
import { WallTileMenu } from "./wall-tile-menu";

export interface WallPending {
  id: string;
  ratio: number;
  label: string;
  progress: number | null;
  steps?: readonly [done: number, total: number];
  preview?: string;
}

const GAP = 8;
const NOTHING: ReadonlySet<string> = new Set();
const TILE_NOTE =
  "pointer-events-none rounded-full bg-black/60 px-2 py-0.5 text-ui-11 font-medium tabular-nums text-white";
const TILE_BUTTON =
  "grid size-8 cursor-pointer place-items-center rounded-full border-0 bg-transparent text-white shadow-none outline-none drop-shadow-[0_1px_2px_rgb(0_0_0/0.6)] backdrop-blur-none transition-transform hover:scale-115 hover:bg-transparent hover:text-white focus-visible:bg-transparent focus-visible:ring-2 focus-visible:ring-white aria-expanded:bg-transparent aria-expanded:text-white motion-reduce:transition-none motion-reduce:hover:scale-100 dark:hover:bg-transparent dark:focus-visible:bg-transparent";
const ON_CARD =
  "text-muted-foreground drop-shadow-none hover:text-foreground focus-visible:ring-ring";
const TILE_SHADE =
  "pointer-events-none absolute inset-0 rounded-[14px] bg-linear-to-b from-black/45 via-black/10 to-black/40 pointer-coarse:hidden";
const ON_HOVER =
  "opacity-0 transition-opacity group-data-[keyboard]/tile:opacity-100 group-hover/tile:opacity-100";
const DOT_ON_HOVER = cn(ON_HOVER, "pointer-coarse:opacity-100");
const HOVER_PLAY_MS = 180;
const VIEWER_DRAW_MS = 400;
const MAX_WAVE_BYTES = 12 * 1024 * 1024;
const FILES: Record<WallMedia, string> = {
  image: "pictures",
  video: "videos",
  audio: "clips",
};
const GALLERY_KINDS: GalleryKind[] = ["images", "videos", "audio"];

function PendingTile({
  tile,
  onOpen,
}: { tile: WallPending; onOpen?: () => void }) {
  const { progress, steps, preview, label } = tile;
  const count =
    steps?.[0] ??
    (progress !== null && progress < 1 ? Math.round(progress * 100) : null);
  return (
    <div
      data-testid="wall-pending"
      className="create-pop create-develop @container/tile absolute inset-0 overflow-hidden rounded-[14px]"
    >
      {preview && (
        <img
          src={preview}
          alt=""
          style={previewBlur(progress, 10)}
          className="size-full scale-105 object-cover transition-[filter] duration-500"
        />
      )}
      <div
        data-over={preview ? "" : undefined}
        className="create-count absolute inset-0 flex items-end justify-end px-4 py-3"
      >
        <span className="sr-only">{label}</span>
        <span
          aria-hidden={true}
          className={cn(
            "shimmer shimmer-spread-70 min-w-0 truncate motion-reduce:animate-none",
            count !== null ? "font-heading" : "text-ui-14 font-medium",
          )}
        >
          {count !== null ? (
            <span
              data-count=""
              style={{ "--count": count } as CSSProperties}
            >
              <small>{steps ? `/${steps[1]}` : "%"}</small>
            </span>
          ) : (
            label.split(" • ")[0]
          )}
        </span>
      </div>
      {onOpen && (
        <button
          type="button"
          data-open=""
          aria-label="Watch it being made"
          title={label}
          onClick={onOpen}
          className="absolute inset-0 cursor-zoom-in rounded-[14px] outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring"
        />
      )}
    </div>
  );
}

function HoverClip({ item }: { item: LibraryItem }) {
  const [src, setSrc] = useState<string | null>(null);
  // biome-ignore lint/correctness/useExhaustiveDependencies: one clip per hover; the item changes on every refresh
  useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    let live = true;
    const timer = setTimeout(() => {
      fetchLibraryStreamUrl(item).then(
        (url) => live && setSrc(url),
        () => undefined,
      );
    }, HOVER_PLAY_MS);
    return () => {
      live = false;
      clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [item.id]);
  return src ? (
    <video
      src={src}
      muted={true}
      loop={true}
      playsInline={true}
      autoPlay={true}
      className="absolute inset-0 size-full object-cover"
    />
  ) : null;
}

function AudioFace({
  item,
  tabIndex,
}: { item: LibraryItem; tabIndex?: number }) {
  const playing = useLibraryAudioPlaying(item.id);
  const peaks = useLibraryAudioPeaks(
    item,
    (item.sizeBytes ?? 0) <= MAX_WAVE_BYTES,
  );
  const bars = useMemo(() => {
    const count = 48;
    if (!peaks?.length) return Array.from({ length: count }, () => 0.18);
    const step = peaks.length / count;
    const raw = Array.from({ length: count }, (_, i) =>
      Math.max(
        ...peaks.slice(
          Math.floor(i * step),
          Math.max(Math.floor(i * step) + 1, Math.floor((i + 1) * step)),
        ),
      ),
    );
    const top = Math.max(...raw, 0.01);
    return raw.map((value) => Math.max(0.08, value / top));
  }, [peaks]);
  const seconds = item.media?.durationS ?? item.audio?.durationS;
  return (
    <div className="absolute inset-0 flex flex-col justify-between gap-2 rounded-[14px] bg-card p-3.5 ring-1 ring-border/60 transition-colors group-hover/tile:bg-muted">
      <div className="flex min-w-0 items-center gap-3 pr-16">
        <button
          type="button"
          tabIndex={tabIndex}
          aria-label={`${playing ? "Pause" : "Play"}: ${wallName(item)}`}
          onClick={() => void toggleLibraryAudio(item)}
          className="relative z-10 flex size-9 shrink-0 items-center justify-center rounded-full bg-foreground text-background outline-none transition-transform hover:scale-105 focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-card"
        >
          <HugeiconsIcon
            icon={playing ? PauseIcon : PlayIcon}
            strokeWidth={2}
            className="size-4 [&_path]:fill-current"
          />
        </button>
        <span className="min-w-0">
          <span className="block truncate text-sm font-medium">
            {wallName(item)}
          </span>
          {item.audio?.model && (
            <span className="block truncate text-ui-12 text-muted-foreground">
              {item.audio.model.split("/").pop()}
            </span>
          )}
        </span>
      </div>
      <div
        aria-hidden="true"
        className="flex min-h-0 flex-1 items-center gap-[2px]"
      >
        {bars.map((height, index) => (
          <span
            // biome-ignore lint/suspicious/noArrayIndexKey: bars have no identity
            key={index}
            className={cn(
              "min-w-px flex-1 rounded-full",
              playing ? "bg-primary" : "bg-muted-foreground/45",
            )}
            style={{ height: `min(${height * 100}%, 4.5rem)` }}
          />
        ))}
        {seconds ? (
          <span className="pl-2.5 text-ui-12 tabular-nums text-muted-foreground">
            {clockText(seconds)}
          </span>
        ) : null}
      </div>
    </div>
  );
}

function TileButton({
  label,
  icon,
  pressed,
  tabIndex,
  onClick,
  className,
}: {
  label: string;
  icon: IconSvgElement;
  pressed?: boolean;
  tabIndex?: number;
  onClick: () => void;
  className?: string;
}) {
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        <button
          type="button"
          tabIndex={tabIndex}
          aria-label={label}
          aria-pressed={pressed}
          onClick={onClick}
          className={cn(TILE_BUTTON, className)}
        >
          <HugeiconsIcon
            icon={icon}
            strokeWidth={1.75}
            className={cn("size-4.5", pressed && "[&_path]:fill-current")}
          />
        </button>
      </TooltipTrigger>
      <TooltipContent side="bottom" className="tooltip-compact">
        {label}
      </TooltipContent>
    </Tooltip>
  );
}

function openOnRightClick(
  event: MouseEvent<HTMLElement>,
  setMenuOpen: (open: boolean) => void,
) {
  if (!event.currentTarget.contains(event.target as Node)) return;
  event.preventDefault();
  const show = () => setMenuOpen(true);
  // Opened under a held button, the menu would take its release as a pick.
  if (event.buttons === 0) show();
  else
    window.addEventListener("pointerup", () => setTimeout(show), {
      once: true,
    });
}

function VersionCount({
  count,
  className,
}: { count: number; className?: string }) {
  return (
    <span
      className={cn(
        "pointer-events-none absolute bottom-2 left-3.5 flex h-8 items-center",
        className,
      )}
    >
      <span className={TILE_NOTE}>{count} versions</span>
    </span>
  );
}

const WallTile = memo(function WallTile({
  item,
  versions,
  favorite,
  picking,
  ticked,
  active,
  stop,
  onPress,
  onPick,
  fresh,
  tileAction,
  menuItems,
}: {
  item: LibraryItem;
  versions: number;
  fresh: boolean;
  favorite: boolean;
  picking: boolean;
  ticked: boolean;
  active: boolean;
  stop: boolean;
  onPress: (item: LibraryItem, event: MouseEvent<HTMLElement>) => void;
  onPick: (item: LibraryItem, event: MouseEvent<HTMLElement>) => void;
  tileAction: (item: LibraryItem) => WallAction | null;
  menuItems?: (item: LibraryItem) => ReactNode;
}) {
  const t = useT();
  const media = wallMedia(item.id);
  const visual = media !== "audio";
  const { url, failed } = useLibraryThumbnail(item, visual);
  const [hovered, setHovered] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  // A click leaves focus on the tile, and so does the viewer it opened: neither may hold the buttons in view.
  const [keyboard, setKeyboard] = useState(false);
  const clicked = useRef(false);
  const name = wallName(item);
  const seconds = item.media?.durationS;
  const action = tileAction(item);
  const tabIndex = stop ? undefined : -1;
  const open = (
    <button
      type="button"
      tabIndex={tabIndex}
      data-open=""
      aria-label={`${picking ? "Select" : "Open"}: ${name || media}`}
      title={
        item.unfinished
          ? t("imageEdit.unfinishedHint")
          : item.name === (item.fileName ?? item.name)
            ? undefined
            : name
      }
      aria-pressed={picking ? ticked : undefined}
      onClick={(event) => onPress(item, event)}
      className={cn(
        "absolute inset-0 rounded-[14px] outline-none",
        keyboard &&
          "focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background",
        ticked && "ring-3 ring-foreground",
        picking && "z-20",
      )}
    />
  );
  const star = (
    <TileButton
      tabIndex={tabIndex}
      label={favorite ? "Remove from favorites" : "Add to favorites"}
      icon={StarPointedIcon}
      pressed={favorite}
      onClick={() =>
        void setFavorites(
          tileMembers(item, useLibraryStore.getState().items).map(
            ({ id }) => id,
          ),
          !favorite,
        )
      }
      className={cn(
        !visual && ON_CARD,
        !favorite && [ON_HOVER, "pointer-coarse:hidden"],
      )}
    />
  );
  return (
    <div
      className={cn(
        "group group/tile @container/tile absolute inset-0",
        fresh && "create-pop",
      )}
      onPointerEnter={(event) =>
        event.pointerType === "mouse" && setHovered(true)
      }
      onPointerLeave={() => setHovered(false)}
      data-keyboard={keyboard || undefined}
      onPointerDown={() => {
        clicked.current = true;
        setKeyboard(false);
      }}
      onKeyUp={(event) => {
        if (event.key === "Escape") return;
        clicked.current = false;
        setKeyboard(true);
      }}
      onFocus={() => setKeyboard(!clicked.current)}
      onBlur={() => setKeyboard(false)}
      onContextMenu={(event) => picking || openOnRightClick(event, setMenuOpen)}
    >
      {visual ? (
        <div className="absolute inset-0 overflow-hidden rounded-[14px] bg-muted">
          {url && (
            <img
              src={url}
              alt=""
              draggable={false}
              className="size-full object-cover"
            />
          )}
          {failed && (
            <HugeiconsIcon
              icon={media === "video" ? FlimSlateIcon : ImageIcon}
              strokeWidth={1.5}
              className="absolute inset-0 m-auto size-7 text-muted-foreground"
            />
          )}
          {media === "video" && hovered && <HoverClip item={item} />}
        </div>
      ) : (
        <AudioFace item={item} tabIndex={tabIndex} />
      )}
      {open}
      {picking ? (
        <>
          <TileTick
            ticked={ticked}
            className={visual ? undefined : "left-4 top-4"}
          />
          {versions > 1 && <VersionCount count={versions} />}
        </>
      ) : (
        <>
          {visual && (
            <span
              className={cn(TILE_SHADE, menuOpen ? "opacity-100" : ON_HOVER)}
            />
          )}
          {visual && (
            <TileDot
              label={`Select: ${name || media}`}
              tabIndex={tabIndex}
              onPick={(event) => onPick(item, event)}
              className={DOT_ON_HOVER}
            />
          )}
          <span
            className={cn(
              "pointer-events-none absolute left-2.5 top-2.5 flex items-center gap-1 @max-[13rem]/tile:group-hover/tile:hidden",
              // They make room for the star, and for the button beside it.
              visual && "transition-transform motion-reduce:transition-none",
              visual && favorite && "translate-x-8 translate-y-1",
              visual &&
                !favorite &&
                "group-hover/tile:translate-y-1 group-data-[keyboard]/tile:translate-y-1 pointer-coarse:translate-none",
              visual &&
                (action
                  ? "group-hover/tile:translate-x-17 group-data-[keyboard]/tile:translate-x-17"
                  : "group-hover/tile:translate-x-8 group-data-[keyboard]/tile:translate-x-8"),
              visual && favorite && "pointer-coarse:translate-x-8",
            )}
          >
            {visual && media === "video" && seconds ? (
              <span className={TILE_NOTE}>{clockText(seconds)}</span>
            ) : null}
            {item.media?.draft && <span className={TILE_NOTE}>Draft</span>}
            {item.unfinished && (
              <span className={TILE_NOTE}>{t("imageEdit.unfinished")}</span>
            )}
          </span>
          <div
            className={cn(
              "absolute top-2 right-2 flex items-center gap-1",
              !visual && "top-2.5 right-2.5",
            )}
          >
            <span
              className={cn(
                ON_HOVER,
                "has-[[data-state=open]]:opacity-100 pointer-coarse:opacity-100",
              )}
            >
              <WallTileMenu
                item={item}
                favorite={favorite}
                active={active}
                open={menuOpen}
                onOpenChange={setMenuOpen}
                leadingItems={menuItems?.(item)}
                tabIndex={tabIndex}
                className={
                  visual
                    ? cn(
                        TILE_BUTTON,
                        "pointer-coarse:bg-black/45 [&_svg]:size-5!",
                      )
                    : undefined
                }
              />
            </span>
            {!visual && star}
          </div>
          {versions > 1 && (
            <VersionCount count={versions} className={ON_HOVER} />
          )}
          <div className="pointer-events-none absolute top-2 left-2 flex items-center gap-1 *:pointer-events-auto">
            {visual && star}
            {visual && action && (
              <TileButton
                tabIndex={tabIndex}
                label={action.label}
                icon={action.icon}
                onClick={() => action.run(item)}
                className={cn(
                  ON_HOVER,
                  "pointer-coarse:hidden @max-[8rem]/tile:hidden",
                )}
              />
            )}
          </div>
        </>
      )}
    </div>
  );
});

const WAITING = [1, 16 / 9, 2 / 3, 1, 4 / 3, 1, 3 / 4, 16 / 9, 1, 4 / 3];

function WaitingTiles({ width, count }: { width: number; count: number }) {
  return (
    <div aria-hidden="true" className="create-wait relative">
      {columnSpots(WAITING, width, count, GAP).map((spot, index) => (
        <div
          // biome-ignore lint/suspicious/noArrayIndexKey: fixed tiles
          key={index}
          style={{ ...spot }}
          className="absolute rounded-[14px] bg-muted"
        />
      ))}
    </div>
  );
}

export interface WallAction {
  label: string;
  icon: IconSvgElement;
  run: (item: LibraryItem) => void;
}

export interface ExamplePick {
  on: boolean;
  ticked: boolean;
  /** Whether the press was a selection, rather than an opening. */
  press: (event: MouseEvent<HTMLElement>) => boolean;
  /** Pressed on its dot. */
  onPick: (event: MouseEvent<HTMLElement>) => void;
}

export function ExampleTile({
  example,
  active,
  stop = true,
  onUse,
  toolStart,
  pick,
}: {
  example: WallExample;
  active: boolean;
  stop?: boolean;
  pick?: ExamplePick;
  onUse: (example: WallExample, use: ExampleUse) => void;
  toolStart?: ToolStart;
}) {
  const setViewing = useCreateView((s) => s.setViewing);
  const star = useExampleStar(example.id);
  const [menuOpen, setMenuOpen] = useState(false);
  const versions = (example.versions?.length ?? 0) + 1;
  const action = toolStart ?? { label: "Edit", icon: Edit03Icon };
  const act = () =>
    toolStart ? toolStart.onPick(example) : onUse(example, "edit");
  const [keyboard, setKeyboard] = useState(false);
  const tabIndex = stop ? undefined : -1;
  const picking = pick?.on === true;
  return (
    <div
      className="group group/tile @container/tile absolute inset-0"
      data-keyboard={keyboard || undefined}
      onFocus={(event) => setKeyboard(event.target.matches(":focus-visible"))}
      onBlur={() => setKeyboard(false)}
      onContextMenu={(event) => picking || openOnRightClick(event, setMenuOpen)}
    >
      <img
        src={example.src}
        alt=""
        draggable={false}
        decoding="async"
        className="size-full rounded-[14px] bg-muted object-cover"
      />
      <button
        type="button"
        tabIndex={tabIndex}
        data-open=""
        aria-label={
          picking
            ? `Select: ${example.name}`
            : toolStart
              ? `${toolStart.label}: ${example.name}`
              : example.name
        }
        aria-pressed={picking ? pick.ticked : undefined}
        onClick={(event) => {
          if (pick?.press(event)) return;
          if (toolStart) act();
          else setViewing(exampleKey(example));
        }}
        className={cn(
          "absolute inset-0 cursor-pointer rounded-[14px] outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background",
          picking && "z-20",
          picking && pick.ticked && "ring-3 ring-foreground",
        )}
      />
      {picking && <TileTick ticked={pick.ticked} />}
      {!picking && (
        <span className={cn(TILE_SHADE, menuOpen ? "opacity-100" : ON_HOVER)} />
      )}
      {!picking && pick && (
        <TileDot
          label={`Select: ${example.name}`}
          tabIndex={tabIndex}
          onPick={pick.onPick}
          className={DOT_ON_HOVER}
        />
      )}
      <div
        className={cn(
          "absolute top-2 right-2 flex",
          picking && "hidden",
        )}
      >
        <span
          className={cn(
            ON_HOVER,
            "has-[[data-state=open]]:opacity-100 pointer-coarse:opacity-100",
          )}
        >
          <GalleryItemMenu
            variant="overlay"
            tabIndex={tabIndex}
            className={cn(
              TILE_BUTTON,
              "pointer-coarse:bg-black/45 [&_svg]:size-5!",
            )}
            noun="image"
            active={active}
            open={menuOpen}
            onOpenChange={setMenuOpen}
            favorite={star.favorite}
            onToggleFavorite={star.toggle}
            onDownload={() => downloadExample(example)}
            onDelete={() => void removeExample(example.id)}
            deleteLabel="Delete image"
            leadingItems={<ExampleEntries example={example} onUse={onUse} />}
          />
        </span>
      </div>
      {versions > 1 && !toolStart && <VersionCount count={versions} />}
      <div
        className={cn(
          "pointer-events-none absolute top-2 left-2 flex items-center gap-1 *:pointer-events-auto",
          picking && "hidden",
        )}
      >
        <TileButton
          tabIndex={tabIndex}
          label={star.favorite ? "Remove from favorites" : "Add to favorites"}
          icon={StarPointedIcon}
          pressed={star.favorite}
          onClick={star.toggle}
          className={
            star.favorite ? undefined : cn(ON_HOVER, "pointer-coarse:hidden")
          }
        />
        <TileButton
          tabIndex={tabIndex}
          label={action.label}
          icon={action.icon}
          onClick={act}
          className={cn(ON_HOVER, "pointer-coarse:hidden")}
        />
      </div>
    </div>
  );
}

export interface ToolStart {
  label: string;
  icon: IconSvgElement;
  onPick: (example: WallExample) => void;
}

export function MediaWall({
  active,
  kind,
  pending: running,
  onEnhance,
  action,
  menuItems,
  examples,
  onExample,
  toolStart,
  empty,
}: {
  active: boolean;
  kind: WallMedia;
  pending: readonly WallPending[];
  onEnhance?: (item: LibraryItem) => void;
  action?: (item: LibraryItem) => WallAction | null;
  menuItems?: (item: LibraryItem) => ReactNode;
  examples?: readonly WallExample[];
  onExample?: (example: WallExample, use: ExampleUse) => void;
  toolStart?: ToolStart;
  empty: ReactNode;
}) {
  const all = useLibraryStore((s) => s.items);
  const status = useLibraryStore((s) => s.status);
  const refresh = useLibraryStore((s) => s.refresh);
  const favorites = useLibraryFavoritesStore((s) => s.ids);
  const tab = useCreateView((s) => s.favorites) && kind === "image";
  const origin = useCreateView((s) =>
    originOn(s.everything && !tab ? null : kind, s.origin),
  );
  const starred = useCreateView((s) => s.starred) || tab;
  const openFavorites = useCreateView((s) => s.setFavorites);
  const showNew = useCreateView((s) => s.showNew);
  const tileHeight = useCreateView((s) => s.tileHeight);
  const picked = useCreateView((s) => s.picked);
  const setPicked = useCreateView((s) => s.setPicked);
  const setViewing = useCreateView((s) => s.setViewing);
  const scroller = useRef<HTMLDivElement>(null);
  const [view, setView] = useState({ width: 0, height: 0, top: 0 });

  useEffect(() => {
    if (!active) return;
    void refresh().then(finishDeletes);
    const stops = GALLERY_KINDS.map((kind) =>
      subscribeGalleryChanged(kind, () => void refresh()),
    );
    const onFocus = () => void refresh();
    window.addEventListener("focus", onFocus);
    return () => {
      for (const stop of stops) stop();
      window.removeEventListener("focus", onFocus);
      stopLibraryAudio();
    };
  }, [active, refresh]);

  useEffect(
    () => (active && kind === "image" ? () => openFavorites(false) : undefined),
    [active, kind, openFavorites],
  );

  const lastRunning = useRef(running);
  const [watched, setWatched] = useState<{
    known?: ReadonlySet<string>;
    last?: WallPending;
  } | null>(null);
  const watching = useRef(watched);
  watching.current = watched;
  const lastTile = useRef(running[0]);
  if (running[0]) lastTile.current = running[0];
  const watch = () =>
    setWatched({ known: new Set(all.map(({ id }) => id)) });
  useEffect(() => {
    if (!watched?.last) return;
    const timer = setTimeout(() => setWatched(null), VIEWER_DRAW_MS);
    return () => clearTimeout(timer);
  }, [watched]);
  const land = useCallback(
    (ended: boolean) => {
      const known = watching.current?.known;
      if (!known) return;
      const done = finishedItem(
        useLibraryStore.getState().items,
        known,
        kind,
      );
      if (!done && (!ended || lastRunning.current.length > 0)) return;
      setWatched(done ? { last: lastTile.current } : null);
      if (done) setViewing(done.id);
    },
    [kind, setViewing],
  );
  // biome-ignore lint/correctness/useExhaustiveDependencies: when the items change
  useEffect(() => land(false), [all, land]);
  useEffect(() => (active ? () => setWatched(null) : undefined), [active]);

  const [settling, setSettling] = useState<readonly WallPending[]>([]);
  const [news, setNews] = useState("");
  const before = useRef<ReadonlySet<string>>(NOTHING);
  useLayoutEffect(() => {
    const last = lastRunning.current;
    lastRunning.current = running;
    if (running.length > last.length) {
      before.current = new Set(useLibraryStore.getState().items.map(({ id }) => id));
      setNews(making(kind, running.length));
      setSettling([]);
      if (active) showNew();
      scroller.current?.scrollTo({ top: 0, behavior: "smooth" });
    } else if (running.length < last.length && active) {
      setSettling(last.slice(running.length));
      void refresh().finally(() => {
        setSettling([]);
        const { items } = useLibraryStore.getState();
        const made = items.filter(
          ({ id }) => !before.current.has(id) && wallMedia(id) === kind,
        );
        setNews(ready(kind, made.map(wallName)));
        before.current = new Set(items.map(({ id }) => id));
        land(true);
      });
    }
  }, [running, active, refresh, showNew, kind, land]);
  const pending = useMemo(
    () => (settling.length > 0 ? [...running, ...settling] : running),
    [running, settling],
  );

  const watchedTile = watched && (watched.last ?? pending[0] ?? lastTile.current);

  const scrollTop = useRef(0);
  useLayoutEffect(() => {
    const element = scroller.current;
    if (!element || !active) return;
    element.scrollTop = scrollTop.current;
    const measure = () => {
      element.style.setProperty(
        "--scrollbar",
        `${element.offsetWidth - element.clientWidth}px`,
      );
      const style = getComputedStyle(element);
      const width =
        element.clientWidth -
        Number.parseFloat(style.paddingLeft) -
        Number.parseFloat(style.paddingRight);
      setView({ width, height: element.clientHeight, top: element.scrollTop });
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, [active]);

  const stacks = useWallStacks(active, kind);
  const items = useMemo(() => stacks.map((stack) => stack.item), [stacks]);
  const [seen, setSeen] = useState<ReadonlySet<string>>(NOTHING);
  const [fresh, setFresh] = useState<ReadonlySet<string>>(NOTHING);
  const unseen = items.filter(({ id }) => !seen.has(id));
  if (unseen.length > 0) {
    setFresh(seen.size > 0 ? new Set(unseen.map(({ id }) => id)) : NOTHING);
    setSeen(new Set([...seen, ...unseen.map(({ id }) => id)]));
  }
  const order = useMemo(() => items.map(({ id }) => id), [items]);
  const groups = useMemo(
    () => starredGroups(all, favorites),
    [all, favorites],
  );
  const query = useCreateView((s) => s.query);
  const narrowed = starred || origin !== "all" || query.trim() !== "";
  const { marks, loaded: marked } = useLoadedExampleMarks(Boolean(examples));
  const removed = Object.keys(marks).filter((id) => marks[id] === "removed");
  const none = items.length === 0;
  const forTool = Boolean(toolStart);
  const offered = useMemo(() => {
    if (!examples || !marked || status !== "ready") return;
    const kept = examples.filter(({ id }) => marks[id] !== "removed");
    const plain = origin === "all" && query.trim() === "";
    let some: readonly WallExample[] = [];
    if (forTool) some = none ? kept : [];
    else if (starred && plain)
      some = kept.filter(({ id }) => marks[id] === "starred");
    else if (none && !narrowed) some = kept;
    return some.length > 0 ? some : undefined;
  }, [
    examples,
    status,
    marked,
    marks,
    origin,
    query,
    forTool,
    starred,
    none,
    narrowed,
  ]);
  const places = useMemo(
    () => [...order, ...(offered ?? []).map((example) => exampleKey(example))],
    [order, offered],
  );
  useEffect(() => {
    if (!active) return;
    const now = kept(picked, places);
    // Clips are selected from the menu, which starts with none.
    const over =
      places.length === 0 || (now.ids.size === 0 && kind !== "audio");
    if (picked.on && over) setPicked(NO_SELECTION);
    else if (now !== picked) setPicked(now);
  }, [active, picked, places, kind, setPicked]);
  useEffect(
    () => (active ? () => setPicked(NO_SELECTION) : undefined),
    [active, setPicked],
  );
  const navigate = useNavigate();
  const page = useRef({ action, onEnhance, menuItems });
  page.current = { action, onEnhance, menuItems };
  // One function for good, or every tile would draw again with each progress tick.
  const tileMenu = useCallback(
    (item: LibraryItem) => page.current.menuItems?.(item),
    [],
  );
  const tileAction = useCallback(
    (item: LibraryItem): WallAction | null => {
      const { action: own, onEnhance: enhance } = page.current;
      if (enhance && item.media?.draft)
        return { label: "Enhance", icon: SparklesIcon, run: enhance };
      if (wallMedia(item.id) === "image")
        return {
          label: "Edit",
          icon: Edit03Icon,
          run: () => void editLibraryImage(navigate, item),
        };
      return own?.(item) ?? null;
    },
    [navigate],
  );
  /** Whether the press was a selection, rather than an opening; on the dot it always is. */
  const pick = useCallback(
    (id: string, event: MouseEvent<HTMLElement>, onDot = false) => {
      const { picked: now } = useCreateView.getState();
      // Safari does not focus a clicked button.
      event.currentTarget.focus();
      if (event.shiftKey) setPicked(extended(now, id, places, null));
      else if (onDot || now.on || event.metaKey || event.ctrlKey)
        setPicked(toggled(now, id));
      else return false;
      return true;
    },
    [places, setPicked],
  );
  const press = useCallback(
    (item: LibraryItem, event: MouseEvent<HTMLElement>) => {
      if (!pick(item.id, event)) setViewing(item.id);
    },
    [pick, setViewing],
  );
  const pickOnDot = useCallback(
    (item: LibraryItem, event: MouseEvent<HTMLElement>) =>
      void pick(item.id, event, true),
    [pick],
  );
  const pickedItems = stacks
    .filter((stack) => picked.ids.has(stack.item.id))
    .flatMap((stack) =>
      stack.versions.flatMap((version) => tileMembers(version, all)),
    );
  const pickedExamples = (offered ?? []).filter((example) =>
    picked.ids.has(exampleKey(example)),
  );
  const allFavorite =
    pickedItems.every(({ id }) => favorites.has(id)) &&
    pickedExamples.every(({ id }) => marks[id] === "starred");
  const deletePicked = () =>
    Promise.all([
      pickedItems.length > 0 && deleteFromWall(pickedItems),
      removeExamples(pickedExamples.map(({ id }) => id)),
    ]);
  const focusedId = () =>
    document.activeElement?.closest<HTMLElement>("[data-wall-id]")?.dataset
      .wallId ?? null;
  const focusTile = (id: string | null) =>
    requestAnimationFrame(() => {
      const tile =
        id &&
        scroller.current?.querySelector<HTMLElement>(
          `[data-wall-id="${CSS.escape(id)}"] [data-open]`,
        );
      if (!tile) return;
      tile.scrollIntoView({ block: "nearest" });
      tile.focus({ preventScroll: true });
    });
  useGalleryKeys(active, scroller, {
    step: (delta) => {
      const at = places.indexOf(focusedId() ?? "");
      const beside =
        at < 0 ? null : spotBeside(spots, at + shown.length, delta);
      focusTile(
        beside === null
          ? neighbour(places, focusedId(), delta)
          : (places[beside - shown.length] ?? null),
      );
    },
    row: (delta) => {
      const at = places.indexOf(focusedId() ?? "");
      if (at < 0) return false;
      const next = spotInColumn(spots, at + shown.length, delta);
      if (next !== null) focusTile(places[next - shown.length] ?? null);
      return next !== null;
    },
    remove: () => {
      const at = focusedId();
      const example = !picked.on && exampleOf(offered, at);
      if (example) {
        const next = neighbour(places, at, 1) ?? neighbour(places, at, -1);
        return void removeExample(example.id).then(() => focusTile(next));
      }
      const next = places.find(
        (id, i) => i > places.indexOf(at ?? "") && !picked.ids.has(id),
      );
      if (picked.on) {
        if (picked.ids.size > 0)
          void deletePicked().then(() => focusTile(next ?? null));
        return;
      }
      const doomed = items
        .filter(({ id }) => id === at)
        .flatMap((item) => tileMembers(item, all));
      if (doomed.length === 0) return;
      void deleteFromWall(doomed).then(() => focusTile(next ?? null));
    },
    escape: () => {
      if (!picked.on) return false;
      setPicked(NO_SELECTION);
      return true;
    },
  });

  const dragged = useRef<string | null>(null);
  const [cue, setCue] = useState<{ id: string; after: boolean } | null>(null);
  const sortable = useMemo(
    () => new Set(order.map(wallMedia)).size === 1,
    [order],
  );
  const dragProps = (id: string) => ({
    draggable: true,
    onDragStart: (event: DragEvent<HTMLElement>) => {
      if (!event.currentTarget.contains(event.target as Node)) return;
      dragged.current = id;
      event.dataTransfer.effectAllowed = "copyMove";
      if (wallMedia(id) === "image")
        event.dataTransfer.setData(GALLERY_ITEM_DRAG_TYPE, fileIdOf(id));
      else event.dataTransfer.setData("text/plain", "");
    },
    onDragEnd: () => {
      dragged.current = null;
      setCue(null);
    },
    onDragOver: (event: DragEvent<HTMLElement>) => {
      if (!sortable || !dragged.current) return;
      event.preventDefault();
      event.stopPropagation();
      event.dataTransfer.dropEffect = "move";
      const { left, width } = event.currentTarget.getBoundingClientRect();
      const after = event.clientX > left + width / 2;
      setCue((now) =>
        now?.id === id && now.after === after ? now : { id, after },
      );
    },
    onDrop: (event: DragEvent<HTMLElement>) => {
      const from = dragged.current;
      if (!sortable || !from || !cue) return;
      event.preventDefault();
      event.stopPropagation();
      dragged.current = null;
      setCue(null);
      const rest = order.filter((other) => other !== from);
      const at = rest.indexOf(cue.id) + (cue.after ? 1 : 0);
      if (cue.id === from || order[at] === from) return;
      const stack = stacks.find(({ item }) => item.id === from);
      if (!stack) return;
      void moveOnWall(tileMoves(stack, rest[at - 1] ?? null, all));
    },
  });

  const shown = narrowed ? [] : pending;
  const pendingRatios = shown.map((tile) => tile.ratio).join();
  const spots = useMemo(() => {
    const ratios = pendingRatios.split(",").filter(Boolean).map(Number);
    if (kind === "audio" && items.every(({ id }) => wallMedia(id) === kind)) {
      const height = tileHeight * wideScale(view.width);
      return gridSpots(
        ratios.length + items.length,
        view.width,
        height * 1.02,
        height * 0.46,
        GAP,
      );
    }
    const all = [
      ...ratios,
      ...items.map(wallRatio),
      ...(offered ?? []).map(({ size: [w, h] }) => w / h),
    ];
    const count = columnCount(tileHeight, TILE_HEIGHT.initial, view.width);
    return columnSpots(all, view.width, count, GAP);
  }, [pendingRatios, items, offered, kind, view.width, tileHeight]);
  const [used, setUsed] = useState<string | null>(null);
  const stopAt = Math.max(
    shown.length,
    tabStop(
      spots,
      view.top,
      view.height,
      places.indexOf(used ?? "") + shown.length,
    ),
  );
  const nothing = items.length === 0 && shown.length === 0 && !offered;
  const waiting =
    nothing &&
    status !== "error" &&
    (status !== "ready" || Boolean(examples && !marked));
  const filled = active && !nothing && !waiting;
  useLayoutEffect(() => {
    if (!filled) return;
    const page = scroller.current?.closest("[data-media-rail-root]");
    page?.setAttribute("data-filled", "");
    return () => page?.removeAttribute("data-filled");
  }, [filled]);

  return (
    <div className="relative flex min-h-0 flex-1 flex-col" data-gallery-pane="">
      <output className="sr-only">{news}</output>
      <div
        ref={scroller}
        data-testid="media-wall"
        onScroll={(event) => {
          const top = event.currentTarget.scrollTop;
          scrollTop.current = top;
          setView((prev) =>
            Math.abs(prev.top - top) < 40 ? prev : { ...prev, top },
          );
        }}
        className={cn(
          "hover-scrollbar isolate min-h-0 flex-1 overflow-y-auto overflow-x-hidden pr-[calc(var(--create-edge)-var(--scrollbar,0px))] mt-(--create-top) pt-1 scroll-pt-1 pb-[calc(var(--create-dock-height,180px)+2.5rem)]",
          nothing && !waiting
            ? "pl-[calc(var(--tool-rail,0px)+var(--create-edge))]"
            : "pl-[calc(var(--wall-rail,var(--tool-rail,0px))+var(--create-edge))]",
        )}
      >
        {nothing ? (
          status === "error" ? (
            <div className="grid justify-items-center gap-4 pt-[18vh] text-center text-ui-14 text-muted-foreground">
              Could not load your {FILES[kind]}.
              <Button
                type="button"
                variant="outline"
                onClick={() => void refresh()}
              >
                Try again
              </Button>
            </div>
          ) : waiting ? (
            <WaitingTiles
              width={view.width}
              count={columnCount(tileHeight, TILE_HEIGHT.initial, view.width)}
            />
          ) : narrowed && (all.length > 0 || examples) ? (
            <div className="grid justify-items-center gap-4 pt-[18vh] text-center text-ui-14 text-muted-foreground">
              {query.trim()
                ? "Nothing matches your search."
                : starred
                  ? "Star anything you like and it shows up here."
                  : "Nothing here yet."}
              <Button type="button" variant="outline" onClick={showNew}>
                Show everything
              </Button>
            </div>
          ) : (
            <>
              {examples && none && removed.length > 0 && (
                <div className="flex justify-center pt-[18vh]">
                  <Button
                    type="button"
                    variant="outline"
                    onClick={() =>
                      void markExamples(
                        Object.fromEntries(removed.map((id) => [id, null])),
                      )
                    }
                  >
                    Bring back the examples
                  </Button>
                </div>
              )}
              {empty}
            </>
          )
        ) : (
          <>
            <ul
              className="relative"
              onFocus={() => setUsed(focusedId())}
              style={{ height: wallHeight(spots) }}
            >
              {spots.map((style, index) => {
                if (!nearView(style, view.top, view.height)) return null;
                const tile = shown[index];
                const item = items[index - shown.length];
                const example = offered?.[index - shown.length - items.length];
                if (example)
                  return (
                    <li
                      key={example.src}
                      className="absolute"
                      style={style}
                      data-wall-id={exampleKey(example)}
                    >
                      <ExampleTile
                        example={example}
                        active={active}
                        stop={index === stopAt}
                        onUse={onExample as NonNullable<typeof onExample>}
                        toolStart={toolStart}
                        pick={{
                          on: picked.on,
                          ticked: picked.ids.has(exampleKey(example)),
                          press: (event) => pick(exampleKey(example), event),
                          onPick: (event) =>
                            void pick(exampleKey(example), event, true),
                        }}
                      />
                    </li>
                  );
                return (
                  <li
                    key={tile?.id ?? item.id}
                    className="absolute"
                    style={style}
                    data-wall-id={item?.id}
                    {...(item && dragProps(item.id))}
                  >
                    {item && cue?.id === item.id && (
                      <span
                        className={cn(
                          "pointer-events-none absolute inset-y-0 z-30 w-1 rounded-full bg-control-accent",
                          cue.after ? "-right-1.5" : "-left-1.5",
                        )}
                      />
                    )}
                    {tile ? (
                      <PendingTile
                        tile={tile}
                        onOpen={kind === "audio" ? undefined : watch}
                      />
                    ) : (
                      <WallTile
                        item={item}
                        versions={
                          stacks[index - shown.length].versions.length
                        }
                        favorite={
                          favorites.has(item.id) ||
                          groups.has(item.audio?.groupId ?? "")
                        }
                        picking={picked.on}
                        ticked={picked.ids.has(item.id)}
                        active={active}
                        stop={index === stopAt}
                        fresh={fresh.has(item.id)}
                        tileAction={tileAction}
                        onPress={press}
                        onPick={pickOnDot}
                        menuItems={tileMenu}
                      />
                    )}
                  </li>
                );
              })}
            </ul>
            {offered && shown.length === 0 && empty}
          </>
        )}
      </div>
      {watchedTile && kind !== "audio" && active && (
        <RunViewer
          tile={watchedTile}
          noun={kind}
          keepRailRoom={items.length > 0}
          onClose={() => setWatched(null)}
        />
      )}
      {offered && onExample && active && (
        <ExampleViewer examples={offered} onUse={onExample} />
      )}
      {picked.on && (
        <div className="pointer-events-none absolute inset-x-0 bottom-[calc(var(--create-dock-height,180px)-4.75rem)]">
          <StripSelectionBar
            count={pickedItems.length + pickedExamples.length}
            allSelected={places.length > 0 && picked.ids.size === places.length}
            allFavorite={allFavorite}
            busy={false}
            selecting={false}
            onSelectAll={() =>
              setPicked({ on: true, ids: new Set(places), anchor: null })
            }
            onSelectNone={() =>
              setPicked({ on: true, ids: new Set(), anchor: null })
            }
            onFavorite={() => {
              if (pickedItems.length > 0)
                void setFavorites(
                  pickedItems.map(({ id }) => id),
                  !allFavorite,
                );
              if (pickedExamples.length > 0)
                void markExamples(
                  Object.fromEntries(
                    pickedExamples.map(({ id }) => [
                      id,
                      allFavorite ? null : "starred",
                    ]),
                  ),
                );
            }}
            onDownload={() => {
              if (pickedItems.length > 0) void downloadLibraryItems(pickedItems);
              pickedExamples.forEach(downloadExample);
            }}
            onArchive={
              pickedItems.length > 0
                ? () =>
                    void archiveFromWall(
                      pickedItems,
                      useSettingsDialogStore.getState().openArchivedMedia,
                    )
                : null
            }
            onDelete={() => void deletePicked()}
            onClose={() => setPicked(NO_SELECTION)}
          />
        </div>
      )}
    </div>
  );
}
