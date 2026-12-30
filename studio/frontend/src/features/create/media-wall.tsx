// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ArrowExpand01Icon,
  Edit03Icon,
  FlimSlateIcon,
  ImageIcon,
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
  useContext,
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
import { MediaMetadataOverlay } from "@/components/media-metadata-badge";
import { Button } from "@/components/ui/button";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { recordKind, recordTitle } from "@/features/audio/records/use-record";
import { ClipArt, members } from "@/features/audio/simple/clip-list";
import { useSeenSound } from "@/features/audio/simple/item-wave";
import { Wave } from "@/features/audio/simple/wave";
import { usePlaybackOf } from "@/features/library/audio-playback";
import {
  downloadLibraryItems,
  editLibraryImage,
} from "@/features/library/actions";
import {
  type LibraryItem,
  fetchLibraryStreamUrl,
} from "@/features/library/api";
import {
  setFavorites,
  useLibraryFavoritesStore,
} from "@/features/library/favorites-store";
import { LibraryRecordPlay } from "@/features/library/components/library-record";
import { useLibraryThumbnail } from "@/features/library/hooks";
import { useLibraryStore } from "@/features/library/store";
import { useSettingsDialogStore } from "@/features/settings";
import { canJoin, joinItems } from "@/features/video/join-clips";
import { useLocale, useT } from "@/i18n";
import { useGalleryKeys } from "@/hooks/use-gallery-keys";
import { GALLERY_ITEM_DRAG_TYPE } from "@/hooks/use-strip-reorder";
import { type GalleryKind, subscribeGalleryChanged } from "@/lib/gallery-flags";
import {
  formatMediaModelName,
  formatMediaTimestamp,
  getLibraryItemMetadata,
} from "@/lib/media-metadata";
import {
  NO_SELECTION,
  extended,
  kept,
  neighbour,
  toggled,
} from "@/lib/strip-selection";
import { StarPointedIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";

import {
  type SingleKind,
  TILE_HEIGHT,
  useCreateView,
  useLeaveFavorites,
  useOnlyFavorites,
} from "./create-store";
import {
  ExampleEntries,
  type ExampleUse,
  ExampleViewer,
  type ToolStart,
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
import { useRests, useWallStacks } from "./use-wall-stacks";
import { ViewerPlace } from "./viewer-place";
import {
  archiveFromWall,
  deleteFromWall,
  fileIdOf,
  finishDeletes,
  moveOnWall,
} from "./wall-actions";
import { WallDownload } from "./wall-download";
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
import { RunViewer, previewBlur, runText } from "./run-viewer";
import {
  SingleMedia,
  SingleStage,
  SingleWaiting,
  besideTheGone,
  singleLine,
  singleSubject,
} from "./single-stage";
import {
  columnCount,
  columnSpots,
  nearView,
  spotBeside,
  spotInColumn,
  tabStop,
  wallHeight,
} from "./wall-layout";
import { inOrder, isNewestFirst, sizeOf } from "./wall-sort";
import { WallTileMenu } from "./wall-tile-menu";

export interface WallPending {
  id: string;
  ratio: number;
  label: string;
  progress: number | null;
  run?: string;
  steps?: readonly [done: number, total: number];
  left?: string;
  preview?: string;
}

const GAP = 8;
const NOTHING: ReadonlySet<string> = new Set();
const NONE: readonly WallPending[] = [];
const TILE_NOTE =
  "pointer-events-none rounded-full bg-black/60 px-2 py-0.5 text-ui-11 font-medium tabular-nums text-white";
const TILE_BUTTON =
  "grid size-8 cursor-pointer place-items-center rounded-full border-0 bg-transparent text-white shadow-none outline-none drop-shadow-[0_1px_2px_rgb(0_0_0/0.6)] backdrop-blur-none transition-transform hover:scale-115 hover:bg-transparent hover:text-white focus-visible:bg-transparent focus-visible:ring-2 focus-visible:ring-white aria-expanded:bg-transparent aria-expanded:text-white motion-reduce:transition-none motion-reduce:hover:scale-100 dark:hover:bg-transparent dark:focus-visible:bg-transparent";
const TILE_SHADE =
  "pointer-events-none absolute inset-0 rounded-[var(--tile-corner,14px)] bg-linear-to-b from-black/45 via-black/10 to-black/40 pointer-coarse:hidden";
const TOP_SHADE =
  "pointer-events-none absolute inset-x-0 top-0 h-24 rounded-t-[var(--tile-corner,14px)] bg-linear-to-b from-black/40 to-transparent pointer-coarse:hidden";
const ON_HOVER =
  "opacity-0 transition-opacity group-data-[keyboard]/tile:opacity-100 group-hover/tile:opacity-100";
const DOT_ON_HOVER = cn(ON_HOVER, "pointer-coarse:opacity-100");
const HOVER_PLAY_MS = 180;
const VIEWER_DRAW_MS = 400;
const FILES: Record<WallMedia, string> = {
  image: "images",
  video: "videos",
  audio: "clips",
};
const GALLERY_KINDS: GalleryKind[] = ["images", "videos", "audio"];

export function PendingTile({
  tile,
  onOpen,
}: { tile: WallPending; onOpen?: () => void }) {
  const { progress, run, steps, left, preview, label } = tile;
  const count =
    steps?.[0] ??
    (progress !== null && progress < 1 ? Math.round(progress * 100) : null);
  return (
    <div
      data-testid="wall-pending"
      data-covered={preview ? "" : undefined}
      className="create-pop create-develop @container/tile absolute inset-0 overflow-hidden rounded-[var(--tile-corner,14px)]"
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
        data-testid="run-status"
        data-over={preview ? "" : undefined}
        className="create-count absolute inset-0 flex flex-col items-end justify-end px-4 py-3 text-right *:max-w-full"
      >
        <span className="sr-only">{runText(tile)}</span>
        {run && (
          <span aria-hidden={true} className="truncate text-ui-12 font-medium">
            {run}
          </span>
        )}
        <span
          aria-hidden={true}
          className={cn(
            "shimmer shimmer-spread-70 truncate motion-reduce:animate-none",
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
            label.split(" \u2022 ")[0]
          )}
        </span>
        {left && (
          <span aria-hidden={true} className="truncate text-ui-13 font-medium tabular-nums">
            {left}
          </span>
        )}
      </div>
      {onOpen && (
        <button
          type="button"
          data-open=""
          aria-label="Watch it being made"
          title={label}
          onClick={onOpen}
          className="absolute inset-0 cursor-zoom-in rounded-[var(--tile-corner,14px)] outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring"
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

function TileButton({
  label,
  icon,
  filled,
  tabIndex,
  onClick,
  className,
}: {
  label: string;
  icon: IconSvgElement;
  filled?: boolean;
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
          onClick={onClick}
          className={cn(TILE_BUTTON, className)}
        >
          <HugeiconsIcon
            icon={icon}
            strokeWidth={1.75}
            className={cn("size-4.5", filled && "[&_path]:fill-current")}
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

function TileFoot({
  seconds,
  count,
  className,
}: {
  seconds?: number | null;
  count: number;
  className?: string;
}) {
  if (!seconds && count < 2) return null;
  return (
    <span className="pointer-events-none absolute bottom-2 left-3.5 flex h-8 items-center gap-1">
      {seconds ? (
        <span className={TILE_NOTE}>{clockText(seconds)}</span>
      ) : null}
      {count > 1 && (
        <span className={cn(TILE_NOTE, className)}>{count} versions</span>
      )}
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
  large = false,
}: {
  item: LibraryItem;
  versions: number;
  large?: boolean;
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
  const locale = useLocale();
  const showMetadata = useCreateView((s) => s.showMetadata);
  const media = wallMedia(item.id);
  const sound = media === "audio";
  const { url, failed } = useLibraryThumbnail(item, !(sound || large));
  const [hovered, setHovered] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  // A click leaves focus on the tile, and so does the viewer it opened: neither may hold the buttons in view.
  const [keyboard, setKeyboard] = useState(false);
  const clicked = useRef(false);
  const name = wallName(item);
  const seconds = media === "video" ? item.media?.durationS : null;
  const action = tileAction(item);
  const tabIndex = stop ? undefined : -1;
  const itemMeta = getLibraryItemMetadata(item);
  const hasFoot = Boolean(seconds) || versions > 1;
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
        "absolute inset-0 rounded-[var(--tile-corner,14px)] outline-none",
        keyboard &&
          "focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background",
        ticked && "ring-3 ring-foreground",
        picking && "z-20",
        large && "cursor-zoom-in",
      )}
    />
  );
  const plays = large && media === "video";
  const metadataOverlay = !sound ? (
    <MediaMetadataOverlay
      model={itemMeta.model}
      quant={itemMeta.quant}
      createdAt={itemMeta.createdAt}
      locale={locale}
      visible={showMetadata}
      className={
        plays
          ? "top-2.5 left-1/2 z-10 -translate-x-1/2 max-w-[min(24rem,calc(100%-10rem))]"
          : large
            ? "bottom-3 left-3 z-10 max-w-[min(28rem,calc(100%-1.5rem))]"
            : hasFoot
              ? "bottom-10 left-2.5 z-10 max-w-[calc(100%-1.25rem)]"
              : "bottom-2.5 left-2.5 z-10 max-w-[calc(100%-3.25rem)]"
      }
    />
  ) : null;
  const star = (
    <TileButton
      tabIndex={tabIndex}
      label={favorite ? "Remove from favorites" : "Add to favorites"}
      icon={StarPointedIcon}
      filled={favorite}
      onClick={() =>
        void setFavorites(
          tileMembers(item, useLibraryStore.getState().items).map(
            ({ id }) => id,
          ),
          !favorite,
        )
      }
      className={cn(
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
      <div className="absolute inset-0 overflow-hidden rounded-[var(--tile-corner,14px)] bg-muted">
        {large && <SingleMedia item={item} />}
        {sound && !large && (
          <SoundTile item={item} showMetadata={showMetadata} locale={locale} />
        )}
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
        {media === "video" && hovered && !large && <HoverClip item={item} />}
      </div>
      {!plays && open}
      {metadataOverlay}
      {picking ? (
        <>
          <TileTick ticked={ticked} />
          <TileFoot seconds={seconds} count={versions} />
        </>
      ) : (
        <>
          <span
            className={cn(
              large ? TOP_SHADE : TILE_SHADE,
              menuOpen ? "opacity-100" : ON_HOVER,
            )}
          />
          {!large && (
            <TileDot
              label={`Select: ${name || media}`}
              tabIndex={tabIndex}
              onPick={(event) => onPick(item, event)}
              className={DOT_ON_HOVER}
            />
          )}
          {sound && (
            <LibraryRecordPlay
              item={item}
              tabIndex={tabIndex}
              className="absolute bottom-3.5 left-3.5 size-10 opacity-100! bg-white text-black shadow-sm focus-visible:ring-white focus-visible:ring-offset-0"
            />
          )}
          <span
            className={cn(
              "pointer-events-none absolute left-2.5 top-2.5 flex items-center gap-1 @max-[13rem]/tile:group-hover/tile:hidden",
              "transition-transform motion-reduce:transition-none",
              favorite
                ? "translate-x-8 translate-y-1 pointer-coarse:translate-x-8"
                : "group-hover/tile:translate-y-1 group-data-[keyboard]/tile:translate-y-1 pointer-coarse:translate-none",
              action
                ? "group-hover/tile:translate-x-17 group-data-[keyboard]/tile:translate-x-17"
                : "group-hover/tile:translate-x-8 group-data-[keyboard]/tile:translate-x-8",
            )}
          >
            {item.media?.draft && <span className={TILE_NOTE}>Draft</span>}
            {item.unfinished && (
              <span className={TILE_NOTE}>{t("imageEdit.unfinished")}</span>
            )}
          </span>
          <div className="absolute top-2 right-2 flex items-center gap-1">
            {plays && (
              <TileButton
                label="Open"
                icon={ArrowExpand01Icon}
                onClick={() => useCreateView.getState().setViewing(item.id)}
                className={ON_HOVER}
              />
            )}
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
                className={cn(
                  TILE_BUTTON,
                  "pointer-coarse:bg-black/45 [&_svg]:size-5!",
                )}
              />
            </span>
          </div>
          {!large && (
            <TileFoot seconds={seconds} count={versions} className={ON_HOVER} />
          )}
          <div className="pointer-events-none absolute top-2 left-2 flex items-center gap-1 *:pointer-events-auto">
            {star}
            {action && (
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

function SoundTile({
  item,
  showMetadata,
  locale,
}: { item: LibraryItem; showMetadata: boolean; locale: string }) {
  const items = useLibraryStore((s) => s.items);
  const all = useMemo(() => members(item, items), [item, items]);
  const playback = usePlaybackOf(item.id);
  const [box, sound] = useSeenSound(item);
  const length = item.audio?.durationS ?? item.media?.durationS ?? sound?.seconds ?? null;
  const meta = getLibraryItemMetadata(item);
  const modelLabel = formatMediaModelName(meta.model, meta.quant);
  const timeLabel = formatMediaTimestamp(meta.createdAt, locale);
  const hasMetadata = showMetadata && Boolean(modelLabel || timeLabel);
  return (
    <span ref={box} className="absolute inset-0 block text-white">
      <ClipArt item={item} size="fill" plain={true} />
      <span className="absolute inset-0 bg-linear-to-t from-black/55 via-black/15 to-black/5" />
      <Wave
        sound={sound}
        length={length}
        loaded={playback !== "off"}
        playing={playback === "playing"}
        height={64}
        name={recordTitle(item)}
        className="absolute! inset-x-4 top-[38%] -translate-y-1/2 [&>div:first-child]:opacity-55!"
      />
      <span
        className={cn(
          "absolute inset-x-0 bottom-0 grid content-center pl-16.5 pr-10 text-left",
          hasMetadata ? "h-20" : "h-17",
        )}
      >
        <span className="truncate text-ui-14 font-medium leading-5">{recordTitle(item)}</span>
        <span className="truncate text-ui-12 leading-4 tabular-nums text-white/80">
          {[recordKind(item, all), length && clockText(length)].filter(Boolean).join(" · ")}
        </span>
        {hasMetadata && (
          <span
            data-testid="media-metadata-overlay"
            className="flex min-w-0 items-center gap-1 text-ui-11 leading-4 text-white/75"
          >
            {modelLabel && (
              <span className="min-w-0 truncate" title={meta.model || modelLabel}>
                {modelLabel}
              </span>
            )}
            {modelLabel && timeLabel && (
              <span aria-hidden="true" className="shrink-0">
                ·
              </span>
            )}
            {timeLabel && (
              <span className="shrink-0 tabular-nums" title={timeLabel}>
                {timeLabel}
              </span>
            )}
          </span>
        )}
      </span>
    </span>
  );
}

const WAITING = [1, 16 / 9, 2 / 3, 1, 4 / 3, 1, 3 / 4, 16 / 9, 1, 4 / 3];

function WaitingTiles({ width, count }: { width: number; count: number }) {
  return (
    <div aria-hidden="true" className="create-wait relative">
      {columnSpots(WAITING, width, count, GAP).map((spot, index) => (
        <div
          // biome-ignore lint/suspicious/noArrayIndexKey: fixed tiles
          key={index}
          style={{ ...spot }}
          className="absolute rounded-[var(--tile-corner,14px)] bg-muted"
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
  press: (event: MouseEvent<HTMLElement>) => boolean;
  onPick: (event: MouseEvent<HTMLElement>) => void;
}

export function ExampleTile({
  example,
  active,
  stop = true,
  onUse,
  toolStart,
  pick,
  large = false,
}: {
  example: WallExample;
  active: boolean;
  stop?: boolean;
  pick?: ExamplePick;
  onUse: (example: WallExample, use: ExampleUse) => void;
  toolStart?: ToolStart;
  large?: boolean;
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
        className="size-full rounded-[var(--tile-corner,14px)] bg-muted object-cover"
      />
      <button
        type="button"
        tabIndex={tabIndex}
        data-open=""
        aria-label={picking ? `Select: ${example.name}` : example.name}
        aria-pressed={picking ? pick.ticked : undefined}
        onClick={(event) => {
          if (pick?.press(event)) return;
          setViewing(exampleKey(example));
        }}
        className={cn(
          "absolute inset-0 cursor-pointer rounded-[var(--tile-corner,14px)] outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background",
          large && "cursor-zoom-in",
          picking && "z-20",
          picking && pick.ticked && "ring-3 ring-foreground",
        )}
      />
      {picking && <TileTick ticked={pick.ticked} />}
      {!picking && (
        <span
          className={cn(
            large ? TOP_SHADE : TILE_SHADE,
            menuOpen ? "opacity-100" : ON_HOVER,
          )}
        />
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
      {!toolStart && <TileFoot count={versions} />}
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
          filled={star.favorite}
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

type PressTile = (
  id: string,
  event: MouseEvent<HTMLElement>,
  onDot?: boolean,
) => boolean;

const WallExampleTile = memo(function WallExampleTile({
  example,
  picking,
  ticked,
  onPress,
  ...tile
}: {
  example: WallExample;
  active: boolean;
  stop: boolean;
  picking: boolean;
  ticked: boolean;
  onPress: PressTile;
  onUse: (example: WallExample, use: ExampleUse) => void;
  toolStart?: ToolStart;
}) {
  const id = exampleKey(example);
  return (
    <ExampleTile
      {...tile}
      example={example}
      pick={{
        on: picking,
        ticked,
        press: (event) => onPress(id, event),
        onPick: (event) => void onPress(id, event, true),
      }}
    />
  );
});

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
  const download = useContext(WallDownload);
  const all = useLibraryStore((s) => s.items);
  const status = useLibraryStore((s) => s.status);
  const refresh = useLibraryStore((s) => s.refresh);
  const favorites = useLibraryFavoritesStore((s) => s.ids);
  const tab = useCreateView((s) => s.favorites);
  const favoriteKind = useCreateView((s) => s.favoriteKind);
  const setFavoriteKind = useCreateView((s) => s.setFavoriteKind);
  const origin = useCreateView((s) =>
    originOn(kind, s.origin),
  );
  const starred = useCreateView((s) => s.starred) || tab;
  const showNew = useCreateView((s) => s.showNew);
  const tileHeight = useCreateView((s) => s.tileHeight);
  const rounded = useCreateView((s) => s.rounded);
  const picked = useCreateView((s) => s.picked);
  const setPicked = useCreateView((s) => s.setPicked);
  const setViewing = useCreateView((s) => s.setViewing);
  const one: SingleKind = kind === "audio" ? "image" : kind;
  const mixed = useOnlyFavorites();
  const single =
    useCreateView((s) => kind !== "audio" && s.single[kind]) &&
    !(toolStart || mixed);
  const asked = useCreateView((s) => s.subject[one]);
  const setSubject = useCreateView((s) => s.setSubject);
  const viewing = useCreateView((s) => s.viewing);
  const sort = useCreateView((s) => s.sorts[kind]);
  const inOwnOrder = isNewestFirst(sort);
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
    };
  }, [active, refresh]);

  useLeaveFavorites(active && kind !== "audio");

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
  const runs = useCreateView((s) => (kind === "audio" ? 0 : s.runs[kind]));
  const pressed = useRef(runs);
  const awaited = useRef(false);
  const byPress = useRef(false);
  const [arrived, setArrived] = useState<string | null>(null);
  useLayoutEffect(() => {
    if (pressed.current === runs) return;
    pressed.current = runs;
    awaited.current = true;
    if (active) showNew();
    setSubject(one, null);
    scroller.current?.scrollTo({ top: 0, behavior: "smooth" });
  }, [runs, active, showNew, setSubject, one]);
  useLayoutEffect(() => {
    const last = lastRunning.current;
    lastRunning.current = running;
    if (running.length > last.length) {
      before.current = new Set(useLibraryStore.getState().items.map(({ id }) => id));
      setNews(making(kind, running.length));
      setSettling([]);
      const open = lastShown.current?.id;
      if (!awaited.current && open && useCreateView.getState().subject[one] === null)
        setSubject(one, open);
      byPress.current = awaited.current;
      awaited.current = false;
    } else if (running.length < last.length && active) {
      setSettling(last.filter(({ id }) => !running.some((tile) => tile.id === id)));
      const press = running.length === 0 ? pressed.current : null;
      const own = byPress.current;
      void refresh().finally(() => {
        setSettling([]);
        const { items } = useLibraryStore.getState();
        const made = items.filter(
          ({ id }) => !before.current.has(id) && wallMedia(id) === kind,
        );
        setNews(ready(kind, made.map(wallName)));
        const { single: onlyOne, subject: shownOne, sorts } = useCreateView.getState();
        if (own && press === pressed.current && !isNewestFirst(sorts[kind]))
          setArrived(finishedItem(items, before.current, kind)?.id ?? null);
        const followed =
          shownOne[one] === null || last.some(({ id }) => id === shownOne[one]);
        if (press === pressed.current && onlyOne[one] && followed)
          setSubject(one, finishedItem(items, before.current, kind)?.id ?? null);
        before.current = new Set(items.map(({ id }) => id));
        land(true);
      });
    }
  }, [running, active, refresh, setSubject, kind, one, land]);
  const pending = useMemo(
    () => (settling.length > 0 ? [...running, ...settling] : running),
    [running, settling],
  );

  const watchedTile = watched && (watched.last ?? pending[0] ?? lastTile.current);

  const scrollTop = useRef(0);
  // biome-ignore lint/correctness/useExhaustiveDependencies: the wall comes back from the one picture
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
      setView({
        width,
        height: element.clientHeight,
        top: element.scrollTop,
      });
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, [active, single]);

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
  const removed = (examples ?? [])
    .map(({ id }) => id)
    .filter((id) => marks[id] === "removed");
  const rests = useRests(active, items.length > 0);
  const none = items.length === 0 && !rests;
  const forTool = Boolean(toolStart);
  const offered = useMemo(() => {
    if (!examples || !marked || status !== "ready") return;
    const kept = examples.filter(({ id }) => marks[id] !== "removed");
    const plain = origin === "all" && query.trim() === "";
    let some: readonly WallExample[] = [];
    if (forTool) some = none ? kept : [];
    else if (starred && plain && (favoriteKind ?? "image") === "image")
      some = kept.filter(({ id }) => marks[id] === "starred");
    else if (none && !narrowed) some = kept;
    if (some.length === 0) return;
    return forTool
      ? some
      : inOrder(some, sort, ({ name }) => name, ({ bytes }) => bytes);
  }, [
    examples,
    status,
    marked,
    marks,
    origin,
    query,
    forTool,
    starred,
    favoriteKind,
    none,
    narrowed,
    sort,
  ]);
  const tiles = useMemo(() => {
    const own = stacks.map((stack) => ({ stack, example: null }));
    const lent = (offered ?? []).map((example) => ({ stack: null, example }));
    if (own.length === 0 || lent.length === 0) return [...own, ...lent];
    if (sort.by === "updated")
      return sort.ascending ? [...lent, ...own] : [...own, ...lent];
    return inOrder(
      [...own, ...lent],
      sort,
      (one) => (one.stack ? wallName(one.stack.item) : one.example.name),
      (one) =>
        one.stack ? sizeOf(tileMembers(one.stack.item, all)) : one.example.bytes,
    );
  }, [stacks, offered, sort, all]);
  const places = useMemo(
    () =>
      tiles.map(({ stack, example }) =>
        stack ? stack.item.id : exampleKey(example),
      ),
    [tiles],
  );
  useEffect(() => {
    if (!active) return;
    const now = kept(picked, places);
    const over = places.length === 0 || now.ids.size === 0;
    if (picked.on && over) setPicked(NO_SELECTION);
    else if (now !== picked) setPicked(now);
  }, [active, picked, places, setPicked]);
  useEffect(
    () => (active ? () => setPicked(NO_SELECTION) : undefined),
    [active, setPicked],
  );
  const navigate = useNavigate();
  const handed = { action, onEnhance, menuItems, onExample, toolStart, places };
  const page = useRef(handed);
  page.current = handed;
  // Stable, or every tile redraws on each progress tick.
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
  const takeExample = useCallback(
    (example: WallExample, use: ExampleUse) =>
      page.current.onExample?.(example, use),
    [],
  );
  const pickOne = useCallback(
    (id: string) => setSubject(one, id),
    [setSubject, one],
  );
  const leaveOne = useCallback(
    () => useCreateView.getState().setSingle(one, false),
    [one],
  );
  const toolLabel = toolStart?.label;
  const toolIcon = toolStart?.icon;
  const tileTool = useMemo(
    () =>
      toolLabel !== undefined && toolIcon
        ? {
            label: toolLabel,
            icon: toolIcon,
            onPick: (example: WallExample) =>
              page.current.toolStart?.onPick(example),
          }
        : undefined,
    [toolLabel, toolIcon],
  );
  const pick = useCallback<PressTile>(
    (id, event, onDot = false) => {
      const { picked: now } = useCreateView.getState();
      // Safari does not focus a clicked button.
      event.currentTarget.focus();
      if (event.shiftKey)
        setPicked(extended(now, id, page.current.places, null));
      else if (onDot || now.on || event.metaKey || event.ctrlKey)
        setPicked(toggled(now, id));
      else return false;
      return true;
    },
    [setPicked],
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
  useGalleryKeys(active && !single, scroller, {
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
    () => inOwnOrder && new Set(order.map(wallMedia)).size === 1,
    [order, inOwnOrder],
  );
  const moving = useRef(false);
  const move = useCallback((id: string, afterId: string | null) => {
    const stack = stacks.find(({ item }) => item.id === id);
    if (!stack || moving.current) return;
    moving.current = true;
    void moveOnWall(tileMoves(stack, afterId, all)).finally(() => {
      moving.current = false;
    });
  }, [stacks, all]);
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
      move(from, rest[at - 1] ?? null);
    },
  });

  const shown = narrowed ? NONE : pending;
  const pendingRatios = shown.map((tile) => tile.ratio).join();
  const spots = useMemo(() => {
    const ratios = pendingRatios.split(",").filter(Boolean).map(Number);
    const all = [
      ...ratios,
      ...tiles.map(({ stack, example }) =>
        stack ? wallRatio(stack.item) : example.size[0] / example.size[1],
      ),
    ];
    const count = columnCount(tileHeight, TILE_HEIGHT.initial, view.width);
    return columnSpots(all, view.width, count, GAP);
  }, [pendingRatios, tiles, view.width, tileHeight]);
  const [used, setUsed] = useState<string | null>(null);

  useLayoutEffect(() => {
    const spot = arrived && spots[places.indexOf(arrived) + shown.length];
    if (!spot || !places.includes(arrived)) return;
    setArrived(null);
    scroller.current?.scrollTo({ top: Math.max(0, spot.top - 40), behavior: "smooth" });
  }, [arrived, places, spots, shown.length]);

  const entries = useMemo(
    () => ({ pending: shown, stacks, examples: offered ?? [] }),
    [shown, stacks, offered],
  );
  const lastShown = useRef<{ id: string; line: readonly string[] } | null>(null);
  const beside =
    single && shown.length === 0 && singleSubject(entries, asked) !== asked
      ? besideTheGone(entries, lastShown.current)
      : null;
  const subject = single ? (beside ?? singleSubject(entries, asked)) : null;
  useEffect(() => {
    if (beside) setSubject(one, beside);
    const running = shown.some(({ id }) => id === subject);
    lastShown.current =
      subject && !running ? { id: subject, line: singleLine(entries, subject) } : null;
  }, [beside, subject, entries, shown, one, setSubject]);
  useEffect(() => {
    if (!(active && single && viewing)) return;
    const example = exampleOf(offered, viewing);
    setSubject(one, example ? exampleKey(example) : viewing);
  }, [active, single, viewing, offered, one, setSubject]);
  const stopAt = Math.max(
    shown.length,
    tabStop(
      spots,
      view.top,
      view.height,
      places.indexOf(used ?? "") + shown.length,
    ),
  );
  const nothing = none && shown.length === 0 && !offered;
  const waiting =
    nothing &&
    status !== "error" &&
    (status !== "ready" || Boolean(examples && !marked));
  const filled = active && !single && !nothing && !waiting;
  useLayoutEffect(() => {
    if (!filled) return;
    const page = scroller.current?.closest("[data-media-rail-root]");
    page?.setAttribute("data-filled", "");
    return () => page?.removeAttribute("data-filled");
  }, [filled]);

  const drawOne = () => {
    const tile = shown.find(({ id }) => id === subject);
    const example = exampleOf(offered, subject);
    const item = stacks
      .flatMap(({ versions }) => versions)
      .find(({ id }) => id === subject);
    return (
      <SingleStage
        active={active}
        kind={one}
        entries={entries}
        subject={subject}
        ratio={
          tile?.ratio ??
          (example ? example.size[0] / example.size[1] : item ? wallRatio(item) : 1)
        }
        width={
          example?.size[0] ??
          (item && wallMedia(item.id) === "image" ? item.media?.width : undefined) ??
          undefined
        }
        onPick={pickOne}
        onExample={onExample && takeExample}
        onLeave={leaveOne}
        onMove={sortable ? move : null}
        onRemove={() => {
          if (example) void removeExample(example.id);
          else if (item) void deleteFromWall(tileMembers(item, all));
        }}
      >
        {tile ? (
          <PendingTile tile={tile} onOpen={watch} />
        ) : example ? (
          <ExampleTile
            example={example}
            active={active}
            large={true}
            onUse={onExample as NonNullable<typeof onExample>}
          />
        ) : item ? (
          <WallTile
            item={item}
            large={true}
            versions={1}
            favorite={
              favorites.has(item.id) || groups.has(item.audio?.groupId ?? "")
            }
            picking={false}
            ticked={false}
            active={active}
            stop={true}
            fresh={false}
            tileAction={tileAction}
            onPress={press}
            onPick={pickOnDot}
            menuItems={tileMenu}
          />
        ) : null}
      </SingleStage>
    );
  };

  return (
    <div
      className={cn(
        "relative flex min-h-0 flex-1 flex-col",
        kind === "image" && (single || !rounded) && "[--tile-corner:0px]",
      )}
      data-gallery-pane=""
    >
      <output className="sr-only">{news}</output>
      {single && !nothing ? drawOne() : single && waiting ? <SingleWaiting /> : (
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
                : favoriteKind
                  ? `No favorite ${FILES[favoriteKind]} yet.`
                : starred
                  ? "Star anything you like and it shows up here."
                  : "Nothing here yet."}
              <Button
                type="button"
                variant="outline"
                onClick={() =>
                  favoriteKind && !query.trim() ? setFavoriteKind(null) : showNew()
                }
              >
                {favoriteKind && !query.trim() ? "Show all favorites" : "Show everything"}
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
                const at = tiles[index - shown.length];
                const example = at?.example;
                const item = at?.stack?.item;
                if (example)
                  return (
                    <li
                      key={example.src}
                      className="absolute"
                      style={style}
                      data-wall-id={exampleKey(example)}
                    >
                      <WallExampleTile
                        example={example}
                        active={active}
                        stop={index === stopAt}
                        picking={picked.on}
                        ticked={picked.ids.has(exampleKey(example))}
                        onPress={pick}
                        onUse={takeExample}
                        toolStart={tileTool}
                      />
                    </li>
                  );
                return (
                  <li
                    key={tile?.id ?? item?.id}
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
                    {tile && <PendingTile tile={tile} onOpen={watch} />}
                    {item && (
                      <WallTile
                        item={item}
                        versions={at.stack?.versions.length ?? 1}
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
            {offered && shown.length === 0 && !tab && empty}
          </>
        )}
      </div>
      )}
      {watchedTile && active && (
        <ViewerPlace>
          <RunViewer
            tile={watchedTile}
            noun={one}
            keepRailRoom={items.length > 0}
            onClose={() => setWatched(null)}
          />
        </ViewerPlace>
      )}
      {offered && onExample && active && (
        <ViewerPlace>
          <ExampleViewer
            examples={offered}
            onUse={onExample}
            toolStart={toolStart}
          />
        </ViewerPlace>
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
            onDownload={() => void (download ?? downloadLibraryItems)(pickedItems, pickedExamples)}
            onJoin={
              pickedExamples.length === 0 && canJoin(pickedItems)
                ? () => {
                    joinItems(pickedItems);
                    setPicked(NO_SELECTION);
                  }
                : undefined
            }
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
