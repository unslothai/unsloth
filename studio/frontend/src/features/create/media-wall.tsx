// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { FavouriteIcon, PauseIcon, PlayIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type ReactNode,
  memo,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import { Spinner } from "@/components/ui/spinner";
import {
  type LibraryItem,
  fetchLibraryStreamUrl,
} from "@/features/library/api";
import {
  stopLibraryAudio,
  toggleLibraryAudio,
  useLibraryAudioPlaying,
} from "@/features/library/audio-playback";
import { useLibraryFavoritesStore } from "@/features/library/favorites-store";
import {
  useLibraryAudioPeaks,
  useLibraryThumbnail,
} from "@/features/library/hooks";
import { useLibraryStore } from "@/features/library/store";
import { type GalleryKind, subscribeGalleryChanged } from "@/lib/gallery-flags";
import { cn } from "@/lib/utils";

import { useCreateView, wallScroll } from "./create-store";
import { wallItems, wallMedia, wallPrompt, wallRatio } from "./wall-items";
import { justifiedRows, visibleRows } from "./wall-layout";

/** A result still being made: it takes its place on the wall at once. */
export interface WallPending {
  id: string;
  ratio: number;
  label: string;
  /** 0 to 1; null while the run has not started counting. */
  progress: number | null;
  preview?: string;
}

const GAP = 8;
const TILE_ACTION =
  "pointer-events-auto h-7 w-fit rounded-full bg-white px-3 text-ui-12 font-medium text-black outline-none transition-opacity hover:opacity-90 focus-visible:ring-2 focus-visible:ring-white focus-visible:ring-offset-2 focus-visible:ring-offset-black";
const HOVER_PLAY_MS = 180;
const MAX_WAVE_BYTES = 12 * 1024 * 1024;
const GALLERY_KINDS: GalleryKind[] = ["images", "videos", "audio"];

const formatClock = (seconds: number) =>
  `${Math.floor(seconds / 60)}:${String(Math.round(seconds % 60)).padStart(2, "0")}`;

function PendingTile({ tile }: { tile: WallPending }) {
  return (
    <div
      data-testid="wall-pending"
      className="absolute inset-0 overflow-hidden rounded-2xl bg-muted"
    >
      {tile.preview ? (
        <img src={tile.preview} alt="" className="size-full object-cover" />
      ) : (
        <span className="absolute inset-0 animate-pulse bg-wash-10 motion-reduce:animate-none" />
      )}
      <div
        className={cn(
          "absolute inset-x-3.5 bottom-3 grid gap-1.5 text-ui-12 font-medium",
          tile.preview
            ? "text-white [text-shadow:0_1px_4px_rgb(0_0_0/0.6)]"
            : "text-foreground",
        )}
      >
        <span className="flex items-center gap-1.5 tabular-nums">
          {tile.progress === null && <Spinner className="size-3" />}
          {tile.label}
        </span>
        <span className="h-[3px] overflow-hidden rounded-full bg-current/25">
          <span
            className="block h-full rounded-full bg-current transition-[width] duration-300"
            style={{ width: `${Math.round((tile.progress ?? 0) * 100)}%` }}
          />
        </span>
      </div>
    </div>
  );
}

function HoverClip({ item }: { item: LibraryItem }) {
  const [src, setSrc] = useState<string | null>(null);
  // biome-ignore lint/correctness/useExhaustiveDependencies: one clip per hover; the item changes on every refresh
  useEffect(() => {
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

function AudioFace({ item }: { item: LibraryItem }) {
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
    <div className="absolute inset-0 flex flex-col justify-between gap-2 rounded-2xl bg-card p-3.5 ring-1 ring-border/60 transition-colors group-hover/tile:bg-muted">
      <div className="flex min-w-0 items-center gap-3 pr-16">
        <button
          type="button"
          aria-label={playing ? "Pause" : "Play"}
          aria-pressed={playing}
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
            {wallPrompt(item)}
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
            style={{ height: `${height * 100}%` }}
          />
        ))}
      </div>
      {seconds ? (
        <span className="self-end text-ui-12 tabular-nums text-muted-foreground">
          {formatClock(seconds)}
        </span>
      ) : null}
    </div>
  );
}

const WallTile = memo(function WallTile({
  item,
  favorite,
  onOpen,
  onUsePrompt,
  onEnhance,
  onFavorite,
  menu,
}: {
  item: LibraryItem;
  favorite: boolean;
  onOpen: (item: LibraryItem) => void;
  onUsePrompt?: (item: LibraryItem) => void;
  onEnhance?: (item: LibraryItem) => void;
  onFavorite: (item: LibraryItem) => void;
  menu?: ReactNode;
}) {
  const media = wallMedia(item.id);
  const visual = media !== "audio";
  const { url } = useLibraryThumbnail(item, visual);
  const [hovered, setHovered] = useState(false);
  const prompt = wallPrompt(item);
  const seconds = item.media?.durationS;
  return (
    <div
      className="group/tile absolute inset-0"
      onPointerEnter={(event) =>
        event.pointerType === "mouse" && setHovered(true)
      }
      onPointerLeave={() => setHovered(false)}
    >
      {visual ? (
        <div className="absolute inset-0 overflow-hidden rounded-2xl bg-muted">
          {url && (
            <img
              src={url}
              alt=""
              draggable={false}
              className="size-full object-cover"
            />
          )}
          {media === "video" && hovered && <HoverClip item={item} />}
          {media === "video" && seconds ? (
            <span className="absolute left-2.5 top-2.5 rounded-full bg-black/60 px-2 py-0.5 text-ui-11 font-medium tabular-nums text-white">
              {formatClock(seconds)}
            </span>
          ) : null}
          {item.media?.draft && (
            <span className="absolute left-2.5 top-2.5 rounded-full bg-black/60 px-2 py-0.5 text-ui-11 font-medium text-white">
              Draft
            </span>
          )}
          <span className="pointer-events-none absolute inset-0 bg-gradient-to-t from-black/75 via-black/0 via-60% opacity-0 transition-opacity group-focus-within/tile:opacity-100 group-hover/tile:opacity-100" />
        </div>
      ) : (
        <AudioFace item={item} />
      )}
      <button
        type="button"
        aria-label={`Open: ${prompt || media}`}
        onClick={() => onOpen(item)}
        className="absolute inset-0 rounded-2xl outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background"
      />
      {visual && (
        <div className="pointer-events-none absolute inset-x-3 bottom-3 grid gap-2 opacity-0 transition-opacity group-focus-within/tile:opacity-100 group-hover/tile:opacity-100">
          <p className="line-clamp-2 text-ui-13 leading-snug text-white">
            {prompt}
          </p>
          <span className="flex flex-wrap gap-1.5">
            {onEnhance && item.media?.draft && (
              <button
                type="button"
                title="Finish this draft at full size"
                onClick={() => onEnhance(item)}
                className={TILE_ACTION}
              >
                Enhance
              </button>
            )}
            {onUsePrompt && prompt && (
              <button
                type="button"
                onClick={() => onUsePrompt(item)}
                className={TILE_ACTION}
              >
                Use prompt
              </button>
            )}
          </span>
        </div>
      )}
      <div
        className={cn(
          "absolute right-2 top-2 flex items-center gap-1 transition-opacity",
          !favorite &&
            "opacity-0 focus-within:opacity-100 group-focus-within/tile:opacity-100 group-hover/tile:opacity-100 has-[[data-state=open]]:opacity-100 pointer-coarse:opacity-100",
        )}
      >
        <button
          type="button"
          aria-label={favorite ? "Remove from favorites" : "Add to favorites"}
          aria-pressed={favorite}
          onClick={() => onFavorite(item)}
          className={cn(
            "flex size-7 items-center justify-center rounded-full outline-none focus-visible:ring-2 focus-visible:ring-ring",
            visual
              ? "bg-black/45 text-white hover:bg-black/65"
              : "text-muted-foreground hover:bg-accent",
            favorite && (visual ? "text-rose-300" : "text-rose-500"),
          )}
        >
          <HugeiconsIcon
            icon={FavouriteIcon}
            strokeWidth={2}
            className={cn("size-3.5", favorite && "[&_path]:fill-current")}
          />
        </button>
        {menu}
      </div>
    </div>
  );
});

/** Every generated picture, clip and sound, newest first. All three Create pages show the same one. */
export function MediaWall({
  active,
  pending,
  onOpen,
  onUsePrompt,
  onEnhance,
  tileMenu,
  empty,
}: {
  active: boolean;
  pending: readonly WallPending[];
  onOpen: (item: LibraryItem) => void;
  onUsePrompt?: (item: LibraryItem) => void;
  onEnhance?: (item: LibraryItem) => void;
  /** The owning page's own menu; null for media another page owns. */
  tileMenu?: (item: LibraryItem) => ReactNode;
  empty: ReactNode;
}) {
  const all = useLibraryStore((s) => s.items);
  const status = useLibraryStore((s) => s.status);
  const refresh = useLibraryStore((s) => s.refresh);
  const favorites = useLibraryFavoritesStore((s) => s.ids);
  const setFavorite = useLibraryFavoritesStore((s) => s.setFavorite);
  const filter = useCreateView((s) => s.filter);
  const query = useCreateView((s) => s.query);
  const tileHeight = useCreateView((s) => s.tileHeight);
  const scroller = useRef<HTMLDivElement>(null);
  const [view, setView] = useState({ width: 0, height: 0, top: 0 });

  useEffect(() => {
    if (!active) return;
    void refresh();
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

  const running = pending.length;
  const wasRunning = useRef(0);
  useEffect(() => {
    if (running < wasRunning.current && active) void refresh();
    if (running > wasRunning.current)
      scroller.current?.scrollTo({ top: 0, behavior: "smooth" });
    wasRunning.current = running;
  }, [running, active, refresh]);

  useLayoutEffect(() => {
    const element = scroller.current;
    if (!element || !active) return;
    element.scrollTop = wallScroll.top;
    const measure = () => {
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

  const items = useMemo(
    () => wallItems(all, filter, query, favorites),
    [all, filter, query, favorites],
  );
  const shown = query.trim() === "" && filter !== "favorites" ? pending : [];
  // Progress ticks change `shown` but never its shape.
  const pendingRatios = shown.map((tile) => tile.ratio).join();
  const rows = useMemo(
    () =>
      justifiedRows(
        [
          ...pendingRatios.split(",").filter(Boolean).map(Number),
          ...items.map(wallRatio),
        ],
        view.width,
        tileHeight,
        GAP,
      ),
    [pendingRatios, items, view.width, tileHeight],
  );
  const last = rows[rows.length - 1];
  const nothing = items.length === 0 && shown.length === 0;
  const narrowed = filter !== "all" || query.trim() !== "";

  return (
    <div
      ref={scroller}
      data-testid="media-wall"
      onScroll={(event) => {
        const { scrollTop } = event.currentTarget;
        wallScroll.top = scrollTop;
        setView((prev) =>
          Math.abs(prev.top - scrollTop) < 40
            ? prev
            : { ...prev, top: scrollTop },
        );
      }}
      className="hover-scrollbar min-h-0 flex-1 overflow-y-auto overflow-x-hidden px-6 pt-1 pb-[calc(var(--create-dock-height,180px)+2.5rem)] max-sm:px-3"
    >
      {nothing ? (
        status === "loading" ? null : narrowed && all.length > 0 ? (
          <p className="pt-[18vh] text-center text-sm text-muted-foreground">
            {query.trim()
              ? "Nothing matches your search."
              : filter === "favorites"
                ? "Tap the heart on anything you like and it shows up here."
                : "Nothing here yet."}
          </p>
        ) : (
          empty
        )
      ) : (
        <ul
          className="relative"
          style={{ height: last ? last.top + last.height : 0 }}
        >
          {visibleRows(rows, view.top, view.height).flatMap((row) => {
            let left = 0;
            return row.widths.map((width, offset) => {
              const index = row.from + offset;
              const tile = shown[index];
              const item = items[index - shown.length];
              const style = { left, top: row.top, width, height: row.height };
              left += width + GAP;
              return (
                <li
                  key={tile?.id ?? item.id}
                  className="absolute"
                  style={style}
                >
                  {tile ? (
                    <PendingTile tile={tile} />
                  ) : (
                    <WallTile
                      item={item}
                      onOpen={onOpen}
                      onUsePrompt={onUsePrompt}
                      onEnhance={onEnhance}
                      favorite={favorites.has(item.id)}
                      onFavorite={(target) =>
                        void setFavorite(target.id, !favorites.has(target.id))
                      }
                      menu={tileMenu?.(item)}
                    />
                  )}
                </li>
              );
            });
          })}
        </ul>
      )}
    </div>
  );
}
