// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useTimeFormat } from "@/lib/time-format";
import { Checkbox } from "@/components/ui/checkbox";
import { useLocale, useT } from "@/i18n";
import { useBuilt } from "@/lib/build-later";
import { intoColumns, tileRatio } from "@/lib/masonry";
import { cn } from "@/lib/utils";
import { FolderClosedIcon } from "@/lib/folder-icons";
import { PauseIcon } from "@/lib/media-control-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, type RefObject, memo, useMemo, useRef, useState } from "react";
import type { LibraryFolder, LibraryItem } from "../api";
import { audioSummary } from "../audio-items";
import { toggleLibraryAudio, useLibraryAudioPlaying } from "../audio-playback";
import {
  KIND_ICONS,
  KIND_ICON_CLASS,
  fileKind,
  hasThumbnail,
} from "../file-kind";
import { streamsPreview } from "../file-name";
import { currentDay, formatCardTime, formatItemCount } from "../format";
import { useSeen } from "@/hooks/use-seen";
import { useColumnCount, useLibraryThumbnail } from "../hooks";
import { type LibraryTarget, useLibraryActions } from "../actions-context";
import { CARD_COLUMNS, PICTURE_COLUMNS, useLibrarySettingsStore } from "../settings-store";
import { CARD_MIN_HEIGHT, CARD_SHADOW, GLASS_CONTROL, GLASS_SURFACE, OVERLAY_CONTROL, RAISED_SURFACE, SELECTED_TINT } from "../surface";
import { useCardSelection } from "./card-selection";
import { LibraryActionsMenu } from "./library-actions";
import { PlayIcon } from "@/lib/play-icon";

export const CARD_SURFACE = cn(
  RAISED_SURFACE,
  CARD_SHADOW,
  "group-hover/library-card:bg-neutral-100 group-hover/library-card:shadow-none dark:group-hover/library-card:bg-accent/60",
);

export function KindIcon({ item, className }: { item: LibraryItem; className?: string }) {
  const kind = fileKind(item);
  return (
    <HugeiconsIcon
      icon={KIND_ICONS[kind]}
      strokeWidth={1.5}
      className={cn(KIND_ICON_CLASS[kind], className, kind === "model" && "scale-95")}
    />
  );
}

export const CARD_ICON_CLASS = "size-6.5";
const LARGE_CARD_ICON_CLASS = "size-7.5";

function cardIconClass(item: LibraryItem): string {
  const kind = fileKind(item);
  return kind === "audio" || kind === "code" || kind === "web" ? LARGE_CARD_ICON_CLASS : CARD_ICON_CLASS;
}

const loadedRatios = new Map<string, number>();

export function cardRatio(item: LibraryItem): number {
  if (!hasThumbnail(item) || fileKind(item) !== "image") return 1;
  const { width, height } = item.media ?? {};
  return width && height ? width / height : (loadedRatios.get(item.id) ?? 1);
}

function ImageThumb({
  item,
  className,
  square = false,
}: {
  item: LibraryItem;
  className?: string;
  square?: boolean;
}) {
  const holder = useRef<HTMLDivElement>(null);
  const { url, failed } = useLibraryThumbnail(item, useSeen(holder));
  const [ratio, setRatio] = useState<number | null>(null);
  const loaded = ratio !== null;
  const shape = ratio ?? cardRatio(item);
  const [brokenUrl, setBrokenUrl] = useState<string | null>(null);
  if (failed || (url !== null && url === brokenUrl)) {
    return (
      <div className={cn("flex aspect-square items-center justify-center", className)}>
        <KindIcon item={item} className="h-auto w-1/5 max-w-7" />
      </div>
    );
  }
  return (
    <div
      ref={holder}
      className={cn("relative overflow-hidden", square && "aspect-square", className)}
      style={
        square ? { minHeight: CARD_MIN_HEIGHT } : { aspectRatio: tileRatio(shape) }
      }
    >
      {!loaded && <div className="absolute inset-0 animate-pulse bg-muted" />}
      {url && (
        <img
          src={url}
          alt={item.name}
          draggable={false}
          onLoad={(event) => {
            const { naturalWidth, naturalHeight } = event.currentTarget;
            const next = naturalHeight > 0 ? naturalWidth / naturalHeight : 1;
            loadedRatios.set(item.id, next);
            setRatio(next);
          }}
          onError={() => setBrokenUrl(url)}
          className={cn(
            "absolute inset-0 block size-full object-cover",
            !loaded && "opacity-0",
            shape < tileRatio(shape) && "object-top",
          )}
        />
      )}
      {loaded && fileKind(item) === "video" && (
        <span className="pointer-events-none absolute inset-0 m-auto flex aspect-square w-1/4 max-w-10 items-center justify-center rounded-full bg-white/30 text-white backdrop-blur-md dark:bg-black/40">
          <PlayIcon strokeWidth={2} className="size-1/2 [&_path]:fill-current" />
        </span>
      )}
    </div>
  );
}

function CardFrame({
  selectKey,
  onOpen,
  menu,
  children,
  className,
  label,
  glass = false,
  control,
}: {
  selectKey: string;
  onOpen: () => void;
  menu: ReactNode;
  children: ReactNode;
  className?: string;
  label: string;
  glass?: boolean;
  control?: ReactNode;
}) {
  const t = useT();
  const select = useCardSelection(selectKey);
  const { selected = false, selecting = false } = select ?? {};
  return (
    <div className="group/library-card has-[:focus-visible]:[--card-time-opacity:1] relative">
      <button
        type="button"
        aria-label={label}
        aria-pressed={select && selecting ? selected : undefined}
        onClick={
          select && selecting ? (event) => select.toggle(event.shiftKey) : onOpen
        }
        className={cn(
          "block w-full overflow-hidden rounded-2xl text-left outline-none transition focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background",
          selected && "ring-2 ring-foreground",
          className,
          selected && SELECTED_TINT,
        )}
      >
        {children}
      </button>
      {select && (
        <Checkbox
          checked={selected}
          // onClick to read shift.
          onClick={(event) => {
            event.preventDefault();
            select.toggle(event.shiftKey);
          }}
          aria-label={t("library.selectItem", { name: label })}
          className={cn(
            OVERLAY_CONTROL,
            "absolute rounded-full border-0 opacity-0 transition-opacity group-hover/library-card:opacity-100 focus-visible:opacity-100 data-checked:bg-white data-checked:text-foreground dark:data-checked:bg-neutral-200 dark:data-checked:text-neutral-900",
            // On pictures it sits where the gallery has it.
            glass ? "left-4 top-4 size-4 [&_svg]:size-2.5" : "bottom-4 right-4 size-5 [&_svg]:size-3.5",
            glass && GLASS_CONTROL,
            // The hover outline is lost on a dimmed selected card, so a checked one draws it darker.
            glass && "data-checked:ring-neutral-300",
            selected && "opacity-100",
          )}
        />
      )}
      {control}
      <div className="absolute right-2 top-2">{menu}</div>
    </div>
  );
}

function PlayButton({ item }: { item: LibraryItem }) {
  const t = useT();
  const playing = useLibraryAudioPlaying(item.id);
  return (
    <button
      type="button"
      aria-label={t(playing ? "library.audio.pause" : "library.audio.play", { name: item.name })}
      aria-pressed={playing}
      onClick={() => void toggleLibraryAudio(item)}
      className={cn(
        OVERLAY_CONTROL,
        "absolute bottom-3 left-4 flex size-7 items-center justify-center rounded-full text-foreground outline-none transition-colors hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring dark:hover:bg-neutral-600",
      )}
    >
      {playing ? (
        <HugeiconsIcon
          icon={PauseIcon}
          strokeWidth={2}
          className="size-3.5 [&_path]:fill-current"
        />
      ) : (
        <PlayIcon strokeWidth={2} className="size-3.5 [&_path]:fill-current" />
      )}
    </button>
  );
}

/** Moves over for the selection dot. */
function UnfinishedMark({ selectKey }: { selectKey: string }) {
  const t = useT();
  const selected = useCardSelection(selectKey)?.selected;
  return (
    <span
      title={t("imageEdit.unfinishedHint")}
      className={cn(
        GLASS_SURFACE,
        "absolute top-2 left-2 inline-flex h-6 items-center rounded-full px-2 text-ui-12 leading-none transition-transform group-hover/library-card:translate-x-8 group-hover/library-card:translate-y-1 motion-reduce:transition-none",
        selected && "translate-x-8 translate-y-1",
      )}
    >
      {t("imageEdit.unfinished")}
    </span>
  );
}

interface ItemCardProps {
  item: LibraryItem;
  menu?: boolean;
  square?: boolean;
}

export function ItemCard({ order = 0, ...card }: ItemCardProps & { order?: number }) {
  const placeholder = useRef<HTMLDivElement>(null);
  if (useBuilt(placeholder, order) === "built") return <BuiltItemCard {...card} day={currentDay()} />;
  return <div ref={placeholder} className="aspect-square" style={{ minHeight: CARD_MIN_HEIGHT }} />;
}

const BuiltItemCard = memo(function BuiltItemCard({
  item,
  menu = true,
  square: squareOverride,
}: ItemCardProps & { /** A card drawn yesterday is dated again. */ day: string }) {
  const t = useT();
  const locale = useLocale();
  useTimeFormat();
  const actions = useLibraryActions();
  const showTime = useLibrarySettingsStore((s) => s.showCardDates);
  const squareSetting = useLibrarySettingsStore((s) => s.imageLayout === "square");
  const square = squareOverride ?? squareSetting;
  const thumb = hasThumbnail(item);
  const playable = fileKind(item) === "audio" && streamsPreview(item.id, "audio");
  const summary = audioSummary(item).join(" · ");
  const caption = [summary, showTime ? formatCardTime(item.updatedAt, locale) : ""].filter(Boolean);
  const target = useMemo<LibraryTarget>(() => ({ kind: "item", item }), [item]);
  return (
    <CardFrame
      selectKey={`item:${item.id}`}
      label={item.name}
      onOpen={() => actions.openItem(item)}
      control={playable ? <PlayButton item={item} /> : undefined}
      menu={
        menu ? (
          <LibraryActionsMenu
            target={target}
            variant="overlay"
            className={thumb ? GLASS_CONTROL : undefined}
          />
        ) : null
      }
      glass={thumb}
      className={thumb ? cn("relative bg-muted", CARD_SHADOW) : CARD_SURFACE}
    >
      {thumb ? (
        <>
          <ImageThumb item={item} square={square || fileKind(item) !== "image"} />
          {item.unfinished && <UnfinishedMark selectKey={`item:${item.id}`} />}
          {showTime && (
            <span
              className={cn(
                GLASS_SURFACE,
                "pointer-events-none absolute bottom-2 left-2 inline-flex h-6 items-center rounded-full px-2 text-ui-12 leading-none opacity-[var(--card-time-opacity,0)] transition-opacity group-hover/library-card:opacity-100 pointer-coarse:opacity-100",
              )}
            >
              {formatCardTime(item.updatedAt, locale)}
            </span>
          )}
        </>
      ) : (
        <div
          className="grid aspect-square grid-cols-[minmax(0,1fr)] grid-rows-[auto_1fr_auto] px-5 pt-5 pb-3.5"
          style={{ minHeight: CARD_MIN_HEIGHT }}
        >
          <p className="line-clamp-2 min-h-[2.75em] break-all font-medium text-ui-13p5 leading-snug text-foreground">
            {item.name}
          </p>
          <div className="flex flex-col items-center before:flex-5 after:flex-7">
            <KindIcon item={item} className={cardIconClass(item)} />
          </div>
          {/* One line: a date that does not fit wraps onto a hidden second line. */}
          <p
            className={cn(
              "flex h-[1lh] flex-wrap overflow-hidden pr-6 text-ui-12 tabular-nums text-muted-foreground",
              playable && "pl-8",
            )}
          >
            {caption.map((part, index) => (
              <span key={part} className="truncate">
                {index > 0 && "\u00a0·\u00a0"}
                {part}
              </span>
            ))}
          </p>
        </div>
      )}
    </CardFrame>
  );
});

const FolderCard = memo(function FolderCard({
  folder,
  itemCount,
}: {
  folder: LibraryFolder;
  itemCount: number;
}) {
  const t = useT();
  const actions = useLibraryActions();
  const selectKey = `folder:${folder.id}`;
  const select = useCardSelection(selectKey);
  return (
    <div>
      <CardFrame
        selectKey={selectKey}
        label={folder.name}
        onOpen={() => actions.openFolder(folder.id)}
        menu={<LibraryActionsMenu target={{ kind: "folder", folder }} variant="overlay" />}
        className={CARD_SURFACE}
      >
        <div
          className="flex aspect-square items-center justify-center"
          style={{ minHeight: CARD_MIN_HEIGHT }}
        >
          {/* 4.4's folder draws smaller: 28px matches 4.1's at 26px. */}
          <HugeiconsIcon icon={FolderClosedIcon} strokeWidth={1.5} className="size-7" />
        </div>
      </CardFrame>
      <button
        type="button"
        // While selecting, the caption selects like the card above it rather than opening the folder.
        onClick={(event) =>
          select?.selecting ? select.toggle(event.shiftKey) : actions.openFolder(folder.id)
        }
        className="mt-2 block w-full px-1 text-left"
      >
        <p className="truncate font-medium text-ui-14 text-foreground">{folder.name}</p>
        <p className="text-ui-13 text-muted-foreground">{formatItemCount(itemCount, t)}</p>
      </button>
    </div>
  );
});

const CARD_ROW_GAP = "gap-y-6";
// gap-5 (Masonry), gap-x-5 (CardGrid) and gap-2 (pictures) at 100%.
const CARD_COLUMN_GAP_PX = 20;
const PICTURE_GAP_PX = 8;

function useCardColumns(container: RefObject<HTMLDivElement | null>, pictures = false): number {
  const { minWidth, max, wideMinWidth } = (pictures ? PICTURE_COLUMNS : CARD_COLUMNS)[
    useLibrarySettingsStore((s) => s.cardSize)
  ];
  const gap = pictures ? PICTURE_GAP_PX : CARD_COLUMN_GAP_PX;
  return useColumnCount(container, minWidth, max, gap, wideMinWidth);
}

const USUAL_CARD = { width: 250, gap: 20 };

export function Masonry<T>({
  items,
  getKey,
  render,
  ratio,
  pictures = false,
}: {
  items: T[];
  getKey: (item: T) => string;
  render: (item: T, index: number) => ReactNode;
  ratio?: (item: T) => number;
  pictures?: boolean;
}) {
  const container = useRef<HTMLDivElement>(null);
  const columns = useCardColumns(container, pictures);
  const square = useLibrarySettingsStore((s) => s.imageLayout === "square");
  const keys = items.map(getKey).join("\n");
  const spots = useMemo(
    () =>
      intoColumns(
        items.map((item) => USUAL_CARD.width / tileRatio(square ? 1 : (ratio?.(item) ?? 1))),
        columns,
        USUAL_CARD.gap,
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [keys, columns, square],
  );
  const buckets: [T, number][][] = Array.from({ length: columns }, () => []);
  items.forEach((item, index) => buckets[spots[index]!.column]!.push([item, index]));
  return (
    <div ref={container} className={cn("flex items-start", pictures ? "gap-2" : "gap-5")}>
      {buckets.map((bucket, column) => (
        <div key={column} className={cn("flex min-w-0 flex-1 flex-col", pictures ? "gap-y-2" : CARD_ROW_GAP)}>
          {bucket.map(([item, index]) => (
            <div key={getKey(item)}>{render(item, index)}</div>
          ))}
        </div>
      ))}
    </div>
  );
}

export function CardGrid({
  children,
  minRowHeight,
}: {
  children: ReactNode;
  minRowHeight?: string;
}) {
  const container = useRef<HTMLDivElement>(null);
  const columns = useCardColumns(container);
  return (
    <div
      ref={container}
      className={cn("grid gap-x-5", CARD_ROW_GAP)}
      style={{
        gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))`,
        gridAutoRows: minRowHeight ? `minmax(${minRowHeight}, auto)` : undefined,
      }}
    >
      {children}
    </div>
  );
}

export function FolderGrid({
  folders,
  counts,
}: {
  folders: LibraryFolder[];
  counts: Map<string, number>;
}) {
  return (
    <CardGrid>
      {folders.map((folder) => (
        <FolderCard key={folder.id} folder={folder} itemCount={counts.get(folder.id) ?? 0} />
      ))}
    </CardGrid>
  );
}

export function ItemTile({ item }: { item: LibraryItem }) {
  if (hasThumbnail(item)) {
    return (
      <div className="size-9 shrink-0 overflow-hidden rounded-md border border-border/60 bg-muted [&_img]:size-9 [&_img]:object-cover [&_img]:object-top">
        <ImageThumb item={item} square={true} />
      </div>
    );
  }
  return (
    <div className="flex size-9 shrink-0 items-center justify-center rounded-md border border-border/60">
      <KindIcon item={item} className="size-5" />
    </div>
  );
}
