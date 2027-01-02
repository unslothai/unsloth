// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  BookOpen02Icon,
  Cancel01Icon,
  CleanIcon,
  Delete02Icon,
  Download01Icon,
  VolumeHighIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type CSSProperties, Fragment, type ReactNode, memo, useEffect, useMemo, useState } from "react";

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import { WallTileMenu } from "@/features/create";
import { useCreateView } from "@/features/create/create-store";
import { deleteFromWall } from "@/features/create/wall-actions";
import { downloadLibraryItems } from "@/features/library/actions";
import type { LibraryItem } from "@/features/library/api";
import { runSiblings } from "@/features/library/audio-items";
import {
  playTrack,
  toggleTrack,
  usePlaybackOf,
} from "@/features/library/audio-playback";
import { useLibraryFavoritesStore } from "@/features/library/favorites-store";
import { formatActivityTime } from "@/features/library/format";
import { useLibraryStore } from "@/features/library/store";
import { useMinuteClock } from "@/hooks/use-minute-clock";
import { useSteadyActions } from "@/hooks/use-steady-actions";
import { useLocale, useT } from "@/i18n";
import { formatDate } from "@/lib/intl-cache";
import { StopIcon } from "@/lib/media-control-icons";
import { extended, toggled } from "@/lib/strip-selection";
import { displayDay, useTimeFormat, useTimeZone } from "@/lib/time-format";
import { cn } from "@/lib/utils";
import type { AudioGalleryClip } from "../api";
import { formatSeconds } from "../components/waveform-peaks";
import type { RecordStep } from "../records/record-page";
import {
  isSplit,
  recordKind,
  recordTitle,
  recordTrack,
  voiceNamed,
} from "../records/use-record";
import { useElapsed } from "../records/clock";
import { type SimpleTool, isDesigned, toolOf } from "./jobs";
import {
  ANY_WAY,
  ArtPlay,
  type ArtSize,
  Cover,
  IconTile,
  LIST_HEAD,
  MENU_BUTTON,
  ROW,
  RowEnd,
  RowTick,
  SOFT,
  SmallButton,
  Voice,
  usePlainArt,
} from "./look";
import { iconOf } from "./tools";
import { useSeenSound } from "./item-wave";
import { Wave } from "./wave";

const PAGE = 40;

export interface Waiting {
  id: string;
  title: string;
  startedAt: number | null;
  status: string;
  onStop: (() => void) | null;
}

export const members = (item: LibraryItem, items: readonly LibraryItem[]) => {
  const run = runSiblings(items, item).filter(({ archived }) => !archived);
  return run.length > 1 ? run : [item];
};

const lengthOf = (item: LibraryItem) => item.audio?.durationS ?? item.media?.durationS ?? null;

export const voiceOf = (item: LibraryItem) =>
  (item.audio?.voiceName ? voiceNamed(item.audio.voiceName) : null) ??
  item.audio?.style ??
  item.audio?.groupId ??
  item.id;

const WITH_ICON = new Set<SimpleTool>(["music", "sounds", "separate", "clean"]);

export function ClipArt({
  item,
  size,
  plain = false,
}: {
  item: LibraryItem;
  size: ArtSize;
  plain?: boolean;
}) {
  const tool = toolOf(item);
  const seed = item.audio?.groupId ?? item.id;
  if (usePlainArt()) return <PlainArt item={item} size={size} yields={plain} />;
  if (tool === "music" || tool === "separate")
    return <Cover seed={seed} size={size} bare={plain} />;
  if (tool === "sounds" || tool === "clean")
    return (
      <IconTile
        icon={plain ? null : tool === "sounds" ? VolumeHighIcon : CleanIcon}
        seed={seed}
        size={size}
      />
    );
  if (size !== "fill" && ["story", "talk"].includes(item.audio?.role ?? ""))
    return (
      <span
        aria-hidden={true}
        className="relative block shrink-0"
        style={{ width: size, height: size }}
      >
        <Voice name={`${item.id} one`} letter={false} size={size * 0.7} className="absolute" />
        <Voice
          name={`${item.id} two`}
          letter={false}
          size={size * 0.7}
          className="absolute bottom-0 right-0 shadow-[0_0_0_2px_var(--background)]"
        />
      </span>
    );
  return <Voice name={voiceOf(item)} letter={!plain && Boolean(item.audio?.voiceName)} size={size} />;
}

function PlainArt({
  item,
  size,
  yields,
}: { item: LibraryItem; size: ArtSize; yields: boolean }) {
  const playing = usePlaybackOf(item.id) === "playing";
  const tool = toolOf(item);
  return (
    <IconTile
      icon={
        ["story", "talk"].includes(item.audio?.role ?? "")
          ? BookOpen02Icon
          : ((tool && iconOf(tool)) ?? VolumeHighIcon)
      }
      size={size}
      yields={yields}
      bare={yields && playing}
    />
  );
}

export const dayOf = (ts: number) => {
  const day = displayDay(ts);
  const midnight = (date: Date) => new Date(date).setHours(0, 0, 0, 0);
  const days = Math.round((midnight(displayDay(Date.now())) - midnight(day)) / 864e5);
  if (days <= 0) return "Today";
  if (days === 1) return "Yesterday";
  return formatDate(day, undefined, {
    weekday: days < 7 ? "long" : undefined,
    day: "numeric",
    month: "long",
  });
};

const plain = (text: string) => text.trim().replace(/\s+/g, " ").toLowerCase();

/** The library lists only the start of a long script. */
export function clipTexts(
  items: readonly LibraryItem[],
  clips: readonly Pick<AudioGalleryClip, "id" | "prompt">[],
): string[] {
  const scripts = new Map(clips.map(({ id, prompt }) => [`audio:${id}`, prompt]));
  return items.map((item) =>
    plain(
      [
        recordTitle(item),
        (item.media?.promptCut && scripts.get(item.id)) || item.media?.prompt,
        item.audio?.voiceName,
        item.audio?.style,
      ].join(" "),
    ),
  );
}

export function clipsFound(
  items: readonly LibraryItem[],
  texts: readonly string[],
  query: string,
) {
  const words = plain(query);
  return words ? items.filter((_, i) => texts[i].includes(words)) : items;
}

export function ClipList({
  items,
  found,
  waiting,
  name,
  steps,
  onOpen,
  openId,
  details,
  empty,
}: {
  items: readonly LibraryItem[];
  found: readonly LibraryItem[];
  waiting: readonly Waiting[];
  name: string;
  steps: (item: LibraryItem) => readonly RecordStep[];
  onOpen: (item: LibraryItem) => void;
  openId: string | null;
  details: ReactNode;
  empty: ReactNode;
}) {
  const query = useCreateView((state) => state.query);
  const byDay = useCreateView((state) => state.sorts.audio.by === "updated");
  const [shown, setShown] = useState(PAGE);
  const [clearing, setClearing] = useState<LibraryItem[] | null>(null);
  const library = useLibraryStore((state) => state.items);
  // biome-ignore lint/correctness/useExhaustiveDependencies: another search starts at the top
  useEffect(() => setShown(PAGE), [query]);
  const picked = useCreateView((state) => state.picked);
  const setPicked = useCreateView((state) => state.setPicked);
  const words = query.trim();
  const actions = useSteadyActions({
    open: onOpen,
    tick: (id: string, range: boolean) =>
      setPicked(
        range
          ? extended(picked, id, found.map((item) => item.id), null)
          : toggled(picked, id),
      ),
  });
  const t = useT();
  const locale = useLocale();
  const now = useMinuteClock();
  const clock = useTimeFormat();
  const zone = useTimeZone();
  const visible = useMemo(() => found.slice(0, shown), [found, shown]);
  // biome-ignore lint/correctness/useExhaustiveDependencies: the dates follow the clock and its settings
  const dates = useMemo(() => {
    const days = byDay ? visible.map(({ createdAt }) => dayOf(createdAt)) : [];
    return visible.map(({ createdAt }, i) => ({
      heading: days[i] === days[i - 1] ? null : days[i],
      time: formatActivityTime(createdAt, locale, t),
    }));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [visible, byDay, locale, t, now, clock, zone]);
  if (items.length === 0 && waiting.length === 0) return empty;
  const widest = visible.reduce((width, item) => Math.max(width, formatSeconds(lengthOf(item)).length), 0);
  const away = openId !== null && !visible.some(({ id }) => id === openId);
  return (
    <div className="grid min-w-0 content-start gap-1">
      {!picked.on && found.length > 0 && (
        <button
          type="button"
          aria-label="Delete all clips in this list"
          className={cn(SOFT, "justify-self-end text-muted-foreground hover:text-destructive")}
          onClick={() => setClearing(found.flatMap((item) => members(item, library)))}
        >
          <HugeiconsIcon icon={Delete02Icon} />
          Delete all
        </button>
      )}
      {clearing && (
        <AlertDialog open onOpenChange={(open) => !open && setClearing(null)}>
          <AlertDialogContent size="sm">
            <AlertDialogHeader>
              <AlertDialogTitle>
                {clearing.length === 1 ? "Delete this clip?" : `Delete all ${clearing.length} clips?`}
              </AlertDialogTitle>
              <AlertDialogDescription>
                This deletes the audio files for the clips in this list, including all
                parts of grouped clips. Archived clips are kept.
              </AlertDialogDescription>
            </AlertDialogHeader>
            <AlertDialogFooter>
              <AlertDialogCancel>Cancel</AlertDialogCancel>
              <AlertDialogAction variant="destructive" onClick={() => void deleteFromWall(clearing)}>
                Delete all
              </AlertDialogAction>
            </AlertDialogFooter>
          </AlertDialogContent>
        </AlertDialog>
      )}
      <ul className="grid min-w-0 gap-0.5" aria-label={name} style={{ "--time": `${widest}ch` } as CSSProperties}>
        {!words && waiting.map((one) => <WaitingRow key={one.id} one={one} />)}
        {away && <li className="my-2">{details}</li>}
        {visible.map((item, i) => {
          const { heading, time } = dates[i];
          return (
            <Fragment key={item.id}>
              {heading && (
                <li className={cn(LIST_HEAD, "pt-3 first:pt-0")}>
                  {heading}
                </li>
              )}
              {item.id === openId ? (
                <li className="my-2">{details}</li>
              ) : (
                <ClipRow
                  item={item}
                  time={time}
                  steps={steps}
                  ticked={picked.on ? picked.ids.has(item.id) : null}
                  actions={actions}
                />
              )}
            </Fragment>
          );
        })}
      </ul>
      {words && found.length === 0 && (
        // WebKit sizes the column to the unbroken word without min-w-0.
        <p className="min-w-0 px-2.5 py-6 text-ui-14 text-muted-foreground [overflow-wrap:anywhere]">
          Nothing called “{words}”.
        </p>
      )}
      {found.length > shown && (
        <button
          type="button"
          onClick={() => setShown(shown + PAGE)}
          className={cn(SOFT, "mt-2 justify-self-center")}
        >
          Show more
        </button>
      )}
    </div>
  );
}

function WaitingRow({ one }: { one: Waiting }) {
  return (
    <li className={cn(ROW, "simple-in hover:bg-transparent")}>
      <span
        aria-hidden={true}
        className="simple-shimmer size-11 shrink-0 rounded-full"
      />
      <span className="grid min-w-0 flex-1 gap-0.5">
        <span className="truncate text-ui-15 font-medium">{one.title}</span>
        <span className="truncate text-ui-13 tabular-nums text-muted-foreground">
          <span role="status">{one.status}</span>
          {one.startedAt !== null && <Since at={one.startedAt} />}
        </span>
      </span>
      {one.onStop &&
        (one.startedAt === null ? (
          <SmallButton
            icon={Cancel01Icon}
            label="Do not make this one"
            onClick={one.onStop}
          />
        ) : (
          <button type="button" onClick={one.onStop} className={SOFT}>
            <HugeiconsIcon icon={StopIcon} className="[&_path]:fill-current" />
            Stop
          </button>
        ))}
    </li>
  );
}

function Since({ at }: { at: number }) {
  return <>, {formatSeconds(useElapsed(at))}</>;
}

const ClipRow = memo(function ClipRow({
  item,
  time,
  steps,
  ticked,
  actions,
}: {
  item: LibraryItem;
  time: string;
  steps: (item: LibraryItem) => readonly RecordStep[];
  ticked: boolean | null;
  actions: {
    open: (item: LibraryItem) => void;
    tick: (id: string, range: boolean) => void;
  };
}) {
  const items = useLibraryStore((state) => state.items);
  const favorite = useLibraryFavoritesStore((state) => state.ids.has(item.id));
  const all = useMemo(() => members(item, items), [item, items]);
  const track = useMemo(() => recordTrack(item, all), [item, all]);
  const playback = usePlaybackOf(track.id);
  const loaded = playback !== "off";
  const playing = playback === "playing";
  const title = recordTitle(item);
  const [menu, setMenu] = useState(false);
  const plainArt = usePlainArt();
  const by = toolOf(item);
  const says = plainArt || (by !== null && WITH_ICON.has(by));
  const length = lengthOf(item);
  const next = steps(item);
  return (
    <li
      className={cn(ROW, (loaded || menu || ticked) && "bg-wash-5")}
      onContextMenu={(event) => {
        event.preventDefault();
        if (ticked === null) setMenu(true);
      }}
    >
      <button
        type="button"
        data-open={item.id}
        {...(ticked === null
          ? { "aria-expanded": false, onClick: () => actions.open(item), "aria-label": `Open ${title}` }
          : {
              "aria-pressed": ticked,
              onClick: (event) => actions.tick(item.id, event.shiftKey),
              "aria-label": `Select ${title}`,
            })}
        className="absolute inset-0 cursor-pointer rounded-[20px] outline-none focus-visible:ring-2 focus-visible:ring-ring"
      />
      {ticked !== null && <RowTick ticked={ticked} />}
      <ArtPlay
        playing={playing}
        title={title}
        shows={!says}
        onClick={() => void toggleTrack(track)}
      >
        <ClipArt item={item} size={44} />
      </ArtPlay>
      <span className="pointer-events-none grid min-w-0 flex-1 gap-0.5">
        <span dir="auto" className={cn(ANY_WAY, "truncate text-ui-15 font-medium")}>{title}</span>
        <span className="truncate text-ui-13 text-muted-foreground">
          {[
            (!item.audio?.voiceName && !isDesigned(item) && item.audio?.style) ||
              recordKind(item, all),
            time,
          ]
            .filter(Boolean)
            .join(" · ")}
        </span>
      </span>
      <RowWave
        item={item}
        split={isSplit(all)}
        title={title}
        length={length}
        loaded={loaded}
        playing={playing}
        onSeek={(seconds) => void playTrack(track, seconds)}
      />
      <RowEnd
        says={formatSeconds(length)}
        held={menu}
        off={ticked !== null}
        className="min-w-[max(2.5rem,calc(var(--time)+0.375rem))]"
        quick={
          <SmallButton
            icon={Download01Icon}
            label={`Download ${title}`}
            onClick={() => void downloadLibraryItems([...all])}
          />
        }
      >
        <span className="flex [&>span]:opacity-100!">
          <WallTileMenu
            item={item}
            favorite={favorite}
            active={true}
            open={menu}
            onOpenChange={setMenu}
            className={MENU_BUTTON}
            leadingItems={next
              .filter(({ id }) => id !== "sound" && id !== "redo")
              .map(({ id, label, icon, run }) => (
                <DropdownMenuItem key={id} onClick={run}>
                  <HugeiconsIcon
                    icon={icon}
                    strokeWidth={1.75}
                    className="size-icon"
                  />
                  {label}
                </DropdownMenuItem>
              ))}
          />
        </span>
      </RowEnd>
    </li>
  );
});

function RowWave({
  item,
  split,
  title,
  length,
  loaded,
  playing,
  onSeek,
}: {
  item: LibraryItem;
  split: boolean;
  title: string;
  length: number | null;
  loaded: boolean;
  playing: boolean;
  onSeek: (seconds: number) => void;
}) {
  const [box, sound] = useSeenSound(item);
  return (
    <span ref={box} className="relative w-[36%] shrink-0 @max-[36rem]/list:hidden">
      <Wave
        sound={sound}
        length={length}
        loaded={loaded}
        playing={playing}
        height={26}
        name={title}
        onSeek={split && !loaded ? undefined : onSeek}
      />
    </span>
  );
}
