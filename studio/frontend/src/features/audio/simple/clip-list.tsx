// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  BookOpen02Icon,
  Cancel01Icon,
  CleanIcon,
  Download01Icon,
  Tick02Icon,
  VolumeHighIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { Fragment, type ReactNode, useEffect, useMemo, useState } from "react";

import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import { WallTileMenu } from "@/features/create";
import { useCreateView } from "@/features/create/create-store";
import { downloadLibraryItems } from "@/features/library/actions";
import type { LibraryItem } from "@/features/library/api";
import { runSiblings } from "@/features/library/audio-items";
import {
  playTrack,
  toggleTrack,
  usePlayback,
} from "@/features/library/audio-playback";
import { useLibraryFavoritesStore } from "@/features/library/favorites-store";
import { formatActivityTime } from "@/features/library/format";
import { useLibraryStore } from "@/features/library/store";
import { useLocale, useT } from "@/i18n";
import { StopIcon } from "@/lib/media-control-icons";
import { extended, toggled } from "@/lib/strip-selection";
import { cn } from "@/lib/utils";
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
  type ArtSize,
  Cover,
  IconTile,
  LIST_HEAD,
  MENU_BUTTON,
  PlayMark,
  ROW,
  RowEnd,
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
  const { track, playing } = usePlayback();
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
      bare={yields && playing && track?.id === item.id}
    />
  );
}

export const dayOf = (ts: number) => {
  const day = new Date(ts);
  const from = new Date();
  from.setHours(0, 0, 0, 0);
  const days = Math.round((from.getTime() - day.setHours(0, 0, 0, 0)) / 864e5);
  if (days <= 0) return "Today";
  if (days === 1) return "Yesterday";
  return new Date(ts).toLocaleDateString(undefined, {
    weekday: days < 7 ? "long" : undefined,
    day: "numeric",
    month: "long",
  });
};

/** What the search finds; nothing typed finds everything. */
export function clipsFound(items: readonly LibraryItem[], query: string) {
  const words = query.trim().toLowerCase();
  if (!words) return items;
  return items.filter((item) =>
    [
      recordTitle(item),
      item.media?.prompt ?? "",
      item.audio?.voiceName ?? "",
      item.audio?.style ?? "",
    ]
      .join(" ")
      .toLowerCase()
      .includes(words),
  );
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
  /** Those of them the search leaves. */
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
  // biome-ignore lint/correctness/useExhaustiveDependencies: another search starts at the top
  useEffect(() => setShown(PAGE), [query]);
  const picked = useCreateView((state) => state.picked);
  const setPicked = useCreateView((state) => state.setPicked);
  const words = query.trim();
  if (items.length === 0 && waiting.length === 0) return empty;
  const away = openId !== null && !found.slice(0, shown).some(({ id }) => id === openId);
  return (
    <div className="grid min-w-0 content-start gap-1">
      <ul className="grid min-w-0 gap-0.5" aria-label={name}>
        {!words && waiting.map((one) => <WaitingRow key={one.id} one={one} />)}
        {away && <li className="my-2">{details}</li>}
        {found.slice(0, shown).map((item, i) => {
          const day = byDay ? dayOf(item.createdAt) : null;
          const heading =
            i > 0 && dayOf(found[i - 1].createdAt) === day ? null : day;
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
                  steps={steps}
                  onOpen={() => onOpen(item)}
                  ticked={picked.on ? picked.ids.has(item.id) : null}
                  onTick={(range) =>
                    setPicked(
                      range
                        ? extended(picked, item.id, found.map(({ id }) => id), null)
                        : toggled(picked, item.id),
                    )
                  }
                />
              )}
            </Fragment>
          );
        })}
      </ul>
      {words && found.length === 0 && (
        <p className="px-2.5 py-6 text-ui-14 text-muted-foreground">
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
        className="simple-shimmer size-11 shrink-0 rounded-[15px]"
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

function ClipRow({
  item,
  steps,
  onOpen,
  ticked,
  onTick,
}: {
  item: LibraryItem;
  steps: (item: LibraryItem) => readonly RecordStep[];
  onOpen: () => void;
  ticked: boolean | null;
  onTick: (range: boolean) => void;
}) {
  const t = useT();
  const locale = useLocale();
  const items = useLibraryStore((state) => state.items);
  const favorite = useLibraryFavoritesStore((state) => state.ids.has(item.id));
  const all = useMemo(() => members(item, items), [item, items]);
  const track = useMemo(() => recordTrack(item, all), [item, all]);
  const playback = usePlayback();
  const loaded = playback.track?.id === track.id && !playback.ended;
  const playing = loaded && playback.playing;
  const title = recordTitle(item);
  const [menu, setMenu] = useState(false);
  const plainArt = usePlainArt();
  const by = toolOf(item);
  const says = plainArt || (by !== null && WITH_ICON.has(by));
  const length = item.audio?.durationS ?? item.media?.durationS ?? null;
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
          ? { "aria-expanded": false, onClick: onOpen, "aria-label": `Open ${title}` }
          : {
              "aria-pressed": ticked,
              onClick: (event) => onTick(event.shiftKey),
              "aria-label": `Select ${title}`,
            })}
        className="absolute inset-0 cursor-pointer rounded-[20px] outline-none focus-visible:ring-2 focus-visible:ring-ring"
      />
      {ticked !== null && (
        <span
          aria-hidden={true}
          className={cn(
            "pointer-events-none grid size-5 shrink-0 place-items-center rounded-full border-[1.5px] [&_svg]:size-3.5",
            ticked ? "border-foreground bg-foreground text-background" : "border-muted-foreground/50",
          )}
        >
          {ticked && <HugeiconsIcon icon={Tick02Icon} strokeWidth={2.5} />}
        </span>
      )}
      <button
        type="button"
        onClick={() => void toggleTrack(track)}
        aria-label={`${playing ? "Pause" : "Play"} ${title}`}
        title={playing ? "Pause" : "Play"}
        className="group/play relative grid cursor-pointer place-items-center rounded-[15px] outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background"
      >
        <ClipArt item={item} size={44} />
        <PlayMark
          playing={playing}
          className={cn(
            "group-hover/row:opacity-100 group-focus-visible/play:opacity-100",
            !says && "pointer-coarse:opacity-100",
            playing ? "opacity-100" : "opacity-0",
          )}
        />
      </button>
      <span className="pointer-events-none grid min-w-0 flex-1 gap-0.5">
        <span dir="auto" className={cn(ANY_WAY, "truncate text-ui-15 font-medium")}>{title}</span>
        <span className="truncate text-ui-13 text-muted-foreground">
          {[
            (!item.audio?.voiceName && !isDesigned(item) && item.audio?.style) ||
              recordKind(item, all),
            formatActivityTime(item.createdAt, locale, t),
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
        className="min-w-10"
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
}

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
