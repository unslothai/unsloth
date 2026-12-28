// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Cancel01Icon,
  GoBackward10SecIcon,
  GoForward10SecIcon,
} from "@hugeicons/core-free-icons";
import { useNavigate, useRouterState } from "@tanstack/react-router";
import { type CSSProperties, useEffect, useState } from "react";

import { ClearCornerCards } from "@/components/clear-corner-cards";
import { useCreateView } from "@/features/create/create-store";
import type { LibraryItem } from "@/features/library/api";
import {
  SKIP_S,
  type Track,
  playTrack,
  resumePlayback,
  seekTo,
  skipBy,
  stopLibraryAudio,
  toggleTrack,
  usePlayback,
} from "@/features/library/audio-playback";
import { useLibraryStore } from "@/features/library/store";
import { formatSeconds } from "../components/waveform-peaks";
import { useClock } from "./clock";
import { useRecord } from "./use-record";
import { ClipArt } from "../simple/clip-list";
import { PlayMark, SmallButton, Voice } from "../simple/look";
import { useTrackSound } from "../simple/player";
import { Wave } from "../simple/wave";
import "./now-playing.css";

const SIZE = 60;
const EDGE = 20;
const REST = EDGE + 4;
const OPEN = 400;
const LIFT = 8;
const MAX_LIFT = 160;
const AFTER_END_MS = 6000;

function useSpot(path: string) {
  const [spot, setSpot] = useState({ left: EDGE, bottom: REST, up: false, lift: LIFT });
  // biome-ignore lint/correctness/useExhaustiveDependencies: another page has another prompt bar
  useEffect(() => {
    const seen = new Set<Element>();
    const measure = () => {
      const main = document.querySelector<HTMLElement>(
        "[data-slot=sidebar-inset]",
      );
      const edge = (main?.getBoundingClientRect().left ?? 0) + EDGE;
      const bars = [
        ...document.querySelectorAll<HTMLElement>(
          ".create-dock > *, .aui-composer-root, [data-bottom-bar]",
        ),
      ]
        .map((bar) => ({ bar, box: bar.getBoundingClientRect() }))
        .filter(
          ({ bar, box }) =>
            box.height > 0 &&
            (!bar.matches(".aui-composer-root") ||
              box.bottom > window.innerHeight - 160),
        );
      for (const { bar } of bars)
        if (!seen.has(bar)) {
          seen.add(bar);
          observer.observe(bar);
        }
      const from = (left: number) => {
        const beside = (width: number, bottom: number) => {
          const near = bars.filter(
            ({ box }) => box.left < left + width && box.right > left,
          );
          const floor = window.innerHeight - bottom;
          return near.some(
            ({ box }) => box.top < floor && box.bottom > floor - SIZE,
          )
            ? window.innerHeight - Math.min(...near.map(({ box }) => box.top)) + 12
            : null;
        };
        const bottom = beside(SIZE + EDGE, REST) ?? REST;
        const over = beside(OPEN, bottom);
        const lift = over === null ? LIFT : over - bottom - SIZE;
        return {
          left,
          bottom,
          up: over !== null,
          lift: lift > MAX_LIFT ? LIFT : Math.max(LIFT, lift),
        };
      };
      let next = from(edge);
      const menu = document
        .querySelector(".create-rail")
        ?.getBoundingClientRect();
      if (
        menu &&
        menu.height > 0 &&
        menu.left < edge + SIZE &&
        menu.bottom > window.innerHeight - next.bottom - SIZE
      )
        next = from(menu.right + 12);
      setSpot((was) =>
        was.left === next.left &&
        was.bottom === next.bottom &&
        was.up === next.up &&
        was.lift === next.lift
          ? was
          : next,
      );
    };
    const observer = new ResizeObserver(measure);
    observer.observe(document.documentElement);
    const main = document.querySelector("[data-slot=sidebar-inset]");
    if (main) observer.observe(main);
    let due: ReturnType<typeof setTimeout> | undefined;
    const changes = new MutationObserver(() => {
      due ??= setTimeout(() => {
        due = undefined;
        measure();
      }, 200);
    });
    changes.observe(main ?? document.body, { childList: true, subtree: true });
    measure();
    return () => {
      observer.disconnect();
      changes.disconnect();
      clearTimeout(due);
    };
  }, [path]);
  return spot;
}

export default function NowPlaying() {
  const { track, ended } = usePlayback();
  const items = useLibraryStore((s) => s.items);
  const path = useRouterState({ select: (state) => state.location.pathname });
  const [gone, setGone] = useState(false);
  useEffect(() => {
    setGone(false);
    if (!ended) return;
    const timer = setTimeout(() => setGone(true), AFTER_END_MS);
    return () => clearTimeout(timer);
  }, [ended, track?.id]);
  if (!track || gone || path === "/audio") return null;
  const item = items.find(({ id }) => id === track.item?.id) ?? track.item;
  return item ? (
    <PlayingItem track={track} item={item} items={items} path={path} />
  ) : (
    <PlayingTrack track={track} path={path} />
  );
}

function PlayingItem({
  track,
  item,
  items,
  path,
}: {
  track: Track;
  item: LibraryItem;
  items: readonly LibraryItem[];
  path: string;
}) {
  const record = useRecord(item, items);
  const navigate = useNavigate();
  return (
    <Bar
      track={track}
      path={path}
      title={record.title}
      item={item}
      length={record.length}
      onOpen={() => {
        if (!item.id.startsWith("audio:"))
          return void navigate({ to: "/library", search: { item: item.id } });
        void navigate({ to: "/audio" }).then(() =>
          useCreateView.getState().setViewing(item.id),
        );
      }}
    />
  );
}

function PlayingTrack({ track, path }: { track: Track; path: string }) {
  return <Bar track={track} path={path} title={track.name} length={null} />;
}

function Bar({
  track,
  path,
  title,
  item,
  length: known,
  onOpen,
}: {
  track: Track;
  path: string;
  title: string;
  item?: LibraryItem;
  length: number | null;
  onOpen?: () => void;
}) {
  const { playing, ended, duration } = usePlayback();
  const clock = useClock(playing);
  const sound = useTrackSound(track, item ?? null);
  const spot = useSpot(path);
  const length = known ?? sound?.seconds ?? track.seconds ?? duration;
  const now = ended ? (length ?? clock) : clock;
  const jump = (seconds: number) => {
    if (ended) return void playTrack(track, seconds);
    seekTo(seconds);
    resumePlayback();
  };
  return (
    <section
      aria-label="Now playing"
      data-up={spot.up || undefined}
      className="now-playing fixed z-40 flex items-center rounded-[24px] p-2"
      style={
        {
          left: spot.left,
          bottom: spot.bottom,
          "--now-playing-lift": `${spot.lift}px`,
        } as CSSProperties
      }
    >
      <ClearCornerCards of=".now-playing" />
      <Ring share={length ? now / length : 0} />
      <button
        type="button"
        onClick={() => void toggleTrack(track)}
        aria-label={`${playing ? "Pause" : "Play"} ${title}`}
        title={playing ? "Pause" : "Play"}
        className="relative shrink-0 cursor-pointer rounded-full outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        {item ? <ClipArt item={item} size={44} plain={true} /> : <Voice name={title} letter={false} size={44} />}
        <PlayMark playing={playing} />
      </button>
      <div className="now-playing-more">
        <div className="flex min-w-0 items-center overflow-hidden">
          <div className="ml-3 mr-1.5 grid w-[min(12rem,calc(100vw-13.75rem))] shrink-0 gap-1">
            <button
              type="button"
              disabled={!onOpen}
              onClick={onOpen}
              title={onOpen ? `Open ${title}` : undefined}
              className="flex min-w-0 cursor-pointer items-baseline gap-2 rounded-md text-left outline-none focus-visible:underline disabled:cursor-default"
            >
              <span className="min-w-0 flex-1 truncate text-ui-14 font-medium leading-5">
                {title}
              </span>
              <span className="shrink-0 text-ui-12 tabular-nums text-muted-foreground">
                {formatSeconds(now)} / {formatSeconds(length)}
              </span>
            </button>
            <Wave
              sound={sound}
              length={length}
              loaded={!ended}
              playing={playing}
              height={18}
              name={title}
              onSeek={jump}
              className="w-full"
            />
          </div>
          <SmallButton
            icon={GoBackward10SecIcon}
            label={`Back ${SKIP_S} seconds`}
            onClick={() => skipBy(-SKIP_S)}
          />
          <SmallButton
            icon={GoForward10SecIcon}
            label={`Forward ${SKIP_S} seconds`}
            onClick={() => skipBy(SKIP_S)}
          />
          <SmallButton
            icon={Cancel01Icon}
            label="Stop and close"
            onClick={stopLibraryAudio}
          />
        </div>
      </div>
    </section>
  );
}

function Ring({ share }: { share: number }) {
  return (
    <svg
      viewBox="0 0 60 60"
      aria-hidden={true}
      className="now-playing-ring pointer-events-none absolute inset-y-0 left-0 h-full"
    >
      <path
        d="M30 1h6a23 23 0 0 1 23 23v12a23 23 0 0 1-23 23H24A23 23 0 0 1 1 36V24A23 23 0 0 1 24 1z"
        pathLength={1}
        strokeDasharray={`${Math.min(1, share)} 1`}
        fill="none"
        stroke="currentColor"
        strokeWidth={2}
        opacity={share > 0.005 ? 1 : 0}
      />
    </svg>
  );
}
