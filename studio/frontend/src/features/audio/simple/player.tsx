// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ArrowExpand01Icon,
  Cancel01Icon,
  GoBackward10SecIcon,
  GoForward10SecIcon,
} from "@hugeicons/core-free-icons";
import { useEffect, useState } from "react";

import { ClearCornerCards } from "@/components/clear-corner-cards";
import type { LibraryItem } from "@/features/library/api";
import {
  SKIP_S,
  SPEEDS,
  type Track,
  playTrack,
  resumePlayback,
  seekTo,
  setPlaybackRate,
  skipBy,
  stopLibraryAudio,
  toggleTrack,
  usePlayback,
} from "@/features/library/audio-playback";
import { useLibraryStore } from "@/features/library/store";
import { cn } from "@/lib/utils";
import { formatSeconds } from "../components/waveform-peaks";
import { useBlobSound, useItemSound } from "../records/record-sound";
import { useClock } from "../records/clock";
import { recordTitle } from "../records/use-record";
import { ClipArt } from "./clip-list";
import { ANY_WAY, ICON, PlayDot, SmallButton, Voice } from "./look";
import { Wave } from "./wave";

const AFTER_END_MS = 8000;

export function Player({ onOpen }: { onOpen: (item: LibraryItem) => void }) {
  const { track, ended } = usePlayback();
  const [gone, setGone] = useState(false);
  // biome-ignore lint/correctness/useExhaustiveDependencies: another track is another player
  useEffect(() => {
    setGone(false);
    if (!ended) return;
    const timer = setTimeout(() => setGone(true), AFTER_END_MS);
    return () => clearTimeout(timer);
  }, [ended, track?.id]);
  if (!track || gone) return null;
  return <PlayerCard key={track.id} track={track} onOpen={onOpen} />;
}

export function useTrackSound(track: Track, item: LibraryItem | null) {
  const own = useItemSound(item);
  const [url, setUrl] = useState<string | null>(null);
  const bundled = item === null && /^(example|voice|preview):/.test(track.id);
  // biome-ignore lint/correctness/useExhaustiveDependencies: once a track
  useEffect(() => {
    let live = true;
    if (bundled)
      void track.url().then(
        (found) => live && setUrl(found),
        () => undefined,
      );
    return () => {
      live = false;
    };
  }, [track.id, bundled]);
  const read = useBlobSound(url);
  return own ?? read;
}

export function SpeedButton({ className }: { className?: string }) {
  const { rate } = usePlayback();
  const next =
    SPEEDS[
      (SPEEDS.indexOf(rate as (typeof SPEEDS)[number]) + 1) % SPEEDS.length
    ];
  return (
    <button
      type="button"
      onClick={() => setPlaybackRate(next)}
      aria-label={`Speed ${rate} times. Change to ${next} times`}
      title="Speed"
      className={cn(ICON, "w-auto min-w-9 px-1.5 text-ui-13 font-medium tabular-nums", className)}
    >
      {rate}×
    </button>
  );
}

function PlayerCard({
  track,
  onOpen,
}: { track: Track; onOpen: (item: LibraryItem) => void }) {
  const { playing, ended, duration } = usePlayback();
  const items = useLibraryStore((state) => state.items);
  const item =
    items.find(({ id }) => id === track.item?.id) ?? track.item ?? null;
  const sound = useTrackSound(track, item);
  const now = useClock(playing);
  const length = sound?.seconds ?? track.seconds ?? duration;
  const title = item ? recordTitle(item) : track.name;
  const jump = (seconds: number) => {
    if (ended) return void playTrack(track, seconds);
    seekTo(seconds);
    resumePlayback();
  };
  return (
    <section
      aria-label="Now playing"
      className="simple-player simple-in pointer-events-auto flex w-[min(calc(44.5rem*var(--ui-space-scale,1)),100%)] items-center gap-3 rounded-[26px] bg-card p-2.5 shadow-[var(--composer-shadow)]"
    >
      <ClearCornerCards of=".simple-player" />
      <button
        type="button"
        disabled={!item}
        onClick={() => item && onOpen(item)}
        title={item ? `Open ${title}` : undefined}
        className="flex min-w-0 flex-1 cursor-pointer items-center gap-3 rounded-[18px] text-left outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-default sm:w-[30%] sm:flex-none"
      >
        {item ? <ClipArt item={item} size={44} /> : <Voice name={title} size={44} />}
        <span className="grid min-w-0">
          <span dir="auto" className={cn(ANY_WAY, "truncate text-ui-14 font-medium")}>{title}</span>
          <span className="truncate text-ui-13 tabular-nums text-muted-foreground">
            {formatSeconds(ended ? length : now)} of {formatSeconds(length)}
          </span>
        </span>
      </button>
      <span className="flex shrink-0 items-center">
        <SmallButton
          icon={GoBackward10SecIcon}
          label={`Back ${SKIP_S} seconds`}
          onClick={() => skipBy(-SKIP_S)}
          className="@max-[34rem]/list:hidden"
        />
        <PlayDot
          playing={playing && !ended}
          name={title}
          size={40}
          onClick={() => void toggleTrack(track)}
          className="mx-1"
        />
        <SmallButton
          icon={GoForward10SecIcon}
          label={`Forward ${SKIP_S} seconds`}
          onClick={() => skipBy(SKIP_S)}
          className="@max-[34rem]/list:hidden"
        />
      </span>
      <Wave
        sound={sound}
        length={length}
        loaded={!ended}
        playing={playing}
        height={32}
        name={title}
        onSeek={jump}
        className="flex-1 @max-[34rem]/list:hidden"
      />
      <span className="flex shrink-0 items-center">
        <SpeedButton className="@max-[40rem]/list:hidden" />
        {item && (
          <SmallButton
            icon={ArrowExpand01Icon}
            label="Open"
            onClick={() => onOpen(item)}
            className="@max-[34rem]/list:hidden"
          />
        )}
        <SmallButton
          icon={Cancel01Icon}
          label="Stop and close"
          onClick={stopLibraryAudio}
        />
      </span>
    </section>
  );
}
