// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useMemo, useRef, useState } from "react";

import { onPlaybackChange, playbackSeconds } from "@/features/library/audio-playback";
import { cn } from "@/lib/utils";
import { formatSeconds, resamplePeaks } from "../components/waveform-peaks";
import type { RecordSound } from "../records/record-sound";
import { useBoxSize } from "./use-box-size";

const STEP = 4;
const BAR = 2;
const KEY_S = 5;

const drawBars = (peaks: readonly number[], height: number) =>
  peaks
    .map((peak, i) => {
      const tall = Math.max(BAR, Math.round(peak ** 0.85 * height * 10) / 10);
      const x = i * STEP;
      const y = (height - tall) / 2;
      return `M${x + 1} ${(y + 1).toFixed(1)}V${(y + tall - 1).toFixed(1)}`;
    })
    .join("");

export function Wave({
  sound,
  length,
  loaded = false,
  playing = false,
  height,
  name,
  muted = false,
  onSeek,
  pick,
  onPick,
  className,
}: {
  sound: RecordSound | null;
  length: number | null;
  loaded?: boolean;
  playing?: boolean;
  height: number;
  name: string;
  muted?: boolean;
  onSeek?: (seconds: number) => void;
  pick?: readonly [number, number] | null;
  onPick?: (pick: readonly [number, number]) => void;
  className?: string;
}) {
  const [box, { width }] = useBoxSize<HTMLDivElement>();
  // A page kept behind another one has no width.
  const seen = width > 0;
  const count = Math.max(1, Math.floor((width + STEP - BAR) / STEP));
  const path = useMemo(() => {
    if (width === 0) return "";
    const peaks = sound
      ? resamplePeaks(Array.from(sound.fine), count)
      : new Array<number>(count).fill(0);
    return drawBars(peaks, height);
  }, [sound, count, height, width]);
  const played = useRef<HTMLDivElement>(null);
  const seconds = length ?? sound?.seconds ?? null;
  useEffect(() => {
    let frame = 0;
    let drawn = -1;
    const draw = () => {
      const share =
        loaded && seconds ? Math.min(1, playbackSeconds() / seconds) : 0;
      // A long song moves a few pixels a second: the frames between them change nothing.
      const at = Math.round(share * width * 2);
      if (played.current && at !== drawn) {
        played.current.style.width = `${share * 100}%`;
        drawn = at;
      }
      if (playing && loaded && seen) frame = requestAnimationFrame(draw);
    };
    draw();
    // A paused clip can still be sought from another player.
    const stop = loaded && !playing ? onPlaybackChange(draw) : undefined;
    return () => {
      stop?.();
      cancelAnimationFrame(frame);
    };
  });
  const [now, setNow] = useState(0);
  useEffect(() => {
    const read = () => setNow(loaded ? Math.floor(playbackSeconds()) : 0);
    read();
    if (!(playing && loaded && seen)) return;
    const timer = setInterval(read, 1000);
    return () => clearInterval(timer);
  }, [playing, loaded, seen]);
  const dragging = useRef<0 | 1 | null>(null);
  const shareAt = (event: React.PointerEvent<HTMLElement>) => {
    const { left, width: wide } = event.currentTarget.getBoundingClientRect();
    return Math.min(1, Math.max(0, (event.clientX - left) / wide));
  };
  const bars = (tone: string) => (
    <svg
      aria-hidden={true}
      width={width}
      height={height}
      className={cn("block max-w-none", tone)}
    >
      <path
        d={path}
        stroke="currentColor"
        strokeWidth={BAR}
        strokeLinecap="round"
        fill="none"
      />
    </svg>
  );
  const seekable = onSeek !== undefined && seconds !== null;
  return (
    <div
      ref={box}
      role={seekable ? "slider" : undefined}
      aria-hidden={seekable ? undefined : true}
      aria-label={seekable ? `Position in ${name}` : undefined}
      aria-valuemin={seekable ? 0 : undefined}
      aria-valuemax={seekable ? Math.round(seconds) : undefined}
      aria-valuenow={seekable ? now : undefined}
      aria-valuetext={
        seekable ? `${formatSeconds(now)} of ${formatSeconds(seconds)}` : undefined
      }
      tabIndex={seekable ? 0 : undefined}
      onKeyDown={(event) => {
        if (!seekable) return;
        const by = { ArrowRight: KEY_S, ArrowLeft: -KEY_S }[event.key];
        if (by === undefined) return;
        event.preventDefault();
        event.stopPropagation();
        onSeek(
          Math.min(seconds, Math.max(0, (loaded ? playbackSeconds() : 0) + by)),
        );
      }}
      onPointerDown={(event) => {
        if (!(pick && onPick)) return;
        event.currentTarget.setPointerCapture(event.pointerId);
        const at = shareAt(event);
        dragging.current =
          Math.abs(at - pick[0]) <= Math.abs(at - pick[1]) ? 0 : 1;
      }}
      onPointerMove={(event) => {
        if (dragging.current === null || !(pick && onPick)) return;
        const at = shareAt(event);
        const least = seconds ? Math.min(0.5, 0.3 / seconds) : 0.02;
        onPick(
          dragging.current === 0
            ? [Math.min(at, pick[1] - least), pick[1]]
            : [pick[0], Math.max(at, pick[0] + least)],
        );
      }}
      onPointerUp={() => {
        dragging.current = null;
      }}
      onClick={(event) => {
        if (!seekable || pick) return;
        const { left, width: wide } =
          event.currentTarget.getBoundingClientRect();
        onSeek(
          Math.min(1, Math.max(0, (event.clientX - left) / wide)) * seconds,
        );
      }}
      className={cn(
        "relative min-w-0 touch-pan-y select-none overflow-hidden outline-none",
        (seekable || pick) && "cursor-pointer",
        seekable &&
          "rounded-md focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-4 focus-visible:ring-offset-background",
        muted && "opacity-30",
        className,
      )}
      style={{ height }}
    >
      {width > 0 && (
        <>
          <div className={cn("absolute inset-y-0 left-0", !pick && "opacity-25 dark:opacity-40")}>{bars("")}</div>
          {pick ? (
            <>
              {[
                { left: 0, width: `${pick[0] * 100}%` },
                { right: 0, width: `${(1 - pick[1]) * 100}%` },
              ].map((style, i) => (
                <span
                  // biome-ignore lint/suspicious/noArrayIndexKey: always the same two
                  key={i}
                  className="absolute inset-y-0 bg-background opacity-75"
                  style={style}
                />
              ))}
              {pick.map((at, i) => (
                <span
                  // biome-ignore lint/suspicious/noArrayIndexKey: always the same two
                  key={i}
                  className="absolute inset-y-0 w-1 rounded-full bg-foreground"
                  style={{ left: `calc(${at * 100}% - ${i * 4}px)` }}
                />
              ))}
            </>
          ) : (
            <div ref={played} className="absolute inset-y-0 left-0 overflow-hidden">
              {bars("")}
            </div>
          )}
        </>
      )}
    </div>
  );
}
