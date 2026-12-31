// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type RefObject, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";

import { playbackSeconds } from "@/features/library/audio-playback";
import { prefersReducedMotion } from "@/features/settings";
import { useAudioPageShown } from "../simple/source-context";

/** The number of the word being said, null when nothing is loaded. */
export function useWordNow<T>(
  words: T,
  find: ((words: T, seconds: number) => number) | null,
  playing: boolean,
  loaded: boolean,
): number | null {
  const [now, setNow] = useState<number | null>(null);
  const shown = useAudioPageShown();
  // Before the page is drawn, so it comes back at the right word.
  useLayoutEffect(() => {
    const read = () => setNow(loaded && find ? find(words, playbackSeconds()) : null);
    read();
    if (!(playing && shown)) return;
    let frame = requestAnimationFrame(function tick() {
      read();
      frame = requestAnimationFrame(tick);
    });
    return () => cancelAnimationFrame(frame);
  }, [words, find, playing, loaded, shown]);
  return now;
}

export interface FollowRoom {
  word: (at: number) => string;
  above: number;
  below: (height: number) => number;
  /** Where the word goes, as a share of the height. */
  rest: number;
}

const HANDS_OFF_MS = 4000;

/** Stops for a while when someone scrolls by hand. The result follows again at once. */
export function useFollowWord(
  box: RefObject<HTMLElement | null>,
  at: number,
  playing: boolean,
  { word, above, below, rest }: FollowRoom,
): () => void {
  const touched = useRef(0);
  useEffect(() => {
    const element = box.current;
    if (!element) return;
    const hold = () => {
      touched.current = Date.now();
    };
    for (const event of ["wheel", "touchmove"] as const)
      element.addEventListener(event, hold, { passive: true });
    return () => {
      for (const event of ["wheel", "touchmove"] as const)
        element.removeEventListener(event, hold);
    };
  }, [box]);
  useEffect(() => {
    const element = box.current;
    if (
      !(element && playing) ||
      at < 0 ||
      Date.now() - touched.current < HANDS_OFF_MS
    )
      return;
    const spot = element.querySelector(word(at))?.getBoundingClientRect();
    if (!spot) return;
    const frame = element.getBoundingClientRect();
    if (
      spot.top >= frame.top + above &&
      spot.bottom <= frame.bottom - below(frame.height)
    )
      return;
    element.scrollBy({
      top: spot.top - frame.top - frame.height * rest,
      behavior: prefersReducedMotion() ? "auto" : "smooth",
    });
  }, [box, at, playing, word, above, below, rest]);
  return useCallback(() => {
    touched.current = 0;
  }, []);
}
