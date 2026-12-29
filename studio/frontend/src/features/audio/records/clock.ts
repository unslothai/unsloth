// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";

import {
  dismissEnded,
  playbackSeconds,
  usePlayback,
} from "@/features/library/audio-playback";

export function useClock(playing: boolean): number {
  const [now, setNow] = useState(playbackSeconds);
  const playback = usePlayback();
  // biome-ignore lint/correctness/useExhaustiveDependencies: read again on every change
  useEffect(() => {
    const read = () => setNow(playbackSeconds());
    read();
    if (!playing) return;
    const timer = setInterval(read, 200);
    return () => clearInterval(timer);
  }, [playing, playback]);
  return now;
}

const AFTER_END_MS = 8000;
const IN_USE =
  ":is(.now-playing, .simple-player):hover, :is(.now-playing, .simple-player) :focus-visible";

export function useGoneAfterEnd(): boolean {
  const { ended, dismissed } = usePlayback();
  const gone = ended && dismissed;
  useEffect(() => {
    if (!ended || gone) return;
    const timer = setInterval(() => {
      if (!document.querySelector(IN_USE)) dismissEnded();
    }, AFTER_END_MS);
    return () => clearInterval(timer);
  }, [ended, gone]);
  return gone;
}

export function useElapsed(startedAt: number): number {
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, []);
  return Math.max(0, Math.floor((now - startedAt) / 1000));
}
