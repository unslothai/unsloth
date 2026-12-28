// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { IconSvgElement } from "@hugeicons/react";
import { type ReactNode, useEffect, useMemo, useState } from "react";

import { type LibraryItem, fullPrompt } from "@/features/library/api";
import {
  type Track,
  libraryTrack,
  playTrack,
  toggleTrack,
  usePlayback,
} from "@/features/library/audio-playback";
import { acquireObjectUrl } from "@/lib/object-url-cache";
import { type AudioGalleryClip, fetchAudioBlob } from "../api";
import { useBlobSound, useItemSound } from "./record-sound";

export interface RecordStep {
  id: string;
  label: string;
  icon: IconSvgElement;
  run: () => void;
}
export interface RecordPage {
  steps: (item: LibraryItem, clip: AudioGalleryClip | null) => RecordStep[];
  menu?: (item: LibraryItem, clip: AudioGalleryClip | null) => ReactNode;
  onRedo?: (
    clip: AudioGalleryClip,
    range: { start_s: number; end_s: number },
  ) => void;
  partSteps?: (
    part: LibraryItem,
    clip: AudioGalleryClip | null,
  ) => RecordStep[];
}

export function useTrackPlay(track: Track, length: number | null) {
  const playback = usePlayback();
  const mine = playback.track?.id === track.id;
  const loaded = mine && !playback.ended;
  return {
    loaded,
    playing: loaded && playback.playing,
    quiet: mine ? playback.quiet : null,
    toggle: () => void toggleTrack(track),
    playAt: (share: number) => void playTrack(track, share * (length ?? 0)),
  };
}

let releaseSource: (() => void) | null = null;
/** Read once however often Before is pressed, and let go for the next clip's. */
function sourceSound(path: string): Promise<string> {
  const file = acquireObjectUrl(`source:${path}`, () => fetchAudioBlob(path));
  releaseSource?.();
  releaseSource = file.release;
  return file.url;
}

export function useBefore(
  item: LibraryItem,
  items: readonly LibraryItem[],
  clip: AudioGalleryClip | null,
) {
  const changed =
    item.audio &&
    (["edit", "convert"].includes(item.audio.workflow) ||
      clip?.settings?.process != null);
  const source = changed && clip ? (clip.source_clip_id ?? null) : null;
  const from = source
    ? items.find(({ id }) => id === `audio:${source}`)
    : undefined;
  const kept = changed && clip?.source_saved === true;
  const saved = `/api/inference/audio/gallery/${encodeURIComponent(item.id.slice("audio:".length))}/source/file`;
  const own = useItemSound(from ?? null);
  const file = useBlobSound(!from && kept ? saved : null, () =>
    fetchAudioBlob(saved),
  );
  const sound = from ? own : file;
  const track = useMemo<Track>(
    () => ({
      id: `before:${item.id}`,
      name: "Before",
      url: from
        ? libraryTrack(from).url
        : () => sourceSound(saved),
    }),
    [item.id, from, saved],
  );
  const play = useTrackPlay(track, sound?.seconds ?? null);
  return from || kept
    ? { ...play, track, sound, length: sound?.seconds ?? null }
    : null;
}

export function useFullText(item: LibraryItem): string {
  const [whole, setWhole] = useState<{ id: string; text: string } | null>(null);
  const cut = item.media?.promptCut === true;
  // biome-ignore lint/correctness/useExhaustiveDependencies: the item changes on every refresh
  useEffect(() => {
    if (!cut) return;
    let live = true;
    void fullPrompt(item).then(
      (text) => live && setWhole({ id: item.id, text }),
      () => undefined,
    );
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [item.id, cut]);
  return (
    whole?.id === item.id ? whole.text : (item.media?.prompt ?? "")
  ).trim();
}
