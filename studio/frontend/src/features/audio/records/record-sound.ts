// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";
import { pause } from "@/components/file-viewer/file-text";
import type { LibraryItem } from "@/features/library/api";
import { fetchLibraryBlob, fetchLibraryPeaks } from "@/features/library/api";
import { itemVersion, streamsPreview } from "@/features/library/file-name";
import {
  UNKNOWN_BYTES_PER_SECOND,
  secondsOf,
} from "../components/waveform-decode";
import {
  type RecordSound,
  soundFromPeaks,
  soundFromSamples,
} from "./sound-shape";

export type { RecordSound } from "./sound-shape";

const MAX_BYTES = 60 * 1024 * 1024;
const MAX_UNKNOWN_BYTES = 12 * 1024 * 1024;
const MAX_SECONDS = 10 * 60;
const AT_ONCE = 3;
const KEPT = 400;

const known = new Map<string, RecordSound>();

interface Load {
  sound: Promise<RecordSound | null>;
  /** The last one to leave stops the work. */
  leave: () => void;
}
const loading = new Map<string, { sound: Load["sound"]; users: number; stop: AbortController }>();
const STAYS = () => undefined;

let running = 0;
const waiting: (() => void)[] = [];
async function oneOfFew<T>(work: () => Promise<T>): Promise<T> {
  if (running >= AT_ONCE) await new Promise<void>((go) => waiting.push(go));
  running += 1;
  try {
    return await work();
  } finally {
    running -= 1;
    waiting.shift()?.();
  }
}

function remember(key: string, sound: RecordSound) {
  known.set(key, sound);
  if (known.size > KEPT) known.delete(known.keys().next().value as string);
}

export async function soundOfBlob(blob: Blob, signal?: AbortSignal): Promise<RecordSound> {
  const context = new OfflineAudioContext(1, 1, 22050);
  const data = await blob.arrayBuffer();
  signal?.throwIfAborted();
  const buffer = await context.decodeAudioData(data);
  signal?.throwIfAborted();
  const sound = await soundFromSamples(
    Array.from({ length: buffer.numberOfChannels }, (_, i) =>
      buffer.getChannelData(i),
    ),
    buffer.sampleRate,
    () => pause(signal),
  );
  if (!sound) throw new DOMException("Closed", "AbortError");
  return sound;
}

export async function readItemSound(
  item: LibraryItem,
  signal?: AbortSignal,
): Promise<RecordSound> {
  let seconds = item.audio?.durationS ?? item.media?.durationS ?? null;
  const most =
    seconds === null && streamsPreview(item.id, "audio")
      ? MAX_UNKNOWN_BYTES
      : MAX_BYTES;
  if ((seconds ?? 0) <= MAX_SECONDS && (item.sizeBytes ?? 0) <= most) {
    try {
      const blob = await fetchLibraryBlob(item, item.contentType, most, signal);
      seconds ??= await secondsOf(blob);
      if ((seconds ?? blob.size / UNKNOWN_BYTES_PER_SECOND) <= MAX_SECONDS)
        return await soundOfBlob(blob, signal);
    } catch {
      signal?.throwIfAborted();
    }
  }
  const outline = await fetchLibraryPeaks(item);
  return soundFromPeaks(outline.peaks, seconds ?? outline.seconds);
}

function loadOnce(
  key: string,
  read: (signal: AbortSignal) => Promise<RecordSound>,
): Load {
  const had = known.get(key);
  if (had) return { sound: Promise.resolve(had), leave: STAYS };
  let busy = loading.get(key);
  if (!busy) {
    const stop = new AbortController();
    const sound = oneOfFew<RecordSound | null>(async () => {
      stop.signal.throwIfAborted();
      return read(stop.signal);
    })
      .catch(() => null)
      .then((made) => {
        if (made) remember(key, made);
        if (loading.get(key) === own) loading.delete(key);
        return made;
      });
    const own = { sound, users: 0, stop };
    busy = own;
    loading.set(key, own);
  }
  const mine = busy;
  mine.users += 1;
  return {
    sound: mine.sound,
    leave: () => {
      mine.users -= 1;
      // Another card may take the same clip over in the same redraw.
      queueMicrotask(() => {
        if (mine.users > 0 || loading.get(key) !== mine) return;
        loading.delete(key);
        mine.stop.abort();
      });
    },
  };
}

const loadItemSound = (item: LibraryItem) =>
  loadOnce(itemVersion(item), (signal) => readItemSound(item, signal));

const outlineKey = (item: LibraryItem) => `outline:${itemVersion(item)}`;
const loadItemOutline = (item: LibraryItem): Load => ({
  ...loadOnce(outlineKey(item), async () => {
    try {
      const { peaks, seconds } = await fetchLibraryPeaks(item);
      return soundFromPeaks(
        peaks,
        item.audio?.durationS ?? item.media?.durationS ?? seconds,
      );
    } catch {
      return readItemSound(item);
    }
  }),
  leave: STAYS,
});

function useSounds(
  items: readonly LibraryItem[],
  read: (item: LibraryItem) => RecordSound | undefined,
  load: (item: LibraryItem) => Load,
): readonly (RecordSound | null)[] {
  const key = items.map(itemVersion).join("|");
  const [, redraw] = useState(0);
  // biome-ignore lint/correctness/useExhaustiveDependencies: the items change on every refresh
  useEffect(() => {
    let live = true;
    const loads = items.filter((item) => !read(item)).map(load);
    for (const { sound } of loads)
      void sound.then(() => live && redraw((n) => n + 1));
    return () => {
      live = false;
      for (const { leave } of loads) leave();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  return items.map((item) => read(item) ?? null);
}

const soundKnown = (item: LibraryItem) => known.get(itemVersion(item));
export const useItemSounds = (items: readonly LibraryItem[]) =>
  useSounds(items, soundKnown, loadItemSound);

const outlineKnown = (item: LibraryItem) =>
  soundKnown(item) ?? known.get(outlineKey(item));
export const useItemOutline = (item: LibraryItem | null): RecordSound | null =>
  useSounds(item ? [item] : [], outlineKnown, loadItemOutline)[0] ?? null;

export const useItemSound = (item: LibraryItem | null): RecordSound | null =>
  useItemSounds(item ? [item] : [])[0] ?? null;

export function useBlobSound(
  url: string | null | undefined,
  read?: () => Promise<Blob>,
): RecordSound | null {
  const [sound, setSound] = useState<{
    url: string;
    sound: RecordSound;
  } | null>(null);
  // biome-ignore lint/correctness/useExhaustiveDependencies: a new url is a new sound
  useEffect(() => {
    if (!url) return;
    const had = known.get(url);
    if (had) return setSound({ url, sound: had });
    const closed = new AbortController();
    const { signal } = closed;
    void oneOfFew(async () => {
      signal.throwIfAborted();
      return soundOfBlob(await (read ? read() : blobAt(url)), signal);
    }).then(
      (made) => {
        remember(url, made);
        if (!signal.aborted) setSound({ url, sound: made });
      },
      () => undefined,
    );
    return () => closed.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [url]);
  return url && sound?.url === url ? sound.sound : null;
}

async function blobAt(url: string): Promise<Blob> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(response.statusText);
  return response.blob();
}
