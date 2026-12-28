// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";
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
/** An upload does not say how long it is, and a small file can hold hours. */
const MAX_UNKNOWN_BYTES = 12 * 1024 * 1024;
const MAX_SECONDS = 10 * 60;
const AT_ONCE = 3;
const KEPT = 400;

const known = new Map<string, RecordSound>();
const loading = new Map<string, Promise<RecordSound | null>>();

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

export async function soundOfBlob(blob: Blob): Promise<RecordSound> {
  const context = new OfflineAudioContext(1, 1, 22050);
  const buffer = await context.decodeAudioData(await blob.arrayBuffer());
  return soundFromSamples(
    Array.from({ length: buffer.numberOfChannels }, (_, i) =>
      buffer.getChannelData(i),
    ),
    buffer.sampleRate,
  );
}

/** Decoded here when it is short; otherwise the server sends its outline. */
export async function readItemSound(item: LibraryItem): Promise<RecordSound> {
  let seconds = item.audio?.durationS ?? item.media?.durationS ?? null;
  const most =
    seconds === null && streamsPreview(item.id, "audio")
      ? MAX_UNKNOWN_BYTES
      : MAX_BYTES;
  if ((seconds ?? 0) <= MAX_SECONDS && (item.sizeBytes ?? 0) <= most) {
    try {
      const blob = await fetchLibraryBlob(item, item.contentType, most);
      seconds ??= await secondsOf(blob);
      if ((seconds ?? blob.size / UNKNOWN_BYTES_PER_SECOND) <= MAX_SECONDS)
        return await soundOfBlob(blob);
    } catch {}
  }
  return soundFromPeaks(await fetchLibraryPeaks(item), seconds);
}

function loadOnce(
  key: string,
  read: () => Promise<RecordSound>,
): Promise<RecordSound | null> {
  const had = known.get(key);
  if (had) return Promise.resolve(had);
  const busy = loading.get(key);
  if (busy) return busy;
  const next = oneOfFew<RecordSound | null>(read)
    .catch(() => null)
    .then((sound) => {
      if (sound) remember(key, sound);
      loading.delete(key);
      return sound;
    });
  loading.set(key, next);
  return next;
}

export const loadItemSound = (item: LibraryItem) =>
  loadOnce(itemVersion(item), () => readItemSound(item));

const outlineKey = (item: LibraryItem) => `outline:${itemVersion(item)}`;
const loadItemOutline = (item: LibraryItem) =>
  loadOnce(outlineKey(item), async () => {
    try {
      return soundFromPeaks(
        await fetchLibraryPeaks(item),
        item.audio?.durationS ?? item.media?.durationS ?? null,
      );
    } catch {
      return readItemSound(item);
    }
  });

function useSounds(
  items: readonly LibraryItem[],
  read: (item: LibraryItem) => RecordSound | undefined,
  load: (item: LibraryItem) => Promise<RecordSound | null>,
): readonly (RecordSound | null)[] {
  const key = items.map(itemVersion).join("|");
  const [, redraw] = useState(0);
  // biome-ignore lint/correctness/useExhaustiveDependencies: the items change on every refresh
  useEffect(() => {
    let live = true;
    for (const item of items)
      if (!read(item)) void load(item).then(() => live && redraw((n) => n + 1));
    return () => {
      live = false;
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
    let live = true;
    void oneOfFew(async () =>
      soundOfBlob(await (read ? read() : blobAt(url))),
    ).then(
      (made) => {
        remember(url, made);
        if (live) setSound({ url, sound: made });
      },
      () => undefined,
    );
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [url]);
  return url && sound?.url === url ? sound.sound : null;
}

async function blobAt(url: string): Promise<Blob> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(response.statusText);
  return response.blob();
}
