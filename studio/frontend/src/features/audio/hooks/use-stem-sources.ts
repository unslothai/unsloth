// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { BlobUrlCache } from "@/lib/blob-url-cache";
import { useEffect, useState } from "react";
import { fetchAudioBlob, fetchAudioPeaks } from "../api";
import { decodePeaks } from "../components/waveform-decode";

const PEAKS_CAP = 64;
const peaksByClip = new Map<string, readonly number[]>();

function rememberPeaks(clipId: string, peaks: readonly number[]): void {
  peaksByClip.delete(clipId);
  peaksByClip.set(clipId, peaks);
  while (peaksByClip.size > PEAKS_CAP) {
    const oldest = peaksByClip.keys().next().value;
    if (oldest === undefined) break;
    peaksByClip.delete(oldest);
  }
}

function cachedPeaks(clipId: string): readonly number[] | undefined {
  const peaks = peaksByClip.get(clipId);
  if (peaks) rememberPeaks(clipId, peaks);
  return peaks;
}

export interface StemSourceInput {
  clipId: string;
  url: string;
}

export interface StemSources {
  srcById: Readonly<Record<string, string>>;
  peaksById: Readonly<Record<string, readonly number[]>>;
  failedIds: readonly string[];
}

const EMPTY: StemSources = { srcById: {}, peaksById: {}, failedIds: [] };

function groupKey(stems: readonly StemSourceInput[]): string {
  return stems.map((stem) => `${stem.clipId}\u0000${stem.url}`).join("\u0001");
}

/** Not the gallery's LRU, which would evict stems mid-playback. */
export function useStemSources(
  stems: readonly StemSourceInput[],
  attempt = 0,
): StemSources {
  const key = groupKey(stems);
  const stateKey = `${attempt}\u0002${key}`;
  const [state, setState] = useState<{ key: string } & StemSources>({
    key: "",
    ...EMPTY,
  });

  useEffect(() => {
    if (!key) return;
    const group: StemSourceInput[] = key.split("\u0001").map((entry) => {
      const [clipId, url] = entry.split("\u0000");
      return { clipId, url };
    });
    let cancelled = false;
    const cache = new BlobUrlCache(Number.POSITIVE_INFINITY);
    const peaksById: Record<string, readonly number[]> = {};
    const failedIds: string[] = [];
    const blobs = new Map<string, Blob>();
    for (const { clipId } of group) {
      const peaks = cachedPeaks(clipId);
      if (peaks) peaksById[clipId] = peaks;
    }
    const publish = () => {
      if (cancelled) return;
      setState({
        key: stateKey,
        srcById: cache.toRecord(),
        peaksById: { ...peaksById },
        failedIds: [...failedIds],
      });
    };
    publish();

    const loadSrc = async ({ clipId, url }: StemSourceInput) => {
      try {
        const blob = await fetchAudioBlob(url);
        if (cancelled) return;
        cache.set(clipId, URL.createObjectURL(blob), blob.size);
        blobs.set(clipId, blob);
      } catch {
        if (cancelled) return;
        failedIds.push(clipId);
      }
      publish();
    };

    void (async () => {
      const loads = new Map(
        group.map((stem) => [stem.clipId, loadSrc(stem)] as const),
      );
      for (const { clipId, url } of group) {
        await loads.get(clipId);
        if (cancelled) return;
        const blob = blobs.get(clipId);
        blobs.delete(clipId);
        if (peaksById[clipId] || !blob) continue;
        try {
          const { peaks } = await decodePeaks(blob, () => fetchAudioPeaks(url));
          if (!peaks) continue;
          rememberPeaks(clipId, peaks);
          if (cancelled) return;
          peaksById[clipId] = peaks;
          publish();
        } catch {
          // Undecodable: the row keeps its flat placeholder and still plays.
        }
      }
    })();

    return () => {
      cancelled = true;
      cache.clear();
    };
  }, [key, stateKey]);

  return state.key === stateKey ? state : EMPTY;
}
