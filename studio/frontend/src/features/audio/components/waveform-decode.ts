// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { computePeaks } from "./waveform-peaks";

export const DECODE_MAX_BYTES = 60 * 1024 * 1024;
const DECODE_MAX_SECONDS = 10 * 60;
const PROBE_MIN_BYTES = 1024 * 1024;
export const UNKNOWN_BYTES_PER_SECOND = 16_000;

export interface DecodedAudio {
  peaks: number[] | null;
  durationS: number | null;
}

// Also reads some containers that Web Audio cannot decode.
function mediaDuration(blob: Blob): Promise<number | null> {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(blob);
    const audio = new Audio();
    const done = (value: number | null) => {
      URL.revokeObjectURL(url);
      resolve(value);
    };
    audio.preload = "metadata";
    audio.onloadedmetadata = () =>
      done(Number.isFinite(audio.duration) ? audio.duration : null);
    audio.onerror = () => done(null);
    audio.src = url;
  });
}

export async function secondsOf(blob: Blob): Promise<number | null> {
  const head = new DataView(await blob.slice(0, 32).arrayBuffer());
  const wav =
    head.byteLength === 32 &&
    head.getUint32(0) === 0x52494646 &&
    head.getUint32(12) === 0x666d7420;
  const bytesPerSecond = wav ? head.getUint32(28, true) : 0;
  return bytesPerSecond > 0 ? blob.size / bytesPerSecond : mediaDuration(blob);
}

export async function decodePeaks(
  blob: Blob | null,
  serverPeaks?: () => Promise<number[] | null>,
): Promise<DecodedAudio> {
  const tooLarge = !blob || blob.size > DECODE_MAX_BYTES;
  if (tooLarge || (serverPeaks && blob.size > PROBE_MIN_BYTES)) {
    const durationS = blob && (await secondsOf(blob));
    const seconds = durationS ?? (blob?.size ?? 0) / UNKNOWN_BYTES_PER_SECOND;
    if (tooLarge || seconds > DECODE_MAX_SECONDS) {
      const peaks = await serverPeaks?.().catch(() => null);
      return { peaks: peaks ?? null, durationS };
    }
  }
  const Offline =
    window.OfflineAudioContext ||
    (
      window as unknown as {
        webkitOfflineAudioContext?: typeof OfflineAudioContext;
      }
    ).webkitOfflineAudioContext;
  try {
    const context = new Offline(1, 1, 22050);
    // The Blob itself: CSP blocks fetching blob: URLs.
    const buffer = await context.decodeAudioData(await blob.arrayBuffer());
    const channels = Array.from(
      { length: buffer.numberOfChannels },
      (_, index) => buffer.getChannelData(index),
    );
    return { peaks: computePeaks(channels), durationS: buffer.duration };
  } catch {
    return { peaks: null, durationS: await mediaDuration(blob) };
  }
}
