// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const DECODE_MAX_BYTES = 60 * 1024 * 1024;
export const UNKNOWN_BYTES_PER_SECOND = 16_000;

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
