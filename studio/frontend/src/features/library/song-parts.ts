// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Players of their own drift apart in Safari, so the parts of a song become the channels of one sound.
// Free of app imports so the node test runner can load it directly.

const SIDES = 2;
/** Nine minutes in four parts. */
const MOST_BYTES = 400 * 1024 * 1024;
const HEADER_BYTES = 68;
/** What marks plain PCM in a WAV of more than two channels. */
const PCM = [1, 0, 0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113];

function wavHeader(bytes: number, channels: number, rate: number): ArrayBuffer {
  const view = new DataView(new ArrayBuffer(HEADER_BYTES));
  const text = (at: number, words: string) =>
    [...words].forEach((letter, i) =>
      view.setUint8(at + i, letter.charCodeAt(0)),
    );
  text(0, "RIFF");
  view.setUint32(4, HEADER_BYTES - 8 + bytes, true);
  text(8, "WAVEfmt ");
  view.setUint32(16, 40, true);
  view.setUint16(20, 0xfffe, true);
  view.setUint16(22, channels, true);
  view.setUint32(24, rate, true);
  view.setUint32(28, rate * channels * 2, true);
  view.setUint16(32, channels * 2, true);
  view.setUint16(34, 16, true);
  view.setUint16(36, 22, true);
  view.setUint16(38, 16, true);
  PCM.forEach((byte, i) => view.setUint8(44 + i, byte));
  text(60, "data");
  view.setUint32(64, bytes, true);
  return view.buffer;
}

/** Two channels for each part, in order, as long as the first of them. */
export async function joinParts(
  urls: readonly string[],
  decode: (data: ArrayBuffer) => Promise<AudioBuffer>,
  signal: AbortSignal,
): Promise<Blob> {
  const channels = urls.length * SIDES;
  let samples = new Int16Array(0);
  let rate = 0;
  for (const [part, url] of urls.entries()) {
    const response = await fetch(url, { signal });
    if (!response.ok) throw new Error(response.statusText);
    const sound = await decode(await response.arrayBuffer());
    signal.throwIfAborted();
    if (part === 0) {
      if (sound.length * channels * 2 > MOST_BYTES) throw new Error("too long");
      samples = new Int16Array(sound.length * channels);
      rate = sound.sampleRate;
    }
    const frames = Math.min(sound.length, samples.length / channels);
    for (let side = 0; side < SIDES; side++) {
      const from = sound.getChannelData(
        Math.min(side, sound.numberOfChannels - 1),
      );
      for (let i = 0, to = part * SIDES + side; i < frames; i++, to += channels)
        samples[to] = Math.max(-1, Math.min(1, from[i])) * 32767;
    }
  }
  return new Blob([wavHeader(samples.byteLength, channels, rate), samples], {
    type: "audio/wav",
  });
}

/** Sends each part's two channels through a level of its own. */
export function levelsFor(
  source: AudioNode,
  ids: readonly string[],
): ReadonlyMap<string, GainNode> {
  const { context } = source;
  source.disconnect();
  const channels = context.createChannelSplitter(ids.length * SIDES);
  source.connect(channels);
  return new Map(
    ids.map((id, part) => {
      const both = context.createChannelMerger(SIDES);
      for (let side = 0; side < SIDES; side++)
        channels.connect(both, part * SIDES + side, side);
      const level = context.createGain();
      both.connect(level).connect(context.destination);
      return [id, level];
    }),
  );
}
