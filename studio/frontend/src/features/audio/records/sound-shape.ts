// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


export interface RecordSound {
  seconds: number | null;
  fine: Float32Array;
  pauses: readonly (readonly [from: number, to: number])[];
}

const FINE = 3000;
const FRAME_S = 0.02;
const PAUSE_S = 0.18;
const SILENT = 0.001;

export function soundFromSamples(
  channels: readonly Float32Array[],
  sampleRate: number,
): RecordSound {
  const length = channels.reduce((most, one) => Math.max(most, one.length), 0);
  const seconds = length / sampleRate;
  const step = Math.max(1, Math.round(sampleRate * FRAME_S));
  const frames = Math.max(1, Math.ceil(length / step));
  const power = new Float32Array(frames);
  const fine = new Float32Array(Math.min(FINE, Math.max(60, length)));
  for (const channel of channels) {
    for (let i = 0; i < channel.length; i += 1) {
      const value = channel[i];
      power[Math.floor(i / step)] += value * value;
      const at = Math.min(
        fine.length - 1,
        Math.floor((i / length) * fine.length),
      );
      const size = value < 0 ? -value : value;
      if (size > fine[at]) fine[at] = size;
    }
  }
  const level = power.map((sum) =>
    Math.sqrt(sum / (step * Math.max(1, channels.length))),
  );
  return {
    seconds,
    fine: scaled(fine),
    pauses: pausesIn(level, FRAME_S, seconds),
  };
}

export function soundFromPeaks(
  peaks: readonly number[],
  seconds: number | null,
): RecordSound {
  const level = Float32Array.from(peaks);
  return { seconds, fine: scaled(level), pauses: [] };
}

function scaled(values: Float32Array): Float32Array {
  const top = values.reduce((most, value) => Math.max(most, value), 0);
  return top < SILENT
    ? values.map(() => 0)
    : values.map((value) => value / top);
}

function pausesIn(level: Float32Array, frame: number, seconds: number) {
  const sorted = Float32Array.from(level).sort();
  const speech = sorted[Math.floor(sorted.length * 0.9)] ?? 0;
  const quiet = Math.max(SILENT, speech * 0.09);
  const found: [number, number][] = [];
  let from = -1;
  for (let i = 0; i <= level.length; i += 1) {
    const silent = i < level.length && level[i] < quiet;
    if (silent && from < 0) from = i;
    if (!silent && from >= 0) {
      if ((i - from) * frame >= PAUSE_S)
        found.push([from * frame, Math.min(seconds, i * frame)]);
      from = -1;
    }
  }
  return found;
}
