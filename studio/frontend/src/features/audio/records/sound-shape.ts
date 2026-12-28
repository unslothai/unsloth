// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


export interface RecordSound {
  seconds: number | null;
  loud: Float32Array;
  fine: Float32Array;
  pauses: readonly (readonly [from: number, to: number])[];
}

const LOUD = 900;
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
    loud: evened(level),
    fine: scaled(fine),
    pauses: pausesIn(level, FRAME_S, seconds),
  };
}

export function soundFromPeaks(
  peaks: readonly number[],
  seconds: number | null,
): RecordSound {
  const level = Float32Array.from(peaks);
  return { seconds, loud: evened(level), fine: scaled(level), pauses: [] };
}

function scaled(values: Float32Array): Float32Array {
  const top = values.reduce((most, value) => Math.max(most, value), 0);
  return top < SILENT
    ? values.map(() => 0)
    : values.map((value) => value / top);
}

function evened(level: Float32Array): Float32Array {
  const out = new Float32Array(LOUD);
  const reach = Math.max(1, level.length / LOUD);
  for (let i = 0; i < LOUD; i += 1) {
    const middle = ((i + 0.5) / LOUD) * level.length;
    const from = Math.max(0, Math.floor(middle - reach));
    const to = Math.min(level.length, Math.ceil(middle + reach));
    let sum = 0;
    for (let j = from; j < to; j += 1) sum += level[j];
    out[i] = sum / Math.max(1, to - from);
  }
  const sorted = Float32Array.from(out).sort();
  const low = sorted[Math.floor(LOUD * 0.04)];
  const high = sorted[Math.floor(LOUD * 0.98)];
  if (high < SILENT) return out.fill(0);
  const span = Math.max(high - low, high * 0.25);
  return out.map((value) => Math.min(1, Math.max(0, (value - low) / span)));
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
