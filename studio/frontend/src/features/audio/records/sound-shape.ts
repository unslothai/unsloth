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
const BLOCK_MS = 8;

/** Millions of samples: `rest` lets the page draw between two blocks and says whether to go on. */
export async function soundFromSamples(
  channels: readonly Float32Array[],
  sampleRate: number,
  rest: () => Promise<boolean>,
): Promise<RecordSound | null> {
  const length = channels.reduce((most, one) => Math.max(most, one.length), 0);
  const seconds = length / sampleRate;
  const step = Math.max(1, Math.round(sampleRate * FRAME_S));
  const frames = Math.max(1, Math.ceil(length / step));
  const power = new Float32Array(frames);
  const fine = new Float32Array(Math.min(FINE, Math.max(60, length)));
  const starts = barStarts(length, fine.length);
  let until = performance.now() + BLOCK_MS;
  for (const channel of channels) {
    let i = 0;
    let bar = 0;
    for (let frame = 0; i < channel.length; ) {
      const end = Math.min(channel.length, (frame + 1) * step, starts[bar + 1]);
      let sum = power[frame];
      let top = fine[bar];
      for (; i < end; i += 1) {
        const value = channel[i];
        sum = Math.fround(sum + value * value);
        const size = value < 0 ? -value : value;
        if (size > top) top = size;
      }
      power[frame] = sum;
      fine[bar] = top;
      if (i === (frame + 1) * step) frame += 1;
      while (i === starts[bar + 1] && bar < fine.length - 1) bar += 1;
      if (performance.now() < until) continue;
      if (!(await rest())) return null;
      until = performance.now() + BLOCK_MS;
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

/** The first sample of each bar, where `i / length * bars` reaches it, and the end. */
function barStarts(length: number, bars: number): Uint32Array {
  const starts = new Uint32Array(bars + 1);
  for (let bar = 1; bar < bars; bar += 1) {
    let i = Math.max(0, Math.floor((bar * length) / bars) - 1);
    while ((i / length) * bars < bar) i += 1;
    starts[bar] = i;
  }
  starts[bars] = length;
  return starts;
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
