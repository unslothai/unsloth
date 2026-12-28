// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


export interface LiveChunk {
  samples: Float32Array;
  seconds: number;
  speech: boolean;
}

export interface LiveRun {
  seconds: number;
  took: number;
}

const MIN_S = 4;
const MAX_S = 6;
const FRAME_S = 0.02;
const PAUSE_S = 0.26;
const SPEECH_S = 0.2;
const FLOOR = 0.0035;

export class LiveCutter {
  private readonly rate: number;
  private readonly frame: number;
  private held = new Float32Array(0);

  constructor(rate: number) {
    this.rate = rate;
    this.frame = Math.max(1, Math.round(rate * FRAME_S));
  }

  push(samples: Float32Array): LiveChunk | null {
    const next = new Float32Array(this.held.length + samples.length);
    next.set(this.held);
    next.set(samples, this.held.length);
    this.held = next;
    if (this.held.length < MIN_S * this.rate) return null;
    const levels = this.levels();
    const quiet = quietLevel(levels);
    const pause = Math.ceil(PAUSE_S / FRAME_S);
    const tail = levels.slice(-pause);
    if (tail.every((level) => level < quiet))
      return this.cut((levels.length - pause / 2) * this.frame, levels, quiet);
    if (this.held.length < MAX_S * this.rate) return null;
    return this.cut(
      softest(levels, Math.round(MIN_S / FRAME_S)) * this.frame,
      levels,
      quiet,
    );
  }

  flush(): LiveChunk | null {
    if (this.held.length === 0) return null;
    const levels = this.levels();
    return this.cut(this.held.length, levels, quietLevel(levels));
  }

  private levels(): number[] {
    const count = Math.floor(this.held.length / this.frame);
    return Array.from({ length: count }, (_, index) => {
      let sum = 0;
      for (let i = index * this.frame; i < (index + 1) * this.frame; i += 1)
        sum += this.held[i] * this.held[i];
      return Math.sqrt(sum / this.frame);
    });
  }

  private cut(at: number, levels: readonly number[], quiet: number): LiveChunk {
    const end = Math.min(this.held.length, Math.round(at));
    const samples = this.held.slice(0, end);
    this.held = this.held.slice(end);
    const loud = levels.filter((level) => level >= quiet).length * FRAME_S;
    return {
      samples,
      seconds: samples.length / this.rate,
      speech: loud >= SPEECH_S,
    };
  }
}

function quietLevel(levels: readonly number[]): number {
  if (levels.length === 0) return FLOOR;
  const sorted = [...levels].sort((a, b) => a - b);
  const room = sorted[Math.floor(sorted.length * 0.1)];
  const voice = sorted[Math.floor(sorted.length * 0.95)];
  return Math.max(FLOOR, Math.min(room * 2.5, voice * 0.35), voice * 0.08);
}

function softest(levels: readonly number[], from: number): number {
  const width = 5;
  let best = levels.length;
  let least = Number.POSITIVE_INFINITY;
  for (let at = from; at + width <= levels.length; at += 1) {
    let sum = 0;
    for (let i = at; i < at + width; i += 1) sum += levels[i];
    if (sum < least) {
      least = sum;
      best = at + width / 2;
    }
  }
  return best;
}

const LATELY = 3;

// Averaged, so one slow answer does not stop live words. The first also warms the model up.
export function fallsBehind(runs: readonly LiveRun[]): boolean {
  const from = Math.max(0, runs.length - LATELY);
  const late = runs
    .slice(from)
    .reduce((sum, { seconds, took }, i) => sum + took - seconds * (from + i === 0 ? 2 : 1), 0);
  return late > 0;
}

const NO_SPACE =
  /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Thai}\p{Script=Lao}\p{Script=Khmer}。、！？]$/u;

export function joinLive(text: string, next: string): string {
  const more = next.trim();
  if (!text || !more) return text || more;
  return NO_SPACE.test(text) ? text + more : `${text} ${more}`;
}
