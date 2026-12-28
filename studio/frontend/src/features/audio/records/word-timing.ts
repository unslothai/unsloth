// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


export interface TimedWord {
  text: string;
  start: number;
  end: number;
}

type Pause = readonly [from: number, to: number];

const TAG = /^\[[^\]]*\]$|^<[^>]*>$/;
const STOPS = /[.!?…]["”’')\]]*$/;
const BREAKS = /[,;:—–]["”’')\]]*$/;
/** A pause this far, as a share of the clip, from where a sentence should end is some other pause. */
const REACH = 0.16;

const weight = (word: string) => {
  if (TAG.test(word)) return 0;
  const letters = word.replace(/[^\p{L}\p{N}]/gu, "");
  const digits = letters.replace(/\D/g, "").length;
  return letters.length + digits * 2 + 1.2;
};

export function timeWords(
  text: string,
  seconds: number,
  pauses: readonly Pause[],
): TimedWord[] {
  const words = text.split(/\s+/).filter(Boolean);
  if (words.length === 0 || !(seconds > 0)) return [];
  const lead = pauses[0]?.[0] === 0 ? pauses[0][1] : 0;
  const last = pauses.at(-1);
  const tail =
    last && last[1] >= seconds - 0.05 && last[0] > lead ? last[0] : seconds;
  const inner = pauses.filter(
    ([from, to]) => from >= lead && to <= tail && from > 0,
  );
  const voiced = (to: number) =>
    inner.reduce(
      (left, [a, b]) => left - Math.max(0, Math.min(to, b) - Math.min(to, a)),
      to - lead,
    );
  const total = voiced(tail);
  const heavy = words.map(weight);
  const sum = heavy.reduce((a, b) => a + b, 0) || 1;

  interface Anchor {
    word: number;
    until: number;
    from: number;
  }
  const anchors: Anchor[] = [];
  let run = 0;
  let next = 0;
  words.forEach((word, i) => {
    run += heavy[i];
    if (i === words.length - 1) return;
    const stop = STOPS.test(word);
    if (!stop && !BREAKS.test(word)) return;
    const expected = (run / sum) * total;
    let best = -1;
    let cost = REACH * total * (stop ? 1 : 0.6);
    for (let p = next; p < inner.length; p += 1) {
      const [from, to] = inner[p];
      const off = Math.abs(voiced(from) - expected) - (to - from) * 0.5;
      if (off < cost) {
        cost = off;
        best = p;
      }
    }
    if (best < 0) return;
    anchors.push({ word: i, until: inner[best][0], from: inner[best][1] });
    next = best + 1;
  });

  const timed: TimedWord[] = [];
  let at = lead;
  let first = 0;
  for (const anchor of [
    ...anchors,
    { word: words.length - 1, until: tail, from: tail },
  ]) {
    const slice = heavy.slice(first, anchor.word + 1);
    const share = slice.reduce((a, b) => a + b, 0) || 1;
    const here = inner.filter(([from, to]) => from > at && to < anchor.until);
    const span =
      anchor.until - at - here.reduce((a, [from, to]) => a + to - from, 0);
    const clock = (done: number) => {
      let time = at + done * span;
      for (const [from, to] of here) if (time >= from) time += to - from;
      return time;
    };
    let done = 0;
    slice.forEach((value, i) => {
      const start = clock(done / share);
      done += value;
      timed.push({
        text: words[first + i],
        start,
        end: i === slice.length - 1 ? anchor.until : clock(done / share),
      });
    });
    first = anchor.word + 1;
    at = anchor.from;
  }
  return timed;
}

export function wordAt(words: readonly TimedWord[], seconds: number): number {
  let low = 0;
  let high = words.length - 1;
  let found = -1;
  while (low <= high) {
    const middle = (low + high) >> 1;
    if (words[middle].start <= seconds + 0.02) {
      found = middle;
      low = middle + 1;
    } else high = middle - 1;
  }
  return found;
}
