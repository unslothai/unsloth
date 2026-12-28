// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import {
  type TranscriptDetails,
  type TranscriptSegment,
  type TranscriptWord,
  paragraphs,
  spaceBetween,
} from "../transcript-model.ts";

type Span = readonly [from: number, to: number];

export interface SpokenWord {
  text: string;
  space: boolean;
  start: number;
  end: number;
  line: number;
  confidence?: number;
  own: Span | null;
}

export interface SpokenLine {
  from: number;
  to: number;
  start: number;
  speaker?: string;
}

export type SpokenTiming = "words" | "lines" | "guess" | "none";

export interface Spoken {
  words: SpokenWord[];
  lines: SpokenLine[];
  timing: SpokenTiming;
}

export interface Turn {
  speaker?: string;
  from: number;
  to: number;
}

export type TranscriptContent = Pick<
  TranscriptDetails,
  "segments" | "words"
> & { text: string };

interface Token {
  text: string;
  at: number;
  space: boolean;
}

const UNSPACED =
  /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Thai}\p{Script=Lao}\p{Script=Khmer}\p{Script=Myanmar}]/u;
const SENTENCE_END = /[.!?…。！？]["'”’)\]]*$/;
const LONG_TURN = 60;
const PAUSE_BREAK_S = 1.5;
const PAUSE_BREAK_WORDS = 8;
const LOOK_AHEAD = 4;

let segmenter: Intl.Segmenter | undefined;

export function tokensOf(text: string): Token[] {
  const tokens: Token[] = [];
  for (const { 0: chunk, index } of text.matchAll(/\S+/g)) {
    if (!UNSPACED.test(chunk)) {
      tokens.push({ text: chunk, at: index, space: true });
      continue;
    }
    segmenter ??= new Intl.Segmenter(undefined, { granularity: "word" });
    const first = tokens.length;
    let opened = false;
    for (const part of segmenter.segment(chunk)) {
      const last = tokens[tokens.length - 1];
      if (tokens.length > first && (opened || !part.isWordLike)) {
        last.text += part.segment;
        opened &&= !part.isWordLike;
        continue;
      }
      opened = !part.isWordLike;
      tokens.push({
        text: part.segment,
        at: index + part.index,
        space: tokens.length === first,
      });
    }
  }
  return tokens;
}

const lettersOf = (text: string) =>
  text.toLowerCase().replace(/[^\p{L}\p{M}\p{N}]/gu, "");

function match(
  tokens: readonly Token[],
  words: readonly string[],
): (Span | null)[] {
  const letters = words.map(lettersOf);
  const reach = (wanted: string, from: number): number => {
    let have = "";
    let at = from;
    while (at < letters.length && have.length < wanted.length)
      have += letters[at++];
    return have === wanted ? at : -1;
  };
  let next = 0;
  const found = tokens.map(({ text }): Span | null => {
    const wanted = lettersOf(text);
    if (!wanted) return null;
    for (
      let skip = 0;
      skip <= LOOK_AHEAD && next + skip < letters.length;
      skip += 1
    ) {
      const to = reach(wanted, next + skip);
      if (to < 0) continue;
      const from = next + skip;
      next = to;
      return [from, to];
    }
    return null;
  });
  return found.every((span) => span === null) && tokens.length === words.length
    ? tokens.map((_, index) => [index, index + 1])
    : found;
}

function voicedIn(from: number, to: number, pauses: readonly Span[]): Span[] {
  const parts: Span[] = [];
  let at = from;
  for (const [start, end] of pauses) {
    if (end <= at || start >= to) continue;
    if (start > at) parts.push([at, start]);
    at = Math.min(to, end);
  }
  if (at < to) parts.push([at, to]);
  return parts.length > 0 ? parts : [[from, to]];
}

function spread(texts: readonly string[], parts: readonly Span[]): Span[] {
  const total = parts.reduce((sum, [from, to]) => sum + (to - from), 0);
  const weights = texts.map((text) => [...text].length + 1);
  const all = weights.reduce((sum, weight) => sum + weight, 0);
  const placed = (share: number, ending: boolean): number => {
    let left = share * total;
    for (const [from, to] of parts) {
      const size = to - from;
      if (ending ? left <= size : left < size) return from + left;
      left -= size;
    }
    return parts[parts.length - 1][1];
  };
  let done = 0;
  return weights.map((weight) => {
    const from = placed(done / all, false);
    done += weight;
    return [from, Math.max(from, placed(done / all, true))];
  });
}

function timed(
  tokens: readonly Token[],
  line: number,
  segment: Pick<TranscriptSegment, "start" | "end">,
  words: readonly TranscriptWord[],
  offset: number,
  pauses: readonly Span[],
): SpokenWord[] {
  const spans =
    words.length > 0
      ? match(
          tokens,
          words.map(({ word }) => word),
        )
      : [];
  const out: SpokenWord[] = [];
  let index = 0;
  while (index < tokens.length) {
    const own = spans[index];
    if (own) {
      const last = words[own[1] - 1];
      const sure = words.slice(...own).map((word) => word.confidence);
      out.push({
        text: tokens[index].text,
        space: tokens[index].space,
        start: words[own[0]].start,
        end: last.end,
        line,
        ...(sure.every((value) => value !== undefined) && {
          confidence: Math.min(...(sure as number[])),
        }),
        own: [own[0] + offset, own[1] + offset],
      });
      index += 1;
      continue;
    }
    let until = index;
    while (until < tokens.length && !spans[until]) until += 1;
    const from = out[out.length - 1]?.end ?? segment.start;
    const next = spans[until];
    const to = Math.max(from, next ? words[next[0]].start : segment.end);
    const run = tokens.slice(index, until);
    const times = spread(
      run.map(({ text }) => text),
      voicedIn(from, to, pauses),
    );
    run.forEach(({ text, space }, i) =>
      out.push({
        text,
        space,
        start: times[i][0],
        end: times[i][1],
        line,
        own: null,
      }),
    );
    index = until;
  }
  return out;
}

export function spokenOf(
  text: string,
  {
    segments,
    words,
    duration,
  }: Pick<TranscriptDetails, "segments" | "words" | "duration">,
  pauses: readonly Span[] = [],
): Spoken {
  const out: Spoken = { words: [], lines: [], timing: "none" };
  if (segments.length === 0) {
    const tokens = tokensOf(text);
    let line = 0;
    let read = 0;
    out.words = timed(
      tokens,
      0,
      { start: 0, end: duration ?? 0 },
      words,
      0,
      words.length > 0 ? [] : pauses,
    ).map((word, index) => {
      if (index > 0 && text.slice(read, tokens[index].at).includes("\n"))
        line += 1;
      read = tokens[index].at;
      return { ...word, line };
    });
    out.timing = words.length > 0 ? "words" : duration ? "guess" : "none";
  } else {
    let next = 0;
    segments.forEach((segment, line) => {
      const until = segments[line + 1]?.start ?? Number.POSITIVE_INFINITY;
      const from = next;
      while (
        next < words.length &&
        (words[next].start + words[next].end) / 2 < until
      )
        next += 1;
      const said = timed(
        tokensOf(segment.text),
        line,
        segment,
        words.slice(from, next),
        from,
        pauses,
      );
      const last = out.words[out.words.length - 1];
      if (last && said[0])
        said[0].space = spaceBetween(last.text, said[0].text);
      out.words.push(...said);
    });
    out.timing = words.length > 0 ? "words" : "lines";
  }
  for (const [index, word] of out.words.entries()) {
    const last = out.lines[out.lines.length - 1];
    if (last && out.words[index - 1].line === word.line) last.to = index + 1;
    else
      out.lines.push({
        from: index,
        to: index + 1,
        start: Math.min(word.start, segments[word.line]?.start ?? word.start),
        speaker: segments[word.line]?.speaker,
      });
  }
  return out;
}

function lastWithin(
  count: number,
  startOf: (index: number) => number,
  seconds: number,
) {
  let low = -1;
  let high = count - 1;
  while (low < high) {
    const middle = (low + high + 1) >> 1;
    if (startOf(middle) <= seconds) low = middle;
    else high = middle - 1;
  }
  return low;
}

export function wordAt({ words, lines }: Spoken, seconds: number): number {
  const line =
    lines[lastWithin(lines.length, (index) => lines[index].start, seconds)];
  if (!line) return -1;
  return (
    line.from +
    lastWithin(
      line.to - line.from,
      (index) => words[line.from + index].start,
      seconds,
    )
  );
}

export function turnsOf({ words, lines }: Spoken, textBreaks: boolean): Turn[] {
  const turns: Turn[] = [];
  for (const line of lines) {
    const last = turns[turns.length - 1];
    const gap = last ? line.start - words[last.to - 1].end : 0;
    const joins =
      last &&
      !textBreaks &&
      last.speaker === line.speaker &&
      !(gap >= PAUSE_BREAK_S && last.to - last.from >= PAUSE_BREAK_WORDS);
    if (joins) last.to = line.to;
    else turns.push({ speaker: line.speaker, from: line.from, to: line.to });
  }
  return turns.flatMap((turn) => {
    const parts: Turn[] = [];
    let from = turn.from;
    for (let index = turn.from; index < turn.to; index += 1) {
      const enough =
        index + 1 - from >= LONG_TURN && turn.to - index > LONG_TURN / 4;
      if (
        index + 1 < turn.to &&
        !(enough && SENTENCE_END.test(words[index].text))
      )
        continue;
      parts.push({ ...turn, from, to: index + 1 });
      from = index + 1;
    }
    return parts;
  });
}

function splice(text: string, { at, text: old }: Token, next: string): string {
  const after = text.slice(at + old.length);
  if (next) return text.slice(0, at) + next + after;
  const before = text.slice(0, at);
  return before.trim() ? before.trimEnd() + after : before + after.trimStart();
}

export function fixWord(
  content: TranscriptContent,
  spoken: Spoken,
  index: number,
  typed: string,
): TranscriptContent {
  const word = spoken.words[index];
  const next = typed.replace(/\s+/g, " ").trim();
  if (!word || next === word.text || (!next && spoken.words.length === 1))
    return content;
  const fixed = { ...content };

  if (word.own) {
    const [from, to] = word.own;
    const texts = tokensOf(next).map((token) => token.text);
    const times = spread(texts.length > 0 ? texts : [""], [
      [content.words[from].start, content.words[to - 1].end],
    ]);
    fixed.words = [
      ...content.words.slice(0, from),
      ...texts.map((text, i) => ({
        start: times[i][0],
        end: times[i][1],
        word: text,
      })),
      ...content.words.slice(to),
    ];
  }

  const line = spoken.lines.find(({ from, to }) => index >= from && index < to);
  if (content.segments.length > 0 && line) {
    const segment = content.segments[word.line];
    const text = splice(
      segment.text,
      tokensOf(segment.text)[index - line.from],
      next,
    );
    fixed.segments = content.segments.flatMap((item) =>
      item !== segment ? [item] : text.trim() ? [{ ...segment, text }] : [],
    );
  }

  const tokens = tokensOf(content.text);
  const same =
    tokens.length === spoken.words.length && tokens[index].text === word.text;
  fixed.text = same
    ? splice(content.text, tokens[index], next)
    : (paragraphs(
        fixed.segments.map((item) => ({ ...item, speaker: undefined })),
      )[0]?.text ?? "");
  return fixed;
}
