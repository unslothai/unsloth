// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import type { VoiceCard } from "../records/voice-cards";
import { lettersToSay } from "../text-language.ts";
import { NARRATOR, type Story, type StoryChapter } from "./story-text.ts";
import type { Saying } from "./story-words.ts";

export interface StoryLine {
  id: string;
  spans: string[];
  text: string;
  spoken: string;
  speaker: string;
  voice: VoiceCard;
  gap: number;
}
export interface StoryPart {
  title: string;
  prompt: string;
  lines: StoryLine[];
}
export type StoryKind = "story" | "talk" | "long";

const MOST = 400;
const MOST_LINES = 1000;
const GAP = { inside: 0.1, split: 0.15, line: 0.35, paragraph: 0.5, heading: 0.9, scene: 1.3 };
const SECONDS_A_LETTER = 1 / 15;

const SENTENCE_END = /[.!?…]+["”’»)\]]*(?=\s)|[。！？]+["”’」』）]*/gu;
const SHORT = /(?:^|\s)(?:Mr|Mrs|Ms|Dr|St|Prof|Capt|Sgt|No|vs|etc|e\.g|i\.e|\p{Lu})\.$/u;

function sentences(text: string): string[] {
  const out: string[] = [];
  let from = 0;
  for (const match of text.matchAll(SENTENCE_END)) {
    const to = (match.index ?? 0) + match[0].length;
    const sentence = text.slice(from, to);
    if (SHORT.test(sentence)) continue;
    out.push(sentence);
    from = to;
  }
  return from < text.length ? [...out, text.slice(from)] : out;
}

function shorten(sentence: string, most: number): string[] {
  const out: string[] = [];
  let rest = sentence.trim();
  while (rest.length > most) {
    const head = rest.slice(0, most);
    const clause = Math.max(...[", ", "; ", ": ", " — ", " – ", "，", "、", "；", "："].map((mark) => head.lastIndexOf(mark)));
    const space = head.lastIndexOf(" ");
    const cut = clause > most * 0.4 ? clause + 1 : space > 0 ? space : most;
    out.push(rest.slice(0, cut).trim());
    rest = rest.slice(cut).trim();
  }
  if (rest) out.push(rest);
  return out;
}

export function splitLong(text: string, letters = MOST): string[] {
  const most = Math.floor((letters * text.length) / Math.max(1, lettersToSay(text)));
  if (text.trim().length <= most) return text.trim() ? [text.trim()] : [];
  const out: string[] = [];
  for (const sentence of sentences(text).flatMap((one) => (one.trim().length > most ? shorten(one, most) : [one.trim()]))) {
    if (!sentence) continue;
    const last = out.at(-1);
    if (last !== undefined && last.length + sentence.length + 1 <= most) out[out.length - 1] = `${last} ${sentence}`;
    else out.push(sentence);
  }
  return out;
}

export const spokenText = (text: string) =>
  text
    .replace(/(?<!\d)(\*\*|\*)(\S|\S.*?\S)\1(?!\d)/g, "$2")
    // Not the ones inside my_file.txt or a model's own <|speed_slow|>.
    .replace(/(?<![\p{L}\p{N}])(__|_)(\S|\S.*?\S)\1(?![\p{L}\p{N}])/gu, "$2")
    .replace(/^\*+(?=\s*\S)|(?<=\S)\*+$/g, "")
    .replace(/^(?:[\s"“”„«»‹›「」『』—–―]|-(?!\d))+|[\s"“”„«»‹›「」『』]+$/gu, "")
    .replace(/^[‘']+(?=.*[’']$)/u, "")
    .replace(/([.,!?…])[’']+$/u, "$1")
    .replace(/\s*[—–―]\s*$/u, "")
    .replace(/\s+/g, " ")
    .trim();

const readable = (text: string) => /[\p{L}\p{N}]/u.test(text);

function chapterLines(
  chapter: StoryChapter,
  at: number,
  voiceOf: (id: string) => VoiceCard,
  nameOf: (id: string) => string,
  single: boolean,
): StoryLine[] {
  const lines: StoryLine[] = [];
  const pause = (gap: number) => {
    const last = lines.at(-1);
    if (last) last.gap = Math.max(last.gap, gap);
  };
  chapter.paragraphs.forEach((paragraph, p) => {
    if (paragraph.kind === "break") return pause(GAP.scene);
    const read = paragraph.spans.filter(
      (span): span is typeof span & { speaker: string } => span.speaker !== null && readable(span.text),
    );
    if (read.length === 0) return;
    const units: { spans: string[]; text: string; speaker: string }[] = [];
    for (const { id, text, speaker } of read) {
      const last = units.at(-1);
      if (last && (single || last.speaker === speaker)) {
        last.spans.push(id);
        last.text += text;
      } else units.push({ spans: [id], text, speaker });
    }
    units.forEach((unit, u) => {
      splitLong(unit.text).forEach((text, i, all) => {
        const spoken = spokenText(text);
        if (!readable(spoken)) return;
        lines.push({
          id: `${at}:${p}:${u}:${i}`,
          spans: unit.spans,
          text,
          spoken,
          speaker: nameOf(unit.speaker),
          voice: voiceOf(unit.speaker),
          gap: i < all.length - 1 ? GAP.split : GAP.inside,
        });
      });
    });
    pause(paragraph.kind === "heading" ? GAP.heading : read.some(({ said }) => said) ? GAP.line : GAP.paragraph);
  });
  return lines;
}

/** Reads the same again: a name that had a line to itself needs its colon now. */
const written = (paragraphs: StoryChapter["paragraphs"]) =>
  paragraphs
    .map(({ spans, runsOn }) => {
      const text = spans.map(({ text, speaker }) => (speaker === null ? text.replace(/^(\p{Lu}[^:：.]*)\s$/u, "$1: ") : text)).join("");
      return `${runsOn ? "\n" : "\n\n"}${text}`;
    })
    .join("")
    .trim();

export function storyParts(
  story: Story,
  voices: ReadonlyMap<string, VoiceCard>,
  title: string,
  chosen: (chapter: number) => boolean = () => true,
): { kind: StoryKind; parts: StoryPart[] } {
  const first = voices.values().next().value as VoiceCard;
  const single = new Set([...voices.values()].map(({ id }) => id)).size <= 1;
  const names = new Map(story.cast.map(({ id, name }) => [id, name]));
  const parts = story.chapters.flatMap((chapter, at): StoryPart[] => {
    if (!chosen(at)) return [];
    const lines = chapterLines(
      chapter,
      at,
      (id) => voices.get(id) ?? first,
      (id) => (single ? "Narrator" : (names.get(id) ?? "Narrator")),
      single,
    );
    if (lines.length === 0) return [];
    const name = story.chapters.length > 1 && chapter.title ? `${title}, ${chapter.title}` : title;
    if (lines.length <= MOST_LINES) return [{ title: name, prompt: written(chapter.paragraphs), lines }];
    return Array.from({ length: Math.ceil(lines.length / MOST_LINES) }, (_, i) => {
      const some = lines.slice(i * MOST_LINES, (i + 1) * MOST_LINES);
      const [from, to] = [some[0], some[some.length - 1]].map(({ id }) => Number(id.split(":")[1]));
      return { title: `${name}, part ${i + 1}`, prompt: written(chapter.paragraphs.slice(from, to + 1)), lines: some };
    });
  });
  const people = story.cast.some(({ id }) => id !== NARRATOR);
  return { kind: single || !people ? "long" : story.script ? "talk" : "story", parts };
}

export const guessSeconds = (parts: readonly StoryPart[]) =>
  parts.reduce(
    (sum, { lines }) => sum + lines.reduce((all, { spoken, gap }) => all + lettersToSay(spoken) * SECONDS_A_LETTER + gap, 0),
    0,
  );

function digest(text: string): string {
  let a = 2166136261;
  let b = 5381;
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    a = Math.imul(a ^ code, 16777619);
    b = (Math.imul(b, 33) + code) | 0;
  }
  return `${(a >>> 0).toString(36)}${(b >>> 0).toString(36)}`;
}

export function lineKey(line: Pick<StoryLine, "spoken" | "voice">, model: string | null, sayings: readonly Saying[]): string {
  const lower = line.spoken.toLowerCase();
  const said = sayings.filter(({ word }) => lower.includes(word.toLowerCase())).map(({ word, say }) => `${word}=${say}`);
  return digest([model ?? "", line.voice.id, line.spoken, ...said].join("\u0000"));
}
