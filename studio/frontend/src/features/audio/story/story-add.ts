// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import type { VoiceCard } from "../records/voice-cards";
import { type Gender, type Story, type StoryCharacter, readStory } from "./story-text.ts";
import { voiceGender } from "./story-voices.ts";

const NAMES: readonly [string, Gender][] = [
  ["Sam", "m"],
  ["Mina", "f"],
  ["Leo", "m"],
  ["Nora", "f"],
  ["Theo", "m"],
  ["Ruby", "f"],
  ["Max", "m"],
  ["Ada", "f"],
  ["Owen", "m"],
  ["Lucy", "f"],
];
const LABEL = /^\s*([^:：\n]{1,40})[:：][ \t]*(.*)$/u;

const speakerOf = (line: string): StoryCharacter | null => {
  const name = LABEL.exec(line)?.[1].trim();
  const [one] = name ? readStory(`${name}: Hello`).cast : [];
  return one && one.name.toLowerCase() === name?.toLowerCase() ? { ...one, lines: 0 } : null;
};

export function waitingIn(story: Story): StoryCharacter[] {
  if (!story.script) return [];
  const had = new Set(story.cast.map(({ id }) => id));
  const out: StoryCharacter[] = [];
  for (const { paragraphs } of story.chapters)
    for (const { spans } of paragraphs) {
      if (spans.length !== 1 || spans[0].speaker !== null) continue;
      const one = speakerOf(spans[0].text);
      if (!one || had.has(one.id)) continue;
      had.add(one.id);
      out.push(one);
    }
  return out;
}

export function speakerFor(voice: VoiceCard | null, taken: readonly StoryCharacter[]): StoryCharacter {
  const had = new Set(taken.flatMap(({ id, name }) => [id, name.toLowerCase()]));
  const gender = voice ? voiceGender(voice) : null;
  const suits = NAMES.filter(([, own]) => gender === null || own === gender);
  const names = [...(voice ? [voice.name] : []), ...[...suits, ...NAMES].map(([name]) => name)];
  for (const name of names) {
    const one = had.has(name.toLowerCase()) ? null : speakerOf(`${name}:`);
    if (one) return one;
  }
  const name = `Speaker ${taken.length + 1}`;
  return { id: name.toLowerCase(), name, gender: null, lines: 0 };
}

export function withSpeaker(text: string, first: string | null, next: string): string {
  const had = text.trimEnd();
  if (!had) return `${next}: `;
  const lines = had.split("\n");
  if (first) return `${lines.map((line) => (line.trim() ? `${first}: ${line.trim()}` : line)).join("\n")}\n${next}: `;
  return `${had}${speakerOf(lines.at(-1) ?? "") ? "\n" : "\n\n"}${next}: `;
}

export function withLine(text: string, line: string): string {
  const lines = text.trimEnd().split("\n");
  if (LABEL.exec(lines.at(-1) ?? "")?.[2] === "") lines.pop();
  return [...lines, line].join("\n");
}

export function answerTo(text: string, at: number): string | null {
  if (text.slice(at).trim()) return null;
  const lines = text.slice(0, at).split("\n");
  const last = lines.pop() ?? "";
  const now = LABEL.exec(last)?.[2].trim() ? speakerOf(last) : null;
  if (!now) return null;
  for (const line of lines.reverse()) {
    const one = speakerOf(line);
    if (one && one.id !== now.id) return `\n${one.name}: `;
  }
  return null;
}
