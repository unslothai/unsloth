// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


export type MarkGroup = "Feelings" | "Sounds" | "Delivery";

export interface SpeechMark {
  label: string;
  insert: string;
  group: MarkGroup;
}

const marks = (
  group: MarkGroup,
  wrap: (tag: string) => string,
  tags: string,
): SpeechMark[] =>
  tags.split(",").map((raw) => {
    const tag = raw.trim();
    const label = tag.replace(/_/g, " ");
    return {
      label: label.charAt(0).toUpperCase() + label.slice(1),
      insert: wrap(tag),
      group,
    };
  });
const square = (tag: string) => `[${tag}]`;
const angle = (tag: string) => `<${tag}>`;
const higgs = (kind: string) => (tag: string) => `<|${kind}:${tag}|>`;

/** Only marks the model's own page names; a family left out reads them aloud as words. */
const MARKS: Record<string, readonly SpeechMark[]> = {
  // huggingface.co/ResembleAI/chatterbox-turbo names these three.
  chatterbox_turbo: marks("Sounds", square, "laugh, chuckle, cough"),
  // huggingface.co/fishaudio/s2-pro
  fish_audio: [
    ...marks(
      "Feelings",
      square,
      "excited, angry, sad, surprised, shocked, delight",
    ),
    ...marks(
      "Sounds",
      square,
      "laughing, chuckle, sigh, inhale, exhale, panting, clearing throat, tsk, audience laughter",
    ),
    ...marks(
      "Delivery",
      square,
      "whisper, low voice, loud, shouting, screaming, singing, emphasis, short pause, pause",
    ),
  ],
  // huggingface.co/k2-fsa/OmniVoice names this one.
  omnivoice: marks("Sounds", square, "laughter"),
  // huggingface.co/maya-research/maya1
  maya1: [
    ...marks(
      "Feelings",
      angle,
      "angry, excited, curious, disappointed, mischievous, sarcastic, appalled",
    ),
    ...marks(
      "Sounds",
      angle,
      "laugh, laugh_harder, chuckle, giggle, sigh, gasp, cry, exhale, gulp, snort",
    ),
    ...marks("Delivery", angle, "whisper, sing, scream"),
  ],
  // huggingface.co/bosonai/higgs-tts-3-4b/blob/main/AGENTS.md
  higgs_audio_tts: [
    ...marks(
      "Feelings",
      higgs("emotion"),
      "enthusiasm, amusement, contentment, affection, relief, surprise, awe, fear, anger, sadness",
    ),
    ...marks(
      "Sounds",
      higgs("sfx"),
      "laughter, sigh, cough, sniff, humming, crying",
    ),
    ...marks("Delivery", higgs("style"), "whispering, shouting, singing"),
    ...marks(
      "Delivery",
      higgs("prosody"),
      "speed_slow, speed_fast, pause, long_pause",
    ),
  ],
};

export const speechMarks = (
  family: string | null | undefined,
): readonly SpeechMark[] => MARKS[family ?? ""] ?? [];

export function openMark(
  text: string,
  caret: number,
): { from: number; query: string } | null {
  const match = /\[([\p{L} ]{0,20})$/u.exec(text.slice(0, caret));
  return match ? { from: match.index, query: match[1].toLowerCase() } : null;
}

export const findMarks = (all: readonly SpeechMark[], query: string) =>
  all.filter(({ label }) => label.toLowerCase().includes(query.trim()));

export function placeMark(
  text: string,
  from: number,
  caret: number,
  mark: SpeechMark,
): { text: string; caret: number } {
  const after = text.slice(caret).replace(/^\]/, "");
  const put = `${mark.insert}${after.startsWith(" ") ? "" : " "}`;
  return { text: text.slice(0, from) + put + after, caret: from + put.length };
}
