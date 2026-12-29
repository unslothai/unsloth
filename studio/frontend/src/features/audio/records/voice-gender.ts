// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


export const GENDERS = ["Female", "Male", "Neutral"] as const;
export type VoiceGender = (typeof GENDERS)[number];

export const genderOf = (tags: readonly string[] = []): VoiceGender | null =>
  GENDERS.find((gender) => tags.includes(gender)) ?? null;

export const withGender = (
  tags: readonly string[],
  gender: VoiceGender | null,
): string[] => [
  ...tags.filter((tag) => !GENDERS.some((one) => one === tag)),
  ...(gender ? [gender] : []),
];

const LEADS: Record<VoiceGender, string> = {
  Female: "A female voice",
  Male: "A male voice",
  Neutral: "A gender-neutral voice",
};
const LEAD = /^\s*a (female|male|gender-neutral) voice\b[\s.,:;]*/i;

export const leadOf = (text: string): VoiceGender | null =>
  LEAD.test(text) ? genderIn(LEAD.exec(text)?.[0] ?? "") : null;

export const withLead = (text: string, gender: VoiceGender | null): string => {
  const rest = text.replace(LEAD, "");
  return gender ? `${LEADS[gender]}. ${rest}` : rest;
};

const NEUTRAL = /\b(neutral|androgynous|non-?binary)\b/i;
const FEMALE = /\b(female|woman|girl|lady)\b/i;
const MALE = /\b(male|man|boy|guy)\b/i;
export function genderIn(text: string): VoiceGender | null {
  if (NEUTRAL.test(text)) return "Neutral";
  const she = FEMALE.test(text);
  return she === MALE.test(text) ? null : she ? "Female" : "Male";
}

const plain = (text: string) =>
  ` ${text.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim()}`;

export const voiceFits = (
  { name, line, tags }: { name: string; line: string; tags: readonly string[] },
  words: string,
): boolean =>
  name.toLowerCase().includes(words.trim().toLowerCase()) ||
  plain(`${line} ${tags.join(" ")}`).includes(plain(words));

/** The language a voice list is narrowed to: one that is no longer in the list narrows nothing. */
export const spokenIn = (languages: readonly string[], wanted: string) =>
  languages.length > 1 && languages.includes(wanted) ? wanted : "";
