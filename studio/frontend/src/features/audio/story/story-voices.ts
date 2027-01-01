// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import type { VoiceCard } from "../records/voice-cards";
import { MEN, SHE, HE, SHE_NOUNS, HE_NOUNS, WOMEN } from "./story-lexicon.ts";
import { type Gender, NARRATOR, type StoryCharacter, personFinder } from "./story-text.ts";

export const OWN_VOICE: VoiceCard = {
  id: "own",
  name: "Built-in voice",
  line: "Comes with the model",
  tags: [],
  saved: null,
  option: null,
};

export function voiceGender({ name, line, tags }: Pick<VoiceCard, "name" | "line" | "tags">): Gender {
  const words = `${line} ${tags.join(" ")}`.toLowerCase().match(/\p{L}+/gu) ?? [];
  if (words.some((word) => word === "neutral" || word === "androgynous")) return null;
  if (words.some((word) => word === "female" || SHE.has(word) || SHE_NOUNS.has(word))) return "f";
  if (words.some((word) => word === "male" || HE.has(word) || HE_NOUNS.has(word))) return "m";
  const first = name.toLowerCase().split(/\s+/)[0];
  return WOMEN.has(first) ? "f" : MEN.has(first) ? "m" : null;
}

export interface CastVoices {
  voices: ReadonlyMap<string, VoiceCard>;
  sharing: StoryCharacter[];
}

const same = (a: string, b: string) => a.trim().toLowerCase() === b.trim().toLowerCase();

export function castVoices(
  cast: readonly StoryCharacter[],
  saved: readonly VoiceCard[],
  ready: readonly VoiceCard[],
  picks: Readonly<Record<string, string>>,
  language: string | null,
  kept: Readonly<Record<string, string>> = {},
): CastVoices {
  const all = [...saved, ...(ready.length > 0 ? ready : [OWN_VOICE])];
  const speaks = (voice: VoiceCard) => voice.tags.some((tag) => tag.includes(language ?? "English"));
  const fluent = ready.filter(speaks);
  const made = fluent.length > 0 ? fluent : ready.length > 0 ? ready : [OWN_VOICE];
  const voices = new Map<string, VoiceCard>();
  const uses = new Map<string, number>();
  const sharing: StoryCharacter[] = [];
  const give = (one: StoryCharacter, voice: VoiceCard) => {
    voices.set(one.id, voice);
    uses.set(voice.id, (uses.get(voice.id) ?? 0) + 1);
  };
  for (const one of cast) {
    const picked = all.find(({ id }) => id === picks[one.id]);
    const named =
      one.id === NARRATOR
        ? undefined
        : (saved.find(({ name }) => same(name, one.name)) ?? made.find(({ name }) => same(name, one.name)));
    const taken = named !== undefined && cast.some(({ id }) => id !== one.id && kept[id] === named.id);
    const voice = picked ?? (taken ? undefined : named);
    if (voice) give(one, voice);
  }
  const free = (voice: VoiceCard) => !uses.has(voice.id);
  const keptBy = (one: StoryCharacter) => all.find(({ id }) => id === kept[one.id]);
  const byHand = new Set(cast.map(({ id }) => picks[id]));
  for (const one of cast) {
    const voice = voices.has(one.id) ? undefined : keptBy(one);
    if (voice && (free(voice) || byHand.has(voice.id))) give(one, voice);
  }
  const narrator = cast.find(({ id }) => id === NARRATOR);
  if (narrator && !voices.has(NARRATOR)) give(narrator, made.find(free) ?? made[0]);
  for (const one of cast) {
    if (voices.has(one.id) || one.gender === null) continue;
    const fits = (voice: VoiceCard) => free(voice) && voiceGender(voice) === one.gender;
    const voice = made.find(fits) ?? saved.find(fits);
    if (voice) give(one, voice);
  }
  for (const one of cast) {
    if (voices.has(one.id)) continue;
    const open = (voice: VoiceCard) => free(voice) && (one.gender === null || voiceGender(voice) === null);
    const voice = made.find(open) ?? saved.find(open) ?? made.find(free) ?? saved.find(free);
    if (voice) {
      give(one, voice);
      continue;
    }
    const cost = (candidate: VoiceCard) => {
      const gender = voiceGender(candidate);
      const wrong = one.gender !== null && gender !== null && gender !== one.gender;
      return (
        (wrong ? 100 : gender === one.gender ? 0 : 20) +
        (candidate.id === voices.get(NARRATOR)?.id ? 10 : 0) +
        (uses.get(candidate.id) ?? 0)
      );
    };
    give(one, keptBy(one) ?? [...made, ...saved].sort((x, y) => cost(x) - cost(y))[0]);
    sharing.push(one);
  }
  return { voices, sharing };
}

/** Older recordings only name the voice. A saved voice can be renamed or
 * replaced under the same name, so only restore those by their original id. */
export function recordedVoices(lines: unknown, saved: readonly VoiceCard[], ready: readonly VoiceCard[]) {
  const voices = new Map<string, string | null>();
  if (!Array.isArray(lines)) return voices;
  const available = [...saved, ...(ready.length ? ready : [OWN_VOICE])];
  for (const line of lines) {
    if (typeof line?.speaker !== "string") continue;
    const matches = line.voice_id != null
      ? available.filter(({ id }) => id === line.voice_id)
      : available.filter(({ name }) => typeof line.voice === "string" && same(name, line.voice));
    const voice = matches.length === 1 && (line.voice_id || !matches[0].saved) ? matches[0].id : null;
    const previous = voices.get(line.speaker);
    voices.set(line.speaker, previous === undefined || previous === voice ? voice : null);
  }
  return voices;
}

/** A chapter saved from a book can use a shorter or longer name than it does when read alone. */
export function recordedCast(cast: readonly StoryCharacter[], recorded: ReadonlyMap<string, string | null>) {
  const personOf = personFinder();
  const people = new Map<string, string | null>();
  for (const [name, voice] of recorded) {
    const person = personOf(name);
    people.set(person, (people.get(person) ?? voice) === voice ? voice : null);
  }
  const voices: Record<string, string | null> = {};
  for (const { id, name } of cast) {
    const voice = recorded.has(name) ? recorded.get(name) : people.get(personOf(name));
    if (voice !== undefined) voices[id] = voice;
  }
  return voices;
}
