// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import type {
  TranscriptSegment,
  TranscriptSpeaker,
} from "../transcript-model.ts";

export interface NameHint {
  speaker: string;
  name: string;
  said: string;
}

const NAME = "(\\p{Lu}[\\p{L}\\p{M}'’-]+(?: \\p{Lu}[\\p{L}\\p{M}'’-]+)?)";
const any = (words: string) => `(?:${words})`;
const eitherCase = (phrase: string) =>
  phrase.replace(/[a-z]/g, (letter) => `[${letter}${letter.toUpperCase()}]`);

const OWN = [
  `\\b${any(eitherCase("i['’]m|i am|my name is|my name['’]s|call me"))} ${NAME}`,
  `^(?:${any(eitherCase("hi|hello|hey"))},? )?${NAME} ${any("here|speaking")}(?=[.,!?…]|$| (?:from|with)\\b)`,
].map((rule) => new RegExp(rule, "gu"));
const MAYBE_OWN = [new RegExp(`^${eitherCase("this is")} ${NAME}`, "gu")];
const THANKED = [
  `\\b${eitherCase("thank")}(?:s| you)(?: so much| very much| a lot)?,? ${NAME}`,
].map((rule) => new RegExp(rule, "gu"));
const CALLED = [
  `\\b${any(eitherCase("welcome|over to you|good to see you|nice to meet you|good morning|good evening"))},? ${NAME}`,
  `^${any(eitherCase("so|and|now|hi|hello|hey"))},? ${NAME}[,?]`,
].map((rule) => new RegExp(rule, "gu"));

const NOT_NAMES = new Set(
  (
    "I I'm I've I'll The This That These Those It He She We You They My Your Our His Her A An And But So Yes No Not Just Very Really " +
    "Sorry Sure Fine Good Great Glad Happy Going Here There God Sir Madam Ma'am Mum Mom Dad Doctor Professor Everyone Everybody Guys Folks All " +
    "Over Come Right Left Up Down In Out Back Stay Look Get Be Being People Nobody Somebody Someone Anyone Okay Gonna Welcome Basically Actually Well " +
    "Generally Strictly Broadly Frankly Technically Honestly Roughly Relatively Historically Personally " +
    "Monday Tuesday Wednesday Thursday Friday Saturday Sunday January February March April May June July August September October November December Christmas Easter " +
    "American British English Scottish Irish Welsh French German Spanish Italian Portuguese Dutch Swedish Norwegian Danish Finnish Polish Russian Ukrainian Greek Turkish " +
    "Indian Pakistani Chinese Japanese Korean Vietnamese Thai Filipino Indonesian Australian Canadian Mexican Brazilian African Asian European Arab Israeli Iranian " +
    "Christian Muslim Jewish Hindu Buddhist Catholic Protestant"
  )
    .toLowerCase()
    .split(" "),
);

function namesIn(
  text: string,
  rules: readonly RegExp[],
): [name: string, said: string][] {
  return rules.flatMap((rule) =>
    [...text.matchAll(rule)].flatMap(({ 0: said, 1: found }) => {
      const parts = found.replace(/['’]s$/, "").split(" ");
      // "Dr. Smith" is heard up to the dot.
      if (
        NOT_NAMES.has(parts[0].toLowerCase()) ||
        /^(?:Mrs?|Ms|Dr)$/.test(found)
      )
        return [];
      const name = parts
        .filter((part) => !NOT_NAMES.has(part.toLowerCase()))
        .join(" ");
      return [[name, said.trim().replace(/[,?]$/, "")] as [string, string]];
    }),
  );
}

export function nameHints(
  segments: readonly TranscriptSegment[],
  speakers: readonly TranscriptSpeaker[],
  names: Readonly<Record<string, string>>,
): NameHint[] {
  const votes = new Map<string, Map<string, { score: number; said: string }>>();
  const vote = (
    speaker: string | undefined,
    [name, said]: [string, string],
    score: number,
  ) => {
    if (!speaker || !name) return;
    const of = votes.get(speaker) ?? new Map();
    const had = of.get(name);
    of.set(name, { score: (had?.score ?? 0) + score, said: had?.said ?? said });
    votes.set(speaker, of);
  };
  const other = (from: number, step: 1 | -1) => {
    for (let at = from + step; at >= 0 && at < segments.length; at += step) {
      const { speaker } = segments[at];
      if (speaker && speaker !== segments[from].speaker) return speaker;
    }
    return undefined;
  };
  segments.forEach(({ speaker, text }, index) => {
    if (!speaker) return;
    for (const found of namesIn(text, OWN)) vote(speaker, found, 3);
    for (const found of namesIn(text, MAYBE_OWN)) vote(speaker, found, 1);
    for (const found of namesIn(text, THANKED))
      vote(other(index, -1) ?? other(index, 1), found, 1);
    for (const found of namesIn(text, CALLED))
      vote(other(index, 1) ?? other(index, -1), found, 1);
  });

  const taken = new Set(
    Object.values(names).map((name) => name.trim().toLowerCase()),
  );
  const ranked = speakers
    .filter(({ id }) => !names[id]?.trim())
    .flatMap(({ id }) =>
      [...(votes.get(id) ?? [])].map(([name, { score, said }]) => ({
        speaker: id,
        name,
        said,
        score,
      })),
    )
    .sort((a, b) => b.score - a.score);
  const hints: NameHint[] = [];
  for (const { speaker, name, said } of ranked) {
    if (
      taken.has(name.toLowerCase()) ||
      hints.some((hint) => hint.speaker === speaker)
    )
      continue;
    taken.add(name.toLowerCase());
    hints.push({ speaker, name, said });
  }
  return hints;
}
