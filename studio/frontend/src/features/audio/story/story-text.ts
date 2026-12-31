// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import { type Block, blocksOf, relabel } from "./story-blocks.ts";
import {
  DETERMINERS,
  HE,
  HE_NOUNS,
  LOOSE_VERBS,
  MEN,
  NOBODY,
  NOT_NAMES,
  PRONOUNS,
  SHE,
  SHE_NOUNS,
  SPEECH_VERBS,
  THINGS,
  TITLES,
  WOMEN,
} from "./story-lexicon.ts";

export const NARRATOR = "narrator";
export const SOMEONE = "Someone";

export type Gender = "f" | "m" | null;

export interface StorySpan {
  id: string;
  text: string;
  speaker: string | null;
  said: boolean;
  key: string;
}
export interface StoryParagraph {
  id: string;
  kind: "text" | "heading" | "break";
  spans: StorySpan[];
  runsOn?: true;
  cue?: { line: number; label: string; name: string };
}
export interface StoryChapter {
  title: string | null;
  paragraphs: StoryParagraph[];
}
export interface StoryCharacter {
  id: string;
  name: string;
  gender: Gender;
  lines: number;
}
export interface Story {
  title: string | null;
  chapters: StoryChapter[];
  cast: StoryCharacter[];
  script: boolean;
}
export type StoryChoices = Readonly<Record<string, string>>;

type Hint = { name: string } | { pronoun: "f" | "m" | "me" | "them" };
interface Piece {
  text: string;
  said: boolean;
  silent?: boolean;
  hint?: Hint | null;
  open?: boolean;
  key?: string;
  who?: string;
}
interface Para {
  kind: Block["kind"];
  pieces: Piece[];
}
interface Token {
  word: string;
  lower: string;
  cap: boolean;
  comma: boolean;
}

const WORD = /[\p{L}\p{M}\p{N}]+(?:['’.-][\p{L}\p{M}\p{N}]+)*/gu;
const TITLE_DOT = /\b(Mr|Mrs|Ms|Dr|St|Prof|Capt|Sgt)\./g;
const TURNED = /-(?:t-)?(?=(?:il|elle)\b)/g;
const SMALL_WORD = /(?:^|[^\p{L}])\p{Ll}[\p{L}'’]*$/u;
const LETTER = /[\p{L}\p{N}]/u;

const plain = (word: string) => word.toLowerCase().replace(/’/g, "'");

function tokensOf(text: string): Token[] {
  const spelled = text
    .replace(TITLE_DOT, "$1 ")
    .replace(TURNED, (mark, at: number, whole: string) => (SMALL_WORD.test(whole.slice(0, at)) ? " " : mark));
  return [...spelled.matchAll(WORD)].map((match) => ({
    word: match[0],
    lower: plain(match[0]),
    cap: /^\p{Lu}/u.test(match[0]),
    comma: /^\s*[,–—]/.test(spelled.slice((match.index ?? 0) + match[0].length)),
  }));
}

const isAdverb = (word: string) =>
  /ly$/.test(word) ||
  [
    "had",
    "has",
    "then",
    "just",
    "finally",
    "only",
    "also",
    "again",
    "simply",
    "always",
    "soon",
    "once",
    "suddenly",
    "never",
    "who",
  ].includes(word);
const STOPS = new Set(
  "in on at of to with from by for as and or but who that while when without behind beside near next into onto over under after before through across about like than until upon against".split(
    " ",
  ),
);
const isNoun = (token: Token | undefined) =>
  token !== undefined &&
  !token.cap &&
  !STOPS.has(token.lower) &&
  !SPEECH_VERBS.has(token.lower) &&
  !isAdverb(token.lower) &&
  !/ing$/.test(token.lower) &&
  !(token.lower in PRONOUNS);

const nameHint = (name: string): Hint => ({ name });

/** "Ella dijo" is she, not Ella. */
const isPronoun = (tokens: readonly Token[], at: number) =>
  tokens[at].lower in PRONOUNS &&
  !(tokens[at].cap && WOMEN.has(tokens[at].lower) && !tokens.some(({ lower }) => /ó$|^(?:dijo|dice|pregunta)$/.test(lower)));

function phraseAt(tokens: readonly Token[], at: number): { hint: Hint | null; end: number } | null {
  const first = tokens[at];
  if (!first) return null;
  const pronoun = PRONOUNS[first.lower];
  if (pronoun && isPronoun(tokens, at) && !(first.lower in TITLES)) return { hint: first.lower === "it" ? null : { pronoun }, end: at + 1 };
  if (NOBODY.has(first.lower)) return { hint: nameHint(SOMEONE), end: at + 1 };
  if (DETERMINERS.has(first.lower)) {
    let end = at + 1;
    while (end - at <= 4 && !tokens[end - 1].comma && (isNoun(tokens[end]) || (tokens[end]?.cap && end - at <= 2))) end += 1;
    const words = tokens.slice(at + 1, end);
    if (words.length === 0) return null;
    const head = words[words.length - 1].lower;
    if (THINGS.has(head)) return { hint: null, end };
    if (NOBODY.has(head)) return { hint: nameHint(SOMEONE), end };
    if (words.every(({ cap }) => cap)) return { hint: nameHint(words.map(({ word }) => word).join(" ")), end };
    return { hint: nameHint(`The ${words.map(({ word }) => word).join(" ")}`), end };
  }
  if (!first.cap || (NOT_NAMES.has(first.lower) && !(first.lower in TITLES))) return null;
  let end = at + 1;
  while (
    end - at < 4 &&
    !tokens[end - 1].comma &&
    (tokens[end]?.cap || (["de", "van", "von", "der", "da", "di"].includes(tokens[end]?.lower) && tokens[end + 1]?.cap))
  )
    end += 1;
  const words = tokens.slice(at, end).map(({ word }) => word);
  const last = words[words.length - 1];
  if (/['’]s$/.test(last)) {
    if (!isNoun(tokens[end])) return null;
    return { hint: nameHint(`${words.join(" ")} ${tokens[end].word}`), end: end + 1 };
  }
  return { hint: nameHint(words.join(" ")), end };
}

const verbAt = (tokens: readonly Token[], at: number) =>
  SPEECH_VERBS.has(tokens[at]?.lower) &&
  tokens[at - 1]?.lower !== "to" &&
  !["nothing", "it", "that"].includes(tokens[at + 1]?.lower);

function subjectBefore(tokens: readonly Token[], verb: number): Hint | null {
  let at = verb - 1;
  while (at >= 0 && isAdverb(tokens[at].lower) && !tokens[at].cap) at -= 1;
  if (at < 0) return null;
  const from = (start: number) => {
    for (let i = start; i < verb; i += 1) {
      const found = phraseAt(tokens, i);
      if (found?.hint && !(tokens[i].cap && /ing$/.test(tokens[i].lower) && tokens[i].comma)) return found.hint;
    }
    return null;
  };
  const token = tokens[at];
  if (token.lower === "and" || token.comma || /ing$/.test(token.lower)) return from(0);
  if (isPronoun(tokens, at)) return phraseAt(tokens, at)?.hint ?? null;
  let start = at;
  if (token.cap)
    while (start > 0 && tokens[start - 1].cap && !tokens[start - 1].comma && !NOT_NAMES.has(tokens[start - 1].lower)) start -= 1;
  else while (start > 0 && at - start < 3 && !DETERMINERS.has(tokens[start].lower)) start -= 1;
  if (start > 0 && token.cap && DETERMINERS.has(tokens[start - 1].lower)) start -= 1;
  if (start > 0 && STOPS.has(tokens[start - 1].lower) && !["and", "but", "as", "when"].includes(tokens[start - 1].lower))
    return from(0);
  const found = phraseAt(tokens, start);
  return found && found.end > at ? found.hint : from(0);
}

const unnamed = (verb: string): Hint | null => (/ła$/.test(verb) ? { pronoun: "f" } : /ł$/.test(verb) ? { pronoun: "m" } : null);

function hintAfter(text: string, open = false): Hint | null {
  const clause = text
    .replace(TITLE_DOT, "$1")
    .replace(/^[\s,–—.]+/, "")
    .split(/[.!?;:…\n(]/, 1)[0];
  const tokens = tokensOf(clause);
  let from = 0;
  if (!SPEECH_VERBS.has(tokens[0]?.lower) && LETTER.test(clause) && open) {
    const named = phraseAt(tokens, 0);
    if (named?.hint && tokens[named.end] && !tokens[named.end].cap && !STOPS.has(tokens[named.end].lower)) return named.hint;
    if (tokens[0] && !tokens[0].cap && !STOPS.has(tokens[0].lower)) {
      const turned = phraseAt(tokens, 1);
      if (turned?.hint && (turned.end === tokens.length || tokens[turned.end - 1].comma)) return turned.hint;
    }
  }
  while (from < 2 && tokens[from] && ["then", "and", "but", "so", "finally", "again"].includes(tokens[from].lower)) from += 1;
  for (let verb = from; verb < Math.min(tokens.length, from + 9); verb += 1) {
    if (!verbAt(tokens, verb)) continue;
    if (LOOSE_VERBS.has(tokens[verb].lower) && verb - from > 2) continue;
    if (verb > from) {
      const subject = subjectBefore(tokens.slice(from), verb - from);
      if (subject) return subject;
    }
    let after = verb + 1;
    while (tokens[after] && !tokens[after].cap && isAdverb(tokens[after].lower)) after += 1;
    if (tokens[verb].comma) return null;
    return phraseAt(tokens, after)?.hint ?? unnamed(tokens[verb].lower);
  }
  return null;
}

function isNaming(tokens: readonly Token[], verb: number, text: string): boolean {
  if (!/^call(?:s|ed)$/.test(tokens[verb].lower) || /[,:]$/.test(text)) return false;
  const before = tokens.slice(0, verb).filter(({ lower }) => !isAdverb(lower)).at(-1)?.lower ?? "";
  return /^(?:am|is|are|was|were|be|been|being)$/.test(before) || /^(?:it|him|her|them|me|us|this|that)$/.test(tokens[verb + 1]?.lower ?? "");
}

function hintBefore(text: string): { hint: Hint | null; verb: boolean } {
  const kept = text.replace(TITLE_DOT, "$1").trimEnd();
  if (!kept || /[.!?…;]$/.test(kept)) return { hint: null, verb: false };
  const sentence = kept.split(/[.!?…;]["”’»]?\s+|\n/).at(-1) ?? "";
  const tokens = tokensOf(sentence);
  for (let verb = tokens.length - 1; verb >= Math.max(0, tokens.length - 6); verb -= 1) {
    if (!SPEECH_VERBS.has(tokens[verb].lower)) continue;
    if (LOOSE_VERBS.has(tokens[verb].lower) && verb < tokens.length - 2) continue;
    if (isNaming(tokens, verb, kept)) break;
    const hint = subjectBefore(tokens, verb) ?? (verb < 2 ? (phraseAt(tokens, verb + 1)?.hint ?? null) : null);
    return { hint, verb: true };
  }
  if (!/:$/.test(kept)) return { hint: null, verb: false };
  const hint = [0, 1].map((at) => phraseAt(tokens, at)?.hint).find(Boolean) ?? null;
  return { hint, verb: hint !== null };
}

const runsOn = (text: string, quote: Quote) => /,["”’'“»«]$/.test(text.slice(quote.from, quote.to)) || text[quote.to] === ",";

const CLOSERS: Record<string, string> = { "“": "”", "„": "“”", "«": "»", "‹": "›", "「": "」", "『": "』", '"': '"', "”": "”" };
const BEFORE_OPEN = /[\s([{—–\-/“‘>*_]/;

interface Marks {
  single: boolean;
  /** German and Danish guillemets point inward. */
  turned: boolean;
  hyphen: boolean;
}
interface Quote {
  from: number;
  to: number;
  open: boolean;
}

function findQuotes(text: string, marks: Marks): Quote[] {
  const quotes: Quote[] = [];
  let from = -1;
  let closer = "";
  for (let i = 0; i < text.length; i += 1) {
    const char = text[i];
    const next = text[i + 1] ?? "";
    if (from >= 0) {
      if (!closer.includes(char)) continue;
      if (marks.single && "’'".includes(char)) {
        if (LETTER.test(next)) continue;
        if (!/[.,!?…—–-]/.test(text[i - 1]) && next && !/[.,;:!?)]/.test(next)) continue;
      }
      quotes.push({ from, to: i + 1, open: false });
      from = -1;
      continue;
    }
    const starts = i === 0 || BEFORE_OPEN.test(text[i - 1]);
    if (marks.single) {
      if (!("‘'".includes(char) && starts && next && !/\s/.test(next))) continue;
      closer = "’'";
    } else if (marks.turned && char === "»") closer = "«";
    else if (char in CLOSERS && !(marks.turned && char === "«")) {
      if ('"”'.includes(char) && (!starts || !next || /\s/.test(next))) continue;
      closer = CLOSERS[char];
    } else continue;
    from = i;
  }
  if (
    from >= 0 &&
    (from === 0 || /[,:.!?…]\s*$/.test(text.slice(0, from)) || (marks.single === false && "“«„".includes(text[from])))
  )
    if (!marks.single || from === 0) quotes.push({ from, to: text.length, open: true });
  return quotes;
}

const SAID_EAST = /^と(?!い[うっ])[^。「」]{0,12}?(?:言(?!葉)|答|聞|尋|叫|話|笑|つぶや|呟|ささや|囁)/;

function isSpeech(text: string, quote: Quote, after: string, before: string): boolean {
  const inner = text.slice(quote.from + 1, quote.open ? quote.to : quote.to - 1).trim();
  if (!LETTER.test(inner)) return false;
  const words = inner.split(/\s+/).length;
  const ends = /[.,!?…—–。，！？؟،-]$/.test(inner);
  const lead = text.slice(0, quote.from).trimEnd();
  if (!lead && !text.slice(quote.to).trim()) return true;
  const said = hintBefore(before);
  const last = lead.slice(-1);
  if (last === "：" || SAID_EAST.test(after)) return true;
  if (last && LETTER.test(last)) {
    if (!said.verb || !said.hint) return false;
    return /^\p{Lu}/u.test(inner) || words > 5;
  }
  if (/[,:]/.test(last)) return said.verb ? said.hint !== null : ends || words >= 4;
  if (last === "(") return false;
  return ends || words >= 5 || hintAfter(after, !last && runsOn(text, quote)) !== null;
}

function proseParagraph(text: string, marks: Marks): Piece[] {
  const dash = (marks.hyphen ? /^\s*[—–―-]\s*(?=\S)/ : /^\s*[—–―]\s*(?=\S)/).exec(text);
  if (dash) return dashParagraph(text, dash[0].length, marks.hyphen);
  const all = findQuotes(text, marks);
  const quotes = all.filter((quote, i) =>
    isSpeech(text, quote, text.slice(quote.to, all[i + 1]?.from), text.slice(i > 0 ? all[i - 1].to : 0, quote.from)),
  );
  const pieces: Piece[] = [];
  let at = 0;
  quotes.forEach((quote, i) => {
    const before = text.slice(at, quote.from);
    if (before) pieces.push({ text: before, said: false });
    pieces.push({
      text: text.slice(quote.from, quote.to),
      said: true,
      open: quote.open,
      hint: hintBefore(before).hint ?? hintAfter(text.slice(quote.to, quotes[i + 1]?.from), runsOn(text, quote)),
    });
    at = quote.to;
  });
  if (at < text.length) pieces.push({ text: text.slice(at), said: false });
  return pieces;
}

function dashParagraph(text: string, lead: number, hyphen: boolean): Piece[] {
  const breaks = hyphen ? /\s-\s*(?=\S)|-(?=[\s.,])/gu : /\s*[—–―]\s+|\s+[—–―]\s*|[—–―](?=[.,;:!?])/gu;
  const cuts = [lead, ...[...text.slice(lead).matchAll(breaks)].map((match) => lead + (match.index ?? 0) + match[0].length)];
  const pieces: Piece[] = [];
  cuts.forEach((from, i) => {
    const part = text.slice(i === 0 ? 0 : from, cuts[i + 1]);
    const previous = pieces.at(-1);
    if (previous?.said && hintAfter(part)) {
      previous.hint ??= hintAfter(part);
      pieces.push({ text: part, said: false });
      return;
    }
    if (previous?.said) {
      previous.text += part;
      return;
    }
    const own = i === 0 ? part.slice(lead) : part;
    const told = /[,!?…]\s+(?=[\p{L}'’-]+(?:\s+\p{L}|-(?:t-)?(?:il|elle)\b))/gu;
    for (const match of own.matchAll(told)) {
      const at = (match.index ?? 0) + match[0].length;
      const tail = own.slice(at);
      if (!SPEECH_VERBS.has(tokensOf(tail)[0]?.lower)) continue;
      const hint = hintAfter(tail);
      if (!hint) continue;
      const end = /[.!?…]\s*/.exec(tail);
      const stop = end ? at + end.index + end[0].length : own.length;
      pieces.push({ text: part.slice(0, part.length - own.length + at), said: true, hint });
      pieces.push({ text: own.slice(at, stop), said: false });
      if (stop < own.length) pieces.push({ text: own.slice(stop), said: true, hint });
      return;
    }
    pieces.push({ text: part, said: true, hint: null });
  });
  return pieces;
}

const NARRATING = /^(?:the )?(?:narrator|narration|voice ?over|vo|erzähler(?:in)?|narrateur|narradora?|verteller|旁白|ナレーター|ナレーション|해설|내레이션)$/i;

function scriptParagraph(block: Block): Piece[] {
  const { label = "", name = "", text } = block;
  const said = text.slice(label.length);
  const aside = /^\s*(?:\([^)\n]{1,80}\)|\*[^*\n]{1,80}\*(?=\s+\S))\s*/.exec(said)?.[0] ?? "";
  return [
    { text: label + aside, said: false, silent: true },
    { text: said.slice(aside.length), said: true, hint: nameHint(NARRATING.test(name) ? "Narrator" : name) },
  ].filter((piece) => piece.text !== "");
}

interface Known {
  id: string;
  name: string;
  words: string[];
  titled: string | null;
  described: boolean;
  gender: Gender;
  votes: number;
}

const calm = (word: string) =>
  word.length > 1 && word === word.toUpperCase() && /\p{L}{2}/u.test(word) ? word.charAt(0) + word.slice(1).toLowerCase() : word;

class People {
  readonly all: Known[] = [];
  late = false;
  private readonly byWord = new Map<string, Known[]>();

  find(raw: string): string {
    if (raw === "Narrator" || raw === "I") return NARRATOR;
    const parts = raw.replace(/\s+/g, " ").trim().split(" ").map(calm);
    let titled: string | null = null;
    const described = DETERMINERS.has(parts[0].toLowerCase()) && parts.length > 1;
    if (described) parts.shift();
    while (!described && parts.length > 1 && plain(parts[0]).replace(/\.$/, "") in TITLES) titled = parts.shift() ?? null;
    const words = parts.map(plain);
    const gendered = titled ? TITLES[plain(titled).replace(/\.$/, "")] : null;
    const same = this.all.filter((one) => this.matches(one, words, described, gendered));
    const exact = same.find((one) => one.words.join(" ") === words.join(" "));
    const match = exact ?? (same.length === 1 ? same[0] : undefined);
    if (match) {
      const shorter = words.length < match.words.length && !match.described;
      const barer = match.titled !== null && titled === null && words.length <= match.words.length;
      if (shorter || barer) {
        match.name = shorter && titled && match.titled === null ? match.name : [titled, ...parts].filter(Boolean).join(" ");
        match.titled = titled;
      }
      for (const word of words) if (!match.words.includes(word)) match.words.push(word);
      match.gender ??= gendered;
      this.index(match);
      return match.id;
    }
    const name = described ? `The ${parts.join(" ")}` : [titled, ...parts].filter(Boolean).join(" ");
    const own: Gender = gendered ?? (WOMEN.has(words[0]) ? "f" : MEN.has(words[0]) ? "m" : null);
    const known: Known = {
      id: name.toLowerCase(),
      name: titled && parts.length > 1 ? parts.join(" ") : name,
      words,
      titled,
      described,
      gender: this.late ? own : gendered,
      votes: 0,
    };
    this.all.push(known);
    this.index(known);
    return known.id;
  }

  private matches(one: Known, words: string[], described: boolean, gender: Gender): boolean {
    if (one.described !== described) return false;
    if (gender && one.gender && gender !== one.gender) return false;
    if (one.words.join(" ") === words.join(" ")) return true;
    if ([...words, ...one.words].some((word) => /^\d+$/.test(word))) return false;
    const [short, long] = words.length < one.words.length ? [words, one.words] : [one.words, words];
    if (short.length === long.length || !short.every((word) => long.includes(word))) return false;
    return short.at(-1) === long.at(-1) || (!described && short[0] === long[0]);
  }

  private index(one: Known) {
    for (const word of one.described ? one.words.slice(-1) : one.words) {
      const had = this.byWord.get(word) ?? [];
      if (!had.includes(one)) this.byWord.set(word, [...had, one]);
    }
  }

  named(tokens: readonly Token[]): { at: number; one: Known }[] {
    return tokens.flatMap((token, at) => {
      const word = token.lower.replace(/'s$/, "");
      const found = this.byWord.get(word);
      if (found?.length !== 1 || (!token.cap && !found[0].described)) return [];
      return [{ at, one: found[0] }];
    });
  }

  get(id: string) {
    return this.all.find((one) => one.id === id);
  }
}

function guessGenders(paras: readonly Para[], people: People) {
  for (const { pieces } of paras) {
    let near: Known | null = null;
    let since = 0;
    for (const { text, said } of pieces) {
      if (said) continue;
      const tokens = tokensOf(text);
      const named = new Map(people.named(tokens).map(({ at, one }) => [at, one]));
      tokens.forEach(({ lower }, at) => {
        const one = named.get(at);
        since += 1;
        if (one) {
          near = one;
          since = 0;
        } else if (near && since < 14) {
          if (SHE.has(lower)) near.votes += 1;
          else if (HE.has(lower)) near.votes -= 1;
        }
      });
    }
  }
  for (const one of people.all) {
    const noun = one.words.at(-1) ?? "";
    const known: Gender =
      SHE_NOUNS.has(noun) || WOMEN.has(one.words[0]) ? "f" : HE_NOUNS.has(noun) || MEN.has(one.words[0]) ? "m" : null;
    one.gender ??= Math.abs(one.votes) > 1 || !known ? (one.votes > 0 ? "f" : one.votes < 0 ? "m" : known) : known;
  }
}

const LULL = 3;

function castLines(paras: readonly Para[], people: People) {
  const recent: string[] = [];
  const saw = (id: string) => {
    const at = recent.indexOf(id);
    if (at >= 0) recent.splice(at, 1);
    recent.push(id);
  };
  let last: string | null = null;
  let other: string | null = null;
  let quiet = LULL + 1;
  let open: string | null = null;
  let subject: string | null = null;
  let waiting: Piece[][] = [];
  let now = 0;

  const pronounOf = (gender: "f" | "m"): string => {
    const fits = [...recent].reverse().filter((id) => {
      const one = people.get(id);
      return one && (one.gender === gender || one.gender === null);
    });
    if (fits.length > 1 && fits[0] === last && quiet <= 1 && other && fits.includes(other)) return other;
    if (fits[0]) {
      const one = people.get(fits[0]);
      if (one) one.gender = gender;
      return fits[0];
    }
    const spoken = last && quiet <= 1 ? called(paras, now, last, people) : null;
    if (spoken && people.get(spoken)?.gender !== (gender === "f" ? "m" : "f")) return spoken;
    const id = people.find(gender === "f" ? "A woman" : "A man");
    const one = people.get(id);
    if (one) {
      one.gender = gender;
      one.name = gender === "f" ? "A woman" : "A man";
    }
    return id;
  };
  const resolve = (hint: Hint): string => {
    if ("name" in hint) return hint.name === SOMEONE ? people.find(SOMEONE) : people.find(hint.name);
    if (hint.pronoun === "me") return NARRATOR;
    if (hint.pronoun === "them") return people.find(SOMEONE);
    return pronounOf(hint.pronoun);
  };
  const speaks = (id: string) => {
    if (id !== last) other = last;
    last = id;
    saw(id);
  };
  const settle = (first: string | null) => {
    if (waiting.length === 0) return;
    const second = first && other && other !== first ? other : null;
    waiting.reverse().forEach((pieces, i) => {
      const id = first && i % 2 === 1 ? first : (second ?? people.find(SOMEONE));
      for (const piece of pieces) piece.who = id;
    });
    waiting = [];
  };

  for (const [index, { kind, pieces }] of paras.entries()) {
    now = index;
    if (kind !== "text") {
      settle(last);
      last = other = open = subject = null;
      quiet = LULL + 1;
      continue;
    }
    const speech = pieces.filter(({ said }) => said);
    if (speech.length === 0) {
      const named = people.named(tokensOf(pieces.map(({ text }) => text).join("")));
      for (const { one } of named) saw(one.id);
      subject = named.length > 0 && named.every(({ one }) => one === named[0].one) ? named[0].one.id : null;
      quiet += 1;
      open = null;
      if (quiet > LULL) {
        settle(last);
        last = other = null;
      }
      continue;
    }
    if (quiet > LULL) last = other = null;
    let beat: string | null = null;
    for (const piece of pieces) {
      if (piece.said) {
        if (piece.hint) {
          piece.who = resolve(piece.hint);
          saw(piece.who);
        }
        continue;
      }
      if (piece.silent) continue;
      const tokens = tokensOf(piece.text);
      const named = people.named(tokens);
      beat ??=
        named[0]?.one.id ??
        (piece === pieces[0] && tokens[1]?.cap === false && isFirstName(tokens[0]?.lower) ? people.find(tokens[0].word) : null);
      for (const { one } of named) saw(one.id);
    }
    const told = speech.find(({ who }) => who)?.who ?? null;
    let who = told ?? (open && /^[“"«‘„]/.test(speech[0].text) ? open : null) ?? beat;
    if (!who && last) {
      const before = last;
      who = other ?? called(paras, index, before, people) ?? upcoming(paras, index, before, people);
      if (!who && quiet > 0 && subject) who = subject;
      who ??= people.find(SOMEONE);
    }
    if (!who && quiet > 0 && subject && waiting.length === 0) who = subject;
    const goesOn = waiting.at(-1)?.at(-1)?.open === true && /^[“"«‘„]/.test(speech[0].text);
    if (who) {
      let speaking = who;
      for (const piece of speech) {
        speaking = piece.who ?? speaking;
        piece.who = speaking;
      }
      if (goesOn) for (const piece of waiting.pop() ?? []) piece.who = speech[0].who;
      if (waiting.length > 0) {
        other = upcoming(paras, index, who, people);
        settle(speech[0].who ?? who);
        other = null;
      }
      for (const piece of speech) if (piece.who) speaks(piece.who);
    } else if (goesOn) waiting.at(-1)?.push(...speech);
    else waiting.push(speech);
    open = speech.at(-1)?.open ? (speech.at(-1)?.who ?? null) : null;
    subject = null;
    quiet = 0;
  }
  settle(last);
}

const isFirstName = (word: string) => WOMEN.has(word) || MEN.has(word);
const VOCATIVE = /(?:^|[,“"«‘—–]\s*)(\p{Lu}[\p{L}'’-]+)\s*(?=[,.!?…])/gu;

function called(paras: readonly Para[], index: number, speaker: string, people: People): string | null {
  for (let i = index - 1; i >= 0 && i >= index - 2; i -= 1)
    for (const piece of paras[i].pieces) {
      if (!piece.said || piece.who !== speaker) continue;
      const found = people.named(tokensOf(piece.text)).find(({ one }) => one.id !== speaker);
      if (found) return found.one.id;
      const hailed = [...piece.text.matchAll(VOCATIVE)].map(([, name]) => name).find((name) => isFirstName(name.toLowerCase()));
      if (hailed) {
        const id = people.find(hailed);
        if (id !== speaker) return id;
      }
    }
  return null;
}

const AHEAD = 60;

function upcoming(paras: readonly Para[], index: number, speaker: string, people: People): string | null {
  let quiet = 0;
  for (let i = index + 1; i < Math.min(paras.length, index + AHEAD) && quiet <= LULL && paras[i].kind === "text"; i += 1) {
    const speech = paras[i].pieces.filter(({ said }) => said);
    quiet = speech.length === 0 ? quiet + 1 : 0;
    for (const { hint } of speech) {
      if (!hint || !("name" in hint) || hint.name === SOMEONE) continue;
      const id = people.find(hint.name);
      if (id !== speaker) return id;
    }
  }
  return null;
}

function marksOf(text: string, blocks: readonly Block[]): Marks {
  const starts = blocks.filter((block) => /^\s*-\s+\S/.test(block.text));
  const count = (mark: RegExp) => (text.match(mark) ?? []).length;
  const singles = count(/(?:^|[\s([—–])[‘'](?=\S)/gmu);
  const doubles = count(/[“„«»「]|(?:^|[\s([—–])["”](?=\S)/gmu);
  const inside = count(/^\s*[‘'](?=\S)/gmu) > count(/^\s*["“„«»「”]/gmu) && singles > doubles;
  const closed = /[.,!?…—–-][’'](?=[\s.,;:!?)—–]|$)/mu.test(text);
  const first = /[«»]/.exec(text);
  return {
    single: singles > 0 && closed && (doubles === 0 || inside),
    turned: first?.[0] === "»" && /«/.test(text),
    hyphen:
      starts.length >= 2 &&
      starts.some(({ text: line }) => /\s-\s*\S/.test(line) && hintAfter(line.replace(/^\s*-\s+.*?\s-\s*/, "")) !== null),
  };
}

const keyText = (text: string) => (text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []).join(" ").slice(0, 90);

export function readStory(source: string, choices: StoryChoices = {}, added: readonly string[] = []): Story {
  const text = source.replace(/\r\n?/g, "\n");
  const { title, chapters, script } = blocksOf(text, added);
  const blocks = chapters.flatMap((chapter) => chapter.blocks);
  const marks = marksOf(text, blocks);
  const paras: Para[] = blocks.map((block) => ({
    kind: block.kind,
    pieces:
      block.kind !== "text"
        ? [{ text: block.text, said: false, silent: block.kind === "break" }]
        : block.label !== undefined
          ? scriptParagraph(block)
          : script && /^\s*[([].*[)\]]\s*$/.test(block.text)
            ? [{ text: block.text, said: false, silent: true }]
            : proseParagraph(block.text, marks),
  }));
  const people = new People();
  const said = paras.flatMap(({ pieces }) => pieces.filter((piece) => piece.said));
  const words = said.map((piece) => keyText(piece.text));
  const total = new Map<string, number>();
  for (const one of words) total.set(one, (total.get(one) ?? 0) + 1);
  const seen = new Map<string, number>();
  said.forEach((piece, i) => {
    const place = `${words[i]}|${words[i - 1]?.slice(0, 40) ?? ""}`;
    const times = seen.get(place) ?? 0;
    seen.set(place, times + 1);
    piece.key = `${place}#${times}${total.get(words[i]) === 1 ? "!" : ""}`;
  });
  const saidOnce = new Map(
    Object.entries(choices).flatMap(([key, name]) => (key.endsWith("!") ? [[key.split("|")[0], name] as const] : [])),
  );
  const chosenFor = (key: string) =>
    choices[key] ?? (key.endsWith("!") ? (choices[key.slice(0, -1)] ?? saidOnce.get(key.split("|")[0])) : choices[`${key}!`]);
  for (const { pieces } of paras)
    for (const piece of pieces) {
      if (!piece.said) continue;
      if (piece.hint && "name" in piece.hint) people.find(piece.hint.name);
    }
  for (const { pieces } of paras)
    for (const piece of pieces) {
      const chosen = piece.key && chosenFor(piece.key);
      if (!chosen) continue;
      piece.hint = nameHint(chosen);
      if (piece.hint && "name" in piece.hint) people.find(piece.hint.name);
    }
  guessGenders(paras, people);
  people.late = true;
  castLines(paras, people);

  const lines = new Map<string, number>();
  let at = 0;
  let recast = false;
  const built = chapters.map(
    (chapter, c): StoryChapter => ({
      title: chapter.title,
      paragraphs: chapter.blocks.map((block, p): StoryParagraph => {
        const id = `${c}:${p}`;
        const spans = paras[at].pieces.map((piece, i): StorySpan => {
          const speaker = piece.silent ? null : piece.said ? (piece.who ?? NARRATOR) : NARRATOR;
          if (speaker && LETTER.test(piece.text)) lines.set(speaker, (lines.get(speaker) ?? 0) + 1);
          return { id: `${id}:${i}`, text: piece.text, speaker, said: piece.said, key: piece.key ?? "" };
        });
        if (block.name) {
          const { label = "", name } = block;
          const line = spans.find((span) => span.said);
          const chosen = Boolean(line && chosenFor(line.key));
          // Without a label, a line after a stage direction would be read as the corrected speaker before it.
          if (line?.speaker && (chosen || (recast && !label))) {
            const cue = relabel(label, name, people.get(line.speaker)?.name ?? "Narrator");
            if (label) spans[0].text = cue + spans[0].text.slice(label.length);
            else spans.unshift({ id: `${id}:cue`, text: cue, speaker: null, said: false, key: "" });
          }
          recast = chosen;
        }
        at += 1;
        const cue = block.line !== undefined && block.name && block.label !== undefined
          ? { line: block.line, label: block.label, name: block.name }
          : undefined;
        return { id, kind: block.kind, spans, ...(block.runsOn && { runsOn: true }), ...(cue && { cue }) };
      }),
    }),
  );
  const cast = [...lines].map(([id, count]): StoryCharacter => {
    const one = people.get(id);
    return { id, name: one?.name ?? "Narrator", gender: one?.gender ?? null, lines: count };
  });
  return { title, chapters: built, cast, script };
}

/** A podcast cue belongs in the editable script. Keep the override for prose or ambiguous labels. */
export function changePodcastSpeaker(
  text: string,
  story: Story,
  key: string,
  name: string,
  choices: StoryChoices,
  added: readonly string[],
): { text: string; choices: StoryChoices; added: string[] } | null {
  const paragraphs = story.chapters.flatMap((chapter) => chapter.paragraphs);
  const at = paragraphs.findIndex(({ spans }) => spans.some((span) => span.said && span.key === key));
  const cue = paragraphs[at]?.cue;
  if (!cue?.label) return null;
  // Keep the original line breaks, indentation, and spacing after the label.
  const lines = text.split(/(\r\n?|\n)/);
  const label = cue.label.trimEnd();
  const formatted = relabel(cue.label, cue.name, name);
  // An ASCII colon without a space can follow a Chinese name, but not a Latin one.
  const next = /\p{Lo}:$/u.test(cue.label) && !/\p{Lo}:$/u.test(formatted.trimEnd()) ? formatted : formatted.trimEnd();
  const row = cue.line * 2;
  if (!lines[row]?.trimStart().startsWith(label)) return null;
  lines[row] = lines[row].replace(label, () => next);
  // A continuation after stage directions still belongs to the old speaker.
  const following = paragraphs.slice(at + 1).find((paragraph) => paragraph.cue || !paragraph.runsOn)?.cue;
  if (following?.label === "" && cue.name !== name) {
    const start = following.line * 2;
    lines[start] = lines[start].replace(/^\s*/, (indent) => indent + relabel("", "", following.name));
  }
  const changed = lines.join("");
  const remaining = { ...choices };
  delete remaining[key];
  // One label fewer can drop a speaker below what the parser recognizes, so the names are kept.
  const names = [...new Set([...added, ...paragraphs.flatMap((paragraph) => paragraph.cue?.name ?? []), name])];
  // A new name can change which labels the parser recognizes. Only commit an equivalent reading.
  const spoken = (story: Story) => story.chapters.flatMap(({ paragraphs }) =>
    paragraphs.flatMap(({ spans }) => spans.filter((span) => span.speaker !== null)),
  );
  const wanted = spoken(readStory(text, { ...choices, [key]: name }, added));
  const actual = spoken(readStory(changed, remaining, names));
  if (actual.length !== wanted.length || actual.some((span, i) =>
    span.speaker !== wanted[i].speaker || span.text.trim() !== wanted[i].text.trim()
  )) return null;
  return { text: changed, choices: remaining, added: names };
}

const LONG = 900;

export function storyWayFor(text: string): "podcast" | "story" | null {
  const isLong = text.trim().length > LONG;
  if (!/[“”«»„"「:‘'—–]/.test(text)) return isLong ? "story" : null;
  // A whole book would be read again on every key.
  const cut = text.length > 8000 ? text.lastIndexOf("\n", 8000) : -1;
  const { cast, chapters, script } = readStory(text.slice(0, cut > 0 ? cut : 8000));
  if (script && cast.length >= 2) return "podcast";
  if (isLong) return "story";
  const people = cast.filter(({ id }) => id !== NARRATOR);
  if (people.length >= 2) return "story";
  const named = people.some(({ name }) => name !== SOMEONE);
  return named &&
    cast.length >= 2 &&
    chapters.some(({ paragraphs }) =>
      paragraphs.some(({ spans }) => spans.some(({ said }) => said)),
    )
    ? "story"
    : null;
}
