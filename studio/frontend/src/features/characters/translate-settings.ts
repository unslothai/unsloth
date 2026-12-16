// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Translating a character's settings into the language the app's UI is in.
//
// The settings are flattened into one list of strings, handed to the Translate feature's own
// runner, and filled back in by position. Nothing here decides what a model says: it only decides
// which strings go out, and what comes back is written where it came from.
//
// The original is captured once, before the first translation, and never overwritten. Translating
// again therefore starts from the original rather than from a previous translation, and restoring
// always returns to the real original whatever was edited in between.

// The Translate feature's index is its lazily routed page; importing it would pull the whole
// translator into the characters chunk. Only the language table is needed here.
// eslint-disable-next-line no-restricted-imports -- leaf import; the page barrel is the lazy route.
import { findTranslateLanguage } from "@/features/translate/languages";
import { runtimeMacros } from "./prompt/macros";
import type { Character, Lorebook, LorebookEntry, TranslateOriginal } from "./types";
import type { CharacterPatch } from "./api";

/** The plain settings fields, in the order they are sent. */
const TEXT_FIELDS = [
  "description",
  "personality",
  "scenario",
  "firstMes",
  "mesExample",
  "systemPrompt",
  "postHistoryInstructions",
  "creatorNotes",
] as const;

type TextField = (typeof TEXT_FIELDS)[number];

/** A lorebook keyword that is a pattern, not a word: translating it would change what it matches. */
const REGEX_KEY = /^\/(.+)\/([gimsuy]*)$/;

/** A key the translator must not touch: a pattern, or nothing to translate. */
function skipsKey(key: string, entry: LorebookEntry): boolean {
  const trimmed = key.trim();
  if (!trimmed) return true;
  if (REGEX_KEY.test(trimmed)) return true;
  // V3 cards mark every key as a regex even when the keys are plain words.
  return entry.use_regex === true;
}

/** The entries a book walks, in order. */
export function translateableEntries(book: Lorebook | null | undefined): LorebookEntry[] {
  return book?.entries ?? [];
}

/** The UI locale as a language the Translate feature can write, or null when it cannot.
 *  `sv` is a UI locale with no Translate language: answering in English would be a silent lie. */
export function targetLanguageFor(locale: string): string | null {
  const lower = locale.toLowerCase();
  const direct = findTranslateLanguage(lower);
  if (direct) return direct.code;
  if (lower === "zh-tw" || lower.startsWith("zh-hant")) return "zh-Hant";
  if (lower.startsWith("zh")) return "zh";
  // es-419 and pt-BR are regional variants of languages the translator knows by their base code.
  const base = lower.split("-")[0];
  return findTranslateLanguage(base)?.code ?? null;
}

type Slot =
  | { kind: "text"; field: TextField }
  | { kind: "greeting"; index: number }
  | { kind: "tag"; index: number }
  | { kind: "depth" }
  | { kind: "bookName" }
  | { kind: "entryText"; entry: number; field: "comment" | "content" }
  | { kind: "entryKey"; entry: number; list: "keys" | "secondary_keys"; index: number };

/** Two equal slots are the same place, so a freshly built slot finds the answer given for it. */
function slotKey(slot: Slot): string {
  switch (slot.kind) {
    case "text":
      return `text:${slot.field}`;
    case "greeting":
      return `greeting:${slot.index}`;
    case "tag":
      return `tag:${slot.index}`;
    case "depth":
      return "depth";
    case "bookName":
      return "bookName";
    case "entryText":
      return `entryText:${slot.entry}:${slot.field}`;
    case "entryKey":
      return `entryKey:${slot.entry}:${slot.list}:${slot.index}`;
  }
}

/** Where each sent string came from, in the order it was sent. */
function slots(source: TranslateOriginal): Slot[] {  const out: Slot[] = [];
  for (const field of TEXT_FIELDS) {
    if (typeof source[field] === "string") out.push({ kind: "text", field });
  }
  (source.alternateGreetings ?? []).forEach((_, index) => out.push({ kind: "greeting", index }));
  out.push({ kind: "depth" });
  (source.tags ?? []).forEach((_, index) => out.push({ kind: "tag", index }));
  const book = source.characterBook;
  if (book) {
    out.push({ kind: "bookName" });
    translateableEntries(book).forEach((entry, entryIndex) => {
      out.push({ kind: "entryText", entry: entryIndex, field: "comment" });
      out.push({ kind: "entryText", entry: entryIndex, field: "content" });
      for (const list of ["keys", "secondary_keys"] as const) {
        entry[list].forEach((_, index) => out.push({ kind: "entryKey", entry: entryIndex, list, index }));
      }
    });
  }
  return out;
}

/** The settings a translation reads from: the captured original when there is one, otherwise
 *  what the character holds right now. */
function sourceOf(character: Character): TranslateOriginal {
  return character.translateOriginal ?? originalSnapshot(character);
}

function textAt(source: TranslateOriginal, slot: Slot): string {
  switch (slot.kind) {
    case "text":
      return source[slot.field] ?? "";
    case "greeting":
      return source.alternateGreetings?.[slot.index] ?? "";
    case "tag":
      return source.tags?.[slot.index] ?? "";
    case "depth":
      return source.depthPrompt?.prompt ?? "";
    case "bookName":
      return source.characterBook?.name ?? "";
    case "entryText":
      return translateableEntries(source.characterBook)[slot.entry]?.[slot.field] ?? "";
    case "entryKey":
      return translateableEntries(source.characterBook)[slot.entry]?.[slot.list][slot.index] ?? "";
  }
}

/** The slots that carry a string worth sending: blanks and pattern keywords are left out, because
 *  a model has nothing to say about an empty field and a pattern is not a word. */
function sentSlots(source: TranslateOriginal): Slot[] {
  return slots(source).filter((slot) => {
    const text = textAt(source, slot);
    if (text.trim() === "") return false;
    if (slot.kind === "entryKey") {
      return !skipsKey(text, translateableEntries(source.characterBook)[slot.entry]);
    }
    return true;
  });
}

/** Every string to translate, in the order `applyTranslations` fills them back. */
export function collectTexts(source: TranslateOriginal): string[] {
  return sentSlots(source).map((slot) => textAt(source, slot));
}

/** A key list with the translated keywords added beside the originals, which stay so the entry
 *  keeps firing for anyone still writing in the source language. A key that is only whitespace
 *  never fired, so it is dropped rather than kept. */
function withTranslatedKeys(originals: readonly string[], translated: readonly string[]): string[] {
  const out = originals.filter((key) => key.trim() !== "");
  const seen = new Set(out.map((key) => key.toLowerCase()));
  for (const key of translated) {
    const trimmed = key.trim();
    if (!trimmed || seen.has(trimmed.toLowerCase())) continue;
    seen.add(trimmed.toLowerCase());
    out.push(trimmed);
  }
  return out;
}

/** The original text when a translation lost, invented or rewrote a runtime macro, else the
 *  translation. The macro registry is the prompt builder's own, so nothing it expands goes
 *  unchecked. */
function keepMacros(original: string, translated: string): string {
  const before = runtimeMacros(original);
  const after = runtimeMacros(translated);
  const same =
    before.length === after.length && before.every((macro, index) => macro === after[index]);
  return same ? translated : original;
}

/** `texts` is what `collectTexts` returned for `source`; `translated` is the same length.
 *  Positions, not texts, pair the two: a card repeats itself, and "dragon" as a keyword and
 *  "dragon" as a tag are two answers, not one. */
export function applyTranslations(
  source: TranslateOriginal,
  texts: readonly string[],
  translated: readonly string[],
): CharacterPatch {
  const sent = sentSlots(source);
  if (texts.length !== sent.length || translated.length !== sent.length) {
    throw new Error(
      `translated length ${translated.length} does not match the ${sent.length} strings sent`,
    );
  }
  // Only the slots that were sent have an answer; the rest keep their original text.
  const answers = new Map<string, string>();
  sent.forEach((slot, index) => answers.set(slotKey(slot), translated[index]));

  const at = (slot: Slot): string | undefined => answers.get(slotKey(slot));

  const patch: Record<string, unknown> = {};
  for (const field of TEXT_FIELDS) {
    if (typeof source[field] !== "string") continue;
    const original = source[field] ?? "";
    const next = at({ kind: "text", field });
    if (next !== undefined) patch[field] = keepMacros(original, next);
  }

  if (source.alternateGreetings) {
    patch.alternateGreetings = source.alternateGreetings.map((original, index) => {
      const next = at({ kind: "greeting", index });
      return next === undefined ? original : keepMacros(original, next);
    });
  }

  if (source.tags) {
    patch.tags = source.tags.map((original, index) => at({ kind: "tag", index }) ?? original);
  }

  if (source.depthPrompt) {
    const next = at({ kind: "depth" });
    patch.depthPrompt = {
      ...source.depthPrompt,
      prompt: next === undefined ? source.depthPrompt.prompt : keepMacros(source.depthPrompt.prompt, next),
    };
  }

  if (source.characterBook) {
    const book = source.characterBook;
    const entries = translateableEntries(book).map((entry, entryIndex) => {
      const next: LorebookEntry = { ...entry };
      for (const field of ["comment", "content"] as const) {
        const translatedText = at({ kind: "entryText", entry: entryIndex, field });
        if (translatedText !== undefined) next[field] = keepMacros(entry[field] ?? "", translatedText);
      }
      for (const list of ["keys", "secondary_keys"] as const) {
        const originals = entry[list];
        const translatedKeys = originals.flatMap((_, index) => {
          const value = at({ kind: "entryKey", entry: entryIndex, list, index });
          return value === undefined ? [] : [value];
        });
        next[list] = withTranslatedKeys(originals, translatedKeys);
      }
      return next;
    });
    const name = at({ kind: "bookName" });
    patch.characterBook = {
      ...book,
      name: name === undefined ? book.name : keepMacros(book.name, name),
      entries,
    };
  }

  return patch as CharacterPatch;
}

/** The settings as they stand now, which become the original the first time a character is
 *  translated. The name, creator and version are not translated, so they are not captured. */
export function originalSnapshot(character: Character): TranslateOriginal {
  const snapshot: TranslateOriginal = {};
  for (const field of TEXT_FIELDS) snapshot[field] = character[field];
  snapshot.alternateGreetings = [...character.alternateGreetings];
  snapshot.tags = [...character.tags];
  snapshot.depthPrompt = character.depthPrompt ? { ...character.depthPrompt } : null;
  snapshot.characterBook = character.characterBook
    ? { ...character.characterBook, entries: character.characterBook.entries.map((entry) => ({ ...entry })) }
    : null;
  return snapshot;
}

/** Whether this character can be restored: only a translated one has an original. */
export function hasOriginal(character: Character): boolean {
  return character.translateOriginal != null;
}

/** The patch that puts the original settings back. The snapshot itself is left alone, so the
 *  character can be translated again afterwards. */
export function restorePatch(character: Character): CharacterPatch {
  const original = character.translateOriginal;
  if (!original) throw new Error("this character has no original to restore");
  const patch: Record<string, unknown> = {};
  for (const field of TEXT_FIELDS) {
    if (typeof original[field] === "string") patch[field] = original[field];
  }
  if (original.alternateGreetings) patch.alternateGreetings = [...original.alternateGreetings];
  if (original.tags) patch.tags = [...original.tags];
  // Absent fields are sent as null, which the character PATCH ignores; only clear removes
  // something added after the original was captured. A missing key (an older snapshot) is left
  // alone on purpose.
  const clear: NonNullable<CharacterPatch["clear"]> = [];
  if (original.depthPrompt === null) clear.push("depthPrompt");
  else if (original.depthPrompt !== undefined) patch.depthPrompt = original.depthPrompt;
  if (original.characterBook === null) clear.push("characterBook");
  else if (original.characterBook !== undefined) patch.characterBook = original.characterBook;
  if (clear.length > 0) patch.clear = clear;
  return patch as CharacterPatch;
}

/** The settings a translation reads from: the captured original when there is one, otherwise
 *  what the character holds right now. Translating again therefore never builds on a previous
 *  translation, or on hand-edits made to one. */
export function translationSource(character: Character): TranslateOriginal {
  return sourceOf(character);
}
