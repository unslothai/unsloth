// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Shorter words stay exact: one edit turns "web" into "set".
const TYPO_MIN_LENGTH = 4;
// Abbreviations need this many letters, or two letters would match nearly every label.
const ABBREVIATION_MIN_LENGTH = 3;

const words = (text: string) =>
  text
    .toLowerCase()
    .split(/[^\p{L}\p{N}]+/u)
    .filter(Boolean);

/** Optimal string alignment distance, cut off once it passes `limit`. */
function withinEdits(a: string, b: string, limit: number): boolean {
  if (Math.abs(a.length - b.length) > limit) return false;
  let before: number[] = [];
  let prev = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const row = [i];
    let best = i;
    for (let j = 1; j <= b.length; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      let d = Math.min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + cost);
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) {
        d = Math.min(d, before[j - 2] + 1);
      }
      row.push(d);
      best = Math.min(best, d);
    }
    if (best > limit) return false;
    before = prev;
    prev = row;
  }
  return prev[b.length] <= limit;
}

/** A word typed with one slip, whole or still being typed ("serch", "reserc"). */
function nearWord(word: string, token: string): boolean {
  if (word.length < TYPO_MIN_LENGTH) return false;
  for (const length of [word.length - 1, word.length, word.length + 1]) {
    if (length <= token.length && withinEdits(word, token.slice(0, length), 1))
      return true;
  }
  return withinEdits(word, token, 1);
}

/** "img" in "Create image", "serc" in "Web search": the letters in order from the start of a label word. */
function abbreviates(typed: string, label: string): boolean {
  if (typed.length < ABBREVIATION_MIN_LENGTH) return false;
  const tokens = words(label);
  const joined = tokens.join("");
  let start = 0;
  for (const token of tokens) {
    if (token[0] === typed[0]) {
      let at = start;
      let matched = 0;
      while (at < joined.length && matched < typed.length) {
        if (joined[at] === typed[matched]) matched++;
        at++;
      }
      if (matched === typed.length) return true;
    }
    start += token.length;
  }
  return false;
}

/**
 * Every typed word is in the row's text, ignoring spaces and punctuation ("websearch"), or one typo
 * away; or the whole query abbreviates the label, so a word still being typed with a slip keeps its row.
 */
export function plusSearchMatches(
  text: string,
  query: string,
  label = text,
): boolean {
  const typed = words(query);
  if (typed.length === 0) return true;
  const tokens = words(text);
  const joined = tokens.join("");
  if (joined.includes(typed.join(""))) return true;
  if (
    typed.every(
      (word) =>
        joined.includes(word) || tokens.some((token) => nearWord(word, token)),
    )
  )
    return true;
  return abbreviates(typed.join(""), label);
}
