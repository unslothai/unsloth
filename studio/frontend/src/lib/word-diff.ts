// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { DiffRow } from "./diff-rows";

/** Character offsets into a line, end exclusive. */
export type WordRange = [start: number, end: number];

const WORDS = /[\p{L}\p{N}\p{M}_]+|\s+|[^\p{L}\p{N}\p{M}_\s]/gu;
const MAX_WORDS = 400;
// Below this share of common text the lines are different lines, and marking most of both says nothing.
const MIN_ALIKE = 0.4;

const inked = (text: string) => text.replace(/\s/g, "").length;

function rangesOf(words: readonly string[], kept: ReadonlySet<number>) {
  const ranges: WordRange[] = [];
  let at = 0;
  words.forEach((word, index) => {
    const end = at + word.length;
    const last = ranges.at(-1);
    if (!kept.has(index)) {
      if (last?.[1] === at) last[1] = end;
      else ranges.push([at, end]);
    } else if (
      !word.trim() &&
      last?.[1] === at &&
      index + 1 < words.length &&
      !kept.has(index + 1)
    )
      last[1] = end; // A space between two changed words belongs to the change.
    at = end;
  });
  return ranges;
}

/** What changed between two versions of a line, or null when they are not versions of one line. */
export function changedWords(
  before: string,
  after: string,
): { before: WordRange[]; after: WordRange[] } | null {
  const a = before.match(WORDS) ?? [];
  const b = after.match(WORDS) ?? [];
  if (!a.length || !b.length || a.length > MAX_WORDS || b.length > MAX_WORDS)
    return null;
  const width = b.length + 1;
  const table = new Uint16Array((a.length + 1) * width);
  for (let i = a.length - 1; i >= 0; i--)
    for (let j = b.length - 1; j >= 0; j--)
      table[i * width + j] =
        a[i] === b[j]
          ? (table[(i + 1) * width + j + 1] ?? 0) + 1
          : Math.max(
              table[(i + 1) * width + j] ?? 0,
              table[i * width + j + 1] ?? 0,
            );
  const keptBefore = new Set<number>();
  const keptAfter = new Set<number>();
  let common = 0;
  for (let i = 0, j = 0; i < a.length && j < b.length; ) {
    if (a[i] === b[j]) {
      common += inked(a[i] ?? "");
      keptBefore.add(i++);
      keptAfter.add(j++);
    } else if (
      (table[(i + 1) * width + j] ?? 0) >= (table[i * width + j + 1] ?? 0)
    )
      i++;
    else j++;
  }
  if (common < MIN_ALIKE * Math.max(inked(before), inked(after))) return null;
  return { before: rangesOf(a, keptBefore), after: rangesOf(b, keptAfter) };
}

/** Changed words by row index: a run of removed lines is matched in order with the added run after it. */
export function wordRanges(rows: readonly DiffRow[]): Map<number, WordRange[]> {
  const found = new Map<number, WordRange[]>();
  let at = 0;
  while (at < rows.length) {
    const start = at;
    while (rows[at]?.kind === "remove") at++;
    const added = at;
    while (rows[at]?.kind === "add") at++;
    const pairs = Math.min(added - start, at - added);
    for (let n = 0; n < pairs; n++) {
      const words = changedWords(
        rows[start + n]?.text ?? "",
        rows[added + n]?.text ?? "",
      );
      if (!words) continue;
      found.set(start + n, words.before);
      found.set(added + n, words.after);
    }
    if (at === start) at++;
  }
  return found;
}

/** A line's tokens cut at the ranges' edges, so a marked piece keeps its colours. */
export function markedPieces<T extends { content: string }>(
  tokens: readonly T[],
  ranges: readonly WordRange[],
): { marked: boolean; tokens: T[] }[] {
  const pieces: { marked: boolean; tokens: T[] }[] = [];
  let at = 0;
  for (const token of tokens) {
    const end = at + token.content.length;
    let from = at;
    while (from < end) {
      const here = from;
      const range = ranges.find(([, stop]) => stop > here);
      const marked = range !== undefined && range[0] <= here;
      const to = Math.min(end, range ? range[marked ? 1 : 0] : end);
      const piece = {
        ...token,
        content: token.content.slice(from - at, to - at),
      };
      const last = pieces.at(-1);
      if (last?.marked === marked) last.tokens.push(piece);
      else pieces.push({ marked, tokens: [piece] });
      from = to;
    }
    at = end;
  }
  return pieces;
}
