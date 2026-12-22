// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type DiffRow, sideBySide } from "./diff-rows.ts";

export type DiffLine = Exclude<DiffRow, { kind: "hunk" | "note" }>;
export type DiffCell = { row: DiffLine; index: number | null };
export type DiffEntry = { key: string } & (
  | { kind: "line"; cells: [DiffCell] | [DiffCell | null, DiffCell | null] }
  | { kind: "gap"; at: number; count: number; context?: string }
  | { kind: "note"; text: string }
  | { kind: "jump"; everywhere: boolean }
);
/** `lines` of text and `spacing` between them add up to a chunk's height when none of them wraps. */
export type DiffChunk = {
  key: string;
  entries: DiffEntry[];
  lines: number;
  spacing: number;
};

const SPACING = { line: 0, gap: 8, jump: 3, note: 2 };

export const CHUNK_ROWS = 24;
export const MAX_INDENT = 24;
const TAIL = -1;
const EVERY_MATCH = /, every match$/;
const WIDE =
  /[\u1100-\u115f\u2e80-\ua4cf\uac00-\ud7a3\uf900-\ufaff\ufe30-\uff60\ud83c-\ud83e]/g;

/** The rows as drawn, in chunks. `lines` is the whole file, for the gaps in `open` and the tail.
 *  A chunk keeps its key while a gap elsewhere opens, so only what moved is drawn again. */
export function diffChunks(
  rows: readonly DiffRow[],
  split: boolean,
  lines: readonly string[] | null,
  open: readonly number[],
  cut: boolean,
): DiffChunk[] {
  const chunks: DiffChunk[] = [];
  let filling = "";
  const put = (group: string, entry: DiffEntry) => {
    if (group !== filling)
      chunks.push({
        key: `${group}@${entry.key}`,
        entries: [],
        lines: 0,
        spacing: 0,
      });
    filling = group;
    const chunk = chunks[chunks.length - 1] as DiffChunk;
    chunk.entries.push(entry);
    chunk.lines += entry.kind === "gap" ? 0 : 1;
    chunk.spacing += SPACING[entry.kind];
  };
  const both = (cell: DiffCell): [DiffCell] | [DiffCell, DiffCell] =>
    split ? [cell, cell] : [cell];
  const gap = (
    group: string,
    at: number,
    count: number,
    context: string | undefined,
    firstBefore: number,
    firstAfter: number,
  ) => {
    if (!lines || !open.includes(at))
      return put(group, { kind: "gap", key: `${at}`, at, count, context });
    for (let step = 0; step < count; step++) {
      const row: DiffLine = {
        kind: "same",
        text: lines[firstAfter - 1 + step] ?? "",
        before: firstBefore + step,
        after: firstAfter + step,
      };
      const key = `${at}:${step}`;
      put(`${at}:${Math.floor(step / CHUNK_ROWS)}`, {
        kind: "line",
        key,
        cells: both({ row, index: null }),
      });
    }
  };
  const cell = (index: number | null): DiffCell | null =>
    index === null ? null : { row: rows[index] as DiffLine, index };
  const units = split
    ? sideBySide(rows)
    : rows.map((_, index) => ({ left: null, right: null, full: index }));
  units.forEach(({ left, right, full }, unit) => {
    const group = `${Math.floor(unit / CHUNK_ROWS)}`;
    const index = full ?? (left === right ? left : null);
    const row = index === null ? undefined : rows[index];
    if (index === null || !row)
      return put(group, {
        kind: "line",
        key: `pair:${unit}`,
        cells: [cell(left), cell(right)],
      });
    const key = `${index}`;
    if (row.kind === "note") return put(group, { ...row, key });
    if (row.kind !== "hunk")
      return put(group, {
        kind: "line",
        key,
        cells: row.kind === "same" ? both({ row, index }) : [{ row, index }],
      });
    const everywhere = EVERY_MATCH.test(row.text);
    if (everywhere || (row.skipped === null && index > 0))
      return put(group, { kind: "jump", key, everywhere });
    if (row.skipped)
      gap(
        group,
        index,
        row.skipped,
        row.context,
        (row.before ?? 1) - row.skipped,
        (row.after ?? 1) - row.skipped,
      );
  });
  // After a closing note nothing is known to be unmodified.
  if (!lines || cut || rows.at(-1)?.kind === "note") return chunks;
  let [nextBefore, nextAfter] = [1, 1];
  for (const row of rows) {
    if (row.kind === "note") continue;
    const step = row.kind === "hunk" ? 0 : 1;
    if (row.before !== null) nextBefore = row.before + step;
    if (row.after !== null) nextAfter = row.after + step;
  }
  const tail = lines.length - nextAfter + 1;
  if (tail > 0) gap("tail", TAIL, tail, undefined, nextBefore, nextAfter);
  return chunks;
}

export function indentOf(text: string): number {
  const spaces = /^[ \t]*/.exec(text)?.[0].replace(/\t/g, "    ").length ?? 0;
  return Math.min(spaces, MAX_INDENT);
}

const columnsOf = (text: string) =>
  text.length +
  3 * (text.match(/\t/g)?.length ?? 0) +
  (text.match(WIDE)?.length ?? 0);

/** The longest lines, by letters and by columns: either can be the widest in a given font. */
export function widestLines(chunks: readonly DiffChunk[]): string {
  let [letters, wide] = ["", ""];
  let most = 0;
  for (const { entries } of chunks)
    for (const entry of entries) {
      if (entry.kind !== "line") continue;
      const text = entry.cells[0]?.row.text ?? "";
      if (text.length > letters.length) letters = text;
      const columns = columnsOf(text);
      if (columns > most) [most, wide] = [columns, text];
    }
  return letters === wide ? letters : `${letters}\n${wide}`;
}
