// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type DiffRow =
  | {
      kind: "hunk";
      text: string;
      /** What git names after the hunk: the function it is in. */
      context: string;
      before: number | null;
      after: number | null;
      /** Unmodified lines left out above it; null when the diff doesn't say. */
      skipped: number | null;
    }
  | { kind: "note"; text: string }
  | {
      kind: "same" | "add" | "remove";
      text: string;
      before: number | null;
      after: number | null;
    };

const HUNK = /^@@(?: -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)?)? ?(.*?) ?@@ ?(.*)$/;

export function diffRows(diff: string): DiffRow[] {
  const rows: DiffRow[] = [];
  let before: number | null = null;
  let after: number | null = null;
  let inHunk = false;
  let counted = true;
  for (const raw of diff.replace(/\n$/, "").split("\n")) {
    const line = raw.endsWith("\r") ? raw.slice(0, -1) : raw;
    const hunk = HUNK.exec(line);
    if (hunk) {
      inHunk = true;
      const end = rows.length ? after : 1;
      before = hunk[1] === undefined ? null : Number(hunk[1]);
      after = hunk[2] === undefined ? null : Number(hunk[2]);
      // One edit above an earlier one, and no later gap can be counted.
      counted &&= end !== null && after !== null && (after || 1) >= end;
      const skipped = counted ? (after || 1) - (end ?? 0) : null;
      rows.push({
        kind: "hunk",
        text: hunk[3] || hunk[4] || "",
        // unifiedDiff numbers its own hunks "edit 1"; that is no function.
        context: /^edit \d+$/.test(hunk[4] ?? "") ? "" : (hunk[4] ?? ""),
        before,
        after,
        skipped,
      });
      continue;
    }
    if (!inHunk) continue;
    const text = line.slice(1);
    if (line[0] === "+") {
      rows.push({ kind: "add", text, before: null, after });
      if (after !== null) after++;
    } else if (line[0] === "-") {
      rows.push({ kind: "remove", text, before, after: null });
      if (before !== null) before++;
    } else if (line[0] === " " || line === "") {
      rows.push({ kind: "same", text, before, after });
      if (before !== null) before++;
      if (after !== null) after++;
    } else rows.push({ kind: "note", text: line.replace(/^\\ /, "") });
  }
  return rows;
}

/** The new file's lines, if the diff still fits them: only then can what it leaves out be shown. */
export function sourceLines(
  rows: readonly DiffRow[],
  source: string | undefined,
): string[] | null {
  if (!source) return null;
  const lines = source.replace(/\r?\n$/, "").split(/\r?\n/);
  const fits = rows.every((row) => {
    if (row.kind === "hunk") return row.skipped !== null;
    if (row.kind === "note" || row.kind === "remove") return true;
    return row.after !== null && lines[row.after - 1] === row.text;
  });
  return fits ? lines : null;
}

const MAX_CELLS = 250_000;
const bare = (text: string) => text.replace(/\s+/g, "");

/** The rows with every line that only changed its spacing shown as unchanged. */
export function withoutWhitespaceChanges(rows: readonly DiffRow[]): DiffRow[] {
  const out: DiffRow[] = [];
  for (let at = 0; at < rows.length; ) {
    const start = at;
    while (rows[at]?.kind === "remove") at++;
    const removed = rows.slice(start, at) as Extract<
      DiffRow,
      { before: number | null; kind: "remove" | "add" | "same" }
    >[];
    const added = at;
    while (rows[at]?.kind === "add") at++;
    const gained = rows.slice(added, at) as typeof removed;
    if (at === start) {
      out.push(rows[at++] as DiffRow);
      continue;
    }
    if (
      !removed.length ||
      !gained.length ||
      removed.length * gained.length > MAX_CELLS
    ) {
      out.push(...removed, ...gained);
      continue;
    }
    const a = removed.map((row) => bare(row.text));
    const b = gained.map((row) => bare(row.text));
    const width = b.length + 1;
    const table = new Uint32Array((a.length + 1) * width);
    const cell = (i: number, j: number) => table[i * width + j] ?? 0;
    for (let i = a.length - 1; i >= 0; i--)
      for (let j = b.length - 1; j >= 0; j--)
        table[i * width + j] =
          a[i] === b[j]
            ? cell(i + 1, j + 1) + 1
            : Math.max(cell(i + 1, j), cell(i, j + 1));
    let waiting: DiffRow[] = [];
    let [i, j] = [0, 0];
    while (i < a.length || j < b.length) {
      const [old, now] = [removed[i], gained[j]];
      if (old && now && a[i] === b[j]) {
        out.push(...waiting, {
          kind: "same",
          text: now.text,
          before: old.before,
          after: now.after,
        });
        waiting = [];
        i++;
        j++;
      } else if (old && (!now || cell(i + 1, j) >= cell(i, j + 1))) {
        out.push(old);
        i++;
      } else if (now) {
        // Added lines follow the removed ones of their own stretch.
        waiting.push(now);
        j++;
      }
    }
    out.push(...waiting);
  }
  return out;
}

/** Row indexes beside each other: old on the left, new on the right. A hunk or a note has neither. */
export function sideBySide(
  rows: readonly DiffRow[],
): { left: number | null; right: number | null; full?: number }[] {
  const out: { left: number | null; right: number | null; full?: number }[] =
    [];
  for (let at = 0; at < rows.length; ) {
    const start = at;
    while (rows[at]?.kind === "remove") at++;
    const added = at;
    while (rows[at]?.kind === "add") at++;
    for (let step = 0; step < Math.max(added - start, at - added); step++)
      out.push({
        left: start + step < added ? start + step : null,
        right: added + step < at ? added + step : null,
      });
    if (at > start) continue;
    out.push(
      rows[at]?.kind === "same"
        ? { left: at, right: at }
        : { left: null, right: null, full: at },
    );
    at++;
  }
  return out;
}
