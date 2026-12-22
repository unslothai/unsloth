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
