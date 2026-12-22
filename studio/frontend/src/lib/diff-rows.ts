// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type DiffRow =
  | { kind: "hunk"; text: string }
  | { kind: "note"; text: string }
  | {
      kind: "same" | "add" | "remove";
      text: string;
      /** Null when the diff does not say where in the file the line sits. */
      before: number | null;
      after: number | null;
    };

const HUNK = /^@@(?: -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)?)? ?(.*?) ?@@ ?(.*)$/;

/** Rows of one file's unified diff, git's or an edit receipt's. The file header is left out. */
export function diffRows(diff: string): DiffRow[] {
  const rows: DiffRow[] = [];
  let before: number | null = null;
  let after: number | null = null;
  let inHunk = false;
  for (const raw of diff.replace(/\n$/, "").split("\n")) {
    const line = raw.endsWith("\r") ? raw.slice(0, -1) : raw;
    const hunk = HUNK.exec(line);
    if (hunk) {
      inHunk = true;
      before = hunk[1] === undefined ? null : Number(hunk[1]);
      after = hunk[2] === undefined ? null : Number(hunk[2]);
      rows.push({ kind: "hunk", text: hunk[3] || hunk[4] || "" });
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
