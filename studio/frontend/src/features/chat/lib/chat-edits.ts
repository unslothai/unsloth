// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


export type DiffLine = { kind: " " | "+" | "-"; text: string };

export type FileEdit = {
  id: string;
  messageId: string;
  created: boolean;
  /** replace_all: the hunk applied at every match, so the counts are per match. */
  everywhere: boolean;
  hunks: DiffLine[][];
  /** Each hunk's first old and new line in the file as it was then; null when the receipt does not say. */
  starts: (LineStart | null)[];
  added: number;
  removed: number;
};

type LineStart = { before: number; after: number };

export type EditedFile = {
  path: string;
  name: string;
  dir: string;
  created: boolean;
  added: number;
  removed: number;
  edits: FileEdit[];
};

type PartLike = {
  type?: string;
  toolName?: unknown;
  toolCallId?: unknown;
  args?: unknown;
  result?: unknown;
  isError?: unknown;
};
type MessageLike = { id: string; content: readonly unknown[] };
type Args = Record<string, unknown>;

export const EDIT_TOOLS: ReadonlySet<string> = new Set([
  "edit_file",
  "write_file",
]);

const MAX_DIFF_CELLS = 250_000;
const CONTEXT_LINES = 3;

function lines(text: string): string[] {
  // CRLF files keep their endings on disk; a changed ending alone is not a changed line here.
  return text ? text.replace(/\r\n/g, "\n").replace(/\n$/, "").split("\n") : [];
}

export function lineDiff(
  before: readonly string[],
  after: readonly string[],
): DiffLine[] {
  const rows = before.length;
  const cols = after.length;
  if (rows * cols > MAX_DIFF_CELLS) {
    return [
      ...before.map((text) => ({ kind: "-" as const, text })),
      ...after.map((text) => ({ kind: "+" as const, text })),
    ];
  }
  const table = Array.from(
    { length: rows + 1 },
    () => new Uint32Array(cols + 1),
  );
  for (let i = rows - 1; i >= 0; i--) {
    const row = table[i] as Uint32Array;
    const below = table[i + 1] as Uint32Array;
    for (let j = cols - 1; j >= 0; j--) {
      row[j] =
        before[i] === after[j]
          ? (below[j + 1] ?? 0) + 1
          : Math.max(below[j] ?? 0, row[j + 1] ?? 0);
    }
  }
  const out: DiffLine[] = [];
  let i = 0;
  let j = 0;
  while (i < rows || j < cols) {
    if (i < rows && j < cols && before[i] === after[j]) {
      out.push({ kind: " ", text: before[i] as string });
      i++;
      j++;
    } else if (
      j < cols &&
      (i >= rows || (table[i]?.[j + 1] ?? 0) > (table[i + 1]?.[j] ?? 0))
    ) {
      // Ties take the removal first, so a replaced line reads - then +.
      out.push({ kind: "+", text: after[j] as string });
      j++;
    } else {
      out.push({ kind: "-", text: before[i] as string });
      i++;
    }
  }
  return out;
}

export function lineCounts(oldText: string, newText: string): [number, number] {
  const diff = lineDiff(lines(oldText), lines(newText));
  return [
    diff.filter((line) => line.kind === "+").length,
    diff.filter((line) => line.kind === "-").length,
  ];
}

export function foldContext(
  diff: readonly DiffLine[],
  context = CONTEXT_LINES,
): DiffLine[][] {
  const changed = diff.map((line) => line.kind !== " ");
  const keep = diff.map((_, index) => {
    for (
      let k = Math.max(0, index - context);
      k <= Math.min(diff.length - 1, index + context);
      k++
    ) {
      if (changed[k]) return true;
    }
    return false;
  });
  const hunks: DiffLine[][] = [];
  let current: DiffLine[] | null = null;
  diff.forEach((line, index) => {
    if (!keep[index]) {
      current = null;
      return;
    }
    if (!current) {
      current = [];
      hunks.push(current);
    }
    current.push(line);
  });
  return hunks;
}

function str(args: Args, key: string): string {
  const value = args[key];
  return typeof value === "string" ? value : "";
}

function resultText(result: unknown): string {
  if (typeof result === "string") return result;
  const text = (result as { text?: unknown } | null)?.text;
  return typeof text === "string" ? text : "";
}

function applied(part: PartLike): boolean {
  if (part.result === undefined || part.isError === true) return false;
  const text = resultText(part.result).trimStart();
  return !/^(Error|Blocked:|Failed)/.test(text);
}

export function folderPath(path: string): string | null {
  const raw = path.trim();
  if (
    !raw ||
    /^[\\/]/.test(raw) ||
    /^[A-Za-z]:/.test(raw) ||
    /[\r\n]/.test(raw)
  )
    return null;
  const parts = raw
    .split(/[\\/]/)
    .filter((part) => part !== "" && part !== ".");
  return parts.length && !parts.includes("..") ? parts.join("/") : null;
}

// studio/backend/core/inference/tools.py: "Edited ./a.py (2 replacements)", "Created ./a.py (3 lines)".
const RECEIPT = /^(?:Edited|Created) (.+) \([0-9]+ (?:replacements?|lines?)\)$/;

/** Null for a write outside the folder (full access), never shown as the project's. */
function writtenPath(result: unknown, args: Args): string | null {
  const receipt = RECEIPT.exec(resultText(result).split("\n")[0] ?? "")?.[1];
  if (receipt) return receipt.startsWith("./") ? folderPath(receipt) : null;
  return folderPath(str(args, "path"));
}

const RECEIPT_HUNK = /^@@ -(\d+)(,0)?(?:,\d+)? \+(\d+)(,0)?(?:,\d+)? @@/;

/** Where a call's first replacement starts, from the numbered diff _edit_file_receipt returns around it. */
function firstStart(result: unknown, diff: readonly DiffLine[]): LineStart | null {
  const receipt = resultText(result).split("\n");
  const at = receipt.findIndex((line) => RECEIPT_HUNK.test(line));
  const hunk = RECEIPT_HUNK.exec(receipt[at] ?? "");
  const first = diff.findIndex((line) => line.kind !== " ");
  if (!hunk || first < 0) return null;
  const rest = receipt.slice(at + 1);
  const context = rest.findIndex((line) => !line.startsWith(" "));
  const changed = rest[context];
  const own = diff[first] as DiffLine;
  // Both diffs must agree on the first changed line, or the numbers belong to another one.
  if (
    changed?.[0] !== own.kind ||
    !changed.includes(own.text.trim().slice(0, 40))
  )
    return null;
  // A zero-length side names the line before it.
  const before = Number(hunk[1]) + (hunk[2] ? 1 : 0) + context - first;
  const after = Number(hunk[3]) + (hunk[4] ? 1 : 0) + context - first;
  return before > 0 && after > 0 ? { before, after } : null;
}

function hunkStart(
  start: LineStart | null,
  diff: readonly DiffLine[],
  hunk: readonly DiffLine[],
): LineStart | null {
  if (!start || !hunk[0]) return null;
  const skipped = diff.slice(0, diff.indexOf(hunk[0]));
  return {
    before: start.before + skipped.filter((line) => line.kind !== "+").length,
    after: start.after + skipped.filter((line) => line.kind !== "-").length,
  };
}

function resultSession(result: unknown): string | undefined {
  const session = (result as { sessionId?: unknown } | null)?.sessionId;
  return typeof session === "string" ? session : undefined;
}

type Found = { path: string; session?: string; edit: FileEdit };

function callEdit(
  id: string,
  messageId: string,
  tool: string,
  args: Args,
  result: unknown,
): Found | null {
  const path = writtenPath(result, args);
  if (!path) return null;
  let pairs: { old: string; new: string; all: boolean }[];
  if (tool === "write_file") {
    pairs = [{ old: "", new: str(args, "content"), all: false }];
  } else {
    const edits = Array.isArray(args.edits) ? args.edits : [];
    pairs = edits
      .filter((edit): edit is Args => Boolean(edit) && typeof edit === "object")
      .map((edit) => ({
        old: str(edit, "old_string"),
        new: str(edit, "new_string"),
        all: edit.replace_all === true,
      }));
  }
  if (!pairs.length) return null;
  const created = pairs.length === 1 && !pairs[0]?.old;
  let added = 0;
  let removed = 0;
  const hunks: DiffLine[][] = [];
  const starts: (LineStart | null)[] = [];
  for (const [index, pair] of pairs.entries()) {
    const diff = lineDiff(lines(pair.old), lines(pair.new));
    added += diff.filter((line) => line.kind === "+").length;
    removed += diff.filter((line) => line.kind === "-").length;
    const folded = created ? [diff] : foldContext(diff);
    let start: LineStart | null = null;
    if (created) start = { before: 1, after: 1 };
    else if (index === 0 && !pair.all) start = firstStart(result, diff);
    hunks.push(...folded);
    starts.push(...folded.map((hunk) => hunkStart(start, diff, hunk)));
  }
  return {
    path,
    session: resultSession(result),
    edit: {
      id,
      messageId,
      created,
      everywhere: pairs.some((pair) => pair.all),
      hunks,
      starts,
      added,
      removed,
    },
  };
}

const settled = new WeakMap<object, Found[]>();

function messageEdits(message: MessageLike): Found[] {
  const found: Found[] = [];
  message.content.forEach((raw, index) => {
    const part = raw as PartLike;
    if (
      part?.type !== "tool-call" ||
      typeof part.toolName !== "string" ||
      !EDIT_TOOLS.has(part.toolName)
    )
      return;
    if (!applied(part)) return;
    const callId =
      typeof part.toolCallId === "string" ? part.toolCallId : String(index);
    const args = (
      part.args && typeof part.args === "object" ? part.args : {}
    ) as Args;
    const entry = callEdit(
      `${message.id}:${callId}`,
      message.id,
      part.toolName,
      args,
      part.result,
    );
    if (entry) found.push(entry);
  });
  return found;
}

/** Only what one message changed, with its own counts. */
export function editsOfMessage(
  files: readonly EditedFile[],
  messageId: string,
): EditedFile[] {
  return files.flatMap((file) => {
    const edits = file.edits.filter((edit) => edit.messageId === messageId);
    if (!edits.length) return [];
    return [
      {
        ...file,
        created: edits[0]?.created ?? false,
        edits,
        added: edits.reduce((sum, edit) => sum + edit.added, 0),
        removed: edits.reduce((sum, edit) => sum + edit.removed, 0),
      },
    ];
  });
}

/** A result too old to name its sandbox is taken as the folder's. */
export function chatEdits(
  messages: readonly MessageLike[],
  session: string,
  live?: MessageLike,
): EditedFile[] {
  const byPath = new Map<string, EditedFile>();
  for (const message of messages) {
    let found = message === live ? undefined : settled.get(message);
    if (!found) {
      found = messageEdits(message);
      if (message !== live) settled.set(message, found);
    }
    for (const { path, session: ran, edit } of found) {
      if (ran !== undefined && ran !== session) continue;
      let file = byPath.get(path);
      if (!file) {
        const slash = path.lastIndexOf("/");
        file = {
          path,
          name: path.slice(slash + 1),
          dir: slash > 0 ? path.slice(0, slash) : "",
          created: edit.created,
          added: 0,
          removed: 0,
          edits: [],
        };
      }
      // Re-inserting moves it last, so the reversed order is newest change first.
      byPath.delete(path);
      byPath.set(path, file);
      file.edits.push(edit);
      file.added += edit.added;
      file.removed += edit.removed;
    }
  }
  return [...byPath.values()].reverse();
}

export function unifiedDiff(file: EditedFile): string {
  const out = [
    `--- ${file.created ? "/dev/null" : `a/${file.path}`}`,
    `+++ b/${file.path}`,
  ];
  file.edits.forEach((edit, number) => {
    edit.hunks.forEach((hunk, index) => {
      const start = edit.starts[index];
      const label = `edit ${number + 1}${edit.everywhere ? ", every match" : ""}`;
      out.push(
        start
          ? `@@ -${start.before} +${start.after} @@ ${label}`
          : `@@ ${label} @@`,
      );
      for (const line of hunk) out.push(`${line.kind}${line.text}`);
    });
  });
  return out.join("\n");
}
