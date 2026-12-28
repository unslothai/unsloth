// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { approvalOutcomeOf } from "../../../components/assistant-ui/tool-arg-text.ts";

export type DiffLine = { kind: " " | "+" | "-"; text: string };

export type FileEdit = {
  id: string;
  messageId: string;
  /** The prompt this edit answered, which is how file history names a turn. */
  turnId: string;
  created: boolean;
  everywhere: boolean;
  hunks: DiffLine[][];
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
  madeIn?: number;
  /** What the edits come to together. Without it, only the edits themselves are known. */
  net?: NetChange;
};

/** A file `POST /api/chat/threads/{id}/net-changes` cannot tell about is left out of its answer. */
export type NetChange = {
  path: string;
  status: "added" | "modified" | "deleted" | "unchanged";
  added: number;
  removed: number;
  /** null: changed, but there are no lines to show. */
  diff: string | null;
  truncated: boolean;
};

type PartLike = {
  type?: string;
  toolName?: unknown;
  toolCallId?: unknown;
  args?: unknown;
  result?: unknown;
  isError?: unknown;
};
type MessageLike = { id: string; role?: string; content: readonly unknown[] };
type Args = Record<string, unknown>;

export const EDIT_TOOLS: ReadonlySet<string> = new Set([
  "edit_file",
  "write_file",
]);

const MAX_DIFF_CELLS = 250_000;
const CONTEXT_LINES = 3;

function lines(text: string): string[] {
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
  if (
    part.result === undefined ||
    part.isError === true ||
    approvalOutcomeOf(part)
  )
    return false;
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

const RECEIPT = /^(Edited|Created) (.+) \([0-9]+ (?:replacements?|lines?)\)$/;

function createdPath(result: unknown): string | null {
  const files = (result as { files?: unknown } | null)?.files;
  const name = Array.isArray(files) && files.length === 1 && files[0]?.name;
  return typeof name === "string" ? folderPath(name) : null;
}

function writtenPath(result: unknown, args: Args): string | null {
  const [, verb, receipt] =
    RECEIPT.exec(resultText(result).split("\n")[0] ?? "") ?? [];
  if (receipt?.startsWith("./")) return folderPath(receipt);
  const asked = folderPath(str(args, "path"));
  if (verb === "Edited") {
    const parts = asked?.split("/") ?? [];
    // The receipt leaves the folder out for deep files, and for files outside it.
    return parts.length > 4 && parts.at(-1) === receipt ? asked : null;
  }
  return createdPath(result) ?? asked;
}

const RECEIPT_HUNK = /^@@ -(\d+)(,0)?(?:,\d+)? \+(\d+)(,0)?(?:,\d+)? @@/;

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
  // Else the numbers belong to another change.
  if (
    changed?.[0] !== own.kind ||
    !changed.includes(own.text.trim().slice(0, 40))
  )
    return null;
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

export type FoundEdit = { path: string; session?: string; folder?: number; edit: FileEdit };

function callEdit(
  id: string,
  messageId: string,
  turnId: string,
  tool: string,
  args: Args,
  result: unknown,
): FoundEdit | null {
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
  const created = !pairs[0]?.old;
  // The backend makes no other edit of a call that creates the file.
  if (created) pairs = pairs.slice(0, 1);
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
    folder: (result as { folder?: number } | null)?.folder,
    edit: {
      id,
      messageId,
      turnId,
      created,
      everywhere: pairs.some((pair) => pair.all),
      hunks,
      starts,
      added,
      removed,
    },
  };
}

const settled = new WeakMap<object, FoundEdit[]>();
// A streamed token makes a new message out of the same parts, so each part is diffed once.
const known = new WeakMap<object, FoundEdit>();

function messageEdits(message: MessageLike, turnId: string): FoundEdit[] {
  const found: FoundEdit[] = [];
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
    const id = `${message.id}:${callId}`;
    const last = known.get(part);
    if (last?.edit.id === id) {
      found.push(last);
      return;
    }
    const args = (
      part.args && typeof part.args === "object" ? part.args : {}
    ) as Args;
    const entry = callEdit(id, message.id, turnId, part.toolName, args, part.result);
    if (!entry) return;
    known.set(part, entry);
    found.push(entry);
  });
  return found;
}

/** `changes` adds the files a command changed in that turn, which has no edits of them to show. */
export function editsOfTurn(
  files: readonly EditedFile[],
  turnId: string,
  changes: readonly NetChange[] = [],
): EditedFile[] {
  return files.flatMap((file) => {
    const edits = file.edits.filter((edit) => edit.turnId === turnId);
    if (!edits.length && !changes.some(({ path }) => path === file.path)) return [];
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

/** The prompts of `versions`, every message of a chat, with more than one reply. */
export function retriedTurns(
  versions: readonly { parentId: string | null; message: { role: string } }[],
): string[] {
  const seen = new Set<string>();
  const retried = new Set<string>();
  for (const { parentId, message } of versions) {
    if (message.role !== "assistant" || parentId === null) continue;
    if (seen.has(parentId)) retried.add(parentId);
    seen.add(parentId);
  }
  return [...retried];
}

export function foundEdits(
  messages: readonly MessageLike[],
  live?: MessageLike,
): FoundEdit[] {
  let turnId = "";
  return messages.flatMap((message) => {
    if (message.role === "user") turnId = message.id;
    if (message === live) return messageEdits(message, turnId);
    let found = settled.get(message);
    if (!found) {
      found = messageEdits(message, turnId);
      settled.set(message, found);
    }
    return found;
  });
}

export function editsByFile(
  found: readonly FoundEdit[],
  session: string,
  folderNow = 0,
  unmarkedFolder = 0,
): EditedFile[] {
  const byPath = new Map<string, EditedFile>();
  for (const { path, session: ran, folder = unmarkedFolder, edit } of found) {
    if (ran !== undefined && ran !== session) continue;
    const madeIn = ran && folder !== folderNow ? folder : undefined;
    const key = `${madeIn ?? ""}\u0000${path}`;
    let file = byPath.get(key);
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
        ...(madeIn === undefined ? {} : { madeIn }),
      };
    }
    byPath.delete(key);
    byPath.set(key, file);
    file.edits.push(edit);
    file.added += edit.added;
    file.removed += edit.removed;
  }
  return [...byPath.values()].reverse();
}

export function chatEdits(
  messages: readonly MessageLike[],
  session: string,
  live?: MessageLike,
): EditedFile[] {
  return editsByFile(foundEdits(messages, live), session);
}

export function withNetChanges(
  files: readonly EditedFile[],
  changes: readonly NetChange[],
): EditedFile[] {
  const byPath = new Map(changes.map((change) => [change.path, change]));
  return files.map((file) => {
    const net = byPath.get(file.path);
    if (!net) return file;
    const { status, added, removed } = net;
    return { ...file, created: status === "added", added, removed, net };
  });
}

/** Without the files known to be back where they started. */
export function stillChanged(files: readonly EditedFile[]): EditedFile[] {
  return files.filter((file) => file.net?.status !== "unchanged");
}

/** Whether both lists come to the same diffs. */
export function sameChanges(one: readonly EditedFile[], two: readonly EditedFile[]): boolean {
  const shown = (files: readonly EditedFile[]) =>
    JSON.stringify(stillChanged(files).map((file) => [file.madeIn, file.path, file.net?.diff === null, unifiedDiff(file)]));
  return shown(one) === shown(two);
}

export function unifiedDiff(file: EditedFile): string {
  if (file.net) return file.net.diff ?? "";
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
