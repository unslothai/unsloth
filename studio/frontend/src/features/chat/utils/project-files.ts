// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { foldSearchText, searchTerms } from "../../../lib/search-match.ts";
import type {
  ProjectChangeStatus,
  ProjectChanges,
  ProjectFileEntry,
  ProjectFileListing,
} from "../api/chat-api";

export function joinProjectPath(parent: string, name: string): string {
  return parent ? `${parent}/${name}` : name;
}

export function splitProjectPath(path: string): { dir: string; name: string } {
  const trimmed = path.replace(/\/+$/, "");
  const slash = trimmed.lastIndexOf("/");
  return slash < 0
    ? { dir: "", name: trimmed }
    : { dir: trimmed.slice(0, slash), name: trimmed.slice(slash + 1) };
}

// Mirror core/project_files.py's name, path and subsequence ranking for Git
// rows, including deleted paths which a directory search cannot return.
function pathRank(path: string, term: string): number {
  const subject = term.includes("/") ? path : splitProjectPath(path).name;
  if (subject === term) return 0;
  if (subject.startsWith(term)) return 1;
  if (!term.includes("/") && subject.includes(term)) return 2;
  if (path.includes(term)) return 3;
  return Infinity;
}

// Python's casefold also expands ß and joins the final sigma.
function foldPath(text: string): string {
  return foldSearchText(text).replaceAll("ß", "ss").replaceAll("ς", "σ");
}

function changeRank(path: string, terms: string[]): number {
  const rank = pathRank(path, terms.join(" "));
  if (Number.isFinite(rank)) return rank;
  if (terms.length > 1) {
    let worst = 0;
    for (const term of terms) {
      worst = Math.max(worst, pathRank(path, term));
      if (!Number.isFinite(worst)) break;
    }
    return worst;
  }
  let at = 0;
  for (const char of terms[0]) {
    const index = path.indexOf(char, at);
    if (index < 0) return Infinity;
    at = index + char.length;
  }
  return 4;
}

export function filterProjectChanges(
  changes: ProjectChanges["changes"],
  query: string,
): ProjectChanges["changes"] {
  const terms = searchTerms(foldPath(query.replaceAll("\\", "/")));
  if (!terms.length) return changes;
  return changes
    .map((change) => ({
      change,
      rank: changeRank(foldPath(change.path), terms),
    }))
    .filter(({ rank }) => Number.isFinite(rank))
    .sort((a, b) =>
      a.rank - b.rank ||
      a.change.path.length - b.change.path.length ||
      a.change.path.localeCompare(b.change.path),
    )
    .map(({ change }) => change);
}

export type ProjectPlace = {
  sessionId: string;
  file: string;
  edits?: string;
  at?: number;
};

const places = new WeakMap<File, ProjectPlace>();

export function projectPlaceOf(file: File | undefined): ProjectPlace | undefined {
  return file && places.get(file);
}

export function withProjectPlace(file: File, place: ProjectPlace | undefined): File {
  if (place) places.set(file, place);
  return file;
}

/** Whether the file is in the folder *session* names. An older draft names none, so it goes with the one in use. */
export function isPlacedIn(place: ProjectPlace | undefined, session: string | undefined): boolean {
  return place !== undefined && (place.sessionId === session || place.sessionId === session?.replace(/@\d+$/, ""));
}

export function isAttachedAs(held: File | undefined, file: File | undefined): boolean {
  if (held?.name !== file?.name || held?.size !== file?.size) return false;
  const place = projectPlaceOf(file);
  const own = projectPlaceOf(held);
  return !place || (own?.sessionId === place.sessionId && own.file === place.file);
}

export function addToChatText(path: string): string {
  return `File: ${path}`;
}

export const CHANGE_STATUS_LETTERS: Record<ProjectChangeStatus, string> = {
  modified: "M",
  added: "A",
  deleted: "D",
  renamed: "R",
  untracked: "U",
  conflicted: "C",
};

export type ChangeTone = "amber" | "green" | "red" | "neutral";

export function changeStatusTone(status: ProjectChangeStatus): ChangeTone {
  switch (status) {
    case "modified":
      return "amber";
    case "added":
    case "untracked":
      return "green";
    case "deleted":
    case "conflicted":
      return "red";
    default:
      return "neutral";
  }
}

export type DirState =
  | { status: "loading" }
  | { status: "ready"; listing: ProjectFileListing }
  | { status: "error"; message: string };

export type FileTreeRow =
  | {
      type: "entry";
      path: string;
      entry: ProjectFileEntry;
      depth: number;
      open: boolean;
    }
  | { type: "loading"; path: string; depth: number }
  | { type: "empty"; path: string; depth: number }
  | { type: "truncated"; path: string; depth: number; count: number }
  | { type: "error"; path: string; depth: number; message: string };

export function toggleOpenPath(
  open: ReadonlySet<string>,
  path: string,
): Set<string> {
  const next = new Set(open);
  if (next.has(path)) next.delete(path);
  else next.add(path);
  return next;
}

export function closeSubtree(
  open: ReadonlySet<string>,
  path: string,
): Set<string> {
  const prefix = `${path}/`;
  return new Set([...open].filter((p) => p !== path && !p.startsWith(prefix)));
}

/** Own keys only: folder names such as `constructor` or `__proto__` must not hit Object.prototype. */
export function dirStateAt(
  dirs: Readonly<Record<string, DirState>>,
  path: string,
): DirState | undefined {
  return Object.hasOwn(dirs, path) ? dirs[path] : undefined;
}

export function pathsToLoad(
  dirs: Readonly<Record<string, DirState>>,
  open: ReadonlySet<string>,
): string[] {
  return ["", ...open].filter((path) => !Object.hasOwn(dirs, path));
}

export function flattenFileTree(
  dirs: Readonly<Record<string, DirState>>,
  open: ReadonlySet<string>,
  path = "",
  depth = 0,
): FileTreeRow[] {
  const state = dirStateAt(dirs, path);
  if (!state || state.status === "loading") {
    return [{ type: "loading", path, depth }];
  }
  if (state.status === "error") {
    return [{ type: "error", path, depth, message: state.message }];
  }
  const { entries, truncated } = state.listing;
  if (entries.length === 0) return [{ type: "empty", path, depth }];
  const rows: FileTreeRow[] = [];
  for (const entry of entries) {
    const child = joinProjectPath(path, entry.name);
    const isOpen = entry.kind === "dir" && open.has(child);
    rows.push({ type: "entry", path: child, entry, depth, open: isOpen });
    if (isOpen) rows.push(...flattenFileTree(dirs, open, child, depth + 1));
  }
  if (truncated) {
    rows.push({ type: "truncated", path, depth, count: entries.length });
  }
  return rows;
}
