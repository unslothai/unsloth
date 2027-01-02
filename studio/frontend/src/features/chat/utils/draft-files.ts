// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import Dexie, { type EntityTable } from "dexie";
import { DRAFT_FILES_DATABASE } from "../../../lib/account-transition.ts";
import { isVideoFile, MAX_VIDEO_SIZE } from "../../../lib/video-utils.ts";
import { isToolOnlyFile } from "../open-document-accept.ts";
import { createPastedTextFile, pastedTextOf } from "./pasted-text.ts";
import { type DocumentAnnotations, annotationsOfFile, createAnnotationsFile } from "./document-annotations.ts";
import { type ProjectPlace, isPlacedIn, projectPlaceOf, withProjectPlace } from "./project-files.ts";

type SavedFiles = { key: string; savedAt: number; revision?: string; files: SavedFile[] };
type SavedFile = { origin?: string; pasted?: string; file?: File; bytes?: ArrayBuffer; name: string; type: string; lastModified: number; annotations?: DocumentAnnotations; projectPlace?: ProjectPlace };

const MAX_BYTES = 200 * 1024 * 1024;
const MAX_DRAFTS = 20;
export const QUEUED_FILES_PREFIX = "queued:";
const UNSAVED_KEY = /^chat-draft:(query|temporary)-/;

type Database = Dexie & { drafts: EntityTable<SavedFiles, "key"> };
let database: Database | undefined;

function drafts(): Database["drafts"] {
  if (!database) {
    database = new Dexie(DRAFT_FILES_DATABASE) as Database;
    database.version(1).stores({ drafts: "key, savedAt" });
  }
  return database.drafts;
}

const kept = new Map<string, readonly File[]>();
// IndexedDB returns copies. A name, size and timestamp can also match a different file.
const origins = new WeakMap<File, string>();
let writes = Promise.resolve();
const revisions = new Map<string, string | number | undefined>();
const revisionOf = (row?: SavedFiles) => row?.revision ?? row?.savedAt;
const moves = new Map<string, Promise<unknown>>();
const adopting = new Map<string, Promise<void>>();

export function draftFilesRead(key: string): boolean {
  return kept.has(key) && !adopting.has(key);
}

async function readDraftRecord(key: string) {
  try {
    const saved = await drafts().get(key);
    const files = await Promise.all(
      (saved?.files ?? []).map(async ({ pasted, file, bytes, name, type, lastModified, annotations, projectPlace }) => {
        if (pasted !== undefined) return createPastedTextFile(pasted, lastModified);
        if (annotations) return withProjectPlace(createAnnotationsFile(annotations), projectPlace);
        // A copy: Safari cannot read a stored file once its record is gone.
        const body = bytes ?? (await file?.arrayBuffer()) ?? "";
        return withProjectPlace(new File([body], name, { type, lastModified }), projectPlace);
      }),
    );
    const revision = revisionOf(saved);
    files.forEach((file, i) => origins.set(file, saved!.files[i]!.origin ?? `${key}:${revision}:${i}`));
    return { files, revision };
  } catch {
    return { files: [], revision: undefined, failed: true };
  }
}

export async function savedDraftFiles(key: string): Promise<File[]> {
  return (await readDraftRecord(key)).files;
}

export async function draftFiles(key: string): Promise<readonly File[]> {
  const move = moves.get(key);
  if (move) await move;
  const mine = kept.get(key);
  if (mine) return mine;
  const { files, revision } = await readDraftRecord(key);
  if (!kept.has(key)) {
    kept.set(key, files);
    revisions.set(key, revision);
  }
  return kept.get(key)!;
}

export async function savedFilesAreOurs(key: string): Promise<boolean> {
  await draftFiles(key);
  await writes;
  try {
    const row = await drafts().get(key);
    return !row || revisionOf(row) === revisions.get(key);
  } catch {
    // Without a store no tab can have saved any.
    return typeof indexedDB === "undefined";
  }
}

export function unsentFiles(key: string, shown: readonly File[], refused: readonly File[]): File[] {
  const saved = kept.get(key) ?? [];
  return [...shown, ...refused.filter((file) => saved.includes(file) && !shown.some((other) => sameFile(other, file)))];
}

function queueWrite(write: () => Promise<void>): Promise<void> {
  writes = writes.then(write).catch(() => undefined);
  return writes;
}

export function keepDraftFiles(key: string, files: readonly File[]): Promise<void> {
  const before = kept.get(key);
  if (before?.length === files.length && files.every((file, index) => sameFile(file, before[index]!))) return writes;
  kept.set(key, files);
  if (UNSAVED_KEY.test(key)) return writes;
  return queueWrite(async () => {
    if (kept.get(key) === files) await persistFiles(key, files);
  });
}

const saveWarnings = new Set<(names: string[]) => void>();

export function onDraftFilesNotSaved(listener: (names: string[]) => void): () => void {
  saveWarnings.add(listener);
  return () => { saveWarnings.delete(listener); };
}

async function persistFiles(key: string, files: readonly File[], expected?: { revision: string | number | undefined }) {
  let bytes = 0;
  let video: File | undefined;
  // A queued message needs all its files and the trailing attachment metadata to reload.
  const queued = key.startsWith(QUEUED_FILES_PREFIX);
  let fitting = queued ? files : files.filter((file) => {
    if (!video && file.size <= MAX_VIDEO_SIZE && isVideoFile(file)) {
      video = file;
      return true;
    }
    if (bytes + file.size > MAX_BYTES) return false;
    bytes += file.size;
    return true;
  });
  const warn = (missing: readonly File[]) => {
    if (queued || !missing.length || kept.get(key) !== files) return;
    const names = missing.map((file) => file.name);
    for (const listener of saveWarnings) listener(names);
  };
  const table = drafts();
  const savedAt = Date.now();
  const revision = `${savedAt}-${Math.random()}`;
  const put = async (asBytes: boolean) => {
    const saved = await Promise.all(fitting.map(async (file, i) => {
      const { name, type, lastModified } = file;
      const origin = origins.get(file) ?? `${key}:${revision}:${i}`;
      origins.set(file, origin);
      const pasted = pastedTextOf(file);
      if (pasted !== undefined) return { origin, name, type, lastModified, pasted };
      const body = asBytes ? { bytes: await file.arrayBuffer() } : { file };
      return { origin, name, type, lastModified, annotations: annotationsOfFile(file), projectPlace: projectPlaceOf(file), ...body };
    }));
    const commit = async () => {
      if (expected && revisionOf(await table.get(key)) !== expected.revision) return false;
      if (saved.length) await table.put({ key, savedAt, revision, files: saved });
      else await table.delete(key);
      return true;
    };
    return expected ? table.db.transaction("rw", table, commit) : commit();
  };
  const write = () => put(false).catch((error) => {
    // Copying a large video into an ArrayBuffer cannot fix a full disk.
    if (!queued && [error?.name, error?.inner?.name].includes("QuotaExceededError")) throw error;
    return put(true);
  });
  try {
    const committed = await write().catch((error) => {
      if (!video) throw error;
      fitting = fitting.filter((file) => file !== video);
      return write();
    });
    if (!committed) return false;
  } catch (error) {
    warn(files);
    throw error;
  }
  if (fitting.length !== files.length) warn(files.filter((file) => !fitting.includes(file)));
  if (!fitting.length) {
    revisions.delete(key);
    return true;
  }
  revisions.set(key, revision);
  const keys = await table.orderBy("savedAt").reverse().primaryKeys();
  const old = keys.filter((saved) => !saved.startsWith(QUEUED_FILES_PREFIX)).slice(MAX_DRAFTS);
  if (old.length > 0) await table.bulkDelete(old);
  return true;
}

export async function addDraftFiles(key: string, files: readonly File[]): Promise<void> {
  await draftFiles(key);
  await keepDraftFiles(key, [...new Set([...kept.get(key)!, ...files])]);
}

export function hasDraftFiles(key: string): boolean {
  return (kept.get(key)?.length ?? 0) > 0;
}

export function forgetDraftFiles(key: string): void {
  kept.delete(key);
}

export function takeDraftFiles(from: string, to: string): Promise<readonly File[]> {
  const files = draftFiles(from);
  const none: File[] = [];
  const taken = files.then((mine) => {
    kept.set(to, mine.filter((file) => !isToolOnlyFile(file)));
    kept.set(from, none);
  });
  moves.set(to, taken);
  const clearSource = async () => {
    const table = drafts();
    await table.db.transaction("rw", table, async () => {
      const there = await table.get(from);
      if (kept.get(from) !== none) return;
      if (revisionOf(there) === revisions.get(from)) await table.delete(from);
      else kept.delete(from);
    });
  };
  moves.set(from, taken.then(() => queueWrite(clearSource)));
  return files;
}

// Return only pre-existing files so their Memory choice survives adoption.
export async function adoptDraftFiles(from: string, to: string): Promise<readonly File[]> {
  if (from === to || UNSAVED_KEY.test(from)) return [];
  const incoming = Promise.all([draftFiles(from), draftFiles(to)]).then(([files]) => files);
  const copied = returnDraftFiles(to, incoming, async (saved) => {
    const files = kept.get(from);
    if (!files?.length) return;
    const table = drafts();
    await table.db.transaction("rw", table, async () => {
      const copy = await table.get(to);
      if (copy?.files.length !== saved.length || revisionOf(copy) !== revisions.get(to)) return;
      const row = await table.get(from);
      if (kept.get(from) !== files || revisionOf(row) !== revisions.get(from)) return;
      const savedOrigins = new Set(copy.files.map((file) => file.origin).filter(Boolean));
      if (files.some((file) => !savedOrigins.has(origins.get(latestFile(file))))) return;
      await table.delete(from);
      if (kept.get(from) === files) {
        kept.delete(from);
        revisions.delete(from);
      }
    });
  });
  moves.set(from, copied);
  adopting.set(to, copied);
  await copied;
  if (adopting.get(to) === copied) adopting.delete(to);
  const moved = new Set((await incoming).map(latestFile));
  return (kept.get(to) ?? []).filter((file) => !moved.has(file));
}

function withAdopted(existing: readonly File[], files: readonly File[]): File[] {
  const identity = (file: File) => origins.get(file) ?? file;
  const known = new Set(existing.map(identity));
  return [...existing, ...files.map(latestFile).filter((file) => !known.has(identity(file)))];
}

export function returnDraftFiles(
  key: string,
  files: Promise<readonly File[]>,
  afterSave?: (files: readonly File[]) => Promise<void>,
): Promise<void> {
  const restore = Promise.all([moves.get(key), files]).then(([, returned]) => queueWrite(async () => {
    let current = kept.get(key);
    while (kept.get(key) === current) {
      const row = await readDraftRecord(key);
      if (kept.get(key) !== current) {
        if (!afterSave) return;
        current = kept.get(key);
        continue;
      }
      const mine = afterSave ? withAdopted(current ?? [], returned) : returned;
      const theirs = row.revision === revisions.get(key) ? [] : row.files;
      if (!mine.length) {
        kept.set(key, theirs);
        revisions.set(key, row.revision);
        return;
      }
      const restored = new Set(theirs.map((file) => origins.get(file)));
      current = [...theirs, ...mine.filter((file) => !restored.has(origins.get(file)))];
      kept.set(key, current);
      if (row.failed || UNSAVED_KEY.test(key)) return;
      if (await persistFiles(key, current, row)) return afterSave?.(current);
    }
  }));
  moves.set(key, restore);
  return restore;
}

export function moveDraftFiles(files: readonly File[], from: string, to: string): void {
  const moved = files.filter((file) => isPlacedIn(projectPlaceOf(file), from));
  for (const file of moved) withProjectPlace(file, { ...projectPlaceOf(file)!, sessionId: to });
  saveDraftPlaces(moved);
}

export function saveDraftPlaces(files: readonly File[]): void {
  for (const [key, saved] of [...kept]) {
    if (!saved.some((file) => files.includes(file))) continue;
    kept.delete(key);
    void keepDraftFiles(key, saved);
  }
}

const replaced = new WeakMap<File, File>();

function latestFile(file: File): File {
  for (let next = replaced.get(file); next; next = replaced.get(file)) file = next;
  return file;
}

export function draftFileNow(file: File): File | undefined {
  file = latestFile(file);
  return [...kept].some(([key, files]) => !key.startsWith(QUEUED_FILES_PREFIX) && files.includes(file)) ? file : undefined;
}

/** Also for a chat not on screen. False: the new file was not stored, and the old one is gone too. */
export async function replaceDraftFile(file: File, next: File): Promise<boolean> {
  if (file === next) return true;
  replaced.set(file, next);
  replaced.delete(next);
  let stored = true;
  for (const key of [...kept.keys()]) {
    const saved = kept.get(key);
    if (!saved?.includes(file)) continue;
    const files = saved.map((other) => (other === file ? next : other));
    kept.set(key, files);
    if (UNSAVED_KEY.test(key)) continue;
    await queueWrite(async () => {
      if (kept.get(key) !== files) return;
      await persistFiles(key, files).catch(() => {
        stored = false;
        return persistFiles(key, files.filter((other) => other !== next)).catch(() => drafts().delete(key));
      });
    });
  }
  return stored;
}

export async function dropUnusedQueuedFiles(savedBefore: number, usedKeys: () => ReadonlySet<string>): Promise<void> {
  try {
    const keys = await drafts().where("savedAt").below(savedBefore).primaryKeys();
    const used = usedKeys();
    await drafts().bulkDelete(keys.filter((key) => key.startsWith(QUEUED_FILES_PREFIX) && !used.has(key)));
  } catch {
    // The next start tries again.
  }
}

export function sameFile(a: File, b: File): boolean {
  if (a === b) return true;
  const marks = annotationsOfFile(a);
  if (marks || annotationsOfFile(b)) return JSON.stringify(marks) === JSON.stringify(annotationsOfFile(b));
  return a.name === b.name && a.size === b.size && a.lastModified === b.lastModified;
}
